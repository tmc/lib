package ginprobe

import (
	"encoding/binary"
	"errors"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

func TestWord(t *testing.T) {
	for _, tt := range []struct {
		seed uint32
		i    int
		want uint32
	}{
		{0, 0, 0x80000000},
		{1, 0, 0x80010000},
		{1, 0xffff, 0x8001ffff},
		{0x7fff, 3, 0xffff0003},
		{0x8001, 3, 0x80010003},  // only the low 15 bits of the seed count
		{2, 0x10000, 0x80020000}, // only the low 16 bits of the index count
	} {
		if got := Word(tt.seed, tt.i); got != tt.want {
			t.Errorf("Word(%#x, %#x) = %#x, want %#x", tt.seed, tt.i, got, tt.want)
		}
	}
	for i := range MaxWords {
		if Word(5, i) == 0 || Word(5, i) == Word(6, i) {
			t.Fatalf("word %d: %#x for seed 5, %#x for seed 6", i, Word(5, i), Word(6, i))
		}
	}
}

func TestOpsString(t *testing.T) {
	for _, tt := range []struct {
		ops  Ops
		want string
	}{
		{0, "none"},
		{OpPut, "put"},
		{OpsAll, "put+signal+flush"},
		{OpSignal | OpFlush, "signal+flush"},
		{OpFlush | 0x10, "flush+0x10"},
	} {
		if got := tt.ops.String(); got != tt.want {
			t.Errorf("Ops(%#x).String() = %q, want %q", uint32(tt.ops), got, tt.want)
		}
	}
}

func TestLayout(t *testing.T) {
	for _, tt := range []struct {
		words   int
		size    uint64
		dst     uint64
		wantErr bool
	}{
		{1, 8192, 4096, false},
		{1024, 8192, 4096, false},
		{1025, 16384, 8192, false},
		{1025, 8192, 0, true},
		{0, 1 << 20, 0, true},
		{MaxWords, 1 << 20, 1 << 18, false},
		{MaxWords + 1, 1 << 30, 0, true},
	} {
		src, dst, err := Layout(tt.words, tt.size)
		if (err != nil) != tt.wantErr {
			t.Errorf("Layout(%d, %d) error %v, want error %t", tt.words, tt.size, err, tt.wantErr)
			continue
		}
		if err == nil && (src != 0 || dst != tt.dst) {
			t.Errorf("Layout(%d, %d) = %d, %d, want 0, %d", tt.words, tt.size, src, dst, tt.dst)
		}
		if err == nil && dst < 4*uint64(tt.words) {
			t.Errorf("Layout(%d, %d): destination %d overlaps the source", tt.words, tt.size, dst)
		}
	}
}

// TestSourceMatchesConstants checks that each GP_* macro in Source has the
// value of its Go constant, so the host decodes the words the kernel writes.
func TestSourceMatchesConstants(t *testing.T) {
	defs := make(map[string]uint64)
	re := regexp.MustCompile(`(?m)^#define (GP_[A-Z0-9_]+) \(?([0-9]+)u?(?: << ([0-9]+)\))?$`)
	for _, m := range re.FindAllStringSubmatch(Source, -1) {
		v, err := strconv.ParseUint(m[2], 10, 64)
		if err != nil {
			t.Fatal(err)
		}
		if m[3] != "" {
			sh, _ := strconv.Atoi(m[3])
			v <<= sh
		}
		defs[m[1]] = v
	}
	want := map[string]uint64{
		"GP_META_MAGIC": MetaMagic, "GP_META_RANK": MetaRank, "GP_META_NRANKS": MetaNRanks,
		"GP_META_LSA_RANK": MetaLsaRank, "GP_META_LSA_SIZE": MetaLsaSize, "GP_META_STATUS": MetaStatus,
		"GP_META_PUT_BASE": MetaPutBase, "GP_META_PUT_GOT": MetaPutGot,
		"GP_META_SIG_BASE": MetaSigBase, "GP_META_SIG_GOT": MetaSigGot,
		"GP_META_BAR1_NS": MetaBarrier1NS, "GP_META_PUT_NS": MetaPutNS, "GP_META_SIGNAL_NS": MetaSignalNS,
		"GP_META_FLUSH_NS": MetaFlushNS, "GP_META_PUT_WAIT_NS": MetaPutWaitNS, "GP_META_SIG_WAIT_NS": MetaSigWaitNS,
		"GP_META_BAR2_NS": MetaBarrier2NS, "GP_META_BAR_SIGNAL0": MetaBarSignal0, "GP_META_WORDS": MetaWords,
		"GP_OP_PUT": uint64(OpPut), "GP_OP_SIGNAL": uint64(OpSignal), "GP_OP_FLUSH": uint64(OpFlush),
		"GP_ST_SOURCE": StatusSource, "GP_ST_DEST": StatusDest, "GP_ST_PUT_ISSUED": StatusPutIssued,
		"GP_ST_SIGNAL_ISSUED": StatusSignalIssued, "GP_ST_FLUSHED": StatusFlushed,
		"GP_ST_PUT_SEEN": StatusPutSeen, "GP_ST_PUT_TIMEOUT": StatusPutTimeout,
		"GP_ST_SIG_SEEN": StatusSigSeen, "GP_ST_SIG_TIMEOUT": StatusSigTimeout,
		"GP_ST_WAIT_RETURNED": StatusWaitReturned, "GP_ST_BARRIER1": StatusBarrier1,
		"GP_ST_BARRIER2": StatusBarrier2, "GP_ST_WORDS_READ": StatusWordsRead,
		"GP_ST_INVALID_ROLE": StatusInvalidRole,
	}
	if len(defs) != len(want) {
		t.Errorf("Source defines %d GP_* macros, want %d: %v", len(defs), len(want), defs)
	}
	for name, w := range want {
		got, ok := defs[name]
		if !ok {
			t.Errorf("Source does not define %s", name)
		} else if got != w {
			t.Errorf("Source defines %s %d, want %d", name, got, w)
		}
	}
	if !strings.Contains(Source, "0x45424f52504e4947ull") || MetaMagicValue != 0x45424f52504e4947 {
		t.Error("Source and MetaMagicValue disagree on the metadata magic")
	}
	if got := string(binary.LittleEndian.AppendUint64(nil, MetaMagicValue)); got != "GINPROBE" {
		t.Errorf("magic bytes %q", got)
	}
	for _, call := range []string{"ncclGinPut(", "ncclGinSignal(", "ncclGinFlush(", "ncclGinWaitSignal(", "ncclGinReadSignal(",
		"ncclGinBarrierSessionInitAllContexts(", "ncclGinBarrierSessionSync(", "ncclTeamLsa("} {
		if !strings.Contains(Source, call) {
			t.Errorf("Source does not call %s", strings.TrimSuffix(call, "("))
		}
	}
}

type fakeLinker struct {
	src, arch string
	err       error
}

func (f *fakeLinker) CompileAndLink(src, arch string, opts ...nvrtc.Option) ([]byte, error) {
	f.src, f.arch = src, arch
	if f.err != nil {
		return nil, f.err
	}
	return []byte("cubin"), nil
}

func TestBuild(t *testing.T) {
	l := &fakeLinker{}
	got, err := Build(l, "sm_89")
	if err != nil || string(got) != "cubin" || l.src != Source || l.arch != "sm_89" {
		t.Fatalf("Build = %q, %v; linker saw arch %q, source match %t", got, err, l.arch, l.src == Source)
	}
	bad := errors.New("unresolved extern function")
	if _, err := Build(&fakeLinker{err: bad}, "sm_100a"); !errors.Is(err, bad) || !strings.Contains(err.Error(), "sm_100a") {
		t.Errorf("Build with failing linker: %v, want wrapped %v naming the arch", err, bad)
	}
	if _, err := Build(nil, "sm_89"); err == nil {
		t.Error("Build(nil) succeeded")
	}
}

func TestArgsValidate(t *testing.T) {
	good := Args{Comm: 1, Window: 1, Ops: OpsAll, Src: 0, Dst: 1, Words: 16, Timeout: time.Millisecond, OutWords: 1, Meta: 1}
	if err := good.validate(); err != nil {
		t.Fatalf("valid args: %v", err)
	}
	for _, tt := range []struct {
		name string
		edit func(*Args)
	}{
		{"nil comm", func(a *Args) { a.Comm = 0 }},
		{"nil out", func(a *Args) { a.OutWords = 0 }},
		{"nil meta", func(a *Args) { a.Meta = 0 }},
		{"nil window", func(a *Args) { a.Window = 0 }},
		{"zero words", func(a *Args) { a.Words = 0 }},
		{"too many words", func(a *Args) { a.Words = MaxWords + 1 }},
		{"same rank", func(a *Args) { a.Dst = a.Src }},
		{"no timeout", func(a *Args) { a.Timeout = 0 }},
		{"unknown op", func(a *Args) { a.Ops |= 0x40 }},
	} {
		a := good
		tt.edit(&a)
		if err := a.validate(); err == nil {
			t.Errorf("%s: validate accepted %+v", tt.name, a)
		}
	}
}
