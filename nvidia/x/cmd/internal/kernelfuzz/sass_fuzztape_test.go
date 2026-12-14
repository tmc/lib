package kernelfuzz

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/internal/nvdisasmoracle"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestSASSFuzzTargets(t *testing.T) {
	if len(SASSFuzzTargets) != len(nvdisasmoracle.EFlags) {
		t.Fatalf("got %d targets, want %d", len(SASSFuzzTargets), len(nvdisasmoracle.EFlags))
	}
	var prev uint32
	for i, arch := range SASSFuzzTargets {
		flags, ok := nvdisasmoracle.EFlagsFor(string(arch))
		if !ok || i > 0 && flags <= prev {
			t.Fatalf("target[%d] = %q with e_flags %#x, want increasing e_flags", i, arch, flags)
		}
		prev = flags
	}
}

func TestSASSDecodeArch(t *testing.T) {
	for _, arch := range SASSFuzzTargets {
		// A zero word reaches the invalid instruction check only with a
		// usable decoder. Exercise the other outcomes even on release builds.
		_, err := sass.Decode(string(arch), [16]byte{})
		missing := errors.Is(err, sass.ErrNoISATables)
		unsupported := errors.Is(err, cuda.ErrUnsupported)
		for _, tc := range []struct {
			err error
			ok  bool
		}{
			{nil, !unsupported},
			{errors.New("invalid instruction"), !unsupported},
			{cuda.ErrUnsupported, unsupported && !missing},
			{sass.ErrNoISATables, missing},
		} {
			if got := checkSASSDecodeArch(arch, tc.err); (got == nil) != tc.ok {
				t.Errorf("arch %s, decode error %v: got %v, want accepted=%t", arch, tc.err, got, tc.ok)
			}
		}
	}
}

func TestSASSFuzztapeHostProperties(t *testing.T) {
	t.Run("SeededCorpus", func(t *testing.T) {
		seeds := DefaultSASSSeeds(256)
		for i, seed := range seeds {
			tc := GenerateSASS(seed)
			if tc2 := GenerateSASS(seed); tc2 != tc {
				t.Fatalf("seed=%d: non-deterministic generation: %+v != %+v", i, tc2, tc)
			}
			if err := CheckSASSFuzzCase(tc); err != nil {
				t.Fatalf("seed=%d arch=%s kind=%s word=%s: %v", i, tc.Arch, tc.Kind, tc.Encoding, err)
			}
		}
	})

	t.Run("EdgeWordsAllTargets", func(t *testing.T) {
		edgeWords := EdgeSASSWords()
		validCtrl := sass.ControlCode{
			Stall:        3,
			Yield:        true,
			WriteBarrier: sass.NoBarrier,
			ReadBarrier:  sass.NoBarrier,
			WaitMask:     0x03,
		}
		for _, arch := range SASSFuzzTargets {
			for i, w := range edgeWords {
				tc := SASSFuzzCase{
					Arch:      arch,
					Encoding:  w,
					Control:   validCtrl,
					ValidCtrl: true,
					Kind:      "edge",
				}
				if err := CheckSASSFuzzCase(tc); err != nil {
					t.Fatalf("arch=%s edge[%d]=%s: %v", arch, i, w, err)
				}
			}
		}
	})

	t.Run("FailClosedUncalibratedAndEmptyArches", func(t *testing.T) {
		for i, w := range EdgeSASSWords() {
			if err := CheckSASSFailClosed(w.Bytes()); err != nil {
				t.Fatalf("edge[%d]=%s: %v", i, w, err)
			}
		}
	})
}

func TestSASSFuzztapeNvdisasmOracle(t *testing.T) {
	if os.Getenv("SASS_NVDISASM_ORACLE") != "1" {
		t.Skip("native qualification pending: SASS_NVDISASM_ORACLE=1 required")
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	nvdisasmPath := strings.TrimSpace(os.Getenv("SASS_NVDISASM_PATH"))
	seeds := DefaultSASSSeeds(32)
	words := make([]sass.Encoding, 0, len(seeds))
	for _, seed := range seeds {
		tape := fuzztape.New(seed)
		ctrl := GenerateSASSControlFromTape(tape, true)
		enc, _ := synthesizeSASSFromTape(tape, ctrl)
		words = append(words, enc)
	}

	res, err := RunNvdisasmControlOracle(ctx, nvdisasmPath, sass.SM121a, words)
	if err != nil {
		t.Fatalf("RunNvdisasmControlOracle(%s): %v", sass.SM121a, err)
	}
	if res.Disassembly == nil || res.Disassembly.Function("fuzz") == nil {
		t.Fatalf("RunNvdisasmControlOracle(%s): empty disassembly", sass.SM121a)
	}
}
