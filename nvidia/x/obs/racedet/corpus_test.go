package racedet

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// A corpusCase is a paired-source kernel in testdata/corpus: a seeded race
// when launched with fixed = 0, and its fixed twin with fixed = 1.
type corpusCase struct {
	name  string // file and kernel name
	smem  int    // dynamic shared memory bytes
	notes string
}

var corpusCases = []corpusCase{
	{name: "positive", smem: 256, notes: "write then read, no barrier"},
	{name: "doublebuf", smem: 512, notes: "double-buffered stage swap without its barrier"},
	{name: "reduce", smem: 256, notes: "reduction tree, last barrier skipped"},
	{name: "warpww", smem: 256, notes: "two lanes of one warp write a word"},
}

const corpusBlock = 64

// corpusSrc returns testdata/corpus/name.cu with corpus.h pasted in, and
// with prefix before it.
func corpusSrc(t *testing.T, name, prefix string) string {
	t.Helper()
	dir := filepath.Join("testdata", "corpus")
	h, err := os.ReadFile(filepath.Join(dir, "corpus.h"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(dir, name+".cu"))
	if err != nil {
		t.Fatal(err)
	}
	src := strings.Replace(string(b), `#include "corpus.h"`, string(h), 1)
	if src == string(b) {
		t.Fatalf("%s.cu does not include corpus.h", name)
	}
	return prefix + src
}

// verdict is an engine's account of a corpus launch: whether it races,
// and in which CTAs. The engines' race sets differ in granularity
// (detsched reports one race per pair of sites, CheckHazards one per
// racing access) and, between unordered accesses, in conflict kind, so
// the comparison is at this level.
type verdict struct {
	racy bool
	ctas []int
	copy bool // a race involves an async copy
}

func (v verdict) String() string {
	if !v.racy {
		return "clean"
	}
	s := fmt.Sprintf("racy in CTAs %v", v.ctas)
	if v.copy {
		s += " (copy)"
	}
	return s
}

func verdictOf(races []Race) verdict {
	var v verdict
	for _, r := range races {
		v.racy = true
		v.copy = v.copy || r.Copy
		if !slices.Contains(v.ctas, r.CTA) {
			v.ctas = append(v.ctas, r.CTA)
		}
	}
	slices.Sort(v.ctas)
	return v
}

func (v verdict) equal(w verdict) bool {
	return v.racy == w.racy && slices.Equal(v.ctas, w.ctas)
}

// corpusHazard runs a corpus kernel under CheckHazards, with every raw
// shared memory access checked where the compiler is clang.
func corpusHazard(t *testing.T, src string, smem int, flags []string, args ...hostemu.Arg) []Race {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	rep, err := hostemu.CheckHazards(ctx, src, hostemu.Launch{
		Grid:        hostemu.Dim3{X: 1},
		Block:       hostemu.Dim3{X: corpusBlock},
		SharedBytes: smem,
		Flags:       flags,
	}, args...)
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("CheckHazards: %v", err)
	}
	if rep.Coverage.SharedWriteBytes+rep.Coverage.CopyWriteBytes == 0 {
		t.Fatalf("CheckHazards tracked no shared memory writes: %+v", rep.Coverage)
	}
	var out []Race
	for _, h := range rep.Races() {
		r, err := FromHazard(h)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, r)
	}
	return out
}

// corpusDet runs a corpus kernel under detsched with seeds 1 to 5, which
// must agree, and returns seed 1's races.
func corpusDet(t *testing.T, w *hostemu.DetWorker, smem, fixed int) []Race {
	t.Helper()
	var first verdict
	var races []Race
	for seed := uint64(1); seed <= 5; seed++ {
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		res, err := w.Run(ctx, hostemu.DetLaunch{
			Grid:        hostemu.Dim3{X: 1},
			Block:       hostemu.Dim3{X: corpusBlock},
			SharedBytes: smem,
			UseSeed:     true,
			Seed:        seed,
			Scalars:     []uint64{uint64(fixed)},
			Buffers:     [][]byte{make([]byte, 4*corpusBlock)},
		})
		cancel()
		if err != nil {
			t.Fatalf("seed %d: %v", seed, err)
		}
		if res.Status != hostemu.DetOK {
			t.Fatalf("seed %d: status %v", seed, res.Status)
		}
		got := fromDetAll(t, res.Hazards, FromDet)
		if seed == 1 {
			first, races = verdictOf(got), got
		} else if v := verdictOf(got); !v.equal(first) {
			t.Fatalf("seed %d: %v, seed 1: %v", seed, v, first)
		}
	}
	return races
}

func compileCorpusDet(t *testing.T, name string, mutate int) *hostemu.DetWorker {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	k := hostemu.DetKernel{
		Source:     corpusSrc(t, name, "#define EG_DET 1\n"),
		KernelName: name,
		Buffers:    []hostemu.DetBufferSpec{{Name: "out", CType: "float"}},
		Scalars:    []hostemu.DetScalarSpec{{Name: "fixed", CType: "int"}},
	}
	if mutate != 0 {
		k.Flags = []string{fmt.Sprintf("-DCORPUS_MUTATE=%d", mutate)}
	}
	w, err := hostemu.CompileDetWorker(ctx, t.TempDir(), k)
	if errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("CompileDetWorker: %v", err)
	}
	t.Cleanup(func() { w.Close() })
	return w
}

// TestCorpus runs each corpus pair under CheckHazards and detsched. The
// two engines must agree; the seeded kernel must race and its fixed twin
// must not. With -DCORPUS_MUTATE=1, which removes the fixing barrier,
// every fixed twin must race. Divergences are listed per case with each
// engine's verdict.
func TestCorpus(t *testing.T) {
	hostCompile(t)
	for _, c := range corpusCases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			src := corpusSrc(t, c.name, "")
			for _, mutate := range []int{0, 1} {
				w := compileCorpusDet(t, c.name, mutate)
				flags := []string{fmt.Sprintf("-DCORPUS_MUTATE=%d", mutate)}
				for _, fixed := range []int{0, 1} {
					if mutate == 1 && fixed == 0 {
						continue
					}
					hz := verdictOf(corpusHazard(t, src, c.smem, flags,
						hostemu.ZeroBufferArg("out", "float", 4*corpusBlock), hostemu.IntArg(fixed)))
					det := verdictOf(corpusDet(t, w, c.smem, fixed))
					wantRacy := fixed == 0 || mutate == 1
					t.Logf("CORPUS_MUTATE=%d fixed=%d: CheckHazards %v, detsched %v", mutate, fixed, hz, det)
					if !hz.equal(det) {
						t.Errorf("CORPUS_MUTATE=%d fixed=%d: engines diverge: CheckHazards %v, detsched %v", mutate, fixed, hz, det)
					}
					if hz.racy != wantRacy || det.racy != wantRacy {
						t.Errorf("CORPUS_MUTATE=%d fixed=%d: CheckHazards %v, detsched %v; want racy=%v", mutate, fixed, hz, det, wantRacy)
					}
				}
			}
		})
	}
}

// TestCorpusPrefetch records CheckHazards' dynamic answer to the
// prefetch-copy pair in testdata/corpus/prefetch_host.cu: a mainloop
// whose guarded prefetch of the next stage is not issued on its last
// iteration has no race with the epilogue's read, and the twin without
// the guard has a copy race. -DCORPUS_MUTATE=1 drops the guard from the
// guarded kernel. The pair has no device twin: Instrument does not hook
// bulk copies.
func TestCorpusPrefetch(t *testing.T) {
	hostCompile(t)
	const n = 4
	src := corpusSrc(t, "prefetch_host", "")
	in := make([]byte, 4*32*(n+1))
	for _, tt := range []struct {
		mutate, fixed int
		racy          bool
	}{
		{0, 1, false},
		{0, 0, true},
		{1, 1, true},
	} {
		races := corpusHazard(t, src, 2*32*4, []string{fmt.Sprintf("-DCORPUS_MUTATE=%d", tt.mutate)},
			hostemu.BufferArg("in", "uint32_t", in), hostemu.ZeroBufferArg("out", "uint32_t", 4*corpusBlock),
			hostemu.IntArg(n), hostemu.IntArg(tt.fixed))
		v := verdictOf(races)
		t.Logf("CORPUS_MUTATE=%d guarded=%d: %v", tt.mutate, tt.fixed, v)
		if v.racy != tt.racy || v.racy && !v.copy {
			t.Errorf("CORPUS_MUTATE=%d guarded=%d: %v, want racy=%v with a copy", tt.mutate, tt.fixed, v, tt.racy)
		}
		if v.racy {
			t.Logf("first race:\n%s", races[0])
		}
	}
}

// traceCounts returns the accesses and barrier returns in tr.
func traceCounts(tr *Trace) (accesses, bars int) {
	for _, e := range tr.Events {
		if e.Kind == Bar {
			bars++
		} else {
			accesses++
		}
	}
	return accesses, bars
}

// checkTwinTrace reports a fixed twin's trace that cannot back a clean
// verdict: a corpus twin differs from its seeded kernel only by
// FIX_SYNC, so it must trace the same accesses, at least one, and at
// least one more barrier return from every thread.
func checkTwinTrace(seeded, fixed *Trace) error {
	sa, sb := traceCounts(seeded)
	fa, fb := traceCounts(fixed)
	if sa == 0 || fa != sa || fb <= sb || (fb-sb)%corpusBlock != 0 {
		return fmt.Errorf("fixed twin traced %d accesses and %d barrier returns, seeded kernel %d and %d: want the same accesses, at least one, and more barrier returns by a multiple of %d",
			fa, fb, sa, sb, corpusBlock)
	}
	return nil
}

// TestCheckTwinTrace checks that checkTwinTrace refuses an empty twin
// trace and one without its fixing barrier.
func TestCheckTwinTrace(t *testing.T) {
	tr := func(acc, barRounds int) *Trace {
		x := &Trace{Grid: Dim3{1, 1, 1}, Block: Dim3{corpusBlock, 1, 1}}
		for i := range acc {
			x.Events = append(x.Events, Event{Kind: Store, Thread: i % corpusBlock, Size: 4})
		}
		for range barRounds * corpusBlock {
			x.Events = append(x.Events, Event{Kind: Bar})
		}
		return x
	}
	tests := []struct {
		name          string
		seeded, fixed *Trace
		ok            bool
	}{
		{"twin", tr(2, 0), tr(2, 1), true},
		{"twin, seeded has barriers", tr(576, 0), tr(576, 4), true},
		{"empty twin", tr(2, 0), tr(0, 0), false},
		{"both empty", tr(0, 0), tr(0, 1), false},
		{"no fixing barrier", tr(2, 0), tr(2, 0), false},
		{"partial barrier", tr(2, 0), &Trace{Events: append(tr(2, 0).Events, Event{Kind: Bar})}, false},
		{"lost accesses", tr(4, 0), tr(2, 1), false},
	}
	for _, tt := range tests {
		if err := checkTwinTrace(tt.seeded, tt.fixed); (err == nil) != tt.ok {
			t.Errorf("%s: %v, want ok=%v", tt.name, err, tt.ok)
		}
	}
}
