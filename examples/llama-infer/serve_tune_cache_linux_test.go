//go:build linux && !tpu

package main

import (
	"cmp"
	"context"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// TestServeTuneCacheReuse checks the disk cache of tuned plans end to end:
// a step built over a cache another step filled picks the same algorithms
// and computes the same logits; a cached algorithm the heuristic does not
// propose again is still reused; and a corrupt cache falls back to a fresh
// search instead of failing the step.
func TestServeTuneCacheReuse(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	dir := t.TempDir()
	t.Setenv("LLAMA_SERVE_TUNE_CACHE_DIR", dir)
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	newStep := func() *serveStep {
		t.Helper()
		s, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 8)
		if err != nil {
			t.Fatal(err)
		}
		if !s.runtimeSnapshot.Compiler.CUBLASLtAutotune {
			s.close()
			t.Skip("autotuning is off")
		}
		if got := s.tuneCacheDir(); got != dir {
			s.close()
			t.Fatalf("tune cache dir %q, want %q", got, dir)
		}
		return s
	}
	// logits runs the lm-head plan at the widest output width on a fixed
	// input and returns its output.
	logits := func(s *serveStep) (out []float32, m int) {
		t.Helper()
		widths := mega.PadWidths(serveOutputRows)
		m = widths[len(widths)-1]
		p := s.headP[m]
		err := s.dev.WithContext(func() error {
			if err := s.normX.CopyFromHostAsync(serveTuneInputBF16(s.normX.Len(), rand.New(rand.NewPCG(5, 6))), s.stream); err != nil {
				return err
			}
			d := s.logits.Slice(0, p.m*p.n)
			if err := d.MemsetAsync(0, s.stream); err != nil {
				return err
			}
			if err := s.gemm(p, s.normX.Ptr(), s.lmHead, d.Ptr()); err != nil {
				return err
			}
			if err := s.stream.Synchronize(context.Background()); err != nil {
				return err
			}
			out = make([]float32, p.m*p.n)
			return d.CopyToHost(out)
		})
		if err != nil {
			t.Fatal(err)
		}
		return out, m
	}
	type choice struct {
		name string
		m    int
		algo cublaslt.MatmulAlgo
	}
	choices := func(s *serveStep) []choice {
		var c []choice
		for _, g := range []struct {
			name  string
			plans map[int]*servePlan
		}{{"qkv", s.qkvP}, {"o", s.oP}, {"gate-up", s.guP}, {"down", s.downP}, {"lm-head", s.headP}} {
			for m, p := range g.plans {
				c = append(c, choice{g.name, m, p.algo})
			}
		}
		slices.SortFunc(c, func(a, b choice) int {
			return cmp.Or(cmp.Compare(a.name, b.name), cmp.Compare(a.m, b.m))
		})
		return c
	}

	fresh := newStep()
	files, _ := filepath.Glob(filepath.Join(dir, "*.json"))
	if len(files) == 0 {
		fresh.close()
		t.Fatal("a fresh search saved nothing")
	}
	freshChoices := choices(fresh)
	freshLogits, m := logits(fresh)
	if err := fresh.close(); err != nil {
		t.Fatal(err)
	}

	cached := newStep()
	defer cached.close()
	if got := choices(cached); !slices.Equal(got, freshChoices) {
		t.Errorf("cached step chose differently from the fresh one")
	}
	cachedLogits, _ := logits(cached)
	if !serveTuneAgrees(freshLogits, cachedLogits, tunedPlansTolerance[false]) {
		t.Errorf("lm-head output with cached plans disagrees with fresh plans beyond %g", tunedPlansTolerance[false])
	}
	n := len(freshLogits) / m
	if a, b := argmax(freshLogits[:n]), argmax(cachedLogits[:n]); a != b {
		t.Errorf("first row argmax %d with fresh plans, %d with cached plans", a, b)
	}

	// A cached algorithm the heuristic leaves out this time is checked
	// with cuBLASLt and reused.
	reused := 0
	err = cached.dev.WithContext(func() error {
		host := cached.tuneHost()
		for _, p := range cached.headP {
			if p.algo.Data == p.candidates[0].Algo.Data && len(p.candidates) > 1 {
				p.algo = p.candidates[1].Algo
			}
			entry := serveTuneCacheEntry{Key: host.key(p.m, p.n, p.k, p.fp8, p.accumulate, p.splitK, true), AlgoData: p.algo.Data}
			saved := p.candidates
			p.candidates = slices.DeleteFunc(slices.Clone(saved), func(c cublaslt.MatmulHeuristicResult) bool { return c.Algo.Data == p.algo.Data })
			c, found, err := cached.cachedCandidate(p, entry)
			p.candidates = saved
			if err != nil {
				return err
			}
			if !found || c.Algo.Data != p.algo.Data {
				t.Errorf("lm-head at %d rows: cached algorithm absent from the heuristic's list was not reused", p.m)
			}
			reused++
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if reused == 0 {
		t.Fatal("no lm-head plan checked")
	}

	// Corrupt every entry: the next step searches again and still builds.
	for _, f := range files {
		if err := os.WriteFile(f, []byte("{corrupt"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	recovered := newStep()
	defer recovered.close()
	if got := choices(recovered); len(got) != len(freshChoices) {
		t.Errorf("step over a corrupt cache has %d plans, want %d", len(got), len(freshChoices))
	}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil || string(b) == "{corrupt" {
			t.Errorf("%s: corrupt entry was not replaced by a fresh search (err %v)", filepath.Base(f), err)
			break
		}
	}
}

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
