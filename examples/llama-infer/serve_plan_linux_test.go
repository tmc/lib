//go:build linux && !tpu

package main

import (
	"context"
	"math"
	"math/rand/v2"
	"os"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	cublasltx "github.com/tmc/lib/nvidia/x/cuda/cublaslt"
)

// TestServeGateUpUnsplit checks that no gate and up plan splits the k
// dimension.
func TestServeGateUpUnsplit(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	if strings.EqualFold(os.Getenv("LLAMA_SERVE_DTYPE"), "fp8") {
		cfg.Precision = "fp8"
	}
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	if len(step.guP) == 0 {
		t.Fatal("no gate and up plans")
	}
	for m, p := range step.guP {
		var splits int32
		if _, err := cublaslt.MatmulAlgoConfigGetAttribute(&p.algo, cublaslt.AlgoConfigSplitkNum, unsafe.Pointer(&splits), uint(unsafe.Sizeof(splits))); err != nil {
			t.Fatalf("%d rows: %v", m, err)
		}
		if splits != 1 {
			t.Errorf("%d rows: gate and up plan splits k %d ways", m, splits)
		}
	}
}

// TestServeGateUpPersistent checks that, where the device has persisting
// L2, the step's stream asks the L2 cache to keep the gate and up
// projections.
func TestServeGateUpPersistent(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	max, err := eng.dev.Attribute(driver.DevAttrMaxPersistingL2CacheSize)
	if err != nil {
		t.Fatal(err)
	}
	if max == 0 {
		t.Skip("device has no persisting L2")
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	var v driver.LaunchAttributeValue
	err = step.dev.WithContext(func() error {
		var err error
		v.Data, err = step.stream.Raw().Attribute(int32(driver.LaunchAttributeAccessPolicyWindow))
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	w := v.AccessPolicyWindow()
	if w.BasePtr != uintptr(step.gu.Ptr()) || w.NumBytes == 0 || w.HitRatio <= 0 || w.HitProp != driver.AccessPropertyPersisting {
		t.Errorf("stream access policy %+v, want persisting lines of the gate and up projections at %#x", *w, step.gu.Ptr())
	}
}

// TestServeFP8PlansUnsplit checks that no candidate of any fp8 plan
// splits the k dimension, so that autotuning cannot pick one.
func TestServeFP8PlansUnsplit(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	t.Setenv("LLAMA_SERVE_DTYPE", "fp8")
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "fp8"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	if !step.fp8 {
		t.Fatal("step is not fp8")
	}
	plans := 0
	for name, ps := range map[string]map[int]*servePlan{"qkv": step.qkvP, "o": step.oP, "gate-up": step.guP, "down": step.downP, "lm-head": step.headP} {
		for m, p := range ps {
			plans++
			for i, c := range p.candidates {
				ac, err := cublasltx.AlgoConfigOf(&c.Algo)
				if err != nil {
					t.Fatalf("%s at %d rows, candidate %d: %v", name, m, i, err)
				}
				if ac.SplitK > 1 || ac.ReductionScheme != cublaslt.ReductionSchemeNone {
					t.Errorf("%s at %d rows, candidate %d splits k %d ways, reduction %v", name, m, i, ac.SplitK, ac.ReductionScheme)
				}
			}
		}
	}
	if plans == 0 {
		t.Fatal("no fp8 plans")
	}
}

// TestServeFP8TuningKeepsOutput checks that what autotuning chooses does
// not change what an fp8 step computes. It seeds the tuning cache with a
// non-default candidate for every plan, a split-k one where the plan has
// one, as a cache written by another process could hold, and compares the
// logits of prompts of several widths, and of the decode steps after them,
// bit for bit with a step that uses the default algorithms.
func TestServeFP8TuningKeepsOutput(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	t.Setenv("LLAMA_SERVE_DTYPE", "fp8")
	cacheDir := t.TempDir()
	t.Setenv("LLAMA_SERVE_TUNE_CACHE_DIR", cacheDir)
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}

	r := rand.New(rand.NewPCG(3, 4))
	var prompts [][]int32
	for _, n := range []int{75, 120, 310, 500} {
		ids := []int32{int32(cfg.BOSTokenID)}
		for len(ids) < n {
			ids = append(ids, int32(1000+r.IntN(30000)))
		}
		prompts = append(prompts, ids)
	}
	const decode = 4
	plans := func(s *serveStep) map[string]map[int]*servePlan {
		return map[string]map[int]*servePlan{"qkv": s.qkvP, "o": s.oP, "gate-up": s.guP, "down": s.downP, "lm-head": s.headP}
	}
	// logits runs every prompt and decode steps after it on a step built
	// with autotuning on or off and returns the bits of each step's
	// logits. seed, if non-nil, sees the step before it closes.
	logits := func(tune bool, seed func(*serveStep)) [][]uint32 {
		t.Setenv("LLAMA_SERVE_AUTOTUNE", map[bool]string{false: "0", true: "1"}[tune])
		step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 1)
		if err != nil {
			t.Fatal(err)
		}
		defer step.close()
		if !step.fp8 {
			t.Fatal("step is not fp8")
		}
		if err := step.setScaleLogits(true); err != nil {
			t.Fatal(err)
		}
		V := step.cfg.VocabSize
		host := make([]float32, V)
		var out [][]uint32
		read := func() {
			if err := eng.dev.WithContext(func() error { return step.logits.Slice(0, V).CopyToHost(host) }); err != nil {
				t.Fatal(err)
			}
			bits := make([]uint32, V)
			for i, v := range host {
				bits[i] = math.Float32bits(v)
			}
			out = append(out, bits)
		}
		for _, ids := range prompts {
			rows := make([]serveRow, len(ids))
			for j, tok := range ids {
				rows[j] = serveRow{token: tok, pos: j}
			}
			o, err := step.run(context.Background(), rows, []int{len(rows) - 1})
			if err != nil {
				t.Fatal(err)
			}
			read()
			for j := range decode {
				if o, err = step.run(context.Background(), []serveRow{{token: o[0], pos: len(ids) + j}}, []int{0}); err != nil {
					t.Fatal(err)
				}
				read()
			}
		}
		if seed != nil {
			seed(step)
		}
		return out
	}

	seeded, split := 0, 0
	want := logits(false, func(s *serveStep) {
		host := s.tuneHost()
		for name, ps := range plans(s) {
			for m, p := range ps {
				if len(p.candidates) < 2 {
					continue
				}
				pick, splits := len(p.candidates)-1, false
				for i, c := range p.candidates {
					ac, err := cublasltx.AlgoConfigOf(&c.Algo)
					if err != nil {
						t.Fatalf("%s at %d rows, candidate %d: %v", name, m, i, err)
					}
					if ac.SplitK > 1 {
						pick, splits = i, true
					}
				}
				if splits {
					split++
				}
				c := p.candidates[pick]
				entry := serveTuneCacheEntry{
					Key:           host.key(p.m, p.n, p.k, p.fp8, p.accumulate, p.splitK, false),
					AlgoData:      c.Algo.Data,
					WorkspaceSize: c.WorkspaceSize,
				}
				if err := saveServeTuneCache(s.tuneCacheDir(), entry); err != nil {
					t.Fatal(err)
				}
				seeded++
			}
		}
	})
	if seeded == 0 {
		t.Fatal("no plan has a non-default candidate to seed")
	}

	nonDefault := 0
	got := logits(true, func(s *serveStep) {
		for _, ps := range plans(s) {
			for _, p := range ps {
				if len(p.candidates) > 1 && p.algo.Data != p.candidates[0].Algo.Data {
					nonDefault++
				}
			}
		}
	})
	t.Logf("seeded %d plans, %d with a split-k candidate; the tuned step uses a non-default algorithm in %d", seeded, split, nonDefault)
	if nonDefault == 0 {
		t.Fatal("the tuned step uses only default algorithms, so the check compares nothing")
	}
	for i := range want {
		prompt, j := i/(decode+1), i%(decode+1)
		diff := 0
		for k := range want[i] {
			if want[i][k] != got[i][k] {
				diff++
			}
		}
		if diff > 0 {
			t.Errorf("prompt of %d tokens, step %d: %d of %d logits differ from the default algorithms'", len(prompts[prompt]), j, diff, len(want[i]))
		}
	}
}
