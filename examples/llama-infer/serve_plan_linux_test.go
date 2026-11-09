//go:build linux && !tpu

package main

import (
	"os"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cublasltx"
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
