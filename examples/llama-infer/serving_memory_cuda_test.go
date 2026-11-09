//go:build linux && !tpu

package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// memoryTestModel is large enough that the serve step's allocations, not
// allocation granularity, decide the bound, and its replicated embedding
// and lm_head (0.98 GiB) outweigh its sharded layers (0.24 GiB), so
// charging a rank half of all weights fails the tensor_parallel=2 bound.
var memoryTestModel = ModelConfig{
	VocabSize:         128256,
	HiddenSize:        2048,
	IntermediateSize:  8192,
	NumHiddenLayers:   2,
	NumAttentionHeads: 16,
	NumKeyValueHeads:  4,
	MaxSeqLen:         4096,
	RmsNormEps:        1e-5,
	RopeTheta:         500000,
}

// memoryTestConfig is the serving Config matching mc.
func memoryTestConfig(mc ModelConfig) Config {
	return Config{Dim: mc.HiddenSize, NumLayers: mc.NumHiddenLayers, NumHeads: mc.NumAttentionHeads, NumKVHeads: mc.NumKeyValueHeads, HeadDim: mc.HeadDim(), MaxSeqLen: mc.MaxSeqLen}
}

// checkServeStepFits checks that building a step left at least as much
// free memory on every device in mem as the sizing promised.
func checkServeStepFits(t *testing.T, mem []deviceMemory, slots int) {
	t.Helper()
	for _, m := range mem {
		d, err := cuda.NewDevice(m.Ordinal)
		if err != nil {
			t.Fatal(err)
		}
		free, err := deviceFree(d)
		_ = d.Close()
		if err != nil {
			t.Fatal(err)
		}
		promised := m.Free - m.Step - int64(slots)*m.PerSlot
		t.Logf("device %d: %v; %d slots leave %.3f GiB free, %.3f GiB above the sizing", m.Ordinal, m, slots,
			float64(free)/(1<<30), float64(free-promised)/(1<<30))
		if free < promised {
			t.Errorf("device %d: %d slots left %d bytes free, below the %d the sizing promised (Free %d - Step %d - %d*PerSlot %d)",
				m.Ordinal, slots, free, promised, m.Free, m.Step, slots, m.PerSlot)
		}
	}
}

func TestServingDeviceMemoryBoundsStepGPU(t *testing.T) {
	dev := requireNativeTPTestDevice(t)
	w := buildTPTestWeights(t, dev, nil, memoryTestModel)
	defer w.Free()
	engine := &ModelEngine{dev: dev, weights: w, mCfg: memoryTestModel}
	snapshot := defaultServeSettingsSnapshot()
	mem, release, err := servingDeviceMemory(engine, memoryTestConfig(memoryTestModel), snapshot)
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	const slots = 4
	step, err := newServeStepWithSettings(dev, nil, w, memoryTestModel, slots, snapshot)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	checkServeStepFits(t, mem, slots)
}

func TestServingDeviceMemoryBoundsTPStepGPU(t *testing.T) {
	dev := requireNativeTPTestDevice(t)
	w := buildTPTestWeights(t, dev, nil, memoryTestModel)
	defer w.Free()
	engine := &ModelEngine{dev: dev, weights: w, mCfg: memoryTestModel}
	snapshot := *defaultServeSettingsSnapshot()
	snapshot.Model.TensorParallel = 2
	mem, release, err := servingDeviceMemory(engine, memoryTestConfig(memoryTestModel), &snapshot)
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	const slots = 4
	tp, err := newServeTPStep(dev, nil, nil, w, memoryTestModel, slots, defaultServeSettingsSnapshot(), false)
	if err != nil {
		t.Fatal(err)
	}
	defer tp.closeAll()
	checkServeStepFits(t, mem, slots)
}
