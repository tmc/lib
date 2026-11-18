//go:build linux && !tpu

package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/driver"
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
//
// An integrated device's free memory is the host's: other processes and
// the page cache move it while the step builds, by more than the margin
// under test. There the check is instead that the step's tracked
// allocations, added is the net bytes tracker gained while it built, fit
// what the sizing charged for them: Step plus slots*PerSlot, less credit,
// the bytes the sizing counted as free because the step releases them.
// Free memory is only logged. The tracker sees the step's arenas, not
// driver-internal memory such as loaded modules; the log reports the free
// memory the step took beyond what it tracked.
func checkServeStepFits(t *testing.T, mem []deviceMemory, slots int, added, credit int64) {
	t.Helper()
	const gib = 1 << 30
	for _, m := range mem {
		d, err := cuda.NewDevice(m.Ordinal)
		if err != nil {
			t.Fatal(err)
		}
		integrated, err := d.Attribute(driver.DevAttrIntegrated)
		if err != nil {
			_ = d.Close()
			t.Fatal(err)
		}
		free, err := deviceFree(d)
		_ = d.Close()
		if err != nil {
			t.Fatal(err)
		}
		promised := m.Free - m.Step - int64(slots)*m.PerSlot
		t.Logf("device %d: %v; %d slots leave %.3f GiB free, %.3f GiB above the sizing", m.Ordinal, m, slots,
			float64(free)/gib, float64(free-promised)/gib)
		if integrated != 0 {
			if len(mem) != 1 {
				t.Fatalf("%d integrated devices: one tracker cannot divide the step's allocations among them", len(mem))
			}
			charged := m.Step + int64(slots)*m.PerSlot - credit
			t.Logf("device %d (integrated): step tracked %.3f GiB net, sizing charged %.3f GiB (Step %.3f + %d*PerSlot %.3f - released %.3f), %.3f GiB to spare; free memory fell %.3f GiB beyond the sizing point less tracked bytes (not asserted)",
				m.Ordinal, float64(added)/gib, float64(charged)/gib, float64(m.Step)/gib, slots, float64(m.PerSlot)/gib, float64(credit)/gib,
				float64(charged-added)/gib, float64(m.Free-credit-free-added)/gib)
			if added > charged {
				t.Errorf("device %d: the step's tracked allocations grew %d bytes, more than the %d the sizing charged (Step %d + %d*PerSlot %d - released %d)",
					m.Ordinal, added, charged, m.Step, slots, m.PerSlot, credit)
			}
			continue
		}
		if free < promised {
			t.Errorf("device %d: %d slots left %d bytes free, below the %d the sizing promised (Free %d - Step %d - %d*PerSlot %d)",
				m.Ordinal, slots, free, promised, m.Free, m.Step, slots, m.PerSlot)
		}
	}
}

func TestServingDeviceMemoryBoundsStepGPU(t *testing.T) {
	dev := requireNativeTPTestDevice(t)
	tracker := &cuda.Tracker{}
	w := buildTPTestWeights(t, dev, tracker, memoryTestModel)
	defer w.Free()
	engine := &ModelEngine{dev: dev, weights: w, mCfg: memoryTestModel}
	snapshot := defaultServeSettingsSnapshot()
	mem, release, err := servingDeviceMemory(engine, memoryTestConfig(memoryTestModel), snapshot)
	if err != nil {
		t.Fatal(err)
	}
	defer release()
	const slots = 4
	before := tracker.Reset()
	step, err := newServeStepWithSettings(dev, tracker, w, memoryTestModel, slots, snapshot)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	after, _ := tracker.Snapshot()
	checkServeStepFits(t, mem, slots, int64(after)-int64(before), 0)
}

func TestServingDeviceMemoryBoundsTPStepGPU(t *testing.T) {
	dev := requireNativeTPTestDevice(t)
	tracker := &cuda.Tracker{}
	w := buildTPTestWeights(t, dev, tracker, memoryTestModel)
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
	// tpDeviceMemory counts the unsharded weights as free: the step
	// releases them before it uploads rank 0.
	split := tpSplitWeights(w)
	before := tracker.Reset()
	tp, err := newServeTPStep(dev, nil, tracker, w, memoryTestModel, slots, defaultServeSettingsSnapshot(), false)
	if err != nil {
		t.Fatal(err)
	}
	defer tp.closeAll()
	after, _ := tracker.Snapshot()
	checkServeStepFits(t, mem, slots, int64(after)-int64(before), split.Replicated+split.Sharded)
}
