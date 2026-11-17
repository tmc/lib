package main

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/shape/rope"
)

// TestTopologyRopeInvFreq checks that RopeInvFreq applies the rope_scaling
// block of a 1B checkpoint config (testdata/rope_scaling_1b.json).
func TestTopologyRopeInvFreq(t *testing.T) {
	b, err := os.ReadFile("testdata/rope_scaling_1b.json")
	if err != nil {
		t.Fatal(err)
	}
	var rs RopeScaling
	if err := json.Unmarshal(b, &rs); err != nil {
		t.Fatal(err)
	}
	topo := &Topology{HeadDim: 64, RopeTheta: 500000, RopeScaling: &rs}
	got, err := topo.RopeInvFreq()
	if err != nil {
		t.Fatal(err)
	}
	want, err := rope.InvFreq(500000, 64)
	if err != nil {
		t.Fatal(err)
	}
	rope.Smooth{Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192}.Scale(want)
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Errorf("inv_freq[%d] = %g, want %g", i, got[i], want[i])
		}
	}
}

// TestTopologyRopeInvFreqRefusesOtherTypes checks that a scaling type
// package rope does not implement is refused, even when it carries the
// fields of one it does.
func TestTopologyRopeInvFreqRefusesOtherTypes(t *testing.T) {
	for _, kind := range []string{"yarn", "linear", "dynamic", "longrope"} {
		topo := &Topology{HeadDim: 64, RopeTheta: 500000,
			RopeScaling: &RopeScaling{RopeType: kind, Factor: 4, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPositionEmbeddings: 8192}}
		if inv, err := topo.RopeInvFreq(); err == nil {
			t.Errorf("rope_type %q: got %d frequencies, want an error", kind, len(inv))
		}
	}
}

// TestPopulateExecutorRefusesUnsupportedRope checks that a checkpoint
// whose rope scaling cannot be computed fails to load instead of running
// with unscaled frequencies.
func TestPopulateExecutorRefusesUnsupportedRope(t *testing.T) {
	topo := &Topology{HeadDim: 64, RopeTheta: 500000,
		RopeScaling: &RopeScaling{RopeType: "yarn", Factor: 4, OriginalMaxPositionEmbeddings: 8192}}
	exec := &LayerExecutor{}
	if err := populateExecutorWeightsFromBindings(exec, topo, nil, nil); err == nil {
		t.Errorf("populated executor with %d unscaled frequencies, want an error", len(exec.RopeInvFreq))
	}
}
