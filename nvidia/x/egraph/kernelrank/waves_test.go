package kernelrank_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// TestWaves checks that a launch's waves count its blocks against every
// block the device holds at once, SMs times resident blocks per SM, and
// not against the SMs alone.
func TestWaves(t *testing.T) {
	facts := kernelrank.LookupDeviceFacts(kernelrank.Device{Product: "NVIDIA GB10", Arch: "sm_121"})
	const sms = 48
	if facts.SMs.Value != sms {
		t.Fatalf("GB10 SM count %v, want %d", facts.SMs.Value, sms)
	}
	zero := 0
	for _, blocks := range []uint32{12, 48, 1 << 20} {
		c := kernelrank.Candidate{
			Launches: []kernelrank.Launch{{Kernel: "k", Count: 1, Grid: [3]uint32{blocks, 1, 1}, Block: [3]uint32{128, 1, 1},
				Registers: &zero, StaticShared: &zero, FrameBytes: &zero}},
			Work: kernelrank.Work{ScalarFLOPs: 1e9, Derivation: "test"},
		}
		f, err := kernelrank.Extract(facts, c, true)
		if err != nil {
			t.Fatalf("grid %d: %v", blocks, err)
		}
		l := f.Launches[0]
		if l.ResidentBlocks < 2 {
			t.Fatalf("an SM holds %d blocks of 128 threads; SMs and slots would agree", l.ResidentBlocks)
		}
		want := float64(blocks) / float64(sms*l.ResidentBlocks)
		if l.Waves != want || l.Fill != min(1, want) {
			t.Errorf("grid %d: waves %g fill %g, want %g and %g", blocks, l.Waves, l.Fill, want, min(1, want))
		}
	}
}
