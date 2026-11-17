package mega_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// TestGeneratedWaitsBounded checks the device code this package generates
// with [stepwait.CheckWaits]: every polling loop must read a clock or
// count its polls.
func TestGeneratedWaitsBounded(t *testing.T) {
	cfg := mega.LlamaDecodeConfig{
		NumLayers:       2,
		BatchM:          4,
		HiddenDim:       32,
		IntermediateDim: 64,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         8,
		MaxSeqLen:       32,
		VocabSize:       48,
		RMSNormEps:      1e-5,
		RoPETheta:       10000.0,
	}
	llama, err := mega.LlamaDecodeSource(cfg, mega.LlamaDecodeOptions{EnableIKET: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name, src string
	}{
		{"LlamaDecodeSource", llama},
		{"FiniteWorkerSource", mega.FiniteWorkerSource()},
		{"StepLoopSource", mega.StepLoopSource()},
	} {
		if err := mega.CheckWaits(tt.src); err != nil {
			t.Errorf("%s: %v", tt.name, err)
		}
		n := len(mega.Waits(tt.src))
		t.Logf("%s: %d bounded waits", tt.name, n)
	}
	// The decode megakernel synchronizes its grid through stepwait's
	// barrier, so a scan that finds no wait in it is broken.
	if len(mega.Waits(llama)) == 0 {
		t.Error("LlamaDecodeSource: Waits found no polling loop")
	}
}
