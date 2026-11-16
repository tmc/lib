package attn

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

// TestLlamaRoPEInvFreq checks that ropeInvFreq, the table the CPU
// reference rotates by, is the inverse frequencies transformers computes:
// it is compared bit for bit with the golden tables of package rope's
// testdata, for each config whose head dimension the megakernel supports,
// with and without llama3 scaling. stress-rounding's band edges are
// factors float32 cannot hold.
func TestLlamaRoPEInvFreq(t *testing.T) {
	b, err := os.ReadFile("../../host/shape/rope/testdata/hf_llama3.json")
	if err != nil {
		t.Fatal(err)
	}
	var golden []struct {
		Name        string
		Theta       float64
		HeadDim     int `json:"head_dim"`
		Factor      float64
		Low, High   float64
		Orig        int
		Bits        []uint32
		DefaultBits []uint32 `json:"default_bits"`
	}
	if err := json.Unmarshal(b, &golden); err != nil {
		t.Fatal(err)
	}
	checked := 0
	for _, g := range golden {
		if g.HeadDim > 128 {
			continue
		}
		for _, scaled := range []bool{false, true} {
			cfg := Llama32_1BConfig()
			cfg.HeadDim = g.HeadDim
			cfg.HiddenSize = cfg.NumAttentionHeads * g.HeadDim
			cfg.RoPETheta = float32(g.Theta)
			cfg.RoPEScaling = LlamaRoPEScaling{}
			want := g.DefaultBits
			if scaled {
				cfg.RoPEScaling = LlamaRoPEScaling{Factor: g.Factor, LowFreqFactor: g.Low, HighFreqFactor: g.High, OrigMaxPos: g.Orig}
				want = g.Bits
			}
			got, err := cfg.ropeInvFreq()
			if err != nil {
				t.Fatalf("%s: %v", g.Name, err)
			}
			if len(got) != len(want) {
				t.Fatalf("%s: table has %d entries, want %d", g.Name, len(got), len(want))
			}
			for i := range got {
				if math.Float32bits(got[i]) != want[i] {
					t.Errorf("%s scaled=%v: pair %d is %g, transformers has %g", g.Name, scaled, i, got[i], math.Float32frombits(want[i]))
				}
			}
			checked++
		}
	}
	if checked != 8 {
		t.Fatalf("checked %d tables, want 8 (4 configs, scaled and not)", checked)
	}
}
