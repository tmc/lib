package main

import (
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

func TestPrefillWeightStaging(t *testing.T) {
	for _, enabled := range []bool{false, true} {
		p, err := buildEgraphPlans(&llama3_8B, false, egraphOptions{Profile: mustProfile(t, "GB10"), Attn: true, PrefillRows: -1, SMs: 48, StageWeights: enabled})
		if err != nil {
			t.Fatal(err)
		}
		seen := make(map[string]bool)
		for _, plan := range []*cudalower.Plan{p.pf.narrowIn, p.pf.narrowPost} {
			for _, k := range plan.Kernels {
				if k.MMA == nil {
					continue
				}
				var weight string
				for _, arg := range k.Args {
					switch arg {
					case "w_qkv", "w_o", "w_gu", "w_down":
						weight = arg
					}
				}
				if weight == "" || seen[weight] {
					t.Fatalf("unexpected projection arguments %v", k.Args)
				}
				seen[weight] = true
				want := enabled && weight != "w_o"
				if k.MMA.StageWeights != want {
					t.Errorf("%s staged=%v, want %v", weight, k.MMA.StageWeights, want)
				}
				shared := 34816
				if want {
					shared = 36864
				}
				if got := k.MMA.SharedBytes(); got != shared {
					t.Errorf("%s shared=%d, want %d", weight, got, shared)
				}
				if _, err := k.MMA.CUDA(); err != nil {
					t.Fatalf("%s: %v", weight, err)
				}
			}
		}
		if len(seen) != 4 {
			t.Fatalf("saw %d projections, want 4", len(seen))
		}
	}
}

// TestPrefillNarrowSMs checks that the narrow prefill plans split K over
// the SM count the options give, or else over the profile's, and that the
// decode skinny gemms choose their rows per block from the same count.
func TestPrefillNarrowSMs(t *testing.T) {
	tests := []struct {
		name string
		sms  int
		want int
	}{
		{"profile", 0, 48}, // GB10
		{"options", 20, 20},
	}
	for _, tt := range tests {
		p, err := buildEgraphPlans(&llama3_8B, false, egraphOptions{Profile: mustProfile(t, "GB10"), Attn: true, PrefillRows: -1, SMs: tt.sms})
		if err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		n := 0
		for _, plan := range []*cudalower.Plan{p.pf.narrowIn, p.pf.narrowPost} {
			for _, k := range plan.Kernels {
				if k.MMA == nil {
					continue
				}
				n++
				if k.MMA.SMs != tt.want {
					t.Errorf("%s: %s splits K over %d SMs, want %d", tt.name, k.MMA.Name, k.MMA.SMs, tt.want)
				}
			}
		}
		if n == 0 {
			t.Errorf("%s: no skinny mmas", tt.name)
		}
		n = 0
		for _, plan := range []*cudalower.Plan{p.attnIn, p.post, p.head} {
			for _, k := range plan.Kernels {
				if k.GEMM == nil {
					continue
				}
				n++
				if k.GEMM.SMs != tt.want {
					t.Errorf("%s: %s has %d SMs, want %d", tt.name, k.GEMM.Name, k.GEMM.SMs, tt.want)
				}
			}
		}
		if n == 0 {
			t.Errorf("%s: no skinny gemms", tt.name)
		}
	}
}
