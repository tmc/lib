package lower

import (
	"slices"
	"strings"
	"testing"

	cudaroofline "github.com/tmc/lib/nvidia/x/obs/diag"
)

// TestCostConstantsLabeled checks that every constant the cost model uses
// is labeled with a basis and a note, under a name no other constant has.
func TestCostConstantsLabeled(t *testing.T) {
	seen := make(map[string]bool)
	for _, c := range CostConstants() {
		if err := c.Validate(); err != nil {
			t.Error(err)
		}
		if seen[c.Name] {
			t.Errorf("two cost constants are named %s", c.Name)
		}
		seen[c.Name] = true
	}
}

func TestCostConstantValidate(t *testing.T) {
	ok := CostConstant{"x", 1.1, cudaroofline.Unverified, "a note"}
	tests := []struct {
		name string
		edit func(*CostConstant)
		want string // error substring, or "" for none
	}{
		{"labeled", func(*CostConstant) {}, ""},
		{"measured", func(c *CostConstant) { c.Basis = cudaroofline.Measured }, ""},
		{"no name", func(c *CostConstant) { c.Name = "" }, "no name"},
		{"no value", func(c *CostConstant) { c.Value = 0 }, "not positive"},
		{"no basis", func(c *CostConstant) { c.Basis = "" }, "neither measured nor unverified"},
		{"unknown basis", func(c *CostConstant) { c.Basis = "guessed" }, "neither measured nor unverified"},
		{"no note", func(c *CostConstant) { c.Note = "" }, "no note"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := ok
			tt.edit(&c)
			err := c.Validate()
			if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
				t.Errorf("Validate() = %v, want %q", err, tt.want)
			}
		})
	}
}

// TestEstimateConstants checks that an estimate lists the constants that
// shaped it: the schedule factors it applied, the assumed launch
// overhead only when the config gave none, and no bandwidth factor for
// bytes priced at L2.
func TestEstimateConstants(t *testing.T) {
	base := CostConfig{Ceiling: cudaroofline.Ceiling{PeakMemoryGBps: 100, PeakTFLOPS: 1}, LaunchNs: 1000}
	names := func(cs []CostConstant) []string {
		var out []string
		for _, c := range cs {
			out = append(out, c.Name)
		}
		return out
	}
	tests := []struct {
		name string
		plan *Plan
		edit func(*CostConfig)
		want []string
	}{
		{"plain", rowPlan(1, false), func(*CostConfig) {}, nil},
		{"clustered", rowPlan(1, true), func(*CostConfig) {}, []string{"row.cluster.bandwidth"}},
		{"assumed launch", rowPlan(1, true), func(c *CostConfig) { c.LaunchNs = 0 }, []string{"row.cluster.bandwidth", "launch_ns"}},
		{"clustered at L2", rowPlan(1, true), func(c *CostConfig) { c.Replay, c.L2Bytes, c.L2GBps = true, 24<<20, 400 }, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := base
			tt.edit(&cfg)
			est, err := tt.plan.EstimateKernels(cfg)
			if err != nil {
				t.Fatal(err)
			}
			if got := names(est[0].Constants); !slices.Equal(got, tt.want) {
				t.Errorf("constants %q, want %q", got, tt.want)
			}
		})
	}
}
