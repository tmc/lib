package cudalower

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph"
)

// TestSelectSchedulesUnprobed checks that a schedule depending on a feature
// the configured target was never probed for is an error, not a schedule
// without the feature, and that a schedule not depending on it is chosen
// as before.
func TestSelectSchedulesUnprobed(t *testing.T) {
	compile := func(build func(b *Builder) egraph.Id) *Plan {
		t.Helper()
		b := NewBuilder()
		e, err := Optimize(b.G, build(b))
		if err != nil {
			t.Fatal(err)
		}
		p, err := Compile(e, "k", BF16)
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	tile := func(rows int) func(b *Builder) egraph.Id {
		return func(b *Builder) egraph.Id {
			return b.MatMul(b.Input("x", BF16, rows, 256), b.Input("w", BF16, 256, 256))
		}
	}
	row := func(b *Builder) egraph.Id {
		return b.Cast(BF16, b.RMSNorm(b.Input("x", F32, 4, 4096), b.Input("w", F32, 4096), 4096, 1e-5))
	}
	ceiling := cudaroofline.Ceiling{PeakMemoryGBps: 1000, PeakTFLOPS: 100}
	tests := []struct {
		name    string
		build   func(b *Builder) egraph.Id
		cfg     CostConfig
		wantErr string // "" means no error
		want    bool   // TileGEMM.WGMMA or RowKernel.Cluster
	}{
		{"tile/ceiling_only", tile(128), CostConfig{Ceiling: ceiling}, "never probed for wgmma", false},
		{"tile/unprobed", tile(128), CostConfig{Device: "sm_130a", Ceiling: ceiling}, "target sm_130a was never probed for wgmma", false},
		{"tile/sm_90a", tile(128), CostConfig{Device: "sm_90a", Ceiling: ceiling}, "", true},
		{"tile/sm_89", tile(128), CostConfig{Device: "sm_89", Ceiling: ceiling}, "", false},
		// Under 64 rows no target has a wgmma schedule, so none is asked.
		{"tile/narrow_unprobed", tile(32), CostConfig{Device: "sm_130a", Ceiling: ceiling}, "", false},
		{"row/ceiling_only", row, CostConfig{Ceiling: ceiling}, "never probed for cluster", false},
		{"row/unprobed", row, CostConfig{Device: "sm_130a", Ceiling: ceiling}, "target sm_130a was never probed for cluster", false},
		{"row/sm_90", row, CostConfig{Device: "sm_90", Ceiling: ceiling}, "", true},
		{"row/sm_89", row, CostConfig{Device: "sm_89", Ceiling: ceiling}, "", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			p := compile(tt.build)
			if len(p.Kernels) != 1 || p.Kernels[0].Tile == nil && p.Kernels[0].Row == nil {
				t.Fatalf("kernels = %+v, want one TileGEMM or RowKernel", p.Kernels)
			}
			err := p.SelectSchedules(tt.cfg)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("SelectSchedules = %v, want error containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("SelectSchedules: %v", err)
			}
			k := p.Kernels[0]
			var got bool
			if k.Tile != nil {
				got = k.Tile.WGMMA
			} else {
				got = k.Row.Cluster
			}
			if got != tt.want {
				t.Errorf("feature schedule = %t, want %t", got, tt.want)
			}
		})
	}
}

// TestUMMATarget checks that a target never probed for tcgen05 is an
// error, for UMMATarget and for CompileFor, rather than a target without it.
func TestUMMATarget(t *testing.T) {
	tests := []struct {
		target  string
		want    bool
		wantErr bool
	}{
		{"", false, false},
		{"sm_100a", true, false},
		{"sm_103a", true, false},
		{"sm_90a", false, false},
		{"sm_121a", false, false},
		{"sm_130a", false, true},
		{"GB300", false, true}, // a product, not an nvcc -arch value
	}
	b := NewBuilder()
	e, err := Optimize(b.G, b.MatMul(b.Input("x", BF16, 4, 256), b.Input("w", BF16, 256, 256)))
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range tests {
		got, err := UMMATarget(tt.target)
		if (err != nil) != tt.wantErr || got != tt.want {
			t.Errorf("UMMATarget(%q) = %t, %v; want %t, error %t", tt.target, got, err, tt.want, tt.wantErr)
		}
		if _, err := CompileFor(e, "g", F32, tt.target); (err != nil) != tt.wantErr {
			t.Errorf("CompileFor(%q) error = %v, want error %t", tt.target, err, tt.wantErr)
		}
	}
}
