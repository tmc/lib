package plan

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	autotune "github.com/tmc/lib/nvidia/x/ir/rank"
)

// TestAutonomousFlightPipelineNeedsArch checks that the stages keyed by
// architecture refuse a config that names none, rather than assuming one.
func TestAutonomousFlightPipelineNeedsArch(t *testing.T) {
	t.Setenv("GPU_LOCKDIR", filepath.Join(t.TempDir(), "gpu-lock"))
	tests := []struct {
		name string
		set  func(*AutonomousPipelineConfig)
		want string
	}{
		{"ptxas loop", func(c *AutonomousPipelineConfig) { c.PTXASCompiler = &autonomousTestPTXASCompiler{} }, "ptxas loop needs the device's arch"},
		{"fleet surrogate", func(c *AutonomousPipelineConfig) { c.FleetSurrogate = autotune.NewFleetThroughputSurrogate(0.05) }, "fleet surrogate needs the device's arch"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			g, root, _, _ := buildAutonomousTestGraph(t)
			cfg := AutonomousPipelineConfig{Device: "NVIDIA H200", DeviceSMs: 132, BeamWidth: 2}
			tt.set(&cfg)
			_, err := RunAutonomousFlightPipeline(context.Background(), g, root, "arch_test", cudalower.BF16, cfg, AutonomousEvalRequest{})
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("error %v, want %q", err, tt.want)
			}
		})
	}
}
