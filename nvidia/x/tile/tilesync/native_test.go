package tilesync_test

import (
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/tile/tilesync"
)

// TestNativeTileSyncQualification is the env-gated native qualification
// scaffold for tile-semaphore handoffs on real hardware (e.g. GB10 sm_121a).
//
// Enable with CUDATILESYNC_NATIVE_TEST=1 under gpu-lock (GPU_LOCK_HELD set).
func TestNativeTileSyncQualification(t *testing.T) {
	if os.Getenv("CUDATILESYNC_NATIVE_TEST") != "1" {
		t.Skip("set CUDATILESYNC_NATIVE_TEST=1 to run native tile-semaphore qualification")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("CUDATILESYNC_NATIVE_TEST=1 requires running under GPU_LOCK_HELD")
	}

	nvcc, ver := cudatest.NVCC(t)
	t.Logf("tilesync native qualification toolchain: nvcc=%s version=%v", nvcc, ver)

	m, err := tilesync.NewStreamK(32, 2)
	if err != nil {
		t.Fatalf("NewStreamK: %v", err)
	}
	g := graph.Granularity{
		Min:                8,
		Alignment:          8,
		Groups:             6,
		IgnoreCoscheduling: true,
	}
	plan, err := graph.ComputePlan("sm_121a", tilesync.DefaultGB10SMs, g, []graph.Spec{
		{Role: graph.RoleCompute, Fraction: 2.0 / 3.0},
		{Role: graph.RoleDecode, Fraction: 1.0 / 3.0},
	})
	if err != nil {
		t.Fatalf("ComputePlan: %v", err)
	}
	if err := tilesync.CheckAdmission(tilesync.Admission{
		Mode:         tilesync.ProgressDisjointGreenSMs,
		GreenPlan:    &plan,
		ProducerRole: graph.RoleCompute,
		ConsumerRole: graph.RoleDecode,
		SpinLimit:    tilesync.DefaultSpinLimit,
	}, m); err != nil {
		t.Fatalf("CheckAdmission: %v", err)
	}

	t.Fatal("tilesync native device kernel qualification harness is not yet implemented")
}
