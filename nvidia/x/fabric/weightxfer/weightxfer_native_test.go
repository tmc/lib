package weightxfer_test

import (
	"errors"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/fabric/weightxfer"
)

func requireNativeWeightXferGate(t *testing.T) {
	t.Helper()
	if os.Getenv("LIB_NVIDIA_NATIVE_WEIGHTXFER") != "1" {
		t.Skip("set LIB_NVIDIA_NATIVE_WEIGHTXFER=1 to run native GPU fabric weightxfer tests")
	}
	cudatest.EnsureLock(t)
}

func TestWeightXferNative(t *testing.T) {
	requireNativeWeightXferGate(t)

	// Hardware fabric adapters (nvlshm, ncclx-gin, nvshmem) are pending
	// qualification on a real GPU host under gpu-lock.
	for _, backend := range []string{"nvlshm", "ncclx-gin", "nvshmem"} {
		_, err := weightxfer.DefaultEngine(backend)
		if err != nil && !errors.Is(err, cuda.ErrHardwarePending) {
			t.Fatalf("DefaultEngine(%q): unexpected error: %v", backend, err)
		}
	}
}
