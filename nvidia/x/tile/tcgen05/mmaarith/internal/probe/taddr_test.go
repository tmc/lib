package probe

import (
	"testing"

	"github.com/tmc/lib/nvidia/internal/tmemaddr"
)

// TestTMEMAddressUniform checks that every tcgen05.ld and tcgen05.st of
// the hardware probe kernels passes the same taddr in every lane of the
// warp, as PTX ISA 9.5 requires, and that whole warps execute them.
func TestTMEMAddressUniform(t *testing.T) {
	// ChainProbeCUDA extends SM103ProbeKernelsCUDA and calls its helpers.
	n, bad, err := tmemaddr.CheckCUDA(SM103ProbeKernelsCUDA + ChainProbeCUDA)
	if err != nil {
		t.Fatal(err)
	}
	if n == 0 {
		t.Fatal("probe kernels have no tcgen05.ld or tcgen05.st")
	}
	for _, s := range bad {
		t.Errorf("lane-dependent tensor memory address: %v", s)
	}
	_, div, err := tmemaddr.CheckCUDAConvergence(SM103ProbeKernelsCUDA + ChainProbeCUDA)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range div {
		t.Errorf("lane-dependent condition: %v", s)
	}
}
