package layout

import (
	"testing"

	"github.com/tmc/lib/nvidia/internal/tmemaddr"
)

// TestTMEMAddressUniform checks that the tcgen05.ld and tcgen05.st of the
// TMEM fixture pass the same taddr in every lane of the warp, as PTX ISA
// 9.5 requires, and that whole warps execute them.
func TestTMEMAddressUniform(t *testing.T) {
	f, err := GenerateFixture(SM100A)
	if err != nil {
		t.Fatal(err)
	}
	n, bad, err := tmemaddr.CheckCUDA(f.CUDA)
	if err != nil {
		t.Fatal(err)
	}
	m, badPTX := tmemaddr.CheckPTX(f.PTX)
	if n == 0 || m == 0 {
		t.Fatalf("fixture has %d CUDA and %d PTX tcgen05.ld or tcgen05.st, want both", n, m)
	}
	for _, s := range append(bad, badPTX...) {
		t.Errorf("lane-dependent tensor memory address: %v", s)
	}
	_, div, err := tmemaddr.CheckCUDAConvergence(f.CUDA)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range div {
		t.Errorf("lane-dependent condition: %v", s)
	}
}
