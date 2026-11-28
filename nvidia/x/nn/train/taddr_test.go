package train

import (
	"testing"

	"github.com/tmc/lib/nvidia/internal/tmemaddr"
)

// TestTMEMAddressUniform checks that every tcgen05.ld TCGen05LinearBackward
// emits passes the same taddr in every lane of the warp, as PTX ISA 9.5
// requires. eg_bwd_tcgen05_ld_f32 used to pass the thread's own row.
func TestTMEMAddressUniform(t *testing.T) {
	for _, quantized := range []bool{false, true} {
		src, err := TCGen05LinearBackward{Name: "bwd", M: 32, N: 16, K: 32, QuantizedBlockScaled: quantized, Seed: 1}.Source()
		if err != nil {
			t.Fatal(err)
		}
		n, bad, err := tmemaddr.CheckCUDA(src)
		if err != nil {
			t.Fatal(err)
		}
		if n == 0 {
			t.Fatalf("quantized=%v: source has no tcgen05.ld or tcgen05.st", quantized)
		}
		for _, s := range bad {
			t.Errorf("quantized=%v: lane-dependent tensor memory address: %v", quantized, s)
		}
	}
}
