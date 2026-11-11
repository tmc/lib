package cudamega

import "testing"

// TestComputeServedTokenRoundsTheProduct checks that computeServedToken
// rounds w*feat before adding it, as the kernel's __fadd_rn(__fmul_rn)
// does. With prompt token 0 and step 0 the features are -15 and -8.
// The first product is -3.3e38; the second, 4e38, overflows float32 on its
// own, so the device's dot is +Inf and it serves -1. A fused multiply-add
// keeps the sum finite (0.7e38) and serves a token instead. Go fuses
// x*y+z only where the target has FMA (arm64, ppc64le, s390x, amd64 at
// GOAMD64=v3); elsewhere this test passes either way.
func TestComputeServedTokenRoundsTheProduct(t *testing.T) {
	w := []uint16{encodeBF16RNE(2.2e37), encodeBF16RNE(-5e37)}
	if got := computeServedToken(0, 0, w); got != -1 {
		t.Errorf("computeServedToken = %d, want -1 (the device's product overflows)", got)
	}
}
