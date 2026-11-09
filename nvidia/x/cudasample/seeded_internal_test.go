package cudasample

import "testing"

func TestPhiloxUniformBounds(t *testing.T) {
	for _, w := range []uint32{0, 1 << 9, 0xffffffff, 0xfffffe00, 0x80000000} {
		u := philoxUniform(w)
		if !(u > 0 && u < 1) {
			t.Errorf("philoxUniform(%#x) = %v, want inside (0, 1)", w, u)
		}
		if g := gumbelOf(u); g != g || g > 1e30 || g < -1e30 {
			t.Errorf("philoxUniform(%#x) = %v gives Gumbel noise %v", w, u, g)
		}
	}
}
