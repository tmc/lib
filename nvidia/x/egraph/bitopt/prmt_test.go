package bitopt

import "testing"

// TestPRMTSignReplicate checks the Perm and DAGPrmt models against values
// worked by hand from the PTX ISA definition of prmt.b32: bit 3 of a
// selector nibble fills the byte with the selected byte's sign bit.
func TestPRMTSignReplicate(t *testing.T) {
	const a, b = 0x8070ff01, 0x00000000 // bytes of a, low first: 01 ff 70 80
	tests := []struct {
		sel  uint32
		want uint32
	}{
		{0x3210, 0x8070ff01},
		{0x7654, 0x00000000},
		{0x8888, 0x00000000}, // sign of 0x01
		{0x9999, 0xffffffff}, // sign of 0xff
		{0xb3a2, 0xff800070}, // 70, sign of 70, 80, sign of 80
		{0x0b0a, 0x01ff0100}, // sign of 70, 01, sign of 80, 01
	}
	for _, tt := range tests {
		m := Move{Op: Perm, A: 0, B: 1, Sel: tt.sel}
		if got := m.eval([]uint32{a, b}); got != tt.want {
			t.Errorf("Move{Perm, Sel: %#x}.eval = %#08x, want %#08x", tt.sel, got, tt.want)
		}
		if got := eval1(DAGPrmt, a, b, tt.sel); got != tt.want {
			t.Errorf("eval1(DAGPrmt, Sel: %#x) = %#08x, want %#08x", tt.sel, got, tt.want)
		}
		// The routing model must agree: every set output bit reads a set
		// input bit, and every clear output bit a clear one or none.
		q := []uint32{a, b}
		for bit := range 32 {
			x := m.src(bit)
			in := x >= 0 && q[x/32]>>(x%32)&1 != 0
			if out := tt.want>>bit&1 != 0; in != out {
				t.Errorf("Move{Perm, Sel: %#x}.src(%d) = %d, reads %v, want output bit %v", tt.sel, bit, x, in, out)
			}
		}
	}
}
