package cudahostemu_test

import (
	"encoding/binary"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// TestAtomicOrAnd has 64 threads each set, and then clear, their own bit
// of a 64-bit word, and returns each thread's old value of a shared
// 32-bit word whose bits they set in turn.
func TestAtomicOrAnd(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	const src = `
__global__ void bits(unsigned long long* set, unsigned long long* cleared, unsigned int* old) {
    const unsigned long long bit = 1ull << threadIdx.x;
    atomicOr(set, bit);
    atomicAnd(cleared, ~bit);
    old[threadIdx.x] = atomicOr(&old[64], 1u << (threadIdx.x & 31u));
}`
	out, err := cudahostemu.Run(testdeadline.Context(t), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: "eg_emu_launch(dim3(1), dim3(64), 0, bits, set, cleared, old)",
		Buffers: []cudahostemu.Buffer{
			{Name: "set", CType: "unsigned long long", Data: make([]byte, 8)},
			{Name: "cleared", CType: "unsigned long long", Data: []byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}},
			{Name: "old", CType: "unsigned int", Data: make([]byte, 4*65)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := binary.LittleEndian.Uint64(out["set"]); got != ^uint64(0) {
		t.Errorf("atomicOr: word %#x, want every bit set", got)
	}
	if got := binary.LittleEndian.Uint64(out["cleared"]); got != 0 {
		t.Errorf("atomicAnd: word %#x, want every bit clear", got)
	}
	// Each bit of the shared word is set by two threads; exactly one of
	// them must see it clear.
	var first [32]int
	for i := range 64 {
		if binary.LittleEndian.Uint32(out["old"][4*i:])&(1<<(i&31)) == 0 {
			first[i&31]++
		}
	}
	for b, n := range first {
		if n != 1 {
			t.Errorf("bit %d: %d threads saw it clear, want 1", b, n)
		}
	}
	if got := binary.LittleEndian.Uint32(out["old"][4*64:]); got != ^uint32(0) {
		t.Errorf("shared word %#x, want every bit set", got)
	}
}
