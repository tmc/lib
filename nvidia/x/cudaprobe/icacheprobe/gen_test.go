package icacheprobe

import (
	"strings"
	"testing"
)

func TestBlock(t *testing.T) {
	a, b := NewBlock(1, 100), NewBlock(2, 100)
	if a.Len() != 100 {
		t.Fatalf("Len = %d", a.Len())
	}
	v, w, x := [4]uint32{1, 2, 3, 4}, [4]uint32{1, 2, 3, 4}, [4]uint32{1, 2, 3, 4}
	a.Run(&v)
	NewBlock(1, 100).Run(&w)
	b.Run(&x)
	if v != w {
		t.Errorf("same seed gave %v and %v", v, w)
	}
	if v == x {
		t.Errorf("different seeds gave the same state %v", v)
	}
}

func TestState(t *testing.T) {
	a, b := NewBlock(1, 10), NewBlock(2, 20)
	tests := []struct {
		name              string
		mode, n           int
		otherMode, otherN int
		otherBlock        int
		same              bool
	}{
		{"repeatable", ModeA, 3, ModeA, 3, 0, true},
		{"passes matter", ModeA, 3, ModeA, 4, 0, false},
		{"mode matters", ModeA, 3, ModeB, 3, 0, false},
		{"both differs from a", ModeBoth, 3, ModeA, 3, 0, false},
		{"block matters", ModeBoth, 3, ModeBoth, 3, 1, false},
	}
	for _, tt := range tests {
		got, other := State(a, b, 7, 0, tt.mode, tt.n), State(a, b, 7, tt.otherBlock, tt.otherMode, tt.otherN)
		if (got == other) != tt.same {
			t.Errorf("%s: states %#x and %#x", tt.name, got, other)
		}
	}
}

func TestSplitMode(t *testing.T) {
	tests := []struct {
		mode, sm, want int
	}{
		{ModeBoth, 5, ModeBoth},
		{ModeSplitOdd, 4, ModeA},
		{ModeSplitOdd, 5, ModeB},
		{ModeSplitBit1, 5, ModeA},
		{ModeSplitBit1, 6, ModeB},
		{ModeSplitHalf, 23, ModeA},
		{ModeSplitHalf, 24, ModeB},
	}
	for _, tt := range tests {
		if got := SplitMode(tt.mode, tt.sm, 48); got != tt.want {
			t.Errorf("SplitMode(%d, %d, 48) = %d, want %d", tt.mode, tt.sm, got, tt.want)
		}
	}
}

func TestPairSource(t *testing.T) {
	src := PairSource(NewBlock(1, 3), NewBlock(2, 5))
	if n := strings.Count(src, " ^ (v"); n != 8 {
		t.Errorf("source has %d statements, want 8", n)
	}
	if strings.Count(src, "#pragma unroll 1") != 1 || !strings.Contains(src, PairKernel) {
		t.Errorf("source lacks the rolled loop or the kernel name:\n%s", src)
	}
}

func TestCodeBytesRejectsGarbage(t *testing.T) {
	if _, err := CodeBytes([]byte("not an elf"), PairKernel); err == nil {
		t.Error("CodeBytes of garbage succeeded")
	}
}

func TestRemedySources(t *testing.T) {
	d, x := NewBlock(1, 3), NewBlock(2, 5)
	dry := DrySource(d, x)
	if strings.Count(dry, " >> ") != 8 || strings.Count(dry, "#pragma unroll 1") != 2 || !strings.Contains(dry, DryKernel) {
		t.Errorf("dry source:\n%s", dry)
	}
	l := Loop{Iters: 4, Body: x}
	rolled := LoopSource(d, l)
	l.Unrolled = true
	unrolled := LoopSource(d, l)
	if strings.Count(rolled, "#pragma unroll 1") != 4 || strings.Count(unrolled, "#pragma unroll 1") != 3 || strings.Count(unrolled, "#pragma unroll\n") != 1 {
		t.Errorf("loop sources differ in more than the loop's pragma:\n%s\n%s", rolled, unrolled)
	}
}

func TestLoopData(t *testing.T) {
	l := Loop{Iters: 2, Body: NewBlock(3, 4)}
	zero, one, two := LoopData(l, 7, 0, 0), LoopData(l, 7, 0, 1), LoopData(l, 7, 0, 2)
	if len(zero) != 2*LoopThreads || zero[1] != 7+0x9e3779b9 {
		t.Fatalf("initial data: %d elements, second %#x", len(zero), zero[1])
	}
	x := one[5]
	for _, s := range l.Body.stmts {
		x = (x ^ (x >> s.shift)) * s.mul
	}
	if two[5] != x || one[5] == zero[5] {
		t.Errorf("a second pass gave %#x, want %#x", two[5], x)
	}
	per := uint32(2 * LoopThreads)
	if LoopData(l, 7, 1, 0)[0] != 7+per*0x9e3779b9 {
		t.Error("block 1 does not continue block 0's sequence")
	}
}
