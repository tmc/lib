package mmaarith

import (
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

func TestAddF32RNEExact(t *testing.T) {
	// Directed edge cases: zeros, infinities, NaNs, subnormals, ties, and
	// 1-bit cancellation around G/R/S boundaries.
	edgePairs := [][2]uint32{
		{0x00000000, 0x00000000}, // +0 + +0 = +0
		{0x00000000, 0x80000000}, // +0 + -0 = +0
		{0x80000000, 0x00000000}, // -0 + +0 = +0
		{0x80000000, 0x80000000}, // -0 + -0 = -0
		{0x3f800000, 0xbf800000}, // +1 + -1 = +0
		{0x00000001, 0x80000001}, // +min_sub + -min_sub = +0
		{0x00000001, 0x00000001}, // min_sub + min_sub
		{0x007fffff, 0x00000001}, // max_sub + min_sub = min_normal
		{0x007fffff, 0x007fffff}, // max_sub + max_sub -> normal
		{0x00800000, 0x80000001}, // min_normal - min_sub -> max_sub
		{0x01000000, 0x80c00000}, // 2^-125 - 1.5*2^-126 -> 2^-127 (subnormal)
		{0x3f800000, 0x33800000}, // 1.0 + 0.5 ULP (tie to even -> 1.0)
		{0x3f800001, 0x33800000}, // (1.0+1ulp) + 0.5 ULP (tie to even -> +2ulp)
		{0x3f800000, 0xb2800000}, // 1.0 - 2^-26 (diff=26 -> sticky)
		{0x3f800000, 0xb3000000}, // 1.0 - 2^-25 (exact tie at exp=-1)
		{0x3f800000, 0xbd800004}, // 1.0 - (0.0625 + 2^-25) exact tie
		{0x3f800000, 0xbd800005}, // 1.0 - (0.0625 + 2^-25 + 2^-27) below tie
		{0x3f800000, 0xbd800003}, // 1.0 - (0.0625 + 2^-25 - 2^-27) above tie
		{0x7f7fffff, 0x7f7fffff}, // overflow +Inf
		{0xff7fffff, 0xff7fffff}, // overflow -Inf
		{0x7f800000, 0x7f800000}, // +Inf + +Inf
		{0xff800000, 0xff800000}, // -Inf + -Inf
		{0x7f800000, 0xff800000}, // +Inf + -Inf = NaN
		{0x7fc00000, 0x3f800000}, // NaN + 1 = NaN
		{0x3f800000, 0x7f800001}, // 1 + sNaN = NaN
	}

	check := func(a, b uint32) {
		got := addF32RNE(a, b)
		wantF := math.Float32frombits(a) + math.Float32frombits(b)
		if math.IsNaN(float64(wantF)) {
			if got != CanonicalNaN {
				t.Fatalf("addF32RNE(0x%08x, 0x%08x) = 0x%08x, want CanonicalNaN (0x%08x)", a, b, got, CanonicalNaN)
			}
			return
		}
		want := math.Float32bits(wantF)
		if got != want {
			t.Fatalf("addF32RNE(0x%08x, 0x%08x) = 0x%08x, want 0x%08x", a, b, got, want)
		}
	}

	for _, p := range edgePairs {
		check(p[0], p[1])
		check(p[1], p[0])
	}

	// Random stress covering normal, subnormal, extreme exponent diffs, and ties.
	rng := rand.New(rand.NewPCG(42, 99))
	for range 50000 {
		a := rng.Uint32()
		b := rng.Uint32()
		// Bias half of draws toward nearby exponents so rounding/cancellation
		// paths are hit heavily.
		if rng.IntN(2) == 0 {
			exp := uint32(rng.IntN(255))
			delta := rng.IntN(30) - 15
			expB := int(exp) + delta
			if expB < 0 {
				expB = 0
			}
			if expB > 254 {
				expB = 254
			}
			a = (rng.Uint32() & 0x807fffff) | (exp << 23)
			b = (rng.Uint32() & 0x807fffff) | (uint32(expB) << 23)
		}
		check(a, b)
	}
}

func TestMXF8GEMMSchedule(t *testing.T) {
	rng := rand.New(rand.NewPCG(701, 702))
	randE4M3 := func() byte {
		for {
			if b := byte(rng.IntN(256)); b&0x7f != 0x7f {
				return b
			}
		}
	}

	const m, n, k = 8, 6, 128
	a := make([]byte, m*k)
	b := make([]byte, n*k)
	sa := make([]byte, m*(k/32))
	sb := make([]byte, n*(k/32))
	for i := range a {
		a[i] = randE4M3()
	}
	for i := range b {
		b[i] = randE4M3()
	}
	for i := range sa {
		sa[i] = byte(115 + rng.IntN(25))
	}
	for i := range sb {
		sb[i] = byte(115 + rng.IntN(25))
	}

	// splitK=0 and splitK=1 must match step-by-step MXF8Dot identically.
	got0 := MXF8GEMMSchedule(a, b, sa, sb, m, n, k, 0)
	got1 := MXF8GEMMSchedule(a, b, sa, sb, m, n, k, 1)
	for i := range m {
		for j := range n {
			var want uint32
			for kb := range k / 32 {
				var as, bs [32]byte
				copy(as[:], a[i*k+kb*32:i*k+kb*32+32])
				copy(bs[:], b[j*k+kb*32:j*k+kb*32+32])
				want = MXF8Dot(&as, &bs, sa[i*(k/32)+kb], sb[j*(k/32)+kb], want)
			}
			if got0[i*n+j] != want || got1[i*n+j] != want {
				t.Fatalf("[%d,%d]: splitK0=0x%08x splitK1=0x%08x want=0x%08x", i, j, got0[i*n+j], got1[i*n+j], want)
			}
		}
	}

	// Verify deterministic Split-K reduction for even, uneven, and over-split
	// slice counts (including trailing empty slices when splitK > k/32).
	for _, splitK := range []int{2, 3, 4, 6} {
		got := MXF8GEMMSchedule(a, b, sa, sb, m, n, k, splitK)
		totalTiles := k / 32
		tilesPerSplit := (totalTiles + splitK - 1) / splitK
		kPerSplit := tilesPerSplit * 32
		for i := range m {
			for j := range n {
				var red uint32
				for s := range splitK {
					kLo := s * kPerSplit
					kHi := min(kLo+kPerSplit, k)
					var part uint32
					for kk := kLo; kk < kHi; kk += 32 {
						var as, bs [32]byte
						copy(as[:], a[i*k+kk:i*k+kk+32])
						copy(bs[:], b[j*k+kk:j*k+kk+32])
						part = MXF8Dot(&as, &bs, sa[i*(k/32)+kk/32], sb[j*(k/32)+kk/32], part)
					}
					sumF := math.Float32frombits(red) + math.Float32frombits(part)
					if math.IsNaN(float64(sumF)) {
						red = CanonicalNaN
					} else {
						red = math.Float32bits(sumF)
					}
				}
				if got[i*n+j] != red {
					t.Fatalf("splitK=%d [%d,%d]: got 0x%08x, want 0x%08x", splitK, i, j, got[i*n+j], red)
				}
			}
		}
	}

	// Verify BK-aware Split-K partitioning (K=384, BK=128, splitK=2 -> [0,256) and [256,384),
	// matching fdb119fdd's ceiling-tile formula, distinct from BK=32's [0,192) and [192,384)).
	const k384 = 384
	a3 := make([]byte, k384)
	b3 := make([]byte, k384)
	sa3 := make([]byte, k384/32)
	sb3 := make([]byte, k384/32)
	for i := range a3 {
		a3[i] = randE4M3()
		b3[i] = randE4M3()
	}
	for i := range sa3 {
		sa3[i] = byte(115 + rng.IntN(25))
		sb3[i] = byte(115 + rng.IntN(25))
	}
	gotBK128 := MXF8GEMMScheduleBK(a3, b3, sa3, sb3, 1, 1, k384, 128, 2)
	var p0, p1 uint32
	for kb := 0; kb < 8; kb++ {
		var as, bs [32]byte
		copy(as[:], a3[kb*32:kb*32+32])
		copy(bs[:], b3[kb*32:kb*32+32])
		p0 = MXF8Dot(&as, &bs, sa3[kb], sb3[kb], p0)
	}
	for kb := 8; kb < 12; kb++ {
		var as, bs [32]byte
		copy(as[:], a3[kb*32:kb*32+32])
		copy(bs[:], b3[kb*32:kb*32+32])
		p1 = MXF8Dot(&as, &bs, sa3[kb], sb3[kb], p1)
	}
	wantBK128 := math.Float32bits(math.Float32frombits(p0) + math.Float32frombits(p1))
	if gotBK128[0] != wantBK128 {
		t.Fatalf("MXF8GEMMScheduleBK(BK=128, splitK=2) = 0x%08x, want 0x%08x", gotBK128[0], wantBK128)
	}

	// Schedule sensitivity check: construct an input where splitK=1 (RZ MMA
	// accumulation) and splitK=2 (RNE workspace addf) produce different bits.
	// Slice 0 produces 1.0 (0x3f800000); slice 1 produces 3 * 2^-25 (0x33c00000).
	// In splitK=1, MXF8Dot truncates (1.0 + 3*2^-25) toward zero -> 1.0 (0x3f800000).
	// In splitK=2, addF32RNE(1.0, 3*2^-25) rounds to nearest even -> 1.0 + 2^-23 (0x3f800001).
	sensA := make([]byte, 64)
	sensB := make([]byte, 64)
	sensA[0], sensB[0] = 0x38, 0x38   // 1.0 * 1.0 = 1.0
	sensA[32], sensB[32] = 0x3c, 0x38 // 1.5 * 1.0 = 1.5
	sensSA := []byte{127, 127 - 24}   // 1.0, 2^-24 -> slice 1 = 1.5 * 2^-24 = 3 * 2^-25
	sensSB := []byte{127, 127}        // 1.0, 1.0
	resSK1 := MXF8GEMMSchedule(sensA, sensB, sensSA, sensSB, 1, 1, 64, 1)
	resSK2 := MXF8GEMMSchedule(sensA, sensB, sensSA, sensSB, 1, 1, 64, 2)
	if resSK1[0] != 0x3f800000 {
		t.Fatalf("schedule sensitivity splitK=1 = 0x%08x, want 0x3f800000 (RZ)", resSK1[0])
	}
	if resSK2[0] != 0x3f800001 {
		t.Fatalf("schedule sensitivity splitK=2 = 0x%08x, want 0x3f800001 (RNE)", resSK2[0])
	}
}

func TestBF16GEMMSchedule(t *testing.T) {
	rng := rand.New(rand.NewPCG(801, 802))
	randBF16 := func() uint16 {
		for {
			u := uint16(rng.IntN(65536))
			if (u & 0x7f80) != 0x7f80 { // finite
				return u
			}
		}
	}

	const m, n, k = 6, 5, 64
	a := make([]uint16, m*k)
	b := make([]uint16, n*k)
	for i := range a {
		a[i] = randBF16()
	}
	for i := range b {
		b[i] = randBF16()
	}

	got1 := BF16GEMMSchedule(a, b, m, n, k, 1)
	for i := range m {
		for j := range n {
			var want uint32
			for kk := 0; kk < k; kk += 16 {
				var as, bs [16]uint16
				copy(as[:], a[i*k+kk:i*k+kk+16])
				copy(bs[:], b[j*k+kk:j*k+kk+16])
				want = BF16Dot(&as, &bs, want)
			}
			if got1[i*n+j] != want {
				t.Fatalf("BF16 splitK=1 [%d,%d]: got 0x%08x, want 0x%08x", i, j, got1[i*n+j], want)
			}
		}
	}

	for _, splitK := range []int{2, 3, 4} {
		got := BF16GEMMSchedule(a, b, m, n, k, splitK)
		totalTiles := k / 16
		tilesPerSplit := (totalTiles + splitK - 1) / splitK
		kPerSplit := tilesPerSplit * 16
		for i := range m {
			for j := range n {
				var red uint32
				for s := range splitK {
					kLo := s * kPerSplit
					kHi := min(kLo+kPerSplit, k)
					var part uint32
					for kk := kLo; kk < kHi; kk += 16 {
						var as, bs [16]uint16
						copy(as[:], a[i*k+kk:i*k+kk+16])
						copy(bs[:], b[j*k+kk:j*k+kk+16])
						part = BF16Dot(&as, &bs, part)
					}
					sumF := math.Float32frombits(red) + math.Float32frombits(part)
					if math.IsNaN(float64(sumF)) {
						red = CanonicalNaN
					} else {
						red = math.Float32bits(sumF)
					}
				}
				if got[i*n+j] != red {
					t.Fatalf("BF16 splitK=%d [%d,%d]: got 0x%08x, want 0x%08x", splitK, i, j, got[i*n+j], red)
				}
			}
		}
	}

	// Schedule sensitivity: slice 0 = 1.0, slice 1 = 3 * 2^-25 (1.5 * 2^-24).
	sensA := make([]uint16, 32)
	sensB := make([]uint16, 32)
	sensA[0], sensB[0] = 0x3f80, 0x3f80   // 1.0 * 1.0
	sensA[16], sensB[16] = 0x33c0, 0x3f80 // 3*2^-25 * 1.0
	resSK1 := BF16GEMMSchedule(sensA, sensB, 1, 1, 32, 1)
	resSK2 := BF16GEMMSchedule(sensA, sensB, 1, 1, 32, 2)
	if resSK1[0] != 0x3f800000 {
		t.Fatalf("BF16 schedule sensitivity splitK=1 = 0x%08x, want 0x3f800000 (RZ)", resSK1[0])
	}
	if resSK2[0] != 0x3f800001 {
		t.Fatalf("BF16 schedule sensitivity splitK=2 = 0x%08x, want 0x3f800001 (RNE)", resSK2[0])
	}
}

// TestNoHostFloatInSchedule guards that schedule.go maintains the package-wide
// invariant of zero host float32/float64 operations.
func TestNoHostFloatInSchedule(t *testing.T) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "schedule.go", nil, 0)
	if err != nil {
		t.Fatalf("parse schedule.go: %v", err)
	}
	for _, imp := range file.Imports {
		if imp.Path.Value == `"math"` {
			t.Errorf("schedule.go must not import math (use pure integer math/bits only)")
		}
	}
	ast.Inspect(file, func(n ast.Node) bool {
		switch node := n.(type) {
		case *ast.Ident:
			if node.Name == "float32" || node.Name == "float64" {
				t.Errorf("schedule.go:%v: forbidden host float type %q", fset.Position(node.Pos()), node.Name)
			}
		case *ast.BasicLit:
			if node.Kind == token.FLOAT {
				t.Errorf("schedule.go:%v: forbidden float literal %s", fset.Position(node.Pos()), node.Value)
			}
		}
		return true
	})
}

func TestGEMMScheduleShapeOverflow(t *testing.T) {
	for _, fn := range []struct {
		name string
		run  func(m, n, k int)
	}{
		{"BF16", func(m, n, k int) { BF16GEMMSchedule(nil, nil, m, n, k, 1) }},
		{"MXF8", func(m, n, k int) { MXF8GEMMSchedule(nil, nil, nil, nil, m, n, k, 1) }},
	} {
		for _, shape := range []struct {
			name    string
			m, n, k int
		}{
			{"A", math.MaxInt/32 + 1, 0, 32},
			{"B", 0, math.MaxInt/32 + 1, 32},
			{"output", math.MaxInt/2 + 1, 2, 0},
		} {
			t.Run(fn.name+"/"+shape.name, func(t *testing.T) {
				defer func() {
					msg, _ := recover().(string)
					if !strings.Contains(msg, "GEMM shape overflows int") {
						t.Errorf("panic = %q, want shape overflow", msg)
					}
				}()
				fn.run(shape.m, shape.n, shape.k)
			})
		}
	}
}

func TestGEMMScheduleLargeSplitParameters(t *testing.T) {
	k, bk := 64, math.MaxInt&^31
	a16 := make([]uint16, k)
	a16[0], a16[32] = 0x3f80, 0x3f80
	a8 := make([]byte, k)
	a8[0], a8[32] = 0x38, 0x38
	scales := []byte{127, 127}
	for _, bk := range []int{32, bk} {
		if got := BF16GEMMScheduleBK(a16, a16, 1, 1, k, bk, math.MaxInt)[0]; got != 0x40000000 {
			t.Errorf("BF16 BK=%d got %08x, want 40000000", bk, got)
		}
		if got := MXF8GEMMScheduleBK(a8, a8, scales, scales, 1, 1, k, bk, math.MaxInt)[0]; got != 0x40000000 {
			t.Errorf("MXF8 BK=%d got %08x, want 40000000", bk, got)
		}
	}
}
