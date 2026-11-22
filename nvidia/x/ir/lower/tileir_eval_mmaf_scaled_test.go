package lower

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func buildMmaFScaledEvalModule(inElem, scaleElem tileir.Type, aShape, bShape, saShape, sbShape, outShape []int64) *tileir.Module {
	ptrIn := tileir.NewTile(nil, tileir.NewPointer(inElem))
	ptrScale := tileir.NewTile(nil, tileir.NewPointer(scaleElem))
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))

	rowMajor := func(shape []int64) []int64 {
		st := make([]int64, len(shape))
		p := int64(1)
		for i := len(shape) - 1; i >= 0; i-- {
			st[i] = p
			p *= shape[i]
		}
		return st
	}

	var b tilebuild.Builder
	tok := b.MakeToken()
	c0 := b.ConstI32("z", 0, nil)
	zeros := make([]string, len(outShape))
	for i := range zeros {
		zeros[i] = c0
	}

	loadView := func(ptr string, elem tileir.Type, shape []int64) string {
		tv := &tileir.TensorViewType{Shape: shape, Strides: rowMajor(shape), ElementType: elem}
		pv := &tileir.PartitionViewType{TileShape: shape, View: tv, Padding: tileir.PadZero}
		tview := b.MakeTensorView(ptr, tv, nil)
		pview := b.MakePartitionView(tview, pv)
		var val string
		val, tok = b.LoadView(pview, pv, zeros, tok)
		return val
	}

	lhs := loadView("%a", inElem, aShape)
	rhs := loadView("%b", inElem, bShape)
	acc := loadView("%acc", tileir.Float32, outShape)
	sa := loadView("%sa", scaleElem, saShape)
	sb := loadView("%sb", scaleElem, sbShape)

	res := b.MmaFScaled(lhs, rhs, acc, sa, sb, tileir.NewTile(outShape, tileir.Float32))
	tvOut := &tileir.TensorViewType{Shape: outShape, Strides: rowMajor(outShape), ElementType: tileir.Float32}
	pvOut := &tileir.PartitionViewType{TileShape: outShape, View: tvOut}
	pviewOut := b.MakePartitionView(b.MakeTensorView("%out", tvOut, nil), pvOut)
	tok = b.StoreView(pviewOut, res, zeros, tok)
	_ = tok
	b.Return()

	return &tileir.Module{
		Name: "mmaf_scaled_eval",
		Functions: []*tileir.Function{{
			Name:  "k",
			Entry: true,
			Params: []*tileir.Param{
				tilebuild.Param("%a", ptrIn),
				tilebuild.Param("%b", ptrIn),
				tilebuild.Param("%acc", ptrF32),
				tilebuild.Param("%sa", ptrScale),
				tilebuild.Param("%sb", ptrScale),
				tilebuild.Param("%out", ptrF32),
			},
			Operations: b.Ops(),
		}},
	}
}

func refMmaFScaled(batch, m, k, n, ks int, a, b, sa, sb []uint8, acc []float32, decIn, decScale func(uint8) float32) []float32 {
	v := k / ks
	out := make([]float32, len(acc))
	for p := range batch {
		ao, bo, co := p*m*k, p*k*n, p*m*n
		sao, sbo := p*m*ks, p*ks*n
		for i := range m {
			for j := range n {
				s := acc[co+i*n+j]
				for l := range k {
					av := float64(decIn(a[ao+i*k+l])) * float64(decScale(sa[sao+i*ks+l/v]))
					bv := float64(decIn(b[bo+l*n+j])) * float64(decScale(sb[sbo+(l/v)*n+j]))
					s += float32(av * bv)
				}
				out[co+i*n+j] = s
			}
		}
	}
	return out
}

func TestEvalMmaFScaledAllFiveCombinations(t *testing.T) {
	cases := []struct {
		name      string
		inElem    tileir.Type
		scaleElem tileir.Type
		v         int
		encIn     func(float32) uint8
		decIn     func(uint8) float32
		encScale  func(float32) uint8
		decScale  func(uint8) float32
	}{
		{
			name: "mxfp8_e4m3_v32", inElem: tileir.Float8E4M3, scaleElem: tileir.Float8E8M0, v: 32,
			encIn: cuda.E4M3bits, decIn: cuda.E4M3frombits, encScale: cuda.E8M0bits, decScale: cuda.E8M0frombits,
		},
		{
			name: "mxfp8_e5m2_v32", inElem: tileir.Float8E5M2, scaleElem: tileir.Float8E8M0, v: 32,
			encIn: cuda.E5M2bits, decIn: cuda.E5M2frombits, encScale: cuda.E8M0bits, decScale: cuda.E8M0frombits,
		},
		{
			name: "mxfp4_e2m1_e8m0_v32", inElem: tileir.Float4E2M1, scaleElem: tileir.Float8E8M0, v: 32,
			encIn: cuda.E2M1bits, decIn: cuda.E2M1frombits, encScale: cuda.E8M0bits, decScale: cuda.E8M0frombits,
		},
		{
			name: "mxfp4_e2m1_e8m0_v16", inElem: tileir.Float4E2M1, scaleElem: tileir.Float8E8M0, v: 16,
			encIn: cuda.E2M1bits, decIn: cuda.E2M1frombits, encScale: cuda.E8M0bits, decScale: cuda.E8M0frombits,
		},
		{
			name: "nvfp4_e2m1_e4m3_v16", inElem: tileir.Float4E2M1, scaleElem: tileir.Float8E4M3, v: 16,
			encIn: cuda.E2M1bits, decIn: cuda.E2M1frombits, encScale: cuda.E4M3bits, decScale: cuda.E4M3frombits,
		},
	}

	inVals := []float32{0.5, 1.0, 1.5, -0.5, -1.0, 2.0, -2.0, 3.0}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// Use M=4, Ks=2 (multi-block K = 2*V), N=2 so asymmetric row,
			// column, and K-block indices catch operand swaps, scale swaps,
			// transposed scale indexing, and off-by-2 block size V.
			m, ks, n := 4, 2, 2
			k := ks * tc.v
			mod := buildMmaFScaledEvalModule(
				tc.inElem, tc.scaleElem,
				[]int64{int64(m), int64(k)},
				[]int64{int64(k), int64(n)},
				[]int64{int64(m), int64(ks)},
				[]int64{int64(ks), int64(n)},
				[]int64{int64(m), int64(n)},
			)
			if _, err := mod.EncodeBytecodeVersion(tileir.BytecodeVersion{Major: 13, Minor: 3}); err != nil {
				t.Fatalf("EncodeBytecodeVersion(13.3): %v", err)
			}

			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			for i := range m {
				for l := range k {
					blk := l / tc.v
					v := inVals[(3*i+5*blk+l)%len(inVals)]
					if blk == 1 {
						v *= 0.5
					}
					a[i*k+l] = tc.encIn(v)
				}
			}
			for l := range k {
				for j := range n {
					blk := l / tc.v
					v := inVals[(7*j+2*blk+l+1)%len(inVals)]
					b[l*n+j] = tc.encIn(v)
				}
			}
			// Asymmetric scales across rows, cols, and K-blocks (0 vs 1).
			saScales := []float32{
				0.5, 4.0,
				1.0, 2.0,
				2.0, 0.25,
				4.0, 1.0,
			}
			sbScales := []float32{
				1.0, 8.0,
				0.5, 2.0,
			}
			if tc.scaleElem == tileir.Float8E4M3 {
				saScales[1] = 1.5 // non-power-of-two E4M3 scale
				sbScales[3] = 3.0
			}
			sa := make([]uint8, len(saScales))
			for i, f := range saScales {
				sa[i] = tc.encScale(f)
			}
			sb := make([]uint8, len(sbScales))
			for i, f := range sbScales {
				sb[i] = tc.encScale(f)
			}
			acc := []float32{10, -3, 0.25, 7, -1.5, 12, 5, -0.5}
			got := make([]float32, m*n)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
				"a": a, "b": b, "acc": acc, "sa": sa, "sb": sb, "out": got,
			}); err != nil {
				t.Fatalf("EvalBuffers: %v", err)
			}
			want := refMmaFScaled(1, m, k, n, ks, a, b, sa, sb, acc, tc.decIn, tc.decScale)
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Errorf("out[%d] = %v (0x%08x), want %v (0x%08x)", i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
				}
			}
		})
	}
}

func TestEvalMmaFScaledBatchedAndSpecials(t *testing.T) {
	t.Run("batched_3d_nvfp4", func(t *testing.T) {
		batch, m, k, n, ks := 2, 2, 32, 2, 2
		mod := buildMmaFScaledEvalModule(
			tileir.Float4E2M1, tileir.Float8E4M3,
			[]int64{int64(batch), int64(m), int64(k)},
			[]int64{int64(batch), int64(k), int64(n)},
			[]int64{int64(batch), int64(m), int64(ks)},
			[]int64{int64(batch), int64(ks), int64(n)},
			[]int64{int64(batch), int64(m), int64(n)},
		)
		a := make([]uint8, batch*m*k)
		b := make([]uint8, batch*k*n)
		for i := range a {
			a[i] = cuda.E2M1bits(float32((i%4)+1) * 0.5)
		}
		for i := range b {
			b[i] = cuda.E2M1bits(float32(((i+2)%4)-1) * 1.0)
		}
		sa := []uint8{
			cuda.E4M3bits(1.0), cuda.E4M3bits(2.0), cuda.E4M3bits(0.5), cuda.E4M3bits(1.5),
			cuda.E4M3bits(3.0), cuda.E4M3bits(0.25), cuda.E4M3bits(2.0), cuda.E4M3bits(0.0),
		}
		sb := []uint8{
			cuda.E4M3bits(2.0), cuda.E4M3bits(0.5), cuda.E4M3bits(1.0), cuda.E4M3bits(3.0),
			cuda.E4M3bits(0.5), cuda.E4M3bits(1.5), cuda.E4M3bits(2.0), cuda.E4M3bits(1.0),
		}
		acc := []float32{1, 2, 3, 4, -1, -2, -3, -4}
		got := make([]float32, len(acc))
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
			"a": a, "b": b, "acc": acc, "sa": sa, "sb": sb, "out": got,
		}); err != nil {
			t.Fatalf("EvalBuffers: %v", err)
		}
		want := refMmaFScaled(batch, m, k, n, ks, a, b, sa, sb, acc, cuda.E2M1frombits, cuda.E4M3frombits)
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Errorf("out[%d] = %v, want %v", i, got[i], want[i])
			}
		}
	})

	t.Run("e8m0_nan_scale_propagates_only_to_scaled_row", func(t *testing.T) {
		m, k, n, ks := 2, 32, 2, 1
		mod := buildMmaFScaledEvalModule(
			tileir.Float8E4M3, tileir.Float8E8M0,
			[]int64{int64(m), int64(k)},
			[]int64{int64(k), int64(n)},
			[]int64{int64(m), int64(ks)},
			[]int64{int64(ks), int64(n)},
			[]int64{int64(m), int64(n)},
		)
		a := make([]uint8, m*k)
		b := make([]uint8, k*n)
		for i := range a {
			a[i] = 0x38 // 1.0
		}
		for i := range b {
			b[i] = 0x38 // 1.0
		}
		sa := []uint8{0xff, 127} // row 0 scale is NaN, row 1 scale is 1.0
		sb := []uint8{127, 128}  // col 0 scale is 1.0, col 1 scale is 2.0
		acc := []float32{0, 0, 5, 5}
		got := make([]float32, 4)
		if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
			"a": a, "b": b, "acc": acc, "sa": sa, "sb": sb, "out": got,
		}); err != nil {
			t.Fatalf("EvalBuffers: %v", err)
		}
		if !math.IsNaN(float64(got[0])) || !math.IsNaN(float64(got[1])) {
			t.Errorf("row 0 with NaN scale = [%v, %v], want NaNs", got[0], got[1])
		}
		if got[2] != 37 || got[3] != 69 {
			t.Errorf("row 1 = [%v, %v], want [37, 69]", got[2], got[3])
		}
	})

	t.Run("negative_e4m3_scales_rejected", func(t *testing.T) {
		m, k, n, ks := 2, 16, 2, 1
		mod := buildMmaFScaledEvalModule(
			tileir.Float4E2M1, tileir.Float8E4M3,
			[]int64{int64(m), int64(k)},
			[]int64{int64(k), int64(n)},
			[]int64{int64(m), int64(ks)},
			[]int64{int64(ks), int64(n)},
			[]int64{int64(m), int64(n)},
		)
		a := make([]uint8, m*k)
		b := make([]uint8, k*n)
		acc := make([]float32, m*n)
		out := make([]float32, m*n)
		for _, neg := range []uint8{0x81, 0xbc, 0xfe} {
			err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
				"a": a, "b": b, "acc": acc, "sa": []uint8{neg, 0x38}, "sb": []uint8{0x38, 0x38}, "out": out,
			})
			if err == nil || !strings.Contains(err.Error(), "non-negative") {
				t.Errorf("lhs_scale 0x%02x: err = %v, want non-negative error", neg, err)
			}
			err = EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
				"a": a, "b": b, "acc": acc, "sa": []uint8{0x38, 0x38}, "sb": []uint8{0x38, neg}, "out": out,
			})
			if err == nil || !strings.Contains(err.Error(), "non-negative") {
				t.Errorf("rhs_scale 0x%02x: err = %v, want non-negative error", neg, err)
			}
		}
	})

	t.Run("direct_step_validation_errors", func(t *testing.T) {
		a := newValue(tileir.NewTile([]int64{2, 32}, tileir.Float8E4M3))
		b := newValue(tileir.NewTile([]int64{32, 2}, tileir.Float8E4M3))
		acc := newValue(tileir.NewTile([]int64{2, 2}, tileir.Float32))
		saBad := newValue(tileir.NewTile([]int64{2, 2}, tileir.Float8E8M0)) // V = 16 disallowed for FP8
		sbBad := newValue(tileir.NewTile([]int64{2, 2}, tileir.Float8E8M0))
		if _, err := mmafScaled(&call{name: "mmaf_scaled", args: []*tileValue{a, b, acc}, rt: acc.typ}); err == nil || !strings.Contains(err.Error(), "5 operands") {
			t.Errorf("3 operands: got %v, want 5 operands error", err)
		}
		if _, err := mmafScaled(&call{name: "mmaf_scaled", args: []*tileValue{a, b, acc, saBad, sbBad}, rt: acc.typ}); err == nil || !strings.Contains(err.Error(), "unsupported combination") {
			t.Errorf("disallowed V=16 on FP8: got %v, want unsupported combination error", err)
		}
	})

	// Pin both float32 product rounding (subnormal products) and per-step
	// float32 accumulator rounding (vs float64 accumulation) across all five
	// combinations on inexact inputs.
	t.Run("inexact_rounding_all_five", func(t *testing.T) {
		type roundSpec struct {
			name      string
			inElem    tileir.Type
			scaleElem tileir.Type
			v         int
			encIn     func(float32) uint8
		}
		roundCombos := []roundSpec{
			{"mxfp8_e4m3_v32", tileir.Float8E4M3, tileir.Float8E8M0, 32, cuda.E4M3bits},
			{"mxfp8_e5m2_v32", tileir.Float8E5M2, tileir.Float8E8M0, 32, cuda.E5M2bits},
			{"mxfp4_e2m1_e8m0_v32", tileir.Float4E2M1, tileir.Float8E8M0, 32, cuda.E2M1bits},
			{"mxfp4_e2m1_e8m0_v16", tileir.Float4E2M1, tileir.Float8E8M0, 16, cuda.E2M1bits},
			{"nvfp4_e2m1_e4m3_v16", tileir.Float4E2M1, tileir.Float8E4M3, 16, cuda.E2M1bits},
		}
		// Part A: subnormal product rounding on the four E8M0 combinations:
		// a=1.5, b=1.5, sa=2^-127 (0x00), sb=2^-21 (106) => av*bv = 4.5*2^-149.
		// Rounding prod to float32 first gives 4*2^-149; adding to acc=1*2^-149
		// yields 5*2^-149 (0x00000005), whereas skipping float32 product
		// rounding sums 5.5*2^-149 -> 6*2^-149 (0x00000006).
		for _, c := range roundCombos {
			if c.scaleElem != tileir.Float8E8M0 {
				continue
			}
			m, k, n, ks := 2, 32, 2, 32/c.v
			mod := buildMmaFScaledEvalModule(
				c.inElem, c.scaleElem,
				[]int64{int64(m), int64(k)}, []int64{int64(k), int64(n)},
				[]int64{int64(m), int64(ks)}, []int64{int64(ks), int64(n)},
				[]int64{int64(m), int64(n)},
			)
			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			a[0] = c.encIn(1.5)
			b[0] = c.encIn(1.5)
			sa := make([]uint8, m*ks)
			sb := make([]uint8, ks*n)
			for i := range sa {
				sa[i] = 0x00 // 2^-127
			}
			for i := range sb {
				sb[i] = 106 // 2^-21
			}
			acc := []float32{math.Float32frombits(1), 0, 0, 0}
			got := make([]float32, m*n)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
				"a": a, "b": b, "acc": acc, "sa": sa, "sb": sb, "out": got,
			}); err != nil {
				t.Fatalf("%s subnormal product: %v", c.name, err)
			}
			if math.Float32bits(got[0]) != 0x00000005 {
				t.Errorf("%s subnormal product got 0x%08x, want 0x00000005", c.name, math.Float32bits(got[0]))
			}
		}

		// Part B: per-step float32 accumulator rounding on all five combinations:
		// acc = 16.0 (0x41800000, 1 ulp = 2^-19); k=0 and k=1 each contribute
		// 2^-20 (half ulp). Per-step float32 rounding keeps 16.0 at each step
		// (0x41800000), while float64 accumulation yields 16.0 + 2^-19 (0x41800001).
		for _, c := range roundCombos {
			m, k, n, ks := 2, 32, 2, 32/c.v
			mod := buildMmaFScaledEvalModule(
				c.inElem, c.scaleElem,
				[]int64{int64(m), int64(k)}, []int64{int64(k), int64(n)},
				[]int64{int64(m), int64(ks)}, []int64{int64(ks), int64(n)},
				[]int64{int64(m), int64(n)},
			)
			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			sa := make([]uint8, m*ks)
			sb := make([]uint8, ks*n)
			if c.scaleElem == tileir.Float8E4M3 {
				a[0], a[1] = c.encIn(0.5), c.encIn(0.5)
				b[0*n+0], b[1*n+0] = c.encIn(0.5), c.encIn(0.5)
				for i := range sa {
					sa[i] = 0x01 // 2^-9
				}
				for i := range sb {
					sb[i] = 0x01 // 2^-9
				}
			} else {
				a[0], a[1] = c.encIn(1.0), c.encIn(1.0)
				b[0*n+0], b[1*n+0] = c.encIn(1.0), c.encIn(1.0)
				for i := range sa {
					sa[i] = 117 // 2^-10
				}
				for i := range sb {
					sb[i] = 117 // 2^-10
				}
			}
			acc := []float32{16.0, 0, 0, 0}
			got := make([]float32, m*n)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
				"a": a, "b": b, "acc": acc, "sa": sa, "sb": sb, "out": got,
			}); err != nil {
				t.Fatalf("%s float32 accumulation: %v", c.name, err)
			}
			if math.Float32bits(got[0]) != 0x41800000 {
				t.Errorf("%s float32 accumulation got 0x%08x (%v), want 0x41800000 (16.0)", c.name, math.Float32bits(got[0]), got[0])
			}
		}
	})
}

// TestEvalMmaFScaledExtremeScaleContract pins EvalBuffers' generic Tile IR
// reference contract on the Probe E extreme-scale inputs where |a*sa| exceeds
// float32 max (2^128) while |a*sa*b*sb| is finite or zero. EvalBuffers forms
// a*sa and b*sb in float64 before rounding (a*sa)*(b*sb) to float32, returning
// [448, 0] for MXFP8 E4M3, [57344, 0] for MXFP8 E5M2, and [6, 0] for MXFP4
// (V=32 and V=16). On GB10 (sm_121, Probe E in mmaf_scaled_native_test.go),
// MXFP8 agrees ([448, 0], [57344, 0]), whereas MXFP4 overflows intermediate
// a*sa in float32 and returns [+Inf, NaN].
func TestEvalMmaFScaledExtremeScaleContract(t *testing.T) {
	cases := []struct {
		name       string
		inElem     tileir.Type
		v          int
		maxIn      uint8
		oneIn      uint8
		wantFinite float32
	}{
		{"mxfp8_e4m3_v32", tileir.Float8E4M3, 32, 0x7e, 0x38, 448},
		{"mxfp8_e5m2_v32", tileir.Float8E5M2, 32, 0x7b, 0x3c, 57344},
		{"mxfp4_e2m1_e8m0_v32", tileir.Float4E2M1, 32, 0x07, 0x02, 6},
		{"mxfp4_e2m1_e8m0_v16", tileir.Float4E2M1, 16, 0x07, 0x02, 6},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m, k, n := 32, 32, 32
			ks := k / tc.v
			mod := buildMmaFScaledEvalModule(
				tc.inElem, tileir.Float8E8M0,
				[]int64{int64(m), int64(k)},
				[]int64{int64(k), int64(n)},
				[]int64{int64(m), int64(ks)},
				[]int64{int64(ks), int64(n)},
				[]int64{int64(m), int64(n)},
			)
			a := make([]uint8, m*k)
			b := make([]uint8, k*n)
			sa := make([]uint8, m*ks)
			sb := make([]uint8, ks*n)
			for i := range sa {
				sa[i] = 127 // 1.0
			}
			for i := range sb {
				sb[i] = 127 // 1.0
			}
			// Match Probe E raw operands:
			// Row 0, col 0: a=maxIn, sa=2^127 (0xfe), b=1.0, sb=2^-127 (0x00) => wantFinite.
			a[0*k+0], sa[0*ks+0], b[0*n+0], sb[0*n+0] = tc.maxIn, 0xfe, tc.oneIn, 0x00
			// Row 1, col 1: a=maxIn, sa=2^127 (0xfe), b=0.0, sb=2^-127 (0x00) => 0.
			a[1*k+0], sa[1*ks+0], b[0*n+1], sb[0*n+1] = tc.maxIn, 0xfe, 0, 0x00

			acc := make([]float32, m*n)
			got := make([]float32, m*n)
			if err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
				"a": a, "b": b, "acc": acc, "sa": sa, "sb": sb, "out": got,
			}); err != nil {
				t.Fatalf("EvalBuffers: %v", err)
			}
			if math.Float32bits(got[0]) != math.Float32bits(tc.wantFinite) {
				t.Errorf("got[0,0] = %v (0x%08x), want %v (0x%08x)", got[0], math.Float32bits(got[0]), tc.wantFinite, math.Float32bits(tc.wantFinite))
			}
			if math.Float32bits(got[1*n+1]) != 0 {
				t.Errorf("got[1,1] = %v (0x%08x), want +0 (0x00000000)", got[1*n+1], math.Float32bits(got[1*n+1]))
			}
		})
	}
}
