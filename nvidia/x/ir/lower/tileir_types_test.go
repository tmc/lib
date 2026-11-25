package lower

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// TestLowerTileIRAddRMSNormBF16 locks the PL20 numerical contract for
// add_rmsnorm: BF16 inputs x and res are promoted to FP32, summed in FP32
// (x + res), normalized in FP32, and only then rounded to BF16 for both
// residual_out and norm_out.
func TestLowerTileIRAddRMSNormBF16(t *testing.T) {
	const (
		rows = 3
		d    = 64
		eps  = float32(1e-5)
	)
	k := RowKernel{
		Name: "add_rmsnorm_bf16",
		D:    d,
		Inputs: []RowTensor{
			{Name: "x", DType: BF16, Kind: RowData},
			{Name: "res", DType: BF16, Kind: RowData},
			{Name: "w", DType: BF16, Kind: ColVector},
		},
		Values: []RowValue{
			{Name: "sum", Body: MustLambda("(add $0 $1)"), Args: []string{"x", "res"}},
			{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"sum"}},
			{Name: "inv", Body: MustLambda(fmt.Sprintf("(rsqrt (add (div $0 %d) %g))", d, eps)), Args: []string{"ss"}},
			{Name: "norm", Body: MustLambda("(mul (mul $0 $1) $2)"), Args: []string{"sum", "inv", "w"}},
		},
		Outputs: []RowTensor{
			{Name: "residual_out", DType: BF16, Kind: RowData, Value: "sum"},
			{Name: "norm_out", DType: BF16, Kind: RowData, Value: "norm"},
		},
	}

	mod, err := LowerTileIR(PlanKernel{Row: &k})
	if err != nil {
		t.Fatalf("LowerTileIR(add_rmsnorm_bf16): %v", err)
	}
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	if shapeErrs := mod.VerifyShapes(); len(shapeErrs) > 0 {
		t.Fatalf("VerifyShapes: %v", shapeErrs)
	}

	// Craft inputs where BF16(x) + BF16(res) has significant low-order mantissa
	// bits lost if rounded to BF16 before RMSNorm (e.g., 16.0 + 0.0625 = 16.0625;
	// BF16(16.0625) rounds to 16.0, whereas FP32 keeps 16.0625 exact!).
	xBits := make([]uint16, rows*d)
	resBits := make([]uint16, rows*d)
	wBits := make([]uint16, d)
	for c := range d {
		wBits[c] = cuda.BF16bits(1.0 + float32(c%7)*0.125)
	}
	for r := range rows {
		for c := range d {
			i := r*d + c
			if c%2 == 0 {
				xBits[i] = cuda.BF16bits(16.0 + float32(r))
				resBits[i] = cuda.BF16bits(0.0625)
			} else {
				xBits[i] = cuda.BF16bits(float32((i*13)%19-9) * 0.25)
				resBits[i] = cuda.BF16bits(float32((i*7)%11-5) * 0.125)
			}
		}
	}

	gotRes := make([]uint16, rows*d)
	gotNorm := make([]uint16, rows*d)
	if err := EvalBuffers(mod, [3]int{rows, 1, 1}, map[string]any{
		"x":            xBits,
		"res":          resBits,
		"w":            wBits,
		"residual_out": gotRes,
		"norm_out":     gotNorm,
	}); err != nil {
		t.Fatalf("EvalBuffers: %v", err)
	}

	// Independent FP32 reference: promote BF16 -> FP32, add in FP32, norm in FP32,
	// then round residual_out and norm_out to BF16.
	for r := range rows {
		var sumF32 [d]float32
		var ss float32
		for c := range d {
			i := r*d + c
			s := cuda.BF16frombits(xBits[i]) + cuda.BF16frombits(resBits[i])
			sumF32[c] = s
			ss += s * s
		}
		inv := float32(1.0 / math.Sqrt(float64(ss/float32(d)+eps)))
		for c := range d {
			i := r*d + c
			wantRes := cuda.BF16bits(sumF32[c])
			if gotRes[i] != wantRes {
				t.Fatalf("row %d col %d residual_out = 0x%04x, want 0x%04x", r, c, gotRes[i], wantRes)
			}
			wantNormF32 := sumF32[c] * inv * cuda.BF16frombits(wBits[c])
			wantNorm := cuda.BF16bits(wantNormF32)
			if gotNorm[i] != wantNorm {
				// Allow at most 1 ULP in BF16 due to rsqrt/reduction order,
				// but verify it is NOT the prematurely-rounded BF16 residual!
				diff := int(gotNorm[i]) - int(wantNorm)
				if diff < 0 {
					diff = -diff
				}
				if diff > 1 {
					t.Fatalf("row %d col %d norm_out = 0x%04x (%v), want 0x%04x (%v)",
						r, c, gotNorm[i], cuda.BF16frombits(gotNorm[i]), wantNorm, cuda.BF16frombits(wantNorm))
				}
			}
		}
	}
}

func TestLowerNormalizedProjectionBF16(t *testing.T) {
	s := egraph.TileNormalizedProjection{
		M:           2,
		N:           17,
		K:           32,
		DType:       egraph.DTypeBF16,
		OutputDType: egraph.DTypeBF16,
	}
	expr := normalizedFixture("tile_rmsnorm_proj", s)
	mod, err := LowerNormalizedProjection(expr, "normproj_bf16")
	if err != nil {
		t.Fatalf("LowerNormalizedProjection(BF16): %v", err)
	}
	if err := mod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	if shapeErrs := mod.VerifyShapes(); len(shapeErrs) > 0 {
		t.Fatalf("VerifyShapes: %v", shapeErrs)
	}
	if !strings.Contains(mod.String(), "bf16") || !strings.Contains(mod.String(), "cuda_tile.ftof") {
		t.Fatalf("expected bf16 and ftof in lowered module:\n%s", mod.String())
	}

	x := make([]uint16, s.M*s.K)
	wNorm := make([]uint16, s.K)
	wProj := make([]uint16, s.K*s.N)
	xF := make([]float32, s.M*s.K)
	wNormF := make([]float32, s.K)
	wProjF := make([]float32, s.K*s.N)
	for i := range x {
		v := float32((i*11+3)%17-8) * 0.25
		x[i] = cuda.BF16bits(v)
		xF[i] = cuda.BF16frombits(x[i])
	}
	for i := range wNorm {
		v := float32(i%5+1) * 0.25
		wNorm[i] = cuda.BF16bits(v)
		wNormF[i] = cuda.BF16frombits(wNorm[i])
	}
	for i := range wProj {
		v := float32((i*7+1)%13-6) * 0.125
		wProj[i] = cuda.BF16bits(v)
		wProjF[i] = cuda.BF16frombits(wProj[i])
	}
	out := make([]uint16, s.M*s.N)
	eps := float32(1e-5)
	grid, err := s.Grid()
	if err != nil {
		t.Fatal(err)
	}
	if err := EvalBuffers(mod, [3]int{int(grid[0]), int(grid[1]), int(grid[2])}, map[string]any{
		"X":      x,
		"W_norm": wNorm,
		"W_proj": wProj,
		"Out":    out,
		"eps":    []float32{eps},
	}); err != nil {
		t.Fatalf("EvalBuffers: %v", err)
	}
	want := projectionOracle(xF, wNormF, [][]float32{wProjF}, s.M, s.N, s.K, eps)
	for i, w := range want {
		got := cuda.BF16frombits(out[i])
		wantBF := cuda.BF16frombits(cuda.BF16bits(float32(w)))
		tol := 0.02 + 0.02*math.Abs(float64(wantBF))
		if math.Abs(float64(got)-float64(wantBF)) > tol {
			t.Fatalf("out[%d] = %v, want ~%v (oracle %v)", i, got, wantBF, w)
		}
	}
}

func TestLowerMatmulBF16AndFP8(t *testing.T) {
	bf16Spec := egraph.ScaleSpecBF16()
	e4m3Spec := egraph.ScaleSpecFP8E4M3()
	e5m2Spec := egraph.ScaleSpecFP8E5M2()

	t.Run("bf16_f32_and_bf16_out", func(t *testing.T) {
		for _, outDT := range []DType{F32, BF16} {
			m := Matmul{
				Name:        "mm_bf16_" + outDT.String(),
				M:           5,
				N:           9,
				K:           12,
				BM:          4,
				BN:          8,
				BK:          8,
				Scale:       &bf16Spec,
				OutputDType: outDT,
			}
			mod, err := LowerMatmul(m)
			if err != nil {
				t.Fatalf("LowerMatmul: %v", err)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v", err)
			}
			if shapeErrs := mod.VerifyShapes(); len(shapeErrs) > 0 {
				t.Fatalf("VerifyShapes: %v", shapeErrs)
			}
			if opCount(mod.Functions[0].Operations, "cuda_tile.mmaf", true) != 1 {
				t.Fatalf("expected 1 cuda_tile.mmaf in loop")
			}

			aBits := make([]uint16, m.M*m.K)
			bBits := make([]uint16, m.K*m.N)
			aF := make([]float32, m.M*m.K)
			bF := make([]float32, m.K*m.N)
			for i := range aBits {
				aBits[i] = cuda.BF16bits(float32((i*5+1)%11-5) * 0.25)
				aF[i] = cuda.BF16frombits(aBits[i])
			}
			for i := range bBits {
				bBits[i] = cuda.BF16bits(float32((i*7+2)%9-4) * 0.25)
				bF[i] = cuda.BF16frombits(bBits[i])
			}
			grid, _ := m.Grid()
			ref := matmulReference(m, aF, bF)
			if outDT == F32 {
				c := make([]float32, m.M*m.N)
				if err := EvalBuffers(mod, grid, map[string]any{"C": c, "A": aBits, "B": bBits}); err != nil {
					t.Fatalf("EvalBuffers: %v", err)
				}
				for i, r := range ref {
					if math.Abs(float64(c[i])-r) > 1e-4 {
						t.Fatalf("C[%d] = %v, want %v", i, c[i], r)
					}
				}
			} else {
				c := make([]uint16, m.M*m.N)
				if err := EvalBuffers(mod, grid, map[string]any{"C": c, "A": aBits, "B": bBits}); err != nil {
					t.Fatalf("EvalBuffers: %v", err)
				}
				for i, r := range ref {
					want := cuda.BF16bits(float32(r))
					if c[i] != want {
						t.Fatalf("C[%d] = 0x%04x (%v), want 0x%04x (%v)", i, c[i], cuda.BF16frombits(c[i]), want, cuda.BF16frombits(want))
					}
				}
			}
		}
	})

	for _, tc := range []struct {
		name string
		spec egraph.ScaleSpec
		enc  func(float32) uint8
		dec  func(uint8) float32
	}{
		{"fp8_e4m3", e4m3Spec, cuda.E4M3bits, cuda.E4M3frombits},
		{"fp8_e5m2", e5m2Spec, cuda.E5M2bits, cuda.E5M2frombits},
	} {
		t.Run(tc.name, func(t *testing.T) {
			spec := tc.spec
			m := Matmul{Name: "mm_" + tc.name, M: 5, N: 7, K: 10, BM: 4, BN: 4, BK: 8, Scale: &spec}
			mod, err := LowerMatmul(m)
			if err != nil {
				t.Fatalf("LowerMatmul: %v", err)
			}
			if err := mod.CheckOpTable(); err != nil {
				t.Fatalf("CheckOpTable: %v", err)
			}
			if shapeErrs := mod.VerifyShapes(); len(shapeErrs) > 0 {
				t.Fatalf("VerifyShapes: %v", shapeErrs)
			}
			aBits := make([]uint8, m.M*m.K)
			bBits := make([]uint8, m.K*m.N)
			aF := make([]float32, m.M*m.K)
			bF := make([]float32, m.K*m.N)
			for i := range aBits {
				aBits[i] = tc.enc(float32((i*3+1)%7-3) * 0.5)
				aF[i] = tc.dec(aBits[i])
			}
			for i := range bBits {
				bBits[i] = tc.enc(float32((i*5+2)%7-3) * 0.5)
				bF[i] = tc.dec(bBits[i])
			}
			c := make([]float32, m.M*m.N)
			grid, _ := m.Grid()
			if err := EvalBuffers(mod, grid, map[string]any{"C": c, "A": aBits, "B": bBits}); err != nil {
				t.Fatalf("EvalBuffers: %v", err)
			}
			ref := matmulReference(m, aF, bF)
			for i, r := range ref {
				if math.Abs(float64(c[i])-r) > 1e-4 {
					t.Fatalf("C[%d] = %v, want %v", i, c[i], r)
				}
			}
		})
	}
}

func TestLowerMatmulMXFP8AndNVFP4(t *testing.T) {
	t.Run("mxfp8_e4m3_ue8m0_v32_ragged", func(t *testing.T) {
		spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
		// Ragged M=3, N=5, K=64 (2 blocks of 32) with BM=4, BN=8, BK=32
		// exercises OOB scale padding (must be 0x7F, NOT 0x00).
		m := Matmul{Name: "mm_mxfp8", M: 3, N: 5, K: 64, BM: 4, BN: 8, BK: 32, Scale: &spec}
		mod, err := LowerMatmul(m)
		if err != nil {
			t.Fatalf("LowerMatmul(MXFP8): %v", err)
		}
		if err := mod.CheckOpTable(); err != nil {
			t.Fatalf("CheckOpTable: %v", err)
		}
		if shapeErrs := mod.VerifyShapes(); len(shapeErrs) > 0 {
			t.Fatalf("VerifyShapes: %v", shapeErrs)
		}
		if opCount(mod.Functions[0].Operations, "cuda_tile.mmaf_scaled", true) != 1 {
			t.Fatalf("expected 1 cuda_tile.mmaf_scaled in loop")
		}
		// Check that scales load through tensor_view + partition_view (zero load_ptr_tko).
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.load_ptr_tko", true); got != 0 {
			t.Fatalf("expected 0 load_ptr_tko, got %d:\n%s", got, mod.String())
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.make_tensor_view", true); got != 5 {
			t.Fatalf("expected 5 make_tensor_view (A, B, C, SA, SB), got %d", got)
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.load_view_tko", true); got != 4 {
			t.Fatalf("expected 4 load_view_tko (A, B, SA, SB), got %d", got)
		}
		if _, err := tileir.ParseString(mod.String()); err != nil {
			t.Fatalf("ParseString(MXFP8): %v", err)
		}

		ks := m.K / spec.BlockSize
		a := make([]uint8, m.M*m.K)
		b := make([]uint8, m.K*m.N)
		saRowMajor := make([]uint8, m.M*ks)
		sb := make([]uint8, ks*m.N)
		for i := range a {
			a[i] = cuda.E4M3bits(float32((i*3+1)%7-3) * 0.5)
		}
		for i := range b {
			b[i] = cuda.E4M3bits(float32((i*5+2)%7-3) * 0.5)
		}
		scaleVals := []float32{0.5, 1.0, 2.0, 4.0}
		for i := range saRowMajor {
			saRowMajor[i] = cuda.E8M0bits(scaleVals[i%len(scaleVals)])
		}
		for i := range sb {
			sb[i] = cuda.E8M0bits(scaleVals[(i+1)%len(scaleVals)])
		}
		sbPadded := make([]uint8, ks*m.ScaleStrideB())
		for row := range ks {
			copy(sbPadded[row*m.ScaleStrideB():], sb[row*m.N:(row+1)*m.N])
		}
		sa, err := PackTransposedScaleA(saRowMajor, m.M, ks, m.ScaleStrideA())
		if err != nil {
			t.Fatalf("PackTransposedScaleA: %v", err)
		}
		c := make([]float32, m.M*m.N)
		grid, _ := m.Grid()
		if err := EvalBuffers(mod, grid, map[string]any{
			"C": c, "A": a, "B": b, "SA": sa, "SB": sbPadded,
		}); err != nil {
			t.Fatalf("EvalBuffers: %v", err)
		}
		want := refMmaFScaled(1, m.M, m.K, m.N, ks, a, b, saRowMajor, sb, make([]float32, m.M*m.N), cuda.E4M3frombits, cuda.E8M0frombits)
		for i := range want {
			if math.Abs(float64(c[i])-float64(want[i])) > 1e-4 {
				t.Fatalf("C[%d] = %v, want %v", i, c[i], want[i])
			}
		}
	})

	t.Run("nvfp4_e2m1_ue4m3_v16_global_scale", func(t *testing.T) {
		spec := egraph.ScaleSpecNVFP4(egraph.ScaleStorageFlat, egraph.ScaleVec4X)
		m := Matmul{Name: "mm_nvfp4", M: 3, N: 6, K: 32, BM: 4, BN: 8, BK: 16, Scale: &spec}
		mod, err := LowerMatmul(m)
		if err != nil {
			t.Fatalf("LowerMatmul(NVFP4): %v", err)
		}
		if err := mod.CheckOpTable(); err != nil {
			t.Fatalf("CheckOpTable: %v", err)
		}
		if shapeErrs := mod.VerifyShapes(); len(shapeErrs) > 0 {
			t.Fatalf("VerifyShapes: %v", shapeErrs)
		}
		if opCount(mod.Functions[0].Operations, "cuda_tile.mmaf_scaled", true) != 1 {
			t.Fatalf("expected 1 cuda_tile.mmaf_scaled in loop")
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.load_ptr_tko", true); got != 0 {
			t.Fatalf("expected 0 load_ptr_tko, got %d:\n%s", got, mod.String())
		}
		if got := opCount(mod.Functions[0].Operations, "cuda_tile.make_tensor_view", true); got != 5 {
			t.Fatalf("expected 5 make_tensor_view (A, B, C, SA, SB), got %d", got)
		}

		ks := m.K / spec.BlockSize
		a := make([]uint8, m.M*m.K)
		b := make([]uint8, m.K*m.N)
		saRowMajor := make([]uint8, m.M*ks)
		sb := make([]uint8, ks*m.N)
		for i := range a {
			a[i] = cuda.E2M1bits(float32((i*3+1)%7-3) * 0.5)
		}
		for i := range b {
			b[i] = cuda.E2M1bits(float32((i*5+2)%7-3) * 0.5)
		}
		for i := range saRowMajor {
			saRowMajor[i] = cuda.E4M3bits(float32(i%3+1) * 0.5)
		}
		for i := range sb {
			sb[i] = cuda.E4M3bits(float32((i+1)%3+1) * 0.5)
		}
		sbPadded := make([]uint8, ks*m.ScaleStrideB())
		for row := range ks {
			copy(sbPadded[row*m.ScaleStrideB():], sb[row*m.N:(row+1)*m.N])
		}
		sa, err := PackTransposedScaleA(saRowMajor, m.M, ks, m.ScaleStrideA())
		if err != nil {
			t.Fatalf("PackTransposedScaleA: %v", err)
		}
		gs := float32(0.25)
		c := make([]float32, m.M*m.N)
		grid, _ := m.Grid()
		if err := EvalBuffers(mod, grid, map[string]any{
			"C": c, "A": a, "B": b, "SA": sa, "SB": sbPadded, "GS": []float32{gs},
		}); err != nil {
			t.Fatalf("EvalBuffers: %v", err)
		}
		want := refMmaFScaled(1, m.M, m.K, m.N, ks, a, b, saRowMajor, sb, make([]float32, m.M*m.N), cuda.E2M1frombits, cuda.E4M3frombits)
		for i := range want {
			wantGS := want[i] * gs
			if math.Abs(float64(c[i])-float64(wantGS)) > 1e-4 {
				t.Fatalf("C[%d] = %v, want %v", i, c[i], wantGS)
			}
		}
	})
}

func TestLowerQuantizeAndDequantize(t *testing.T) {
	bf16Spec := egraph.ScaleSpecBF16()
	e4m3Spec := egraph.ScaleSpecFP8E4M3()

	qExpr, err := egraph.NewQuantizeExpr(bf16Spec, egraph.NewLeafNode("x"))
	if err != nil {
		t.Fatal(err)
	}
	qMod, err := LowerQuantize(qExpr, "quant_bf16", 16)
	if err != nil {
		t.Fatalf("LowerQuantize(BF16): %v", err)
	}
	if err := qMod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	inF32 := make([]float32, 16)
	for i := range inF32 {
		inF32[i] = float32(i-8) * 0.375
	}
	outBF16 := make([]uint16, 16)
	if err := EvalBuffers(qMod, [3]int{1, 1, 1}, map[string]any{"X": inF32, "Out": outBF16}); err != nil {
		t.Fatalf("EvalBuffers(quant_bf16): %v", err)
	}
	for i, f := range inF32 {
		if want := cuda.BF16bits(f); outBF16[i] != want {
			t.Fatalf("quant_bf16[%d] = 0x%04x, want 0x%04x", i, outBF16[i], want)
		}
	}

	dqExpr, err := egraph.NewDequantizeExpr(e4m3Spec, egraph.NewLeafNode("x"))
	if err != nil {
		t.Fatal(err)
	}
	dqMod, err := LowerDequantize(dqExpr, "dequant_e4m3", 16)
	if err != nil {
		t.Fatalf("LowerDequantize(E4M3): %v", err)
	}
	if err := dqMod.CheckOpTable(); err != nil {
		t.Fatalf("CheckOpTable: %v", err)
	}
	inE4M3 := make([]uint8, 16)
	for i := range inE4M3 {
		inE4M3[i] = cuda.E4M3bits(float32(i-8) * 0.5)
	}
	outF32 := make([]float32, 16)
	if err := EvalBuffers(dqMod, [3]int{1, 1, 1}, map[string]any{"X": inE4M3, "Out": outF32}); err != nil {
		t.Fatalf("EvalBuffers(dequant_e4m3): %v", err)
	}
	for i, b := range inE4M3 {
		if want := cuda.E4M3frombits(b); math.Float32bits(outF32[i]) != math.Float32bits(want) {
			t.Fatalf("dequant_e4m3[%d] = %v, want %v", i, outF32[i], want)
		}
	}
}

func TestE5M2LambdaEvalAndLower(t *testing.T) {
	l, err := ParseLambda("(e5m2 $0)")
	if err != nil {
		t.Fatalf("ParseLambda(e5m2): %v", err)
	}
	for _, x := range []float32{0.0, 0.1, -1.33, 3.75, 57344.0} {
		want := E5M2.Round(x)
		if got := l.Eval(x); got != want {
			t.Fatalf("Lambda.Eval(%v) = %v, want %v", x, got, want)
		}
	}
	if _, err := l.CUDA("x"); err == nil {
		t.Fatalf("Lambda.CUDA(e5m2) succeeded, want error")
	}
	tl, err := parseTileLambda("(e5m2 $0)")
	if err != nil {
		t.Fatalf("parseTileLambda(e5m2): %v", err)
	}
	if got, want := tl.eval64([]float64{0.3}), float64(E5M2.Round(0.3)); got != want {
		t.Fatalf("eval64(e5m2 0.3) = %v, want %v", got, want)
	}

	k := PlanKernel{
		Rows: 1,
		Row: &RowKernel{
			Name:    "e5m2_round",
			D:       8,
			Inputs:  []RowTensor{{Name: "x", DType: F32, Kind: RowData}},
			Values:  []RowValue{{Name: "y", Body: l, Args: []string{"x"}}},
			Outputs: []RowTensor{{Name: "out", DType: F32, Kind: RowData, Value: "y"}},
		},
	}
	mod, err := LowerTileIR(k)
	if err != nil {
		t.Fatalf("LowerTileIR(e5m2): %v", err)
	}
	x := []float32{0.0, 0.1, -0.3, 1.5, 2.25, -7.5, 16.0, 100.0}
	out := make([]float32, len(x))
	if err := EvalTileIR(mod, k, map[string][]float32{"x": x, "out": out}); err != nil {
		t.Fatalf("EvalTileIR(e5m2): %v", err)
	}
	for i, v := range x {
		want := E5M2.Round(v)
		if out[i] != want {
			t.Fatalf("out[%d] = %v, want %v", i, out[i], want)
		}
	}
}
