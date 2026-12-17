package parity_test

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/parity"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	cudaprofparity "github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

func TestDecodeExhaustiveAgainstCUDAOracle(t *testing.T) {
	// Exhaustively verify all 65,536 BF16 bit patterns against cuda.BF16frombits.
	bf16Raw := make([]byte, 65536*2)
	for i := 0; i < 65536; i++ {
		binary.LittleEndian.PutUint16(bf16Raw[i*2:i*2+2], uint16(i))
	}
	bf16Dec, err := parity.DecodeTensor(bf16Raw, parity.DTypeBF16, 256, 256)
	if err != nil {
		t.Fatalf("DecodeTensor(bf16): %v", err)
	}
	if bf16Dec.AllFinite {
		t.Fatal("expected AllFinite=false when sweeping all 65536 bf16 bit patterns")
	}
	if _, err := parity.Decode(bf16Raw, parity.DTypeBF16, 256, 256); !errors.Is(err, parity.ErrNonFinite) {
		t.Fatalf("Decode(bf16 all-bits) err = %v, want ErrNonFinite", err)
	}
	bf16Checked := 0
	for i := 0; i < 65536; i++ {
		want := float64(cuda.BF16frombits(uint16(i)))
		got := bf16Dec.Values[i]
		if math.IsNaN(want) {
			if !math.IsNaN(got) {
				t.Fatalf("bf16 0x%04x: got %v, want NaN", i, got)
			}
		} else if math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("bf16 0x%04x: got %v (0x%x), want %v (0x%x)", i, got, math.Float64bits(got), want, math.Float64bits(want))
		}
		bf16Checked++
	}
	if bf16Checked < 1000 {
		t.Fatalf("oracle floor not met: %d", bf16Checked)
	}

	// Exhaustively verify all 65,536 F16 bit patterns against cuda.F16frombits.
	f16Raw := make([]byte, 65536*2)
	for i := 0; i < 65536; i++ {
		binary.LittleEndian.PutUint16(f16Raw[i*2:i*2+2], uint16(i))
	}
	f16Dec, err := parity.DecodeTensor(f16Raw, parity.DTypeF16, 256, 256)
	if err != nil {
		t.Fatalf("DecodeTensor(f16): %v", err)
	}
	if f16Dec.AllFinite {
		t.Fatal("expected AllFinite=false when sweeping all 65536 f16 bit patterns")
	}
	f16Checked := 0
	for i := 0; i < 65536; i++ {
		want := float64(cuda.F16frombits(uint16(i)))
		got := f16Dec.Values[i]
		if math.IsNaN(want) {
			if !math.IsNaN(got) {
				t.Fatalf("f16 0x%04x: got %v, want NaN", i, got)
			}
		} else if math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("f16 0x%04x: got %v (0x%x), want %v (0x%x)", i, got, math.Float64bits(got), want, math.Float64bits(want))
		}
		f16Checked++
	}
	if f16Checked < 1000 {
		t.Fatalf("oracle floor not met: %d", f16Checked)
	}

	// Exhaustively verify all 256 FP8 E4M3FN bit patterns against cuda.E4M3frombits
	// and 2,048 float32 values against cuda.E4M3bits.
	fp8Raw := make([]byte, 256)
	for i := 0; i < 256; i++ {
		fp8Raw[i] = byte(i)
	}
	fp8Dec, err := parity.DecodeTensor(fp8Raw, parity.DTypeFP8E4M3FN, 16, 16)
	if err != nil {
		t.Fatalf("DecodeTensor(fp8e4m3fn): %v", err)
	}
	if fp8Dec.AllFinite || fp8Dec.NonFiniteCount != 2 {
		t.Fatalf("fp8e4m3fn finiteness = (%v, %d), want (false, 2) for 0x7f and 0xff", fp8Dec.AllFinite, fp8Dec.NonFiniteCount)
	}
	for i := 0; i < 256; i++ {
		want := float64(cuda.E4M3frombits(uint8(i)))
		got := fp8Dec.Values[i]
		if math.IsNaN(want) {
			if !math.IsNaN(got) {
				t.Fatalf("fp8 0x%02x: got %v, want NaN", i, got)
			}
		} else if math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("fp8 0x%02x: got %v, want %v", i, got, want)
		}
	}

	probeVals := make([]float64, 2048)
	for i := range probeVals {
		probeVals[i] = (float64(i) - 1024.0) * 0.53125
	}
	encFP8, err := parity.Encode(probeVals, parity.DTypeFP8E4M3FN, 32, 64)
	if err != nil {
		t.Fatalf("Encode(fp8e4m3fn): %v", err)
	}
	for i, v := range probeVals {
		want := cuda.E4M3bits(float32(v))
		if encFP8[i] != want {
			t.Fatalf("Encode fp8[%d] (%g) = 0x%02x, want 0x%02x", i, v, encFP8[i], want)
		}
	}
}

func TestDecodeQ81AndBounds(t *testing.T) {
	// Construct a manual 2x32 Q8_1 tensor (2 blocks * 36 bytes = 72 bytes).
	raw := make([]byte, 72)
	d0 := cuda.F16bits(0.5)
	s0 := cuda.F16bits(0.5 * (-16))
	binary.LittleEndian.PutUint16(raw[0:2], d0)
	binary.LittleEndian.PutUint16(raw[2:4], s0)
	for m := 0; m < 32; m++ {
		q := int8(m - 16)
		raw[4+m] = byte(q)
	}
	d1 := cuda.F16bits(0.25)
	s1 := cuda.F16bits(0.25 * 32)
	binary.LittleEndian.PutUint16(raw[36:38], d1)
	binary.LittleEndian.PutUint16(raw[38:40], s1)
	for m := 0; m < 32; m++ {
		raw[40+m] = byte(int8(1))
	}

	vals, err := parity.Decode(raw, parity.DTypeQ8_1, 2, 32)
	if err != nil {
		t.Fatalf("Decode(q8_1): %v", err)
	}
	for m := 0; m < 32; m++ {
		want := 0.5 * float64(m-16)
		if vals[m] != want {
			t.Fatalf("block0[%d] = %g, want %g", m, vals[m], want)
		}
	}
	for m := 0; m < 32; m++ {
		if vals[32+m] != 0.25 {
			t.Fatalf("block1[%d] = %g, want 0.25", m, vals[32+m])
		}
	}

	// Corrupting the s header with f16 NaN (0x7e00) must fail closed on Decode.
	badS := slices.Clone(raw)
	binary.LittleEndian.PutUint16(badS[2:4], 0x7e00)
	if _, err := parity.Decode(badS, parity.DTypeQ8_1, 2, 32); !errors.Is(err, parity.ErrNonFinite) {
		t.Fatalf("Decode(q8_1 NaN s-header) = %v, want ErrNonFinite", err)
	}

	// Wrong byte lengths and unaligned q8_1 column counts must be rejected.
	if _, err := parity.Decode(raw[:71], parity.DTypeQ8_1, 2, 32); err == nil {
		t.Fatal("accepted truncated q8_1 buffer")
	}
	if _, err := parity.Decode(raw, parity.DTypeQ8_1, 2, 30); err == nil {
		t.Fatal("accepted q8_1 cols not divisible by 32")
	}
	if _, err := parity.Decode([]byte{1, 2, 3}, parity.DTypeF32, 1, 1); err == nil {
		t.Fatal("accepted 3-byte f32 buffer")
	}

	// JSON tensor loader ({"logits":[...]} and 2D array).
	td := t.TempDir()
	jsonPath := filepath.Join(td, "frontier.logits.json")
	if err := os.WriteFile(jsonPath, []byte(`{"logits":[1.5, -2.0, 0.25, 4.0]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	jt, err := parity.LoadTensorFile(jsonPath, parity.DTypeF32, 1, 4)
	if err != nil {
		t.Fatalf("LoadTensorFile(json): %v", err)
	}
	if !jt.AllFinite || !slices.Equal(jt.Values, []float64{1.5, -2.0, 0.25, 4.0}) {
		t.Fatalf("unexpected JSON tensor: %+v", jt)
	}
}

func TestTensorBOSOutlierAndNonBOS(t *testing.T) {
	// 10 rows x 4 cols:
	// Row 0 has norm^2 = 4 * 15^2 = 900.
	// Rows 1..9 each have norm^2 = 4 * 0.5^2 = 1.
	// Total ref Frobenius norm^2 = 909 -> row 0 share = 900/909 = 99.0099% (> 80%).
	// Plant zero error on row 0 and 20% relative error on rows 1..9:
	// Aggregate Frobenius rel-RMSE is diluted to sqrt(9 * 0.04 / 909) = 0.0199,
	// whereas non-BOS median/max rel-RMSE is 0.20!
	const rows, cols = 10, 4
	ref := make([]float64, rows*cols)
	cand := make([]float64, rows*cols)
	for c := 0; c < cols; c++ {
		ref[c] = 15.0
		cand[c] = 15.0
	}
	for r := 1; r < rows; r++ {
		for c := 0; c < cols; c++ {
			ref[r*cols+c] = 0.5
			cand[r*cols+c] = 0.6 // +20% relative error
		}
	}

	rep, err := parity.CompareTensors(ref, cand, rows, cols, parity.DefaultTensorOpts())
	if err != nil {
		t.Fatalf("CompareTensors: %v", err)
	}
	if !rep.OutlierDominated {
		t.Fatal("expected OutlierDominated=true")
	}
	if len(rep.Warnings) == 0 || !strings.Contains(rep.Warnings[0], "OUTLIER_DOMINATED: row 0 carries 99.0%") {
		t.Fatalf("warnings = %v, want OUTLIER_DOMINATED row 0 99.0%%", rep.Warnings)
	}
	wantShare := 900.0 / 909.0
	if math.Abs(rep.Row0RefEnergyShare-wantShare) > 1e-12 {
		t.Fatalf("Row0RefEnergyShare = %.12f, want %.12f", rep.Row0RefEnergyShare, wantShare)
	}
	wantAgg := math.Sqrt((9.0 * 0.04) / 909.0)
	if math.Abs(rep.AggregateRelRMSE-wantAgg) > 1e-12 {
		t.Fatalf("AggregateRelRMSE = %.12f, want %.12f", rep.AggregateRelRMSE, wantAgg)
	}
	if rep.NonBOS == nil {
		t.Fatal("expected non-nil NonBOS summary")
	}
	if rep.NonBOS.RowCount != rows-1 {
		t.Fatalf("NonBOS.RowCount = %d, want %d", rep.NonBOS.RowCount, rows-1)
	}
	if math.Abs(rep.NonBOS.AggregateRelRMSE-0.20) > 1e-12 || math.Abs(rep.NonBOS.MedianRelRMSE-0.20) > 1e-12 || math.Abs(rep.NonBOS.MaxRelRMSE-0.20) > 1e-12 {
		t.Fatalf("NonBOS = %+v, want agg=0.20 median=0.20 max=0.20", rep.NonBOS)
	}
	if rep.NonBOS.MaxRelRMSERow != 1 {
		t.Fatalf("NonBOS.MaxRelRMSERow = %d, want 1 (1-based non-BOS row index)", rep.NonBOS.MaxRelRMSERow)
	}
}

func TestTensorPerDimAndRank1SVD(t *testing.T) {
	// 12 rows x 256 cols: plant an exact rank-1 outer-product perturbation
	// concentrated solely on dims 27 and 216 (with row 0 untouched so power
	// iteration must not assume row 0 is non-zero).
	const rows, cols = 12, 256
	ref := make([]float64, rows*cols)
	cand := make([]float64, rows*cols)
	for i := range ref {
		ref[i] = 1.0 + 0.01*float64(i%17)
		cand[i] = ref[i]
	}
	u := make([]float64, rows)
	for r := 1; r < rows; r++ {
		u[r] = float64(r) * 0.1
	}
	// v has support only on dim 216 (weight 0.8) and dim 27 (weight -0.6).
	for r := 0; r < rows; r++ {
		cand[r*cols+216] += u[r] * 0.8
		cand[r*cols+27] += u[r] * (-0.6)
	}

	opts := parity.DefaultTensorOpts()
	opts.SVDTopK = 3
	rep, err := parity.CompareTensors(ref, cand, rows, cols, opts)
	if err != nil {
		t.Fatalf("CompareTensors: %v", err)
	}
	if rep.Sigma1EnergyFrac < 0.999999 {
		t.Fatalf("Sigma1EnergyFrac = %.9f, want > 0.999999 for exact rank-1 diff", rep.Sigma1EnergyFrac)
	}
	if len(rep.TopDims) < 2 || rep.TopDims[0].Dim != 216 || rep.TopDims[1].Dim != 27 {
		t.Fatalf("TopDims = %+v, want dims [216, 27]", rep.TopDims)
	}
	if math.Abs(rep.TopDims[0].EnergyShare-0.64) > 1e-12 || math.Abs(rep.TopDims[1].EnergyShare-0.36) > 1e-12 {
		t.Fatalf("TopDims shares = (%.6f, %.6f), want (0.64, 0.36)", rep.TopDims[0].EnergyShare, rep.TopDims[1].EnergyShare)
	}

	// Negative control: isotropic diagonal perturbation of equal singular values across 8x8
	// must report Sigma1EnergyFrac = 1/8 = 0.125 (well below rank-1 0.7 threshold).
	refIso := make([]float64, 64)
	candIso := make([]float64, 64)
	for i := range refIso {
		refIso[i] = 1.0
		candIso[i] = 1.0
	}
	for d := 0; d < 8; d++ {
		candIso[d*8+d] += 0.05
	}
	repIso, err := parity.CompareTensors(refIso, candIso, 8, 8, parity.DefaultTensorOpts())
	if err != nil {
		t.Fatalf("CompareTensors(iso): %v", err)
	}
	if math.Abs(repIso.Sigma1EnergyFrac-0.125) > 1e-9 {
		t.Fatalf("isotropic Sigma1EnergyFrac = %.9f, want 0.125", repIso.Sigma1EnergyFrac)
	}
}

func TestTensorLogitsAndKL(t *testing.T) {
	// Row 0: closed-form KL test + -exclude-id masking token 1 (EOS).
	// Without token 1, active tokens are {0, 2, 3}:
	//   ref  active logits: [2.0, 0.0, 0.0]
	//   cand active logits: [1.0, 1.0, 0.0]
	// Row 1: exact tie between +0.0 at token 2 and -0.0 at token 0 -> ascending ID 0 must win!
	negZero := math.Copysign(0.0, -1.0)
	ref := []float64{
		2.0, 99.0, 0.0, 0.0,
		negZero, -5.0, 0.0, -1.0,
	}
	cand := []float64{
		1.0, 88.0, 1.0, 0.0,
		-1.0, -5.0, 0.0, -0.5,
	}
	opts := parity.DefaultTensorOpts()
	opts.Logits = true
	opts.TopK = 3
	opts.ExcludeIDs = []int{1}

	rep, err := parity.CompareTensors(ref, cand, 2, 4, opts)
	if err != nil {
		t.Fatalf("CompareTensors(logits): %v", err)
	}
	if rep.Passed {
		t.Fatal("expected Passed=false because row 1 top-1 differs (token 0 vs token 2)")
	}
	ls := rep.Logits
	if ls == nil {
		t.Fatal("nil LogitSummary")
	}
	// Row 0: both ref (2.0 at ID 0) and cand (tie 1.0 at IDs 0 and 2 -> ascending ID 0 wins!) have top1 == 0.
	// Row 1: ref has tie (-0.0 at ID 0 vs +0.0 at ID 2 -> ascending ID 0 wins), cand has top1 == 2.
	if ls.TokenAgree != 1 || ls.TokenTotal != 2 || ls.FirstMismatchRow != 1 {
		t.Fatalf("logit agreement = %+v, want agree=1/2 first_mismatch=1", ls)
	}

	// Verify closed-form KL(ref[0] || cand[0]) over active {0, 2, 3}:
	zRef := math.Exp(2) + 2.0
	zCand := 2*math.Exp(1) + 1.0
	p0 := math.Exp(2) / zRef
	p2 := 1.0 / zRef
	wantKL0 := p0*(2-math.Log(zRef)-(1-math.Log(zCand))) +
		p2*(0-math.Log(zRef)-(1-math.Log(zCand))) +
		p2*(0-math.Log(zRef)-(0-math.Log(zCand)))

	// Re-run on row 0 alone to inspect exact row-0 KL and margin.
	rep0, err := parity.CompareTensors(ref[:4], cand[:4], 1, 4, opts)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(rep0.Logits.MaxKL-wantKL0) > 1e-14 {
		t.Fatalf("row0 KL = %.16f, want %.16f", rep0.Logits.MaxKL, wantKL0)
	}
	if math.Abs(rep0.Logits.LastRow.RefMargin12-2.0) > 1e-14 || math.Abs(rep0.Logits.LastRow.CandMargin12-0.0) > 1e-14 {
		t.Fatalf("margins = (%g, %g), want (2.0, 0.0)", rep0.Logits.LastRow.RefMargin12, rep0.Logits.LastRow.CandMargin12)
	}
}

func TestCompareTapDirsAndRoPEPhase(t *testing.T) {
	// 1. RoPE complex phase oracle: rotate pair 3 by 0.25 rad and pair 5 by -0.60 rad.
	const rows, cols = 8, 16
	ref := make([]float64, rows*cols)
	cand := make([]float64, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			v := math.Sin(float64(r*cols+c+1) * 0.37)
			ref[r*cols+c] = v
			cand[r*cols+c] = v
		}
		for _, rot := range []struct {
			pair  int
			theta float64
		}{{1, 0.25}, {3, -0.60}} {
			c0 := 8 + 2*rot.pair
			xr, xi := ref[r*cols+c0], ref[r*cols+c0+1]
			cs, sn := math.Cos(rot.theta), math.Sin(rot.theta)
			cand[r*cols+c0] = xr*cs - xi*sn
			cand[r*cols+c0+1] = xr*sn + xi*cs
		}
	}
	opts := parity.DefaultTensorOpts()
	opts.RoPETailStart = 8
	opts.RoPETailEnd = 16
	rep, err := parity.CompareTensors(ref, cand, rows, cols, opts)
	if err != nil {
		t.Fatalf("CompareTensors(rope): %v", err)
	}
	if rep.RoPEPhase == nil || rep.RoPEPhase.MaxPhasePair != 3 || math.Abs(rep.RoPEPhase.MaxPhaseRad-0.60) > 1e-12 {
		t.Fatalf("RoPEPhase = %+v, want pair=3 rad=0.60", rep.RoPEPhase)
	}

	// 2. Tap-dir chain verification + first diverging tap isolation.
	refDir := filepath.Join(t.TempDir(), "ref")
	candDir := filepath.Join(t.TempDir(), "cand")
	if err := os.MkdirAll(refDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(candDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeTap := func(dir, name string, vals []float64) {
		t.Helper()
		b, err := parity.Encode(vals, parity.DTypeF32, 1, len(vals))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	v0 := []float64{1, 2, 3, 4}
	v1 := []float64{2, 3, 4, 5}
	v2Ref := []float64{4, 5, 6, 7}
	v2Cand := []float64{4, 5, 6.5, 7} // diverges at L01.ffn_norm
	v2Forced := []float64{4, 5, 6.5, 7}

	for _, dir := range []string{refDir, candDir} {
		writeTap(dir, "P0064.L00.in.f32", v0)
		writeTap(dir, "P0064.L00.out.f32", v1)
		writeTap(dir, "P0064.L01.in.f32", v1) // matches L00.out
	}
	writeTap(refDir, "P0064.L01.ffn_norm.f32", v2Ref)
	writeTap(refDir, "P0064.L01.out.f32", v2Ref)
	writeTap(candDir, "P0064.L01.ffn_norm.f32", v2Cand)
	writeTap(candDir, "P0064.L01.ffn_norm.forced.f32", v2Forced)
	writeTap(candDir, "P0064.L01.out.f32", v2Cand)

	tbRep, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{RelTol: 1e-3})
	if err != nil {
		t.Fatalf("CompareTapDirs: %v", err)
	}
	if tbRep.Passed || tbRep.ChainVerified || tbRep.VerifiedEdgeCount != 1 || tbRep.FirstBadPos != 64 || tbRep.FirstBadLayer != 1 || tbRep.FirstBadTap != "ffn_norm" {
		t.Fatalf("CompareTapDirs = %+v, want Passed=false ChainVerified=false VerifiedEdgeCount=1 FirstBad=(pos=64, layer=1, tap=ffn_norm)", tbRep)
	}

	// When all taps match and a continuity edge (L00.out == L01.in) is verified on both sides, ChainVerified must be true.
	writeTap(candDir, "P0064.L01.ffn_norm.f32", v2Ref)
	writeTap(candDir, "P0064.L01.out.f32", v2Ref)
	tbPass, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{RelTol: 1e-3})
	if err != nil {
		t.Fatalf("CompareTapDirs(pass): %v", err)
	}
	if !tbPass.Passed || !tbPass.ChainVerified || tbPass.VerifiedEdgeCount != 1 || tbPass.FirstBadPos != -1 || tbPass.FirstBadLayer != -1 {
		t.Fatalf("CompareTapDirs(pass) = %+v, want Passed=true ChainVerified=true VerifiedEdgeCount=1", tbPass)
	}

	// Break L01.in != L00.out chain invariant in candDir and confirm rejection.
	writeTap(candDir, "P0064.L01.in.f32", []float64{2, 3, 4, 99})
	if _, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{RelTol: 1e-3}); err == nil || !strings.Contains(err.Error(), "chain broken") {
		t.Fatalf("broken chain err = %v, want chain broken error", err)
	}
}

func TestCompareTapDirsP0Controls(t *testing.T) {
	writeF32 := func(t *testing.T, dir, name string, vals []float64) {
		t.Helper()
		b, err := parity.Encode(vals, parity.DTypeF32, 1, len(vals))
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}

	t.Run("missing_ref_tap_fails_closed_and_allow_partial_non_qualifying", func(t *testing.T) {
		refDir := filepath.Join(t.TempDir(), "ref")
		candDir := filepath.Join(t.TempDir(), "cand")
		if err := os.MkdirAll(refDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(candDir, 0o755); err != nil {
			t.Fatal(err)
		}
		writeF32(t, refDir, "P31.L0.ffn_norm.f32", []float64{1, 2})
		writeF32(t, candDir, "P31.L0.ffn_norm.f32", []float64{1, 2})
		writeF32(t, refDir, "P31.L0.ffn_shexp.f32", []float64{1, 2})
		writeF32(t, candDir, "P31.L0.extra_tap.f32", []float64{1, 2})

		rep, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{RelTol: 0.001})
		if err != nil {
			t.Fatalf("CompareTapDirs: %v", err)
		}
		if rep.Passed || rep.Partial || rep.ChainVerified {
			t.Fatalf("default missing-ref rep = %+v, want Passed=false Partial=false ChainVerified=false", rep)
		}
		if rep.RefCount != 2 || rep.CandCount != 2 || rep.MatchedCount != 1 || rep.VerifiedEdgeCount != 0 {
			t.Fatalf("counts = (ref=%d cand=%d matched=%d edges=%d), want (2,2,1,0)",
				rep.RefCount, rep.CandCount, rep.MatchedCount, rep.VerifiedEdgeCount)
		}
		if !slices.Equal(rep.MissingRefKeys, []string{"P0031.L00.ffn_shexp"}) {
			t.Fatalf("MissingRefKeys = %v, want [P0031.L00.ffn_shexp]", rep.MissingRefKeys)
		}
		if !slices.Equal(rep.ExtraCandKeys, []string{"P0031.L00.extra_tap"}) {
			t.Fatalf("ExtraCandKeys = %v, want [P0031.L00.extra_tap]", rep.ExtraCandKeys)
		}

		// Opt-in partial mode marks Partial=true and keeps ChainVerified=false (non-qualifying).
		partRep, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{RelTol: 0.001, AllowPartial: true})
		if err != nil {
			t.Fatalf("CompareTapDirs(AllowPartial): %v", err)
		}
		if !partRep.Passed || !partRep.Partial || partRep.ChainVerified || partRep.VerifiedEdgeCount != 0 {
			t.Fatalf("partial rep = %+v, want Passed=true Partial=true ChainVerified=false VerifiedEdgeCount=0", partRep)
		}
		rec, err := parity.BuildTapReceipt(partRep, parity.ReceiptMeta{})
		if err != nil {
			t.Fatalf("BuildTapReceipt(partial): %v", err)
		}
		if rec.Passed || !strings.Contains(rec.Detail, "partial=true") || !strings.Contains(rec.Detail, "non_qualifying=true") {
			t.Fatalf("partial receipt must be non-qualifying: %+v", rec)
		}
	})

	t.Run("combined_thresholds_enforce_max_abs_and_cos_min", func(t *testing.T) {
		refDir := filepath.Join(t.TempDir(), "ref")
		candDir := filepath.Join(t.TempDir(), "cand")
		if err := os.MkdirAll(refDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(candDir, 0o755); err != nil {
			t.Fatal(err)
		}
		writeF32(t, refDir, "P31.L0.ffn_norm.f32", []float64{1, 2})
		writeF32(t, candDir, "P31.L0.ffn_norm.f32", []float64{1, 2})
		writeF32(t, refDir, "P31.L0.ffn_shexp.f32", []float64{1, 2})
		writeF32(t, candDir, "P31.L0.ffn_shexp.f32", []float64{1, 3})

		// rel_rmse = 1/sqrt(5) = 0.4472 <= 0.5, but max_abs_diff = 1.0 > 0.05 => MUST fail!
		rep, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{RelTol: 0.5, MaxAbsMax: 0.05})
		if err != nil {
			t.Fatalf("CompareTapDirs: %v", err)
		}
		if rep.Passed || rep.ChainVerified || rep.FirstBadPos != 31 || rep.FirstBadLayer != 0 || rep.FirstBadTap != "ffn_shexp" {
			t.Fatalf("combined threshold rep = %+v, want Passed=false FirstBad=(pos=31, layer=0, tap=ffn_shexp)", rep)
		}
		// CosineMin gate (actual cosine ~0.98995 < 0.995 => MUST fail!).
		cosRep, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{RelTol: 0.5, CosineMin: 0.995})
		if err != nil {
			t.Fatalf("CompareTapDirs(CosineMin): %v", err)
		}
		if cosRep.Passed || cosRep.FirstBadPos != 31 || cosRep.FirstBadLayer != 0 {
			t.Fatalf("CosineMin rep = %+v, want Passed=false", cosRep)
		}
		// Even when all gates pass, zero verified edges must keep ChainVerified=false!
		passRep, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{RelTol: 0.5, MaxAbsMax: 2.0})
		if err != nil {
			t.Fatalf("CompareTapDirs(pass no edges): %v", err)
		}
		if !passRep.Passed || passRep.ChainVerified || passRep.VerifiedEdgeCount != 0 {
			t.Fatalf("zero-edge passing rep = %+v, want Passed=true ChainVerified=false VerifiedEdgeCount=0", passRep)
		}
	})

	t.Run("tap_receipt_keeps_pos_and_layer_separate", func(t *testing.T) {
		refDir := filepath.Join(t.TempDir(), "ref")
		candDir := filepath.Join(t.TempDir(), "cand")
		if err := os.MkdirAll(refDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(candDir, 0o755); err != nil {
			t.Fatal(err)
		}
		writeF32(t, refDir, "P31.L2.ffn_shexp.f32", []float64{1, 2})
		writeF32(t, candDir, "P31.L2.ffn_shexp.f32", []float64{1, 3})

		rep, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{MaxAbsMax: 0.05})
		if err != nil {
			t.Fatal(err)
		}
		if rep.FirstBadPos != 31 || rep.FirstBadLayer != 2 || rep.FirstBadTap != "ffn_shexp" {
			t.Fatalf("coords = (pos=%d layer=%d tap=%s), want (31, 2, ffn_shexp)", rep.FirstBadPos, rep.FirstBadLayer, rep.FirstBadTap)
		}
		rec, err := parity.BuildTapReceipt(rep, parity.ReceiptMeta{})
		if err != nil {
			t.Fatal(err)
		}
		if rec.FirstDiffPos != 31 {
			t.Fatalf("receipt FirstDiffPos = %d, want 31 (token pos, NOT layer 2)", rec.FirstDiffPos)
		}
		if !strings.Contains(rec.Detail, "first_bad_pos=31") || !strings.Contains(rec.Detail, "first_bad_layer=2") || !strings.Contains(rec.Detail, "first_bad_tap=ffn_shexp") {
			t.Fatalf("receipt Detail = %q, want separate pos/layer/tap fields", rec.Detail)
		}
	})

	t.Run("tap_map_ds4_native_names", func(t *testing.T) {
		refDir := filepath.Join(t.TempDir(), "ref")
		candDir := filepath.Join(t.TempDir(), "cand")
		if err := os.MkdirAll(refDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(candDir, 0o755); err != nil {
			t.Fatal(err)
		}
		writeF32(t, refDir, "c_ffn_norm-0_pos31.bin", []float64{1, 2})
		writeF32(t, candDir, "go-L00-ffn_norm-pos31.f32le", []float64{1, 2})
		writeF32(t, refDir, "c_ffn_shexp-0_pos31.bin", []float64{1, 2})
		writeF32(t, candDir, "go-L00-ffn_shexp-pos31.f32le", []float64{1, 3})

		flatJSON := `{
			"c_ffn_norm-0_pos31.bin":       {"position": 31, "layer": 0, "tap": "ffn_norm", "dtype": "f32"},
			"go-L00-ffn_norm-pos31.f32le":  {"position": 31, "layer": 0, "tap": "ffn_norm", "dtype": "f32le"},
			"c_ffn_shexp-0_pos31.bin":      {"position": 31, "layer": 0, "tap": "ffn_shexp", "dtype": "f32"},
			"go-L00-ffn_shexp-pos31.f32le": {"position": 31, "layer": 0, "tap": "ffn_shexp", "dtype": "f32le"}
		}`
		tm, err := parity.ParseTapDirMap([]byte(flatJSON))
		if err != nil {
			t.Fatalf("ParseTapDirMap(flat): %v", err)
		}
		rep, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{MaxAbsMax: 0.05, TapMap: tm})
		if err != nil {
			t.Fatalf("CompareTapDirs(TapMap): %v", err)
		}
		if rep.Passed || rep.RefCount != 2 || rep.CandCount != 2 || rep.MatchedCount != 2 ||
			rep.FirstBadPos != 31 || rep.FirstBadLayer != 0 || rep.FirstBadTap != "ffn_shexp" {
			t.Fatalf("TapMap rep = %+v", rep)
		}

		// Split ref/cand map JSON also works.
		splitJSON := `{
			"ref":  {"c_ffn_norm-0_pos31.bin":      {"position": 31, "layer": 0, "tap": "ffn_norm", "dtype": "f32"}},
			"cand": {"go-L00-ffn_norm-pos31.f32le": {"position": 31, "layer": 0, "tap": "ffn_norm", "dtype": "f32"}}
		}`
		splitMap, err := parity.ParseTapDirMap([]byte(splitJSON))
		if err != nil {
			t.Fatalf("ParseTapDirMap(split): %v", err)
		}
		splitRep, err := parity.CompareTapDirs(refDir, candDir, parity.TapBisectOpts{RelTol: 0.001, TapMap: splitMap})
		if err != nil {
			t.Fatalf("CompareTapDirs(split): %v", err)
		}
		if !splitRep.Passed || splitRep.MatchedCount != 1 {
			t.Fatalf("split TapMap rep = %+v", splitRep)
		}

		// Unknown JSON fields in tap map must fail closed.
		if _, err := parity.ParseTapDirMap([]byte(`{"a.bin":{"position":0,"layer":0,"tap":"in","dtype":"f32","bogus":1}}`)); err == nil {
			t.Fatal("ParseTapDirMap accepted unknown JSON field")
		}
	})
}

func TestTensorDistinguishesThresholdBreachFromArgmaxChange(t *testing.T) {
	// Models GB10 decode_logits cases:
	// Case A (bc2c): every row breaches max_abs=0.05, zero argmax changes.
	refA := []float64{
		5.0, 1.0, 0.0,
		4.0, 1.0, 0.0,
	}
	candA := []float64{
		5.2, 1.0, 0.0, // max_abs=0.2 > 0.05, argmax still 0
		4.2, 1.0, 0.0, // max_abs=0.2 > 0.05, argmax still 0
	}
	opts := parity.DefaultTensorOpts()
	opts.Logits = true
	opts.MaxAbsMax = 0.05
	repA, err := parity.CompareTensors(refA, candA, 2, 3, opts)
	if err != nil {
		t.Fatal(err)
	}
	if repA.Passed || repA.Logits.TokenAgree != 2 || repA.FirstThresholdBreachRow != 0 || repA.FirstArgmaxChangeRow != -1 {
		t.Fatalf("Case A rep = (passed=%v agree=%d breach=%d argmax=%d), want (false, 2, 0, -1)",
			repA.Passed, repA.Logits.TokenAgree, repA.FirstThresholdBreachRow, repA.FirstArgmaxChangeRow)
	}

	// Case B (7280): row 0 breaches max_abs=0.05 with same argmax; row 1 flips argmax.
	candB := []float64{
		5.2, 1.0, 0.0, // row 0: breach 0.05, argmax still 0
		0.5, 4.0, 0.0, // row 1: argmax changes 0 -> 1
	}
	repB, err := parity.CompareTensors(refA, candB, 2, 3, opts)
	if err != nil {
		t.Fatal(err)
	}
	if repB.Passed || repB.FirstThresholdBreachRow != 0 || repB.FirstArgmaxChangeRow != 1 {
		t.Fatalf("Case B rep = (passed=%v breach=%d argmax=%d), want (false, 0, 1)",
			repB.Passed, repB.FirstThresholdBreachRow, repB.FirstArgmaxChangeRow)
	}
}

func makeCleanRouterLayers(nLayers, nExperts, topK int, seed int) []parity.RouterLayer {
	recs := make([]parity.RouterLayer, nLayers)
	for l := 0; l < nLayers; l++ {
		probs := make([]float32, nExperts)
		bias := make([]float32, nExperts)
		scores := make([]float32, nExperts)
		for e := 0; e < nExperts; e++ {
			p := float32(0.05 + 0.001*float64((e*17+l*31+seed)%97))
			b := float32(0.0005 * float64((e*13+l*7)%19-9))
			probs[e] = p
			bias[e] = b
			scores[e] = p + b
		}
		// Give topK distinct experts a clear margin.
		for k := 0; k < topK; k++ {
			eid := (l*11 + k*29 + seed) % nExperts
			bump := float32(0.50 - 0.05*float64(k))
			probs[eid] += bump
			scores[eid] = probs[eid] + bias[eid]
		}
		recs[l] = selectRouterLayer(l, probs, bias, topK)
	}
	return recs
}

func selectRouterLayer(layer int, probs, bias []float32, topK int) parity.RouterLayer {
	scores := make([]float32, len(probs))
	for i := range probs {
		scores[i] = probs[i] + bias[i]
	}
	rank, err := parity.CanonicalExpertRank(scores)
	if err != nil {
		panic(err)
	}
	ids := slices.Clone(rank[:topK])
	var sum float32
	for _, id := range ids {
		sum += probs[id]
	}
	if sum < 6.103515625e-5 {
		sum = 6.103515625e-5
	}
	weights := make([]float64, topK)
	for i, id := range ids {
		weights[i] = float64((probs[id] / sum) * 1.5)
	}
	return parity.RouterLayer{
		Layer:   layer,
		Mode:    "score",
		IDs:     ids,
		Weights: weights,
		Scores:  scores,
		Probs:   slices.Clone(probs),
		Bias:    slices.Clone(bias),
	}
}

func makeVectorWithCosine(base []float64, targetCos float64) []float64 {
	var normSq float64
	for _, v := range base {
		normSq += v * v
	}
	norm := math.Sqrt(normSq)
	u := make([]float64, len(base))
	for i, v := range base {
		u[i] = v / norm
	}
	v := make([]float64, len(base))
	idx := 0
	if math.Abs(u[0]) > 0.9 {
		idx = 1
	}
	v[idx] = 1.0
	dot := u[idx]
	var vSq float64
	for i := range v {
		v[i] -= dot * u[i]
		vSq += v[i] * v[i]
	}
	vNorm := math.Sqrt(vSq)
	sinTheta := math.Sqrt(max(0.0, 1.0-targetCos*targetCos))
	out := make([]float64, len(base))
	for i := range out {
		out[i] = (targetCos*u[i] + sinTheta*(v[i]/vNorm)) * norm
	}
	return out
}

func TestRouterCheckerControls(t *testing.T) {
	opts := parity.DefaultRouterOpts()

	t.Run("exact_match_and_residual_pass", func(t *testing.T) {
		ref := makeCleanRouterLayers(40, 384, 6, 42)
		cand := makeCleanRouterLayers(40, 384, 6, 42)
		rep, err := parity.CompareRouters(ref, cand, opts)
		if err != nil {
			t.Fatal(err)
		}
		base := make([]float64, 256)
		for i := range base {
			base[i] = 0.1 + 0.01*float64(i)
		}
		refRes := make(map[int][]float64)
		candRes := make(map[int][]float64)
		var bisect []int
		for l := 21; l <= 39; l++ {
			refRes[l] = slices.Clone(base)
			candRes[l] = makeVectorWithCosine(base, 0.995)
			if l <= 38 {
				bisect = append(bisect, l)
			}
		}
		if err := parity.AttachResidualBisection(rep, refRes, candRes, bisect, 39, 0.98, 42); err != nil {
			t.Fatal(err)
		}
		if !rep.Passed || rep.Verdict != "experts_agree_all_cosines_above_cutoff" || rep.FirstDifferingLayer != -1 {
			t.Fatalf("unexpected report: passed=%v verdict=%s first_diff=%d", rep.Passed, rep.Verdict, rep.FirstDifferingLayer)
		}
	})

	t.Run("order_only_mismatch", func(t *testing.T) {
		ref := makeCleanRouterLayers(40, 384, 6, 100)
		cand := makeCleanRouterLayers(40, 384, 6, 100)
		rec := cand[25]
		probs := slices.Clone(rec.Probs)
		bias := slices.Clone(rec.Bias)
		id0, id1 := rec.IDs[0], rec.IDs[1]
		s0, s1 := probs[id0]+bias[id0], probs[id1]+bias[id1]
		bias[id1] = (s0 + 0.005) - probs[id1]
		bias[id0] = s1 - probs[id0]
		cand[25] = selectRouterLayer(25, probs, bias, 6)

		rep, err := parity.CompareRouters(ref, cand, opts)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Passed || !rep.AllExpertSetsAgree || rep.FirstOrderMismatchLayer != 25 || rep.FirstDifferingLayer != 25 {
			t.Fatalf("order mismatch report = %+v", rep)
		}
		if rep.Layers[25].Classification != parity.RouterOrderOnly {
			t.Fatalf("layer 25 class = %s, want order_only", rep.Layers[25].Classification)
		}
	})

	t.Run("weight_only_mismatch", func(t *testing.T) {
		ref := makeCleanRouterLayers(40, 384, 6, 200)
		cand := makeCleanRouterLayers(40, 384, 6, 200)
		cand[18].Weights = slices.Clone(cand[18].Weights)
		cand[18].Weights[0] += 1e-3
		cand[18].Weights[1] -= 1e-3

		rep, err := parity.CompareRouters(ref, cand, opts)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Passed || !rep.AllExpertSetsAgree || rep.FirstWeightMismatchLayer != 18 || rep.Layers[18].Classification != parity.RouterWeightOnly {
			t.Fatalf("weight mismatch report = %+v", rep)
		}
	})

	t.Run("set_mismatch_and_near_tie_7th_flip", func(t *testing.T) {
		ref := makeCleanRouterLayers(40, 384, 6, 300)
		cand := makeCleanRouterLayers(40, 384, 6, 300)
		// Force a 2e-4 near-tie at layer 31 in ref, then flip 6th/7th in cand.
		r31 := ref[31]
		rank, err := parity.CanonicalExpertRank(r31.Scores)
		if err != nil {
			t.Fatal(err)
		}
		sixth, seventh := rank[5], rank[6]
		rProbs := slices.Clone(r31.Probs)
		rBias := slices.Clone(r31.Bias)
		rBias[seventh] = (r31.Scores[sixth] - 2e-4) - rProbs[seventh]
		ref[31] = selectRouterLayer(31, rProbs, rBias, 6)

		cProbs := slices.Clone(rProbs)
		cBias := slices.Clone(rBias)
		cProbs[seventh] += 4e-4
		cand[31] = selectRouterLayer(31, cProbs, cBias, 6)

		rep, err := parity.CompareRouters(ref, cand, opts)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Passed || rep.AllExpertSetsAgree || rep.FirstSetMismatchLayer != 31 {
			t.Fatalf("set mismatch report = %+v", rep)
		}
		l31 := rep.Layers[31]
		if l31.Classification != parity.RouterSetMismatch || !l31.RefBoundary.NearTie || l31.FlipInvolvesNext == nil || !*l31.FlipInvolvesNext {
			t.Fatalf("layer 31 diff = %+v", l31)
		}
	})

	t.Run("ascending_id_tie_break_plus_minus_zero", func(t *testing.T) {
		scores := make([]float32, 384)
		for i := range scores {
			scores[i] = -1.0
		}
		top5 := []int{5, 10, 20, 30, 40}
		for k, eid := range top5 {
			scores[eid] = float32(2.0 - 0.1*float64(k))
		}
		// Tie at 6th/7th between expert 12 (-0.0) and expert 99 (+0.0): expert 12 MUST win.
		scores[12] = float32(math.Copysign(0, -1))
		scores[99] = 0.0

		rank, err := parity.CanonicalExpertRank(scores)
		if err != nil {
			t.Fatal(err)
		}
		if rank[5] != 12 || rank[6] != 99 {
			t.Fatalf("tie rank[5:7] = [%d, %d], want [12, 99]", rank[5], rank[6])
		}

		valid := parity.RouterLayer{
			Layer:   0,
			Mode:    "score",
			IDs:     append(slices.Clone(top5), 12),
			Weights: []float64{0.25, 0.25, 0.25, 0.25, 0.25, 0.25},
			Scores:  scores,
		}
		rep, err := parity.CompareRouters([]parity.RouterLayer{valid}, []parity.RouterLayer{valid}, opts)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(rep.ExactTieLayers, []int{0}) || !rep.Layers[0].RefBoundary.ExactTie {
			t.Fatalf("expected exact tie at layer 0: %+v", rep)
		}

		invalid := valid
		invalid.IDs = append(slices.Clone(top5), 99)
		if _, err := parity.ValidateRouterLayer(invalid, opts); err == nil {
			t.Fatal("accepted non-canonical tie-break winner 99 over 12")
		}
	})

	t.Run("post_bias_json_and_hash_mode_and_route_log", func(t *testing.T) {
		// Post-bias JSON where expert 8 beats expert 7 post-bias despite lower unbiased prob.
		probs := make([]float32, 384)
		bias := make([]float32, 384)
		for i := range probs {
			probs[i] = 0.01
		}
		for k, eid := range []int{0, 1, 2, 3, 4} {
			probs[eid] = float32(1.0 - 0.05*float64(k))
		}
		probs[7], bias[7] = 0.50, -0.10 // score 0.40 (7th)
		probs[8], bias[8] = 0.35, +0.10 // score 0.45 (6th)
		l0 := selectRouterLayer(0, probs, bias, 6)

		payload, err := json.Marshal(map[string]any{
			"layers": []map[string]any{
				{
					"layer":   0,
					"mode":    "score",
					"ids":     l0.IDs,
					"weights": l0.Weights,
					"probs":   probs,
					"bias":    bias,
				},
				{
					"layer":   1,
					"mode":    "hash",
					"ids":     []int{1, 2, 3, 4, 5, 6},
					"weights": []float64{0.25, 0.25, 0.25, 0.25, 0.25, 0.25},
				},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		parsed, err := parity.ParseRouteJSON(payload, opts)
		if err != nil {
			t.Fatalf("ParseRouteJSON: %v", err)
		}
		rep, err := parity.CompareRouters(parsed, parsed, opts)
		if err != nil {
			t.Fatal(err)
		}
		b0 := rep.Layers[0].RefBoundary
		if b0.KthID != 8 || b0.NextID != 7 || math.Abs(b0.ScoreMargin-0.05) > 1e-5 {
			t.Fatalf("post-bias boundary = %+v, want kth=8 next=7 margin=0.05", b0)
		}
		if b0.UnbiasedProbDiff == nil || math.Abs(*b0.UnbiasedProbDiff-(-0.15)) > 1e-5 {
			t.Fatalf("unbiased prob diff = %v, want -0.15", b0.UnbiasedProbDiff)
		}
		if !slices.Equal(rep.HashLayers, []int{1}) || rep.Layers[1].RefBoundary.Applicable {
			t.Fatalf("hash layer handling = %+v", rep.Layers[1])
		}

		// Also round-trip native ROUTE / ROUTE_HASH log format.
		var logBuf strings.Builder
		logBuf.WriteString("position 42 token 69832\n")
		fmt.Fprintf(&logBuf, "ROUTE 0")
		for _, id := range l0.IDs {
			fmt.Fprintf(&logBuf, " %d", id)
		}
		for _, w := range l0.Weights {
			fmt.Fprintf(&logBuf, " %.9g", w)
		}
		for _, s := range l0.Scores {
			fmt.Fprintf(&logBuf, " %.9g", s)
		}
		logBuf.WriteString("\nROUTE_HASH 1 1 2 3 4 5 6 0.25 0.25 0.25 0.25 0.25 0.25\n")
		fromLog, err := parity.ParseRouteLog(logBuf.String(), opts)
		if err != nil {
			t.Fatalf("ParseRouteLog: %v", err)
		}
		if len(fromLog) != 2 || fromLog[1].Mode != "hash" {
			t.Fatalf("unexpected ParseRouteLog result: %+v", fromLog)
		}
	})

	t.Run("residual_fallback_to_layer_39", func(t *testing.T) {
		ref := makeCleanRouterLayers(40, 384, 6, 700)
		cand := makeCleanRouterLayers(40, 384, 6, 700)
		rep, err := parity.CompareRouters(ref, cand, opts)
		if err != nil {
			t.Fatal(err)
		}
		base := make([]float64, 256)
		for i := range base {
			base[i] = math.Cos(float64(i)*0.013) + 2.0
		}
		refRes := make(map[int][]float64)
		candRes := make(map[int][]float64)
		var bisect []int
		for l := 21; l <= 38; l++ {
			refRes[l] = slices.Clone(base)
			candRes[l] = makeVectorWithCosine(base, 0.985) // above 0.98
			bisect = append(bisect, l)
		}
		refRes[39] = slices.Clone(base)
		candRes[39] = makeVectorWithCosine(base, 0.776) // drops at fallback layer 39
		if err := parity.AttachResidualBisection(rep, refRes, candRes, bisect, 39, 0.98, 42); err != nil {
			t.Fatal(err)
		}
		if rep.Passed || rep.Verdict != "experts_agree_residual_drop" {
			t.Fatalf("expected residual drop verdict, got %+v", rep)
		}
		if rep.ResidualBisection.FirstDropInBisectRange != -1 || rep.ResidualBisection.EffectiveFirstDropLayer != 39 {
			t.Fatalf("residual bisection = %+v, want range=-1 effective=39", rep.ResidualBisection)
		}
	})
}

func TestSimulateBinFlipsScaling(t *testing.T) {
	// 64x256 = 16,384 elements uniformly distributed across [1.0, 2.0) where
	// FP8 E4M3FN has constant step Delta = 0.125.
	const rows, cols = 64, 256
	const n = rows * cols
	ref := make([]float64, n)
	for i := 0; i < n; i++ {
		// Golden-ratio quasi-uniform sequence in [1.001, 1.999] avoiding exact endpoints.
		u := math.Mod(float64(i+1)*0.6180339887498949, 1.0)
		ref[i] = 1.001 + 0.998*u
	}

	rep1, err := parity.SimulateFP8Flips(ref, rows, cols, parity.BinFlipOpts{Eps: 1e-4})
	if err != nil {
		t.Fatalf("SimulateFP8Flips(1e-4): %v", err)
	}
	rep4, err := parity.SimulateFP8Flips(ref, rows, cols, parity.BinFlipOpts{Eps: 4e-4})
	if err != nil {
		t.Fatalf("SimulateFP8Flips(4e-4): %v", err)
	}
	if math.Abs(rep1.EffectiveDelta-0.125) > 1e-6 {
		t.Fatalf("FP8 EffectiveDelta = %g, want 0.125", rep1.EffectiveDelta)
	}
	// Theoretical sqrt(eps * Delta) must double (2.0x) when eps quadruples (4.0x),
	// and empirical PostQuantRMSE must agree closely with PredictedRMSE.
	theoRatio := rep4.PredictedRMSE / rep1.PredictedRMSE
	empRatio := rep4.PostQuantRMSE / rep1.PostQuantRMSE
	if math.Abs(theoRatio-2.0) > 1e-9 {
		t.Fatalf("theoretical RMSE ratio = %g, want 2.0", theoRatio)
	}
	if empRatio < 1.7 || empRatio > 2.3 {
		t.Fatalf("empirical RMSE ratio = %g, want ~2.0 (sqrt scaling, not 4.0 linear)", empRatio)
	}
	if rep1.EmpiricalAmplification < 25.0 {
		t.Fatalf("expected large discrete amplification (>25x), got %g", rep1.EmpiricalAmplification)
	}

	// Q8_1 block outlier amplification: adding one outlier (127.0) per 32-element block
	// raises block step d from ~0.0157 to 1.0, amplifying post-quantization error!
	qUniform, err := parity.SimulateQ81Flips(ref, rows, cols, parity.BinFlipOpts{Eps: 2e-4})
	if err != nil {
		t.Fatalf("SimulateQ81Flips(uniform): %v", err)
	}
	refOutlier := slices.Clone(ref)
	for b := 0; b < n/32; b++ {
		refOutlier[b*32] = 127.0
	}
	qOutlier, err := parity.SimulateQ81Flips(refOutlier, rows, cols, parity.BinFlipOpts{Eps: 2e-4})
	if err != nil {
		t.Fatalf("SimulateQ81Flips(outlier): %v", err)
	}
	if qOutlier.PredictedRMSE < 5.0*qUniform.PredictedRMSE || qOutlier.PostQuantRMSE < 3.0*qUniform.PostQuantRMSE {
		t.Fatalf("Q8_1 outlier amplification did not fire: uniform=(pred=%g, post=%g) outlier=(pred=%g, post=%g)",
			qUniform.PredictedRMSE, qUniform.PostQuantRMSE, qOutlier.PredictedRMSE, qOutlier.PostQuantRMSE)
	}

	// Candidate-mode channel concentration check (dims 27 and 216).
	cand := slices.Clone(ref)
	for r := 0; r < rows; r++ {
		cand[r*cols+27] += 0.20  // > 0.125 step -> guaranteed FP8 bin flip
		cand[r*cols+216] -= 0.20 // > 0.125 step -> guaranteed FP8 bin flip
	}
	repCand, err := parity.SimulateFP8Flips(ref, rows, cols, parity.BinFlipOpts{Cand: cand, TopK: 2})
	if err != nil {
		t.Fatal(err)
	}
	if repCand.ObservedFlips != 2*rows || repCand.FlippedRows != rows {
		t.Fatalf("cand flips = %d across %d rows, want %d across %d", repCand.ObservedFlips, repCand.FlippedRows, 2*rows, rows)
	}
	if len(repCand.TopFlipDims) != 2 || repCand.TopFlipDims[0].Dim != 27 || repCand.TopFlipDims[1].Dim != 216 {
		t.Fatalf("TopFlipDims = %+v, want [27, 216]", repCand.TopFlipDims)
	}
}

func TestReceiptStrictValidation(t *testing.T) {
	td := t.TempDir()
	binPath := filepath.Join(td, "fake.bin")
	promptPath := filepath.Join(td, "prompt.json")
	capPath := filepath.Join(td, "cap.pprof")
	for _, f := range []struct{ p, c string }{
		{binPath, "binary-bytes"},
		{promptPath, "prompt-bytes"},
		{capPath, "capture-bytes"},
	} {
		if err := os.WriteFile(f.p, []byte(f.c), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	binSHA, err := cudaprofparity.SHA256File(binPath)
	if err != nil {
		t.Fatal(err)
	}
	promptSHA, err := cudaprofparity.SHA256File(promptPath)
	if err != nil {
		t.Fatal(err)
	}
	capSHA, err := cudaprofparity.SHA256File(capPath)
	if err != nil {
		t.Fatal(err)
	}

	ref := []float64{10, 1, 0, -1}
	cand := []float64{10, 1, 0, -1}
	opts := parity.DefaultTensorOpts()
	opts.Logits = true
	tr, err := parity.CompareTensors(ref, cand, 1, 4, opts)
	if err != nil {
		t.Fatal(err)
	}
	meta := parity.ReceiptMeta{
		Binary:        binPath,
		Prompt:        promptPath,
		Capture:       capPath,
		GitSHA:        "b3880231b9",
		OverrideFlags: []string{"DS4_CUDA_MMQ=0"},
	}
	rec, err := parity.BuildTensorReceipt(tr, meta)
	if err != nil {
		t.Fatalf("BuildTensorReceipt: %v", err)
	}
	recPath := filepath.Join(td, "receipt.json")
	if err := parity.WriteReceipt(recPath, rec); err != nil {
		t.Fatalf("WriteReceipt: %v", err)
	}

	raw, err := os.ReadFile(recPath)
	if err != nil {
		t.Fatal(err)
	}
	var loaded cudaprofparity.Receipt
	if err := json.Unmarshal(raw, &loaded); err != nil {
		t.Fatalf("Unmarshal receipt: %v", err)
	}
	pi := cudaprofparity.ValidateReceipt(&loaded, binSHA, promptSHA, capSHA, true)
	if !pi.Passed || pi.Status != diff.StatusMeasured {
		t.Fatalf("ValidateReceipt(strict) = %+v, want Passed=true", pi)
	}

	fin := true
	snap := &diff.Snapshot{
		BinarySHA256:  binSHA,
		PromptSHA256:  promptSHA,
		CaptureSHA256: capSHA,
		Parity:        pi,
		Telemetry:     diff.TelemetryInput{Status: diff.StatusMeasured, CollectorFinalized: &fin},
		Memory:        diff.MemoryInput{MinMemAvailStatus: diff.StatusMeasured, MinMemAvailGiB: 32.0},
	}
	d := diff.Compare(nil, nil, snap)
	if d.ExitCode != diff.ExitOK {
		t.Fatalf("diff.Compare ExitCode = %d (blocked_by=%q), want 0", d.ExitCode, d.BlockedBy)
	}

	// Negative control: wrong capture SHA fails strict validation and blocks diff.Compare with ExitBlocked (4).
	badPI := cudaprofparity.ValidateReceipt(&loaded, binSHA, promptSHA, strings.Repeat("0", 64), true)
	if badPI.Passed {
		t.Fatal("ValidateReceipt accepted mismatched capture_sha256")
	}
	snap.Parity = badPI
	dBad := diff.Compare(nil, nil, snap)
	if dBad.ExitCode != diff.ExitBlocked {
		t.Fatalf("diff.Compare on mismatched receipt ExitCode = %d, want %d", dBad.ExitCode, diff.ExitBlocked)
	}
}

func TestNonfiniteThresholds(t *testing.T) {
	for _, v := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
		for _, opts := range []parity.TensorOpts{{Atol: v}, {Rtol: v}, {RelTol: v}, {MaxAbsMax: v}, {CosineMin: v}, {Logits: true, MaxKL: v}} {
			if _, err := parity.CompareTensors([]float64{1}, []float64{2}, 1, 1, opts); err == nil {
				t.Errorf("accepted invalid threshold %+v", opts)
			}
		}
	}
}

func TestCompareTapDirsPreservesMap(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "dump"), []byte{0, 0, 128, 63}, 0600); err != nil {
		t.Fatal(err)
	}
	spec := parity.TapFileSpec{Tap: "input", DType: "f32le"}
	files := map[string]parity.TapFileSpec{"dump": spec}
	opts := parity.TapBisectOpts{TapMap: &parity.TapDirMap{Ref: files, Cand: files}}
	for i := range 4 {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			t.Parallel()
			rep, err := parity.CompareTapDirs(dir, dir, opts)
			if err != nil || !rep.Passed || files["dump"] != spec {
				t.Fatalf("comparison changed source map: %v, %v, %v", files, rep, err)
			}
		})
	}
}
