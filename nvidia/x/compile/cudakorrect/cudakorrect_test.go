package cudakorrect_test

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestCompareSlices(t *testing.T) {
	nan := float32(math.NaN())
	pinf := float32(math.Inf(1))
	ninf := float32(math.Inf(-1))

	tests := []struct {
		name              string
		want, got         []float32
		tol               cudakorrect.SliceTolerance
		wantPass          bool
		wantFirstMismatch int
		wantExact         int
		wantNonFinite     int
		wantReasonSubstr  string
	}{
		{
			name:              "exact match",
			want:              []float32{1, 2, 3, 4},
			got:               []float32{1, 2, 3, 4},
			tol:               cudakorrect.SliceTolerance{},
			wantPass:          true,
			wantFirstMismatch: -1,
			wantExact:         4,
		},
		{
			name:              "within abs and rel tolerance",
			want:              []float32{1.0, 100.0},
			got:               []float32{1.0005, 100.05},
			tol:               cudakorrect.SliceTolerance{MaxAbs: 1e-3, RelMax: 1e-3},
			wantPass:          true,
			wantFirstMismatch: -1,
			wantExact:         0,
		},
		{
			name:              "exceeds tolerance at index 2",
			want:              []float32{1, 2, 3, 4},
			got:               []float32{1, 2, 3.5, 4},
			tol:               cudakorrect.SliceTolerance{MaxAbs: 1e-3},
			wantPass:          false,
			wantFirstMismatch: 2,
			wantExact:         3,
			wantReasonSubstr:  "element 2 exceeds tolerance",
		},
		{
			name:              "rms threshold fails even when each element passes",
			want:              []float32{0, 0, 0, 0},
			got:               []float32{0.09, 0.09, 0.09, 0.09},
			tol:               cudakorrect.SliceTolerance{MaxAbs: 0.1, RMS: 0.05},
			wantPass:          false,
			wantFirstMismatch: -1,
			wantReasonSubstr:  "rms",
		},
		{
			name:              "exact count minimum fails",
			want:              []float32{1, 2, 3, 4},
			got:               []float32{1.0001, 2.0001, 3.0001, 4},
			tol:               cudakorrect.SliceTolerance{MaxAbs: 1e-3, ExactCountMin: 2},
			wantPass:          false,
			wantFirstMismatch: -1,
			wantExact:         1,
			wantReasonSubstr:  "exact count 1 below minimum 2",
		},
		{
			name:              "nan rejected by default",
			want:              []float32{1, 2},
			got:               []float32{1, nan},
			tol:               cudakorrect.SliceTolerance{MaxAbs: 100},
			wantPass:          false,
			wantFirstMismatch: 1,
			wantExact:         1,
			wantNonFinite:     1,
			wantReasonSubstr:  "non-finite",
		},
		{
			name:              "matching nan and inf allowed when opted in",
			want:              []float32{nan, pinf, ninf, 1},
			got:               []float32{nan, pinf, ninf, 1},
			tol:               cudakorrect.SliceTolerance{AllowNonFinite: true},
			wantPass:          true,
			wantFirstMismatch: -1,
			wantExact:         4,
			wantNonFinite:     3,
		},
		{
			name:              "mismatched inf rejected even when AllowNonFinite",
			want:              []float32{pinf},
			got:               []float32{ninf},
			tol:               cudakorrect.SliceTolerance{AllowNonFinite: true},
			wantPass:          false,
			wantFirstMismatch: 0,
			wantNonFinite:     1,
			wantReasonSubstr:  "non-finite mismatch",
		},
		{
			name:              "length mismatch rejected",
			want:              []float32{1, 2, 3},
			got:               []float32{1, 2},
			tol:               cudakorrect.SliceTolerance{MaxAbs: 1},
			wantPass:          false,
			wantFirstMismatch: 2,
			wantReasonSubstr:  "length mismatch",
		},
		{
			name:              "empty slice rejected",
			want:              nil,
			got:               nil,
			tol:               cudakorrect.SliceTolerance{MaxAbs: 1},
			wantPass:          false,
			wantFirstMismatch: -1,
			wantReasonSubstr:  "empty slice",
		},
		{
			name:              "negative tolerance rejected",
			want:              []float32{1},
			got:               []float32{1},
			tol:               cudakorrect.SliceTolerance{MaxAbs: -1},
			wantPass:          false,
			wantFirstMismatch: -1,
			wantReasonSubstr:  "invalid tolerance",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := cudakorrect.CompareSlices("out", tc.want, tc.got, tc.tol)
			if got.Passed != tc.wantPass {
				t.Errorf("Passed = %v, want %v (reason=%q)", got.Passed, tc.wantPass, got.Reason)
			}
			if got.FirstMismatchIndex != tc.wantFirstMismatch {
				t.Errorf("FirstMismatchIndex = %d, want %d", got.FirstMismatchIndex, tc.wantFirstMismatch)
			}
			if got.ExactCount != tc.wantExact {
				t.Errorf("ExactCount = %d, want %d", got.ExactCount, tc.wantExact)
			}
			if got.NonFinite != tc.wantNonFinite {
				t.Errorf("NonFinite = %d, want %d", got.NonFinite, tc.wantNonFinite)
			}
			if tc.wantReasonSubstr != "" && !strings.Contains(got.Reason, tc.wantReasonSubstr) {
				t.Errorf("Reason = %q, want substring %q", got.Reason, tc.wantReasonSubstr)
			}
			// Every SliceResult must round-trip cleanly through JSON even with NaN/Inf.
			raw, err := json.Marshal(got)
			if err != nil {
				t.Fatalf("json.Marshal(SliceResult): %v", err)
			}
			var decoded cudakorrect.SliceResult
			if err := json.Unmarshal(raw, &decoded); err != nil {
				t.Fatalf("json.Unmarshal(SliceResult): %v (raw=%s)", err, raw)
			}
			if decoded.Passed != got.Passed || decoded.FirstMismatchIndex != got.FirstMismatchIndex {
				t.Errorf("JSON round-trip mismatch: got %+v, want %+v", decoded, got)
			}
		})
	}
}

func TestCompareBF16AndInt32AndRoutes(t *testing.T) {
	wantBF16 := []uint16{cudakorrect.Float32ToBF16(1.5), cudakorrect.Float32ToBF16(-2.25)}
	gotBF16 := []uint16{cudakorrect.Float32ToBF16(1.5), cudakorrect.Float32ToBF16(-2.25)}
	if res := cudakorrect.CompareBF16Slices("q_bf16", wantBF16, gotBF16, cudakorrect.SliceTolerance{}); !res.Passed || res.ExactCount != 2 {
		t.Fatalf("CompareBF16Slices exact failed: %+v", res)
	}
	poisonBF16 := []uint16{cudakorrect.Float32ToBF16(1.5), 0xffff}
	if res := cudakorrect.CompareBF16Slices("q_bf16", wantBF16, poisonBF16, cudakorrect.SliceTolerance{MaxAbs: 10}); res.Passed || res.NonFinite != 1 || res.FirstMismatchIndex != 1 {
		t.Fatalf("CompareBF16Slices poison NaN should fail: %+v", res)
	}

	if res := cudakorrect.CompareInt32Slices("idx", []int32{3, 7, 9}, []int32{3, 8, 9}); res.Passed || res.FirstMismatchIndex != 1 || res.MaxAbs != 1 {
		t.Fatalf("CompareInt32Slices mismatch: %+v", res)
	}

	routeTests := []struct {
		name     string
		want     []int32
		got      []int32
		wantPass bool
		wantMiss []int32
		wantExt  []int32
	}{
		{
			name:     "same set different order",
			want:     []int32{7, 2, 5, 1},
			got:      []int32{1, 5, 2, 7},
			wantPass: true,
		},
		{
			name:     "one route swapped",
			want:     []int32{1, 2, 3, 4},
			got:      []int32{1, 2, 9, 4},
			wantPass: false,
			wantMiss: []int32{3},
			wantExt:  []int32{9},
		},
		{
			name:     "duplicate multiplicity caught",
			want:     []int32{1, 2, 3},
			got:      []int32{1, 1, 2},
			wantPass: false,
			wantMiss: []int32{3},
			wantExt:  []int32{1},
		},
		{
			name:     "empty route set refused",
			want:     nil,
			got:      nil,
			wantPass: false,
		},
	}
	for _, tc := range routeTests {
		t.Run(tc.name, func(t *testing.T) {
			rr := cudakorrect.CompareRouteSets(tc.want, tc.got)
			if rr.Passed != tc.wantPass {
				t.Fatalf("Passed = %v, want %v (%+v)", rr.Passed, tc.wantPass, rr)
			}
			if len(rr.Missing) != len(tc.wantMiss) || len(rr.Extra) != len(tc.wantExt) {
				t.Fatalf("missing=%v extra=%v, want missing=%v extra=%v", rr.Missing, rr.Extra, tc.wantMiss, tc.wantExt)
			}
		})
	}
}

const validPTX = `
.version 8.0
.target sm_90
.address_size 64

.visible .entry vec_add(
	.param .u64 vec_add_param_0,
	.param .u64 vec_add_param_1,
	.param .u32 vec_add_param_2
)
{
	.reg .b64 %rd<3>;
	.reg .f32 %f<2>;
	ld.param.u64 %rd1, [vec_add_param_0];
	ld.param.u64 %rd2, [vec_add_param_1];
	ld.global.f32 %f1, [%rd1];
	st.global.f32 [%rd2], %f1;
	ret;
}
`

const validTileIR = `
cuda_tile.module @valid_module {
  cuda_tile.entry @gemm(%A: !cuda_tile.tile<ptr<f16>>, %B: !cuda_tile.tile<ptr<f16>>, %C: !cuda_tile.tile<ptr<f32>>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %vA = cuda_tile.load_view_tko %A, %tok0 : (!cuda_tile.tile<ptr<f16>>, !cuda_tile.token) -> !cuda_tile.tile<64x32xf16>
    %vB = cuda_tile.load_view_tko %B, %tok0 : (!cuda_tile.tile<ptr<f16>>, !cuda_tile.token) -> !cuda_tile.tile<32x64xf16>
    %cst = cuda_tile.constant <f32: 0.0> : !cuda_tile.tile<64x64xf32>
    %acc = cuda_tile.mmaf %vA, %vB, %cst : (!cuda_tile.tile<64x32xf16>, !cuda_tile.tile<32x64xf16>, !cuda_tile.tile<64x64xf32>) -> !cuda_tile.tile<64x64xf32>
    cuda_tile.return
  }
}
`

const badTileIR = `
cuda_tile.module @m {
  cuda_tile.entry @raw_hazard(%view: !cuda_tile.tile<ptr<f32>>) {
    %tok0 = cuda_tile.make_token : !cuda_tile.token
    %tok1 = cuda_tile.make_token : !cuda_tile.token
    %val = cuda_tile.constant <f32: 1.0> : !cuda_tile.tile<16x16xf32>
    %out = cuda_tile.store_view_tko %val, %view, %tok0 : (!cuda_tile.tile<16x16xf32>, !cuda_tile.tile<ptr<f32>>, !cuda_tile.token) -> !cuda_tile.token
    %read = cuda_tile.load_view_tko %view, %tok1 : (!cuda_tile.tile<ptr<f32>>, !cuda_tile.token) -> !cuda_tile.tile<16x16xf32>
    cuda_tile.return
  }
}
`

const sassSharedOOB = `.text.k:
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   SHF.L.U32 R2, R0, 0x2, RZ ;
        /*0020*/                   STS [R2+0x400], R3 ;
        /*0030*/                   EXIT ;
`

const sassDivergentBarrier = `.text.k:
        /*0000*/                   S2R R0, SR_TID.X ;
        /*0010*/                   ISETP.GE.U32.AND P0, PT, R0, 0x40, PT ;
        /*0020*/               @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0030*/                   STS [R0+0x400], R3 ;
        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
.L_x_0:
        /*0050*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;
        /*0060*/                   EXIT ;
`

func TestStaticStageChecks(t *testing.T) {
	baseSig := &cuda.Signature{
		KernelName: "vec_add",
		Params: []cuda.Param{
			{Name: "p0", Type: "u64", Size: 8},
			{Name: "p1", Type: "u64", Size: 8},
			{Name: "n", Type: "u32", Size: 4},
		},
	}

	oracleCalled := false
	oracle := func(ctx context.Context, c cudakorrect.Candidate) (cudakorrect.Verdict, error) {
		oracleCalled = true
		return cudakorrect.Verdict{Pass: true, Stage: cudakorrect.StageOracle, Outcome: hotswap.OutcomeOK}, nil
	}

	t.Run("valid PTX + ABI + TileIR + SASS reaches oracle", func(t *testing.T) {
		oracleCalled = false
		r := &cudakorrect.Runner{
			Static: cudakorrect.StaticConfig{
				BaselineSignature: baseSig,
				SharedLimit:       sass.SharedLimit{Bytes: 0x400 + 4096, BlockX: 256},
				BlockShape:        [3]int{64, 1, 1},
			},
			Oracle: oracle,
		}
		v, err := r.Evaluate(context.Background(), cudakorrect.Candidate{
			Name:   "vec_add",
			Entry:  "vec_add",
			PTX:    validPTX,
			TileIR: validTileIR,
			SASS:   sassSharedOOB, // 256*4 = 1024 <= 4096 -> in bounds
		})
		if err != nil {
			t.Fatalf("Evaluate: %v", err)
		}
		if !v.Pass || !oracleCalled {
			t.Fatalf("expected pass & oracle call, got pass=%v oracleCalled=%v verdict=%+v", v.Pass, oracleCalled, v)
		}
		assertUnmeasuredTiming(t, v.Unmeasured)
	})

	t.Run("ABI mismatch short-circuits oracle", func(t *testing.T) {
		oracleCalled = false
		r := &cudakorrect.Runner{
			Static: cudakorrect.StaticConfig{BaselineSignature: baseSig},
			Oracle: oracle,
		}
		v, err := r.Evaluate(context.Background(), cudakorrect.Candidate{
			Name: "vec_add",
			Signature: &cuda.Signature{
				KernelName: "vec_add",
				Params:     []cuda.Param{{Name: "p0", Type: "u64", Size: 8}},
			},
		})
		if err != nil {
			t.Fatalf("Evaluate: %v", err)
		}
		if v.Pass || v.Stage != cudakorrect.StageStatic || v.Outcome != hotswap.OutcomeABIMismatch {
			t.Fatalf("got %+v, want static abi_mismatch", v)
		}
		if oracleCalled {
			t.Fatal("oracle should not run after static ABI rejection")
		}
		assertUnmeasuredTiming(t, v.Unmeasured)
	})

	t.Run("malformed PTX fails compile_error", func(t *testing.T) {
		r := &cudakorrect.Runner{}
		v, err := r.Evaluate(context.Background(), cudakorrect.Candidate{
			Name: "bad_ptx",
			PTX:  ".version 8.0\n.entry broken( {\n",
		})
		if err != nil {
			t.Fatalf("Evaluate: %v", err)
		}
		if v.Pass || v.Outcome != hotswap.OutcomeCompileError {
			t.Fatalf("got %+v, want compile_error", v)
		}
	})

	t.Run("TileIR token hazard fails contract_violation", func(t *testing.T) {
		r := &cudakorrect.Runner{}
		v, err := r.Evaluate(context.Background(), cudakorrect.Candidate{
			Name:   "raw_hazard",
			TileIR: badTileIR,
		})
		if err != nil {
			t.Fatalf("Evaluate: %v", err)
		}
		if v.Pass || v.Outcome != hotswap.OutcomeContractViolation || len(v.StaticFindings) == 0 {
			t.Fatalf("got %+v, want tileir contract_violation", v)
		}
	})

	t.Run("SASS proved OOB fails; unknown stays hint", func(t *testing.T) {
		rOOB := &cudakorrect.Runner{
			Static: cudakorrect.StaticConfig{
				SharedLimit: sass.SharedLimit{Bytes: 0x400 + 256, BlockX: 128}, // 128*4=512 > 256
			},
		}
		v, err := rOOB.Evaluate(context.Background(), cudakorrect.Candidate{Name: "k", SASS: sassSharedOOB})
		if err != nil {
			t.Fatalf("Evaluate OOB: %v", err)
		}
		if v.Pass || v.Outcome != hotswap.OutcomeContractViolation {
			t.Fatalf("expected SASS OOB rejection, got %+v", v)
		}

		// Without known BlockX, shared access bounds for non-zero threads are unknown -> hint, not proved error.
		rUnknown := &cudakorrect.Runner{
			Static: cudakorrect.StaticConfig{
				SharedLimit: sass.SharedLimit{Bytes: 0x400 + 256},
			},
		}
		v2, err := rUnknown.Evaluate(context.Background(), cudakorrect.Candidate{Name: "k", SASS: sassSharedOOB})
		if err != nil {
			t.Fatalf("Evaluate unknown: %v", err)
		}
		if !v2.Pass {
			t.Fatalf("unknown SASS shared bound should stay hint, not fail: %+v", v2)
		}
		sawHint := false
		for _, f := range v2.StaticFindings {
			if f.Code == "shared_unknown" && f.Severity == cudakorrect.SeverityHint && !f.Proved {
				sawHint = true
			}
		}
		if !sawHint {
			t.Fatalf("expected shared_unknown hint finding, got %+v", v2.StaticFindings)
		}
	})

	t.Run("SASS proved divergent barrier fails; unknown block stays warning", func(t *testing.T) {
		rDiv := &cudakorrect.Runner{
			Static: cudakorrect.StaticConfig{BlockShape: [3]int{128, 1, 1}},
		}
		v, err := rDiv.Evaluate(context.Background(), cudakorrect.Candidate{Name: "k", SASS: sassDivergentBarrier})
		if err != nil {
			t.Fatalf("Evaluate divergent: %v", err)
		}
		if v.Pass || v.Outcome != hotswap.OutcomeContractViolation {
			t.Fatalf("expected divergent barrier failure, got %+v", v)
		}

		rUnk := &cudakorrect.Runner{
			Static: cudakorrect.StaticConfig{BlockShape: [3]int{}},
		}
		v2, err := rUnk.Evaluate(context.Background(), cudakorrect.Candidate{Name: "k", SASS: sassDivergentBarrier})
		if err != nil {
			t.Fatalf("Evaluate unknown block: %v", err)
		}
		if !v2.Pass {
			t.Fatalf("unproved barrier should warn, not fail: %+v", v2)
		}
	})

	t.Run("empty runner refuses silent pass", func(t *testing.T) {
		r := &cudakorrect.Runner{}
		v, err := r.Evaluate(context.Background(), cudakorrect.Candidate{Name: "empty"})
		if err == nil || v.Pass || v.Outcome != hotswap.OutcomeHarnessError {
			t.Fatalf("empty runner should fail with harness_error, got v=%+v err=%v", v, err)
		}
		assertUnmeasuredTiming(t, v.Unmeasured)
	})
}

func TestSessionBundleAndConcurrency(t *testing.T) {
	fixedClock := func() time.Time {
		return time.Date(2026, 11, 21, 12, 0, 0, 0, time.UTC)
	}
	r := &cudakorrect.Runner{
		Oracle: func(ctx context.Context, c cudakorrect.Candidate) (cudakorrect.Verdict, error) {
			return cudakorrect.Verdict{
				Pass:    strings.Contains(c.Source, "fixed"),
				Stage:   cudakorrect.StageOracle,
				Outcome: hotswap.OutcomeOK,
				// Intentionally empty Unmeasured to verify Runner enforces timing unmeasured.
			}, nil
		},
	}

	launch := receipt.LaunchContract{
		Grid:  receipt.GridRule{Mode: receipt.GridFixed, Dims: [3]uint32{1, 1, 1}},
		Block: [3]uint32{32, 1, 1},
	}
	rec := &receipt.Receipt{
		Format: receipt.FormatVersion, CreatedAt: "2026-11-21T12:00:00Z",
		Verdict: receipt.Fail, Scope: receipt.ScopeIsolatedKernel,
		Baseline:  receipt.KernelArtifact{Kernel: "demo", Launch: launch, SHA256: receipt.DigestBytes([]byte("test baseline"))},
		Candidate: receipt.KernelArtifact{Kernel: "demo", Launch: launch, SHA256: receipt.DigestBytes([]byte("test candidate"))},
		Checks: []receipt.Check{{
			Name: receipt.CheckStaticContract, Verdict: receipt.Pass, Tool: "test",
			DefinitionDigest: receipt.DigestBytes([]byte("test check")),
			ToolSHA256:       receipt.DigestBytes([]byte("test tool")),
			Detail:           "synthetic check, timing unmeasured",
		}},
	}

	sess, err := cudakorrect.NewSession(cudakorrect.SessionConfig{
		RunID:          "run-session-test",
		KernelName:     "demo",
		BaselineSource: "// baseline\nint x = 1;\n",
		BaselineFiles: []cudakorrect.BundleFile{
			{Name: "host/launch.go", Data: []byte("package host\n")},
		},
		Receipt: rec,
		Runner:  r,
		Now:     fixedClock,
	})
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}

	if _, err := sess.Submit(context.Background(), cudakorrect.Candidate{
		Label:      "bad-path",
		Source:     "fixed",
		ExtraFiles: []cudakorrect.BundleFile{{Name: "../escape.txt", Data: []byte("no")}},
	}); err == nil {
		t.Fatal("expected path traversal rejection")
	}

	it, err := sess.Submit(context.Background(), cudakorrect.Candidate{
		Label:  "fixed-attempt",
		Source: "// fixed\nint x = 2;\n",
		PTX:    validPTX,
	})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	assertUnmeasuredTiming(t, it.Verdict.Unmeasured)

	// Concurrent reads under -race.
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = sess.History()
			if _, err := sess.IterationsJSONL(); err != nil {
				t.Errorf("IterationsJSONL: %v", err)
			}
			if _, err := sess.FormatBundle(0); err != nil {
				t.Errorf("FormatBundle: %v", err)
			}
		}()
	}
	wg.Wait()

	archive, err := sess.FormatBundle(0)
	if err != nil {
		t.Fatalf("FormatBundle: %v", err)
	}
	parsed := parseTxtar(t, archive)
	for _, wantName := range []string{
		"manifest.json",
		"host/launch.go",
		"kernel/demo.baseline.cu",
		"kernel/demo.candidate.cu",
		"kernel/demo.diff",
		"compiled/demo.ptx",
		"diagnostics/static.json",
		"correctness/oracle_report.json",
		"correctness/iterations.jsonl",
		"receipt/kernelreceipt.json",
	} {
		if _, ok := parsed[wantName]; !ok {
			t.Errorf("bundle missing %q", wantName)
		}
	}
	if _, err := receipt.Parse(parsed["receipt/kernelreceipt.json"]); err != nil {
		t.Fatalf("bundle receipt failed validation: %v", err)
	}

	if !bytes.Contains(parsed["kernel/demo.diff"], []byte("-int x = 1;")) ||
		!bytes.Contains(parsed["kernel/demo.diff"], []byte("+int x = 2;")) {
		t.Errorf("unexpected diff:\n%s", parsed["kernel/demo.diff"])
	}
}

func assertUnmeasuredTiming(t *testing.T, unmeasured []string) {
	t.Helper()
	var hasTiming, hasThroughput bool
	for _, u := range unmeasured {
		if u == "device timing" {
			hasTiming = true
		}
		if u == "throughput" {
			hasThroughput = true
		}
	}
	if !hasTiming || !hasThroughput {
		t.Errorf("Unmeasured = %v, must include both \"device timing\" and \"throughput\"", unmeasured)
	}
}

func parseTxtar(t *testing.T, data []byte) map[string][]byte {
	t.Helper()
	files := make(map[string][]byte)
	lines := strings.Split(string(data), "\n")
	var curName string
	var curBuf strings.Builder
	flush := func() {
		if curName != "" {
			files[curName] = []byte(curBuf.String())
			curBuf.Reset()
		}
	}
	for i, line := range lines {
		if strings.HasPrefix(line, "-- ") && strings.HasSuffix(line, " --") && len(line) > 6 {
			flush()
			curName = line[3 : len(line)-3]
			continue
		}
		if curName != "" {
			if i < len(lines)-1 || line != "" {
				curBuf.WriteString(line)
				if i < len(lines)-1 {
					curBuf.WriteByte('\n')
				}
			}
		}
	}
	flush()
	return files
}
