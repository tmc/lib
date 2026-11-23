package receipt_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"go/parser"
	"go/token"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestStdlibOnlyDeps(t *testing.T) {
	stdOut, err := exec.Command("go", "list", "std").Output()
	if err != nil {
		t.Fatalf("go list std: %v", err)
	}
	stdPkgs := make(map[string]bool)
	for _, line := range strings.Split(strings.TrimSpace(string(stdOut)), "\n") {
		if s := strings.TrimSpace(line); s != "" {
			stdPkgs[s] = true
		}
	}
	if len(stdPkgs) < 100 {
		t.Fatalf("unexpectedly small std package list: %d", len(stdPkgs))
	}

	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	checkedFiles := 0
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		checkedFiles++
		f, err := parser.ParseFile(fset, e.Name(), nil, parser.ImportsOnly)
		if err != nil {
			t.Fatalf("parse %s: %v", e.Name(), err)
		}
		for _, imp := range f.Imports {
			pkg, err := strconv.Unquote(imp.Path.Value)
			if err != nil {
				t.Fatalf("%s: unquote %s: %v", e.Name(), imp.Path.Value, err)
			}
			if !stdPkgs[pkg] {
				t.Errorf("%s imports non-stdlib package %q", e.Name(), pkg)
			}
		}
	}
	if checkedFiles == 0 {
		t.Fatal("checked 0 non-test .go files")
	}
}

func sampleValidReceipt() (*receipt.Receipt, []byte, []byte) {
	baseCubin := []byte("\x7fELF-synthetic-base-cubin")
	candCubin := []byte("\x7fELF-synthetic-cand-cubin")
	toolHash := receipt.DigestBytes([]byte("cudabin-test-binary"))

	corr := &receipt.Correctness{
		Workload:  "vector_add_f32",
		Reference: "ieee754_float32_sum",
		Input: receipt.InputSpec{
			Generator: "modular_linear_f32_v1",
			Seed:      1,
			N:         67108864,
			DType:     "f32",
		},
		Tolerance:  receipt.Tolerance{Mode: receipt.ToleranceBitExact},
		MaxAbsDiff: 0,
		MaxULP:     0,
		Mismatches: 0,
		Verdict:    receipt.Pass,
	}
	tim := &receipt.Timing{
		N:                  67108864,
		Warmup:             20,
		Rounds:             200,
		Seed:               1,
		OrderRandomization: receipt.OrderInterleavedPCG64,
		BootstrapResamples: receipt.DefaultBootstrapResamples,
		BaselineMedianUs:   3404.12,
		CandidateMedianUs:  3272.55,
		MedianSpeedup:      1.0402,
		CI95:               [2]float64{1.0394, 1.0409},
		Threshold:          1.02,
		DeviceName:         "NVIDIA GB10",
		DriverVersion:      "580.173.02",
		PersistenceReset:   true,
		PostParity:         &receipt.PostParity{Checked: 25, Passed: 25},
		Verdict:            receipt.Pass,
	}
	r := &receipt.Receipt{
		Format:    receipt.FormatVersion,
		CreatedAt: "2026-11-18T22:00:00Z",
		Verdict:   receipt.Pass,
		Scope:     receipt.ScopeIsolatedKernel,
		Baseline: receipt.KernelArtifact{
			SHA256:     receipt.DigestBytes(baseCubin),
			SourceHint: "tutorial.cubin.hex",
			Kernel:     "add_kernel",
			Launch: receipt.LaunchContract{
				Grid:        receipt.CeilDiv1DGrid(1024),
				Block:       [3]uint32{128, 1, 1},
				ParamOffset: 0,
				Args: []receipt.ArgSpec{
					{Name: "x_ptr", Kind: receipt.ArgGlobalPtr, DType: "f32", SizeBytes: 8, AlignBytes: 16},
					{Name: "y_ptr", Kind: receipt.ArgGlobalPtr, DType: "f32", SizeBytes: 8, AlignBytes: 16},
					{Name: "output_ptr", Kind: receipt.ArgGlobalPtr, DType: "f32", SizeBytes: 8, AlignBytes: 16},
					{Name: "n_elements", Kind: receipt.ArgScalar, DType: "i32", SizeBytes: 4},
				},
			},
		},
		Candidate: receipt.KernelArtifact{
			SHA256:     receipt.DigestBytes(candCubin),
			SourceHint: "b128_w4_a16.cubin.hex",
			Kernel:     "add_kernel",
			Launch: receipt.LaunchContract{
				Grid:        receipt.CeilDiv1DGrid(128),
				Block:       [3]uint32{128, 1, 1},
				ParamOffset: 0,
				Args: []receipt.ArgSpec{
					{Name: "x_ptr", Kind: receipt.ArgGlobalPtr, DType: "f32", SizeBytes: 8, AlignBytes: 16},
					{Name: "y_ptr", Kind: receipt.ArgGlobalPtr, DType: "f32", SizeBytes: 8, AlignBytes: 16},
					{Name: "output_ptr", Kind: receipt.ArgGlobalPtr, DType: "f32", SizeBytes: 8, AlignBytes: 16},
					{Name: "n_elements", Kind: receipt.ArgScalar, DType: "i32", SizeBytes: 4},
				},
			},
		},
		Checks: []receipt.Check{
			{
				Name:             receipt.CheckStaticContract,
				DefinitionDigest: receipt.StaticContractGateDigest(),
				Tool:             "cudabin",
				ToolSHA256:       toolHash,
				Verdict:          receipt.Pass,
			},
			{
				Name:             receipt.CheckDeviceParity,
				DefinitionDigest: receipt.DeviceParityGateDigest(*corr),
				Tool:             "cudabin",
				ToolSHA256:       toolHash,
				Verdict:          receipt.Pass,
			},
			{
				Name:             receipt.CheckPairedTiming,
				DefinitionDigest: receipt.PairedTimingGateDigest(*tim),
				Tool:             "cudabin",
				ToolSHA256:       toolHash,
				Verdict:          receipt.Pass,
			},
		},
		Correctness: corr,
		Timing:      tim,
		Extensions: receipt.Extensions{
			NVIDIA: &receipt.NVIDIAExtension{
				SMTarget:          "sm_121a",
				CUDADriverVersion: "13.0",
				Baseline: receipt.NVIDIAKernelFacts{
					Registers:         24,
					ParamBytes:        48,
					ParamCount:        6,
					SharedBytes:       0,
					ReqNTID:           [3]int{128, 1, 1},
					RequiredAlign:     []int{16, 16, 16},
					EncodingsVerified: true,
					ContractComplete:  true,
					LaunchOK:          true,
					SASSParity:        "equal",
					MisalignedControl: "caught (param 0 offset 4B is not 16-byte aligned: LDG.E.128 at add_kernel+0x120)",
				},
				Candidate: receipt.NVIDIAKernelFacts{
					Registers:         22,
					ParamBytes:        48,
					ParamCount:        6,
					SharedBytes:       0,
					ReqNTID:           [3]int{128, 1, 1},
					RequiredAlign:     []int{16, 16, 16},
					EncodingsVerified: true,
					ContractComplete:  true,
					LaunchOK:          true,
					SASSParity:        "equal",
					MisalignedControl: "caught (param 0 offset 4B is not 16-byte aligned: LDG.E.128 at add_kernel+0x120)",
				},
			},
		},
	}
	return r, baseCubin, candCubin
}

// flushed makes t an honest flushed-L2 timing section for a 24 MiB L2.
func flushed(t *receipt.Timing) {
	t.L2, t.L2Bytes, t.L2ScrubBytes, t.PersistenceReset = receipt.L2Flushed, 24<<20, 96<<20, true
}

// TestPairedTimingGateDigestPinned pins the paired-timing gate (version 2)
// with literal JSON oracles, warm and flushed.
func TestPairedTimingGateDigestPinned(t *testing.T) {
	const head = `{"name":"paired-timing","params":{"bootstrap_resamples":"2000","clock":"cuda_events","gate_version":"2",`
	const tail = `"min_speedup":"1.02","n":"67108864","order_randomization":"interleaved_bernoulli_pcg64","pcg_stream":"0x9e3779b97f4a7c15",` +
		`"persistence_reset":"before_each_timed_launch","post_parity":"random_timed_candidate_launches",` +
		`"rounds":"200","statistic":"median_speedup_ci95_lower","warmup":"20"}}`
	const warmJSON = head + tail
	const flushedJSON = head + `"l2":"flushed","l2_scrub":"before_each_timed_launch_at_least_2x_l2",` + tail
	// The version 1 digest of the same parameters, which receipts written
	// before gate version 2 carry.
	const v1Digest = "sha256:a29ad3c975f97445509c7a628f201b38a76447d99825af07a9a0f39df0e4f414"
	digest := func(s string) string {
		sum := sha256.Sum256([]byte(s))
		return "sha256:" + hex.EncodeToString(sum[:])
	}
	r, _, _ := sampleValidReceipt()
	warm := *r.Timing
	if got, want := receipt.PairedTimingGateDigest(warm), digest(warmJSON); got != want {
		t.Errorf("warm PairedTimingGateDigest = %s, want %s", got, want)
	}
	if receipt.PairedTimingGateDigest(warm) == v1Digest {
		t.Error("warm PairedTimingGateDigest is still the version 1 digest")
	}
	warm.L2 = receipt.L2Warm
	if got, want := receipt.PairedTimingGateDigest(warm), digest(warmJSON); got != want {
		t.Errorf("explicit warm PairedTimingGateDigest = %s, want %s", got, want)
	}
	fl := *r.Timing
	flushed(&fl)
	if got, want := receipt.PairedTimingGateDigest(fl), digest(flushedJSON); got != want {
		t.Errorf("flushed PairedTimingGateDigest = %s, want %s", got, want)
	}
}

// TestWarmReceiptOmitsL2 checks that a warm timing section serializes
// without the L2 keys and reads as warm.
func TestWarmReceiptOmitsL2(t *testing.T) {
	r, _, _ := sampleValidReceipt()
	raw, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{`"l2"`, `"l2_bytes"`, `"l2_scrub_bytes"`} {
		if strings.Contains(string(raw), k) {
			t.Errorf("warm receipt JSON contains %s", k)
		}
	}
	if r.Timing.L2Mode() != receipt.L2Warm {
		t.Errorf("L2Mode() = %q, want warm", r.Timing.L2Mode())
	}
}

// TestV0TimingReceiptRejected checks that a timing section written before
// gate version 2, with no persistence reset and no post-timing parity, no
// longer validates.
func TestV0TimingReceiptRejected(t *testing.T) {
	r, _, _ := sampleValidReceipt()
	r.Timing.PersistenceReset, r.Timing.PostParity = false, nil
	if err := r.Validate(); err == nil {
		t.Fatal("v0 timing section validated")
	}
	r.Timing.PersistenceReset = true
	if err := r.Validate(); err == nil || !strings.Contains(err.Error(), "post_parity is missing") {
		t.Fatalf("timing section without post_parity: err = %v", err)
	}
}

func TestReceiptRoundTripAndGoldenGateDigest(t *testing.T) {
	// Independent literal JSON oracle for GateDefinitionDigest.
	const wantStaticJSON = `{"name":"static-contract","params":{"clauses":"target,resources,alignment,access,async,waits","encodings":"exact_16b","misaligned_control_offset":"4","sass_parity":"bounded_equiv"}}`
	sum := sha256.Sum256([]byte(wantStaticJSON))
	wantDigest := "sha256:" + hex.EncodeToString(sum[:])
	if got := receipt.StaticContractGateDigest(); got != wantDigest {
		t.Fatalf("StaticContractGateDigest() = %q, want %q", got, wantDigest)
	}

	r, _, _ := sampleValidReceipt()
	if got := receipt.SanitizeSourceHint(filepath.Join("/Users", "alice", "run", "b128_w4_a16.cubin.hex")); got != "b128_w4_a16.cubin.hex" {
		t.Fatalf("SanitizeSourceHint = %q, want b128_w4_a16.cubin.hex", got)
	}
	if got := receipt.SanitizeSourceHint(`C:\Users\alice\b128.cubin`); got != "b128.cubin" {
		t.Fatalf("SanitizeSourceHint Windows = %q, want b128.cubin", got)
	}

	raw, err := r.MarshalIndent()
	if err != nil {
		t.Fatalf("MarshalIndent: %v", err)
	}
	if strings.Contains(string(raw), `"dims"`) {
		t.Fatalf("ceil_div_1d JSON should omit zero dims:\n%s", raw)
	}
	if strings.Contains(string(raw), `"end_to_end"`) {
		t.Fatalf("isolated_kernel JSON should omit nil end_to_end:\n%s", raw)
	}

	parsed, err := receipt.Parse(raw)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if err := parsed.Validate(); err != nil {
		t.Fatalf("Validate after round-trip: %v", err)
	}
	raw2, err := parsed.MarshalIndent()
	if err != nil {
		t.Fatalf("second MarshalIndent: %v", err)
	}
	if string(raw) != string(raw2) {
		t.Fatalf("round-trip JSON drift:\ngot:\n%s\nwant:\n%s", raw2, raw)
	}
}

func TestGridRuleAndHopperExtensionFields(t *testing.T) {
	// 1. ceil_div_1d
	g1 := receipt.CeilDiv1DGrid(128)
	d1, err := g1.GridDims(1000)
	if err != nil || d1 != ([3]uint32{8, 1, 1}) {
		t.Fatalf("CeilDiv1DGrid(128).GridDims(1000) = %v, %v; want [8 1 1], nil", d1, err)
	}
	if _, err := g1.GridDims(0); err == nil {
		t.Fatal("expected error for GridDims(0)")
	}

	// 2. fixed
	gf := receipt.FixedGrid(16, 4, 2)
	df, err := gf.GridDims(1)
	if err != nil || df != ([3]uint32{16, 4, 2}) {
		t.Fatalf("FixedGrid.GridDims = %v, %v; want [16 4 2], nil", df, err)
	}

	// 3. tile_2d + cluster + tensor_map + TMADescriptor (Hopper warp-specialized GEMM readiness)
	gt := receipt.Tile2DGrid(128, 256)
	if _, err := gt.GridDims(4096); err == nil {
		t.Fatal("Tile2DGrid.GridDims(1D) must fail and direct caller to GridDims2D")
	}
	dt, err := gt.GridDims2D(4096, 8192)
	if err != nil || dt != ([3]uint32{32, 32, 1}) {
		t.Fatalf("Tile2DGrid(128, 256).GridDims2D(4096, 8192) = %v, %v; want [32 32 1], nil", dt, err)
	}

	r, _, _ := sampleValidReceipt()
	cluster := [3]uint32{2, 1, 1}
	r.Candidate.Launch.Grid = gt
	r.Candidate.Launch.Block = [3]uint32{384, 1, 1}
	r.Candidate.Launch.Cluster = &cluster
	r.Candidate.Launch.SharedMemBytes = 98304
	r.Candidate.Launch.Args = []receipt.ArgSpec{
		{Name: "a_tma", Kind: receipt.ArgTensorMap, DType: "fp16", SizeBytes: 128, AlignBytes: 64},
		{Name: "b_tma", Kind: receipt.ArgTensorMap, DType: "fp16", SizeBytes: 128, AlignBytes: 64},
		{Name: "c_ptr", Kind: receipt.ArgGlobalPtr, DType: "fp16", SizeBytes: 8, AlignBytes: 16},
		{Name: "m", Kind: receipt.ArgScalar, DType: "i32", SizeBytes: 4},
	}
	r.Extensions.NVIDIA.Candidate.ReqNTID = [3]int{384, 1, 1}
	r.Extensions.NVIDIA.Candidate.TMADescriptors = []receipt.TMADescriptor{
		{ParamOrdinal: 0, Rank: 2, BoxDims: []int{128, 64}, ElemBytes: 2, Swizzle: "128B"},
		{ParamOrdinal: 1, Rank: 2, BoxDims: []int{64, 256}, ElemBytes: 2, Swizzle: "128B"},
	}
	atol, rtol := 1e-3, 1e-3
	r.Correctness.Workload = "gemm_f16_f16_f16"
	r.Correctness.Input.Dims = []int64{4096, 8192, 4096}
	r.Correctness.Tolerance = receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: &atol, RTol: &rtol}
	r.Checks[1].DefinitionDigest = receipt.DeviceParityGateDigest(*r.Correctness)

	data, err := r.MarshalIndent()
	if err != nil {
		t.Fatalf("Hopper GEMM receipt MarshalIndent: %v", err)
	}
	got, err := receipt.Parse(data)
	if err != nil {
		t.Fatalf("Hopper GEMM receipt Parse: %v", err)
	}
	if err := got.Validate(); err != nil {
		t.Fatalf("Hopper GEMM receipt Validate: %v", err)
	}
}

func TestToleranceModes(t *testing.T) {
	r, _, _ := sampleValidReceipt()
	maxULP := uint64(2)
	r.Correctness.Tolerance = receipt.Tolerance{Mode: receipt.ToleranceULP, MaxULP: &maxULP}
	r.Correctness.MaxULP = 2
	r.Correctness.MaxAbsDiff = 1e-6
	r.Checks[1].DefinitionDigest = receipt.DeviceParityGateDigest(*r.Correctness)
	if err := r.Validate(); err != nil {
		t.Fatalf("valid ULP tolerance rejected: %v", err)
	}

	// Exceeding MaxULP with Verdict=PASS must fail Validate.
	r.Correctness.MaxULP = 3
	if err := r.Validate(); err == nil {
		t.Fatal("expected Validate error when max_ulp > tolerance.max_ulp with PASS verdict")
	}
}

func TestStatusNote(t *testing.T) {
	r, _, _ := sampleValidReceipt()
	if got := r.StatusNote(); got != "faster in isolation (warm L2, 1 run; between-run spread not measured), not verified end to end" {
		t.Fatalf("isolated PASS StatusNote() = %q", got)
	}
	r.Scope = receipt.ScopeEndToEnd
	r.EndToEnd = &receipt.EndToEnd{Workload: "llama-decode", BaselineGoodput: 10, CandidateGoodput: 11, Unit: "req/s", Verdict: receipt.Pass}
	if err := r.Validate(); err != nil {
		t.Fatalf("valid end_to_end receipt failed Validate: %v", err)
	}
	if got := r.StatusNote(); got != "verified end to end" {
		t.Fatalf("end_to_end PASS StatusNote() = %q", got)
	}
	r.Verdict = receipt.Fail
	if got := r.StatusNote(); got != "rejected" {
		t.Fatalf("FAIL StatusNote() = %q", got)
	}
}

func TestPCGAndBootstrapGoldenVector(t *testing.T) {
	rng := receipt.NewPCG(1)
	flips := make([]int, 10)
	for i := range flips {
		flips[i] = rng.IntN(2)
	}
	// Verify deterministic reproducibility across calls.
	rng2 := receipt.NewPCG(1)
	for i, want := range flips {
		if got := rng2.IntN(2); got != want {
			t.Fatalf("PCG flip[%d] = %d, want %d", i, got, want)
		}
	}
	// Pin exact golden first 10 coin flips for seed=1, stream=0x9e3779b97f4a7c15
	// so cross-language verifiers can check their PCG64 implementation.
	wantFlips := []int{1, 1, 1, 1, 1, 0, 1, 0, 1, 1}
	for i := range wantFlips {
		if flips[i] != wantFlips[i] {
			t.Fatalf("PCG golden flips = %v, want %v", flips, wantFlips)
		}
	}

	// Positive paired-timing control: consistent 1.05x speedup clears 1.02.
	baseUs := make([]float64, 40)
	candUs := make([]float64, 40)
	for i := range baseUs {
		baseUs[i] = 105.0 + float64(i%5)*0.1
		candUs[i] = 100.0 + float64(i%5)*0.09
	}
	bMed, cMed, medSpd, ci95, verdict, err := receipt.SummarizePairedTiming(
		baseUs, candUs, receipt.DefaultBootstrapResamples, 1.02, receipt.NewPCG(1),
	)
	if err != nil {
		t.Fatalf("SummarizePairedTiming: %v", err)
	}
	if verdict != receipt.Pass || ci95[0] < 1.049 || medSpd < ci95[0] || medSpd > ci95[1] || bMed <= cMed {
		t.Fatalf("unexpected positive summary: base=%v cand=%v med=%v ci95=%v verdict=%v", bMed, cMed, medSpd, ci95, verdict)
	}

	// Crucial statistical control: median speedup > 1.02 (~1.025), while high
	// variance pushes CI95[0] < 1.02 -> verdict MUST be Fail!
	noisyBase := []float64{103, 103, 103, 103, 103, 103, 95, 95, 95, 95, 95, 103}
	noisyCand := []float64{100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100}
	_, _, noisyMed, noisyCI, noisyVerdict, err := receipt.SummarizePairedTiming(
		noisyBase, noisyCand, receipt.DefaultBootstrapResamples, 1.02, receipt.NewPCG(1),
	)
	if err != nil {
		t.Fatalf("SummarizePairedTiming noisy: %v", err)
	}
	if noisyMed < 1.02 {
		t.Fatalf("control setup broken: noisyMed=%v, want >= 1.02", noisyMed)
	}
	if noisyCI[0] >= 1.02 {
		t.Fatalf("control setup broken: noisyCI[0]=%v, want < 1.02", noisyCI[0])
	}
	if noisyVerdict != receipt.Fail {
		t.Fatalf("SummarizePairedTiming returned %s when CI95[0]=%v < 1.02 (med=%v)", noisyVerdict, noisyCI[0], noisyMed)
	}
}

func TestParseRejectsUnknownAndTrailing(t *testing.T) {
	r, _, _ := sampleValidReceipt()
	raw, err := r.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}

	if _, err := receipt.Parse([]byte("{malformed")); err == nil {
		t.Fatal("expected Parse error on malformed JSON")
	}
	if _, err := receipt.Parse(append(raw, []byte(`{"extra":1}`)...)); err == nil {
		t.Fatal("expected Parse error on trailing JSON value")
	}

	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		t.Fatal(err)
	}
	obj["unknown_field"] = true
	withUnknown, err := json.Marshal(obj)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := receipt.Parse(withUnknown); err == nil {
		t.Fatal("expected Parse error on unknown field")
	}
}

func TestValidateRejectsInvalidReceipts(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*receipt.Receipt)
		want   string
	}{
		{
			name:   "BlankDeviceName",
			mutate: func(r *receipt.Receipt) { r.Timing.DeviceName = " " },
			want:   "timing.device_name",
		},
		{
			name:   "WrongFormat",
			mutate: func(r *receipt.Receipt) { r.Format = "kernelreceipt/v99" },
			want:   "format=",
		},
		{
			name:   "NonUTCCreatedAt",
			mutate: func(r *receipt.Receipt) { r.CreatedAt = "2026-11-18T14:00:00-08:00" },
			want:   "UTC",
		},
		{
			name:   "UppercaseDigest",
			mutate: func(r *receipt.Receipt) { r.Candidate.SHA256 = strings.ToUpper(r.Candidate.SHA256) },
			want:   "candidate.sha256",
		},
		{
			name:   "HostPathInSourceHint",
			mutate: func(r *receipt.Receipt) { r.Candidate.SourceHint = "/Users/alice/cand.cubin" },
			want:   "source_hint",
		},
		{
			name:   "HostPathInDetail",
			mutate: func(r *receipt.Receipt) { r.Checks[0].Detail = "loaded /home/bob/cand.cubin" },
			want:   "host path",
		},
		{
			name:   "TimingWithoutPairedTimingCheck",
			mutate: func(r *receipt.Receipt) { r.Checks = r.Checks[:2] },
			want:   "timing section present without",
		},
		{
			name:   "CorrectnessWithoutDeviceParityCheck",
			mutate: func(r *receipt.Receipt) { r.Checks = []receipt.Check{r.Checks[0], r.Checks[2]} },
			want:   "correctness section present without",
		},
		{
			name: "UnmetShapeAssumption",
			mutate: func(r *receipt.Receipt) {
				r.Baseline.Launch.Assumes = []receipt.ShapeAssumption{{Param: "n", MultipleOf: 3}}
			},
			want: "n % 3 == 0 not satisfied by correctness.input.n",
		},
		{
			name: "UnknownAssumptionParam",
			mutate: func(r *receipt.Receipt) {
				r.Candidate.Launch.Assumes = []receipt.ShapeAssumption{{Param: "m", MultipleOf: 16}}
			},
			want: "unknown param",
		},
		{
			name:   "UnknownL2Mode",
			mutate: func(r *receipt.Receipt) { r.Timing.L2 = "cold" },
			want:   `timing.l2="cold"`,
		},
		{
			name:   "WarmWithScrub",
			mutate: func(r *receipt.Receipt) { r.Timing.L2ScrubBytes = 1 << 20 },
			want:   "l2_scrub_bytes=1048576, want 0",
		},
		{
			name:   "NegativeL2Bytes",
			mutate: func(r *receipt.Receipt) { r.Timing.L2Bytes = -1 },
			want:   "l2_bytes=-1",
		},
		{
			name: "FlushedWithoutEvidence",
			mutate: func(r *receipt.Receipt) {
				r.Timing.L2 = receipt.L2Flushed
			},
			want: "timing.l2=flushed without l2_bytes",
		},
		{
			name: "FlushedScrubSmallerThanTwiceL2",
			mutate: func(r *receipt.Receipt) {
				flushed(r.Timing)
				r.Timing.L2ScrubBytes = 2*r.Timing.L2Bytes - 1
			},
			want: "want >= 2*l2_bytes",
		},
		{
			name: "FlushedWithoutPersistenceReset",
			mutate: func(r *receipt.Receipt) {
				flushed(r.Timing)
				r.Timing.PersistenceReset = false
			},
			want: "timing.l2=flushed without persistence_reset",
		},
		{
			name:   "NoPersistenceReset",
			mutate: func(r *receipt.Receipt) { r.Timing.PersistenceReset = false },
			want:   "timing.persistence_reset is not set",
		},
		{
			name:   "NoPostParity",
			mutate: func(r *receipt.Receipt) { r.Timing.PostParity = nil },
			want:   "timing.post_parity is missing",
		},
		{
			name:   "PostParityNoneChecked",
			mutate: func(r *receipt.Receipt) { r.Timing.PostParity = &receipt.PostParity{} },
			want:   "post_parity.checked=0",
		},
		{
			name:   "PostParityMoreThanRounds",
			mutate: func(r *receipt.Receipt) { r.Timing.PostParity = &receipt.PostParity{Checked: 201, Passed: 201} },
			want:   "post_parity.checked=201",
		},
		{
			name:   "PostParityFailed",
			mutate: func(r *receipt.Receipt) { r.Timing.PostParity = &receipt.PostParity{Checked: 25, Passed: 24} },
			want:   "24 of 25 checked launches passed",
		},
		{
			name: "ZeroAssumptionMultiple",
			mutate: func(r *receipt.Receipt) {
				r.Candidate.Launch.Assumes = []receipt.ShapeAssumption{{Param: "n", MultipleOf: 0}}
			},
			want: "multiple_of=0",
		},
		{
			name:   "ZeroBlockDim",
			mutate: func(r *receipt.Receipt) { r.Candidate.Launch.Block = [3]uint32{128, 0, 1} },
			want:   "block dimensions",
		},
		{
			name:   "NegativeParamOffset",
			mutate: func(r *receipt.Receipt) { r.Candidate.Launch.ParamOffset = -4 },
			want:   "param_offset",
		},
		{
			name:   "NonPowerOfTwoAlign",
			mutate: func(r *receipt.Receipt) { r.Candidate.Launch.Args[0].AlignBytes = 12 },
			want:   "power of two",
		},
		{
			name:   "TooFewRounds",
			mutate: func(r *receipt.Receipt) { r.Timing.Rounds = 9 },
			want:   "timing.rounds",
		},
		{
			name:   "InvertedCI95",
			mutate: func(r *receipt.Receipt) { r.Timing.CI95 = [2]float64{1.05, 1.06}; r.Timing.MedianSpeedup = 1.04 },
			want:   "does not bracket",
		},
		{
			name:   "CI95LowerBelowThresholdWithPass",
			mutate: func(r *receipt.Receipt) { r.Timing.CI95 = [2]float64{1.015, 1.045}; r.Timing.MedianSpeedup = 1.03 },
			want:   "timing.verdict",
		},
		{
			name:   "MismatchesWithBitExactPass",
			mutate: func(r *receipt.Receipt) { r.Correctness.Mismatches = 1 },
			want:   "correctness.verdict",
		},
		{
			name:   "NaNMedian",
			mutate: func(r *receipt.Receipt) { r.Timing.MedianSpeedup = math.NaN() },
			want:   "median_speedup",
		},
		{
			name:   "TopLevelFailContradictingAllPass",
			mutate: func(r *receipt.Receipt) { r.Verdict = receipt.Fail },
			want:   "verdict is FAIL, but all checks",
		},
		{
			name: "TopLevelPassWithFailedTiming",
			mutate: func(r *receipt.Receipt) {
				r.Timing.CI95 = [2]float64{1.005, 1.015}
				r.Timing.MedianSpeedup = 1.010
				r.Timing.Verdict = receipt.Fail
				r.Checks[2].Verdict = receipt.Fail
				r.Verdict = receipt.Pass
			},
			want: "verdict is PASS",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, _, _ := sampleValidReceipt()
			tc.mutate(r)
			err := r.Validate()
			if err == nil {
				t.Fatalf("expected Validate error containing %q, got nil", tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Validate error = %q, want substring %q", err.Error(), tc.want)
			}
		})
	}
}

type fakeRunner struct {
	staticOnly bool
	staticObs  *receipt.StaticObservation
	corrObs    *receipt.Correctness
	timObs     *receipt.Timing
}

func (f fakeRunner) RunStatic(_ context.Context, _ *receipt.Receipt, _, _ []byte) (*receipt.StaticObservation, error) {
	return f.staticObs, nil
}

func (f fakeRunner) RunCorrectness(_ context.Context, _ *receipt.Receipt, _, _ []byte) (*receipt.Correctness, error) {
	if f.staticOnly {
		return nil, receipt.ErrSkipCheck
	}
	return f.corrObs, nil
}

func (f fakeRunner) RunTiming(_ context.Context, _ *receipt.Receipt, _, _ []byte) (*receipt.Timing, error) {
	if f.staticOnly {
		return nil, receipt.ErrSkipCheck
	}
	return f.timObs, nil
}

func matchingRunner(r *receipt.Receipt, staticOnly bool) fakeRunner {
	nvCopy := *r.Extensions.NVIDIA
	nvCopy.Baseline.RequiredAlign = append([]int(nil), nvCopy.Baseline.RequiredAlign...)
	nvCopy.Candidate.RequiredAlign = append([]int(nil), nvCopy.Candidate.RequiredAlign...)
	corrCopy := *r.Correctness
	// Fresh timing run has slightly different raw microseconds and interval
	// while still clearing r.Timing.Threshold (1.02).
	timCopy := *r.Timing
	timCopy.BaselineMedianUs = 3412.80
	timCopy.CandidateMedianUs = 3284.10
	timCopy.MedianSpeedup = 1.0392
	timCopy.CI95 = [2]float64{1.0381, 1.0401}
	timCopy.PersistenceReset = true
	return fakeRunner{
		staticOnly: staticOnly,
		staticObs:  &receipt.StaticObservation{Verdict: receipt.Pass, NVIDIA: &nvCopy},
		corrObs:    &corrCopy,
		timObs:     &timCopy,
	}
}

func hasFailedField(rep *receipt.VerifyReport, sub string) bool {
	for _, f := range rep.Fields {
		if !f.Agree && strings.Contains(f.Field, sub) {
			return true
		}
	}
	return false
}

func TestVerifyTamperMatrix(t *testing.T) {
	ctx := context.Background()

	// 1. Clean full verification agrees despite different raw timing numbers.
	r, baseCubin, candCubin := sampleValidReceipt()
	rep, err := receipt.Verify(ctx, r, baseCubin, candCubin, matchingRunner(r, false))
	if err != nil {
		t.Fatalf("clean Verify error: %v", err)
	}
	if !rep.Agree || rep.Mode != "full" || len(rep.Skipped) != 0 ||
		rep.Timing != receipt.ClaimReproduced || rep.Correctness != receipt.ClaimReproduced ||
		rep.StatusNote != "faster in isolation (warm L2, 1 run; between-run spread not measured), not verified end to end" {
		t.Fatalf("clean full Verify report = %+v", rep)
	}

	// 2. Clean static-only verification agrees and records skipped device gates.
	srep, err := receipt.Verify(ctx, r, baseCubin, candCubin, matchingRunner(r, true))
	if err != nil {
		t.Fatalf("static Verify error: %v", err)
	}
	if !srep.Agree || srep.Mode != "static" || len(srep.Skipped) != 2 ||
		srep.Timing != receipt.ClaimUnverified || srep.Correctness != receipt.ClaimUnverified ||
		srep.StatusNote != "timing unverified (static)" {
		t.Fatalf("static Verify report = %+v", srep)
	}

	// A full verify of a receipt that lists no paired-timing check re-times
	// nothing. v0 agreed and printed a speedup; v1 rejects the receipt.
	t.Run("TimingClaimWithoutCheckFullMode", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		r.Checks = r.Checks[:1]
		r.Timing.MedianSpeedup, r.Timing.CI95 = 1.30, [2]float64{1.28, 1.32}
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, false))
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.Agree || rep.Timing == receipt.ClaimReproduced || rep.StatusNote != "" {
			t.Fatalf("receipt with an unlisted timing claim agreed or claimed a speedup: %+v", rep)
		}
	})

	// A flushed receipt re-timed flushed agrees, and the note names the mode.
	t.Run("FlushedReproduced", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		flushed(r.Timing)
		r.Checks[2].DefinitionDigest = receipt.PairedTimingGateDigest(*r.Timing)
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, false))
		if err != nil {
			t.Fatal(err)
		}
		if !rep.Agree || rep.StatusNote != "faster in isolation (flushed L2, 1 run; between-run spread not measured), not verified end to end" {
			t.Fatalf("flushed verify = agree %v, note %q", rep.Agree, rep.StatusNote)
		}
	})

	// The producer claims flushed, but the timer ran warm.
	t.Run("FlushedClaimRetimedWarm", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		flushed(r.Timing)
		r.Checks[2].DefinitionDigest = receipt.PairedTimingGateDigest(*r.Timing)
		run := matchingRunner(r, false)
		run.timObs.L2, run.timObs.L2Bytes, run.timObs.L2ScrubBytes = "", 0, 0
		rep, err := receipt.Verify(ctx, r, base, cand, run)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.l2") || rep.StatusNote != "" {
			t.Fatalf("flushed claim re-timed warm: agree %v, note %q", rep.Agree, rep.StatusNote)
		}
	})

	// The timer said flushed but recorded too small a scrub.
	t.Run("FlushedRetimedWithoutScrubEvidence", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		flushed(r.Timing)
		r.Checks[2].DefinitionDigest = receipt.PairedTimingGateDigest(*r.Timing)
		run := matchingRunner(r, false)
		run.timObs.L2ScrubBytes = run.timObs.L2Bytes
		rep, err := receipt.Verify(ctx, r, base, cand, run)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.l2") {
			t.Fatalf("flushed re-timing without scrub evidence agreed: %+v", rep.Fields)
		}
	})

	// A flushed claim forged onto a warm receipt fails its gate digest.
	t.Run("FlushedClaimWarmDigest", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		flushed(r.Timing)
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, true))
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "checks[2].definition_digest") {
			t.Fatalf("flushed claim with warm digest agreed: %+v", rep.Fields)
		}
	})

	// The re-timing caught a timed candidate launch with wrong output.
	t.Run("RetimedPostParityFailed", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		run := matchingRunner(r, false)
		run.timObs.PostParity = &receipt.PostParity{Checked: 25, Passed: 24}
		rep, err := receipt.Verify(ctx, r, base, cand, run)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.post_parity") || rep.StatusNote != "" {
			t.Fatalf("re-timing with a failed post-timing parity check agreed: %+v", rep.Fields)
		}
	})

	// A flushed re-timing that failed post-timing parity disagrees on the
	// parity check alone: its L2 evidence is real and agrees.
	t.Run("FlushedRetimedPostParityFailed", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		flushed(r.Timing)
		r.Checks[2].DefinitionDigest = receipt.PairedTimingGateDigest(*r.Timing)
		run := matchingRunner(r, false)
		run.timObs.PostParity = &receipt.PostParity{Checked: 25, Passed: 24}
		rep, err := receipt.Verify(ctx, r, base, cand, run)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.post_parity") || hasFailedField(rep, "timing.l2") ||
			hasFailedField(rep, "timing.persistence_reset") {
			t.Fatalf("want disagreement on timing.post_parity only, got %+v", rep.Fields)
		}
	})

	t.Run("RetimedWithoutPostParity", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		run := matchingRunner(r, false)
		run.timObs.PostParity = nil
		rep, err := receipt.Verify(ctx, r, base, cand, run)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.post_parity") {
			t.Fatalf("re-timing without post-timing parity agreed: %+v", rep.Fields)
		}
	})

	t.Run("RetimedWithoutPersistenceReset", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		run := matchingRunner(r, false)
		run.timObs.PersistenceReset = false
		rep, err := receipt.Verify(ctx, r, base, cand, run)
		if err != nil {
			t.Fatal(err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.persistence_reset") {
			t.Fatalf("re-timing without persistence reset agreed: %+v", rep.Fields)
		}
	})

	// 3. Tamper cases: every one must return err == nil and rep.Agree == false!
	t.Run("TamperedCandidateSHA256", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		r.Candidate.SHA256 = receipt.DigestBytes([]byte("other-cubin"))
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, true))
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.Agree || !hasFailedField(rep, "candidate.sha256") {
			t.Fatalf("expected candidate.sha256 failure, got %+v", rep)
		}
	})

	t.Run("SwappedCubins", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		rep, err := receipt.Verify(ctx, r, cand, base, matchingRunner(r, true))
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.Agree || !hasFailedField(rep, "baseline.sha256") || !hasFailedField(rep, "candidate.sha256") {
			t.Fatalf("expected swapped cubin hash failures, got %+v", rep)
		}
	})

	t.Run("ChangedVerdict", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		r.Verdict = receipt.Fail
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, true))
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.Agree || !hasFailedField(rep, "receipt.validate") {
			t.Fatalf("expected receipt.validate failure on flipped verdict, got %+v", rep)
		}
	})

	t.Run("WidenedFabricatedCI95", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		r.Timing.CI95 = [2]float64{0.94, 1.15}
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, true))
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.Agree || !hasFailedField(rep, "receipt.validate") {
			t.Fatalf("expected receipt.validate failure on widened CI95 below threshold, got %+v", rep)
		}
	})

	t.Run("TamperedDefinitionDigest", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		r.Checks[2].DefinitionDigest = receipt.DigestBytes([]byte("weakened-timing-gate"))
		rep, err := receipt.Verify(ctx, r, base, cand, matchingRunner(r, true))
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.Agree || !hasFailedField(rep, "checks[2].definition_digest") {
			t.Fatalf("expected checks[2].definition_digest failure, got %+v", rep)
		}
	})

	t.Run("TamperedELFRegisters", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		runner := matchingRunner(r, true)
		r.Extensions.NVIDIA.Candidate.Registers = 16 // real cubin has 22
		rep, err := receipt.Verify(ctx, r, base, cand, runner)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.Agree || !hasFailedField(rep, "extensions.nvidia.candidate.registers") {
			t.Fatalf("expected registers disagreement, got %+v", rep)
		}
	})

	t.Run("LiveTimingFailsToReproduceSpeedup", func(t *testing.T) {
		r, base, cand := sampleValidReceipt()
		runner := matchingRunner(r, false)
		runner.timObs.MedianSpeedup = 1.008
		runner.timObs.CI95 = [2]float64{1.002, 1.014}
		runner.timObs.Verdict = receipt.Fail
		rep, err := receipt.Verify(ctx, r, base, cand, runner)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if rep.Agree || !hasFailedField(rep, "timing.verdict") {
			t.Fatalf("expected timing.verdict disagreement when re-run fails threshold, got %+v", rep)
		}
		// The re-run happened but did not reproduce: no status may say so.
		if rep.Timing != "" || rep.Correctness != "" || rep.StatusNote != "" {
			t.Fatalf("disagreeing report carries claim statuses: %+v", rep)
		}
	})
}
