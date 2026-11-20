package verifycmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func buildValidTritonReceipt(t *testing.T, basePath, candPath string) *receipt.Receipt {
	t.Helper()
	baseLC := (kernelcheck.LaunchParams{ElemsPerProgram: 1024, Threads: 128, Offset: 0}).LaunchContract()
	candLC := (kernelcheck.LaunchParams{ElemsPerProgram: 128, Threads: 128, Offset: 0}).LaunchContract()

	baseCubin, baseSt, err := kernelcheck.CheckStaticFiles(basePath, "", "add_kernel", baseLC)
	if err != nil {
		t.Fatalf("CheckStaticFiles base: %v", err)
	}
	candCubin, candSt, err := kernelcheck.CheckStaticFiles(candPath, "", "add_kernel", candLC)
	if err != nil {
		t.Fatalf("CheckStaticFiles cand: %v", err)
	}
	baseLC.Args = baseSt.Args
	candLC.Args = candSt.Args

	toolHash := receipt.DigestBytes([]byte("cudabin-test"))
	corr := &receipt.Correctness{
		Workload:  kernelcheck.WorkloadVectorAddF32,
		Reference: kernelcheck.ReferenceFloat32Sum,
		Input: receipt.InputSpec{
			Generator: kernelcheck.GeneratorModularF32V1,
			Seed:      1,
			N:         67108864,
			DType:     "f32",
		},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact},
		Verdict:   receipt.Pass,
	}
	tim := &receipt.Timing{
		N:                  67108864,
		Warmup:             20,
		Rounds:             200,
		Seed:               1,
		OrderRandomization: receipt.OrderInterleavedPCG64,
		BootstrapResamples: receipt.DefaultBootstrapResamples,
		BaselineMedianUs:   3404.10,
		CandidateMedianUs:  3272.50,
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
			SourceHint: filepath.Base(basePath),
			Kernel:     "add_kernel",
			Launch:     baseLC,
		},
		Candidate: receipt.KernelArtifact{
			SHA256:     receipt.DigestBytes(candCubin),
			SourceHint: filepath.Base(candPath),
			Kernel:     "add_kernel",
			Launch:     candLC,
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
				SMTarget:  candSt.Target,
				Baseline:  baseSt.Facts,
				Candidate: candSt.Facts,
			},
		},
	}
	if err := r.Validate(); err != nil {
		t.Fatalf("buildValidTritonReceipt Validate: %v", err)
	}
	return r
}

func writeReceiptFile(t *testing.T, path string, v any) {
	t.Helper()
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestVerifyCLITamperAndExitCodes(t *testing.T) {
	const (
		srcBaseCubin = "../../../testdata/thirdparty/triton_add_scalar.cubin.hex"
		srcBaseSASS  = "../../../testdata/thirdparty/triton_add_scalar.sass"
		srcCandCubin = "../../../testdata/thirdparty/triton_add_vec4.cubin.hex"
		srcCandSASS  = "../../../testdata/thirdparty/triton_add_vec4.sass"
	)

	dir := t.TempDir()
	copyFixture := func(src string) string {
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		dst := filepath.Join(dir, filepath.Base(src))
		if err := os.WriteFile(dst, b, 0o600); err != nil {
			t.Fatal(err)
		}
		return dst
	}
	basePath := copyFixture(srcBaseCubin)
	copyFixture(srcBaseSASS)
	candPath := copyFixture(srcCandCubin)
	copyFixture(srcCandSASS)

	// 1. Clean receipt in same directory verifies with exit 0 using -static (both text & -json)
	//    without even needing explicit -base / -cand flags!
	cleanReceipt := buildValidTritonReceipt(t, basePath, candPath)
	cleanPath := filepath.Join(dir, "clean.receipt.json")
	rawClean, err := cleanReceipt.MarshalIndent()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(cleanPath, rawClean, 0o600); err != nil {
		t.Fatal(err)
	}

	var out, errBuf bytes.Buffer
	if code := run([]string{"-static", cleanPath}, &out, &errBuf); code != 0 {
		t.Fatalf("clean verify -static exit = %d, want 0\nstdout:\n%s\nstderr:\n%s", code, out.String(), errBuf.String())
	}
	// Static mode re-times nothing, so it must not state a speedup.
	if !strings.Contains(out.String(), "verify: AGREE (receipt=PASS, timing unverified (static))") ||
		!strings.Contains(out.String(), "claims: timing=unverified correctness=unverified") ||
		strings.Contains(out.String(), "faster") {
		t.Fatalf("unexpected clean text output:\n%s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := run([]string{"-static", "-json", cleanPath}, &out, &errBuf); code != 0 {
		t.Fatalf("clean verify -static -json exit = %d, want 0", code)
	}
	var rep receipt.VerifyReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal VerifyReport: %v", err)
	}
	if !rep.Agree || rep.Mode != "static" || rep.Timing != receipt.ClaimUnverified ||
		rep.Correctness != receipt.ClaimUnverified || rep.StatusNote != "timing unverified (static)" {
		t.Fatalf("unexpected JSON VerifyReport: %+v", rep)
	}

	// A consistently forged timing section (DECISIONS.md 2026-11-19 FINDING)
	// still agrees statically: nothing covers the numbers. It must say the
	// timing claim is unverified, never that the candidate is faster.
	forged := buildValidTritonReceipt(t, basePath, candPath)
	forged.Timing.MedianSpeedup = 1.30
	forged.Timing.CI95 = [2]float64{1.28, 1.32}
	forged.Timing.CandidateMedianUs = forged.Timing.BaselineMedianUs / 1.30
	forgedPath := filepath.Join(dir, "forged.receipt.json")
	writeReceiptFile(t, forgedPath, forged)
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"-static", forgedPath}, &out, &errBuf); code != 0 {
		t.Fatalf("forged-timing verify -static exit = %d, want 0\n%s%s", code, out.String(), errBuf.String())
	}
	if !strings.Contains(out.String(), "timing unverified (static)") || strings.Contains(out.String(), "faster") {
		t.Fatalf("forged-timing receipt: static output claims more than it checked:\n%s", out.String())
	}

	// A stated shape assumption is checked against the tested n and named.
	assumed := buildValidTritonReceipt(t, basePath, candPath)
	assumed.Candidate.Launch.Assumes = []receipt.ShapeAssumption{{Param: "n", MultipleOf: 16}}
	assumedPath := filepath.Join(dir, "assumed.receipt.json")
	writeReceiptFile(t, assumedPath, assumed)
	out.Reset()
	errBuf.Reset()
	if code := run([]string{"-static", assumedPath}, &out, &errBuf); code != 0 {
		t.Fatalf("assumed verify -static exit = %d, want 0\n%s%s", code, out.String(), errBuf.String())
	}
	if !strings.Contains(out.String(), "verify: AGREE (receipt=PASS, timing unverified (static), valid for n % 16 == 0)") {
		t.Fatalf("assumption not named in AGREE line:\n%s", out.String())
	}

	// 2. Without -static and without gpu-lock / GPU, exits 2 (setup error).
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("GPU_LOCKDIR", filepath.Join(dir, "no-lock"))
	out.Reset()
	errBuf.Reset()
	if code := run([]string{cleanPath}, &out, &errBuf); code != 2 {
		t.Fatalf("verify without -static and without gpu-lock exit = %d, want 2 (stderr=%s)", code, errBuf.String())
	}

	// 3. Setup errors (exit 2): missing receipt, malformed JSON, unknown JSON field, missing cubin.
	for _, tc := range []struct {
		name string
		args []string
	}{
		{"NoArgs", nil},
		{"MissingReceipt", []string{"-static", filepath.Join(dir, "nope.json")}},
		{"MissingExplicitBase", []string{"-static", "-base", filepath.Join(dir, "missing.cubin"), cleanPath}},
	} {
		t.Run("SetupErr_"+tc.name, func(t *testing.T) {
			out.Reset()
			errBuf.Reset()
			if code := run(tc.args, &out, &errBuf); code != 2 {
				t.Fatalf("%s exit = %d, want 2", tc.name, code)
			}
		})
	}

	malformedPath := filepath.Join(dir, "malformed.json")
	if err := os.WriteFile(malformedPath, []byte("{not-json"), 0o600); err != nil {
		t.Fatal(err)
	}
	if code := run([]string{"-static", malformedPath}, &out, &errBuf); code != 2 {
		t.Fatalf("malformed JSON exit = %d, want 2", code)
	}

	// 4. Tamper suite: every tampered receipt MUST exit 1 (DISAGREE)!
	tamperCases := []struct {
		name   string
		args   func(p string) []string
		mutate func(*receipt.Receipt)
	}{
		{
			name: "ChangedCubinSHA256",
			mutate: func(r *receipt.Receipt) {
				r.Candidate.SHA256 = receipt.DigestBytes([]byte("tampered-bytes"))
			},
		},
		{
			name: "SwappedCubins",
			args: func(p string) []string {
				return []string{"-static", "-base", candPath, "-cand", basePath, p}
			},
			mutate: func(r *receipt.Receipt) {},
		},
		{
			name: "ChangedVerdict",
			mutate: func(r *receipt.Receipt) {
				r.Verdict = receipt.Fail
			},
		},
		{
			// Written before gate version 2: no post-timing parity.
			name:   "TimingWithoutPostParity",
			mutate: func(r *receipt.Receipt) { r.Timing.PostParity = nil },
		},
		{
			name:   "FailedPostParity",
			mutate: func(r *receipt.Receipt) { r.Timing.PostParity = &receipt.PostParity{Checked: 25, Passed: 24} },
		},
		{
			name: "WidenedCI95",
			mutate: func(r *receipt.Receipt) {
				r.Timing.CI95 = [2]float64{0.98, 1.12}
			},
		},
		{
			name: "TamperedGateDefinitionDigest",
			mutate: func(r *receipt.Receipt) {
				r.Checks[1].DefinitionDigest = receipt.DigestBytes([]byte("forged-gate"))
			},
		},
		{
			name: "TamperedLaunchOffset",
			mutate: func(r *receipt.Receipt) {
				r.Candidate.Launch.ParamOffset = 4 // triggers 16B LDG.E.128 misalignment on cand!
			},
		},
		{
			name: "TamperedLaunchBlockReqNTID",
			mutate: func(r *receipt.Receipt) {
				r.Candidate.Launch.Block = [3]uint32{256, 1, 1} // violates ReqNTID [128, 1, 1]!
			},
		},
		{
			name: "TimingWithoutPairedTimingCheck",
			mutate: func(r *receipt.Receipt) {
				r.Checks = r.Checks[:2]
			},
		},
		{
			name: "CorrectnessWithoutDeviceParityCheck",
			mutate: func(r *receipt.Receipt) {
				r.Checks = []receipt.Check{r.Checks[0], r.Checks[2]}
			},
		},
		{
			name: "UnmetShapeAssumption",
			mutate: func(r *receipt.Receipt) {
				r.Candidate.Launch.Assumes = []receipt.ShapeAssumption{{Param: "n", MultipleOf: 3}}
			},
		},
		{
			name: "TamperedELFRegisters",
			mutate: func(r *receipt.Receipt) {
				r.Extensions.NVIDIA.Candidate.Registers = 99
			},
		},
	}

	for _, tc := range tamperCases {
		t.Run("Tamper_"+tc.name, func(t *testing.T) {
			r := buildValidTritonReceipt(t, basePath, candPath)
			tc.mutate(r)
			p := filepath.Join(dir, "tamper_"+tc.name+".json")
			writeReceiptFile(t, p, r)
			args := []string{"-static", p}
			if tc.args != nil {
				args = tc.args(p)
			}
			out.Reset()
			errBuf.Reset()
			if code := run(args, &out, &errBuf); code != 1 {
				t.Fatalf("%s exit = %d, want 1\nstdout:\n%s\nstderr:\n%s", tc.name, code, out.String(), errBuf.String())
			}
			if !strings.Contains(out.String(), "DISAGREE") {
				t.Fatalf("%s missing DISAGREE in output:\n%s", tc.name, out.String())
			}
		})
	}
}

// TestVerifyCLIQuality checks -base-scores/-cand-scores against the
// conformance vectors in package receipt's testdata.
func TestVerifyCLIQuality(t *testing.T) {
	const vectors = "../../../../host/receipt/testdata/quality/"
	dir := t.TempDir()
	var paths []string
	for _, src := range []string{
		"../../../testdata/thirdparty/triton_add_scalar.cubin.hex",
		"../../../testdata/thirdparty/triton_add_scalar.sass",
		"../../../testdata/thirdparty/triton_add_vec4.cubin.hex",
		"../../../testdata/thirdparty/triton_add_vec4.sass",
	} {
		b, err := os.ReadFile(src)
		if err != nil {
			t.Fatal(err)
		}
		dst := filepath.Join(dir, filepath.Base(src))
		if err := os.WriteFile(dst, b, 0o600); err != nil {
			t.Fatal(err)
		}
		paths = append(paths, dst)
	}
	withQuality := func(vector string, edit func(*receipt.Quality)) string {
		var q receipt.Quality
		raw, err := os.ReadFile(vectors + vector + "/quality.json")
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &q); err != nil {
			t.Fatal(err)
		}
		if edit != nil {
			edit(&q)
		}
		r := buildValidTritonReceipt(t, paths[0], paths[2])
		r.Quality = &q
		v := receipt.Fail
		if q.Verdict == receipt.QualityPass {
			v = receipt.Pass
		}
		r.Checks = append(r.Checks, receipt.Check{
			Name:             receipt.CheckPairedQuality,
			DefinitionDigest: receipt.PairedQualityGateDigest(q),
			Tool:             "qualitypair",
			ToolSHA256:       receipt.DigestBytes([]byte("qualitypair")),
			Verdict:          v,
		})
		r.Verdict = v
		p := filepath.Join(dir, vector+".receipt.json")
		writeReceiptFile(t, p, r)
		return p
	}
	scores := func(vector string) []string {
		return []string{"-base-scores", vectors + vector + "/base.jsonl", "-cand-scores", vectors + vector + "/cand.jsonl"}
	}
	runCLI := func(args ...string) (int, string) {
		var out, errBuf bytes.Buffer
		code := run(args, &out, &errBuf)
		return code, out.String() + errBuf.String()
	}

	pass := withQuality("exact_match_pass", nil)
	code, out := runCLI(append(append([]string{"-static"}, scores("exact_match_pass")...), pass)...)
	if code != 0 || !strings.Contains(out, "quality=reproduced") || !strings.Contains(out, "timing unverified (static)") {
		t.Fatalf("score files: exit %d\n%s", code, out)
	}
	code, out = runCLI("-static", pass)
	if code != 0 || !strings.Contains(out, "quality=unverified") {
		t.Fatalf("no score files: exit %d\n%s", code, out)
	}
	if code, out = runCLI("-static", "-base-scores", vectors+"exact_match_pass/base.jsonl", pass); code != 2 {
		t.Fatalf("one score file: exit %d, want 2\n%s", code, out)
	}
	if code, out = runCLI(append(append([]string{"-static"}, scores("exact_match_churn")...), pass)...); code != 2 {
		t.Fatalf("score files the receipt does not name: exit %d, want 2\n%s", code, out)
	}

	// A WITHHELD evaluation rewritten as a consistent PASS: Validate cannot
	// see it, the score files can.
	forged := withQuality("exact_match_churn", func(q *receipt.Quality) {
		q.MeanDelta, q.CI95, q.Verdict = 0, [2]float64{-0.01, 0.01}, receipt.QualityPass
	})
	if code, out = runCLI("-static", forged); code != 0 {
		t.Fatalf("forged quality without score files: exit %d, want 0 (unverified)\n%s", code, out)
	}
	code, out = runCLI(append(append([]string{"-static"}, scores("exact_match_churn")...), forged)...)
	if code != 1 || !strings.Contains(out, "DISAGREE  quality.verdict") {
		t.Fatalf("forged quality with score files: exit %d, want 1\n%s", code, out)
	}
}
