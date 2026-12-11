package cudakorrect_test

import (
	"context"
	"encoding/json"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

func requireHostEmuCompiler(t *testing.T) {
	t.Helper()
	if _, err := hostemu.Compiler(); err != nil {
		t.Skipf("hostemu C++ compiler unavailable: %v", err)
	}
}

func TestHostEmuBuggyThenFixedSession(t *testing.T) {
	requireHostEmuCompiler(t)

	const n = 32
	x := make([]float32, n)
	y := make([]float32, n)
	want := make([]float32, n)
	for i := range n {
		x[i] = float32(i + 1)
		y[i] = float32(i) * 0.5
		want[i] = 2.0*x[i] + y[i]
	}

	const baselineCU = `__global__ void saxpy(const float* x, const float* y, float* out) {
    int i = threadIdx.x;
    if (i < 32) {
        out[i] = 2.0f * x[i] + y[i];
    }
}
`
	// Deliberately buggy candidate: corrupts index 5 by +0.25 and index 11 by +1.0.
	const buggyCU = `__global__ void saxpy(const float* x, const float* y, float* out) {
    int i = threadIdx.x;
    if (i < 32) {
        float v = 2.0f * x[i] + y[i];
        if (i == 5) v += 0.25f;
        if (i == 11) v += 1.0f;
        out[i] = v;
    }
}
`
	// Fixed candidate: matches reference exactly.
	const fixedCU = `__global__ void saxpy(const float* x, const float* y, float* out) {
    int i = threadIdx.x;
    if (i < 32) {
        out[i] = fmaf(2.0f, x[i], y[i]);
    }
}
`

	spec := &cudakorrect.HostEmuSpec{
		FixtureID: "saxpy-32-frozen",
		Launch:    "eg_emu_launch(dim3(1), dim3(32), 0, saxpy, x, y, out)",
		Inputs: []cudakorrect.HostEmuInput{
			cudakorrect.Float32Input("x", x),
			cudakorrect.Float32Input("y", y),
		},
		Outputs: []cudakorrect.HostEmuOutput{
			{
				Name:      "out",
				WantF32:   want,
				Tolerance: cudakorrect.SliceTolerance{MaxAbs: 1e-5, RelMax: 1e-5},
			},
		},
	}

	step := 0
	clock := func() time.Time {
		step++
		return time.Date(2026, 11, 21, 14, 0, step, 0, time.UTC)
	}

	sess, err := cudakorrect.NewSession(cudakorrect.SessionConfig{
		RunID:          "20261121-saxpy-e2e",
		KernelName:     "saxpy",
		BaselineSource: baselineCU,
		BaselineFiles: []cudakorrect.BundleFile{
			{Name: "host/saxpy_launch.go", Data: []byte("package host\n// launch saxpy<<<1, 32>>>\n")},
			{Name: "kernel/includes/common.cuh", Data: []byte("#pragma once\n")},
		},

		Runner: &cudakorrect.Runner{HostEmu: spec},
		Now:    clock,
	})
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}

	// Iteration 1: deliberately buggy CUDA kernel must be rejected with exact metrics.
	iter1, err := sess.Submit(context.Background(), cudakorrect.Candidate{
		Label:  "buggy-v1",
		Source: buggyCU,
	})
	if err != nil {
		t.Fatalf("Submit buggy: %v", err)
	}
	v1 := iter1.Verdict
	if v1.Pass {
		t.Fatalf("buggy kernel unexpectedly passed: %+v", v1)
	}
	if v1.Stage != cudakorrect.StageHostEmu || v1.Outcome != hotswap.OutcomeWrongAnswer {
		t.Fatalf("got stage=%s outcome=%s, want hostemu/wrong_answer", v1.Stage, v1.Outcome)
	}
	if len(v1.Slices) != 1 {
		t.Fatalf("got %d slices, want 1", len(v1.Slices))
	}
	s1 := v1.Slices[0]
	if s1.FirstMismatchIndex != 5 {
		t.Errorf("FirstMismatchIndex = %d, want 5", s1.FirstMismatchIndex)
	}
	if s1.ExactCount != 30 {
		t.Errorf("ExactCount = %d, want 30", s1.ExactCount)
	}
	if math.Abs(s1.MaxAbs-1.0) > 1e-6 {
		t.Errorf("MaxAbs = %g, want 1.0", s1.MaxAbs)
	}
	wantRMS := math.Sqrt((0.25*0.25 + 1.0*1.0) / 32.0)
	if math.Abs(s1.RMS-wantRMS) > 1e-6 {
		t.Errorf("RMS = %g, want %g", s1.RMS, wantRMS)
	}
	wantRel := 1.0 / float64(want[11])
	if math.Abs(s1.RelMax-wantRel) > 1e-6 {
		t.Errorf("RelMax = %g, want %g", s1.RelMax, wantRel)
	}
	if v1.Counterexample == nil {
		t.Fatal("expected deterministic Counterexample on mismatch")
	}
	// Index 11 has error 1.0 vs index 5's 0.25; both exceed allowance, so index 11 is worst.
	if v1.Counterexample.Slice != "out" || v1.Counterexample.Index != 11 {
		t.Errorf("Counterexample = %+v, want slice=out index=11", v1.Counterexample)
	}
	if math.Abs(v1.Counterexample.Expected-float64(want[11])) > 1e-6 ||
		math.Abs(v1.Counterexample.Actual-float64(want[11]+1.0)) > 1e-6 {
		t.Errorf("Counterexample values = (%g, %g), want (%g, %g)",
			v1.Counterexample.Expected, v1.Counterexample.Actual, want[11], want[11]+1.0)
	}
	assertUnmeasuredTiming(t, v1.Unmeasured)

	// Iteration 2: fixed CUDA kernel passes and emits a complete txtar bundle.
	iter2, err := sess.Submit(context.Background(), cudakorrect.Candidate{
		Label:  "fixed-v2",
		Source: fixedCU,
	})
	if err != nil {
		t.Fatalf("Submit fixed: %v", err)
	}
	v2 := iter2.Verdict
	if !v2.Pass || v2.Stage != cudakorrect.StageHostEmu || v2.Outcome != hotswap.OutcomeOK {
		t.Fatalf("fixed kernel failed: %+v", v2)
	}
	if len(v2.Slices) != 1 || !v2.Slices[0].Passed || v2.Slices[0].ExactCount != 32 || v2.Slices[0].FirstMismatchIndex != -1 {
		t.Fatalf("unexpected passing slice result: %+v", v2.Slices)
	}
	if v2.Counterexample != nil {
		t.Errorf("passing verdict should not carry counterexample: %+v", v2.Counterexample)
	}
	assertUnmeasuredTiming(t, v2.Unmeasured)

	archive, err := sess.FormatBundle(iter2.Record.Iteration)
	if err != nil {
		t.Fatalf("FormatBundle: %v", err)
	}
	if !strings.Contains(string(archive), "# timing:       unmeasured (correctness-only harness)") {
		t.Errorf("txtar header missing unmeasured timing note:\n%s", string(archive[:min(len(archive), 500)]))
	}

	files := parseTxtar(t, archive)
	required := []string{
		"manifest.json",
		"host/saxpy_launch.go",
		"kernel/includes/common.cuh",
		"kernel/saxpy.baseline.cu",
		"kernel/saxpy.candidate.cu",
		"kernel/saxpy.diff",
		"diagnostics/static.json",
		"correctness/oracle_report.json",
		"correctness/iterations.jsonl",
	}
	for _, name := range required {
		if _, ok := files[name]; !ok {
			t.Errorf("txtar bundle missing required file %q", name)
		}
	}

	// Verify manifest.json digests match every file in the archive.
	var manifest cudakorrect.Manifest
	if err := json.Unmarshal(files["manifest.json"], &manifest); err != nil {
		t.Fatalf("unmarshal manifest.json: %v", err)
	}
	if manifest.Schema != cudakorrect.BundleSchema || !manifest.Pass || manifest.Iteration != 2 {
		t.Fatalf("unexpected manifest: %+v", manifest)
	}
	assertUnmeasuredTiming(t, manifest.Unmeasured)
	if len(manifest.Files) != len(files)-1 {
		t.Fatalf("manifest lists %d files, archive has %d non-manifest files", len(manifest.Files), len(files)-1)
	}
	for _, mf := range manifest.Files {
		raw, ok := files[mf.Name]
		if !ok {
			t.Errorf("manifest references missing file %q", mf.Name)
			continue
		}
		if len(raw) != mf.Bytes {
			t.Errorf("file %q bytes = %d, manifest says %d", mf.Name, len(raw), mf.Bytes)
		}
		if gotSHA := cudakorrect.SHA256Hex(raw); gotSHA != mf.SHA256 {
			t.Errorf("file %q sha256 = %s, manifest says %s", mf.Name, gotSHA, mf.SHA256)
		}
	}

	// Verify oracle_report.json decodes cleanly.
	var report cudakorrect.Verdict
	if err := json.Unmarshal(files["correctness/oracle_report.json"], &report); err != nil {
		t.Fatalf("unmarshal oracle_report.json: %v", err)
	}
	if !report.Pass || report.FixtureSHA256 != spec.FixtureDigest() {
		t.Fatalf("oracle_report.json mismatch: %+v", report)
	}

	// Verify iterations.jsonl has 2 lines: iteration 1 failed, iteration 2 passed.
	jsonlLines := strings.Split(strings.TrimSpace(string(files["correctness/iterations.jsonl"])), "\n")
	if len(jsonlLines) != 2 {
		t.Fatalf("iterations.jsonl has %d lines, want 2:\n%s", len(jsonlLines), files["correctness/iterations.jsonl"])
	}
	var rec1, rec2 cudakorrect.IterationRecord
	if err := json.Unmarshal([]byte(jsonlLines[0]), &rec1); err != nil {
		t.Fatalf("unmarshal iteration 1: %v", err)
	}
	if err := json.Unmarshal([]byte(jsonlLines[1]), &rec2); err != nil {
		t.Fatalf("unmarshal iteration 2: %v", err)
	}
	if rec1.Iteration != 1 || rec1.Pass || rec1.Outcome != hotswap.OutcomeWrongAnswer || rec1.Verdict.Counterexample == nil {
		t.Errorf("unexpected iteration 1 record: %+v", rec1)
	}
	if rec2.Iteration != 2 || !rec2.Pass || rec2.Outcome != hotswap.OutcomeOK {
		t.Errorf("unexpected iteration 2 record: %+v", rec2)
	}

	// Verify diff shows the edit from baseline to fixed.
	diffText := string(files["kernel/saxpy.diff"])
	if !strings.Contains(diffText, "-        out[i] = 2.0f * x[i] + y[i];") ||
		!strings.Contains(diffText, "+        out[i] = fmaf(2.0f, x[i], y[i]);") {
		t.Errorf("unexpected kernel/saxpy.diff:\n%s", diffText)
	}
}

// TestHostEmuPoisonPrefillCatchesUnwrittenElement proves that output buffers are
// prefilled with NaN before launch: a kernel that forgets to write the final
// element fails with NonFinite=1 and serializes cleanly to JSON.
func TestHostEmuPoisonPrefillCatchesUnwrittenElement(t *testing.T) {
	requireHostEmuCompiler(t)

	const offByOneCU = `__global__ void fill_zeros(float* out) {
    int i = threadIdx.x;
    if (i < 15) { // bug: skips element 15!
        out[i] = 0.0f;
    }
}
`
	wantZeros := make([]float32, 16)
	spec := &cudakorrect.HostEmuSpec{
		Launch: "eg_emu_launch(dim3(1), dim3(16), 0, fill_zeros, out)",
		Outputs: []cudakorrect.HostEmuOutput{
			{
				Name:      "out",
				WantF32:   wantZeros,
				Tolerance: cudakorrect.SliceTolerance{MaxAbs: 1e-6},
			},
		},
	}

	sess, err := cudakorrect.NewSession(cudakorrect.SessionConfig{
		RunID:          "poison-control",
		KernelName:     "fill_zeros",
		BaselineSource: offByOneCU,
		Runner:         &cudakorrect.Runner{HostEmu: spec},
	})
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}

	iter, err := sess.Submit(context.Background(), cudakorrect.Candidate{Source: offByOneCU})
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	v := iter.Verdict
	if v.Pass || v.Outcome != hotswap.OutcomeWrongAnswer {
		t.Fatalf("expected poison prefill to reject unwritten zero element, got %+v", v)
	}
	sr := v.Slices[0]
	if sr.NonFinite != 1 || sr.FirstMismatchIndex != 15 || !math.IsNaN(sr.ActualSample) {
		t.Fatalf("expected NaN poison at index 15, got %+v", sr)
	}
	if v.Counterexample == nil || v.Counterexample.Index != 15 || !math.IsNaN(v.Counterexample.Actual) {
		t.Fatalf("expected NaN counterexample at index 15, got %+v", v.Counterexample)
	}
	// Bundle must serialize cleanly even though Verdict and Counterexample contain NaN.
	bundleBytes, err := sess.FormatBundle(0)
	if err != nil {
		t.Fatalf("FormatBundle with NaN counterexample failed: %v", err)
	}
	if !strings.Contains(string(bundleBytes), `"NaN"`) {
		t.Errorf("expected explicit \"NaN\" encoding in bundle JSON")
	}
}

func TestHostEmuCompileErrorAndRoutes(t *testing.T) {
	requireHostEmuCompiler(t)

	spec := cudakorrect.HostEmuSpec{
		Launch: "eg_emu_launch(dim3(1), dim3(4), 0, topk_routes, routes)",
		Outputs: []cudakorrect.HostEmuOutput{
			{
				Name:      "routes",
				WantRoute: []int32{7, 2, 5, 1},
			},
		},
	}

	t.Run("compile error classified", func(t *testing.T) {
		v, err := cudakorrect.RunHostEmu(context.Background(), spec, cudakorrect.Candidate{
			Source: "__global__ void topk_routes(int32_t* routes) { syntax error here ",
		})
		if err != nil {
			t.Fatalf("RunHostEmu unexpected harness err: %v", err)
		}
		if v.Pass || v.Outcome != hotswap.OutcomeCompileError {
			t.Fatalf("got %+v, want compile_error", v)
		}
	})

	t.Run("device fault classified", func(t *testing.T) {
		v, err := cudakorrect.RunHostEmu(context.Background(), spec, cudakorrect.Candidate{
			Source: "__global__ void topk_routes(int32_t* routes) { std::abort(); }",
		})
		if err != nil {
			t.Fatalf("RunHostEmu unexpected harness err: %v", err)
		}
		if v.Pass || v.Outcome != hotswap.OutcomeDeviceFault {
			t.Fatalf("got %+v, want device_fault", v)
		}
	})

	t.Run("permuted route set passes; wrong route rejected", func(t *testing.T) {
		const goodRoutes = `__global__ void topk_routes(int32_t* routes) {
    const int32_t ids[4] = {1, 5, 2, 7};
    routes[threadIdx.x] = ids[threadIdx.x];
}
`
		v, err := cudakorrect.RunHostEmu(context.Background(), spec, cudakorrect.Candidate{Source: goodRoutes})
		if err != nil {
			t.Fatalf("RunHostEmu goodRoutes: %v", err)
		}
		if !v.Pass || len(v.Routes) != 1 || !v.Routes[0].Passed {
			t.Fatalf("permuted route set should pass: %+v", v)
		}

		const badRoutes = `__global__ void topk_routes(int32_t* routes) {
    const int32_t ids[4] = {1, 5, 2, 9};
    routes[threadIdx.x] = ids[threadIdx.x];
}
`
		v2, err := cudakorrect.RunHostEmu(context.Background(), spec, cudakorrect.Candidate{Source: badRoutes})
		if err != nil {
			t.Fatalf("RunHostEmu badRoutes: %v", err)
		}
		if v2.Pass || v2.Outcome != hotswap.OutcomeWrongAnswer || v2.Counterexample == nil {
			t.Fatalf("bad route set should fail with counterexample: %+v", v2)
		}
	})
}
