package emuconf

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

const nativeGateEnv = "CUDA_EMUCONF_NATIVE"

func checkNativeGate(getenv func(string) string) (bool, string) {
	if getenv(nativeGateEnv) != "1" {
		return false, "native qualification pending: set CUDA_EMUCONF_NATIVE=1 under gpu-lock to measure on GB10"
	}
	return true, ""
}

// TestNativeGateClosedControl verifies the native gate stays closed when
// CUDA_EMUCONF_NATIVE is unset and opens only when explicitly set to "1".
func TestNativeGateClosedControl(t *testing.T) {
	ok, reason := checkNativeGate(func(string) string { return "" })
	if ok {
		t.Fatalf("closed gate unexpectedly opened")
	}
	if !strings.HasPrefix(reason, "native qualification pending") {
		t.Fatalf("skip reason = %q, want prefix %q", reason, "native qualification pending")
	}
	ok, _ = checkNativeGate(func(k string) string {
		if k == nativeGateEnv {
			return "1"
		}
		return ""
	})
	if !ok {
		t.Fatalf("gate failed to open when %s=1", nativeGateEnv)
	}
}

func requireNativeGB10(t *testing.T) (nvccPath, nvccVer, lockHolder, appsBefore string) {
	t.Helper()
	if ok, reason := checkNativeGate(os.Getenv); !ok {
		t.Skip(reason)
	}
	h, err := lock.Ensure(t.Context(), lock.WithLabel(t.Name()))
	if err != nil {
		t.Fatalf("native qualification acquire gpu-lock: %v", err)
	}
	t.Cleanup(func() {
		if err := h.Close(); err != nil {
			t.Errorf("release gpu-lock: %v", err)
		}
	})
	lockHolder = strings.TrimSpace(h.Dir())
	t.Logf("gpu-lock: %s", lockHolder)

	nvcc, ver := cudatest.NVCC(t)
	cudatest.SkipUnlessTarget(t, nvcc, "sm_121a")
	nvccPath = nvcc
	nvccVer = ver.String()

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	appsBefore = QueryNvidiaSMIApps(ctx)
	t.Logf("nvidia-smi compute-apps BEFORE: %s", appsBefore)
	t.Cleanup(func() {
		c2, cancel2 := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel2()
		t.Logf("nvidia-smi compute-apps AFTER: %s", QueryNvidiaSMIApps(c2))
	})
	return nvccPath, nvccVer, lockHolder, appsBefore
}

func writeTableOutputs(t *testing.T, prefix string, tbl *Table) {
	t.Helper()
	if err := tbl.Validate(); err != nil {
		t.Fatalf("table %s Validate failed: %v", prefix, err)
	}
	jBytes, err := tbl.CanonicalJSON()
	if err != nil {
		t.Fatalf("table %s CanonicalJSON: %v", prefix, err)
	}
	sum, err := tbl.SHA256()
	if err != nil {
		t.Fatalf("table %s SHA256: %v", prefix, err)
	}
	md := tbl.RenderMarkdown()
	t.Logf("table %s validated: rows=%d sha256=%s", prefix, len(tbl.Rows), sum)
	if outDir := os.Getenv("EMUCONF_OUT_DIR"); outDir != "" {
		if err := os.MkdirAll(outDir, 0o755); err != nil {
			t.Fatalf("mkdir %s: %v", outDir, err)
		}
		if err := os.WriteFile(filepath.Join(outDir, prefix+".json"), jBytes, 0o644); err != nil {
			t.Fatalf("write json: %v", err)
		}
		if err := os.WriteFile(filepath.Join(outDir, prefix+".md"), []byte(md), 0o644); err != nil {
			t.Fatalf("write md: %v", err)
		}
		t.Logf("wrote %s/{%s.json,%s.md}", outDir, prefix, prefix)
	}
}

// TestNativeFamily1GB10 runs Family 1 (per-instruction semantics) on GB10 under
// three nvcc flag profiles (default, strict-IEEE, --use_fast_math), compares
// cudahostemu-threads, cudahostemu-fibers, and detsched, runs every Family 1
// plant, and emits a validated emuconf/v1 table.
func TestNativeFamily1GB10(t *testing.T) {
	nvcc, nvccVer, lockHolder, appsBefore := requireNativeGB10(t)
	ctx, cancel := context.WithTimeout(context.Background(), 180*time.Second)
	defer cancel()

	corpus := BuildFamily1Corpus(0x20261120)
	detPath, hasDet := DetschedPath()
	dir := t.TempDir()

	// Run host emulators.
	binT, err := CompileFamily1Host(ctx, filepath.Join(dir, "threads"), RuntimeHostemuThreads, detPath, nil)
	if err != nil {
		t.Fatalf("compile threads: %v", err)
	}
	outT, err := RunFamily1Binary(ctx, binT, corpus)
	if err != nil {
		t.Fatalf("run threads: %v", err)
	}
	binF, err := CompileFamily1Host(ctx, filepath.Join(dir, "fibers"), RuntimeHostemuFibers, detPath, nil)
	if err != nil {
		t.Fatalf("compile fibers: %v", err)
	}
	outF, err := RunFamily1Binary(ctx, binF, corpus)
	if err != nil {
		t.Fatalf("run fibers: %v", err)
	}
	var outD *Family1Output
	if hasDet {
		binD, err := CompileFamily1Host(ctx, filepath.Join(dir, "detsched"), RuntimeDetsched, detPath, nil)
		if err != nil {
			t.Fatalf("compile detsched: %v", err)
		}
		outD, err = RunFamily1Binary(ctx, binD, corpus)
		if err != nil {
			t.Fatalf("run detsched: %v", err)
		}
	}

	// Run Family 1 plants against host baselines.
	kills, err := RunFamily1Plants(ctx, filepath.Join(dir, "plants"), detPath, corpus, outT, outF, outD)
	if err != nil {
		t.Fatalf("RunFamily1Plants: %v", err)
	}

	// Run GB10 across three compile-flag profiles.
	profiles := []struct {
		name  string
		label string
		flags []string
	}{
		{"default", "sm_121a default", nil},
		{"strict", "sm_121a --fmad=false --prec-div=true --prec-sqrt=true", []string{"--fmad=false", "--prec-div=true", "--prec-sqrt=true"}},
		{"fastmath", "sm_121a --use_fast_math", []string{"--use_fast_math"}},
	}

	var allRows []Row
	for _, prof := range profiles {
		gpuOut, err := RunFamily1GB10(ctx, nvcc, filepath.Join(dir, "gpu_"+prof.name), prof.flags, corpus)
		if err != nil {
			t.Fatalf("RunFamily1GB10(%s): %v", prof.name, err)
		}
		rT := CompareFamily1(gpuOut, outT, corpus, RuntimeHostemuThreads, prof.label, LabelMeasured)
		rF := CompareFamily1(gpuOut, outF, corpus, RuntimeHostemuFibers, prof.label, LabelMeasured)
		allRows = append(allRows, rT...)
		allRows = append(allRows, rF...)
		if outD != nil {
			rD := CompareFamily1(gpuOut, outD, corpus, RuntimeDetsched, prof.label, LabelMeasured)
			allRows = append(allRows, rD...)
		}
	}

	// Add verified compile-time undeclared gap probes.
	gapRows, err := ProbeUndeclaredGaps(ctx, filepath.Join(dir, "gaps"), detPath)
	if err != nil {
		t.Fatalf("ProbeUndeclaredGaps: %v", err)
	}
	allRows = append(allRows, gapRows...)

	// Reference tcgen05-truth without duplicating MMA/UMMA/tcgen05 sweeps, and cite CLC gap.
	libCommit := CaptureGitHead(ctx)
	allRows = append(allRows, ReferenceRows(libCommit)[0])

	headers := CaptureHeaderHashes(detPath)
	AttachDetectionPower(allRows, kills)
	StampHeaderHashes(allRows, headers)

	tbl := &Table{
		Version: TableVersion,
		Provenance: Provenance{
			LibCommit:   libCommit,
			GeneratedAt: time.Now().UTC().Format(time.RFC3339),
			Headers:     headers,
			CorpusSHA:   map[string]string{"family1": corpus.SHA256()},
			GPU:         CaptureGPUProvenance(ctx, nvcc, nvccVer, appsBefore, lockHolder),
			Host:        CaptureHostProvenance(ctx),
		},
		Rows: allRows,
	}
	for _, r := range tbl.Rows {
		t.Logf("%-18s %-20s %-46s %-26s dp=%-6s %s", r.RowID, r.Runtime, r.GPUCompileFlags, r.Verdict, r.DetectionPower.Status, r.Notes)
	}
	writeTableOutputs(t, "family1_v1", tbl)
}

// TestNativeFamily2GB10 runs all 25 Family 2 memory-model litmus tests on GB10
// and compares cudahostemu-threads, cudahostemu-fibers, cudahostemu-hazard,
// and detsched bidirectionally (GPU ⊆ Emu and Emu ⊆ GPU) plus plants.
func TestNativeFamily2GB10(t *testing.T) {
	nvcc, nvccVer, lockHolder, appsBefore := requireNativeGB10(t)
	ctx, cancel := context.WithTimeout(context.Background(), 180*time.Second)
	defer cancel()

	detPath, hasDet := DetschedPath()
	dir := t.TempDir()
	const hostTrials = 256
	const gpuItersPerPair = 4096

	gpuRes, err := RunFamily2GB10(ctx, nvcc, filepath.Join(dir, "gpu"), gpuItersPerPair)
	if err != nil {
		t.Fatalf("RunFamily2GB10: %v", err)
	}
	emuT, err := RunFamily2Host(ctx, filepath.Join(dir, "threads"), RuntimeHostemuThreads, detPath, hostTrials, nil)
	if err != nil {
		t.Fatalf("RunFamily2Host(threads): %v", err)
	}
	emuF, err := RunFamily2Host(ctx, filepath.Join(dir, "fibers"), RuntimeHostemuFibers, detPath, hostTrials, nil)
	if err != nil {
		t.Fatalf("RunFamily2Host(fibers): %v", err)
	}
	emuH, err := RunFamily2Hazard(ctx)
	if err != nil {
		t.Fatalf("RunFamily2Hazard: %v", err)
	}
	var emuD map[string]LitmusRunResult
	if hasDet {
		emuD, err = RunFamily2Host(ctx, filepath.Join(dir, "detsched"), RuntimeDetsched, detPath, hostTrials, nil)
		if err != nil {
			t.Fatalf("RunFamily2Host(detsched): %v", err)
		}
	}

	kills, err := RunFamily2Plants(ctx, filepath.Join(dir, "plants"), detPath, hostTrials, emuT, emuF, emuH, emuD)
	if err != nil {
		t.Fatalf("RunFamily2Plants: %v", err)
	}

	const gpuFlagLabel = "sm_121a inline-PTX cooperative"
	var allRows []Row
	allRows = append(allRows, CompareFamily2(gpuRes, emuT, RuntimeHostemuThreads, gpuFlagLabel, LabelMeasured)...)
	allRows = append(allRows, CompareFamily2(gpuRes, emuF, RuntimeHostemuFibers, gpuFlagLabel, LabelMeasured)...)
	allRows = append(allRows, CompareFamily2(gpuRes, emuH, RuntimeHostemuHazard, gpuFlagLabel, LabelMeasured)...)
	if emuD != nil {
		allRows = append(allRows, CompareFamily2(gpuRes, emuD, RuntimeDetsched, gpuFlagLabel, LabelMeasured)...)
	}
	libCommit := CaptureGitHead(ctx)
	allRows = append(allRows, ReferenceRows(libCommit)[1]) // F2-CLC-GRID-GAP
	headers := CaptureHeaderHashes(detPath)
	AttachDetectionPower(allRows, kills)
	StampHeaderHashes(allRows, headers)

	tbl := &Table{
		Version: TableVersion,
		Provenance: Provenance{
			LibCommit:   libCommit,
			GeneratedAt: time.Now().UTC().Format(time.RFC3339),
			Headers:     headers,
			GPU:         CaptureGPUProvenance(ctx, nvcc, nvccVer, appsBefore, lockHolder),
			Host:        CaptureHostProvenance(ctx),
		},
		Rows: allRows,
	}
	for _, r := range tbl.Rows {
		var gpuH, emuH map[string]int64
		if r.Containment != nil {
			gpuH = r.Containment.GPUHistogram
			emuH = r.Containment.EmuHistogram
		}
		t.Logf("%-4s %-20s %-22s dp=%-6s gpu=%v emu=%v %s", r.RowID, r.Runtime, r.Verdict, r.DetectionPower.Status, gpuH, emuH, r.Notes)
	}
	writeTableOutputs(t, "family2_v1", tbl)
}

// TestNativeFamily3GB10 runs all 8 Family 3 whole-kernel fixtures on GB10 under
// default and --use_fast_math flags, compares host runtimes, runs Family 3
// plants, and emits a validated emuconf/v1 table.
func TestNativeFamily3GB10(t *testing.T) {
	nvcc, nvccVer, lockHolder, appsBefore := requireNativeGB10(t)
	ctx, cancel := context.WithTimeout(context.Background(), 180*time.Second)
	defer cancel()

	suite := BuildFamily3Suite(0x20261120)
	detPath, hasDet := DetschedPath()
	dir := t.TempDir()

	outT, err := RunFamily3Host(ctx, filepath.Join(dir, "threads"), RuntimeHostemuThreads, detPath, suite, nil)
	if err != nil {
		t.Fatalf("RunFamily3Host(threads): %v", err)
	}
	outF, err := RunFamily3Host(ctx, filepath.Join(dir, "fibers"), RuntimeHostemuFibers, detPath, suite, nil)
	if err != nil {
		t.Fatalf("RunFamily3Host(fibers): %v", err)
	}
	var outD *Family3Output
	if hasDet {
		outD, err = RunFamily3Host(ctx, filepath.Join(dir, "detsched"), RuntimeDetsched, detPath, suite, nil)
		if err != nil {
			t.Fatalf("RunFamily3Host(detsched): %v", err)
		}
	}

	kills, err := RunFamily3Plants(ctx, filepath.Join(dir, "plants"), detPath, suite, outT, outF, outD)
	if err != nil {
		t.Fatalf("RunFamily3Plants: %v", err)
	}

	profiles := []struct {
		name     string
		label    string
		flags    []string
		fastMath bool
	}{
		{"default", "sm_121a default", nil, false},
		{"fastmath", "sm_121a --use_fast_math", []string{"--use_fast_math"}, true},
	}

	var allRows []Row
	for _, prof := range profiles {
		gpuOut, err := RunFamily3GB10(ctx, nvcc, filepath.Join(dir, "gpu_"+prof.name), prof.flags, suite)
		if err != nil {
			t.Fatalf("RunFamily3GB10(%s): %v", prof.name, err)
		}
		allRows = append(allRows, CompareFamily3(gpuOut, outT, RuntimeHostemuThreads, prof.label, LabelMeasured, prof.fastMath)...)
		allRows = append(allRows, CompareFamily3(gpuOut, outF, RuntimeHostemuFibers, prof.label, LabelMeasured, prof.fastMath)...)
		if outD != nil {
			allRows = append(allRows, CompareFamily3(gpuOut, outD, RuntimeDetsched, prof.label, LabelMeasured, prof.fastMath)...)
		}
	}
	libCommit := CaptureGitHead(ctx)
	headers := CaptureHeaderHashes(detPath)
	AttachDetectionPower(allRows, kills)
	StampHeaderHashes(allRows, headers)

	tbl := &Table{
		Version: TableVersion,
		Provenance: Provenance{
			LibCommit:   libCommit,
			GeneratedAt: time.Now().UTC().Format(time.RFC3339),
			Headers:     headers,
			CorpusSHA:   map[string]string{"family3": suite.SHA256()},
			GPU:         CaptureGPUProvenance(ctx, nvcc, nvccVer, appsBefore, lockHolder),
			Host:        CaptureHostProvenance(ctx),
		},
		Rows: allRows,
	}
	for _, r := range tbl.Rows {
		t.Logf("%-14s %-20s %-24s %-20s dp=%-6s %s", r.RowID, r.Runtime, r.GPUCompileFlags, r.Verdict, r.DetectionPower.Status, r.Notes)
	}
	writeTableOutputs(t, "family3_v1", tbl)
}

// Unused import guard for fmt if refactored.
var _ = fmt.Sprintf
