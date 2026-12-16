package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/expguard"
)

type cliFakeHost struct {
	mu       sync.Mutex
	memGiB   float64
	freeDisk uint64
	procs    []expguard.HostProcess
}

func newCLIFakeHost(memGiB float64) *cliFakeHost {
	return &cliFakeHost{
		memGiB:   memGiB,
		freeDisk: 500 * 1024 * 1024 * 1024,
	}
}

func (h *cliFakeHost) SampleHost(_ int) (expguard.HostSample, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return expguard.HostSample{
		MemAvailStatus: diff.StatusMeasured,
		MemAvailKiB:    uint64(math.Round(h.memGiB * 1024 * 1024)),
		RSSStatus:      diff.StatusMeasured,
		RSSKiB:         64 * 1024,
		RSSFileStatus:  diff.StatusMeasured,
		RSSFileKiB:     16 * 1024,
		MajFltStatus:   diff.StatusMeasured,
		MajFlt:         0,
		NVRTCPath:      "/usr/local/cuda-13.0/lib64/libnvrtc.so.13.0",
	}, nil
}

func (h *cliFakeHost) ScanProcesses() ([]expguard.HostProcess, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]expguard.HostProcess(nil), h.procs...), nil
}

func (h *cliFakeHost) FreeDiskBytes(_ string) (uint64, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.freeDisk, nil
}

func newCLITestDeps(memGiB float64, lockHeld bool) (expguardDeps, *cliFakeHost) {
	host := newCLIFakeHost(memGiB)
	gpu := expguard.GPUProviderFunc(func(context.Context) (expguard.GPUSample, error) {
		return expguard.GPUSample{
			GPUUUID:          "GPU-CLI-TEST-0001",
			SMClockMHz:       2100,
			AppClockMHz:      2100,
			DefaultClockMHz:  1980,
			SwPowerCapNS:     0,
			SwPowerCapStatus: diff.StatusMeasured,
		}, nil
	})
	deps := expguardDeps{
		host: host,
		openGPU: func(uint32, string) (expguard.GPUProvider, error) {
			return gpu, nil
		},
		getenv: func(k string) string {
			if k == "GPU_LOCK_HELD" && lockHeld {
				return "1"
			}
			return ""
		},
	}
	return deps, host
}

func cliExitCode(err error) int {
	if err == nil {
		return 0
	}
	var exitErr *exitCodeError
	if errors.As(err, &exitErr) {
		return exitErr.Code
	}
	return 1
}

func TestExpguardInvocationDispatch(t *testing.T) {
	for _, tc := range []struct {
		args []string
		want bool
	}{
		{[]string{"abba", "quiet"}, true},
		{[]string{"repeatability", "--runs=3"}, true},
		{[]string{"help", "abba"}, true},
		{[]string{"help", "repeatability"}, true},
		{[]string{"advise", "cap.pprof"}, false},
		{[]string{"help", "advise"}, false},
		{nil, false},
	} {
		if got := isExpguardInvocation(tc.args); got != tc.want {
			t.Errorf("isExpguardInvocation(%v) = %v, want %v", tc.args, got, tc.want)
		}
	}

	var out, errBuf bytes.Buffer
	if err := runExpguardCLI([]string{"help", "abba"}, &out, &errBuf); err != nil {
		t.Fatalf("help abba: %v", err)
	}
	if !strings.Contains(out.String(), "cudaprof abba") {
		t.Fatalf("unexpected help abba output: %q", out.String())
	}
}

func TestExpguardABBAQuietAndRunCLI(t *testing.T) {
	// 1. Quiet passes when lock is held and MemAvailable >= 90 GiB.
	depsOK, _ := newCLITestDeps(96.0, true)
	var out, errBuf bytes.Buffer
	if err := runExpguardCLIWithDeps(context.Background(), []string{"abba", "quiet", "--json"}, &out, &errBuf, depsOK); err != nil {
		t.Fatalf("abba quiet healthy failed: %v", err)
	}
	var qRep expguard.AdmissionReport
	if err := json.Unmarshal(out.Bytes(), &qRep); err != nil || !qRep.Admitted {
		t.Fatalf("unexpected quiet report: rep=%+v err=%v", qRep, err)
	}

	// 2. Quiet exits 42 without creating outDir when lock is missing or RAM < 90 GiB.
	depsNoLock, _ := newCLITestDeps(96.0, false)
	noCreateDir := filepath.Join(t.TempDir(), "no-mkdir")
	out.Reset()
	err := runExpguardCLIWithDeps(context.Background(), []string{"abba", "quiet", "--out=" + noCreateDir}, &out, &errBuf, depsNoLock)
	if got := cliExitCode(err); got != expguard.ExitBusy {
		t.Fatalf("abba quiet without lock exit=%d, want %d (err=%v)", got, expguard.ExitBusy, err)
	}
	if _, statErr := os.Stat(noCreateDir); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("outDir was created on refused quiet check")
	}

	// 3. Guarded run writes guard.tsv + run-summary.json with primed tick-0 UUID.
	runDir := filepath.Join(t.TempDir(), "run-ok")
	out.Reset()
	err = runExpguardCLIWithDeps(context.Background(),
		[]string{"abba", "run", "--arm=G", "--out=" + runDir, "--floor-gib=8", "--json", "--", "sh", "-c", "true"},
		&out, &errBuf, depsOK)
	if err != nil {
		t.Fatalf("abba run healthy failed: %v", err)
	}
	var sum expguard.RunSummary
	if err := json.Unmarshal(out.Bytes(), &sum); err != nil {
		t.Fatalf("unmarshal run summary: %v", err)
	}
	if !sum.Tick0Primed || sum.InteriorGaps != 0 || sum.GPUUUID != "GPU-CLI-TEST-0001" {
		t.Fatalf("unexpected run summary: %+v", sum)
	}

	// 4. Guarded run exits 137 when MemAvailable < floor-gib.
	depsLowFloor, _ := newCLITestDeps(6.5, true)
	floorDir := filepath.Join(t.TempDir(), "run-floor")
	out.Reset()
	err = runExpguardCLIWithDeps(context.Background(),
		[]string{"abba", "run", "--arm=G", "--out=" + floorDir, "--floor-gib=8", "--", "sh", "-c", "sleep 5"},
		&out, &errBuf, depsLowFloor)
	if got := cliExitCode(err); got != expguard.ExitMemFloorKilled {
		t.Fatalf("abba run floor breach exit=%d, want %d (err=%v)", got, expguard.ExitMemFloorKilled, err)
	}
}

func TestExpguardABBAVerifySeriesAndAgentDiffCLI(t *testing.T) {
	const (
		binSHA    = "1111111111111111111111111111111111111111111111111111111111111111"
		promptSHA = "2222222222222222222222222222222222222222222222222222222222222222"
		capSHA    = "3333333333333333333333333333333333333333333333333333333333333333"
	)
	receipt := expguard.VerifyFloat64Parity([]float64{1, 2, 3}, []float64{1, 2, 3}, 128, 128, binSHA, promptSHA, capSHA)
	mkRun := func(arm string, ms float64) expguard.RunSummary {
		r := expguard.RunSummary{
			Arm:              arm,
			Status:           "ok",
			Tick0Primed:      true,
			TickCount:        4,
			GPUUUID:          "GPU-CLI-TEST-0001",
			MinMemAvailKiB:   32 * 1024 * 1024,
			SMClockMedianMHz: 2100,
			ProcessWallMS:    ms * 128,
			Memory: diff.MemoryInput{
				MinMemAvailStatus: diff.StatusMeasured,
				MinMemAvailGiB:    32.0,
				RssFileStatus:     diff.StatusMeasured,
				MajFltStatus:      diff.StatusMeasured,
			},
			Metrics: map[string]float64{"ms_per_token": ms},
		}
		if arm == "B" {
			r.BinarySHA256 = binSHA
			r.PromptSHA256 = promptSHA
			r.CaptureSHA256 = capSHA
			r.ParityReceipt = receipt
		}
		return r
	}
	input := expguard.ABBAInput{
		Config: expguard.ABBAConfig{BaseArm: "A", CandArm: "B", FloorGiB: 8.0},
		GitSHA: "6384d97b86",
		Quartets: []expguard.ABBAQuartet{{
			Index: 1,
			Runs:  [4]expguard.RunSummary{mkRun("A", 10.0), mkRun("B", 8.0), mkRun("B", 8.1), mkRun("A", 10.1)},
		}},
	}
	tmp := t.TempDir()
	inFile := filepath.Join(tmp, "series-input.json")
	b, _ := json.Marshal(input)
	if err := os.WriteFile(inFile, b, 0o644); err != nil {
		t.Fatal(err)
	}

	verifyOut := filepath.Join(tmp, "verified")
	agentOut := filepath.Join(tmp, "agent-out")
	var out, errBuf bytes.Buffer
	if err := runExpguardCLI([]string{"abba", "verify", "--in=" + inFile, "--out=" + verifyOut, "--emit-agent-dir=" + agentOut, "--json"}, &out, &errBuf); err != nil {
		t.Fatalf("abba verify valid failed: %v", err)
	}
	// Verify emitted snapshots feed directly into cudaprof agent-diff --format=agent!
	var agentRendered bytes.Buffer
	if err := runAgentDiffCommand([]string{
		"-base", filepath.Join(agentOut, "base-snapshot.json"),
		"-cand", filepath.Join(agentOut, "cand-snapshot.json"),
		"-format", "agent",
	}, &agentRendered); err != nil {
		t.Fatalf("runAgentDiffCommand on ABBA snapshots failed: %v\n%s", err, agentRendered.String())
	}
	if !strings.Contains(agentRendered.String(), "exit=0 (OK)") {
		t.Fatalf("unexpected agent-diff output:\n%s", agentRendered.String())
	}

	// Corrupt parity receipt -> abba verify MUST exit 4 (ExitBlocked).
	badInput := input
	badRun := badInput.Quartets[0].Runs[1]
	badRun.ParityReceipt = nil
	badInput.Quartets = []expguard.ABBAQuartet{{
		Index: 1,
		Runs:  [4]expguard.RunSummary{mkRun("A", 10.0), badRun, mkRun("B", 8.1), mkRun("A", 10.1)},
	}}
	badFile := filepath.Join(tmp, "bad-input.json")
	badBytes, _ := json.Marshal(badInput)
	_ = os.WriteFile(badFile, badBytes, 0o644)
	out.Reset()
	err := runExpguardCLI([]string{"abba", "verify", "--in=" + badFile}, &out, &errBuf)
	if got := cliExitCode(err); got != expguard.ExitBlocked {
		t.Fatalf("abba verify HOLD exit=%d, want %d (out=%s)", got, expguard.ExitBlocked, out.String())
	}

	// Test `cudaprof abba series` end-to-end via manifest JSON.
	depsOK, _ := newCLITestDeps(96.0, true)
	seriesDir := filepath.Join(tmp, "series-live")
	candCmd := fmt.Sprintf(`printf '{"ms_per_token":8.0}\n' > "$PWD/metrics.json"
cp "$PWD/metrics.json" "%s/$1/metrics.json" 2>/dev/null || true`, seriesDir)
	_ = candCmd
	spec := expguard.ABBASeriesSpec{
		Config:       expguard.ABBAConfig{BaseArm: "C", CandArm: "G", FloorGiB: 8.0},
		Quartets:     1,
		PromptSHA256: promptSHA,
		Base: expguard.ABBASeriesArmSpec{
			Arm:     "C",
			Command: []string{"sh", "-c", "true"},
		},
		Cand: expguard.ABBASeriesArmSpec{
			Arm:          "G",
			BinarySHA256: binSHA,
			Command:      []string{"sh", "-c", "true"},
		},
	}
	manifestFile := filepath.Join(tmp, "spec.json")
	specBytes, _ := json.Marshal(spec)
	_ = os.WriteFile(manifestFile, specBytes, 0o644)
	out.Reset()
	// Candidate produces no parity-receipt.json -> series completes runs and exits 4 (HOLD_PARITY_FAIL).
	err = runExpguardCLIWithDeps(context.Background(),
		[]string{"abba", "series", "--manifest=" + manifestFile, "--out=" + seriesDir, "--json"},
		&out, &errBuf, depsOK)
	if got := cliExitCode(err); got != expguard.ExitBlocked {
		t.Fatalf("abba series missing receipt exit=%d, want 4 (out=%s)", got, out.String())
	}
}

func TestExpguardRepeatabilityCLI(t *testing.T) {
	var out, errBuf bytes.Buffer

	// 1. Offline 3/3 clean runs -> INSUFFICIENT_N -> exit 4 (never treated as low-failure proof).
	err := runExpguardCLI([]string{
		"repeatability", "--runs=3", "--evaluate-failures=0",
		"--max-fail-rate=0.10", "--confidence=0.95", "--json",
	}, &out, &errBuf)
	if got := cliExitCode(err); got != expguard.ExitBlocked {
		t.Fatalf("repeatability 0/3 exit=%d, want 4", got)
	}
	var rep3 expguard.RepeatabilityReport
	if err := json.Unmarshal(out.Bytes(), &rep3); err != nil {
		t.Fatalf("unmarshal 0/3 report: %v", err)
	}
	if rep3.Verdict != expguard.VerdictInsufficientN || rep3.Bound.RunsNeeded != 29 {
		t.Fatalf("unexpected 0/3 report: %+v", rep3)
	}

	// 2. Offline 29/29 clean runs + Fisher comparison -> PROVEN_BOUND -> exit 0.
	out.Reset()
	err = runExpguardCLI([]string{
		"repeatability", "--runs=29", "--evaluate-failures=0",
		"--max-fail-rate=0.10", "--confidence=0.95",
		"--compare-failures=11", "--compare-runs=34", "--json",
	}, &out, &errBuf)
	if err != nil {
		t.Fatalf("repeatability 0/29 failed: %v", err)
	}
	var rep29 expguard.RepeatabilityReport
	if err := json.Unmarshal(out.Bytes(), &rep29); err != nil {
		t.Fatalf("unmarshal 0/29 report: %v", err)
	}
	if rep29.Verdict != expguard.VerdictProvenBound || rep29.FisherP == nil {
		t.Fatalf("unexpected 0/29 report: %+v", rep29)
	}

	// 3. Live fresh-process repeatability catching trial-2 divergence + automatic diff.Compare.
	depsOK, _ := newCLITestDeps(96.0, true)
	repDir := filepath.Join(t.TempDir(), "rep-live")
	script := `if [ "$EXPGUARD_TRIAL" = "2" ]; then printf "DIVERGED\n" > "$EXPGUARD_TRIAL_DIR/out.bin"; else printf "CLEAN\n" > "$EXPGUARD_TRIAL_DIR/out.bin"; fi`
	out.Reset()
	err = runExpguardCLIWithDeps(context.Background(), []string{
		"repeatability", "--runs=4", "--hash-file=out.bin", "--capture-diff",
		"-o", repDir, "--json", "--", "sh", "-c", script,
	}, &out, &errBuf, depsOK)
	if got := cliExitCode(err); got != expguard.ExitBlocked {
		t.Fatalf("repeatability diverged exit=%d, want 4 (err=%v)", got, err)
	}
	var liveRep expguard.RepeatabilityReport
	if err := json.Unmarshal(out.Bytes(), &liveRep); err != nil {
		t.Fatalf("unmarshal live repeatability report: %v", err)
	}
	if liveRep.Verdict != expguard.VerdictDiverged || liveRep.FirstDivergedTrial != 2 || liveRep.DivergenceDiff == nil {
		t.Fatalf("unexpected live divergence report: %+v", liveRep)
	}
}
