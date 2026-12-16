package main

import (
	"context"
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

func TestParseCaptureArgsPresetParity(t *testing.T) {
	o, err := parseCaptureArgs([]string{"--no-inject", "--preset=parity", "--", "/bin/true"})
	if err != nil {
		t.Fatalf("parseCaptureArgs(--preset=parity): %v", err)
	}
	if o.Preset != "parity" {
		t.Fatalf("Preset = %q, want parity", o.Preset)
	}
	if !o.Trace || !o.APIActivity || !o.GEMMs || o.Markers != "on" || !o.UnifiedMemory ||
		!o.MemoryTimeline || !o.GraphLifecycle || !o.CaptureActiveModules || !o.StampDevice || !o.ObserveIsolation {
		t.Fatalf("preset=parity did not enable expected flags: %+v", o)
	}
	if o.HostSampleHz != parityPresetHostSampleHz || !o.hostSampleSet {
		t.Fatalf("HostSampleHz = (%d, set=%v), want (%d, true)", o.HostSampleHz, o.hostSampleSet, parityPresetHostSampleHz)
	}
}

func TestParseCaptureArgsPresetParityOverrides(t *testing.T) {
	o, err := parseCaptureArgs([]string{
		"--no-inject",
		"--preset", "parity",
		"--gemms=false",
		"--host-sample-hz=0",
		"--unified-memory=false",
		"--isolation-receipt=/tmp/receipt.json",
		"--", "/bin/true",
	})
	if err != nil {
		t.Fatalf("parseCaptureArgs with overrides: %v", err)
	}
	if o.GEMMs {
		t.Fatal("expected explicit --gemms=false to override preset=parity")
	}
	if o.HostSampleHz != 0 {
		t.Fatalf("HostSampleHz = %d, want 0", o.HostSampleHz)
	}
	if o.UnifiedMemory {
		t.Fatal("expected explicit --unified-memory=false to override preset=parity")
	}
	if o.ObserveIsolation || o.IsolationReceipt != "/tmp/receipt.json" {
		t.Fatalf("expected --isolation-receipt to clear preset ObserveIsolation, got observe=%v receipt=%q", o.ObserveIsolation, o.IsolationReceipt)
	}
}

func TestParseCaptureArgsPresetUnknown(t *testing.T) {
	_, err := parseCaptureArgs([]string{"--no-inject", "--preset=bogus", "--", "/bin/true"})
	if err == nil || !strings.Contains(err.Error(), "unknown capture preset") {
		t.Fatalf("expected unknown capture preset error, got %v", err)
	}
}

type fakeHostMemSampler struct {
	pid      int
	interval time.Duration
	started  int
	stopped  int
	mem      diff.MemoryInput
}

func (f *fakeHostMemSampler) Start() { f.started++ }

func (f *fakeHostMemSampler) Stop() diff.MemoryInput {
	f.stopped++
	return f.mem
}

func TestCapturePresetParityHostMemRoundTrip(t *testing.T) {
	truePath, err := exec.LookPath("true")
	if err != nil {
		t.Fatalf("LookPath(true): %v", err)
	}
	o, err := parseCaptureArgs([]string{"--no-inject", "--preset=parity", "--", truePath})
	if err != nil {
		t.Fatalf("parseCaptureArgs: %v", err)
	}
	// Disable NVML isolation observer in host-only test.
	o.ObserveIsolation = false
	o.StampDevice = false

	fake := &fakeHostMemSampler{
		mem: diff.MemoryInput{
			MinMemAvailStatus: diff.StatusMeasured,
			MinMemAvailGiB:    7.50,
			RssFileStatus:     diff.StatusMeasured,
			RssFileDeltaGiB:   0.42,
			MajFltStatus:      diff.StatusMeasured,
			MajFlt:            3,
		},
	}
	o.newMemSampler = func(pid int, interval time.Duration) hostMemSampler {
		fake.pid = pid
		fake.interval = interval
		return fake
	}

	result, err := runCapture(context.Background(), o)
	if err != nil {
		t.Fatalf("runCapture: %v", err)
	}
	if result.ScratchDir != "" {
		defer os.RemoveAll(result.ScratchDir)
	}
	if fake.started != 1 || fake.stopped != 1 {
		t.Fatalf("MemSampler lifecycle = (started=%d, stopped=%d), want (1, 1)", fake.started, fake.stopped)
	}
	if fake.pid <= 0 || fake.pid != result.TargetPID {
		t.Fatalf("MemSampler pid = %d, want TargetPID %d", fake.pid, result.TargetPID)
	}
	wantInterval := time.Second / time.Duration(parityPresetHostSampleHz)
	if fake.interval != wantInterval {
		t.Fatalf("MemSampler interval = %v, want %v", fake.interval, wantInterval)
	}

	result.SystemInfo = &cudaprof.SystemInfo{
		GPUName:   "NVIDIA GB10",
		SMArch:    "sm_121a",
		GitCommit: "deadbeef",
	}
	candPath := filepath.Join(t.TempDir(), "parity-cand.pprof")
	if _, err := writeCapture(candPath, result, captureArtifactBudget{}); err != nil {
		t.Fatalf("writeCapture: %v", err)
	}

	f, err := os.Open(candPath)
	if err != nil {
		t.Fatalf("open %s: %v", candPath, err)
	}
	defer f.Close()
	capOut, err := cudaprof.Read(f)
	if err != nil {
		t.Fatalf("cudaprof.Read: %v", err)
	}
	gotObs := make(map[string]cudaprof.Observation, len(capOut.Observations))
	for _, obs := range capOut.Observations {
		gotObs[obs.DescriptorID] = obs
	}
	for _, id := range []string{"host.min_mem_avail_gib", "host.rss_file_delta_gib", "host.maj_flt"} {
		obs, ok := gotObs[id]
		if !ok {
			t.Fatalf("missing observation %q in written capture", id)
		}
		if obs.Availability != "collected" {
			t.Fatalf("observation %q availability = %q, want collected", id, obs.Availability)
		}
	}

	sha, err := parity.SHA256File(candPath)
	if err != nil {
		t.Fatalf("SHA256File: %v", err)
	}
	snap := parity.SnapshotFromCapture(capOut, parity.SnapshotOptions{
		CaptureSHA256: sha,
		BinarySHA256:  "bin-sha",
		PromptSHA256:  "prompt-sha",
		ParityReceipt: &parity.Receipt{
			ParityInput: diff.ParityInput{
				Status:        diff.StatusMeasured,
				Passed:        true,
				CaptureSHA256: sha,
				BinarySHA256:  "bin-sha",
				PromptSHA256:  "prompt-sha",
				TokenAgree:    128,
				TokenTotal:    128,
				FirstDiffPos:  -1,
			},
		},
	})
	if snap.Memory.MinMemAvailStatus != diff.StatusMeasured || math.Abs(snap.Memory.MinMemAvailGiB-7.50) > 1e-6 {
		t.Fatalf("MinMemAvail = (%s, %v), want (measured, 7.50)", snap.Memory.MinMemAvailStatus, snap.Memory.MinMemAvailGiB)
	}
	if snap.Memory.RssFileStatus != diff.StatusMeasured || math.Abs(snap.Memory.RssFileDeltaGiB-0.42) > 1e-6 {
		t.Fatalf("RssFileDelta = (%s, %v), want (measured, 0.42)", snap.Memory.RssFileStatus, snap.Memory.RssFileDeltaGiB)
	}
	if snap.Memory.MajFltStatus != diff.StatusMeasured || snap.Memory.MajFlt != 3 {
		t.Fatalf("MajFlt = (%s, %d), want (measured, 3)", snap.Memory.MajFltStatus, snap.Memory.MajFlt)
	}
	d := diff.Compare(nil, nil, snap)
	if d.ExitCode != diff.ExitBlocked || d.BlockedBy != "mem_floor" {
		t.Fatalf("expected mem_floor breach (7.50 < 8.0), got exit=%d blocked_by=%q", d.ExitCode, d.BlockedBy)
	}
	agent := parity.RenderAgent(d, parity.RenderOptions{})
	if !strings.Contains(agent, "7.50GiB") || !strings.Contains(agent, "FIX BLOCKER=mem_floor") {
		t.Fatalf("unexpected RenderAgent output:\n%s", agent)
	}
	if strings.Contains(agent, "UNMEASURED (BLIND_SPOT): memory.") {
		t.Fatalf("collected memory signals must not be reported as unmeasured:\n%s", agent)
	}
}

func TestAdviseAgentWithKerneltimeFixtures(t *testing.T) {
	dir := t.TempDir()
	paths := make(map[string]string, 2)
	for _, side := range []string{"base", "target"} {
		p := filepath.Join(dir, side+".pprof")
		paths[side] = p
		cap := readTextCapture(t, filepath.Join("testdata", "kerneltime", side+".capture"))
		f, err := os.Create(p)
		if err != nil {
			t.Fatalf("create %s: %v", p, err)
		}
		if err := cudaprof.Write(f, cap); err != nil {
			f.Close()
			t.Fatalf("write %s: %v", p, err)
		}
		if err := f.Close(); err != nil {
			t.Fatalf("close %s: %v", p, err)
		}
	}
	targetSHA, err := parity.SHA256File(paths["target"])
	if err != nil {
		t.Fatalf("SHA256File: %v", err)
	}
	receiptPath := filepath.Join(dir, "receipt.json")
	writeTestParityReceipt(t, receiptPath, parity.Receipt{
		ParityInput: diff.ParityInput{
			Status:        diff.StatusMeasured,
			Passed:        true,
			CaptureSHA256: targetSHA,
			BinarySHA256:  "kerneltime-bin",
			PromptSHA256:  "kerneltime-prompt",
			TokenAgree:    64,
			TokenTotal:    64,
			FirstDiffPos:  -1,
		},
	})

	var runErr error
	out := captureStdout(t, func() error {
		runErr = runAdviseCommand([]string{"--format=agent", "-base", paths["base"], "--parity-receipt", receiptPath, paths["target"]})
		return nil
	})
	if runErr != nil {
		var exitErr *exitCodeError
		if !errors.As(runErr, &exitErr) {
			t.Fatalf("advise --format=agent on kerneltime fixtures returned unexpected error: %v\nout:\n%s", runErr, out)
		}
	}
	if !strings.Contains(out, "CUDAPROF AGENT DIFF | mode=2way |") {
		t.Fatalf("expected 2-way agent diff header:\n%s", out)
	}
	if lines := strings.Split(strings.TrimSpace(out), "\n"); len(lines) > parity.MaxAgentLines {
		t.Fatalf("agent output exceeded %d lines: got %d", parity.MaxAgentLines, len(lines))
	}
	if !strings.Contains(out, "GATES:") || !strings.Contains(out, "ACTION") || !strings.Contains(out, "MEMORY:") {
		t.Fatalf("expected GATES, ACTION, and MEMORY sections in agent output:\n%s", out)
	}
	// Verify kerneltime fixture kernels are surfaced in the diff.
	if !strings.Contains(out, "saxpy") && !strings.Contains(out, "gemv") && !strings.Contains(out, "reduce_sum") {
		t.Fatalf("expected kerneltime fixture kernels in agent diff output:\n%s", out)
	}
}
