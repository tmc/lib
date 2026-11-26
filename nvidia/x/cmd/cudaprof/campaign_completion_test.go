package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestCampaignCompletionDeviceBeforeCaptureAndRequiredIsolation(t *testing.T) {
	dir := t.TempDir()
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	r := completionFixture()
	job := campaignJob{
		Command: []string{executable}, Capture: filepath.Join(dir, "attempt.pprof"),
		Stdout: filepath.Join(dir, "stdout"), Stderr: filepath.Join(dir, "stderr"), CollectorLog: filepath.Join(dir, "collector.log"),
		SystemInfo: r.SystemInfo,
		Flags: []string{"--inject", executable, "--stamp-device", "--observe-isolation", "--require-isolation",
			"--witness-device-completion", "--api-records=all"},
	}
	err = runCampaignJobWithCapture(t.Context(), job, func(_ context.Context, opts captureOptions) (captureResult, error) {
		if opts.deviceStamp != job.SystemInfo || !opts.WitnessCompletion {
			t.Fatalf("witness entered without job hardware identity or was disabled: %+v", opts.deviceStamp)
		}
		r.SystemInfo = opts.deviceStamp
		witness, err := captureCompletionWitness(&r)
		if err != nil {
			t.Fatal(err)
		}
		r.CompletionWitness = witness
		return r, nil // No qualifying isolation observer receipt.
	})
	if err == nil || !strings.Contains(err.Error(), "gpu isolation: unchecked") {
		t.Fatalf("attempt without clear isolation returned %v", err)
	}
	cap, _, err := readAlignmentCapture(job.Capture, cudaprof.Limits{})
	if err != nil || cap.SystemInfo.UUID != r.SystemInfo.UUID {
		t.Fatalf("rejected attempt did not retain capture and device: %+v %v", cap, err)
	}
	opts := &campaignOptions{requireIsolation: [2]bool{true, true}}
	if _, err := opts.measureCapture(job.Capture, 0); err == nil || !strings.Contains(err.Error(), "gpu isolation: unchecked") {
		t.Fatalf("required isolation admitted the rejected attempt during remeasurement: %v", err)
	}
}
