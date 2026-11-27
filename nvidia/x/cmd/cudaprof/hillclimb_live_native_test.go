package main

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"os/exec"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// TestHillclimbLiveGPU executes the closed-loop hill-climb harness against a
// live nn/serve endpoint on a GPU host (GB10 sm_121a or GB300 sm_103a).
//
// Required environment variables when enabled:
//   - HILLCLIMB_LIVE_GPU=1
//   - GPU_LOCK_HELD=1 (run under gpu-lock)
//   - HILLCLIMB_ENDPOINT=http://127.0.0.1:PORT
//   - HILLCLIMB_COHORT=sm_121a|sm_103a
//   - HILLCLIMB_KERNEL=<entry>
//   - HILLCLIMB_BASE_CUBIN=<path>
//   - HILLCLIMB_CANDIDATE_CUBIN=<path>
//   - HILLCLIMB_LAUNCH=<launch-contract.json>
//   - HILLCLIMB_EVIDENCE=<cudaprof-hillclimb-evidence-v1.json>
//
// Optional:
//   - HILLCLIMB_NAME=<registered-hotswap-name> (defaults to HILLCLIMB_KERNEL)
//   - HILLCLIMB_LABEL=<swap-label> (defaults to "hillclimb-live-gpu")
//   - HILLCLIMB_CANDIDATE_PTX=<path-to-candidate.ptx>
//   - HILLCLIMB_LEDGER=<path-to-cohort.jsonl>
func TestHillclimbLiveGPU(t *testing.T) {
	if os.Getenv("HILLCLIMB_LIVE_GPU") != "1" {
		t.Skip("set HILLCLIMB_LIVE_GPU=1 (with GPU_LOCK_HELD=1) to run live GPU hill-climb harness")
	}
	if os.Getenv("GPU_LOCK_HELD") != "1" {
		t.Fatal("HILLCLIMB_LIVE_GPU=1 requires GPU_LOCK_HELD=1 under gpu-lock")
	}

	// Log host, GPU, driver, and CUDA toolchain provenance.
	t.Logf("platform=%s/%s", runtime.GOOS, runtime.GOARCH)
	if out, err := exec.Command("nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader").CombinedOutput(); err == nil {
		t.Logf("nvidia-smi: %s", strings.TrimSpace(string(out)))
	} else {
		t.Fatalf("nvidia-smi unavailable for live GPU run: %v (%s)", err, strings.TrimSpace(string(out)))
	}
	if nvccPath, err := exec.LookPath("nvcc"); err == nil {
		if out, err := exec.Command(nvccPath, "--version").CombinedOutput(); err == nil {
			lines := strings.Split(strings.TrimSpace(string(out)), "\n")
			t.Logf("nvcc=%s (%s)", nvccPath, strings.TrimSpace(lines[len(lines)-1]))
		}
	}

	requireEnv := func(key string) string {
		v := strings.TrimSpace(os.Getenv(key))
		if v == "" {
			t.Fatalf("HILLCLIMB_LIVE_GPU=1 requires %s to be set", key)
		}
		return v
	}

	endpoint := requireEnv("HILLCLIMB_ENDPOINT")
	cohort := requireEnv("HILLCLIMB_COHORT")
	kernel := requireEnv("HILLCLIMB_KERNEL")
	basePath := requireEnv("HILLCLIMB_BASE_CUBIN")
	candPath := requireEnv("HILLCLIMB_CANDIDATE_CUBIN")
	launchPath := requireEnv("HILLCLIMB_LAUNCH")
	evidencePath := requireEnv("HILLCLIMB_EVIDENCE")

	name := strings.TrimSpace(os.Getenv("HILLCLIMB_NAME"))
	if name == "" {
		name = kernel
	}
	label := strings.TrimSpace(os.Getenv("HILLCLIMB_LABEL"))
	if label == "" {
		label = "hillclimb-live-gpu"
	}

	var launch receipt.LaunchContract
	if _, err := readHillclimbJSON(launchPath, &launch); err != nil {
		t.Fatalf("read launch contract %s: %v", launchPath, err)
	}
	var evidence hillclimbEvidence
	if _, err := readHillclimbJSON(evidencePath, &evidence); err != nil {
		t.Fatalf("read evidence %s: %v", evidencePath, err)
	}
	candPTX, err := loadLiveFileOrEmpty(strings.TrimSpace(os.Getenv("HILLCLIMB_CANDIDATE_PTX")))
	if err != nil {
		t.Fatalf("read candidate PTX: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	res, err := runHillclimbLive(ctx, hillclimbLiveConfig{
		Endpoint:           endpoint,
		Cohort:             cohort,
		Name:               name,
		Label:              label,
		Kernel:             kernel,
		Launch:             launch,
		BaseCUBINPath:      basePath,
		CandidateCUBINPath: candPath,
		CandidatePTX:       candPTX,
		Source:             hotswap.Source{Entry: kernel},
		Evidence:           evidence,
		LedgerPath:         strings.TrimSpace(os.Getenv("HILLCLIMB_LEDGER")),
	})
	if err != nil {
		t.Fatalf("runHillclimbLive: %v", err)
	}
	if summary, err := json.Marshal(res); err == nil {
		t.Logf("hillclimb-live-gpu result: %s", summary)
	}
	if !res.SwapAttempted || res.SwapHTTPStatus != http.StatusOK || !res.Entry.Promoted {
		t.Fatalf("live GPU hill-climb did not promote: swapAttempted=%v status=%d deadEnd=%q details=%q",
			res.SwapAttempted, res.SwapHTTPStatus, res.Entry.DeadEnd, res.Entry.Details)
	}
}
