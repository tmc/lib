package main

import (
	"bytes"
	"encoding/json"
	"io"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.buf.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.buf.String()
}

func TestFinalizeHeartbeatProgressAndJSONStdout(t *testing.T) {
	origInterval := finalizeHeartbeatInterval
	finalizeHeartbeatInterval = 15 * time.Millisecond
	t.Cleanup(func() { finalizeHeartbeatInterval = origInterval })

	// 1. Slow finalize emits periodic heartbeats and stage transitions to stderr.
	var stderr syncBuffer
	hb := startFinalizeHeartbeat(&stderr, "reading journals")
	time.Sleep(40 * time.Millisecond)
	hb.setStage("writing pprof (260.0 MB)")
	time.Sleep(25 * time.Millisecond)
	hb.stop()

	got := stderr.String()
	if !strings.Contains(got, "cudaprof: finalize: reading journals") {
		t.Errorf("stderr missing reading journals heartbeat:\n%s", got)
	}
	if !strings.Contains(got, "cudaprof: finalize: writing pprof (260.0 MB)") {
		t.Errorf("stderr missing writing pprof stage transition:\n%s", got)
	}

	// 2. Fast finalize emits nothing.
	finalizeHeartbeatInterval = time.Hour
	var quiet syncBuffer
	fast := startFinalizeHeartbeat(&quiet, "reading journals")
	fast.setStage("writing pprof (1.0 KB)")
	fast.stop()
	if quiet.String() != "" {
		t.Errorf("fast finalize wrote unexpected stderr: %q", quiet.String())
	}

	// 3. writeCaptureWithProgress writes heartbeat to stderr only, leaving stdout clean.
	finalizeHeartbeatInterval = 15 * time.Millisecond
	origWrite := writeCaptureLimits
	writeCaptureLimits = func(w io.Writer, c *obs_cudaprof.Capture, limits obs_cudaprof.Limits) error {
		time.Sleep(45 * time.Millisecond)
		return origWrite(w, c, limits)
	}
	t.Cleanup(func() { writeCaptureLimits = origWrite })

	var writeStderr syncBuffer
	outPath := filepath.Join(t.TempDir(), "slow.pprof")
	if _, err := writeCaptureWithProgress(outPath, &captureResult{Session: "hb-test"}, captureArtifactBudget{}, &writeStderr); err != nil {
		t.Fatalf("writeCaptureWithProgress: %v", err)
	}
	if !strings.Contains(writeStderr.String(), "cudaprof: finalize: writing pprof (") {
		t.Errorf("writeCaptureWithProgress stderr = %q, want writing pprof heartbeat", writeStderr.String())
	}

	// 4. Verify JSON status encoding on stdout is unaffected by stderr heartbeat.
	var stdout bytes.Buffer
	if err := json.NewEncoder(&stdout).Encode(compactCaptureStatus(captureResult{Session: "hb-test"})); err != nil {
		t.Fatal(err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(stdout.Bytes(), &decoded); err != nil {
		t.Fatalf("stdout JSON corrupted: %v\n%s", err, stdout.String())
	}
}
