package otlpsendcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestOTLPSendStepsRunIdentityResourceAttrs(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key-run-identity")

	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.pprof")
	buildMultiProcessStepCapture(t, basePath)

	// Re-open capture to clone its Files, inject run_identity into
	// capture-status.json, and write with a fresh profile.
	orig, err := cudaprof.Open(basePath)
	if err != nil {
		t.Fatalf("open capture: %v", err)
	}
	var env map[string]any
	if err := json.Unmarshal(orig.Files["capture-status.json"], &env); err != nil {
		t.Fatalf("unmarshal capture-status.json: %v", err)
	}
	status := env["status"].(map[string]any)
	status["run_identity"] = map[string]any{
		"run_id":         "run-otlp-777",
		"harness_commit": "0123456789ab",
		"pod_uid":        "pod-uid-otlp-1",
		"profiler_mode":  "graph",
		"generation_id":  "5",
	}
	updated, err := json.Marshal(env)
	if err != nil {
		t.Fatal(err)
	}
	files := make(map[string][]byte, len(orig.Files))
	for k, v := range orig.Files {
		files[k] = v
	}
	files["capture-status.json"] = updated
	capPath := filepath.Join(dir, "tp2-runid.pprof")
	writeCapturePprof(t, capPath, &cudaprof.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "duration", Unit: "nanoseconds"}},
		},
		Code:  orig.Code,
		Files: files,
	})

	srv := otlp.NewSink(protobufOK)
	defer srv.Close()

	var stdout, stderr bytes.Buffer
	err = run(context.Background(), []string{
		"-steps",
		"-endpoint", srv.URL,
		"-service", "sglang-tp2",
		"-env", "gb200-nvl72",
		"-no-redact",
		capPath,
	}, strings.NewReader(""), &stdout, &stderr)
	if err != nil {
		t.Fatalf("run -steps failed: %v (stderr=%s)", err, stderr.String())
	}

	reqs := srv.Requests()
	if len(reqs) != 1 {
		t.Fatalf("posted %d requests, want 1", len(reqs))
	}
	text := string(protoText(reqs[0].Body))
	for _, want := range []string{
		"run_id", "run-otlp-777",
		"harness_commit", "0123456789ab",
		"pod_uid", "pod-uid-otlp-1",
		"profiler_mode", "graph",
		"generation_id", "5",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("OTLP payload missing %q", want)
		}
	}
}

func TestReadCaptureRunIdentityEnvFallback(t *testing.T) {
	env := map[string]string{
		"CUDAPROF_RUN_ID":         "env-run",
		"CUDAPROF_HARNESS_COMMIT": "env-sha",
		"POD_UID":                 "k8s-pod-9",
		"CUDAPROF_PROFILER_MODE":  "pm-sampling",
		"CUDAPROF_GENERATION_ID":  "1",
	}
	got := readCaptureRunIdentity(nil, func(k string) string { return env[k] })
	want := captureRunIdentity{
		RunID:         "env-run",
		HarnessCommit: "env-sha",
		PodUID:        "k8s-pod-9",
		ProfilerMode:  "pm-sampling",
		GenerationID:  "1",
	}
	if got != want {
		t.Fatalf("readCaptureRunIdentity env fallback = %+v, want %+v", got, want)
	}
	attrs := map[string]any{}
	applyRunIdentityResourceAttrs(attrs, got)
	for k, v := range map[string]string{
		"run_id":         "env-run",
		"harness_commit": "env-sha",
		"pod_uid":        "k8s-pod-9",
		"profiler_mode":  "pm-sampling",
		"generation_id":  "1",
	} {
		if attrs[k] != v {
			t.Errorf("attrs[%q] = %v, want %q", k, attrs[k], v)
		}
	}
}
