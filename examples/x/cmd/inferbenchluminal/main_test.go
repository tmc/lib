//go:build unix

package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/llmbench"
)

// fakeReport has the shape of a Luminal llm_chat report with synthetic
// values.
const fakeReport = `{"model":"Llama3","source":{"repo":"r","revision":"v"},"dtype":"F32",
"input_tokens":2,"output_tokens":3,"prefill_chunk":8,"prompt_tokens":[1,2],
"runs":[{"warm":false,"emission_timestamps_ms":[50,60,70],"generated_tokens":[4,5,6]},
{"warm":true,"emission_timestamps_ms":[10,20,30],"generated_tokens":[4,5,6]}]}`

// fakeBenchmark writes a script that records its arguments and
// environment, then writes fakeReport to the path after --report.
func fakeBenchmark(t *testing.T, dir string) string {
	t.Helper()
	report := filepath.Join(dir, "fake-report.json")
	if err := os.WriteFile(report, []byte(fakeReport), 0o644); err != nil {
		t.Fatal(err)
	}
	script := `#!/bin/sh
echo "$@" > "` + dir + `/args"
echo "$LD_LIBRARY_PATH $CUDARC_CUDA_VERSION" > "` + dir + `/env"
while [ $# -gt 0 ]; do
	if [ "$1" = --report ]; then cp "` + report + `" "$2"; fi
	shift
done
`
	bin := filepath.Join(dir, "benchmark")
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return bin
}

func fakeCUDA(t *testing.T, dir string) string {
	t.Helper()
	root := filepath.Join(dir, "cuda-13.0")
	if err := os.MkdirAll(filepath.Join(root, "targets", "sbsa-linux", "lib"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "version.json"), []byte(`{"cuda":{"version":"13.0.3"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	return root
}

func TestRun(t *testing.T) {
	dir := t.TempDir()
	bin := fakeBenchmark(t, dir)
	out := filepath.Join(dir, "out")
	ckpt := filepath.Join(dir, "hub", "snapshots", "abc123")
	rec, err := run(bin, out, fakeCUDA(t, dir), []string{"--model", "llama3", "--checkpoint", ckpt, "--cache=" + dir})
	if err != nil {
		t.Fatal(err)
	}
	if rec.TTFTMillis != 10 || rec.TPOTMillis != 10 || rec.WarmRuns != 1 || rec.OutputTokens != 3 {
		t.Errorf("record = %+v, want ttft 10, tpot 10, 1 warm run, 3 output tokens", rec)
	}
	if len(rec.BinarySHA256) != 64 {
		t.Errorf("binary sha256 %q", rec.BinarySHA256)
	}
	args, _ := os.ReadFile(filepath.Join(dir, "args"))
	if !strings.HasPrefix(string(args), "--model llama3 --checkpoint "+ckpt+" --cache="+dir+" --report "+filepath.Join(out, reportName)) {
		t.Errorf("benchmark args = %q", args)
	}
	env, _ := os.ReadFile(filepath.Join(dir, "env"))
	if !strings.Contains(string(env), "cuda-13.0/lib64") || !strings.HasSuffix(strings.TrimSpace(string(env)), " 13000") {
		t.Errorf("benchmark env = %q, want the cuda-13.0 libraries and CUDARC_CUDA_VERSION 13000", env)
	}
	b, err := os.ReadFile(filepath.Join(out, recordName))
	if err != nil {
		t.Fatal(err)
	}
	var got Record
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatal(err)
	}
	if got.Config.DType != "F32" || got.CUDAVersion != "13.0" {
		t.Errorf("process.json = %+v", got)
	}
	want := []string{"--model", "llama3", "--checkpoint", "<path:abc123>", "--cache=<path:" + filepath.Base(dir) + ">",
		"--report", "<path:" + reportName + ">", "--plan-report", "<path:" + planName + ">"}
	if !slices.Equal(got.Args, want) {
		t.Errorf("process.json args = %q, want %q", got.Args, want)
	}
	// The record names no local paths, users or hosts.
	home, _ := os.UserHomeDir()
	host, _ := os.Hostname()
	forbidden := []string{dir, "/Users/", "/home/", "/tmp/", "/var/", "cuda-13.0"}
	if home != "" {
		forbidden = append(forbidden, home)
	}
	if host != "" {
		forbidden = append(forbidden, host)
	}
	for _, f := range forbidden {
		if strings.Contains(string(b), f) {
			t.Errorf("process.json contains %q:\n%s", f, b)
		}
	}
	pf, err := os.Open(filepath.Join(out, llmbench.ProcessFile))
	if err != nil {
		t.Fatal(err)
	}
	defer pf.Close()
	p, err := llmbench.ReadProcess(pf)
	if err != nil {
		t.Fatal(err)
	}
	if p.Arm != "luminal" || len(p.Warm) != 1 || p.TPOT() != 10*time.Millisecond {
		t.Errorf("llmbench.json = %+v", p)
	}
}

func TestRunRefusesReservedFlags(t *testing.T) {
	dir := t.TempDir()
	bin := fakeBenchmark(t, dir)
	for _, arg := range []string{"--report", "--plan-report=x"} {
		if _, err := run(bin, dir, "", []string{arg}); err == nil {
			t.Errorf("run with %s = nil error, want refusal", arg)
		}
	}
}

func TestCUDAEnv(t *testing.T) {
	dir := t.TempDir()
	if env, _, err := cudaEnv(""); err != nil || env != nil {
		t.Errorf(`cudaEnv("") = %v, %v; want nil, nil`, env, err)
	}
	if _, _, err := cudaEnv(dir); err == nil {
		t.Error("cudaEnv without a version file = nil error")
	}
	txt := filepath.Join(dir, "txt")
	os.MkdirAll(txt, 0o755)
	os.WriteFile(filepath.Join(txt, "version.txt"), []byte("CUDA Version 12.8.1\n"), 0o644)
	env, ver, err := cudaEnv(txt)
	if err != nil || env[1] != "CUDARC_CUDA_VERSION=12080" || ver != "12.8" {
		t.Errorf("cudaEnv(version.txt 12.8.1) = %v, %q, %v", env, ver, err)
	}
}
