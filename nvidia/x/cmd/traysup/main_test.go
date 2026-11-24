package main

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/traysup"
)

func TestParseConfigAndDefaults(t *testing.T) {
	var stderr bytes.Buffer
	cfg, err := parseConfig([]string{
		"-tier=config",
		"-addr=127.0.0.1:0",
		"-cuda-compat=13.4",
		"-allow-pull-dir=/tmp/a,/tmp/b",
		"-worker-uid=1000",
		"-worker-gid=1000",
		"-profile-cmd=sh -c sleep",
	}, &stderr)
	if err != nil {
		t.Fatalf("parseConfig: %v", err)
	}
	if cfg.Tier != traysup.TierConfig {
		t.Fatalf("tier=%s, want config", cfg.Tier)
	}
	if cfg.DefaultCUDACompat != traysup.CUDACompat134 {
		t.Fatalf("cuda_compat=%s, want 13.4", cfg.DefaultCUDACompat)
	}
	if len(cfg.AllowPullDirs) != 2 {
		t.Fatalf("allow_pull_dirs=%v, want 2", cfg.AllowPullDirs)
	}
	if cfg.WorkerUID == nil || *cfg.WorkerUID != 1000 || cfg.WorkerGID == nil || *cfg.WorkerGID != 1000 {
		t.Fatalf("worker uid/gid mismatch: uid=%v gid=%v", cfg.WorkerUID, cfg.WorkerGID)
	}
}

func TestRunWrites0600TokenAndNeverLogsToken(t *testing.T) {
	tokFile := filepath.Join(t.TempDir(), "token")
	ctx, cancel := context.WithTimeout(context.Background(), 150*time.Millisecond)
	defer cancel()

	var stdout, stderr bytes.Buffer
	err := run(ctx, []string{
		"-addr=127.0.0.1:0",
		"-token-file=" + tokFile,
	}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("run: %v", err)
	}

	fi, err := os.Stat(tokFile)
	if err != nil {
		t.Fatalf("stat token file: %v", err)
	}
	if fi.Mode().Perm() != 0o600 {
		t.Fatalf("token file perm=%o, want 0600", fi.Mode().Perm())
	}
	tokBytes, err := os.ReadFile(tokFile)
	if err != nil {
		t.Fatal(err)
	}
	tok := strings.TrimSpace(string(tokBytes))
	if tok == "" {
		t.Fatal("empty token file")
	}
	if strings.Contains(stdout.String(), tok) || strings.Contains(stderr.String(), tok) {
		t.Fatalf("token leaked to stdout/stderr: out=%q err=%q", stdout.String(), stderr.String())
	}
}

func TestRunRejectsNonLoopbackWithoutOptIn(t *testing.T) {
	var stdout, stderr bytes.Buffer
	err := run(context.Background(), []string{"-addr=0.0.0.0:8080"}, &stdout, &stderr)
	if err == nil {
		t.Fatal("expected non-loopback addr to be rejected")
	}
}
