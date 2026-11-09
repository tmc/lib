package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestOutputDigestFlag(t *testing.T) {
	t.Setenv("CUDAPROF_OUTPUT_DIGEST_FILE", "")
	opts, err := parseCaptureArgs([]string{"--no-inject", "--output-digest-file", "logits.hash", "--", "true"})
	if err != nil {
		t.Fatal(err)
	}
	if opts.OutputDigestFile != "logits.hash" {
		t.Errorf("OutputDigestFile = %q, want logits.hash", opts.OutputDigestFile)
	}

	t.Setenv("CUDAPROF_OUTPUT_DIGEST_FILE", "/env/hash")
	opts, err = parseCaptureArgs([]string{"--no-inject", "--", "true"})
	if err != nil {
		t.Fatal(err)
	}
	if opts.OutputDigestFile != "/env/hash" {
		t.Errorf("OutputDigestFile from env = %q, want /env/hash", opts.OutputDigestFile)
	}
	opts.Dir = "/work"
	if got := outputDigestPath(opts); got != "/env/hash" {
		t.Errorf("absolute path resolved to %q", got)
	}
	opts.OutputDigestFile = "rel.hash"
	if got := outputDigestPath(opts); got != "/work/rel.hash" {
		t.Errorf("relative path resolved to %q, want /work/rel.hash", got)
	}
}

func TestStampOutputDigest(t *testing.T) {
	dir := t.TempDir()
	write := func(name, body string) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	stale := write("stale", "logits:old\n")
	tests := []struct {
		name    string
		path    string
		before  time.Time
		want    string
		wantErr string
	}{
		{"first_line", write("ok", "logits:1f2e\nsecond line\n"), time.Time{}, "logits:1f2e", ""},
		{"trimmed", write("ws", "  abc  \n"), time.Time{}, "abc", ""},
		{"missing", filepath.Join(dir, "missing"), time.Time{}, "", "no such file"},
		{"empty", write("empty", "\n"), time.Time{}, "", "empty"},
		{"too_long", write("long", strings.Repeat("x", maxOutputDigestBytes+1)), time.Time{}, "", "longer than"},
		// A file the run did not rewrite holds an earlier run's digest.
		{"not_rewritten", stale, statOutputDigest(stale), "", "not rewritten"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var r captureResult
			stampOutputDigest(&r, tt.path, tt.before)
			if r.OutputDigest != tt.want {
				t.Errorf("digest = %q, want %q", r.OutputDigest, tt.want)
			}
			if tt.wantErr == "" && r.OutputDigestError != "" || !strings.Contains(r.OutputDigestError, tt.wantErr) {
				t.Errorf("error = %q, want it to contain %q", r.OutputDigestError, tt.wantErr)
			}
		})
	}

	var r captureResult
	stampOutputDigest(&r, "", time.Time{})
	if r.OutputDigest != "" || r.OutputDigestError != "" {
		t.Errorf("no digest file requested, recorded %+v", r)
	}
}
