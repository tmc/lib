//go:build !tpu

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestRetainTPGPUVis(t *testing.T) {
	const device = "cuda:0102030405060708090a0b0c0d0e0f00"
	const token = "fixture-auth-secret"
	cubin := []byte("host fixture bytes")
	for _, tt := range []struct {
		name  string
		mode  string
		alter func(*retainTPGPUVisOptions, *[]byte)
		want  string
	}{
		{name: "retains PC", mode: "pc"},
		{name: "retains counters", mode: "counters"},
		{name: "forged limiter from authenticated endpoint", mode: "counters", alter: func(_ *retainTPGPUVisOptions, raw *[]byte) {
			*raw = bytes.Replace(*raw, []byte(`"id":"fewer-instructions"`), []byte(`"id":"forged-action"`), 1)
		}, want: "limiter verdict differs"},
		{name: "foreign serving PID", mode: "counters", alter: func(o *retainTPGPUVisOptions, _ *[]byte) {
			o.pid++
		}, want: "pinned serving worker"},
		{name: "foreign worker generation", mode: "pc", alter: func(o *retainTPGPUVisOptions, _ *[]byte) {
			o.generation++
		}, want: "pinned serving worker"},
		{name: "foreign session", mode: "pc", alter: func(o *retainTPGPUVisOptions, _ *[]byte) {
			o.session = fmt.Sprintf("%032x", 3)
		}, want: "pinned serving worker"},
		{name: "phase-only timeline", mode: "pc", alter: func(_ *retainTPGPUVisOptions, raw *[]byte) {
			*raw = bytes.Replace(*raw, []byte(`"launch_evidence"`), []byte(`"missing_evidence"`), 1)
		}, want: "lacks producer launch provenance"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fixture := writePairTPGPUVisFixture(t, tt.mode == "counters", "run-1", device, 1, cubin)
			raw, err := os.ReadFile(fixture.timeline)
			if err != nil {
				t.Fatal(err)
			}
			opts := retainTPGPUVisOptions{
				mode: tt.mode, producer: fixture.dir, out: filepath.Join(t.TempDir(), "archive"),
				session: "01000000000000000000000000000000", device: device, cubin: fmt.Sprintf("%x", sha256.Sum256(cubin)),
				pid: 7, generation: 1, timeout: time.Second,
			}
			if tt.mode == "counters" {
				opts.metrics = fixture.dir
			}
			if tt.alter != nil {
				tt.alter(&opts, &raw)
			}
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if r.Method != http.MethodGet || r.URL.Path != serveGPUVisPath || r.URL.RawQuery != "rank=0" ||
					r.Header.Get("Authorization") != "Bearer "+token {
					t.Errorf("unexpected request: %s %s", r.Method, r.URL)
					w.WriteHeader(http.StatusForbidden)
					return
				}
				w.Header().Set("Cache-Control", "no-store")
				w.Header().Set("Content-Type", "application/json")
				w.Write(raw)
			}))
			t.Cleanup(server.Close)
			opts.endpoint = server.URL
			result, err := retainTPGPUVis(t.Context(), opts, token, pairTestCubinIdentity, pairTestCounterEvaluator)
			if tt.want != "" {
				if err == nil || !strings.Contains(err.Error(), tt.want) {
					t.Fatalf("retention error = %v, want %s", err, tt.want)
				}
				if _, err := os.Stat(filepath.Join(opts.out, "receipt.json")); !os.IsNotExist(err) {
					t.Fatalf("failed attempt published a receipt: %v", err)
				}
				partial, err := os.ReadFile(filepath.Join(opts.out, "timeline.json"))
				if err != nil || !bytes.Equal(partial, raw) {
					t.Fatalf("failed attempt lost retained diagnostics: %v", err)
				}
				return
			}
			if err != nil || calls.Load() != 1 || result.TimelineSHA256 != fixture.sha256 || result.Launch.Session != opts.session {
				t.Fatalf("retained archive = %+v, requests %d, error %v", result, calls.Load(), err)
			}
			var receipt retainedTPGPUVisReceipt
			data, err := os.ReadFile(filepath.Join(opts.out, "receipt.json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(data, &receipt); err != nil || receipt.TimelineSHA256 != fixture.sha256 ||
				bytes.Contains(data, []byte(token)) || receipt.Launch != result.Launch {
				t.Fatalf("receipt = %+v, %v", receipt, err)
			}
			for path, want := range receipt.Files {
				b, err := os.ReadFile(filepath.Join(opts.out, path))
				if err != nil || fmt.Sprintf("%x", sha256.Sum256(b)) != want {
					t.Fatalf("archive file %s does not match receipt: %v", path, err)
				}
			}
			exact, err := os.ReadFile(filepath.Join(opts.out, receipt.Timeline))
			if err != nil || !bytes.Equal(exact, raw) {
				t.Fatalf("retained timeline lost exact bytes: %v", err)
			}
			if _, err := retainTPGPUVis(t.Context(), opts, token, pairTestCubinIdentity, pairTestCounterEvaluator); err == nil || calls.Load() != 1 {
				t.Fatalf("archive path reused: %v, requests %d", err, calls.Load())
			}
		})
	}
}

func TestFetchTPGPUVisDoesNotFollowRedirects(t *testing.T) {
	var called atomic.Bool
	next := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		called.Store(true)
	}))
	t.Cleanup(next.Close)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, next.URL, http.StatusFound)
	}))
	t.Cleanup(server.Close)
	if _, err := fetchTPGPUVisTimeline(t.Context(), server.URL, "fixture", time.Second); err == nil || called.Load() {
		t.Fatalf("redirect accepted: %v, followed %t", err, called.Load())
	}
}
