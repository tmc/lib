package servebenchcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestParseSettings(t *testing.T) {
	path := filepath.Join(t.TempDir(), "settings.json")
	if err := os.WriteFile(path, []byte(`{"serve.step_budget_mult":1.3}`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name, input string
		valid       bool
	}{
		{"off", "", true}, {"inline", `{"serve.step_budget_mult":1.3}`, true}, {"file", "@" + path, true},
		{"missing file", "@" + path + ".missing", false}, {"null", `null`, false}, {"empty", `{}`, false},
		{"array", `[]`, false}, {"invalid", `{`, false}, {"trailing", `{"serve.eager":true} false`, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := parseSettings(tt.input)
			if (err == nil) != tt.valid {
				t.Fatalf("parse error=%v valid=%v", err, tt.valid)
			}
		})
	}
}

func TestApplySettings(t *testing.T) {
	for _, tt := range []struct {
		name             string
		status           int
		ack              bool
		generation, dump uint64
		token, wantError string
	}{
		{"ack", 200, true, 7, 7, "secret", ""}, {"nack", 400, false, 0, 7, "secret", "HTTP 400"},
		{"wrong token", 403, false, 0, 7, "wrong", "HTTP 403"}, {"missing token", 200, true, 7, 7, "", "requires -admin-token"},
		{"not ack", 200, false, 7, 7, "secret", "did not return an ACK"}, {"changed", 200, true, 7, 8, "secret", "changed after ACK"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var paths []string
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				paths = append(paths, r.Method+" "+r.URL.Path)
				if r.Header.Get("X-Llama-Admin-Token") != tt.token {
					t.Error("admin token missing")
				}
				switch r.URL.Path {
				case "/debug/settings":
					if r.Header.Get("Content-Type") != "application/json" {
						t.Error("missing JSON content type")
					}
					b, _ := io.ReadAll(r.Body)
					if !bytes.Equal(b, []byte(`{"serve.step_budget_mult":1.3}`)) {
						t.Errorf("patch=%s", b)
					}
					w.WriteHeader(tt.status)
					_ = json.NewEncoder(w).Encode(map[string]any{"ack": tt.ack, "generation": tt.generation, "error": "secret must never reach record"})
				case "/debug/config_dump":
					_ = json.NewEncoder(w).Encode(map[string]any{"generation": tt.dump, "resources": map[string]any{"scheduler": map[string]any{"version": "v7", "value": map[string]any{"secret": "do-not-record"}}}})
				default:
					t.Error("unexpected path")
				}
			}))
			defer s.Close()
			got, err := applySettings(context.Background(), s.Client(), s.URL, tt.token, []byte(`{"serve.step_budget_mult":1.3}`), 0)
			if tt.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantError) {
					t.Fatalf("error=%v want%q", err, tt.wantError)
				}
				if strings.Contains(err.Error(), "secret") {
					t.Fatal("NACK leaked body")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if got.Generation != 7 || got.Versions["scheduler"] != "v7" {
				t.Fatalf("metadata=%+v", got)
			}
			if strings.Join(paths, ",") != "PATCH /debug/settings,GET /debug/config_dump,GET /debug/config_dump" {
				t.Fatalf("order=%v", paths)
			}
			b, _ := json.Marshal(got)
			if bytes.Contains(b, []byte("do-not-record")) {
				t.Fatal("resource values recorded")
			}
		})
	}
}

func TestSettingsSettle(t *testing.T) {
	var mu sync.Mutex
	var first, last time.Time
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPatch {
			_, _ = io.WriteString(w, `{"ack":true,"generation":1}`)
			return
		}
		mu.Lock()
		if first.IsZero() {
			first = time.Now()
		} else {
			last = time.Now()
		}
		mu.Unlock()
		_, _ = io.WriteString(w, `{"generation":1,"resources":{"scheduler":{"version":"1"}}}`)
	}))
	defer s.Close()
	if _, err := applySettings(context.Background(), s.Client(), s.URL, "token", []byte(`{"serve.eager":true}`), 30*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	elapsed := last.Sub(first)
	mu.Unlock()
	if elapsed < 30*time.Millisecond {
		t.Fatalf("settled%s want>=30ms", elapsed)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err := applySettings(ctx, s.Client(), s.URL, "token", []byte(`{"serve.eager":true}`), time.Hour); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("cancel=%v", err)
	}
}

func TestSettingsRedirect(t *testing.T) {
	called := false
	target := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { called = true }))
	defer target.Close()
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, target.URL, http.StatusTemporaryRedirect)
	}))
	defer s.Close()
	_, err := applySettings(context.Background(), s.Client(), s.URL, "secret", []byte(`{"serve.eager":true}`), 0)
	if err == nil || called {
		t.Fatalf("redirect followed=%v error=%v", called, err)
	}
}

func TestRunSettings(t *testing.T) {
	var mu sync.Mutex
	settled := false
	dumpCount := 0
	fake := fakeServer()
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/debug/settings":
			if r.Header.Get("X-Llama-Admin-Token") != "secret" {
				t.Error("missing token")
			}
			_, _ = io.WriteString(w, `{"ack":true,"generation":9}`)
		case "/debug/config_dump":
			mu.Lock()
			dumpCount++
			settled = dumpCount >= 2
			mu.Unlock()
			_, _ = io.WriteString(w, `{"generation":9,"resources":{"scheduler":{"version":"9"}}}`)
		default:
			mu.Lock()
			ready := settled
			mu.Unlock()
			if !ready {
				t.Errorf("%s requested before settings settled", r.URL.Path)
			}
			r.URL.Path = "/s/ttft=1ms,itl=1ms" + r.URL.Path
			fake.ServeHTTP(w, r)
		}
	}))
	defer s.Close()
	var out, errs bytes.Buffer
	err := run([]string{"run", "-url", s.URL, "-engine", "ours", "-model", "test", "-dtype", "bf16", "-n", "1", "-warmup", "0", "-output-len", "2", "-prompt-len", "4", "-nvidia-smi", "/nonexistent/servebench-test-smi", "-timeline-every", "0", "-settings", `{"serve.step_budget_mult":1.3}`, "-admin-token", "secret", "-settings-settle", "0"}, &out, &errs)
	if err != nil {
		t.Fatalf("run=%v stderr=%s", err, errs.String())
	}
	var rec Record
	if err := json.Unmarshal(out.Bytes(), &rec); err != nil {
		t.Fatal(err)
	}
	if rec.SettingsGeneration != 9 || rec.SettingsResourceVersions["scheduler"] != "9" || rec.Points[0].SettingsGeneration != 9 {
		t.Fatalf("missing metadata:%+v", rec)
	}
	if bytes.Contains(out.Bytes(), []byte("secret")) {
		t.Fatal("credential recorded")
	}
}

func TestSettingsGenerationDrift(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.WriteString(w, `{"generation":8,"resources":{"scheduler":{"version":"8"}}}`)
	}))
	defer s.Close()
	err := checkSettings(context.Background(), s.Client(), s.URL, "token", &settingsState{Generation: 7})
	if err == nil || !strings.Contains(err.Error(), "changed during arm") {
		t.Fatalf("drift=%v", err)
	}
}

func TestRunSettingsValidation(t *testing.T) {
	base := []string{"run", "-url", "http://127.0.0.1:1", "-engine", "ours", "-model", "m", "-dtype", "bf16", "-dry-run"}
	for _, tt := range []struct {
		args []string
		want string
	}{
		{[]string{"-settings", `{}`}, "empty"},
		{[]string{"-settings", `{"serve.eager":true}`}, "requires -admin-token"},
		{[]string{"-settings-settle", "-1s"}, "nonnegative"},
	} {
		var out, errs bytes.Buffer
		args := append(append([]string{}, base...), tt.args...)
		if err := run(args, &out, &errs); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Fatalf("args=%v error=%v", tt.args, err)
		}
	}
}
