package runbookcmd

import (
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// validResults runs a two-step bundle and redacts it, giving a results
// tree validate accepts apart from the bundle's binary checks.
func validResults(t *testing.T) (bundle, results string) {
	t.Helper()
	steps := []Step{
		shStep("01-a", `echo '{"host": "rack-node-17", "addr": "10.1.2.3"}' > records.jsonl`, "records.jsonl"),
		shStep("02-b", "exit 1"),
	}
	bundle = testBundle(t, BundleInfo{}, steps)
	results = filepath.Join(t.TempDir(), "results")
	c := runConfig{bundle: bundle, results: results, gpus: -1, grace: time.Second, log: io.Discard}
	if err := runBundle(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	return bundle, results
}

func failed(checks []check) map[string]string {
	m := make(map[string]string)
	for _, c := range checks {
		if c.err != nil {
			m[c.name] = c.err.Error()
		}
	}
	return m
}

func TestValidateResults(t *testing.T) {
	tests := []struct {
		name   string
		redact bool
		mutate func(t *testing.T, results string)
		want   map[string]string // failing check -> substring of its error
	}{
		{name: "redacted", redact: true, want: map[string]string{}},
		{
			name: "not redacted",
			want: map[string]string{
				"results redaction verdict": "no such file",
				"results redaction scan":    "steps/01-a/records.jsonl: 1 field; steps/01-a/records.jsonl: 1 ipv4",
			},
		},
		{
			name:   "status deleted",
			redact: true,
			mutate: func(t *testing.T, results string) { rm(t, results, "steps/01-a/status.json") },
			want:   map[string]string{"results status": "01-a: no status.json"},
		},
		{
			name:   "summary row deleted",
			redact: true,
			mutate: func(t *testing.T, results string) {
				edit(t, results, "summary.json", func(s string) string {
					i := strings.Index(s, "},")
					return "[" + s[i+2:]
				})
			},
			want: map[string]string{"results summary": "1 rows for 2 steps"},
		},
		{
			name:   "output deleted",
			redact: true,
			mutate: func(t *testing.T, results string) { rm(t, results, "steps/01-a/records.jsonl") },
			want:   map[string]string{"results outputs": "01-a: records.jsonl: missing"},
		},
		{
			name:   "skip relabelled as pass",
			redact: true,
			mutate: func(t *testing.T, results string) {
				edit(t, results, "steps/02-b/status.json", func(s string) string {
					return strings.Replace(s, `"FAIL"`, `"PASS"`, 1)
				})
			},
			want: map[string]string{"results summary": "02-b: summary FAIL, status.json PASS"},
		},
		{
			name:   "commit",
			redact: true,
			mutate: func(t *testing.T, results string) {
				edit(t, results, "steps/02-b/status.json", func(s string) string {
					return strings.Replace(s, "0123456789abcdef", "fedcba9876543210", 1)
				})
			},
			want: map[string]string{"results status": "02-b: commit or manifest hash differs"},
		},
		{
			name:   "planted after redaction",
			redact: true,
			mutate: func(t *testing.T, results string) {
				edit(t, results, "steps/01-a/stdout.txt", func(s string) string {
					return s + "GPU-00000000-0000-4000-8000-000000000001\n"
				})
			},
			want: map[string]string{"results redaction scan": "steps/01-a/stdout.txt: 1 uuid"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bundle, results := validResults(t)
			if tt.redact {
				rep, err := redactResults(redactConfig{results: results, bundle: bundle})
				if err != nil || rep.Verdict != "pass" {
					t.Fatalf("redact = %+v, %v", rep, err)
				}
			}
			if tt.mutate != nil {
				tt.mutate(t, results)
			}
			got := failed(validate(validateConfig{bundle: bundle, results: results}))
			delete(got, "bundle binaries") // testBundle has none
			for name, want := range tt.want {
				if !strings.Contains(got[name], want) {
					t.Errorf("%s = %q, want %q", name, got[name], want)
				}
				delete(got, name)
			}
			for name, err := range got {
				t.Errorf("unexpected failure %s: %s", name, err)
			}
		})
	}
}

func rm(t *testing.T, dir, name string) {
	t.Helper()
	if err := os.Remove(filepath.Join(dir, name)); err != nil {
		t.Fatal(err)
	}
}

func edit(t *testing.T, dir, name string, f func(string) string) {
	t.Helper()
	file := filepath.Join(dir, name)
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file, []byte(f(string(data))), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestWeights(t *testing.T) {
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string]string{"config.json": "{}", "sub/model.safetensors": "weights"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	w, err := makeWeights(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(w.Files) != 2 || w.Files[1].Name != "sub/model.safetensors" || w.Files[1].Size != 7 {
		t.Fatalf("manifest %+v", w)
	}
	if bad := verifyWeights(&w, dir); len(bad) != 0 {
		t.Errorf("intact: %v", bad)
	}
	tests := []struct {
		name, file, data, want string
	}{
		{"byte", "sub/model.safetensors", "weightz", "sub/model.safetensors: sha256 mismatch"},
		{"size", "config.json", "{ }", "config.json: size 3, want 2"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := t.TempDir()
			for _, f := range w.Files {
				os.MkdirAll(filepath.Dir(filepath.Join(d, f.Name)), 0o755)
				data, _ := os.ReadFile(filepath.Join(dir, f.Name))
				os.WriteFile(filepath.Join(d, f.Name), data, 0o644)
			}
			os.WriteFile(filepath.Join(d, tt.file), []byte(tt.data), 0o644)
			if bad := verifyWeights(&w, d); len(bad) != 1 || bad[0] != tt.want {
				t.Errorf("verifyWeights = %q, want %q", bad, tt.want)
			}
			if bad := verifyWeights(&w, d); strings.Contains(strings.Join(bad, ""), d) {
				t.Errorf("error names the directory")
			}
		})
	}
	if bad := verifyWeights(&w, t.TempDir()); len(bad) != 2 {
		t.Errorf("empty dir: %q", bad)
	}
}
