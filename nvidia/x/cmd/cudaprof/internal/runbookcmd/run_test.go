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

// testBundle writes a bundle with steps but no binaries, as pack would
// lay it out, and returns its directory.
func testBundle(t *testing.T, info BundleInfo, steps []Step) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "bundle-0123456789ab-20261109")
	if err := os.MkdirAll(filepath.Join(dir, "steps"), 0o755); err != nil {
		t.Fatal(err)
	}
	info.Commit = "0123456789abcdef0123456789abcdef01234567"
	for _, s := range steps {
		info.Steps = append(info.Steps, s.Name)
		if err := writeJSON(filepath.Join(dir, "steps", s.Name+".json"), s); err != nil {
			t.Fatal(err)
		}
	}
	if err := writeJSON(filepath.Join(dir, "bundle.json"), info); err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string]string{"run.sh": runSh, "README.txt": "test\n"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := writeManifest(dir); err != nil {
		t.Fatal(err)
	}
	return dir
}

func shStep(name, script string, outputs ...string) Step {
	s := Step{Name: name, Command: "sh", Args: []string{"-c", script}, Timeout: "10s", Pass: "exit0"}
	for _, o := range outputs {
		s.Outputs = append(s.Outputs, Output{Path: o, Schema: "jsonl"})
	}
	if len(outputs) == 0 {
		s.Outputs = []Output{{Path: "stdout.txt", Schema: "text"}}
	}
	return s
}

func runTest(t *testing.T, info BundleInfo, steps []Step, gpus int) (string, map[string]Status) {
	t.Helper()
	bundle := testBundle(t, info, steps)
	results := filepath.Join(t.TempDir(), "results")
	c := runConfig{bundle: bundle, results: results, gpus: gpus, grace: time.Second, log: io.Discard}
	if err := runBundle(context.Background(), c); err != nil {
		t.Fatal(err)
	}
	var summary []Status
	if err := readJSON(filepath.Join(results, "summary.json"), &summary); err != nil {
		t.Fatal(err)
	}
	if len(summary) != len(steps) {
		t.Fatalf("summary has %d rows for %d steps", len(summary), len(steps))
	}
	got := make(map[string]Status)
	for _, row := range summary {
		var s Status
		if err := readJSON(filepath.Join(results, "steps", row.Step, "status.json"), &s); err != nil {
			t.Fatal(err)
		}
		if s.Status != row.Status {
			t.Errorf("%s: status.json %s, summary %s", row.Step, s.Status, row.Status)
		}
		got[row.Step] = s
	}
	return results, got
}

func TestSupervisor(t *testing.T) {
	hang := shStep("02-hang", "sleep 30")
	hang.Timeout = "300ms"
	started := shStep("06-started", "cp status.json seen.txt")
	started.Outputs = []Output{{Path: "seen.txt", Schema: "json"}}
	steps := []Step{
		shStep("01-pass", `echo '{"n":1}' > records.jsonl`, "records.jsonl"),
		hang,
		shStep("03-exit", "exit 3"),
		shStep("04-nothing", "true", "records.jsonl"),
		shStep("05-notjson", "echo hello > records.jsonl", "records.jsonl"),
		started,
	}
	start := time.Now()
	results, got := runTest(t, BundleInfo{}, steps, -1)
	tests := []struct {
		step, status, reason string
	}{
		{"01-pass", pass, ""},
		{"02-hang", timeout, "exceeded 300ms limit"},
		{"03-exit", fail, "exit status 3"},
		{"04-nothing", fail, "output records.jsonl: missing"},
		{"05-notjson", fail, "output records.jsonl: line 1: not a json object"},
		{"06-started", pass, ""},
	}
	for _, tt := range tests {
		if s := got[tt.step]; s.Status != tt.status || s.Reason != tt.reason {
			t.Errorf("%s = %s %q, want %s %q", tt.step, s.Status, s.Reason, tt.status, tt.reason)
		}
	}
	if d := got["02-hang"].Seconds; d > 0.3+1+0.5 {
		t.Errorf("hang took %.2fs, want within limit plus grace", d)
	}
	if time.Since(start) > 10*time.Second {
		t.Errorf("run took %v", time.Since(start))
	}
	// status.json said NOT_RUN "started" while its step ran.
	seen, err := os.ReadFile(filepath.Join(results, "steps", "06-started", "seen.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(seen), `"status": "NOT_RUN"`) || !strings.Contains(string(seen), `"reason": "started"`) {
		t.Errorf("status.json during the step:\n%s", seen)
	}
}

func TestSupervisorBlocks(t *testing.T) {
	gpuStep := func(name string, gpus int) Step {
		s := shStep(name, "true")
		s.GPUs = gpus
		return s
	}
	tests := []struct {
		name  string
		info  BundleInfo
		steps []Step
		gpus  int
		want  map[string]string // step -> status reason
	}{
		{
			name: "preflight fails",
			steps: []Step{
				{Name: "00-pre", Command: "false", Timeout: "5s", Pass: "exit0", Preflight: true, Outputs: []Output{{Path: "stdout.txt", Schema: "text"}}},
				shStep("01-a", "true"),
			},
			gpus: -1,
			want: map[string]string{"00-pre": "FAIL exit status 1", "01-a": "NOT_RUN preflight 00-pre: FAIL"},
		},
		{
			name:  "too few gpus",
			steps: []Step{gpuStep("01-four", 4), gpuStep("02-eight", 8)},
			gpus:  4,
			want:  map[string]string{"01-four": "PASS ", "02-eight": "NOT_RUN needs 8 GPUs, preflight found 4"},
		},
		{
			name:  "gpu check fails",
			info:  BundleInfo{GPUCheck: &Step{Command: "false", Timeout: "5s"}},
			steps: []Step{gpuStep("01-gpu", 1), shStep("02-cpu", "true"), gpuStep("03-gpu", 1)},
			gpus:  -1,
			want: map[string]string{
				"01-gpu": "PASS ",
				"02-cpu": "PASS ",
				"03-gpu": "NOT_RUN gpu check after 01-gpu: FAIL exit status 1",
			},
		},
		{
			name:  "disk",
			info:  BundleInfo{MinFree: 1 << 62},
			steps: []Step{shStep("01-a", "true")},
			gpus:  -1,
			want:  map[string]string{"01-a": "NOT_RUN preflight: free disk"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, got := runTest(t, tt.info, tt.steps, tt.gpus)
			for step, want := range tt.want {
				if s := got[step]; !strings.HasPrefix(s.Status+" "+s.Reason, want) {
					t.Errorf("%s = %s %q, want %q", step, s.Status, s.Reason, want)
				}
			}
		})
	}
}

func TestSupervisorRefusesTamperedBundle(t *testing.T) {
	bundle := testBundle(t, BundleInfo{}, []Step{shStep("01-a", "true")})
	f := filepath.Join(bundle, "steps", "01-a.json")
	data, err := os.ReadFile(f)
	if err != nil {
		t.Fatal(err)
	}
	data[len(data)-2] ^= 1
	if err := os.WriteFile(f, data, 0o644); err != nil {
		t.Fatal(err)
	}
	results := filepath.Join(t.TempDir(), "results")
	err = runBundle(context.Background(), runConfig{bundle: bundle, results: results, gpus: -1, log: io.Discard})
	if err == nil || !strings.Contains(err.Error(), "steps/01-a.json: checksum mismatch") {
		t.Fatalf("runBundle = %v, want checksum mismatch", err)
	}
	if _, err := os.Stat(results); err == nil {
		t.Errorf("tampered bundle wrote results")
	}
}

func TestManifest(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(dir string) error
		want   string
	}{
		{"intact", func(string) error { return nil }, ""},
		{"byte", func(dir string) error { return os.WriteFile(filepath.Join(dir, "a"), []byte("A"), 0o644) }, "a: checksum mismatch"},
		{"extra", func(dir string) error { return os.WriteFile(filepath.Join(dir, "b"), nil, 0o644) }, "b: not in manifest"},
		{"missing", func(dir string) error { return os.Remove(filepath.Join(dir, "a")) }, "a: missing"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "a"), []byte("a"), 0o644); err != nil {
				t.Fatal(err)
			}
			if err := writeManifest(dir); err != nil {
				t.Fatal(err)
			}
			if err := tt.mutate(dir); err != nil {
				t.Fatal(err)
			}
			_, err := verifyManifest(dir)
			if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
				t.Errorf("verifyManifest = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestStepCheck(t *testing.T) {
	ok := shStep("01-a", "true")
	tests := []struct {
		name   string
		mutate func(*Step)
		want   string
	}{
		{"ok", func(*Step) {}, ""},
		{"no timeout", func(s *Step) { s.Timeout = "" }, "no positive time limit"},
		{"zero timeout", func(s *Step) { s.Timeout = "0s" }, "no positive time limit"},
		{"no outputs", func(s *Step) { s.Outputs = nil }, "no expected outputs"},
		{"no pass rule", func(s *Step) { s.Pass = "" }, "pass rule"},
		{"bad name", func(s *Step) { s.Name = "a" }, "NN-word"},
		{"escape", func(s *Step) { s.Outputs[0].Path = "../../../x" }, "outside the results"},
		{"schema", func(s *Step) { s.Outputs[0].Schema = "csv" }, "unknown schema"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := ok
			s.Outputs = append([]Output(nil), ok.Outputs...)
			tt.mutate(&s)
			err := s.check(false)
			if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
				t.Errorf("check = %v, want %q", err, tt.want)
			}
		})
	}
	if err := (&Step{Name: "01-a", Command: "x", Timeout: "1s", Outputs: []Output{{Path: "../../preflight/facts.json", Schema: "json"}}, Pass: "exit0"}).check(false); err != nil {
		t.Errorf("preflight output: %v", err)
	}
}

func TestCheckLinkage(t *testing.T) {
	tests := []struct {
		name string
		b    Binary
		want string
	}{
		{"static supervisor", Binary{Path: "bin/linux-arm64/runbook", Format: "elf"}, ""},
		{"dynamic supervisor", Binary{Path: "bin/linux-arm64/runbook", Format: "elf", Interp: "/lib/ld-linux-aarch64.so.1", Needed: []string{"libc.so.6"}}, "supervisor is dynamically linked"},
		{"purego tool", Binary{Path: "bin/linux-arm64/nvl72doctor", Format: "elf", Interp: "/lib/ld-linux-aarch64.so.1", Needed: []string{"libc.so.6", "libdl.so.2", "libpthread.so.0"}}, ""},
		{"our library", Binary{Path: "bin/linux-arm64/tool", Format: "elf", Needed: []string{"libc.so.6", "libcudaotlp.so"}}, "needs libcudaotlp.so"},
		{"macho for linux", Binary{Path: "bin/linux-arm64/tool", Format: "macho"}, "not an elf binary"},
		{"macho for darwin", Binary{Path: "bin/darwin-arm64/runbook", Format: "macho", Needed: []string{"/usr/lib/libSystem.B.dylib"}}, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.b.checkLinkage()
			if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
				t.Errorf("checkLinkage = %v, want %q", err, tt.want)
			}
		})
	}
}
