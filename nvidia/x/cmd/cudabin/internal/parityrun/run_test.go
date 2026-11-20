package parityrun

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/paritydriver"
)

// TestHelperDriver stands in for "python -I driver.py ..." when the test
// binary is re-executed with "--". The driver path's base name selects a
// behavior.
func TestHelperDriver(t *testing.T) {
	i := slices.Index(os.Args, "--")
	if i < 0 {
		return
	}
	os.Exit(fakeDriver(os.Args[i+1:]))
}

func fakeDriver(args []string) int {
	// args: -I DRIVER MODE flags...
	behavior := filepath.Base(args[1])
	mode := args[2]
	fs := flag.NewFlagSet("fake", flag.ContinueOnError)
	file := fs.String("file", "", "")
	fs.String("entry", "", "")
	fs.String("init", "", "")
	caseDir := fs.String("case", "", "")
	calls := fs.Int("calls", 1, "")
	fs.String("device", "", "")
	if err := fs.Parse(args[3:]); err != nil {
		return 2
	}
	if _, err := os.Stat(*file); err != nil {
		return 4
	}
	var cf caseFile
	data, _ := os.ReadFile(filepath.Join(*caseDir, "case.json"))
	if err := json.Unmarshal(data, &cf); err != nil {
		return 5
	}
	keys := make([]string, 0)
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		keys = append(keys, k)
	}
	sort.Strings(keys)
	info := map[string]any{
		"driver_version": paritydriver.Version, "mode": mode, "status": "ok",
		"device_name": "Fake GPU", "python": "3.12.3", "torch": "2.14.0+cu130",
		"cuda_toolkit": "13.5.0", "calls": *calls, "env_keys": keys,
	}
	switch behavior {
	case "crash":
		return 1
	case "sleep":
		time.Sleep(time.Minute)
	case "error":
		info["status"] = "error"
		info["error"] = "RuntimeError: boom"
		writeJSON(filepath.Join(*caseDir, "run.json"), info)
		return 3
	case "badruntime":
		info["torch"] = "2.13.0"
	case "extraenv":
		info["env_keys"] = append(keys, "TORCH_CUDA_ARCH_LIST")
	case "badcalls":
		info["calls"] = *calls + 1
	case "badversion":
		info["driver_version"] = "paritydriver/0"
	case "norunjson":
		return 0
	}
	in, _ := os.ReadFile(filepath.Join(*caseDir, "in", cf.Inputs[0].Name+".bin"))
	outs := map[string]any{}
	for call := 1; call <= *calls; call++ {
		d := filepath.Join(*caseDir, "out", strconv.Itoa(call))
		os.MkdirAll(d, 0o755)
		var recs []map[string]any
		for _, o := range cf.Outputs {
			b := in
			if behavior == "short" {
				b = in[:len(in)-1]
			}
			if behavior == "missing" && call == *calls {
				continue
			}
			os.WriteFile(filepath.Join(d, o.Name+".bin"), b, 0o644)
			digest := Digest(b)
			if behavior == "baddigest" {
				digest = Digest(nil)
			}
			recs = append(recs, map[string]any{"name": o.Name, "dtype": cf.Inputs[0].DType,
				"shape": cf.Inputs[0].Shape, "sha256": digest})
		}
		outs[strconv.Itoa(call)] = recs
	}
	info["outputs"] = outs
	writeJSON(filepath.Join(*caseDir, "run.json"), info)
	return 0
}

func writeJSON(path string, v any) {
	data, _ := json.Marshal(v)
	os.WriteFile(path, data, 0o644)
}

type memFiles map[string][]byte

func (m memFiles) Open(d string) ([]byte, error) {
	if b, ok := m[d]; ok {
		return b, nil
	}
	return nil, fmt.Errorf("%w %s", ErrNoFile, d)
}

func newTestRunner(t *testing.T, behavior string, files Files) *Runner {
	t.Helper()
	r, err := New(Options{
		WorkDir:    t.TempDir(),
		RunTimeout: 2 * time.Second,
		Files:      files,
		CheckLock:  func() error { return nil },
		driver:     filepath.Join(t.TempDir(), behavior),
		command:    []string{os.Args[0], "-test.run=^TestHelperDriver$", "--"},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { r.Close() })
	return r
}

func testCase() Case {
	data := []byte{1, 0, 2, 0, 3, 0, 4, 0}
	return Case{ID: "s0/nominal", Dims: map[string]int64{"N": 4},
		Inputs: []Tensor{{Name: "x", DType: "bf16", Shape: []int64{4}, SHA256: Digest(data), Data: data}}}
}

var program = []byte("import torch\nARCH = \"sm_120a\"\n")

func testSubject() Subject {
	return Subject{ID: "candidate", SHA256: Digest(program), Hint: "toy.py", Entry: "Model",
		Init: json.RawMessage(`["$N"]`), Env: map[string]string{"NSA_CHUNK_Q": "0"}, Calls: 2,
		Runtime: Runtime{Python: "3.12.3", Torch: "2.14.0+cu130", CUDAToolkit: "13.5"},
		Outputs: []Output{{Name: "o", DType: "bf16", Shape: []int64{4}}}}
}

func TestRunSubject(t *testing.T) {
	r := newTestRunner(t, "ok", memFiles{Digest(program): program})
	outs, info, err := r.RunSubject(context.Background(), testSubject(), testCase())
	if err != nil {
		t.Fatal(err)
	}
	if len(outs) != 2 || len(outs[1]) != 1 || len(outs[2]) != 1 {
		t.Fatalf("outputs = %v, want 2 calls of 1 output", outs)
	}
	if got, want := outs[2][0].SHA256, testCase().Inputs[0].SHA256; got != want {
		t.Errorf("call 2 output digest = %s, want %s", got, want)
	}
	if info.DeviceName != "Fake GPU" {
		t.Errorf("device = %q", info.DeviceName)
	}
	// The environment is built from empty.
	for _, k := range info.EnvKeys {
		if !slices.Contains(runtimeEnv, k) && k != "NSA_CHUNK_Q" {
			t.Errorf("driver saw %s", k)
		}
	}
}

// Every failure to produce gradeable outputs is an error, never a result.
func TestRunSubjectErrors(t *testing.T) {
	tests := []struct {
		behavior string
		want     string
	}{
		{"crash", "driver failed"},
		{"error", "RuntimeError: boom"},
		{"sleep", "timeout"},
		{"norunjson", "no run.json"},
		{"missing", "missing output o"},
		{"short", "has 7 bytes, want 8"},
		{"baddigest", "run.json records"},
		{"badruntime", "runtime mismatch: torch"},
		{"extraenv", "TORCH_CUDA_ARCH_LIST"},
		{"badcalls", "calls 3, want 2"},
		{"badversion", "driver_version"},
	}
	for _, tt := range tests {
		t.Run(tt.behavior, func(t *testing.T) {
			r := newTestRunner(t, tt.behavior, memFiles{Digest(program): program})
			_, _, err := r.RunSubject(context.Background(), testSubject(), testCase())
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want it to mention %q", err, tt.want)
			}
		})
	}
}

func TestRunSubjectNeedsLock(t *testing.T) {
	r := newTestRunner(t, "ok", memFiles{Digest(program): program})
	r.opts.CheckLock = func() error { return errors.New("no lock") }
	if _, _, err := r.RunSubject(context.Background(), testSubject(), testCase()); err == nil || !strings.Contains(err.Error(), "no lock") {
		t.Fatalf("err = %v, want no lock", err)
	}
}

func TestRunSubjectPort(t *testing.T) {
	ported := []byte("import torch\nARCH = \"sm_121a\"\n")
	s := testSubject()
	s.SHA256 = Digest(ported)
	s.Original = Digest(program)
	s.Edits = []Edit{{Line: 2, Old: `ARCH = "sm_120a"`, New: `ARCH = "sm_121a"`}}
	r := newTestRunner(t, "ok", memFiles{Digest(program): program})
	if _, _, err := r.RunSubject(context.Background(), s, testCase()); err != nil {
		t.Fatal(err)
	}

	s.Edits[0].New = `ARCH = "sm_100a"`
	if _, _, err := r.RunSubject(context.Background(), s, testCase()); err == nil || !strings.Contains(err.Error(), "ported file has digest") {
		t.Fatalf("wrong edit: err = %v", err)
	}
}

func TestRunSubjectPinnedRuntimeEnv(t *testing.T) {
	s := testSubject()
	s.Env["PATH"] = "/evil"
	r := newTestRunner(t, "ok", memFiles{Digest(program): program})
	if _, _, err := r.RunSubject(context.Background(), s, testCase()); err == nil || !strings.Contains(err.Error(), "runtime variable PATH") {
		t.Fatalf("err = %v", err)
	}
}

func TestRunOracle(t *testing.T) {
	r := newTestRunner(t, "ok", memFiles{Digest(program): program})
	o := Oracle{ID: "fp64", SHA256: Digest(program), Entry: "f", Device: "cpu",
		Outputs: []Output{{Name: "o"}, {Name: "topk_margin"}}}
	outs, _, err := r.RunOracle(context.Background(), o, testCase())
	if err != nil {
		t.Fatal(err)
	}
	if len(outs) != 2 || outs[1].Name != "topk_margin" {
		t.Fatalf("outputs = %v", outs)
	}
	o.SHA256 = Digest([]byte("other"))
	if _, _, err := r.RunOracle(context.Background(), o, testCase()); !errors.Is(err, ErrNoFile) {
		t.Fatalf("unknown oracle program: err = %v, want ErrNoFile", err)
	}
}

func TestApplyPort(t *testing.T) {
	src := []byte("a\r\nb\nc")
	tests := []struct {
		name  string
		edits []Edit
		want  string
		err   string
	}{
		{"crlf", []Edit{{1, "a", "A"}}, "A\r\nb\nc", ""},
		{"last", []Edit{{3, "c", "C"}}, "a\r\nb\nC", ""},
		{"two", []Edit{{2, "b", "B"}, {3, "c", "C"}}, "a\r\nB\nC", ""},
		{"mismatch", []Edit{{2, "x", "B"}}, "", "line 2 is"},
		{"range", []Edit{{4, "", "d"}}, "", "out of range"},
		{"newline", []Edit{{2, "b", "B\nD"}}, "", "spans lines"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ApplyPort(src, tt.edits)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("err = %v, want %q", err, tt.err)
				}
				return
			}
			if err != nil || string(got) != tt.want {
				t.Fatalf("ApplyPort = %q, %v, want %q", got, err, tt.want)
			}
		})
	}
}

func TestVersionMatches(t *testing.T) {
	tests := []struct {
		pin, got string
		want     bool
	}{
		{"", "anything", true},
		{"13.5", "13.5", true},
		{"13.5", "13.5.0", true},
		{"13.5", "13.50", false},
		{"13.5", "13.4.1", false},
		{"2.14.0+cu130", "2.14.0+cu130", true},
		{"2.14.0+cu130", "2.14.0+cu129", false},
	}
	for _, tt := range tests {
		if got := versionMatches(tt.pin, tt.got); got != tt.want {
			t.Errorf("versionMatches(%q, %q) = %v, want %v", tt.pin, tt.got, got, tt.want)
		}
	}
}
