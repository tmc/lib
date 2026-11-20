package parityrun

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/paritydriver/paritydrivertest"
)

// TestHelperDriver stands in for "python -I driver.py ..." when the test
// binary is re-executed with "--".
func TestHelperDriver(t *testing.T) {
	if i := slices.Index(os.Args, "--"); i >= 0 {
		os.Exit(paritydrivertest.Main(os.Args[i+1:]))
	}
}

// fakeDriverFile writes a stand-in driver file whose base name selects
// the fake driver's behavior.
func fakeDriverFile(t *testing.T, behavior string) string {
	p := filepath.Join(t.TempDir(), behavior)
	if err := os.WriteFile(p, []byte("fake driver: "+behavior), 0o444); err != nil {
		t.Fatal(err)
	}
	return p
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
		driver:     fakeDriverFile(t, behavior),
		Command:    []string{os.Args[0], "-test.run=^TestHelperDriver$", "--"},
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
		Init: json.RawMessage(`[{"dim": "N"}]`), Env: map[string]string{"NSA_CHUNK_Q": "0"}, Calls: 2,
		Runtime: Runtime{"python": "3.12.3", "torch": "2.14.0+cu130", "torch_cuda": "13.0", "cuda_toolkit": "13.5.0"},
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
	if got, want := outs[2][0].SHA256, Digest([]byte{3, 2, 4, 2, 5, 2, 6, 2}); got != want {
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
		{"error", "exit status 3: RuntimeError"},
		{"baddriver", "driver_sha256"},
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

func TestCheckRuntime(t *testing.T) {
	got := Runtime{"python": "3.12.3", "torch": "2.14.0+cu130", "torch_cuda": "13.0", "cuda_toolkit": "13.5.0"}
	tests := []struct {
		pin  Runtime
		want string
	}{
		{nil, ""},
		{got, ""},
		{Runtime{"cuda_toolkit": "13.5"}, `cuda_toolkit "13.5.0", receipt pins "13.5"`},
		{Runtime{"torch": "2.14.0+cu129"}, `torch "2.14.0+cu130"`},
		{Runtime{"numpy": "2.5.5"}, "numpy is pinned but is not a runtime key"},
	}
	for _, tt := range tests {
		err := checkRuntime(tt.pin, got)
		if tt.want == "" && err != nil || tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)) {
			t.Errorf("checkRuntime(%v) = %v, want %q", tt.pin, err, tt.want)
		}
	}
}

func TestRunPlan(t *testing.T) {
	ported := []byte("import torch\nARCH = \"sm_121a\"\n")
	good := testSubject()
	good.ID, good.SHA256, good.Original = "ported", Digest(ported), Digest(program)
	good.Edits = []Edit{{Line: 2, Old: `ARCH = "sm_120a"`, New: `ARCH = "sm_121a"`}}
	bad := good
	bad.ID = "badport"
	bad.Edits = []Edit{{Line: 2, Old: `ARCH = "sm_120a"`, New: `ARCH = "sm_100a"`}}
	plain := testSubject()
	plan := Plan{
		Subjects: []Subject{plain, good, bad},
		Oracles: []Oracle{
			{ID: "fp64", SHA256: Digest(program), Entry: "f", Device: "gpu", Outputs: []Output{{Name: "o"}}},
			{ID: "author", SHA256: Digest(program), Entry: "Model", Device: "cpu", Outputs: []Output{{Name: "o"}}},
		},
		Cases:       []Case{testCase(), {ID: "s1/nominal", Inputs: testCase().Inputs}},
		CPUParallel: 2,
	}
	r := newTestRunner(t, "ok", memFiles{Digest(program): program})
	res, err := r.RunPlan(context.Background(), plan)
	if err != nil {
		t.Fatal(err)
	}
	if res.DeviceName != "Fake GPU" {
		t.Errorf("device = %q", res.DeviceName)
	}
	if !maps.Equal(res.Ports, map[string]bool{"ported": true, "badport": false}) {
		t.Errorf("ports = %v", res.Ports)
	}
	if _, ok := res.Subjects["badport"]; ok {
		t.Errorf("subject with a failed port ran")
	}
	for _, id := range []string{"candidate", "ported"} {
		if n := len(res.Subjects[id]); n != 2 {
			t.Errorf("subject %s ran on %d cases, want 2", id, n)
		}
	}
	for _, id := range []string{"fp64", "author"} {
		if n := len(res.Oracles[id]); n != 2 {
			t.Errorf("oracle %s ran on %d cases, want 2", id, n)
		}
	}

	// A crash anywhere is the plan's error.
	r = newTestRunner(t, "crash", memFiles{Digest(program): program})
	if _, err := r.RunPlan(context.Background(), plan); err == nil || !strings.Contains(err.Error(), "driver failed") {
		t.Fatalf("crash: err = %v", err)
	}
}
