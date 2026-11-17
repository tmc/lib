package nvl72doctorcmd

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// cubinFixture returns a one-kernel cubin nvcc 13.5 built for target,
// kept as hex in package cudasass.
func cubinFixture(t *testing.T, target string) []byte {
	t.Helper()
	text, err := os.ReadFile(filepath.Join("..", "..", "..", "..", "isa", "sass", "testdata", "target-13.5-"+target+".cubin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	b, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

const toolkit135 = "Cuda compilation tools, release 13.5, V13.5.37"

// cubinSet writes a cubin set holding the fixture for target, under the
// manifest target want.
func cubinSet(t *testing.T, target, want string) string {
	t.Helper()
	dir := t.TempDir()
	b := cubinFixture(t, target)
	sum := sha256.Sum256(b)
	m := CubinManifest{Schema: 1, Target: want, Toolkit: toolkit135, Status: "pass",
		Cubins: []CubinEntry{{Kernel: "k", File: "k.cubin", SHA256: hex.EncodeToString(sum[:])}}}
	if err := os.WriteFile(filepath.Join(dir, "k.cubin"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := writeJSONFile(filepath.Join(dir, "cubins.json"), m); err != nil {
		t.Fatal(err)
	}
	return dir
}

// devices returns n constructed devices of capability major.minor whose
// loads return err.
func devices(n, major, minor int, err error) []cudaDevice {
	ds := make([]cudaDevice, n)
	for i := range ds {
		ds[i] = cudaDevice{Major: major, Minor: minor, load: func([]byte) error { return err }}
	}
	return ds
}

func TestPreflightCubins(t *testing.T) {
	gb300 := devices(4, 10, 3, nil)
	tests := []struct {
		name     string
		set      string // fixture target
		manifest string // manifest target
		devs     []cudaDevice
		driver   int
		refused  bool
		want     string
		reason   string
	}{
		{"rack set on gb300", "sm_103a", "sm_103a", gb300, 13000, false, "PASS", ""},
		{"rack set on gb10", "sm_103a", "sm_103a", devices(1, 12, 1, nil), 13000, false, "FAIL", "sm_103a code may not run on compute capability 12.1"},
		{"rack set on gb200", "sm_103a", "sm_103a", devices(4, 10, 0, nil), 13000, false, "FAIL", "may not run on compute capability 10.0"},
		{"gb10 set on gb300", "sm_121a", "sm_121a", gb300, 13000, false, "FAIL", "sm_121a code may not run on compute capability 10.3"},
		{"family set on gb300", "sm_103f", "sm_103f", gb300, 13000, false, "PASS", ""},
		{"driver too old", "sm_103a", "sm_103a", gb300, 12090, false, "FAIL", "driver supports CUDA 12.9; cubins from CUDA 13.x need a CUDA 13.x driver"},
		{"load fails", "sm_103a", "sm_103a", devices(4, 10, 3, errors.New("CUDA_ERROR_NO_BINARY_FOR_GPU")), 13000, false, "FAIL", "load: CUDA_ERROR_NO_BINARY_FOR_GPU"},
		{"mislabelled set", "sm_121a", "sm_103a", gb300, 13000, false, "FAIL", "cubin target sm_121a, manifest target sm_103a"},
		{"no devices", "sm_103a", "sm_103a", nil, 13000, false, "FAIL", "no devices"},
		{"facts only", "sm_103a", "sm_103a", []cudaDevice{{Major: 10, Minor: 3}}, 13000, false, "NOT_RUN", "1 of 1 loads not run"},
		{"control refused", "sm_121a", "sm_121a", gb300, 13000, true, "PASS", "refused all 4 control records"},
		{"control 'a' refused", "sm_103a", "sm_103a", devices(4, 10, 0, nil), 13000, true, "PASS", "refused all 4"},
		{"control not refused", "sm_103a", "sm_103a", gb300, 13000, true, "FAIL", "control cubin sm_103a was not refused"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := cubinSet(t, tt.set, tt.manifest)
			p, err := preflightCubins(dir, tt.devs, tt.driver, nil, tt.refused, "driver")
			if err != nil {
				t.Fatal(err)
			}
			if p.Status != tt.want || !strings.Contains(p.Reason, tt.reason) {
				t.Errorf("status %s %q, want %s containing %q", p.Status, p.Reason, tt.want, tt.reason)
			}
			if len(p.Records) != len(tt.devs) {
				t.Errorf("%d records, want one per device (%d)", len(p.Records), len(tt.devs))
			}
		})
	}
}

func TestPreflightTampered(t *testing.T) {
	dir := cubinSet(t, "sm_103a", "sm_103a")
	f := filepath.Join(dir, "k.cubin")
	b, _ := os.ReadFile(f)
	b[len(b)-1] ^= 1
	os.WriteFile(f, b, 0o644)
	p, err := preflightCubins(dir, devices(1, 10, 3, nil), 13000, nil, false, "driver")
	if err != nil {
		t.Fatal(err)
	}
	if p.Status != "FAIL" || !strings.Contains(p.Reason, "sha256") {
		t.Errorf("tampered cubin: %s %q", p.Status, p.Reason)
	}
}

// TestLoadCubinsFacts runs -load-cubins against device facts: the
// constructed GB300 node and the GB10 capture in testdata/script.
func TestLoadCubinsFacts(t *testing.T) {
	dir := cubinSet(t, "sm_103a", "sm_103a")
	facts := filepath.Join(t.TempDir(), "facts.json")
	data, _ := json.Marshal(rackNode())
	os.WriteFile(facts, data, 0o644)
	var out, errout bytes.Buffer
	if code := run([]string{"-load-cubins", dir, "-facts", facts}, &out, &errout); code != 0 {
		t.Fatalf("exit %d: %s", code, errout.String())
	}
	var p CubinPreflight
	if err := json.Unmarshal(out.Bytes(), &p); err != nil {
		t.Fatal(err)
	}
	if p.Status != "NOT_RUN" || p.Source != "facts" || len(p.Records) != 4 || !p.Records[0].TargetOK || p.Records[0].Load != "not_run" {
		t.Errorf("gb300 facts: %+v", p)
	}

	gb10 := rackNode()
	for i := range gb10.GPUs {
		gb10.GPUs[i].Major, gb10.GPUs[i].Minor = 12, 1
	}
	data, _ = json.Marshal(gb10)
	os.WriteFile(facts, data, 0o644)
	out.Reset()
	file := filepath.Join(t.TempDir(), "cubins.json")
	if code := run([]string{"-load-cubins", dir, "-facts", facts, "-cubins-json", file}, &out, &errout); code != 1 {
		t.Errorf("gb10 facts: exit %d, want 1", code)
	}
	if !strings.HasPrefix(out.String(), "FAIL sm_103a: 4 records") {
		t.Errorf("gb10 facts: %q", out.String())
	}
	if _, err := os.Stat(file); err != nil {
		t.Errorf("no -cubins-json file: %v", err)
	}
}

func TestToolkitMajor(t *testing.T) {
	for _, tt := range []struct {
		in   string
		want int
		ok   bool
	}{
		{toolkit135, 13, true},
		{"Cuda compilation tools, release 12.9, V12.9.86", 12, true},
		{"", 0, false},
		{"release x.y", 0, false},
	} {
		if got, ok := toolkitMajor(tt.in); got != tt.want || ok != tt.ok {
			t.Errorf("toolkitMajor(%q) = %d, %v", tt.in, got, ok)
		}
	}
}

func TestRackPlan(t *testing.T) {
	ms := []*CubinManifest{
		{Target: "sm_103a", Cubins: []CubinEntry{{Kernel: "a", File: "a.cubin"}, {Kernel: "b"}}},
		{Target: "sm_121a", Cubins: []CubinEntry{{Kernel: "a", File: "a.cubin"}}},
	}
	data, err := json.Marshal(rackPlan(ms))
	if err != nil {
		t.Fatal(err)
	}
	var p struct {
		Files map[string]string `json:"files"`
		Steps []struct {
			Name      string   `json:"name"`
			Args      []string `json:"args"`
			Preflight bool     `json:"preflight"`
		} `json:"steps"`
	}
	if err := json.Unmarshal(data, &p); err != nil {
		t.Fatal(err)
	}
	if len(p.Files) != 4 || p.Files["cubin/sm_103a/a.cubin"] != "sm_103a/a.cubin" || p.Files["cubin/sm_121a/cubins.json"] != "sm_121a/cubins.json" {
		t.Errorf("files %v", p.Files)
	}
	if len(p.Steps) != 2 || p.Steps[0].Name != "00-cubins" || p.Steps[1].Name != "01-control-sm121a" || !p.Steps[0].Preflight {
		t.Fatalf("steps %+v", p.Steps)
	}
	if got := strings.Join(p.Steps[1].Args, " "); got != "-load-cubins ${BUNDLE}/cubin/sm_121a -cubins-json cubins.json -expect-refused" {
		t.Errorf("control args %q", got)
	}
}
