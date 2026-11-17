package budget

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

var recordControls = flag.Bool("record-controls", false, "compile the controls with nvcc and rewrite testdata/controlsCensus (see testdata/gen.sh)")

const controlsCensus = "testdata/census"

// controlArchs are the targets the controls are recorded for.
var controlArchs = []string{"sm_90a", "sm_121a"}

// controlTU returns testdata/controls.cu for arch, with the probe that
// makes ptxas report helper if probe is set.
func controlTU(t *testing.T, arch string, probe bool) *TU {
	t.Helper()
	src, err := os.ReadFile("testdata/controls.cu")
	if err != nil {
		t.Fatal(err)
	}
	tu := &TU{Source: src, Arch: arch, Flags: []string{"-std=c++17", "-O3"}}
	if probe {
		tu.Probes = []Probe{{Name: "probe_helper", Params: "float *y, const float *x", Body: "y[threadIdx.x] = helper(x[0], threadIdx.x);"}}
	}
	return tu
}

// smemTU returns testdata/smem.cu for arch.
func smemTU(t *testing.T, arch string) *TU {
	t.Helper()
	src, err := os.ReadFile("testdata/smem.cu")
	if err != nil {
		t.Fatal(err)
	}
	return &TU{Source: src, Arch: arch, Flags: []string{"-std=c++17", "-O3"}}
}

// replay is a Toolchain that reads only the recorded controlsCensus: its nvcc
// does not exist, so a miss fails instead of compiling.
func replay(t *testing.T) *Toolchain {
	t.Helper()
	toolkit, err := os.ReadFile(filepath.Join(controlsCensus, "toolkit.txt"))
	if err != nil {
		t.Fatal(err)
	}
	return &Toolchain{NVCC: "/nonexistent/nvcc", Toolkit: strings.TrimSpace(string(toolkit)), Cache: controlsCensus}
}

// TestRecord compiles the controls with a real nvcc into testdata/controlsCensus.
func TestRecord(t *testing.T) {
	if !*recordControls {
		t.Skip("NOT COMPUTED: controls not re-recorded; pass -recordControls to rebuild testdata/controlsCensus")
	}
	if err := os.RemoveAll(controlsCensus); err != nil {
		t.Fatal(err)
	}
	tc := &Toolchain{Cache: controlsCensus}
	for _, arch := range controlArchs {
		for _, probe := range []bool{false, true} {
			res, err := tc.Compile(context.Background(), controlTU(t, arch, probe))
			if err != nil {
				t.Fatal(err)
			}
			if res.Cached {
				t.Fatalf("%s: recorded result read from the cache", arch)
			}
			tc.Toolkit = res.Toolkit
		}
		res, err := tc.Compile(context.Background(), smemTU(t, arch))
		if err != nil {
			t.Fatal(err)
		}
		if res.Cached {
			t.Fatalf("%s: recorded smem result read from the cache", arch)
		}
	}
	if err := os.WriteFile(filepath.Join(controlsCensus, "toolkit.txt"), []byte(tc.Toolkit+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
}

func compileControl(t *testing.T, arch string, probe bool) (*TU, *Result) {
	t.Helper()
	tu := controlTU(t, arch, probe)
	res, err := replay(t).Compile(context.Background(), tu)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Cached || res.Arch != arch {
		t.Fatalf("Compile = %+v, want a cached %s result", res, arch)
	}
	return tu, res
}

// golden is each control's budget as BudgetOf records it.
func golden(t *testing.T, tu *TU, res *Result) map[string]Budget {
	t.Helper()
	tu.Budgets = nil
	r, _ := Check(tu, res)
	if r == nil {
		t.Fatal("Check returned no report")
	}
	b := map[string]Budget{}
	for _, f := range r.PTXAS.Functions() {
		b[f.Name] = BudgetOf(f)
	}
	return b
}

func TestCheckControls(t *testing.T) {
	for _, arch := range controlArchs {
		t.Run(arch, func(t *testing.T) {
			tu, res := compileControl(t, arch, true)
			g := golden(t, tu, res)
			for _, name := range []string{"fits", "spill", "probe_helper", "_Z6helperfi"} {
				if _, ok := g[name]; !ok {
					t.Fatalf("ptxas reported no %s: %v", name, g)
				}
			}
			if f := g["fits"]; f.StackFrame != 0 || f.SpillStores != 0 || f.Registers == 0 || f.Registers > 32 {
				t.Fatalf("fits = %+v, want a few registers and no stack", f)
			}
			if s := g["spill"]; s.SpillStores == 0 || s.SpillLoads == 0 || s.StackFrame == 0 || s.Registers > 64 {
				t.Fatalf("spill = %+v, want spills at 64 registers or fewer", s)
			}

			tu.Budgets = g
			if _, err := Check(tu, res); err != nil {
				t.Fatalf("golden budgets: %v", err)
			}

			// The spill kernel exceeds a budget of 64 registers and no
			// spills, and fits meets it.
			tu.Budgets = map[string]Budget{
				"fits":         {Registers: 32, Opcodes: []string{"FFMA"}},
				"spill":        {Registers: 64},
				"probe_helper": g["probe_helper"],
				"_Z6helperfi":  g["_Z6helperfi"],
			}
			_, err := Check(tu, res)
			wantErrs(t, err, "spill: ", "bytes spill stores", "bytes spill loads", "bytes stack frame")
			if strings.Contains(errString(err), "fits:") {
				t.Errorf("fits failed its budget: %v", err)
			}
		})
	}
}

func TestCheckViolations(t *testing.T) {
	tu, res := compileControl(t, "sm_121a", true)
	g := golden(t, tu, res)
	with := func(name string, edit func(*Budget)) map[string]Budget {
		m := map[string]Budget{}
		for k, v := range g {
			m[k] = v
		}
		b := m[name]
		edit(&b)
		m[name] = b
		return m
	}
	for _, tt := range []struct {
		name    string
		budgets map[string]Budget
		time    time.Duration
		want    string
	}{
		{"registers", with("fits", func(b *Budget) { b.Registers-- }), 0, "fits: "},
		{"stack", with("spill", func(b *Budget) { b.StackFrame-- }), 0, "bytes stack frame"},
		{"spill_stores", with("spill", func(b *Budget) { b.SpillStores-- }), 0, "bytes spill stores"},
		{"spill_loads", with("spill", func(b *Budget) { b.SpillLoads-- }), 0, "bytes spill loads"},
		{"probe_stack", with("probe_helper", func(b *Budget) { b.StackFrame-- }), 0, "probe_helper: "},
		{"device_opcodes", with("_Z6helperfi", func(b *Budget) { b.Opcodes = []string{"FFMA"} }), 0, "_Z6helperfi: opcodes budgeted for a device function"},
		{"probe_opcodes", with("probe_helper", func(b *Budget) { b.Opcodes = []string{"HMMA"} }), 0, "probe_helper: sass"},
		{"missing_opcode", with("fits", func(b *Budget) { b.Opcodes = []string{"HMMA"} }), 0, "fits: sass"},
		{"unbudgeted_entry", func() map[string]Budget { m := with("fits", func(*Budget) {}); delete(m, "spill"); return m }(), 0, "spill: no budget"},
		{"uncompiled_budget", with("nothere", func(*Budget) {}), 0, "nothere: budgeted but not compiled"},
		{"compile_time", g, time.Nanosecond, "compile time"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tu.Budgets, tu.CompileTime = tt.budgets, tt.time
			_, err := Check(tu, res)
			wantErrs(t, err, tt.want)
		})
	}
	tu.Budgets, tu.CompileTime = g, time.Hour
	if _, err := Check(tu, res); err != nil {
		t.Fatalf("golden budgets with an hour to compile: %v", err)
	}
}

// TestProbeCompilesHelper checks that helper, which no kernel calls, is
// compiled only through its probe.
func TestProbeCompilesHelper(t *testing.T) {
	tu, res := compileControl(t, "sm_121a", false)
	g := golden(t, tu, res)
	if _, ok := g["_Z6helperfi"]; ok {
		t.Fatalf("helper compiled without its probe: %v", g)
	}
	tu.Budgets = map[string]Budget{"fits": g["fits"], "spill": g["spill"], "_Z6helperfi": {StackFrame: 128}}
	_, err := Check(tu, res)
	wantErrs(t, err, "_Z6helperfi: budgeted but not compiled")
}

// TestCheckDeviceFunction checks a device function's own budget, with
// ptxas -v lines shaped as 13.5 prints them for a function that spills.
func TestCheckDeviceFunction(t *testing.T) {
	res := &Result{Arch: "sm_121a", PTXAS: []byte(`ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function 'k' for 'sm_121a'
ptxas info    : Function properties for k
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 8 registers, used 0 barriers
ptxas info    : Function properties for _Z1hv
    64 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
`)}
	tu := &TU{Arch: "sm_121a", Budgets: map[string]Budget{"k": {Registers: 8}}}
	if _, err := Check(tu, res); err != nil {
		t.Fatalf("unbudgeted device function: %v", err)
	}
	tu.Budgets["_Z1hv"] = Budget{StackFrame: 64, SpillStores: 8}
	_, err := Check(tu, res)
	wantErrs(t, err, "_Z1hv: 8 bytes spill loads, budget 0")
	if strings.Contains(err.Error(), "stack") || strings.Contains(err.Error(), "stores") {
		t.Errorf("Check = %v, want only the spill loads over budget", err)
	}
}

func TestCheckReport(t *testing.T) {
	for _, tt := range []struct {
		name  string
		ptxas string
		want  string
	}{
		{"smem", `ptxas info    : Compiling entry function 'k' for 'sm_121a'
ptxas info    : Function properties for k
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 8 registers, used 1 barriers, 512 bytes smem
`, "k: 512 bytes smem, budget 0"},
		{"arch", `ptxas info    : Compiling entry function 'k' for 'sm_90a'
ptxas info    : Function properties for k
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 8 registers, used 0 barriers
`, `k: compiled for "sm_90a", want sm_121a`},
		{"error", `ptxas fatal   : Unresolved extern function '_Z1gv'
`, "ptxas: Unresolved extern function"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tu := &TU{Arch: "sm_121a", Budgets: map[string]Budget{"k": {Registers: 8}}}
			_, err := Check(tu, &Result{Arch: "sm_121a", PTXAS: []byte(tt.ptxas)})
			wantErrs(t, err, tt.want)
		})
	}
}

func TestCompileCacheKey(t *testing.T) {
	tc := replay(t)
	for _, tt := range []struct {
		name string
		edit func(*TU)
	}{
		{"flags", func(tu *TU) { tu.Flags = append(tu.Flags, "-lineinfo") }},
		{"source", func(tu *TU) { tu.Source = append(tu.Source, '\n') }},
		{"arch", func(tu *TU) { tu.Arch = "sm_100a" }},
		{"probe", func(tu *TU) { tu.Probes[0].Body += " " }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tu := controlTU(t, "sm_121a", true)
			tt.edit(tu)
			if res, err := tc.Compile(context.Background(), tu); !errors.Is(err, ErrNoToolchain) {
				t.Fatalf("Compile = %v, %v; want a cache miss", res, err)
			}
		})
	}
	other := *tc
	other.Toolkit += " (other)"
	if _, err := other.Compile(context.Background(), controlTU(t, "sm_121a", true)); !errors.Is(err, ErrNoToolchain) {
		t.Fatalf("Compile with another toolkit = %v, want a cache miss", err)
	}
}

func TestCompileRejectsTU(t *testing.T) {
	tc := replay(t)
	for _, tt := range []struct {
		name string
		tu   TU
	}{
		{"no_arch", TU{}},
		{"virtual_arch", TU{Arch: "compute_90"}},
		{"probe_name", TU{Arch: "sm_90", Probes: []Probe{{Name: "a b"}}}},
		{"probe_twice", TU{Arch: "sm_90", Probes: []Probe{{Name: "p"}, {Name: "p"}}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := tc.Compile(context.Background(), &tt.tu); err == nil || errors.Is(err, ErrNoToolchain) {
				t.Fatalf("Compile = %v, want a TU error", err)
			}
		})
	}
}

func TestCacheEntryKeyMismatch(t *testing.T) {
	entries, err := filepath.Glob(filepath.Join(controlsCensus, "*.json"))
	if err != nil || len(entries) != 3*len(controlArchs) {
		t.Fatalf("controlsCensus entries %v, %v; want %d", entries, err, 3*len(controlArchs))
	}
	// Every entry but the first is replaced by the first, under its own name.
	data, err := os.ReadFile(entries[0])
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	for _, e := range entries[1:] {
		if err := os.WriteFile(filepath.Join(dir, filepath.Base(e)), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	tc := replay(t)
	tc.Cache = dir
	refused := 0
	for _, arch := range controlArchs {
		for _, probe := range []bool{false, true} {
			_, err := tc.Compile(context.Background(), controlTU(t, arch, probe))
			switch {
			case err == nil:
				t.Errorf("%s probe=%v: Compile read a mislabeled entry", arch, probe)
			case !errors.Is(err, ErrNoToolchain):
				refused++
			}
		}
	}
	for _, arch := range controlArchs {
		_, err := tc.Compile(context.Background(), smemTU(t, arch))
		switch {
		case err == nil:
			t.Errorf("%s smem: Compile read a mislabeled entry", arch)
		case !errors.Is(err, ErrNoToolchain):
			refused++
		}
	}
	if refused != len(entries)-1 {
		t.Errorf("refused %d mislabeled entries, want %d", refused, len(entries)-1)
	}
}

func errString(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

func wantErrs(t *testing.T, err error, want ...string) {
	t.Helper()
	if err == nil {
		t.Fatalf("Check = nil, want an error containing %q", want)
	}
	for _, w := range want {
		if !strings.Contains(err.Error(), w) {
			t.Errorf("Check = %v, want an error containing %q", err, w)
		}
	}
}

// TestSourceDigest checks that the text compiled for a TU without probes
// is its Source byte for byte, so Result.Source is the caller's digest of
// it, and that probes are separated from a Source with no final newline.
func TestSourceDigest(t *testing.T) {
	tests := []struct {
		name string
		tu   TU
		want string
	}{
		{"no newline", TU{Source: []byte("__global__ void k() {}")}, "__global__ void k() {}"},
		{"newline", TU{Source: []byte("__global__ void k() {}\n")}, "__global__ void k() {}\n"},
		{"probe", TU{Source: []byte("__device__ int f() { return 1; }"), Probes: []Probe{{Name: "p", Params: "int *o", Body: "*o = f();"}}},
			"__device__ int f() { return 1; }\n"},
	}
	for _, tt := range tests {
		got, err := tt.tu.source()
		if err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		if !bytes.HasPrefix(got, []byte(tt.want)) || len(tt.tu.Probes) == 0 && string(got) != tt.want {
			t.Errorf("%s: source() = %q, want %q", tt.name, got, tt.want)
		}
	}
}
