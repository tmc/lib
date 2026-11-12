package cudaoccupancy_test

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudalayout"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
	"github.com/tmc/lib/nvidia/x/cudasass"
	"github.com/tmc/lib/nvidia/x/cudashared"
)

// control returns the resources and SASS of a kernel in the recorded
// controls of testdata/hierarchy, compiled for arch.
func control(t *testing.T, arch, name string) (*cudaoccupancy.KernelResource, *cudasass.Function) {
	t.Helper()
	hexText, err := os.ReadFile("testdata/hierarchy/control." + arch + ".cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(hexText)))
	if err != nil {
		t.Fatal(err)
	}
	kernels, err := cudaoccupancy.InspectCubin(cubin)
	if err != nil {
		t.Fatal(err)
	}
	var k *cudaoccupancy.KernelResource
	for i := range kernels {
		if kernels[i].Name == name {
			k = &kernels[i]
		}
	}
	if k == nil {
		t.Fatalf("%s: no kernel %s in CUBIN", arch, name)
	}
	f, err := os.Open("testdata/hierarchy/control." + arch + ".sass")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	d, err := cudasass.Parse(f)
	if err != nil {
		t.Fatal(err)
	}
	fn := d.Function(name)
	if fn == nil {
		t.Fatalf("%s: no function %s in SASS", arch, name)
	}
	return k, fn
}

func build(t *testing.T, in cudaoccupancy.HierarchyInput) *cudaoccupancy.Hierarchy {
	t.Helper()
	h, err := cudaoccupancy.BuildHierarchy(in)
	if err != nil {
		t.Fatalf("BuildHierarchy: %v", err)
	}
	return h
}

func detail(t *testing.T, l *cudaoccupancy.HierarchyLevel, name string) cudaoccupancy.Cell {
	t.Helper()
	for _, c := range l.Details {
		if c.Name == name {
			return c
		}
	}
	t.Fatalf("%s has no detail %q", l.Level, name)
	return cudaoccupancy.Cell{}
}

var (
	registers    = cudalayout.LevelRegister
	shared       = cudalayout.LevelShared
	tensorMemory = cudalayout.LevelTensorMemory
	l2           = cudalayout.LevelL2
	dram         = cudalayout.LevelDRAM
)

// TestHierarchyBasis checks each basis in a case where it is the only
// correct answer.
func TestHierarchyBasis(t *testing.T) {
	q8, _ := control(t, "sm_121a", "shared_small")
	umma, uses := control(t, "sm_100a", "tmem_used")
	counters := map[string]float64{
		"lts__t_bytes.sum":                           4096,
		"lts__t_sectors_srcunit_tex_lookup_miss.sum": 64,
		"gpu__time_duration.sum":                     1000,
	}
	for _, tt := range []struct {
		name  string
		in    cudaoccupancy.HierarchyInput
		cell  func(*cudaoccupancy.Hierarchy) cudaoccupancy.Cell
		basis cudaoccupancy.Basis
		value float64
	}{
		{
			name:  "measured L2 bytes",
			in:    cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_121", Counters: counters},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(l2).Moved },
			basis: cudaoccupancy.Measured, value: 4096,
		},
		{
			name:  "measured unified-memory bytes",
			in:    cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_121", Counters: counters},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(dram).Moved },
			basis: cudaoccupancy.Measured, value: 64 * 32,
		},
		{
			name:  "probed register file",
			in:    cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_121a"},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(registers).Capacity },
			basis: cudaoccupancy.Probed, value: 65536,
		},
		{
			name:  "probed L2 size",
			in:    cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_121"},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(l2).Capacity },
			basis: cudaoccupancy.Probed, value: 24 << 20,
		},
		{
			name:  "compiled registers per CTA",
			in:    cudaoccupancy.HierarchyInput{Name: q8.Name, Arch: "sm_121", Kernel: q8, Launch: &cudaoccupancy.Launch{Threads: 256, Source: "test"}},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(registers).Declared },
			basis: cudaoccupancy.Compiled, value: float64(8 * roundUp(q8.Registers*32, 256)),
		},
		{
			name:  "compiled absence of tensor memory",
			in:    cudaoccupancy.HierarchyInput{Name: "tmem_unused", Arch: "sm_100a", SASS: sassOf(t, "sm_100a", "tmem_unused")},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(tensorMemory).Declared },
			basis: cudaoccupancy.Compiled, value: 0,
		},
		{
			name: "planned tensor memory",
			in: cudaoccupancy.HierarchyInput{Name: umma.Name, Arch: "sm_100a", Kernel: umma, SASS: uses,
				TMEM: []cudaoccupancy.TMEMRegion{{Name: "acc", Offset: 0, Columns: 32}}},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(tensorMemory).Declared },
			basis: cudaoccupancy.Planned, value: 32,
		},
		{
			name:  "planned shared from launch over compiled static",
			in:    cudaoccupancy.HierarchyInput{Name: q8.Name, Arch: "sm_121", Kernel: q8, Launch: &cudaoccupancy.Launch{Threads: 256, DynamicShared: 4096, Source: "test"}},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(shared).Declared },
			basis: cudaoccupancy.Planned, value: float64(q8.StaticSharedMem + 4096),
		},
		{
			name:  "table shared capacity of an unprobed device",
			in:    cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_100a"},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(shared).Capacity },
			basis: cudaoccupancy.Table, value: 233472,
		},
		{
			name:  "table bandwidth makes the ceiling share a table value",
			in:    cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_121", Counters: counters},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return detail(t, h.Level(dram), "ceiling_pct") },
			basis: cudaoccupancy.Table, value: 64 * 32 / 1000.0 / 273 * 100,
		},
		{
			name: "measured ceiling share",
			in: cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_121", Counters: counters,
				MemoryCeiling: &cudaoccupancy.MemoryCeiling{GBps: 238, Source: "stream on the GB10 host"}},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return detail(t, h.Level(dram), "ceiling_pct") },
			basis: cudaoccupancy.Measured, value: 64 * 32 / 1000.0 / 238 * 100,
		},
		{
			name:  "unavailable tensor memory size of a kernel that uses it",
			in:    cudaoccupancy.HierarchyInput{Name: umma.Name, Arch: "sm_100a", Kernel: umma, SASS: uses},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(tensorMemory).Declared },
			basis: cudaoccupancy.Unavailable,
		},
		{
			name: "unavailable hit rate without its counter",
			in: cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_121",
				Counters: map[string]float64{"lts__t_bytes.sum": 4096}},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return detail(t, h.Level(l2), "hit_rate") },
			basis: cudaoccupancy.Unavailable,
		},
		{
			name:  "unavailable capacity of a device absent from the table",
			in:    cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_99"},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(shared).Capacity },
			basis: cudaoccupancy.Unavailable,
		},
		{
			name:  "unavailable registers without a launch",
			in:    cudaoccupancy.HierarchyInput{Name: q8.Name, Arch: "sm_121", Kernel: q8},
			cell:  func(h *cudaoccupancy.Hierarchy) cudaoccupancy.Cell { return h.Level(registers).Declared },
			basis: cudaoccupancy.Unavailable,
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := tt.cell(build(t, tt.in))
			if got.Basis != tt.basis || got.Value != tt.value {
				t.Errorf("got %v %s (%s %s), want %v %s", got.Value, got.Basis, got.Source, got.Reason, tt.value, tt.basis)
			}
		})
	}
}

func sassOf(t *testing.T, arch, name string) *cudasass.Function {
	_, fn := control(t, arch, name)
	return fn
}

func roundUp(x, unit int) int { return (x + unit - 1) / unit * unit }

// TestHierarchyTensorMemoryUse checks that a kernel with tcgen05
// instructions is never shown as holding no Tensor Memory.
func TestHierarchyTensorMemoryUse(t *testing.T) {
	k, fn := control(t, "sm_100a", "tmem_used")
	h := build(t, cudaoccupancy.HierarchyInput{Name: k.Name, Arch: "sm_100a", Kernel: k, SASS: fn})
	l := h.Level(tensorMemory)
	if l.Use != "used" {
		t.Errorf("use = %q, want used", l.Use)
	}
	if l.Declared.Known() {
		t.Errorf("declared = %v %s, want unavailable", l.Declared.Value, l.Declared.Basis)
	}
	if !strings.Contains(l.Declared.Reason, "used, size unavailable") {
		t.Errorf("reason = %q", l.Declared.Reason)
	}
	for name, want := range map[string]float64{"store_from_registers": 1, "load_to_registers": 1} {
		if c := detail(t, l, name); c.Value != want || c.Basis != cudaoccupancy.Compiled {
			t.Errorf("%s = %v %s, want %v compiled", name, c.Value, c.Basis, want)
		}
	}
	if c := h.Level(tensorMemory).Capacity; c.Value != 512 || c.Basis != cudaoccupancy.Table {
		t.Errorf("capacity = %v %s, want 512 table", c.Value, c.Basis)
	}
}

// TestHierarchyTensorMemoryAllocOnly checks that a kernel that allocates
// Tensor Memory and never moves data through it still reads as using it.
func TestHierarchyTensorMemoryAllocOnly(t *testing.T) {
	k, fn := control(t, "sm_100a", "tmem_alloc_only")
	h := build(t, cudaoccupancy.HierarchyInput{Name: k.Name, Arch: "sm_100a", Kernel: k, SASS: fn})
	l := h.Level(tensorMemory)
	if l.Use != "used" || l.Declared.Known() {
		t.Errorf("use = %q, declared = %v %s; want used, unavailable", l.Use, l.Declared.Value, l.Declared.Basis)
	}
	// ptxas 13.5 writes two FIND_AND_SET for the alloc and one AND for the dealloc.
	for name, want := range map[string]float64{"alloc": 3, "store_from_registers": 0, "load_to_registers": 0} {
		if c := detail(t, l, name); c.Value != want {
			t.Errorf("%s = %v, want %v", name, c.Value, want)
		}
	}
}

// TestHierarchyUnknownDevice checks that no level of a device absent from
// the tables reports a capacity.
func TestHierarchyUnknownDevice(t *testing.T) {
	h := build(t, cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_99"})
	for _, l := range h.Levels {
		if l.Capacity.Known() {
			t.Errorf("%s capacity = %v %s, want unavailable", l.Level, l.Capacity.Value, l.Capacity.Basis)
		}
	}
}

// TestHierarchyLevels checks that every record has every level, in order,
// whatever its inputs hold.
func TestHierarchyLevels(t *testing.T) {
	want := []string{"Register", "Shared", "TensorMemory", "L2", "DRAM"}
	for _, in := range []cudaoccupancy.HierarchyInput{
		{Name: "k", Arch: "sm_121"},
		{Name: "k", Arch: "sm_99"},
		{Name: "k", Arch: "sm_100a", Counters: map[string]float64{}},
	} {
		h := build(t, in)
		var got []string
		for _, l := range h.Levels {
			got = append(got, l.Level)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: levels %v, want %v", in.Arch, got, want)
		}
	}
	h := build(t, cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_121"})
	h.Levels = append(h.Levels[:2], h.Levels[3:]...)
	if err := h.Validate(); err == nil {
		t.Error("Validate accepted a record without Tensor Memory")
	}
}

// TestHierarchyValidateRefusesDefaults checks that a cell cannot hold a
// value without a source, or be unavailable with a value.
func TestHierarchyValidateRefusesDefaults(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(*cudaoccupancy.Hierarchy)
	}{
		{"measured without source", func(h *cudaoccupancy.Hierarchy) {
			h.Levels[3].Moved = cudaoccupancy.Cell{Value: 1, Basis: cudaoccupancy.Measured}
		}},
		{"unavailable with value", func(h *cudaoccupancy.Hierarchy) {
			h.Levels[3].Moved = cudaoccupancy.Cell{Value: 1, Basis: cudaoccupancy.Unavailable, Reason: "x"}
		}},
		{"no basis", func(h *cudaoccupancy.Hierarchy) { h.Levels[0].Capacity.Basis = "" }},
		{"levels reordered", func(h *cudaoccupancy.Hierarchy) { h.Levels[3], h.Levels[4] = h.Levels[4], h.Levels[3] }},
		{"schema", func(h *cudaoccupancy.Hierarchy) { h.Schema = 0 }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := build(t, cudaoccupancy.HierarchyInput{Name: "k", Arch: "sm_121"})
			tt.change(h)
			if err := h.Validate(); err == nil {
				t.Fatal("Validate accepted it")
			}
			if _, err := json.Marshal(h); err == nil {
				t.Fatal("Marshal accepted it")
			}
		})
	}
}

// TestHierarchyControls builds the records of kernels compiled to differ in
// one level and checks that their records differ in that level's row and in
// no other. A record that merely formatted its inputs would differ nowhere
// or everywhere.
func TestHierarchyControls(t *testing.T) {
	for _, tt := range []struct {
		arch, a, b string
		differ     cudalayout.StorageLevel
	}{
		{"sm_121a", "shared_small", "shared_large", shared},
		{"sm_100a", "shared_small", "shared_large", shared},
		{"sm_100a", "tmem_unused", "tmem_used", tensorMemory},
		{"sm_100a", "tmem_unused", "tmem_alloc_only", tensorMemory},
	} {
		t.Run(tt.arch+"/"+tt.differ.String(), func(t *testing.T) {
			rec := func(name string) *cudaoccupancy.Hierarchy {
				k, fn := control(t, tt.arch, name)
				h := build(t, cudaoccupancy.HierarchyInput{Name: name, Arch: tt.arch, Kernel: k, SASS: fn,
					Launch: &cudaoccupancy.Launch{Threads: 256, Source: "test"}})
				h.Kernel = ""
				for i := range h.Levels {
					for j := range h.Levels[i].Details {
						// The SASS function name is a source, not a value.
						h.Levels[i].Details[j].Source = strings.ReplaceAll(h.Levels[i].Details[j].Source, name, "")
					}
					h.Levels[i].Declared.Source = strings.ReplaceAll(h.Levels[i].Declared.Source, name, "")
				}
				return h
			}
			a, b := rec(tt.a), rec(tt.b)
			for i := range a.Levels {
				same := reflect.DeepEqual(a.Levels[i], b.Levels[i])
				if a.Levels[i].Level == tt.differ.String() {
					if same {
						t.Errorf("%s: rows are equal", a.Levels[i].Level)
					}
				} else if !same {
					t.Errorf("%s: rows differ:\n%+v\n%+v", a.Levels[i].Level, a.Levels[i], b.Levels[i])
				}
			}
		})
	}
}

// TestHierarchySharedPlan checks that a cudashared plan supplies the
// dynamic bytes and the regions of the shared row.
func TestHierarchySharedPlan(t *testing.T) {
	plan, err := cudashared.NewPlan(cudashared.Limits{StaticMax: 49152, DynamicMax: 101376, TotalMax: 101376, Source: "sm_121"})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range []cudashared.Request{
		{Name: "a", Size: 8192, Alignment: 128, FirstStage: 0, LastStage: 1, Dynamic: true},
		{Name: "b", Size: 8192, Alignment: 128, FirstStage: 2, LastStage: 3, Dynamic: true},
	} {
		if _, err := plan.Add(r); err != nil {
			t.Fatal(err)
		}
	}
	k, _ := control(t, "sm_121a", "shared_small")
	h := build(t, cudaoccupancy.HierarchyInput{Name: k.Name, Arch: "sm_121", Kernel: k, SharedPlan: plan})
	l := h.Level(shared)
	if c := detail(t, l, "dynamic"); c.Basis != cudaoccupancy.Planned || c.Value != float64(plan.DynamicBytes()) {
		t.Errorf("dynamic = %v %s, want %d planned", c.Value, c.Basis, plan.DynamicBytes())
	}
	if len(l.Regions) != 2 || l.Regions[1].FirstStage != 2 {
		t.Errorf("regions = %+v", l.Regions)
	}
	if _, err := cudaoccupancy.BuildHierarchy(cudaoccupancy.HierarchyInput{Name: k.Name, Arch: "sm_121", Kernel: k, SharedPlan: plan,
		Launch: &cudaoccupancy.Launch{Threads: 128, DynamicShared: 1}}); err == nil {
		t.Error("BuildHierarchy accepted a launch that disagrees with the plan")
	}
}

func TestHierarchyJSONRoundTrip(t *testing.T) {
	k, fn := control(t, "sm_100a", "tmem_used")
	h := build(t, cudaoccupancy.HierarchyInput{Name: k.Name, Arch: "sm_100a", Kernel: k, SASS: fn,
		Launch: &cudaoccupancy.Launch{Threads: 128, Source: "test"}})
	data, err := json.Marshal(h)
	if err != nil {
		t.Fatal(err)
	}
	var back cudaoccupancy.Hierarchy
	if err := json.Unmarshal(data, &back); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(*h, back) {
		t.Errorf("round trip changed the record")
	}
	if err := json.Unmarshal(bytes.Replace(data, []byte(`"level":"TensorMemory"`), []byte(`"level":"Tmem"`), 1), &back); err == nil {
		t.Error("Unmarshal accepted an unknown level")
	}
}
