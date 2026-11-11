package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudaview"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudalayout"
	"github.com/tmc/lib/nvidia/x/cudaoccupancy"
)

// The controls recorded by cudaoccupancy: sm_100a kernels that do and do
// not use Tensor Memory.
const controlDir = "../../cudaoccupancy/testdata/hierarchy"

func writeKernelInput(t *testing.T, in map[string]any) string {
	t.Helper()
	data, err := json.Marshal(in)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "input.json")
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestKernelHierarchyCLI(t *testing.T) {
	abs, err := filepath.Abs(controlDir)
	if err != nil {
		t.Fatal(err)
	}
	input := writeKernelInput(t, map[string]any{
		"kernel_name":      "tmem_used",
		"arch":             "sm_100a",
		"cubin":            filepath.Join(abs, "control.sm_100a.cubin.hex"),
		"sass":             filepath.Join(abs, "control.sm_100a.sass"),
		"occupancy_config": map[string]any{"block_size": 128},
		"counters": map[string]float64{
			"lts__t_sectors.sum":     100,
			"dram__bytes.sum":        2048,
			"gpu__time_duration.sum": 1000,
		},
	})

	var text bytes.Buffer
	if err := runKernelCLI([]string{"kernel", "-hierarchy", input}, &text); err != nil {
		t.Fatal(err)
	}
	// Column widths are tabwriter's; compare with spaces collapsed.
	collapsed := regexp.MustCompile(` +`).ReplaceAllString(text.String(), " ")
	for _, want := range []string{
		"TensorMemory 512 columns (table) unavailable [3]",
		"[3] TensorMemory declared: used, size unavailable",
		"L2 unavailable [5] unavailable [6] 3200 bytes (measured)",
		"hit_rate unavailable [7]",
	} {
		if !strings.Contains(collapsed, want) {
			t.Errorf("text lacks %q:\n%s", want, text.String())
		}
	}

	var js bytes.Buffer
	if err := runKernelCLI([]string{"kernel", "-hierarchy", "-json", input}, &js); err != nil {
		t.Fatal(err)
	}
	var h cudaoccupancy.Hierarchy
	if err := json.Unmarshal(js.Bytes(), &h); err != nil {
		t.Fatalf("decode: %v\n%s", err, js.String())
	}
	if c := h.Level(cudalayout.LevelDRAM).Moved; c.Basis != cudaoccupancy.Measured || c.Value != 2048 {
		t.Errorf("DRAM moved = %v %s, want 2048 measured", c.Value, c.Basis)
	}
	if c := h.Level(cudalayout.LevelRegister).Declared; c.Basis != cudaoccupancy.Compiled {
		t.Errorf("registers declared basis = %s, want compiled", c.Basis)
	}
}

// TestKernelHierarchyCLIWithoutCUBIN checks that registers typed into the
// occupancy configuration are not shown as compiled.
func TestKernelHierarchyCLIWithoutCUBIN(t *testing.T) {
	input := writeKernelInput(t, map[string]any{
		"kernel_name":      "k",
		"arch":             "sm_121",
		"occupancy_config": map[string]any{"block_size": 128, "registers_per_thread": 32},
	})
	var js bytes.Buffer
	if err := runKernelCLI([]string{"kernel", "-hierarchy", "-json", input}, &js); err != nil {
		t.Fatal(err)
	}
	var h cudaoccupancy.Hierarchy
	if err := json.Unmarshal(js.Bytes(), &h); err != nil {
		t.Fatal(err)
	}
	if c := h.Level(cudalayout.LevelRegister).Declared; c.Known() {
		t.Errorf("registers declared = %v %s without a CUBIN", c.Value, c.Basis)
	}
	if c := h.Level(cudalayout.LevelL2).Moved; c.Known() || c.Reason != "no counters supplied" {
		t.Errorf("L2 moved = %v %s %q without counters", c.Value, c.Basis, c.Reason)
	}
}

func TestCaptureHierarchiesAndHandler(t *testing.T) {
	hexText, err := os.ReadFile(filepath.Join(controlDir, "control.sm_100a.cubin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	cubin, err := hex.DecodeString(strings.TrimSpace(string(hexText)))
	if err != nil {
		t.Fatal(err)
	}
	sass, err := os.ReadFile(filepath.Join(controlDir, "control.sm_100a.sass"))
	if err != nil {
		t.Fatal(err)
	}
	cap := &cudacapture.Capture{
		Files: map[string][]byte{"k.cubin": cubin},
		Code:  cudacapture.CodeFiles{CUBIN: "k.cubin"},
	}
	recs, diags := captureHierarchies(cap, "sm_100a", string(sass), []string{"tmem_used", "tmem_unused", "absent"})
	if len(diags) != 0 {
		t.Fatalf("diagnostics: %v", diags)
	}
	if _, ok := recs["absent"]; ok {
		t.Error("a record for a kernel the capture does not define")
	}

	data := &cudaview.PipelineViewData{Hierarchy: map[string]json.RawMessage{"tmem_unused": recs["tmem_unused"]}}
	data.Modules = []cudaview.PipelineModule{{ID: "m", Data: &cudaview.PipelineViewData{Hierarchy: map[string]json.RawMessage{"tmem_used": recs["tmem_used"]}}}}
	handler := newPipelineServerHandler(data)
	for _, tt := range []struct {
		name string
		code int
		use  string
	}{
		{"tmem_unused", http.StatusOK, "unused"},
		{"tmem_used", http.StatusOK, "used"},
		{"absent", http.StatusNotFound, ""},
	} {
		req := httptest.NewRequest("GET", "/api/hierarchy?name="+tt.name, nil)
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != tt.code {
			t.Errorf("%s: status %d, want %d", tt.name, rec.Code, tt.code)
			continue
		}
		if tt.code != http.StatusOK {
			continue
		}
		var h cudaoccupancy.Hierarchy
		if err := json.Unmarshal(rec.Body.Bytes(), &h); err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		if got := h.Level(cudalayout.LevelTensorMemory).Use; got != tt.use {
			t.Errorf("%s: use = %q, want %q", tt.name, got, tt.use)
		}
		if h.Level(cudalayout.LevelL2).Moved.Known() {
			t.Errorf("%s: a capture without counters reports L2 traffic", tt.name)
		}
	}

	var page bytes.Buffer
	if err := cudaview.Render(&page, &cudaview.PipelineViewData{Hierarchy: recs}); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`id="hierarchyPanel"`, `"hierarchy":`, "function renderHierarchy"} {
		if !strings.Contains(page.String(), want) {
			t.Errorf("rendered page lacks %s", want)
		}
	}
}
