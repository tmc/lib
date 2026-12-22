package sancheck

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestFindBinaryRejectsStaleUsrBin(t *testing.T) {
	t.Parallel()
	getenv := func(string) string { return "" }
	stat := func(string) (os.FileInfo, error) { return nil, os.ErrNotExist }
	lookPath := func(string) (string, error) { return "/usr/bin/compute-sanitizer", nil }

	_, err := findBinaryWith(getenv, stat, lookPath, []string{"/usr/local/cuda/bin/compute-sanitizer"})
	if err == nil || !strings.Contains(err.Error(), "refusing stale") {
		t.Fatalf("findBinaryWith = %v, want stale /usr/bin rejection", err)
	}
}

func TestFindBinaryPrefersToolkit(t *testing.T) {
	t.Parallel()
	const toolkit = "/opt/cuda/bin/compute-sanitizer"
	getenv := func(string) string { return "" }
	stat := func(p string) (os.FileInfo, error) {
		if p == toolkit {
			return nil, nil
		}
		return nil, os.ErrNotExist
	}
	lookPath := func(string) (string, error) { return "/usr/bin/compute-sanitizer", nil }

	candidates := []string{"/usr/local/cuda/bin/compute-sanitizer", toolkit}
	got, err := findBinaryWith(getenv, stat, lookPath, candidates)
	if err != nil {
		t.Fatalf("findBinaryWith: %v", err)
	}
	if got != toolkit {
		t.Fatalf("got %q, want %s", got, toolkit)
	}
}

func TestParseOutput(t *testing.T) {
	t.Parallel()
	raw := `========= COMPUTE-SANITIZER
========= Invalid __global__ read of size 4 bytes
=========     at 0x10 in plant_global_oob(const float *, float *, int)
=========     by thread (63,0,0) in block (0,0,0)
=========     Address 0x7f00000100 is out of bounds
========= ERROR SUMMARY: 1 error
`
	n, findings := ParseOutput(raw)
	if n != 1 {
		t.Fatalf("errCount = %d, want 1", n)
	}
	if len(findings) != 1 {
		t.Fatalf("len(findings) = %d, want 1 (%+v)", len(findings), findings)
	}
	if !strings.Contains(findings[0].Headline, "Invalid __global__ read") {
		t.Fatalf("headline = %q", findings[0].Headline)
	}

	cleanLeak := `========= COMPUTE-SANITIZER
========= LEAK SUMMARY: 0 bytes leaked in 0 allocations
========= ERROR SUMMARY: 0 errors
`
	if n2, f2 := ParseOutput(cleanLeak); n2 != 0 || len(f2) != 0 {
		t.Fatalf("clean leak summary parsed as n=%d findings=%+v, want 0, empty", n2, f2)
	}
}

func TestCrossCheckStaticDetectsProverSoundnessBug(t *testing.T) {
	t.Parallel()
	proof := StaticProofSummary{
		Kernel:        "foo_kernel",
		SharedProved:  true,
		BarrierProved: true,
	}
	entries := []Entry{
		{
			Kernel:      "foo_kernel",
			Tool:        ToolMemcheck,
			ShapeSource: "edge",
			Shape:       map[string]int{"n": 65},
			Verdict:     receipt.Fail,
			ErrorCount:  1,
			Findings: []Finding{
				{Severity: "error", Headline: "Invalid __shared__ read of size 4 bytes"},
			},
		},
		{
			Kernel:      "foo_kernel",
			Tool:        ToolSynccheck,
			ShapeSource: "edge",
			Shape:       map[string]int{"n": 65},
			Verdict:     receipt.Fail,
			ErrorCount:  1,
			Findings: []Finding{
				{Severity: "error", Headline: "Barrier error detected. Divergent thread(s) in block"},
			},
		},
	}

	bugs := CrossCheckStatic(proof, entries)
	if len(bugs) != 2 {
		t.Fatalf("got %d soundness bugs, want 2: %+v", len(bugs), bugs)
	}
	for _, b := range bugs {
		if b.Code != "PROVER_SOUNDNESS_BUG" {
			t.Errorf("code = %q, want PROVER_SOUNDNESS_BUG", b.Code)
		}
	}
}

func TestReceiptWriteJSON(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	path := filepath.Join(dir, "receipt.json")
	r := &Receipt{
		Format:         FormatVersion,
		CreatedAt:      time.Now().UTC().Format(time.RFC3339),
		Verdict:        receipt.Pass,
		DriverVersion:  "580.173.02",
		TargetSM:       "sm_121a",
		KernelsChecked: 1,
		KernelsTotal:   1,
		Entries: []Entry{
			{
				Kernel:      "shortconv_bf16",
				Tool:        ToolSanpatch,
				ToolVersion: "sanpatch",
				ShapeSource: "edge",
				Shape:       map[string]int{"channels": 129, "taps": 4},
				Verdict:     receipt.Pass,
			},
		},
	}
	if err := r.WriteJSON(path); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	var got Receipt
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if got.Format != FormatVersion || got.KernelsChecked != 1 || len(got.Entries) != 1 {
		t.Fatalf("unexpected round-trip receipt: %+v", got)
	}
}

func TestPlantedCasesCoverAllTools(t *testing.T) {
	t.Parallel()
	seen := make(map[Tool]bool)
	for _, c := range PlantedCases() {
		if !strings.Contains(PlantedSource, c.Kernel) {
			t.Errorf("PlantedSource missing kernel %q", c.Kernel)
		}
		for _, tool := range c.Tools {
			seen[tool] = true
		}
	}
	for _, want := range append(ExternalTools(), ToolSanpatch) {
		if !seen[want] {
			t.Errorf("PlantedCases does not cover tool %q", want)
		}
	}
}

func TestParseToolsAndWantKernel(t *testing.T) {
	t.Parallel()
	tools, err := ParseTools("sanpatch,memcheck,initcheck")
	if err != nil {
		t.Fatalf("ParseTools: %v", err)
	}
	if len(tools) != 3 || tools[0] != ToolSanpatch || tools[1] != ToolMemcheck || tools[2] != ToolInitcheck {
		t.Fatalf("unexpected tools: %v", tools)
	}
	if _, err := ParseTools("bogus"); err == nil {
		t.Fatalf("expected error for bogus tool")
	}

	env := func(m map[string]string) func(string) string {
		return func(k string) string { return m[k] }
	}
	if !wantKernelWith(env(nil), "shortconv_bf16", "shortconv_bf16") {
		t.Fatalf("empty env should select kernel")
	}
	if !wantKernelWith(env(map[string]string{"SANCHECK_KERNELS": "shortconv_bf16,SampleRows"}), "SampleRows", "SampleRows") {
		t.Fatalf("SANCHECK_KERNELS should select SampleRows")
	}
	if wantKernelWith(env(map[string]string{"SANCHECK_KERNELS": "shortconv_bf16,SampleRows"}), "pd_capture", "paralleldraft") {
		t.Fatalf("SANCHECK_KERNELS should exclude pd_capture")
	}
	if !wantKernelWith(env(map[string]string{"SANCHECK_FILTER": "paralleldraft"}), "pd_capture", "paralleldraft") {
		t.Fatalf("SANCHECK_FILTER should select family member")
	}
}
