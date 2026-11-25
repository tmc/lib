package advise

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestParseFamilyMap(t *testing.T) {
	input := strings.Join([]string{
		"# Overlay kernel overrides",
		"",
		"  # indented comment",
		"my_overlay_attn*\tattention",
		"custom_moe_?\tMOE",
		"fused_res_norm\tnorm",
		"vendor::ns::kernel_v2*\tgemm",
	}, "\n")

	fm, err := ParseFamilyMap(strings.NewReader(input))
	if err != nil {
		t.Fatalf("ParseFamilyMap: %v", err)
	}
	if len(fm.Rules) != 4 {
		t.Fatalf("len(Rules) = %d, want 4", len(fm.Rules))
	}

	tests := []struct {
		name   string
		want   string
		wantOK bool
	}{
		{"my_overlay_attn_bf16_sm100", "attention", true},
		{"MY_OVERLAY_ATTN", "attention", true},
		{"custom_moe_1", "moe", true},
		{"custom_moe_12", "", false},
		{"prefix_fused_res_norm_suffix", "norm", true},
		{"vendor::ns::kernel_v2_fp8", "gemm", true},
		{"unmatched_kernel", "", false},
	}
	for _, tc := range tests {
		got, ok := fm.Lookup(tc.name)
		if ok != tc.wantOK || got != tc.want {
			t.Errorf("Lookup(%q) = (%q, %v), want (%q, %v)", tc.name, got, ok, tc.want, tc.wantOK)
		}
	}
}

func TestParseFamilyMapErrors(t *testing.T) {
	cases := []struct {
		name  string
		input string
	}{
		{"missing tab", "tcgen05_fa4* attention\n"},
		{"too many tabs", "tcgen05_fa4*\tattention\textra\n"},
		{"empty pattern", "\tattention\n"},
		{"empty family", "tcgen05_fa4*\t\n"},
		{"space in family", "tcgen05_fa4*\tmy attention\n"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ParseFamilyMap(strings.NewReader(tc.input)); err == nil {
				t.Fatalf("ParseFamilyMap(%q) succeeded, want error", tc.input)
			}
		})
	}
}

func TestReadAndResolveFamilyMap(t *testing.T) {
	if fm, err := ReadFamilyMap(""); err != nil || fm != nil {
		t.Fatalf("ReadFamilyMap(\"\") = (%v, %v), want (nil, nil)", fm, err)
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "families.tsv")
	if err := os.WriteFile(path, []byte("# comment\noverlay_x*\tattention\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Setenv(EnvFamilyMap, path)
	if got := ResolveFamilyMapPath(""); got != path {
		t.Errorf("ResolveFamilyMapPath(\"\") = %q, want %q", got, path)
	}
	if got := ResolveFamilyMapPath("/explicit/path.tsv"); got != "/explicit/path.tsv" {
		t.Errorf("ResolveFamilyMapPath(explicit) = %q, want /explicit/path.tsv", got)
	}

	fm, err := ReadFamilyMap(path)
	if err != nil {
		t.Fatalf("ReadFamilyMap: %v", err)
	}
	if fam, ok := fm.Lookup("overlay_x_bf16"); !ok || fam != "attention" {
		t.Errorf("Lookup(overlay_x_bf16) = (%q, %v), want (attention, true)", fam, ok)
	}
}

func TestOverlayKernelsFleetAndClassify(t *testing.T) {
	tests := []struct {
		name     string
		wantCls  string
		wantNorm bool
		wantElem bool
	}{
		{"tcgen05_fa4_fwd_bf16", "attention", false, false},
		{"tcgen05_fa4_decode_sm100", "attention", false, false},
		{"moe_bf16_w13_gemm", "moe", false, false},
		{"moe_lowbs_slots_w2", "moe", false, false},
		{"fused_dual_res_rmsnorm_bf16", "elementwise", true, false},
	}
	for _, tc := range tests {
		ev := timeline.Event{Subtype: "kernel", Name: tc.name}
		if got := fleetKernelClass(ev); got != tc.wantCls {
			t.Errorf("fleetKernelClass(%q) = %q, want %q", tc.name, got, tc.wantCls)
		}
		if got := isNormKernel(tc.name); got != tc.wantNorm {
			t.Errorf("isNormKernel(%q) = %v, want %v", tc.name, got, tc.wantNorm)
		}
		if got := isElementwise(ev); got != tc.wantElem {
			t.Errorf("isElementwise(%q) = %v, want %v", tc.name, got, tc.wantElem)
		}
	}

	// Verify FamilyMap overrides built-in fleetKernelClass.
	fm, err := ParseFamilyMap(strings.NewReader("mystery_overlay_*\tattention\n"))
	if err != nil {
		t.Fatal(err)
	}
	ev := timeline.Event{Subtype: "kernel", Name: "mystery_overlay_v1"}
	if got := fleetKernelClass(ev); got != "other" {
		t.Fatalf("fleetKernelClass(mystery_overlay_v1) = %q, want other", got)
	}
	if got := fleetKernelClassWithMap(ev, fm); got != "attention" {
		t.Errorf("fleetKernelClassWithMap(mystery_overlay_v1) = %q, want attention", got)
	}
}
