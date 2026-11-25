package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func TestClassifyOverlayKernelFamilies(t *testing.T) {
	tests := []struct {
		name string
		want string
	}{
		{"tcgen05_fa4_fwd_bf16", "attention"},
		{"tcgen05_fa4_decode_sm100_hd128", "attention"},
		{"tcgen05_fa4", "attention"},
		{"fa4_prefill_bf16", "attention"},
		{"moe_bf16_w13_kernel", "moe"},
		{"moe_bf16_gemm_tcgen05", "moe"},
		{"moe_lowbs_slots_w2", "moe"},
		{"moe_lowbs_slots_gemm_bf16", "moe"},
		{"fused_dual_res_rmsnorm_bf16", "norm"},
		{"fused_dual_res_rmsnorm", "norm"},
		{"fused_dual_res_rms_norm_fp16", "norm"},
	}
	for _, tc := range tests {
		got := classifyKernelFamily("kernel", tc.name)
		if got == "other" {
			t.Errorf("classifyKernelFamily(%q) fell back to \"other\", want %q", tc.name, tc.want)
		}
		if got != tc.want {
			t.Errorf("classifyKernelFamily(%q) = %q, want %q", tc.name, got, tc.want)
		}
	}

	// Verify built-in default ops and delta ops also classify the overlays.
	defRules, err := readOpRules(defaultOps)
	if err != nil {
		t.Fatalf("readOpRules(default): %v", err)
	}
	deltaRules, err := loadDeltaOpRules("")
	if err != nil {
		t.Fatalf("loadDeltaOpRules: %v", err)
	}
	opTests := []struct {
		name      string
		wantDef   string
		wantDelta string
	}{
		{"tcgen05_fa4_fwd_bf16", "attention", "attention_decode"},
		{"moe_bf16_w13_kernel", "moe", "moe"},
		{"moe_lowbs_slots_w2", "moe", "moe"},
		{"fused_dual_res_rmsnorm_bf16", "layernorm", "rmsnorm"},
	}
	for _, tc := range opTests {
		key := opKey(tc.name, false)
		if got, _ := defRules.kernelOp(key); got != tc.wantDef {
			t.Errorf("defaultops %q -> %q, want %q", tc.name, got, tc.wantDef)
		}
		if got, _ := deltaRules.kernelOp(key); got != tc.wantDelta {
			t.Errorf("ops_default %q -> %q, want %q", tc.name, got, tc.wantDelta)
		}
	}
}

// TestMissingWorkOverlayKernelsNoFalseAlarm verifies that swapping stock
// attention, MoE, and RMSNorm kernels for GB300 overlay kernels
// (tcgen05_fa4*, moe_bf16_*, moe_lowbs_slots*, fused_dual_res_rmsnorm*)
// with matching per-step launch counts produces zero missing-work warnings
// and zero "other" classifications.
func TestMissingWorkOverlayKernelsNoFalseAlarm(t *testing.T) {
	buildRecs := func(attnName string, moeNames []string, normName string) ([]rec, uint64) {
		var recs []rec
		at := uint64(1000)
		for i := 0; i < 20; i++ {
			recs = append(recs,
				rec{subtype: "kernel", name: normName, start: at, end: at + 10_000},
				rec{subtype: "kernel", name: attnName, start: at + 10_000, end: at + 60_000},
				rec{subtype: "kernel", name: moeNames[i%len(moeNames)], start: at + 60_000, end: at + 120_000},
				rec{subtype: "kernel", name: "ncclDevKernel_AllReduce_Sum_bf16", start: at + 120_000, end: at + 150_000},
			)
			at += 150_000
		}
		return recs, at + 100
	}

	baseRecs, baseStop := buildRecs("flash_attn_fwd_bf16", []string{"fused_moe_kernel_bf16"}, "rmsnorm_bf16_kernel")
	candRecs, candStop := buildRecs("tcgen05_fa4_fwd_bf16", []string{"moe_bf16_w13_gemm", "moe_lowbs_slots_w2"}, "fused_dual_res_rmsnorm_bf16")

	baseCap := compareCapture(baseRecs, phaseStatus(1000, baseStop))
	candCap := compareCapture(candRecs, phaseStatus(1000, candStop))

	c, err := compareCaptures(baseCap, candCap, nil, nil, compareOptions{phase: -1})
	if err != nil {
		t.Fatalf("compareCaptures: %v", err)
	}
	if len(c.MissingWork) != 0 {
		t.Errorf("overlay kernels triggered false missing-work: %+v", c.MissingWork)
	}
	for _, d := range c.FamilyCountDiff {
		if d.Family == "other" {
			t.Errorf("unexpected \"other\" family row: %+v", d)
		}
		if d.DeltaPerStep != 0 {
			t.Errorf("family %q shifted: %+v", d.Family, d)
		}
	}

	dir := t.TempDir()
	basePath := writeSyntheticCaptureFile(t, dir, "base.pprof", baseCap)
	candPath := writeSyntheticCaptureFile(t, dir, "cand.pprof", candCap)

	report := &advise.Report{}
	if err := adviseAgainstBase(report, candCap, candPath, adviseOptions{base: basePath, phase: -1}, cudaprof.Limits{}); err != nil {
		t.Fatalf("adviseAgainstBase: %v", err)
	}
	for _, item := range report.Items {
		if item.Rule == "missing-work" {
			t.Errorf("advise -base triggered false missing-work on overlay kernels: %+v", item)
		}
	}
}

func TestFamilyMapCLIAndEnvWiring(t *testing.T) {
	dir := t.TempDir()

	// Base uses stock flash_attn_fwd_bf16; candidate uses an unknown future
	// overlay kernel name "nv_future_overlay_x42_bf16" that built-in rules
	// classify as "other".
	makeAttnRecs := func(attnName string) ([]rec, uint64) {
		var recs []rec
		at := uint64(1000)
		for i := 0; i < 10; i++ {
			recs = append(recs,
				rec{subtype: "kernel", name: "cutlass_gemm_bf16", start: at, end: at + 40_000},
				rec{subtype: "kernel", name: attnName, start: at + 40_000, end: at + 90_000},
			)
			at += 90_000
		}
		return recs, at + 100
	}

	baseRecs, baseStop := makeAttnRecs("flash_attn_fwd_bf16")
	candRecs, candStop := makeAttnRecs("nv_future_overlay_x42_bf16")
	baseCap := compareCapture(baseRecs, phaseStatus(1000, baseStop))
	candCap := compareCapture(candRecs, phaseStatus(1000, candStop))
	basePath := writeSyntheticCaptureFile(t, dir, "base.pprof", baseCap)
	candPath := writeSyntheticCaptureFile(t, dir, "cand.pprof", candCap)

	mapPath := filepath.Join(dir, "extra_families.tsv")
	mapBody := "# extra overlay rules\n\nnv_future_overlay_*\tattention\n"
	if err := os.WriteFile(mapPath, []byte(mapBody), 0o644); err != nil {
		t.Fatal(err)
	}
	badMapPath := filepath.Join(dir, "bad.tsv")
	if err := os.WriteFile(badMapPath, []byte("no_tab_here attention\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	// 1. Without family map, compare triggers missing-work on attention.
	t.Setenv(advise.EnvFamilyMap, "")
	var outNoMap bytes.Buffer
	if err := runCompareCommand([]string{"-json", basePath, candPath}, &outNoMap); err != nil {
		t.Fatalf("compare without family-map: %v", err)
	}
	var cNoMap Comparison
	if err := json.Unmarshal(outNoMap.Bytes(), &cNoMap); err != nil {
		t.Fatalf("unmarshal compare JSON: %v", err)
	}
	if len(cNoMap.MissingWork) == 0 {
		t.Fatalf("expected missing-work without family-map, got none")
	}

	// 2. With -family-map flag, compare has 0 missing-work and no "other" row.
	var outFlag bytes.Buffer
	if err := runCompareCommand([]string{"-json", "-family-map", mapPath, basePath, candPath}, &outFlag); err != nil {
		t.Fatalf("compare -family-map: %v", err)
	}
	var cFlag Comparison
	if err := json.Unmarshal(outFlag.Bytes(), &cFlag); err != nil {
		t.Fatalf("unmarshal compare -family-map JSON: %v", err)
	}
	if len(cFlag.MissingWork) != 0 {
		t.Errorf("compare -family-map triggered missing-work: %+v", cFlag.MissingWork)
	}
	for _, d := range cFlag.FamilyCountDiff {
		if d.Family == "other" {
			t.Errorf("compare -family-map still had \"other\" row: %+v", d)
		}
	}

	// 3. With CUDAPROF_FAMILY_MAP env fallback (no flag), compare also succeeds cleanly.
	t.Setenv(advise.EnvFamilyMap, mapPath)
	var outEnv bytes.Buffer
	if err := runCompareCommand([]string{"-json", basePath, candPath}, &outEnv); err != nil {
		t.Fatalf("compare with CUDAPROF_FAMILY_MAP: %v", err)
	}
	var cEnv Comparison
	if err := json.Unmarshal(outEnv.Bytes(), &cEnv); err != nil {
		t.Fatalf("unmarshal compare env JSON: %v", err)
	}
	if len(cEnv.MissingWork) != 0 {
		t.Errorf("compare with CUDAPROF_FAMILY_MAP triggered missing-work: %+v", cEnv.MissingWork)
	}

	// 4. Malformed TSV produces a clear error in compare, advise, and report.
	t.Setenv(advise.EnvFamilyMap, "")
	if err := runCompareCommand([]string{"-family-map", badMapPath, basePath, candPath}, &bytes.Buffer{}); err == nil {
		t.Errorf("compare accepted malformed -family-map")
	}
	if err := runAdviseCommand([]string{"-family-map", badMapPath, candPath}); err == nil {
		t.Errorf("advise accepted malformed -family-map")
	}
	if err := runReportCommand([]string{"-share", "-family-map", badMapPath, candPath}, &bytes.Buffer{}, &bytes.Buffer{}); err == nil {
		t.Errorf("report accepted malformed -family-map")
	}

	// 5. advise -family-map flag parsing and adviseAgainstBase wiring.
	advOpts, err := parseAdviseArgs([]string{"-family-map", mapPath, "-base", basePath, candPath})
	if err != nil {
		t.Fatalf("parseAdviseArgs: %v", err)
	}
	if advOpts.familyMapPath != mapPath {
		t.Errorf("advOpts.familyMapPath = %q, want %q", advOpts.familyMapPath, mapPath)
	}
	if _, err := parseAdviseArgs([]string{"-family-map=", candPath}); err == nil {
		t.Errorf("parseAdviseArgs accepted empty -family-map")
	}
	fm, err := advise.ReadFamilyMap(mapPath)
	if err != nil {
		t.Fatal(err)
	}
	advOpts.familyMap = fm
	advRep := &advise.Report{}
	if err := adviseAgainstBase(advRep, candCap, candPath, advOpts, cudaprof.Limits{}); err != nil {
		t.Fatalf("adviseAgainstBase with familyMap: %v", err)
	}
	for _, item := range advRep.Items {
		if item.Rule == "missing-work" {
			t.Errorf("adviseAgainstBase with familyMap triggered missing-work: %+v", item)
		}
	}

	// 6. report -share -family-map classifies custom overlay kernel as attention.
	rep, err := buildShareReport(shareReportInput{
		Ranks:     []shareRankInput{{Name: "cand", Path: candPath, Capture: candCap}},
		FamilyMap: fm,
	})
	if err != nil {
		t.Fatalf("buildShareReport: %v", err)
	}
	foundAttn := false
	for _, row := range rep.Families {
		if row.Family == "attention" && row.Count == 10 {
			foundAttn = true
		}
		if row.Family == "other" {
			t.Errorf("buildShareReport with FamilyMap still has \"other\" row: %+v", row)
		}
	}
	if !foundAttn {
		t.Errorf("buildShareReport with FamilyMap missing attention(10) row: %+v", rep.Families)
	}

	var htmlOut bytes.Buffer
	if err := runReportCommand([]string{"-share", "-family-map", mapPath, candPath}, &htmlOut, &bytes.Buffer{}); err != nil {
		t.Fatalf("runReportCommand -share -family-map: %v", err)
	}
	if !strings.Contains(htmlOut.String(), "attention") {
		t.Errorf("report HTML missing attention family")
	}
}
