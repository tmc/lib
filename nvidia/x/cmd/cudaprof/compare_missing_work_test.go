package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func buildMissingWorkRecs(allReduceCount int, allReduceDur uint64, gemmCount int, gemmDur uint64) ([]rec, uint64) {
	var recs []rec
	at := uint64(1000)
	for i := 0; i < gemmCount; i++ {
		recs = append(recs, rec{
			subtype: "kernel",
			name:    "cutlass_gemm_bf16",
			start:   at,
			end:     at + gemmDur,
		})
		at += gemmDur
		if i < allReduceCount {
			recs = append(recs, rec{
				subtype: "kernel",
				name:    "ncclDevKernel_AllReduce_Sum_bf16",
				start:   at,
				end:     at + allReduceDur,
			})
			at += allReduceDur
		}
	}
	for i := gemmCount; i < allReduceCount; i++ {
		recs = append(recs, rec{
			subtype: "kernel",
			name:    "ncclDevKernel_AllReduce_Sum_bf16",
			start:   at,
			end:     at + allReduceDur,
		})
		at += allReduceDur
	}
	return recs, at + 100
}

func writeSyntheticCaptureFile(t *testing.T, dir, name string, cap *cudaprof.Capture) string {
	t.Helper()
	path := filepath.Join(dir, name)
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create capture %s: %v", name, err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatalf("write capture %s: %v", name, err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close capture %s: %v", name, err)
	}
	return path
}

// TestMissingWorkDroppedAllReduce simulates the TP4 MoE overlay bug where
// 19 of 40 all_reduce launches/step are silently dropped, making the candidate
// appear ~10% faster. Both cudaprof compare and cudaprof advise -base must
// emit a SeverityReadFirst "missing-work" finding naming the dropped counts
// and kernel.
func TestMissingWorkDroppedAllReduce(t *testing.T) {
	// Base: 40 GEMMs (900 us) + 40 all_reduce (100 us) = 40.0 ms.
	baseRecs, baseStop := buildMissingWorkRecs(40, 100_000, 40, 900_000)
	// Target: 40 GEMMs (847.5 us) + 21 all_reduce (100 us) = 36.0 ms (~10% faster).
	targetRecs, targetStop := buildMissingWorkRecs(21, 100_000, 40, 847_500)

	baseCap := compareCapture(baseRecs, phaseStatus(1000, baseStop))
	targetCap := compareCapture(targetRecs, phaseStatus(1000, targetStop))

	// 1. cudaprof compare
	c, err := compareCaptures(baseCap, targetCap, nil, nil, compareOptions{phase: -1})
	if err != nil {
		t.Fatalf("compareCaptures: %v", err)
	}

	var commDelta *FamilyCountDelta
	var gemmDelta *FamilyCountDelta
	for i := range c.FamilyCountDiff {
		d := &c.FamilyCountDiff[i]
		switch d.Family {
		case "comm":
			commDelta = d
		case "gemm":
			gemmDelta = d
		}
	}
	if commDelta == nil {
		t.Fatalf("FamilyCountDiff missing comm row: %+v", c.FamilyCountDiff)
	}
	if commDelta.BaseCount != 40 || commDelta.TargetCount != 21 ||
		commDelta.BasePerStep != 40 || commDelta.TargetPerStep != 21 ||
		commDelta.DeltaPerStep != -19 || commDelta.DeltaPct != -47.5 {
		t.Errorf("comm FamilyCountDelta = %+v, want 40 -> 21 (-19, -47.5%%)", *commDelta)
	}
	if gemmDelta == nil || gemmDelta.BaseCount != 40 || gemmDelta.TargetCount != 40 || gemmDelta.DeltaPerStep != 0 {
		t.Errorf("gemm FamilyCountDelta = %+v, want 40 -> 40 (0)", gemmDelta)
	}

	if len(c.MissingWork) == 0 {
		t.Fatalf("compareCaptures emitted no missing-work finding; want SeverityReadFirst")
	}
	mw := c.MissingWork[0]
	if mw.Rule != "missing-work" {
		t.Errorf("Rule = %q, want %q", mw.Rule, "missing-work")
	}
	if mw.Severity != advise.SeverityReadFirst {
		t.Errorf("Severity = %q, want %q", mw.Severity, advise.SeverityReadFirst)
	}
	for _, want := range []string{
		"comm: 40 -> 21 launches/step (-19, -47.5%)",
		"ncclDevKernel_AllReduce_Sum_bf16",
		"speedup",
	} {
		if !strings.Contains(mw.Finding, want) {
			t.Errorf("compare missing-work finding lacks %q:\n%s", want, mw.Finding)
		}
	}

	// Verify JSON output includes family_count_diff and missing_work.
	rawJSON, err := json.Marshal(c)
	if err != nil {
		t.Fatalf("marshal comparison: %v", err)
	}
	if !strings.Contains(string(rawJSON), `"family_count_diff"`) || !strings.Contains(string(rawJSON), `"missing-work"`) {
		t.Errorf("compare JSON missing family_count_diff or missing-work:\n%s", rawJSON)
	}

	// Verify text output renders the Read first warning and family count table.
	var textOut bytes.Buffer
	if err := c.write(&textOut); err != nil {
		t.Fatalf("c.write: %v", err)
	}
	for _, want := range []string{
		"missing-work",
		"ncclDevKernel_AllReduce_Sum_bf16",
		"per-step kernel counts by family",
		"comm",
	} {
		if !strings.Contains(textOut.String(), want) {
			t.Errorf("compare text output lacks %q:\n%s", want, textOut.String())
		}
	}

	// 2. cudaprof advise -base
	dir := t.TempDir()
	basePath := writeSyntheticCaptureFile(t, dir, "base.pprof", baseCap)
	targetPath := writeSyntheticCaptureFile(t, dir, "target.pprof", targetCap)

	report := &advise.Report{}
	opts := adviseOptions{base: basePath, phase: -1}
	if err := adviseAgainstBase(report, targetCap, targetPath, opts, cudaprof.Limits{}); err != nil {
		t.Fatalf("adviseAgainstBase: %v", err)
	}
	if len(report.Items) == 0 {
		t.Fatalf("adviseAgainstBase produced no items; want missing-work")
	}
	if report.Items[0].Rule != "missing-work" || report.Items[0].Severity != advise.SeverityReadFirst {
		t.Fatalf("top advise item = {Rule:%q Severity:%q}, want missing-work Read first", report.Items[0].Rule, report.Items[0].Severity)
	}
	md := report.MarkdownWithLimit(0)
	for _, want := range []string{
		"## Read first",
		"comm: 40 -> 21 launches/step (-19, -47.5%)",
		"ncclDevKernel_AllReduce_Sum_bf16",
		"per-step kernel counts by family",
	} {
		if !strings.Contains(md, want) {
			t.Errorf("advise -base markdown lacks %q:\n%s", want, md)
		}
	}
}

// TestMissingWorkCleanFasterCandidateNoTrigger verifies that a genuinely
// faster candidate with identical collective and compute launch counts does
// NOT trigger "missing-work".
func TestMissingWorkCleanFasterCandidateNoTrigger(t *testing.T) {
	baseRecs, baseStop := buildMissingWorkRecs(40, 100_000, 40, 900_000)
	targetRecs, targetStop := buildMissingWorkRecs(40, 90_000, 40, 810_000)

	baseCap := compareCapture(baseRecs, phaseStatus(1000, baseStop))
	targetCap := compareCapture(targetRecs, phaseStatus(1000, targetStop))

	c, err := compareCaptures(baseCap, targetCap, nil, nil, compareOptions{phase: -1})
	if err != nil {
		t.Fatalf("compareCaptures: %v", err)
	}
	if len(c.MissingWork) != 0 {
		t.Errorf("clean faster candidate triggered missing-work: %+v", c.MissingWork)
	}
	if len(c.FamilyCountDiff) < 2 {
		t.Errorf("FamilyCountDiff = %+v, want comm and gemm rows", c.FamilyCountDiff)
	}

	dir := t.TempDir()
	basePath := writeSyntheticCaptureFile(t, dir, "base.pprof", baseCap)
	targetPath := writeSyntheticCaptureFile(t, dir, "target.pprof", targetCap)

	report := &advise.Report{}
	if err := adviseAgainstBase(report, targetCap, targetPath, adviseOptions{base: basePath, phase: -1}, cudaprof.Limits{}); err != nil {
		t.Fatalf("adviseAgainstBase: %v", err)
	}
	for _, item := range report.Items {
		if item.Rule == "missing-work" {
			t.Errorf("clean faster candidate triggered missing-work in advise -base: %+v", item)
		}
	}
}

// TestMissingWorkCollectiveBytesDrop verifies that a drop in collective bytes
// per step (even when launch/transfer counts stay identical) triggers
// "missing-work".
func TestMissingWorkCollectiveBytesDrop(t *testing.T) {
	makeRecs := func(bytesPerTransfer uint64) ([]rec, uint64) {
		var recs []rec
		at := uint64(1000)
		for i := 0; i < 10; i++ {
			recs = append(recs, rec{subtype: "kernel", name: "cutlass_gemm_bf16", start: at, end: at + 100_000})
			at += 100_000
			recs = append(recs, rec{
				subtype:  "memcpy",
				name:     "peer_p2p_copy",
				start:    at,
				end:      at + 20_000,
				bytes:    bytesPerTransfer,
				copyKind: uint8(cupti.ActivityMemcpyKindPtop),
			})
			at += 20_000
		}
		return recs, at + 100
	}

	baseRecs, baseStop := makeRecs(1 << 20)
	targetRecs, targetStop := makeRecs(512 << 10)
	c, err := compareCaptures(
		compareCapture(baseRecs, phaseStatus(1000, baseStop)),
		compareCapture(targetRecs, phaseStatus(1000, targetStop)),
		nil, nil, compareOptions{phase: -1},
	)
	if err != nil {
		t.Fatalf("compareCaptures: %v", err)
	}
	var commDelta *FamilyCountDelta
	for i := range c.FamilyCountDiff {
		if c.FamilyCountDiff[i].Family == "comm" {
			commDelta = &c.FamilyCountDiff[i]
		}
	}
	if commDelta == nil || commDelta.BaseCommBytes != 10<<20 || commDelta.TargetCommBytes != 5<<20 {
		t.Fatalf("commDelta = %+v, want BaseCommBytes=%d TargetCommBytes=%d", commDelta, 10<<20, 5<<20)
	}
	if len(c.MissingWork) == 0 || c.MissingWork[0].Rule != "missing-work" || c.MissingWork[0].Severity != advise.SeverityReadFirst {
		t.Fatalf("MissingWork = %+v, want SeverityReadFirst missing-work for collective bytes drop", c.MissingWork)
	}
	if !strings.Contains(c.MissingWork[0].Finding, "bytes/step") {
		t.Errorf("finding does not mention collective bytes/step drop:\n%s", c.MissingWork[0].Finding)
	}
}

// TestMissingWorkComputeFamilyDrop verifies that a >=20% drop in a major
// compute family (gemm, attention, moe) triggers missing-work, while a smaller
// drop (<20%) does not.
func TestMissingWorkComputeFamilyDrop(t *testing.T) {
	makeRecs := func(attnCount int) ([]rec, uint64) {
		var recs []rec
		at := uint64(1000)
		for i := 0; i < 20; i++ {
			recs = append(recs, rec{subtype: "kernel", name: "cutlass_gemm_bf16", start: at, end: at + 50_000})
			at += 50_000
		}
		for i := 0; i < attnCount; i++ {
			recs = append(recs, rec{subtype: "kernel", name: "flash_attn_fwd_bf16", start: at, end: at + 50_000})
			at += 50_000
		}
		return recs, at + 100
	}

	baseRecs, baseStop := makeRecs(20)
	baseCap := compareCapture(baseRecs, phaseStatus(1000, baseStop))

	// 25% drop (20 -> 15): must trigger.
	dropRecs, dropStop := makeRecs(15)
	cDrop, err := compareCaptures(baseCap, compareCapture(dropRecs, phaseStatus(1000, dropStop)), nil, nil, compareOptions{phase: -1})
	if err != nil {
		t.Fatalf("compareCaptures drop: %v", err)
	}
	if len(cDrop.MissingWork) == 0 || cDrop.MissingWork[0].Rule != "missing-work" {
		t.Fatalf("25%% attention drop did not trigger missing-work: %+v", cDrop.MissingWork)
	}
	if !strings.Contains(cDrop.MissingWork[0].Finding, "attention: 20 -> 15 launches/step (-5, -25.0%)") ||
		!strings.Contains(cDrop.MissingWork[0].Finding, "flash_attn_fwd_bf16") {
		t.Errorf("unexpected compute missing-work finding:\n%s", cDrop.MissingWork[0].Finding)
	}

	// 10% drop (20 -> 18): below 20% threshold, must NOT trigger.
	smallRecs, smallStop := makeRecs(18)
	cSmall, err := compareCaptures(baseCap, compareCapture(smallRecs, phaseStatus(1000, smallStop)), nil, nil, compareOptions{phase: -1})
	if err != nil {
		t.Fatalf("compareCaptures small drop: %v", err)
	}
	if len(cSmall.MissingWork) != 0 {
		t.Errorf("10%% attention drop unexpectedly triggered missing-work: %+v", cSmall.MissingWork)
	}
}

// TestMissingWorkPerStepNormalization verifies that different total step
// counts are normalized per step before comparing family launch counts.
func TestMissingWorkPerStepNormalization(t *testing.T) {
	// Base: 2 steps, 80 all_reduce total = 40/step.
	baseRecs, baseStop := buildMissingWorkRecs(80, 100_000, 80, 500_000)
	// Target equal: 3 steps, 120 all_reduce total = 40/step (no drop!).
	eqRecs, eqStop := buildMissingWorkRecs(120, 100_000, 120, 450_000)

	baseCap := compareCapture(baseRecs, phaseStatus(1000, baseStop))
	eqCap := compareCapture(eqRecs, phaseStatus(1000, eqStop))

	bSide, err := measureCompareSide(baseCap, nil, nil, compareOptions{phase: -1, perStep: "2"})
	if err != nil {
		t.Fatal(err)
	}
	tSide, err := measureCompareSide(eqCap, nil, nil, compareOptions{phase: -1, perStep: "3"})
	if err != nil {
		t.Fatal(err)
	}
	cEq, err := compareSides(bSide, tSide, nil, nil, compareOptions{phase: -1})
	if err != nil {
		t.Fatal(err)
	}
	if len(cEq.MissingWork) != 0 {
		t.Errorf("same per-step count (40/step across 2 vs 3 steps) triggered missing-work: %+v", cEq.MissingWork)
	}

	// Target dropped: 3 steps, 63 all_reduce total = 21/step.
	dropRecs, dropStop := buildMissingWorkRecs(63, 100_000, 120, 450_000)
	tDropSide, err := measureCompareSide(compareCapture(dropRecs, phaseStatus(1000, dropStop)), nil, nil, compareOptions{phase: -1, perStep: "3"})
	if err != nil {
		t.Fatal(err)
	}
	cDrop, err := compareSides(bSide, tDropSide, nil, nil, compareOptions{phase: -1})
	if err != nil {
		t.Fatal(err)
	}
	if len(cDrop.MissingWork) == 0 || !strings.Contains(cDrop.MissingWork[0].Finding, "comm: 40 -> 21 launches/step (-19, -47.5%)") {
		t.Errorf("per-step drop missing expected finding: %+v", cDrop.MissingWork)
	}
}

// TestMissingWorkSteadyDeltaPath verifies that adviseSteadyDeltaAgainstBase
// detects missing-work on multi-step DeltaCaptureRuns and ranks it Read first.
func TestMissingWorkSteadyDeltaPath(t *testing.T) {
	makeRun := func(path string, wallMS float64, arPerStep int) *DeltaCaptureRun {
		var winRecs []deltaStepRecord
		var at int64 = 1000
		for i := 0; i < 40; i++ {
			winRecs = append(winRecs, deltaStepRecord{
				act: deltaActivity{
					Activity: timeline.Activity{Subtype: "kernel", Name: "cutlass_gemm_bf16", Start: at, End: at + 50_000},
				},
				start: at, end: at + 50_000,
			})
			at += 50_000
		}
		for i := 0; i < arPerStep; i++ {
			winRecs = append(winRecs, deltaStepRecord{
				act: deltaActivity{
					Activity: timeline.Activity{Subtype: "kernel", Name: "custom_all_reduce_tp4", Start: at, End: at + 50_000},
				},
				start: at, end: at + 50_000,
			})
			at += 50_000
		}
		step := deltaStep{Class: "steady_decode", Wall: int64(wallMS * 1e6), Busy: int64(wallMS * 1e6), WinRecords: winRecs}
		return &DeltaCaptureRun{
			CapturePath:         path,
			Engine:              "sglang",
			DecodeStep:          DeltaDecodeStep{Steps: 2, WallMS: wallMS, BusyMS: wallMS, Ops: map[string]float64{"other": wallMS}},
			steps:               []deltaStep{step, step},
			steadyDecodeIndices: []int{0, 1},
		}
	}

	baseRun := makeRun("base.pprof", 40.0, 40)
	targetRun := makeRun("cand.pprof", 36.0, 21)
	rules, err := loadDeltaOpRules("")
	if err != nil {
		t.Fatal(err)
	}
	report := &advise.Report{}
	adviseSteadyDeltaAgainstBaseWithMap(report, baseRun, targetRun, rules, nil)

	if len(report.Items) == 0 || report.Items[0].Rule != "missing-work" || report.Items[0].Severity != advise.SeverityReadFirst {
		t.Fatalf("top item = %+v, want missing-work SeverityReadFirst", report.Items)
	}
	if !strings.Contains(report.Items[0].Finding, "custom_all_reduce_tp4") ||
		!strings.Contains(report.Items[0].Finding, "comm: 40 -> 21 launches/step (-19, -47.5%)") {
		t.Errorf("finding = %s", report.Items[0].Finding)
	}
	md := report.MarkdownWithLimit(0)
	if !strings.Contains(md, "per-step kernel counts by family") {
		t.Errorf("steady delta markdown lacks family count diff:\n%s", md)
	}
}
