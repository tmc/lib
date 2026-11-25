package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func TestCalibrateCommandRegistered(t *testing.T) {
	c, ok := lookupCommand("calibrate")
	if !ok || c.name != "calibrate" {
		t.Fatalf("lookupCommand(calibrate) = (%+v, %v), want registered", c, ok)
	}
}

func TestCalibrateCLI_RecordAndReport(t *testing.T) {
	dir := t.TempDir()
	ledger := filepath.Join(dir, "cal.jsonl")

	// 1. Record a single-cause verdict using -before/-after.
	var out bytes.Buffer
	err := runCalibrateCommand([]string{
		"record",
		"-ledger", ledger,
		"-rule", "gpr-cliff",
		"-predicted", "20",
		"-before", "100",
		"-after", "80",
		"-arch", "sm_103a",
		"-kernel", "gemm_k",
		"-verdict", "v-single-1",
	}, &out)
	if err != nil {
		t.Fatalf("calibrate record single: %v", err)
	}
	if !strings.Contains(out.String(), "recorded single calibration verdict v-single-1") {
		t.Errorf("unexpected single record output: %q", out.String())
	}

	// 2. Record a joint multi-cause verdict using comma-separated -rules and -speedup.
	out.Reset()
	err = runCalibrateCommand([]string{
		"record",
		"-ledger", ledger,
		"-rules", "no-tma-utmaldg,narrow-ldg-loads",
		"-predicted", "50",
		"-speedup", "4.0",
		"-arch", "sm_103a",
		"-kernel", "tile_k",
		"-verdict", "v-joint-1",
	}, &out)
	if err != nil {
		t.Fatalf("calibrate record joint: %v", err)
	}
	if !strings.Contains(out.String(), "recorded joint calibration verdict v-joint-1") {
		t.Errorf("unexpected joint record output: %q", out.String())
	}

	// 3. Report in text table format.
	out.Reset()
	if err := runCalibrateCommand([]string{"report", "-ledger", ledger, "-arch", "sm_103a"}, &out); err != nil {
		t.Fatalf("calibrate report table: %v", err)
	}
	table := out.String()
	for _, want := range []string{"RULE", "SAMPLES", "DISTINCT_KERNELS", "HIT_RATE", "MEDIAN_RATIO", "JOINT_SAMPLES", "gpr-cliff", "no-tma-utmaldg", "wave-quantization"} {
		if !strings.Contains(table, want) {
			t.Errorf("calibrate report missing %q:\n%s", want, table)
		}
	}

	// 4. Report in JSON format and verify joint sample separation.
	out.Reset()
	if err := runCalibrateCommand([]string{"report", "-ledger", ledger, "-arch", "sm_103a", "-json"}, &out); err != nil {
		t.Fatalf("calibrate report json: %v", err)
	}
	var summaries []advise.RuleCalibration
	if err := json.Unmarshal(out.Bytes(), &summaries); err != nil {
		t.Fatalf("unmarshal calibrate report json: %v\n%s", err, out.String())
	}
	byRule := make(map[string]advise.RuleCalibration, len(summaries))
	for _, s := range summaries {
		byRule[s.RuleID] = s
	}
	if got := byRule["no-tma-utmaldg"]; got.Samples != 0 || got.JointSamples != 2 {
		t.Errorf("no-tma-utmaldg = %+v, want Samples=0 JointSamples=2 (seed + user joint)", got)
	}
	if got := byRule["gpr-cliff"]; got.Samples != 1 || got.DistinctKernels != 1 || got.Hits != 1 || got.JointSamples != 0 {
		t.Errorf("gpr-cliff = %+v, want Samples=1 DistinctKernels=1 Hits=1 JointSamples=0", got)
	}
}

func TestAdviseCalibrationFlagsAndExecution(t *testing.T) {
	dir := t.TempDir()
	ledger := filepath.Join(dir, "cal.jsonl")

	opts, err := parseAdviseArgs([]string{"-calibration-ledger", ledger, "-no-calibration", "capture.pprof"})
	if err != nil {
		t.Fatalf("parseAdviseArgs: %v", err)
	}
	if opts.calibrationLedger != ledger || !opts.noCalibration {
		t.Errorf("opts = (%q, %v), want (%q, true)", opts.calibrationLedger, opts.noCalibration, ledger)
	}

	// Seed a user ledger with a single-cause verdict for warp-mma-tcgen05 and
	// run `cudaprof advise --format=json -calibration-ledger <ledger>` on the
	// existing sm_103a tensor SASS fixture.
	if err := advise.AppendCalibrationEntry(ledger, advise.CalibrationEntry{
		RuleID:           "warp-mma-tcgen05",
		VerdictID:        "cli-test-v1",
		TargetArch:       "sm_103a",
		PredictedGainPct: 30.0,
		MeasuredGainPct:  30.0,
	}); err != nil {
		t.Fatalf("AppendCalibrationEntry: %v", err)
	}

	fixtureDir := filepath.Join("..", "..", "obs", "cudaprof", "advise", "testdata", "tensor")
	sassPath := filepath.Join(fixtureDir, "gemm.sm_103a.sass")
	ptxasPath := filepath.Join(fixtureDir, "gemm.sm_103a.ptxas.txt")
	out := captureStdout(t, func() error {
		return runAdviseCommand([]string{"--format=json", "-calibration-ledger", ledger, sassPath, ptxasPath})
	})
	var rep advise.Report
	if err := json.Unmarshal([]byte(out), &rep); err != nil {
		t.Fatalf("unmarshal advise json: %v\n%s", err, out)
	}
	if len(rep.Items) == 0 {
		t.Fatalf("expected findings from %s", sassPath)
	}
	// Check warp-mma-tcgen05 either as top-level item or folded under kernel-patterns.
	var sawWarpMMA bool
	checkItem := func(it advise.Item) {
		if it.Rule != "warp-mma-tcgen05" {
			return
		}
		sawWarpMMA = true
		if it.PredictedGainPct <= 0 {
			t.Errorf("warp-mma-tcgen05 PredictedGainPct = %v, want > 0", it.PredictedGainPct)
		}
		if it.Calibration == nil || it.Calibration.Samples != 2 || it.Calibration.JointSamples != 1 {
			t.Errorf("warp-mma-tcgen05 Calibration = %+v, want Samples=2 JointSamples=1", it.Calibration)
		}
	}
	for _, it := range rep.Items {
		checkItem(it)
		for _, p := range it.Patterns {
			checkItem(p)
		}
	}
	if !sawWarpMMA {
		t.Errorf("expected warp-mma-tcgen05 finding in %s; got %d items", sassPath, len(rep.Items))
	}

	// With -no-calibration, RuleCalibration and Item.Calibration must be empty.
	outNoCal := captureStdout(t, func() error {
		return runAdviseCommand([]string{"--format=json", "-no-calibration", sassPath, ptxasPath})
	})
	var repNoCal advise.Report
	if err := json.Unmarshal([]byte(outNoCal), &repNoCal); err != nil {
		t.Fatalf("unmarshal advise -no-calibration json: %v", err)
	}
	if len(repNoCal.RuleCalibration) != 0 {
		t.Errorf("-no-calibration produced RuleCalibration: %+v", repNoCal.RuleCalibration)
	}
}

func TestCalibrateIngestDeduplicatesScoreABBA(t *testing.T) {
	dir := t.TempDir()
	verdict := filepath.Join(dir, "verdict.json")
	ledger := filepath.Join(dir, "calibration.jsonl")
	data := []byte(`{"result":{"verdict":"PASS","outcome":"faster","median_speedup_pct":12,"mean_speedup_pct":8,"device_arch":"sm_90"}}`)
	if err := os.WriteFile(verdict, data, 0600); err != nil {
		t.Fatal(err)
	}
	args := []string{"ingest", "-ledger", ledger, "-verdict", verdict, "-rule", "spill", "-kernel", "test_kernel"}
	var out bytes.Buffer
	for range 2 {
		if err := runCalibrateCommand(args, &out); err != nil {
			t.Fatal(err)
		}
	}
	body, err := os.ReadFile(ledger)
	if err != nil {
		t.Fatal(err)
	}
	var entry advise.CalibrationEntry
	if err := json.Unmarshal(body, &entry); err != nil {
		t.Fatalf("expected one ledger row: %v", err)
	}
	if entry.MeasuredGainPct != 12 || entry.RuleID != "spill" || entry.Kernel != "test_kernel" ||
		!strings.Contains(out.String(), "already recorded") {
		t.Fatalf("entry = %+v; output = %q", entry, out.String())
	}
}
