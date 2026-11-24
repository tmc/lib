package overview

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"math"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"

	"github.com/google/pprof/profile"
)

const testOpsRules = `
# Sample generalized GPU kernel op classification rules
gemm = gemm_mxfp8 + gemm_bf16
"sm100_fp8_gemm"       gemm_mxfp8
^fused_moe_kernel      moe_gemm
flash_fwd|fmha         attention
RMSNorm|rmsnorm        rmsnorm
all_reduce_2shot|all_reduce_1shot allreduce
memcpy_kernel          staging_copy
`

type syntheticSample struct {
	name       string
	durNs      int64
	launches   int64
	launchMode string
	graphID    string
}

func buildSyntheticPprof(t *testing.T, comments []string, samples []syntheticSample) []byte {
	t.Helper()
	p := &profile.Profile{
		SampleType: []*profile.ValueType{
			{Type: "kernel_time", Unit: "nanoseconds"},
			{Type: "activity", Unit: "count"},
		},
		Comments: comments,
	}
	for i, ss := range samples {
		fn := &profile.Function{
			ID:   uint64(i + 1),
			Name: ss.name,
		}
		loc := &profile.Location{
			ID:   uint64(i + 1),
			Line: []profile.Line{{Function: fn}},
		}
		p.Function = append(p.Function, fn)
		p.Location = append(p.Location, loc)

		lbl := map[string][]string{}
		if ss.launchMode != "" {
			lbl["launch_mode"] = []string{ss.launchMode}
		}
		if ss.graphID != "" {
			lbl["graph_id"] = []string{ss.graphID}
		}
		p.Sample = append(p.Sample, &profile.Sample{
			Location: []*profile.Location{loc},
			Value:    []int64{ss.durNs, ss.launches},
			Label:    lbl,
		})
	}
	var buf bytes.Buffer
	if err := p.Write(&buf); err != nil {
		t.Fatalf("profile.Write: %v", err)
	}
	return buf.Bytes()
}

func TestParseOpsRules(t *testing.T) {
	rules, err := ParseOpsRules(testOpsRules)
	if err != nil {
		t.Fatalf("ParseOpsRules: %v", err)
	}
	if len(rules) != 6 {
		t.Fatalf("got %d rules, want 6", len(rules))
	}
	if got := ClassifyKernel("deep::sm100_fp8_gemm", rules); got != "gemm_mxfp8" {
		t.Fatalf("ClassifyKernel(sm100_fp8_gemm) = %q, want gemm_mxfp8", got)
	}
	if got := ClassifyKernel("unknown_custom_kernel", rules); got != UnmatchedOp {
		t.Fatalf("ClassifyKernel(unknown) = %q, want %q", got, UnmatchedOp)
	}

	// Reserved op name and bad regex must fail.
	if _, err := ParseOpsRules("^foo (unmatched)\n"); err == nil {
		t.Fatal("expected error for reserved (unmatched) op")
	}
	if _, err := ParseOpsRules("[invalid_regex gemm\n"); err == nil {
		t.Fatal("expected error for invalid regex")
	}
	if _, err := ParseOpsRules(`"unterminated gemm`); err == nil {
		t.Fatal("expected error for unterminated quoted pattern")
	}
}

func TestSummarizeCompareAndRenderOverviewHTML(t *testing.T) {
	rules, err := ParseOpsRules(testOpsRules)
	if err != nil {
		t.Fatalf("ParseOpsRules: %v", err)
	}

	// Baseline: 10 replays, 2000 us/step wall, 200 launches/step (100 graphed + 100 eager including 250 staging memcpy total).
	// Include a mangled C++ symbol (`_Z11rmsnorm_fwdPKfPf`) to verify demangling + template/param stripping.
	basePprof := buildSyntheticPprof(t,
		[]string{
			"source=baseline_capture.pprof",
			"graph_replay=1:10:20000000:0:0", // 10 replays, 20ms total -> 2000 us/step
		},
		[]syntheticSample{
			{name: "void deep::sm100_fp8_gemm<128, 64>(const void*, void*)", durNs: 10_000_000, launches: 400, launchMode: "graphed", graphID: "1"},
			{name: "fused_moe_kernel", durNs: 5_000_000, launches: 300, launchMode: "graphed", graphID: "1"},
			{name: "flash_fwd_kernel", durNs: 3_000_000, launches: 200, launchMode: "graphed", graphID: "1"},
			{name: "_Z11rmsnorm_fwdPKfPf", durNs: 1_000_000, launches: 100, launchMode: "graphed", graphID: "1"},
			{name: "all_reduce_2shot_pull", durNs: 600_000, launches: 750, launchMode: "eager", graphID: "0"},
			{name: "memcpy_kernel", durNs: 400_000, launches: 250, launchMode: "eager", graphID: "0"},
		},
	)

	// Target: 10 replays, 1000 us/step wall (2.00x speedup), 50 launches/step (4.00x fewer launches), 0 staging memcpy.
	targetPprof := buildSyntheticPprof(t,
		[]string{
			"source=target_capture.pprof",
			"graph_replay=2:10:10000000:0:0", // 10 replays, 10ms total -> 1000 us/step
		},
		[]syntheticSample{
			{name: "void deep::sm100_fp8_gemm<128, 128>(const void*, void*)", durNs: 5_500_000, launches: 200, launchMode: "graphed", graphID: "2"},
			{name: "fused_moe_kernel", durNs: 2_500_000, launches: 150, launchMode: "graphed", graphID: "2"},
			{name: "flash_fwd_kernel", durNs: 1_500_000, launches: 100, launchMode: "graphed", graphID: "2"},
			{name: "_Z11rmsnorm_fwdPKfPf", durNs: 500_000, launches: 50, launchMode: "graphed", graphID: "2"},
		},
	)

	baseSum, err := SummarizePprofWithOptions(basePprof, rules, SummarizeOptions{
		ID:              "baseline",
		Name:            "Baseline Capture",
		Source:          "pprof",
		IncludeAllInOps: true,
	})
	if err != nil {
		t.Fatalf("SummarizePprof(base): %v", err)
	}
	targetSum, err := SummarizePprof(targetPprof, rules)
	if err != nil {
		t.Fatalf("SummarizePprof(target): %v", err)
	}
	targetSum.ID = "candidate"
	targetSum.Name = "Optimized Candidate"

	// Verify 0 unmatched ops on both profiles.
	if len(baseSum.UnmatchedKernels) != 0 {
		t.Fatalf("baseline unmatched kernels = %v, want 0", baseSum.UnmatchedKernels)
	}
	if len(targetSum.UnmatchedKernels) != 0 {
		t.Fatalf("target unmatched kernels = %v, want 0", targetSum.UnmatchedKernels)
	}

	// Verify SHA-256 provenance.
	baseHash := sha256.Sum256(basePprof)
	targetHash := sha256.Sum256(targetPprof)
	if baseSum.SHA256 != hex.EncodeToString(baseHash[:]) {
		t.Fatalf("baseline SHA256 mismatch: got %s", baseSum.SHA256)
	}
	if targetSum.SHA256 != hex.EncodeToString(targetHash[:]) {
		t.Fatalf("target SHA256 mismatch: got %s", targetSum.SHA256)
	}

	// Verify staging memcpy & launch counts.
	if baseSum.StagingMemcpy != 250 || targetSum.StagingMemcpy != 0 {
		t.Fatalf("staging memcpy = (base=%d, target=%d), want (250, 0)", baseSum.StagingMemcpy, targetSum.StagingMemcpy)
	}
	if baseSum.StepLaunches != 200 || targetSum.StepLaunches != 50 {
		t.Fatalf("step launches = (base=%v, target=%v), want (200, 50)", baseSum.StepLaunches, targetSum.StepLaunches)
	}

	// Compare math checks:
	// Baseline IncludeAllInOps: graphWall (20ms) + eager (1ms) = 21ms / 10 = 2100 us/step.
	// Target: 10ms / 10 = 1000 us/step -> SpeedupX = 2.10, LaunchReductionX = 4.00, StagingSaved = 250.
	report := Compare(baseSum, targetSum)
	report.History = []ReloadPoint{
		{Gen: 0, Outcome: "startup", MsPerStep: 2.10, SpeedupX: 1.00, Note: "initial baseline"},
		{Gen: 1, Outcome: "kept", MsPerStep: 1.00, DeltaPrevMs: -1.10, SpeedupX: 2.10, Note: "fused graphed step"},
	}

	if math.Abs(report.SpeedupX-2.10) > 1e-6 {
		t.Fatalf("SpeedupX = %v, want 2.10", report.SpeedupX)
	}
	if math.Abs(report.StepDeltaUs-(-1100.0)) > 1e-6 {
		t.Fatalf("StepDeltaUs = %v, want -1100.0", report.StepDeltaUs)
	}
	if math.Abs(report.LaunchReductionX-4.00) > 1e-6 {
		t.Fatalf("LaunchReductionX = %v, want 4.00", report.LaunchReductionX)
	}
	if report.StagingSaved != 250 {
		t.Fatalf("StagingSaved = %d, want 250", report.StagingSaved)
	}
	if len(report.PerOpDeltas) == 0 || report.PerOpDeltas[0].Op != "gemm_mxfp8" {
		t.Fatalf("expected largest delta op gemm_mxfp8 first, got %+v", report.PerOpDeltas)
	}

	// Render zero-CDN HTML and assert invariants.
	htmlOut := RenderOverviewHTML(report)
	for _, forbidden := range []string{
		"http://",
		"https://",
		"cdn.",
		"jsdelivr",
		"unpkg.com",
		"fonts.googleapis",
		"<script",
		"<link ",
	} {
		if strings.Contains(strings.ToLower(htmlOut), forbidden) {
			t.Errorf("RenderOverviewHTML contains forbidden external/script token %q", forbidden)
		}
	}
	for _, want := range []string{
		"<!DOCTYPE html>",
		"<svg ",
		"</svg>",
		"0 unmatched ops",
		"2.10×",
		"4.00× fewer",
		"Staging Memcpy",
		"saved <strong>250</strong>",
		"gemm_mxfp8",
		"fused_moe_kernel",
		"Reload Generation History",
		"sha256=" + baseSum.SHA256,
		"sha256=" + targetSum.SHA256,
	} {
		if !strings.Contains(htmlOut, want) {
			t.Errorf("RenderOverviewHTML missing expected content %q", want)
		}
	}

	// Also verify single-profile HTML renderer is zero-CDN and contains inline SVGs + provenance.
	singleOut := RenderSingleHTML(targetSum)
	if strings.Contains(strings.ToLower(singleOut), "http://") || strings.Contains(strings.ToLower(singleOut), "https://") {
		t.Fatal("RenderSingleHTML contains external URL")
	}
	if !strings.Contains(singleOut, "<svg ") || !strings.Contains(singleOut, "sha256="+targetSum.SHA256) || !strings.Contains(singleOut, "0 unmatched ops") {
		t.Fatal("RenderSingleHTML missing expected inline SVG, provenance, or unmatched badge")
	}
}

func TestSummarizeDetectsUnmatchedAndConcurrentRaceSafety(t *testing.T) {
	rules, err := ParseOpsRules("^known_kernel gemm_bf16\n")
	if err != nil {
		t.Fatalf("ParseOpsRules: %v", err)
	}
	pprofBytes := buildSyntheticPprof(t, nil, []syntheticSample{
		{name: "known_kernel", durNs: 1_000_000, launches: 10, launchMode: "graphed", graphID: "1"},
		{name: "mystery_op_kernel", durNs: 500_000, launches: 5, launchMode: "eager", graphID: "0"},
	})

	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sum, err := SummarizePprof(pprofBytes, rules)
			if err != nil {
				t.Errorf("SummarizePprof: %v", err)
				return
			}
			if len(sum.UnmatchedKernels) != 1 || sum.UnmatchedKernels[0] != "mystery_op_kernel" {
				t.Errorf("UnmatchedKernels = %v, want [mystery_op_kernel]", sum.UnmatchedKernels)
			}
			rep := Compare(sum, sum)
			out := RenderOverviewHTML(rep)
			if !strings.Contains(out, "2 unmatched ops") {
				t.Errorf("expected 2 unmatched ops badge (1 base + 1 target)")
			}
		}()
	}
	wg.Wait()
}

func TestRenderOverviewUTF8LabelTruncation(t *testing.T) {
	base := ProfileSummary{
		ID:             "base",
		Name:           "aモデルα_ベースライン_プロファイル_最適化テスト",
		StepUs:         2000,
		SummedKernelUs: 1800,
		Ops:            []OpBreakdown{{Op: "gemm", UsPerStep: 1800, SharePct: 100}},
	}
	target := ProfileSummary{
		ID:             "target",
		Name:           "x_kernel_αβγδεζηθικλμνξοπρστυφχψω",
		StepUs:         1000,
		SummedKernelUs: 900,
		Ops:            []OpBreakdown{{Op: "gemm", UsPerStep: 900, SharePct: 100}},
	}
	htmlOut := RenderOverviewHTML(Compare(base, target))
	if !utf8.ValidString(htmlOut) {
		t.Fatalf("RenderOverviewHTML produced invalid UTF-8 after truncating multi-byte labels")
	}
	if !strings.Contains(htmlOut, "…") {
		t.Fatalf("expected truncated label ellipsis in rendered SVG")
	}
}
