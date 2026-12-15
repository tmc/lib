package main

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const ms = 1_000_000

// testComparison is a gap of +540 ms: idle +500, memcpy +30, op gemm +20,
// op rms -40 and (unmatched) +30.
func testComparison(t *testing.T) (*Comparison, opRules) {
	t.Helper()
	rules, err := parseOpRules(strings.NewReader("^gemm gemm\n^rms rms\n"))
	if err != nil {
		t.Fatal(err)
	}
	c := &Comparison{
		OpStatus: "MEASURED",
		Terms: []GapIntDelta{
			intDelta("window", 1000*ms, 1540*ms),
			intDelta("kernel", 800*ms, 810*ms),
			intDelta("memcpy", 0, 30*ms),
			intDelta("memset", 0, 0),
			intDelta("idle", 200*ms, 700*ms),
			intDelta("unresolved", 0, 0),
		},
		Ops: []CompareOp{
			{Op: "gemm", DeltaExclusiveNanos: 20 * ms},
			{Op: "rms", DeltaExclusiveNanos: -40 * ms},
			{Op: unmatchedOp, DeltaExclusiveNanos: 30 * ms},
		},
	}
	return c, rules
}

// TestAdviseBaselineGapBound is advise's TestGapBound through a Comparison:
// the terms and ops a finding moves are the comparison's, and a kernel's op
// is the one the ops rules name.
func TestAdviseBaselineGapBound(t *testing.T) {
	c, rules := testComparison(t)
	tests := []struct {
		name string
		item advise.Item
		want *advise.GapBound
	}{
		{
			name: "dispatch moves idle, capped at its host time",
			item: advise.Item{Category: advise.CategoryDispatch, HostTimeNanos: 320 * ms},
			want: &advise.GapBound{Term: "idle", TermDeltaNanos: 500 * ms, BoundNanos: 320 * ms},
		},
		{
			name: "dispatch naming a kernel still moves idle",
			item: advise.Item{Category: advise.CategoryArchitectureDispatch, Location: advise.Location{Kernel: "gemm_a"}, DeviceTimeNanos: 900 * ms},
			want: &advise.GapBound{Term: "idle", TermDeltaNanos: 500 * ms, BoundNanos: 500 * ms},
		},
		{
			name: "kernel finding moves its op, capped at the kernel's time",
			item: advise.Item{Category: advise.CategoryRegisterPressure, Location: advise.Location{Kernel: "gemm_a"}, DeviceTimeNanos: 5 * ms},
			want: &advise.GapBound{Term: "op gemm", TermDeltaNanos: 20 * ms, BoundNanos: 5 * ms},
		},
		{
			name: "kernel whose op improved explains none of the gap",
			item: advise.Item{Category: advise.CategoryKernel, Location: advise.Location{Kernel: "rms_norm"}, DeviceTimeNanos: 900 * ms},
			want: &advise.GapBound{Term: "op rms", TermDeltaNanos: -40 * ms, BoundNanos: -40 * ms},
		},
		{
			name: "pair moves each distinct op once",
			item: advise.Item{Category: advise.CategoryMemoryCompute, Location: advise.Location{Kernel: "rms_norm -> gemm_a"}, DeviceTimeNanos: 900 * ms},
			want: &advise.GapBound{Term: "op rms + op gemm", TermDeltaNanos: -20 * ms, BoundNanos: -20 * ms},
		},
		{
			name: "kernel no rule names moves (unmatched)",
			item: advise.Item{Category: advise.CategoryCompute, Location: advise.Location{Kernel: "softmax"}},
			want: &advise.GapBound{Term: "op (unmatched)", TermDeltaNanos: 30 * ms, BoundNanos: 30 * ms},
		},
		{
			name: "no kernel and not dispatch moves no term",
			item: advise.Item{Category: advise.CategoryArchitecture},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			report := &advise.Report{Items: []advise.Item{tt.item}}
			report.RankAgainst(newAdviseBaseline(c, rules))
			if got := report.Items[0].Gap; !reflect.DeepEqual(got, tt.want) {
				t.Errorf("gap = %+v, want %+v", got, tt.want)
			}
		})
	}
	t.Run("kernel finding moves no term when ops are unread", func(t *testing.T) {
		c, rules := testComparison(t)
		c.OpStatus = "UNREAD"
		report := &advise.Report{Items: []advise.Item{
			{Category: advise.CategoryRegisterPressure, Location: advise.Location{Kernel: "gemm_a"}, DeviceTimeNanos: 5 * ms},
		}}
		report.RankAgainst(newAdviseBaseline(c, rules))
		if got := report.Items[0].Gap; got != nil {
			t.Errorf("gap = %+v, want nil", got)
		}
	})
}

func TestAdviseBaseMarkdown(t *testing.T) {
	c, rules := testComparison(t)
	c.Base = &CompareSide{Capture: "base.pprof", PhaseIndex: 0}
	c.Target = &CompareSide{Capture: "target.pprof", PhaseIndex: 0}
	report := &advise.Report{Items: []advise.Item{
		{Finding: "improved", Severity: advise.SeverityCost, Location: advise.Location{Kernel: "rms_norm"}, DeviceTimeNanos: 900 * ms},
		{Finding: "alloc", Severity: advise.SeverityCost, Category: advise.CategoryDispatch, HostTimeNanos: 300 * ms},
	}}
	report.RankAgainst(newAdviseBaseline(c, rules))
	md := report.MarkdownWithLimit(0)
	for _, want := range []string{
		"identity: Δwindow = ΣΔop",
		"not an estimate of what fixing it saves",
		"## Findings that could explain the gap, by bound\n\n### 1. [Cost]",
		"explains at most 300.00 ms of the gap (term idle, Δ +500.00 ms)",
		"## Findings that do not explain the gap: their term did not grow\n\n### 2.",
		"explains none of the gap (term op rms, Δ -40.00 ms)",
	} {
		if !strings.Contains(md, want) {
			t.Errorf("markdown lacks %q:\n%s", want, md)
		}
	}
	if n := strings.Count(md, "not an estimate"); n != 1 {
		t.Errorf("bound caveat printed %d times, want once", n)
	}
}

func TestParseAdviseArgs(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		want    adviseOptions
		wantErr string
	}{
		{
			name: "plain",
			args: []string{"go.pprof"},
			want: adviseOptions{limit: advise.DefaultLimit, align: advise.AlignCollective, phase: -1, skipIterations: 1, capture: "go.pprof"},
		},
		{
			name: "base and ops as separate values",
			args: []string{"-base", "c.pprof", "-ops", "ds4.ops", "go.pprof"},
			want: adviseOptions{limit: advise.DefaultLimit, align: advise.AlignCollective, phase: -1, skipIterations: 1, capture: "go.pprof", base: "c.pprof", ops: "ds4.ops"},
		},
		{
			name: "base, ops and phase with =",
			args: []string{"--base=c.pprof", "-ops=ds4.ops", "-phase=1", "-e", "--format=json", "go.pprof"},
			want: adviseOptions{format: "json", limit: 0, align: advise.AlignCollective, phase: 1, skipIterations: 1, capture: "go.pprof", base: "c.pprof", ops: "ds4.ops"},
		},
		{
			name: "limit",
			args: []string{"-limit", "3", "go.pprof"},
			want: adviseOptions{limit: 3, align: advise.AlignCollective, phase: -1, skipIterations: 1, capture: "go.pprof"},
		},
		{
			name: "iterations",
			args: []string{"-iteration-marker", "^Embed$", "-nvtx", "-skip-iterations=2", "-expect-markers", "11", "go.pprof"},
			want: adviseOptions{limit: advise.DefaultLimit, align: advise.AlignCollective, phase: -1, capture: "go.pprof", iterationMarker: "^Embed$", nvtx: true, skipIterations: 2, expectMarkers: 11},
		},
		{name: "skip without marker", args: []string{"-skip-iterations=2", "go.pprof"}, wantErr: "need -iteration-marker"},
		{name: "negative skip", args: []string{"-iteration-marker=x", "-skip-iterations=-1", "go.pprof"}, wantErr: "invalid -skip-iterations -1"},
		{name: "ops without base", args: []string{"-ops", "ds4.ops", "go.pprof"}, wantErr: "needs -base"},
		{
			name: "single capture phase",
			args: []string{"-phase", "0", "go.pprof"},
			want: adviseOptions{limit: advise.DefaultLimit, align: advise.AlignCollective, phase: 0, skipIterations: 1, capture: "go.pprof"},
		},
		{name: "base without value", args: []string{"go.pprof", "-base"}, wantErr: "flag -base requires an argument"},
		{name: "bad phase", args: []string{"-base", "c.pprof", "-phase", "x", "go.pprof"}, wantErr: "invalid -phase value: x"},
		{name: "no capture", args: []string{"-base", "c.pprof"}, wantErr: "usage: cudaprof advise"},
		{
			name: "ranks",
			args: []string{"-align=clock", "r0.pprof", "r1.pprof", "r2.pprof"},
			want: adviseOptions{limit: advise.DefaultLimit, align: advise.AlignClock, phase: -1, skipIterations: 1, capture: "r0.pprof", ranks: []string{"r1.pprof", "r2.pprof"}},
		},
		{
			name: "target",
			args: []string{"-target", "gb300", "go.pprof"},
			want: adviseOptions{limit: advise.DefaultLimit, align: advise.AlignCollective, phase: -1, skipIterations: 1, capture: "go.pprof", target: "gb300"},
		},
		{name: "ranks with base", args: []string{"-base", "c.pprof", "a.pprof", "b.pprof"}, wantErr: "take one capture"},
		{name: "ranks with target", args: []string{"-target", "gb300", "a.pprof", "b.pprof"}, wantErr: "take one capture"},
		{name: "bad align", args: []string{"-align", "best", "a.pprof", "b.pprof"}, wantErr: "invalid -align"},
		{name: "unknown", args: []string{"-bogus", "go.pprof"}, wantErr: "unknown flag: -bogus"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := parseAdviseArgs(tt.args)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("err = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("options = %+v, want %+v", got, tt.want)
			}
		})
	}
}

func TestAdviseBaseEvidenceBackedRemedies(t *testing.T) {
	f64 := func(v float64) *float64 { return &v }

	t.Run("long_scoreboard_global_load_low_dram_throughput", func(t *testing.T) {
		baseK := []DeltaOpKernelDetail{{
			Name:           "ServeAttention4",
			Op:             "attention_decode",
			CTAs:           8,
			Grid:           "8x1x1",
			Block:          "128x1x1",
			PerStep:        32,
			MeanUS:         8.0,
			StallSharesPct: map[string]float64{"long_scoreboard": 12.0},
		}}
		targetK := []DeltaOpKernelDetail{{
			Name:              "ServeAttention4",
			Op:                "attention_decode",
			CTAs:              8,
			Grid:              "8x1x1",
			Block:             "128x1x1",
			PerStep:           32,
			MeanUS:            18.5,
			DRAMThroughputPct: f64(28.4),
			StallSharesPct:    map[string]float64{"long_scoreboard": 46.2},
			SASSHot: []DeltaSASSHot{{
				PCOffset:    "0x0040",
				SASS:        "LDG.E.128 R8, [R2.64]",
				StallReason: "long_scoreboard",
				SourceFile:  "serve.cu",
				SourceLine:  614,
				Samples:     240,
			}},
		}}

		item := buildOpDeltaFinding("attention_decode", "steady_decode", 0.592, 0.256, 0.336, 4.0, 20, baseK, targetK)
		for _, want := range []string{
			"Uncoalesced or L2-missing global load at SASS PC 0x0040 (LDG.E.128 R8, [R2.64]) (serve.cu:614)",
			"stall_long_scoreboard increased 12.0% -> 46.2%",
			"DRAM throughput is 28.4% (< 50% roofline ceiling)",
		} {
			if !strings.Contains(item.ActionableRecommendation, want) {
				t.Errorf("recommendation missing %q:\n%s", want, item.ActionableRecommendation)
			}
		}
		if item.Location.PC != 0x40 || item.Location.File != "serve.cu" || item.Location.Line != 614 {
			t.Errorf("Location = %+v, want PC=0x40 File=serve.cu Line=614", item.Location)
		}
	})

	t.Run("short_scoreboard_and_mio_throttle_shared_mem", func(t *testing.T) {
		baseK := []DeltaOpKernelDetail{{
			Name:           "ServePrefillAttention",
			Op:             "attention_prefill",
			StallSharesPct: map[string]float64{"short_scoreboard": 5.0, "mio_throttle": 4.0},
		}}
		targetK := []DeltaOpKernelDetail{{
			Name:           "ServePrefillAttention",
			Op:             "attention_prefill",
			StallSharesPct: map[string]float64{"short_scoreboard": 29.5, "mio_throttle": 18.0},
			SASSHot: []DeltaSASSHot{{
				PCOffset:    "0x0120",
				SASS:        "LDS.U.128 R12, [R4+0x200]",
				StallReason: "short_scoreboard",
				SourceFile:  "serve.cu",
				SourceLine:  812,
				Samples:     180,
			}},
		}}

		item := buildOpDeltaFinding("attention_prefill", "prefill", 1.80, 0.90, 0.90, 5.0, 10, baseK, targetK)
		for _, want := range []string{
			"Shared-memory bank conflict or MIO throttle at SASS PC 0x0120 (LDS.U.128 R12, [R4+0x200]) (serve.cu:812)",
			"stall_short_scoreboard 5.0% -> 29.5%",
			"stall_mio_throttle 4.0% -> 18.0%",
		} {
			if !strings.Contains(item.ActionableRecommendation, want) {
				t.Errorf("recommendation missing %q:\n%s", want, item.ActionableRecommendation)
			}
		}
	})

	t.Run("barrier_stall_and_iket_warp_skew", func(t *testing.T) {
		baseK := []DeltaOpKernelDetail{{
			Name:           "ServeRMSNorm",
			Op:             "rmsnorm",
			WarpSkewNs:     120,
			StallSharesPct: map[string]float64{"barrier": 6.0},
		}}
		targetK := []DeltaOpKernelDetail{{
			Name:           "ServeRMSNorm",
			Op:             "rmsnorm",
			WarpSkewNs:     1920,
			StallSharesPct: map[string]float64{"barrier": 31.4},
			SASSHot: []DeltaSASSHot{{
				PCOffset:    "0x00c0",
				SASS:        "BAR.SYNC 0x0",
				StallReason: "barrier",
				SourceFile:  "serve.cu",
				SourceLine:  388,
			}},
		}}

		item := buildOpDeltaFinding("rmsnorm", "steady_decode", 0.180, 0.080, 0.100, 4.0, 20, baseK, targetK)
		for _, want := range []string{
			"Intra-CTA warp load imbalance at SASS PC 0x00c0 (BAR.SYNC 0x0) (serve.cu:388)",
			"stall_barrier increased 6.0% -> 31.4%",
			"IKET WarpSkewNs 120 -> 1920 ns (+1800 ns)",
		} {
			if !strings.Contains(item.ActionableRecommendation, want) {
				t.Errorf("recommendation missing %q:\n%s", want, item.ActionableRecommendation)
			}
		}
	})

	t.Run("local_mem_spill_and_occupancy_cliff", func(t *testing.T) {
		baseK := []DeltaOpKernelDetail{{
			Name:    "ServeSwiGLU",
			Op:      "swiglu_act",
			PeakGPR: 58,
		}}
		targetK := []DeltaOpKernelDetail{{
			Name:        "ServeSwiGLU",
			Op:          "swiglu_act",
			PeakGPR:     76, // crosses 64-GPR occupancy cliff
			LocalSpills: 4,
			SASSHot: []DeltaSASSHot{{
				PCOffset:   "0x0080",
				SASS:       "STL.E [R1+0x10], R24",
				SourceFile: "serve.cu",
				SourceLine: 660,
				Samples:    4,
			}},
		}}

		item := buildOpDeltaFinding("swiglu_act", "steady_decode", 0.140, 0.050, 0.090, 4.0, 20, baseK, targetK)
		for _, want := range []string{
			"Register spill and occupancy cliff on ServeSwiGLU at SASS PC 0x0080 (STL.E [R1+0x10], R24) (serve.cu:660)",
			"4 STL/LDL (RoleLocalMem) spill instructions",
			"peakGPR 58 -> 76 crossed the 64-GPR occupancy cliff",
		} {
			if !strings.Contains(item.ActionableRecommendation, want) {
				t.Errorf("recommendation missing %q:\n%s", want, item.ActionableRecommendation)
			}
		}
	})

	t.Run("mutant_local_spill_not_misclassified_as_global_load", func(t *testing.T) {
		// Mutant check: if the hot PC is STL/LDLK (RoleLocalMem), even when
		// stall_long_scoreboard increases and DRAMThroughputPct < 50%, Rule 1
		// must NOT fire (it is a register spill, not a global load).
		baseK := []DeltaOpKernelDetail{{
			Name:           "ServeAttention8",
			Op:             "attention_decode",
			StallSharesPct: map[string]float64{"long_scoreboard": 10.0},
		}}
		targetK := []DeltaOpKernelDetail{{
			Name:              "ServeAttention8",
			Op:                "attention_decode",
			DRAMThroughputPct: f64(22.0),
			StallSharesPct:    map[string]float64{"long_scoreboard": 40.0},
			SASSHot: []DeltaSASSHot{{
				PCOffset:    "0x0090",
				SASS:        "LDLK R10, [R1+0x20]",
				StallReason: "long_scoreboard",
				Samples:     50,
			}},
		}}
		rem := opSpecificRemedy("attention_decode", "steady_decode", baseK, targetK)
		if strings.Contains(rem, "Uncoalesced or L2-missing global load") {
			t.Fatalf("RoleLocalMem spill instruction LDLK misclassified as global load: %s", rem)
		}
		if !strings.Contains(rem, "Register spill to local memory") {
			t.Fatalf("expected register spill remedy for LDLK, got: %s", rem)
		}
	})
}

// analyzeFixturePair analyzes two trimmed why-slower fixture captures the
// way adviseAgainstBase does.
func analyzeFixturePair(t *testing.T, baseTag, targetTag string) (baseRun, targetRun *DeltaCaptureRun, rules opRules) {
	t.Helper()
	paths := materializeTrimmedFixtures(t, t.TempDir())
	rules, err := loadDeltaOpRules("")
	if err != nil {
		t.Fatal(err)
	}
	opts := deltaOptions{prefillIndex: -1}
	baseRun, err = analyzeDeltaCapture("baseline", paths[baseTag], rules, opts, "", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	targetRun, err = analyzeDeltaCapture("target", paths[targetTag], rules, opts, "", nil, "")
	if err != nil {
		t.Fatal(err)
	}
	return baseRun, targetRun, rules
}

func TestAdviseBaseBuiltinOps(t *testing.T) {
	const kernel = "rms_norm_kernel"
	dir := t.TempDir()
	makeCapture := func(name string, end uint64) (string, *cudaprof.Capture) {
		path := filepath.Join(dir, name)
		cap := compareCapture([]rec{
			{subtype: "kernel", name: kernel, start: 1100, end: end},
		}, phaseStatus(1000, 2000))
		writeTestCaptureFile(t, path, cap)
		return path, cap
	}
	base, _ := makeCapture("base.pprof", 1200)
	target, cap := makeCapture("target.pprof", 1400)
	for _, test := range []struct{ ops, want string }{
		{defaultOps, "layernorm"},
		{ds4Ops, "rmsnorm"},
	} {
		t.Run(test.ops, func(t *testing.T) {
			var report advise.Report
			opts := adviseOptions{base: base, ops: test.ops, phase: 0}
			if err := adviseAgainstBase(&report, cap, target, opts, cudaprof.Limits{}); err != nil {
				t.Fatal(err)
			}
			if op, delta, ok := report.Base.OpDelta(kernel); !ok || op != test.want || delta != 200 {
				t.Fatalf("OpDelta(%q) = %q, %d, %v, want %q, 200, true", kernel, op, delta, ok, test.want)
			}
		})
	}
}

func TestAdviseBaseExplicitPhase(t *testing.T) {
	dir := t.TempDir()
	base := writeSyntheticEngineCapture(t, dir, "base", "vllm", 1, 258, 81, 48, 0)
	target := writeSyntheticEngineCapture(t, dir, "target", "ours", 1, 594, 172, 287, 0)
	limits := cudaprof.Limits{}
	cap, err := readCapturePathLimits(target, limits)
	if err != nil {
		t.Fatal(err)
	}
	var implicit advise.Report
	if err := adviseAgainstBase(&implicit, cap, target, adviseOptions{base: base, phase: -1}, limits); err != nil {
		t.Fatal(err)
	}
	if _, ok := implicit.Base.(*deltaAdviseBaseline); !ok {
		t.Fatalf("implicit comparison used %T, want steady step comparison", implicit.Base)
	}

	var explicit advise.Report
	err = adviseAgainstBase(&explicit, cap, target, adviseOptions{base: base, phase: 99}, limits)
	if err == nil || !strings.Contains(err.Error(), "-phase 99 out of range") {
		t.Fatalf("explicit comparison used %T, err = %v, want phase selection error", explicit.Base, err)
	}
}

func TestDeltaAdviseBaselineTermsPartitionWindow(t *testing.T) {
	baseRun, targetRun, rules := analyzeFixturePair(t, "vllm-c1", "ours-c1")

	// Premise: a step's busy time is the union of its kernels and its
	// copies, so the ops, memcpy/memset among them, sum to busy.
	for _, run := range []*DeltaCaptureRun{baseRun, targetRun} {
		d := run.DecodeStep
		var ops float64
		for _, ms := range d.Ops {
			ops += ms
		}
		if copyMS := d.Ops["memcpy/memset"]; copyMS <= 0 || math.Abs(ops-d.BusyMS) >= copyMS {
			t.Fatalf("%s: ops sum %.4f vs busy %.4f ms/step with memcpy/memset %.4f: busy does not include the copies", run.CapturePath, ops, d.BusyMS, copyMS)
		}
	}

	b := newDeltaAdviseBaseline(baseRun, targetRun, rules)
	if b.TermDelta("memcpy") == 0 {
		t.Fatal("fixture memcpy/memset delta is zero; the test cannot tell a double count")
	}
	// Without step records there is no overlap to resolve: the kernel
	// term is busy less copies, and the terms partition the window.
	b = newDeltaAdviseBaseline(stripSteps(baseRun), stripSteps(targetRun), rules)
	sum := b.TermDelta("kernel") + b.TermDelta("memcpy") + b.TermDelta("memset") + b.TermDelta("idle")
	window := b.TermDelta("window")
	// Each term is rounded to 0.1 us per step.
	if tol := int64(4 * 100 * max(1, targetRun.DecodeStep.Steps)); abs64(sum-window) > tol || b.TermDelta("unresolved") != 0 {
		t.Errorf("kernel %d + memcpy %d + memset %d + idle %d = %d ns (unresolved %d), want window %d ns (within %d)",
			b.TermDelta("kernel"), b.TermDelta("memcpy"), b.TermDelta("memset"), b.TermDelta("idle"), sum, b.TermDelta("unresolved"), window, tol)
	}
	if !strings.Contains(b.String(), "lower bound on kernel-only time") {
		t.Errorf("baseline without step records does not call its kernel term a lower bound:\n%s", b.String())
	}
}

// stripSteps returns a copy of run without its step records, as a run
// not analyzed from a capture has none.
func stripSteps(run *DeltaCaptureRun) *DeltaCaptureRun {
	c := *run
	c.steps, c.steadyDecodeIndices = nil, nil
	return &c
}

// unionNanos merges intervals by sorting and sweeping.
func unionNanos(iv [][2]int64) int64 {
	slices.SortFunc(iv, func(a, b [2]int64) int { return cmp.Compare(a[0], b[0]) })
	var total, end int64 = 0, math.MinInt64
	for _, x := range iv {
		if x[0] > end {
			total += x[1] - x[0]
			end = x[1]
		} else if x[1] > end {
			total += x[1] - end
			end = x[1]
		}
	}
	return total
}

func TestDeltaAdviseBaselineKernelUnion(t *testing.T) {
	// sglang's copies overlap its kernels; ours' do not.
	baseRun, targetRun, rules := analyzeFixturePair(t, "sglang-c16", "ours-c16")
	kernelNS := func(run *DeltaCaptureRun) (kernels, busyLessCopies float64) {
		for _, idx := range run.steadyDecodeIndices {
			s := run.steps[idx]
			var iv [][2]int64
			for _, r := range s.WinRecords {
				if r.act.Subtype == "kernel" {
					iv = append(iv, [2]int64{r.start, r.end})
				}
			}
			kernels += float64(unionNanos(iv))
			busyLessCopies += float64(s.Busy - s.Ops["memcpy/memset"])
		}
		n := float64(len(run.steadyDecodeIndices))
		return kernels / n, busyLessCopies / n
	}
	bK, bLB := kernelNS(baseRun)
	tK, _ := kernelNS(targetRun)
	if bK-bLB < 1000 {
		t.Fatalf("baseline kernel union %.0f vs busy less copies %.0f ns/step: no overlap to measure", bK, bLB)
	}
	b := newDeltaAdviseBaseline(baseRun, targetRun, rules)
	steps := float64(max(1, targetRun.DecodeStep.Steps))
	if want := (tK - bK) * steps; math.Abs(float64(b.TermDelta("kernel"))-want) > steps {
		t.Errorf("kernel term %d ns, want the kernel-only union delta %.0f", b.TermDelta("kernel"), want)
	}
	sum := b.TermDelta("kernel") + b.TermDelta("memcpy") + b.TermDelta("memset") + b.TermDelta("idle") + b.TermDelta("unresolved")
	if sum != b.TermDelta("window") || b.TermDelta("unresolved") == 0 {
		t.Errorf("terms sum to %d with unresolved %d, want window %d with the overlap change unresolved", sum, b.TermDelta("unresolved"), b.TermDelta("window"))
	}
	if strings.Contains(b.String(), "lower bound") {
		t.Errorf("baseline with step records calls its kernel term a lower bound:\n%s", b.String())
	}
}

func TestAdviseBasePrefillPerToken(t *testing.T) {
	// The c16 fixtures' prefills are within 2x of each other but differ:
	// sglang 456 tokens, ours 384.
	baseRun, targetRun, rules := analyzeFixturePair(t, "sglang-c16", "ours-c16")
	bGrid, tGrid := baseRun.Prefill.TokenGrid, targetRun.Prefill.TokenGrid
	if bGrid == tGrid || max(bGrid, tGrid) > 2*min(bGrid, tGrid) {
		t.Fatalf("prefill token grids %d, %d: want unequal and within 2x", bGrid, tGrid)
	}
	report := &advise.Report{}
	adviseSteadyDeltaAgainstBaseWithMap(report, baseRun, targetRun, rules, nil)

	var n int
	for _, item := range report.Items {
		if item.Rule != "op-prefill-base" {
			continue
		}
		n++
		op, _, _ := strings.Cut(item.Finding, " ")
		want := targetRun.Prefill.Ops[op] - baseRun.Prefill.Ops[op]*float64(tGrid)/float64(bGrid)
		if prefix := fmt.Sprintf("%s %+.3f ms/step (prefill)", op, want); !strings.HasPrefix(item.Finding, prefix) {
			t.Errorf("finding %q, want prefix %q: baseline scaled per token from %d to %d tokens", item.Finding, prefix, bGrid, tGrid)
		}
		if !strings.Contains(item.Finding, fmt.Sprintf("at %d tokens, scaled per token to the target's %d", bGrid, tGrid)) {
			t.Errorf("finding %q does not say the baseline was scaled", item.Finding)
		}
	}
	if n == 0 {
		t.Fatal("no prefill op findings; the test checks nothing")
	}
}

func TestAdviseBasePrefillWindowTerm(t *testing.T) {
	baseRun, targetRun, rules := analyzeFixturePair(t, "sglang-c16", "ours-c16")
	if targetRun.Prefill.PrefillsInWindow < 2 {
		t.Fatalf("target has %d prefill steps; the test needs more than the one sampled", targetRun.Prefill.PrefillsInWindow)
	}
	sum := func(run *DeltaCaptureRun, op string) (ns float64, tokens int) {
		for _, s := range run.steps {
			if s.Class == "prefill" {
				ns += float64(s.PhaseOps[op])
				tokens += s.Tokens
			}
		}
		return ns, tokens
	}
	report := &advise.Report{}
	adviseSteadyDeltaAgainstBaseWithMap(report, baseRun, targetRun, rules, nil)
	var n, differs int
	for _, item := range report.Items {
		if item.Rule != "op-prefill-base" {
			continue
		}
		n++
		op, _, _ := strings.Cut(item.Finding, " ")
		tNS, tTok := sum(targetRun, op)
		bNS, bTok := sum(baseRun, op)
		want := int64(math.Round(tNS - bNS*float64(tTok)/float64(bTok)))
		if item.Gap.TermDeltaNanos != want {
			t.Errorf("%s TermDeltaNanos = %d, want %d from all prefill steps per token", op, item.Gap.TermDeltaNanos, want)
		}
		if item.Gap.BoundNanos > item.Gap.TermDeltaNanos {
			t.Errorf("%s BoundNanos %d exceeds TermDeltaNanos %d", op, item.Gap.BoundNanos, item.Gap.TermDeltaNanos)
		}
		sampled := targetRun.Prefill.Ops[op] - baseRun.Prefill.Ops[op]*float64(targetRun.Prefill.TokenGrid)/float64(baseRun.Prefill.TokenGrid)
		if math.Abs(float64(want)-sampled*1e6*float64(targetRun.Prefill.PrefillsInWindow)) > 1e3 {
			differs++
		}
	}
	if n == 0 || differs == 0 {
		t.Fatalf("%d prefill findings, %d whose window term differs from the extrapolation; the test cannot tell them apart", n, differs)
	}

	// When the window says the target is faster per token, though the
	// sampled step says slower, the finding explains none of the gap.
	for _, s := range baseRun.steps {
		if s.Class == "prefill" {
			s.PhaseOps["attention_prefill"] *= 100
		}
	}
	report = &advise.Report{}
	adviseSteadyDeltaAgainstBaseWithMap(report, baseRun, targetRun, rules, nil)
	var seen bool
	for _, item := range report.Items {
		if item.Rule == "op-prefill-base" && strings.HasPrefix(item.Finding, "attention_prefill ") {
			seen = true
			if item.Gap.TermDeltaNanos >= 0 || item.Gap.BoundNanos > item.Gap.TermDeltaNanos {
				t.Errorf("attention_prefill term %d, bound %d; want a negative term bounding the finding", item.Gap.TermDeltaNanos, item.Gap.BoundNanos)
			}
		}
	}
	if !seen {
		t.Fatal("no attention_prefill finding with the inflated baseline window")
	}

	// Without step records the extrapolation is labelled.
	targetRun.steps = nil
	report = &advise.Report{}
	adviseSteadyDeltaAgainstBaseWithMap(report, baseRun, targetRun, rules, nil)
	n = 0
	for _, item := range report.Items {
		if item.Rule != "op-prefill-base" {
			continue
		}
		n++
		if !strings.Contains(item.Finding, fmt.Sprintf("extrapolated: 1 sampled prefill step x %d", targetRun.Prefill.PrefillsInWindow)) {
			t.Errorf("finding %q does not say its window delta is extrapolated", item.Finding)
		}
	}
	if n == 0 {
		t.Fatal("no prefill findings without step records")
	}
}

func TestAdviseBaselineLaunchShape(t *testing.T) {
	pack := &LaunchConfig{Grid: [3]uint32{8, 1, 6}, Block: [3]uint32{256, 1, 1}}
	other := &LaunchConfig{Grid: [3]uint32{16, 1, 1}, Block: [3]uint32{256, 1, 1}}
	base := compareCapture([]rec{
		{subtype: "kernel", name: "quantize_q8_1", start: 1100, end: 1200, config: pack},
	}, phaseStatus(1000, 2000))
	target := compareCapture([]rec{
		{subtype: "kernel", name: "quantize_q8_1", start: 1100, end: 1300, config: pack},
		{subtype: "kernel", name: "quantize_q8_1", start: 1300, end: 1400, config: other},
		{subtype: "kernel", name: "fused", start: 1400, end: 1500, config: pack},
	}, phaseStatus(1000, 2000))
	rules, _, err := parseOpsFile(strings.NewReader(
		"@launch 8,1,6 256,1,1 ^quantize_q8_1$ mid\n^quantize_q8_1$ other\n^fused$ mid\n"))
	if err != nil {
		t.Fatal(err)
	}
	c, err := compareCaptures(base, target, rules, nil, compareOptions{phase: -1})
	if err != nil {
		t.Fatal(err)
	}
	b := newAdviseBaseline(c, rules)
	if op, delta, ok := b.OpDelta("fused"); op != "mid" || delta != 200 || !ok {
		t.Fatalf("fused gap = %q, %d, %t, want mid, 200, true", op, delta, ok)
	}
	if _, _, ok := b.OpDelta("quantize_q8_1"); ok {
		t.Fatal("name-only finding received a gap bound across two measured ops")
	}
	if _, _, ok := b.OpDelta("absent"); ok {
		t.Fatal("kernel absent from the comparison window received a gap bound")
	}
}

func TestAdviseAgainstBaseBuiltinOps(t *testing.T) {
	dir := t.TempDir()
	baseCap := compareCapture([]rec{
		{subtype: "kernel", name: "rmsnorm_kernel", start: 1000, end: 1100},
	}, phaseStatus(1000, 2000))
	candCap := compareCapture([]rec{
		{subtype: "kernel", name: "rmsnorm_kernel", start: 1000, end: 1300},
	}, phaseStatus(1000, 2000))
	basePath := filepath.Join(dir, "base.pprof")
	candPath := filepath.Join(dir, "cand.pprof")
	writeCap := func(path string, cap *cudaprof.Capture) {
		t.Helper()
		f, err := os.Create(path)
		if err != nil {
			t.Fatalf("create %s: %v", path, err)
		}
		if err := cudaprof.Write(f, cap); err != nil {
			f.Close()
			t.Fatalf("write %s: %v", path, err)
		}
		if err := f.Close(); err != nil {
			t.Fatalf("close %s: %v", path, err)
		}
	}
	writeCap(basePath, baseCap)
	writeCap(candPath, candCap)
	for _, opsName := range []string{ds4Ops, defaultOps} {
		t.Run(opsName, func(t *testing.T) {
			report := &advise.Report{}
			err := adviseAgainstBase(report, candCap, candPath, adviseOptions{
				base:  basePath,
				ops:   opsName,
				phase: -1,
			}, cudaprof.Limits{})
			if err != nil {
				t.Fatalf("adviseAgainstBase(-ops %s): %v", opsName, err)
			}
		})
	}
	if _, err := readAdviseOpRules(filepath.Join(dir, "missing.ops")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("readAdviseOpRules(missing) = %v, want os.ErrNotExist", err)
	}
}
