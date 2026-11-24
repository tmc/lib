package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func buildRankJournal(pid, gen uint64, device uint32, recs []rec) []byte {
	var buf bytes.Buffer
	var session [16]byte
	session[0] = 0x55
	var seq uint64
	emit := func(kind uint16, payload map[string]any) {
		data, err := json.Marshal(payload)
		if err != nil {
			panic(err)
		}
		seq++
		if err := wire.Write(&buf, wire.Record{
			Kind:     kind,
			Identity: wire.Identity{Session: session, Process: pid, Generation: gen},
			Sequence: seq,
			Payload:  data,
		}, wire.Limits{}); err != nil {
			panic(err)
		}
	}
	emit(wire.KindBootstrap, map[string]any{"kind": "bootstrap"})
	emit(wire.KindCapability, map[string]any{"kind": "capability", "device_active_note": true})
	for i, r := range recs {
		emit(wire.KindActivity, map[string]any{
			"kind":        "activity",
			"subtype":     r.subtype,
			"name":        r.name,
			"valid":       true,
			"start":       r.start,
			"end":         r.end,
			"device":      device,
			"stream":      r.stream,
			"correlation": uint32(i + 1),
		})
	}
	emit(wire.KindFinalized, map[string]any{"kind": "finalized", "records": seq})
	return buf.Bytes()
}

// fourRankCapture constructs a synthetic 4-rank multi-process capture where
// each rank (TP0..TP3) runs 3 iterations with distinct gemm_work durations and
// idle gaps, and TP2 additionally runs a rank-unique kernel tp2_only_kernel.
func fourRankCapture() *cudaprof.Capture {
	type rankSpec struct {
		pid      uint64
		device   uint32
		cmd      string
		gemmDur  uint64
		gapDur   uint64
		extra    string
		extraDur uint64
	}
	specs := []rankSpec{
		{pid: 1000, device: 0, cmd: "sglang::scheduler_TP0", gemmDur: 1000, gapDur: 200},
		{pid: 1001, device: 1, cmd: "sglang::scheduler_TP1", gemmDur: 2000, gapDur: 300},
		{pid: 1002, device: 2, cmd: "sglang::scheduler_TP2", gemmDur: 3000, gapDur: 400, extra: "tp2_only_kernel", extraDur: 500},
		{pid: 1003, device: 3, cmd: "sglang::scheduler_TP3", gemmDur: 4000, gapDur: 500},
	}

	files := make(map[string][]byte, len(specs)+1)
	gens := make([]processGeneration, 0, len(specs)+1)
	var totalActivities uint64
	for _, s := range specs {
		var recs []rec
		t := uint64(10_000)
		// 3 iterations (4 step_marker launches so iteration.Analyze forms 3 closed iterations:
		// 1 warmup + 2 steady).
		for it := range 3 {
			_ = it
			recs = append(recs, rec{subtype: "kernel", name: "step_marker", start: t, end: t + 100, stream: 1})
			t += 100 + s.gapDur
			recs = append(recs, rec{subtype: "kernel", name: "gemm_work", start: t, end: t + s.gemmDur, stream: 1})
			t += s.gemmDur
			if s.extra != "" {
				recs = append(recs, rec{subtype: "kernel", name: s.extra, start: t, end: t + s.extraDur, stream: 1})
				t += s.extraDur
			}
			t += s.gapDur
		}
		recs = append(recs, rec{subtype: "kernel", name: "step_marker", start: t, end: t + 100, stream: 1})

		jname := fmt.Sprintf("worker-process-%d-1-capture.journal", s.pid)
		files[jname] = buildRankJournal(s.pid, 1, s.device, recs)
		totalActivities += uint64(len(recs))
		gens = append(gens, processGeneration{
			Process:         s.pid,
			Generation:      1,
			Role:            "child",
			Command:         s.cmd,
			State:           processFinalized,
			Selected:        true,
			Disposition:     "finalized",
			Records:         uint64(len(recs) + 3),
			ActivityRecords: uint64(len(recs)),
			DeviceActive:    true,
		})
	}
	// Include an unselected helper generation to verify it is ignored.
	gens = append(gens, processGeneration{
		Process:     1099,
		Generation:  1,
		Role:        "child",
		Command:     "sglang::scheduler_TP2",
		State:       processEmpty,
		Selected:    false,
		Disposition: captureWorkerNoCUDA,
	})

	status := completeStatus()
	status["activity_records"] = totalActivities
	status["process_completeness"] = &processCompleteness{
		Schema:      processCompletenessSchema,
		Selection:   "cmd:scheduler",
		Finalized:   uint64(len(specs)),
		Unselected:  1,
		Complete:    true,
		Generations: gens,
	}
	return testCapture(files, status)
}

func TestRankSelectKernels(t *testing.T) {
	path := writeCaseCapture(t, t.TempDir(), "four_ranks.pprof", fourRankCapture())

	cases := []struct {
		name      string
		args      []string
		wantRank  string
		wantPID   uint64
		wantSumNS int64
	}{
		{
			name:      "rank TP2",
			args:      []string{"-rank", "TP2", "-json", path},
			wantRank:  "TP2",
			wantPID:   1002,
			wantSumNS: 3 * 3000,
		},
		{
			name:      "rank lowercase tp2",
			args:      []string{"-rank", "tp2", "-json", path},
			wantRank:  "tp2",
			wantPID:   1002,
			wantSumNS: 3 * 3000,
		},
		{
			name:      "process PID 1002",
			args:      []string{"-process", "1002", "-json", path},
			wantRank:  "sglang::scheduler_TP2",
			wantPID:   1002,
			wantSumNS: 3 * 3000,
		},
		{
			name:      "rank PID fallback 1002",
			args:      []string{"-rank", "1002", "-json", path},
			wantRank:  "1002",
			wantPID:   1002,
			wantSumNS: 3 * 3000,
		},
		{
			name:      "rank-pattern with capture group",
			args:      []string{"-rank-pattern", `scheduler_(TP\d+)`, "-rank", "TP2", "-json", path},
			wantRank:  "TP2",
			wantPID:   1002,
			wantSumNS: 3 * 3000,
		},
		{
			name:      "rank-pattern standalone",
			args:      []string{"-rank-pattern", `TP2$`, "-json", path},
			wantRank:  "sglang::scheduler_TP2",
			wantPID:   1002,
			wantSumNS: 3 * 3000,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			if err := runKernelsCommand(tc.args, &out); err != nil {
				t.Fatalf("runKernelsCommand(%v): %v", tc.args, err)
			}
			var rep KernelReport
			if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
				t.Fatalf("unmarshal KernelReport: %v\n%s", err, out.String())
			}
			if rep.Side.Process != tc.wantPID {
				t.Errorf("Side.Process = %d, want %d", rep.Side.Process, tc.wantPID)
			}
			if rep.Side.Rank != tc.wantRank {
				t.Errorf("Side.Rank = %q, want %q", rep.Side.Rank, tc.wantRank)
			}
			got := make(map[string]KernelStat, len(rep.Kernels))
			for _, k := range rep.Kernels {
				got[k.Kernel] = k
			}
			if len(got) != 3 {
				t.Fatalf("got %d kernels (%v), want 3 (step_marker, gemm_work, tp2_only_kernel)", len(got), got)
			}
			if got["gemm_work"].Launches != 3 || got["gemm_work"].SummedNanos != tc.wantSumNS {
				t.Errorf("gemm_work = %+v, want 3 launches / %d ns", got["gemm_work"], tc.wantSumNS)
			}
			if got["tp2_only_kernel"].Launches != 3 || got["tp2_only_kernel"].SummedNanos != 1500 {
				t.Errorf("tp2_only_kernel = %+v, want 3 launches / 1500 ns", got["tp2_only_kernel"])
			}
		})
	}
}

func TestRankSelectGaps(t *testing.T) {
	path := writeCaseCapture(t, t.TempDir(), "four_ranks.pprof", fourRankCapture())

	for _, args := range [][]string{
		{"--rank=TP2", "--warmup-ms=0", "--json", path},
		{"-rank", "TP2", "--warmup-ms=0", "--json", path},
		{"--process=1002", "--warmup-ms=0", "--json", path},
	} {
		raw := captureStdout(t, func() error {
			return runGapsCommand(args)
		})
		var rep GapReport
		if err := json.Unmarshal([]byte(raw), &rep); err != nil {
			t.Fatalf("unmarshal GapReport (%v): %v\n%s", args, err, raw)
		}
		if rep.Process != 1002 {
			t.Errorf("args %v: Process = %d, want 1002", args, rep.Process)
		}
		if len(rep.Journals) != 1 || rep.Journals[0].Process != 1002 {
			t.Fatalf("args %v: Journals = %+v, want only pid 1002", args, rep.Journals)
		}
		if len(rep.Devices) != 1 || rep.Devices[0].Device != 2 {
			t.Fatalf("args %v: Devices = %+v, want only device 2", args, rep.Devices)
		}
		// TP2 has 4 step_marker (400ns) + 3 gemm_work (9000ns) + 3 tp2_only_kernel (1500ns) = 10900ns active.
		if got := rep.Devices[0].Overall.ActiveNanos; got != 10900 {
			t.Errorf("args %v: ActiveNanos = %d, want 10900", args, got)
		}
		// TP2 has 6 gaps of 400ns each = 2400ns idle.
		if got := rep.Devices[0].Overall.IdleNanos; got != 2400 {
			t.Errorf("args %v: IdleNanos = %d, want 2400", args, got)
		}
	}
}

func TestRankSelectIterations(t *testing.T) {
	path := writeCaseCapture(t, t.TempDir(), "four_ranks.pprof", fourRankCapture())

	for _, args := range [][]string{
		{"-rank", "TP2", "-iteration-marker=^step_marker$", "-skip-iterations=1", "-ops=", "-json", path},
		{"-process", "1002", "-iteration-marker=^step_marker$", "-skip-iterations=1", "-ops=", "-json", path},
	} {
		var out bytes.Buffer
		if err := runIterationsCommand(args, &out); err != nil {
			t.Fatalf("runIterationsCommand(%v): %v", args, err)
		}
		var res iterationsResult
		if err := json.Unmarshal(out.Bytes(), &res); err != nil {
			t.Fatalf("unmarshal iterationsResult: %v\n%s", err, out.String())
		}
		if res.Process != 1002 {
			t.Errorf("args %v: Process = %d, want 1002", args, res.Process)
		}
		if res.Report.Steady.Iterations != 2 {
			t.Fatalf("args %v: steady iterations = %d, want 2", args, res.Report.Steady.Iterations)
		}
		// Each steady iteration on TP2 has step_marker (100) + gemm_work (3000) + tp2_only_kernel (500) = 3600ns busy.
		if got := res.Report.Steady.KernelNanos; got != 2*3600 {
			t.Errorf("args %v: steady KernelNanos = %d, want %d", args, got, 2*3600)
		}
		// Each steady iteration on TP2 has two 400ns gaps = 800ns idle.
		if got := res.Report.Steady.IdleNanos; got != 2*800 {
			t.Errorf("args %v: steady IdleNanos = %d, want %d", args, got, 2*800)
		}
	}
}

func TestRankSelectCompareRankVsRank(t *testing.T) {
	path := writeCaseCapture(t, t.TempDir(), "four_ranks.pprof", fourRankCapture())

	for _, tc := range []struct {
		name     string
		args     []string
		baseRank string
		tgtRank  string
	}{
		{
			name:     "rank vs rank on one capture",
			args:     []string{"-base-rank", "TP0", "-target-rank", "TP2", "-json", path},
			baseRank: "TP0",
			tgtRank:  "TP2",
		},
		{
			name:     "process vs process on one capture",
			args:     []string{"-base-process", "1000", "-target-process", "1002", "-json", path},
			baseRank: "sglang::scheduler_TP0",
			tgtRank:  "sglang::scheduler_TP2",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			if err := runCompareCommand(tc.args, &out); err != nil {
				t.Fatalf("runCompareCommand(%v): %v", tc.args, err)
			}
			var cmp Comparison
			if err := json.Unmarshal(out.Bytes(), &cmp); err != nil {
				t.Fatalf("unmarshal Comparison: %v\n%s", err, out.String())
			}
			if cmp.Base.Process != 1000 || cmp.Base.Rank != tc.baseRank {
				t.Errorf("Base = (pid %d, rank %q), want (1000, %q)", cmp.Base.Process, cmp.Base.Rank, tc.baseRank)
			}
			if cmp.Target.Process != 1002 || cmp.Target.Rank != tc.tgtRank {
				t.Errorf("Target = (pid %d, rank %q), want (1002, %q)", cmp.Target.Process, cmp.Target.Rank, tc.tgtRank)
			}
			ops := make(map[string]CompareOp, len(cmp.Ops))
			for _, o := range cmp.Ops {
				ops[o.Op] = o
			}
			// gemm_work: TP0 = 3*1000 = 3000ns, TP2 = 3*3000 = 9000ns, delta = +6000ns.
			if g := ops["gemm_work"]; g.BaseExclusiveNanos != 3000 || g.TargetExclusiveNanos != 9000 || g.DeltaExclusiveNanos != 6000 {
				t.Errorf("gemm_work = %+v, want base 3000 target 9000 delta +6000", g)
			}
			// tp2_only_kernel: target_only on TP2 (3*500 = 1500ns).
			if e := ops["tp2_only_kernel"]; e.Presence != "target_only" || e.TargetExclusiveNanos != 1500 {
				t.Errorf("tp2_only_kernel = %+v, want target_only 1500ns", e)
			}
		})
	}

	// Text output should render both selected ranks cleanly.
	var text bytes.Buffer
	if err := runCompareCommand([]string{"-base-rank", "TP0", "-target-rank", "TP2", path}, &text); err != nil {
		t.Fatalf("runCompareCommand text: %v", err)
	}
	if !strings.Contains(text.String(), "process: TP0 (pid 1000)") || !strings.Contains(text.String(), "process: TP2 (pid 1002)") {
		t.Errorf("compare text missing selected ranks:\n%s", text.String())
	}
}

func TestRankSelectTokenBoundary(t *testing.T) {
	// Ensure -rank TP1 does not ambiguously match TP10.
	files := map[string][]byte{
		"worker-process-2001-1-capture.journal": buildRankJournal(2001, 1, 1, []rec{{subtype: "kernel", name: "k_tp1", start: 100, end: 200}}),
		"worker-process-2010-1-capture.journal": buildRankJournal(2010, 1, 2, []rec{{subtype: "kernel", name: "k_tp10", start: 100, end: 500}}),
	}
	status := completeStatus()
	status["activity_records"] = 2
	status["process_completeness"] = &processCompleteness{
		Schema:    processCompletenessSchema,
		Selection: "all",
		Finalized: 2,
		Complete:  true,
		Generations: []processGeneration{
			{Process: 2001, Generation: 1, Role: "child", Command: "sglang::scheduler_TP1", State: processFinalized, Selected: true, Disposition: "finalized"},
			{Process: 2010, Generation: 1, Role: "child", Command: "sglang::scheduler_TP10", State: processFinalized, Selected: true, Disposition: "finalized"},
		},
	}
	cap := testCapture(files, status)
	filtered, chosen, err := filterCaptureByRank(cap, rankSelector{rank: "TP1"})
	if err != nil {
		t.Fatalf("filterCaptureByRank(TP1): %v", err)
	}
	if chosen.Process != 2001 {
		t.Errorf("chosen.Process = %d, want 2001", chosen.Process)
	}
	if _, ok := filtered.Files["worker-process-2010-1-capture.journal"]; ok {
		t.Errorf("filtered capture still contains TP10 journal")
	}
}

func TestRankSelectRefusals(t *testing.T) {
	path := writeCaseCapture(t, t.TempDir(), "four_ranks.pprof", fourRankCapture())

	tests := []struct {
		name    string
		run     func() error
		wantSub string
	}{
		{
			name:    "kernels unmatched rank",
			run:     func() error { return runKernelsCommand([]string{"-rank", "TP9", path}, &bytes.Buffer{}) },
			wantSub: "matched no process generation",
		},
		{
			name:    "kernels ambiguous rank",
			run:     func() error { return runKernelsCommand([]string{"-rank", "scheduler", path}, &bytes.Buffer{}) },
			wantSub: "ambiguous",
		},
		{
			name:    "kernels unmatched process",
			run:     func() error { return runKernelsCommand([]string{"-process", "9999", path}, &bytes.Buffer{}) },
			wantSub: "matched no process generation",
		},
		{
			name: "kernels exclusive process and rank",
			run: func() error {
				return runKernelsCommand([]string{"-process", "1002", "-rank", "TP2", path}, &bytes.Buffer{})
			},
			wantSub: "cannot be combined",
		},
		{
			name:    "gaps unmatched rank",
			run:     func() error { return runGapsCommand([]string{"--rank=TP9", path}) },
			wantSub: "matched no process generation",
		},
		{
			name:    "gaps ambiguous rank",
			run:     func() error { return runGapsCommand([]string{"--rank=scheduler", path}) },
			wantSub: "ambiguous",
		},
		{
			name:    "gaps exclusive process and rank",
			run:     func() error { return runGapsCommand([]string{"--process=1002", "--rank=TP2", path}) },
			wantSub: "cannot be combined",
		},
		{
			name: "iterations ambiguous rank",
			run: func() error {
				return runIterationsCommand([]string{"-rank", "scheduler", "-iteration-marker=step_marker", path}, &bytes.Buffer{})
			},
			wantSub: "ambiguous",
		},
		{
			name:    "compare single capture missing target rank",
			run:     func() error { return runCompareCommand([]string{"-base-rank", "TP0", path}, &bytes.Buffer{}) },
			wantSub: "usage: cudaprof compare",
		},
		{
			name: "compare unmatched target rank",
			run: func() error {
				return runCompareCommand([]string{"-base-rank", "TP0", "-target-rank", "TP9", path}, &bytes.Buffer{})
			},
			wantSub: "matched no process generation",
		},
		{
			name: "compare ambiguous base rank",
			run: func() error {
				return runCompareCommand([]string{"-base-rank", "scheduler", "-target-rank", "TP2", path}, &bytes.Buffer{})
			},
			wantSub: "ambiguous",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.run()
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}
