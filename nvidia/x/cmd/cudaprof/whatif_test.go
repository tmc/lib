package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func writeWhatIfTestCapture(t *testing.T, dir, name string) string {
	t.Helper()
	cmds := sglangCommands()
	files := map[string][]byte{"capture.journal": newProcessJournalBuilder(10, 1).finalize()}
	generations := []map[string]any{{
		"process": 10, "generation": 1, "role": "target", "command": "python3 -m sglang.launch_server",
		"state": "empty", "selected": true, "disposition": "finalized",
	}}
	for rank := uint64(0); rank < 4; rank++ {
		pid := 20 + rank
		b := newProcessJournalBuilder(pid, 1)
		for step := uint64(0); step < 4; step++ {
			base := 1_000_000 + step*2_000_000
			gemmEnd := base + 300_000
			peerArrival := gemmEnd + 10_000
			collStart := peerArrival
			if rank == 2 {
				// TP2 has a 400us python-gc NVTX stall before the collective.
				collStart = peerArrival + 400_000
				b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "marker", "valid": true, "name": "python:gc.collect.gen2",
					"marker_domain": "", "marker_id": 100 + step, "marker_flags": timeline.MarkerStart,
					"start": peerArrival + 5_000, "end": peerArrival + 5_000,
				})
				b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "marker", "valid": true, "name": "",
					"marker_domain": "", "marker_id": 100 + step, "marker_flags": timeline.MarkerEnd,
					"start": collStart - 5_000, "end": collStart - 5_000,
				})
			}
			collEnd := peerArrival + 400_000 + 150_000
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "fa4_attention_kernel",
				"start": base, "end": gemmEnd, "device": rank, "stream": 7, "correlation": 2*step + 1,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "all_reduce_1shot_push_kernel",
				"start": collStart, "end": collEnd, "device": rank, "stream": 7, "correlation": 2*step + 2,
			})
		}
		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": cmds[pid],
			"state": "finalized", "selected": true, "disposition": "finalized",
		})
	}
	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 4, "empty": 1, "generations": generations,
	}
	cap := testCapture(files, status)

	path := filepath.Join(dir, name)
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestWhatIfCommand(t *testing.T) {
	dir := t.TempDir()
	path := writeWhatIfTestCapture(t, dir, "tp4.pprof")

	// 1. JSON mode with -remove-cause python-gc -cause-rank TP2 -speedup fa4_attention=30.
	var out, errBuf bytes.Buffer
	args := []string{
		"-rank-pattern", `TP\d+`,
		"-align", "clock",
		"-remove-cause", "python-gc",
		"-cause-rank", "TP2",
		"-speedup", "fa4_attention=30",
		"-json",
		path,
	}
	if err := runWhatIfCommand(args, &out, &errBuf); err != nil {
		t.Fatalf("runWhatIfCommand json: %v", err)
	}
	var rep advise.WhatIfReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, out.String())
	}
	if rep.RankCount != 4 || rep.BarrierCount != 4 {
		t.Fatalf("ranks=%d barriers=%d, want 4, 4", rep.RankCount, rep.BarrierCount)
	}
	if rep.Speedup.Min <= 1.0 || rep.Speedup.Max <= rep.Speedup.Min {
		t.Errorf("expected 1 < Speedup.Min < Speedup.Max, got [%.3f, %.3f]", rep.Speedup.Min, rep.Speedup.Max)
	}
	if rep.ThroughputGainPct.Min <= 0 || rep.ThroughputGainPct.Max <= rep.ThroughputGainPct.Min {
		t.Errorf("expected 0 < Gain.Min < Gain.Max, got [%.2f, %.2f]", rep.ThroughputGainPct.Min, rep.ThroughputGainPct.Max)
	}

	// 2. Table mode with -zero-skew and -remove-launch-gaps.
	out.Reset()
	errBuf.Reset()
	tableArgs := []string{
		"-rank-pattern", `TP\d+`,
		"-zero-skew",
		"-remove-launch-gaps", "500us",
		path,
	}
	if err := runWhatIfCommand(tableArgs, &out, &errBuf); err != nil {
		t.Fatalf("runWhatIfCommand table: %v", err)
	}
	txt := out.String()
	for _, want := range []string{"Cross-rank DAG counterfactual", "Predicted span:", "Speedup:", "Throughput gain:", "Bounds note:"} {
		if !strings.Contains(txt, want) {
			t.Errorf("table output missing %q:\n%s", want, txt)
		}
	}

	// 3. Invalid flag validation.
	if err := runWhatIfCommand([]string{"-speedup", "badformat", path}, &out, &errBuf); err == nil {
		t.Error("expected error for malformed -speedup")
	}
	if err := runWhatIfCommand([]string{"-remove-launch-gaps", "-5us", path}, &out, &errBuf); err == nil {
		t.Error("expected error for negative -remove-launch-gaps")
	}
}
