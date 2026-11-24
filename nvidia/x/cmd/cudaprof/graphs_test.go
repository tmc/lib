package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// graphAttributionCapture builds a two-rank multi-process .pprof capture:
//   - Rank 0 (pid 30): GraphID 7 captured in-window with nested NVTX ranges
//     (model_forward > layer_0 > attention / mlp), then replayed twice inside [2_000_000, 4_000_000].
//   - Rank 1 (pid 31): GraphID 11 pre-captured outside the profiling window,
//     replayed twice inside [2_000_000, 4_000_000] under replay-time NVTX (serve_decode > graph_bs8).
func graphAttributionCapture(t *testing.T) string {
	t.Helper()
	files := map[string][]byte{"capture.journal": newProcessJournalBuilder(10, 1).finalize()}
	generations := []map[string]any{{
		"process": 10, "generation": 1, "role": "target", "command": "python3 -m sglang.launch_server",
		"state": "empty", "selected": true, "disposition": "finalized",
	}}

	addNVTXRange := func(b *journalBuilder, pid, tid, id uint32, name string, start, end uint64) {
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "marker", "valid": true, "name": name,
			"process_id": pid, "thread_id": tid, "marker_id": id, "marker_flags": timeline.MarkerStart,
			"start": start, "end": start,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "marker", "valid": true, "name": "",
			"process_id": pid, "thread_id": tid, "marker_id": id, "marker_flags": timeline.MarkerEnd,
			"start": end, "end": end,
		})
	}

	// Rank 0 (pid 30): in-window capture at [100_000, 500_000], replays in [2_000_000, 4_000_000].
	{
		const pid = 30
		b := newProcessJournalBuilder(pid, 1)
		addNVTXRange(b, pid, 1, 1, "model_forward", 100_000, 500_000)
		addNVTXRange(b, pid, 1, 2, "layer_0", 120_000, 480_000)
		addNVTXRange(b, pid, 1, 3, "attention", 150_000, 250_000)
		addNVTXRange(b, pid, 1, 4, "mlp", 260_000, 380_000)

		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaStreamBeginCaptureV10000),
			"process_id": pid, "thread_id": 1, "correlation": 1, "start": 110_000, "end": 112_000,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": pid, "thread_id": 1, "correlation": 2, "start": 170_000, "end": 175_000,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": pid, "thread_id": 1, "correlation": 3, "start": 280_000, "end": 285_000,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaStreamEndCaptureV10000),
			"process_id": pid, "thread_id": 1, "correlation": 4, "start": 485_000, "end": 490_000,
		})

		// Two replays inside [2_000_000, 4_000_000].
		for i, base := range []uint64{2_100_000, 2_600_000} {
			corr := uint32(10 + i)
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
				"process_id": pid, "thread_id": 1, "correlation": corr, "start": base, "end": base + 5_000,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "flash_attn_decode",
				"start": base + 10_000, "end": base + 90_000, "device": 0, "stream": 7, "correlation": corr,
				"graph_id": 7, "graph_node_id": 101,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "swiglu_mlp",
				"start": base + 90_000, "end": base + 140_000, "device": 0, "stream": 7, "correlation": corr,
				"graph_id": 7, "graph_node_id": 102,
			})
		}

		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": "sglang::scheduler_TP0",
			"state": "finalized", "selected": true, "disposition": "finalized",
		})
	}

	// Rank 1 (pid 31): pre-captured graph (no stream capture in journal), replay-time NVTX fallback.
	{
		const pid = 31
		b := newProcessJournalBuilder(pid, 1)
		addNVTXRange(b, pid, 1, 10, "serve_decode", 2_000_000, 3_500_000)
		addNVTXRange(b, pid, 1, 11, "graph_bs8", 2_050_000, 3_000_000)

		for i, base := range []uint64{2_100_000, 2_600_000} {
			corr := uint32(20 + i)
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
				"process_id": pid, "thread_id": 1, "correlation": corr, "start": base, "end": base + 5_000,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "gemv_qkv",
				"start": base + 10_000, "end": base + 70_000, "device": 1, "stream": 7, "correlation": corr,
				"graph_id": 11, "graph_node_id": 201,
			})
		}

		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": "sglang::scheduler_TP1",
			"state": "finalized", "selected": true, "disposition": "finalized",
		})
	}

	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 2, "empty": 1, "generations": generations,
	}
	cap := testCapture(files, status)

	path := filepath.Join(t.TempDir(), "graphs.pprof")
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

func TestGraphsCLIMultiProcessCaptureAndFallback(t *testing.T) {
	pprofPath := graphAttributionCapture(t)

	// Verify BuildGraphOriginMap works directly on the opened capture.
	cap, err := cudaprof.Open(pprofPath)
	if err != nil {
		t.Fatalf("cudaprof.Open: %v", err)
	}
	om, err := timeline.BuildGraphOriginMap(cap)
	if err != nil {
		t.Fatalf("BuildGraphOriginMap: %v", err)
	}
	if len(om.CaptureWindows) != 1 {
		t.Fatalf("len(CaptureWindows) = %d, want 1", len(om.CaptureWindows))
	}

	// 1. JSON output with -per-process, -rank-pattern, and -window covering only replays.
	var buf bytes.Buffer
	if err := runGraphsCommand([]string{"-per-process", "-rank-pattern", `TP\d+`, "-window", "2000000:4000000", "-top", "10", "-json", pprofPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand json: %v", err)
	}
	var got GraphReport
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, buf.String())
	}
	if len(got.Ranks) != 2 {
		t.Fatalf("len(Ranks) = %d, want 2", len(got.Ranks))
	}

	// TP0: GraphID 7 captured-in-window with nested NVTX.
	r0 := got.Ranks[0]
	if r0.Rank != "TP0" || r0.CapturedInWindowCount != 1 || r0.ReplayOnlyCount != 0 {
		t.Fatalf("TP0 = %+v", r0)
	}
	g7 := r0.Graphs[0]
	if g7.GraphID != 7 || g7.AttributionStatus != timeline.GraphAttributionCapturedInWindow || g7.ReplayCount != 2 || g7.TotalGPUNanos != 260_000 || g7.MeanReplayNanos != 130_000 {
		t.Fatalf("TP0 graph 7 = %+v", g7)
	}
	if len(g7.TopKernels) != 2 || g7.TopKernels[0].NVTXPath != "model_forward > layer_0 > attention" || g7.TopKernels[1].NVTXPath != "model_forward > layer_0 > mlp" {
		t.Errorf("TP0 graph 7 TopKernels = %+v", g7.TopKernels)
	}

	// TP1: GraphID 11 capture-outside-window with replay-only NVTX fallback.
	r1 := got.Ranks[1]
	if r1.Rank != "TP1" || r1.CapturedInWindowCount != 0 || r1.ReplayOnlyCount != 1 {
		t.Fatalf("TP1 = %+v", r1)
	}
	g11 := r1.Graphs[0]
	if g11.GraphID != 11 || g11.AttributionStatus != timeline.GraphAttributionCaptureOutsideWindow || g11.ReplayNVTXPath != "serve_decode > graph_bs8" {
		t.Fatalf("TP1 graph 11 = %+v", g11)
	}
	if g11.ReplayOnlyCount != 2 || g11.TopKernels[0].Source != timeline.KernelAttributionReplayOnly || g11.TopKernels[0].NVTXPath != "serve_decode > graph_bs8" {
		t.Errorf("TP1 graph 11 TopKernels = %+v", g11.TopKernels)
	}

	// 2. Text output for single rank (-rank TP0).
	buf.Reset()
	if err := runGraphsCommand([]string{"-rank", "TP0", "-window", "2000000:4000000", pprofPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand text: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"rank TP0",
		"graph 7: captured-in-window",
		"2 replay(s)",
		"flash_attn_decode",
		"model_forward > layer_0 > attention",
		"swiglu_mlp",
		"model_forward > layer_0 > mlp",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q:\n%s", want, out)
		}
	}

	// 3. Text output for pre-captured rank (-rank TP1).
	buf.Reset()
	if err := runGraphsCommand([]string{"-rank", "TP1", "-window", "2000000:4000000", pprofPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand TP1: %v", err)
	}
	out = buf.String()
	for _, want := range []string{
		"rank TP1",
		"graph 11: capture-outside-window",
		"replay NVTX: serve_decode > graph_bs8",
		"gemv_qkv",
		"replay-only",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("TP1 text output missing %q:\n%s", want, out)
		}
	}
}

func TestGraphsFlagErrors(t *testing.T) {
	pprofPath := graphAttributionCapture(t)
	cases := [][]string{
		{"-per-process", "-process", "30", pprofPath},
		{"-per-process", "-rank", "TP0", pprofPath},
		{"-window", "4000000:2000000", pprofPath},
		{"-top", "-1", pprofPath},
		{"-loop-range", "5:15:3", pprofPath},
		{"-visit-anchor", "[", pprofPath},
		{"-visit-anchor", "rmsnorm", "-loop-range", "5:5:3", pprofPath},
		{"-visit-anchor", "rmsnorm", "-loop-range", "5:15:0", pprofPath},
		{"-visit-anchor", "rmsnorm", "-loop-range", "bad", pprofPath},
	}
	for _, args := range cases {
		if err := runGraphsCommand(args, &bytes.Buffer{}); err == nil {
			t.Errorf("runGraphsCommand(%q) succeeded, want error", args)
		}
	}
}

// looped3xGraphCapture builds a single-rank .pprof capture with 2 replays of a
// 40-visit looped 3x CUDA graph (5:15:3: prefix 0..4, layers 5..14 x 3 passes,
// suffix 15..19), where Pass 2 is 1.25x faster than Pass 1 and Pass 3 is 1.333x faster.
func looped3xGraphCapture(t *testing.T) string {
	t.Helper()
	const pid = 40
	b := newProcessJournalBuilder(pid, 1)

	for r := 0; r < 2; r++ {
		corr := uint32(50 + r)
		ts := uint64(1_000_000 + r*10_000_000)
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": pid, "thread_id": 1, "correlation": corr, "start": ts, "end": ts + 2_000,
		})
		ts += 10_000
		nodeID := uint64(1)
		emit := func(name string, dur uint64) {
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": name,
				"start": ts, "end": ts + dur, "device": 0, "stream": 7, "correlation": corr,
				"graph_id": 42, "graph_node_id": nodeID,
			})
			nodeID++
			ts += dur
		}
		for v := 0; v < 40; v++ {
			var d0, d1, d2 uint64
			switch {
			case v < 5:
				d0, d1, d2 = 20_000, 50_000, 30_000 // 100us/visit
			case v < 15:
				d0, d1, d2 = 20_000, 60_000, 40_000 // 120us/visit (Pass 1)
			case v < 25:
				d0, d1, d2 = 16_000, 48_000, 32_000 // 96us/visit (Pass 2, 1.25x)
			case v < 35:
				d0, d1, d2 = 15_000, 45_000, 30_000 // 90us/visit (Pass 3, 1.333x)
			default:
				d0, d1, d2 = 20_000, 50_000, 30_000 // 100us/visit
			}
			emit("fused_add_rmsnorm", d0)
			emit("flash_attn_decode", d1)
			emit("swiglu_mlp", d2)
		}
	}

	files := map[string][]byte{
		"capture.journal": b.finalize(),
	}
	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 1, "empty": 0,
		"generations": []map[string]any{{
			"process": pid, "generation": 1, "role": "target", "command": "sglang::scheduler_TP0",
			"state": "finalized", "selected": true, "disposition": "finalized",
		}},
	}
	cap := testCapture(files, status)

	path := filepath.Join(t.TempDir(), "looped3x.pprof")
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

func TestGraphsCLILooped3xPasses(t *testing.T) {
	pprofPath := looped3xGraphCapture(t)

	// 1. JSON output with -visit-anchor and -loop-range 5:15:3.
	var buf bytes.Buffer
	if err := runGraphsCommand([]string{"-visit-anchor", `^fused_add_rmsnorm$`, "-loop-range", "5:15:3", "-json", pprofPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand json: %v", err)
	}
	var got GraphReport
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, buf.String())
	}
	if got.VisitAnchor != `^fused_add_rmsnorm$` || got.LoopRange != "5:15:3" {
		t.Fatalf("report headers = (%q, %q)", got.VisitAnchor, got.LoopRange)
	}
	if len(got.Ranks) != 1 || len(got.Ranks[0].Graphs) != 1 {
		t.Fatalf("unexpected ranks/graphs: %+v", got.Ranks)
	}
	lp := got.Ranks[0].Graphs[0].LoopPasses
	if lp == nil {
		t.Fatalf("LoopPasses = nil")
	}
	if lp.MatchedReplays != 2 || lp.CompleteReplays != 2 || lp.MinVisits != 40 || lp.MaxVisits != 40 {
		t.Fatalf("LoopPasses summary = %+v", lp)
	}
	if len(lp.Sections) != 5 {
		t.Fatalf("len(Sections) = %d, want 5", len(lp.Sections))
	}
	if lp.Sections[0].Name != "Prefix" || lp.Sections[0].MeanReplayNanos != 500_000 || lp.Sections[0].Launches != 30 {
		t.Errorf("Prefix = %+v", lp.Sections[0])
	}
	if lp.Sections[1].Name != "Pass 1" || lp.Sections[1].MeanReplayNanos != 1_200_000 || lp.Sections[1].Launches != 60 {
		t.Errorf("Pass 1 = %+v", lp.Sections[1])
	}
	if lp.Sections[2].Name != "Pass 2" || lp.Sections[2].MeanReplayNanos != 960_000 || math.Abs(lp.Sections[2].SpeedupVsPass1-1.25) > 1e-6 {
		t.Errorf("Pass 2 = %+v", lp.Sections[2])
	}
	if lp.Sections[3].Name != "Pass 3" || lp.Sections[3].MeanReplayNanos != 900_000 || math.Abs(lp.Sections[3].SpeedupVsPass1-4.0/3.0) > 1e-6 {
		t.Errorf("Pass 3 = %+v", lp.Sections[3])
	}
	if lp.Sections[4].Name != "Suffix" || lp.Sections[4].MeanReplayNanos != 500_000 || lp.Sections[4].Launches != 30 {
		t.Errorf("Suffix = %+v", lp.Sections[4])
	}
	if len(lp.PassComparisons) != 2 || lp.PassComparisons[0].Label != "Pass 2 vs Pass 1" || lp.PassComparisons[1].Label != "Pass 3 vs Pass 1" {
		t.Errorf("PassComparisons = %+v", lp.PassComparisons)
	}

	// 2. Text output.
	buf.Reset()
	if err := runGraphsCommand([]string{"-visit-anchor", `^fused_add_rmsnorm$`, "-loop-range", "5:15:3", pprofPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand text: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		`loop slicing: anchor "^fused_add_rmsnorm$", range 5:15:3`,
		"40 visits/replay, 2/2 complete replay(s)",
		"Prefix",
		"Pass 1",
		"Pass 2",
		"Pass 3",
		"Suffix",
		"1.25x (-20.0%)",
		"1.33x (-25.0%)",
		"Pass 2 vs Pass 1",
		"Pass 3 vs Pass 1",
		"per-layer pass breakdown (mean ns/replay):",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q:\n%s", want, out)
		}
	}
}

func TestGraphsCLICaptureFromMerge(t *testing.T) {
	addNVTXRange := func(b *journalBuilder, pid, tid, id uint32, name string, start, end uint64) {
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "marker", "valid": true, "name": name,
			"process_id": pid, "thread_id": tid, "marker_id": id, "marker_flags": timeline.MarkerStart,
			"start": start, "end": start,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "marker", "valid": true, "name": "",
			"process_id": pid, "thread_id": tid, "marker_id": id, "marker_flags": timeline.MarkerEnd,
			"start": end, "end": end,
		})
	}
	writePprof := func(name string, files map[string][]byte, generations []map[string]any) string {
		status := completeStatus()
		status["capability"] = map[string]any{"clocks_unified": true}
		status["process_completeness"] = map[string]any{
			"schema": 1, "selection": "all", "complete": true, "finalized": len(generations), "empty": 0, "generations": generations,
		}
		cap := testCapture(files, status)
		path := filepath.Join(t.TempDir(), name)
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

	// 1. Capture-only startup .pprof (pid 50): stream capture window with 2 launches
	// under model_startup > layer_0 > (attention, mlp) and NO steady-state replays.
	const capPID = 50
	cb := newProcessJournalBuilder(capPID, 1)
	addNVTXRange(cb, capPID, 1, 1, "model_startup", 100_000, 500_000)
	addNVTXRange(cb, capPID, 1, 2, "layer_0", 120_000, 480_000)
	addNVTXRange(cb, capPID, 1, 3, "attention", 150_000, 250_000)
	addNVTXRange(cb, capPID, 1, 4, "mlp", 260_000, 380_000)
	cb.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaStreamBeginCaptureV10000),
		"process_id": capPID, "thread_id": 1, "correlation": 1, "start": 110_000, "end": 112_000,
	})
	cb.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
		"process_id": capPID, "thread_id": 1, "correlation": 2, "start": 170_000, "end": 175_000,
	})
	cb.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
		"process_id": capPID, "thread_id": 1, "correlation": 3, "start": 280_000, "end": 285_000,
	})
	cb.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaStreamEndCaptureV10000),
		"process_id": capPID, "thread_id": 1, "correlation": 4, "start": 485_000, "end": 490_000,
	})
	captureOnlyPath := writePprof("capture_only.pprof",
		map[string][]byte{"capture.journal": cb.finalize()},
		[]map[string]any{{
			"process": capPID, "generation": 1, "role": "target", "command": "sglang::scheduler_TP0",
			"state": "finalized", "selected": true, "disposition": "finalized",
		}},
	)

	// 2. Steady-state replay-only .pprof (pid 60): 2 replays of GraphID 77, no stream capture.
	const repPID = 60
	rb := newProcessJournalBuilder(repPID, 1)
	addNVTXRange(rb, repPID, 1, 10, "steady_decode", 2_000_000, 4_000_000)
	for i, base := range []uint64{2_100_000, 2_600_000} {
		corr := uint32(30 + i)
		rb.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": repPID, "thread_id": 1, "correlation": corr, "start": base, "end": base + 5_000,
		})
		rb.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "flash_attn_decode",
			"start": base + 10_000, "end": base + 90_000, "device": 0, "stream": 7, "correlation": corr,
			"graph_id": 77, "graph_node_id": 1001,
		})
		rb.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "swiglu_mlp",
			"start": base + 90_000, "end": base + 140_000, "device": 0, "stream": 7, "correlation": corr,
			"graph_id": 77, "graph_node_id": 1002,
		})
	}
	replayOnlyPath := writePprof("replay_only.pprof",
		map[string][]byte{"capture.journal": rb.finalize()},
		[]map[string]any{{
			"process": repPID, "generation": 1, "role": "target", "command": "sglang::scheduler_TP0",
			"state": "finalized", "selected": true, "disposition": "finalized",
		}},
	)

	// Without -capture-from: graph 77 is capture-outside-window / replay-only.
	var buf bytes.Buffer
	if err := runGraphsCommand([]string{"-json", replayOnlyPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand without capture-from: %v", err)
	}
	var before GraphReport
	if err := json.Unmarshal(buf.Bytes(), &before); err != nil {
		t.Fatal(err)
	}
	if before.Ranks[0].Graphs[0].AttributionStatus != timeline.GraphAttributionCaptureOutsideWindow {
		t.Fatalf("without capture-from: status = %q, want capture-outside-window", before.Ranks[0].Graphs[0].AttributionStatus)
	}

	// With -capture-from: graph 77 inherits capture-time NVTX stacks!
	buf.Reset()
	if err := runGraphsCommand([]string{"-capture-from", captureOnlyPath, "-json", replayOnlyPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand with capture-from: %v", err)
	}
	var after GraphReport
	if err := json.Unmarshal(buf.Bytes(), &after); err != nil {
		t.Fatal(err)
	}
	if after.CaptureFrom != captureOnlyPath {
		t.Errorf("CaptureFrom = %q, want %q", after.CaptureFrom, captureOnlyPath)
	}
	g77 := after.Ranks[0].Graphs[0]
	if g77.AttributionStatus != timeline.GraphAttributionCapturedInWindow || g77.CapturedInWindowCount != 4 || g77.ReplayOnlyCount != 0 {
		t.Fatalf("with capture-from: g77 = %+v", g77)
	}
	if len(g77.TopKernels) != 2 || g77.TopKernels[0].NVTXPath != "model_startup > layer_0 > attention" || g77.TopKernels[1].NVTXPath != "model_startup > layer_0 > mlp" {
		t.Errorf("with capture-from: TopKernels = %+v", g77.TopKernels)
	}

	// Text output includes capture-from header and attributed paths.
	buf.Reset()
	if err := runGraphsCommand([]string{"-capture-from", captureOnlyPath, replayOnlyPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand text with capture-from: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"capture-from " + captureOnlyPath,
		"graph 77: captured-in-window",
		"model_startup > layer_0 > attention",
		"model_startup > layer_0 > mlp",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q:\n%s", want, out)
		}
	}

	// Missing -capture-from file returns an error.
	if err := runGraphsCommand([]string{"-capture-from", filepath.Join(t.TempDir(), "nonexistent.pprof"), replayOnlyPath}, &bytes.Buffer{}); err == nil {
		t.Error("expected error for missing -capture-from file")
	}
}

func TestGraphsCLIVisitAnchorFallback(t *testing.T) {
	pprofPath := looped3xGraphCapture(t)
	spec := "flash_fwd_kernel,fused_moe,fused_add_rmsnorm"

	// JSON output reports MatchedAnchor as the winning fallback regex.
	var buf bytes.Buffer
	if err := runGraphsCommand([]string{"-visit-anchor", spec, "-loop-range", "5:15:3", "-json", pprofPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand fallback json: %v", err)
	}
	var got GraphReport
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, buf.String())
	}
	lp := got.Ranks[0].Graphs[0].LoopPasses
	if lp == nil {
		t.Fatal("LoopPasses = nil")
	}
	if lp.MatchedAnchor != "fused_add_rmsnorm" {
		t.Errorf("MatchedAnchor = %q, want %q", lp.MatchedAnchor, "fused_add_rmsnorm")
	}
	if lp.VisitAnchor != spec {
		t.Errorf("VisitAnchor = %q, want %q", lp.VisitAnchor, spec)
	}
	if lp.MinVisits != 40 || lp.MaxVisits != 40 {
		t.Errorf("visits = (%d, %d), want (40, 40)", lp.MinVisits, lp.MaxVisits)
	}

	// Text output prints the matched anchor.
	buf.Reset()
	if err := runGraphsCommand([]string{"-visit-anchor", spec, "-loop-range", "5:15:3", pprofPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand fallback text: %v", err)
	}
	if !strings.Contains(buf.String(), `anchor "fused_add_rmsnorm"`) {
		t.Errorf("text output missing matched anchor:\n%s", buf.String())
	}
}

func TestGraphsCLITableOverflowAndNodeBudget(t *testing.T) {
	origBudget := cudaprof.GraphNodeBudget()
	t.Cleanup(func() {
		cudaprof.SetGraphNodeBudget(origBudget)
	})

	const pid = 70
	b := newProcessJournalBuilder(pid, 1)
	b.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
		"process_id": pid, "thread_id": 1, "correlation": 1, "start": 1_000_000, "end": 1_005_000,
	})
	for i := 0; i < 4; i++ {
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "flash_attn_decode",
			"start": uint64(1_010_000 + i*10_000), "end": uint64(1_018_000 + i*10_000),
			"device": 0, "stream": 7, "correlation": 1,
			"graph_id": 9, "graph_node_id": uint64(500 + i),
		})
	}

	status := completeStatus()
	status["args"] = map[string]any{
		"producer": map[string]any{
			"graph": map[string]any{
				"table":            8192,
				"table_high_water": 8192,
				"table_full":       37,
			},
		},
	}
	status["module_join"] = map[string]any{
		"resolution": map[string]any{
			"table_full": 5,
		},
	}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 1, "empty": 0,
		"generations": []map[string]any{{
			"process": pid, "generation": 1, "role": "target", "command": "sglang::scheduler_TP0",
			"state": "finalized", "selected": true, "disposition": "finalized",
		}},
	}
	cap := testCapture(map[string][]byte{"capture.journal": b.finalize()}, status)
	path := filepath.Join(t.TempDir(), "overflow.pprof")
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

	// JSON with -graph-node-budget 4 triggers both table_full and budget saturation warnings.
	var buf bytes.Buffer
	if err := runGraphsCommand([]string{"-graph-node-budget", "4", "-json", path}, &buf); err != nil {
		t.Fatalf("runGraphsCommand json: %v", err)
	}
	var got GraphReport
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, buf.String())
	}
	if got.TableOverflow == nil {
		t.Fatalf("TableOverflow = nil, want populated overflow report")
	}
	ov := got.TableOverflow
	if ov.GraphArgsTableFull != 37 || ov.ModuleResolutionTableFull != 5 || !ov.BudgetSaturated || ov.ObservedGraphNodes != 4 || ov.GraphNodeBudget != 4 {
		t.Fatalf("TableOverflow = %+v", ov)
	}
	if len(ov.Warnings) != 3 {
		t.Fatalf("len(Warnings) = %d, want 3: %v", len(ov.Warnings), ov.Warnings)
	}

	// Text output prints prominent WARNING banners.
	buf.Reset()
	if err := runGraphsCommand([]string{"-graph-node-budget", "4", path}, &buf); err != nil {
		t.Fatalf("runGraphsCommand text: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"WARNING: graph node table overflow: 37 node(s) dropped (table_full=37",
		"WARNING: module resolution table overflow: table_full=5",
		"WARNING: graph node correlation budget saturated: observed 4 unique graph node(s) >= budget 4",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q:\n%s", want, out)
		}
	}

	// Negative budget is rejected.
	if err := runGraphsCommand([]string{"-graph-node-budget", "-1", path}, &bytes.Buffer{}); err == nil {
		t.Error("expected error for negative -graph-node-budget")
	}
}

func TestGraphsCLIPhaseSplitAndAutoSteadyState(t *testing.T) {
	const pid = 80
	b := newProcessJournalBuilder(pid, 1)

	// Setup phase: stream capture ending at 200_000.
	b.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaStreamBeginCaptureV10000),
		"process_id": pid, "thread_id": 1, "correlation": 1, "start": 100_000, "end": 105_000,
	})
	b.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaStreamEndCaptureV10000),
		"process_id": pid, "thread_id": 1, "correlation": 2, "start": 195_000, "end": 200_000,
	})

	// 1 slow warmup replay of graph 10 (prefill) at t=500_000 (duration 600_000 ns, outlier > 2.5x steady 100_000 ns).
	// Followed by 4 steady replays at period 1_000_000 ns, duration 100_000 ns each:
	//   - graph 10 (prefill): 2 steady replays
	//   - graph 20 (decode):  2 steady replays
	//   - graph 30 (mixed):   1 steady replay (also 100_000 ns)
	type replaySpec struct {
		graphID uint32
		start   uint64
		dur     uint64
		kernels []string
	}
	replays := []replaySpec{
		// Slow warmup outlier (600us vs 100us steady).
		{graphID: 10, start: 500_000, dur: 600_000, kernels: []string{"fmha_prefill_fwd"}},
		// Steady-state replays (period 1_000_000 ns, dur 100_000 ns).
		{graphID: 10, start: 2_000_000, dur: 100_000, kernels: []string{"fmha_prefill_fwd"}},
		{graphID: 20, start: 3_000_000, dur: 100_000, kernels: []string{"flash_attn_decode"}},
		{graphID: 10, start: 4_000_000, dur: 100_000, kernels: []string{"fmha_prefill_fwd"}},
		{graphID: 20, start: 5_000_000, dur: 100_000, kernels: []string{"flash_attn_decode"}},
		{graphID: 30, start: 6_000_000, dur: 100_000, kernels: []string{"fmha_prefill_fwd", "flash_attn_decode"}},
	}
	for i, rp := range replays {
		corr := uint32(100 + i)
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": pid, "thread_id": 1, "correlation": corr, "start": rp.start - 5_000, "end": rp.start,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "graph_trace", "valid": true, "name": "graph_replay",
			"start": rp.start, "end": rp.start + rp.dur, "device": 0, "stream": 7, "correlation": corr,
			"graph_id": rp.graphID,
		})
		each := rp.dur / uint64(len(rp.kernels))
		for kIdx, kName := range rp.kernels {
			ks := rp.start + uint64(kIdx)*each
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": kName,
				"start": ks, "end": ks + each, "device": 0, "stream": 7, "correlation": corr,
				"graph_id": rp.graphID, "graph_node_id": uint64(rp.graphID*100 + uint32(kIdx+1)),
			})
		}
	}

	status := completeStatus()
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 1, "empty": 0,
		"generations": []map[string]any{{
			"process": pid, "generation": 1, "role": "target", "command": "sglang::scheduler_TP0",
			"state": "finalized", "selected": true, "disposition": "finalized",
		}},
	}
	cap := testCapture(map[string][]byte{"capture.journal": b.finalize()}, status)
	path := filepath.Join(t.TempDir(), "phase_steady.pprof")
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

	// Reject combining -auto-steady-state with -window.
	if err := runGraphsCommand([]string{"-auto-steady-state", "-window", "1000000:5000000", path}, &bytes.Buffer{}); err == nil {
		t.Error("expected error combining -auto-steady-state with -window")
	}

	// JSON with -auto-steady-state: trims the 600us warmup replay, keeps 5 steady replays.
	var buf bytes.Buffer
	if err := runGraphsCommand([]string{"-auto-steady-state", "-json", path}, &buf); err != nil {
		t.Fatalf("runGraphsCommand -auto-steady-state json: %v", err)
	}
	var got GraphReport
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, buf.String())
	}
	if got.SteadyState == nil || !got.SteadyState.Detected {
		t.Fatalf("SteadyState = %+v, want Detected=true", got.SteadyState)
	}
	if got.SteadyState.StartNanos != 2_000_000 || got.SteadyState.TrimmedReplays != 1 || got.SteadyState.SteadyReplays != 5 {
		t.Fatalf("SteadyState = %+v, want StartNanos=2000000 TrimmedReplays=1 SteadyReplays=5", got.SteadyState)
	}
	if got.Window != "auto-steady-state" {
		t.Errorf("Window = %q, want auto-steady-state", got.Window)
	}
	rk := got.Ranks[0]
	if rk.TotalGraphs != 3 || rk.TotalReplays != 5 {
		t.Fatalf("TotalGraphs=%d TotalReplays=%d, want 3 and 5 (warmup replay trimmed)", rk.TotalGraphs, rk.TotalReplays)
	}
	phaseByGraph := map[uint32]timeline.Phase{}
	for _, g := range rk.Graphs {
		phaseByGraph[g.GraphID] = g.Phase
	}
	if phaseByGraph[10] != timeline.PhasePrefill || phaseByGraph[20] != timeline.PhaseDecode || phaseByGraph[30] != timeline.PhaseMixed {
		t.Errorf("graph phases = %+v, want {10:prefill, 20:decode, 30:mixed}", phaseByGraph)
	}
	if len(rk.Phases) != 3 {
		t.Fatalf("len(rk.Phases) = %d, want 3 (prefill, decode, mixed): %+v", len(rk.Phases), rk.Phases)
	}

	// Text output prints steady-state window and phase totals.
	buf.Reset()
	if err := runGraphsCommand([]string{"-auto-steady-state", path}, &buf); err != nil {
		t.Fatalf("runGraphsCommand -auto-steady-state text: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"steady-state window: [2000000,",
		"trimmed 1 warmup replay(s), kept 5 steady replay(s)",
		"phases: prefill=1 graph(s) (2 replays",
		"decode=1 graph(s) (2 replays",
		"mixed=1 graph(s) (1 replays",
		"phase prefill",
		"phase decode",
		"phase mixed",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q:\n%s", want, out)
		}
	}
}

func looped3xPMRooflineCapture(t *testing.T) string {
	t.Helper()
	const pid = 45
	b := newProcessJournalBuilder(pid, 1)

	for r := 0; r < 2; r++ {
		corr := uint32(70 + r)
		ts := uint64(1_000_000 + r*2_000_000)
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": pid, "thread_id": 1, "correlation": corr, "start": ts, "end": ts + 2_000,
		})
		ts += 10_000
		nodeID := uint64(1)

		// 8 visits: 0=Prefix, 1..2=Pass 1, 3..4=Pass 2, 5..6=Pass 3, 7=Suffix.
		for v := 0; v < 8; v++ {
			var sm, tensor, dram, l2 float64
			switch {
			case v < 1:
				sm, tensor, dram, l2 = 60, 25, 45, 50
			case v < 3: // Pass 1: cold HBM -> memory-or-latency-bound
				sm, tensor, dram, l2 = 34, 18, 82, 22
			case v < 5: // Pass 2: warm L2 -> tensor-bound
				sm, tensor, dram, l2 = 76, 56, 24, 84
			case v < 7: // Pass 3: warm L2 -> tensor-bound
				sm, tensor, dram, l2 = 82, 62, 18, 90
			default:
				sm, tensor, dram, l2 = 60, 25, 45, 50
			}
			for _, name := range []string{"fused_add_rmsnorm", "gemm_bf16"} {
				start, end := ts, ts+20_000
				b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "kernel", "valid": true, "name": name,
					"start": start, "end": end, "device": 0, "stream": 7, "correlation": corr,
					"graph_id": 99, "graph_node_id": nodeID,
				})
				b.append(wire.KindPMSample, map[string]any{
					"kind": "pmsample", "device": 0, "start": start, "end": end,
					"metrics": map[string]float64{
						"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             sm,
						"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": tensor,
						"nvlrx__bytes.sum.per_second":                                     0,
						"nvltx__bytes.sum.per_second":                                     0,
						"dram__throughput.avg.pct_of_peak_sustained_elapsed":              dram,
						"lts__t_sector_hit_rate.pct":                                      l2,
					},
				})
				nodeID++
				ts = end
			}
		}

		// NVLink collective node in suffix.
		nvlStart, nvlEnd := ts, ts+30_000
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "nccl_allreduce_nvlink",
			"start": nvlStart, "end": nvlEnd, "device": 0, "stream": 7, "correlation": corr,
			"graph_id": 99, "graph_node_id": nodeID,
		})
		b.append(wire.KindPMSample, map[string]any{
			"kind": "pmsample", "device": 0, "start": nvlStart, "end": nvlEnd,
			"metrics": map[string]float64{
				"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":             24.0,
				"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": 0.0,
				"nvlrx__bytes.sum.per_second":                                     60e9,
				"nvltx__bytes.sum.per_second":                                     60e9,
				"dram__throughput.avg.pct_of_peak_sustained_elapsed":              15.0,
			},
		})
		nodeID++
		ts = nvlEnd

		// Short control node in a gap with 0 PM samples -> must report undersampled.
		shortStart, shortEnd := ts+5_000, ts+5_500
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "short_barrier_control",
			"start": shortStart, "end": shortEnd, "device": 0, "stream": 7, "correlation": corr,
			"graph_id": 99, "graph_node_id": nodeID,
		})
	}

	files := map[string][]byte{"capture.journal": b.finalize()}
	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 1, "empty": 0,
		"generations": []map[string]any{{
			"process": pid, "generation": 1, "role": "target", "command": "sglang::scheduler_TP0",
			"state": "finalized", "selected": true, "disposition": "finalized",
		}},
	}
	cap := testCapture(files, status)
	path := filepath.Join(t.TempDir(), "looped3x_roofline.pprof")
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

func TestGraphsCLIPMRooflineLooped3xAndUndersampled(t *testing.T) {
	pprofPath := looped3xPMRooflineCapture(t)

	// 1. JSON output with -roofline, -visit-anchor, -loop-range 1:3:3, -top 0.
	var buf bytes.Buffer
	if err := runGraphsCommand([]string{
		"-roofline", "-visit-anchor", `^fused_add_rmsnorm$`, "-loop-range", "1:3:3", "-top", "0", "-json", pprofPath,
	}, &buf); err != nil {
		t.Fatalf("runGraphsCommand -roofline json: %v", err)
	}
	var got GraphReport
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, buf.String())
	}
	if !got.Roofline {
		t.Fatal("got.Roofline = false, want true")
	}
	if len(got.Ranks) != 1 || len(got.Ranks[0].Graphs) != 1 {
		t.Fatalf("unexpected ranks/graphs: %+v", got.Ranks)
	}
	rk := got.Ranks[0]
	if rk.PMSamples != 34 {
		t.Fatalf("rk.PMSamples = %d, want 34", rk.PMSamples)
	}
	g := rk.Graphs[0]
	if g.PassRoofline == nil {
		t.Fatal("PassRoofline = nil")
	}
	if len(g.PassRoofline.Sections) != 5 || len(g.PassRoofline.Deltas) != 2 {
		t.Fatalf("PassRoofline sections/deltas = %d/%d, want 5/2", len(g.PassRoofline.Sections), len(g.PassRoofline.Deltas))
	}
	d2 := g.PassRoofline.Deltas[0]
	if d2.Label != "Pass 2 vs Pass 1" ||
		d2.SMActivePctDelta == nil || math.Abs(*d2.SMActivePctDelta-42.0) > 1e-6 ||
		d2.TensorPipePctDelta == nil || math.Abs(*d2.TensorPipePctDelta-38.0) > 1e-6 ||
		d2.DRAMActivePctDelta == nil || math.Abs(*d2.DRAMActivePctDelta-(-58.0)) > 1e-6 {
		t.Fatalf("Pass 2 vs Pass 1 delta = %+v", d2)
	}

	var foundNVLink, foundUndersampled bool
	for _, nr := range g.NodeRoofline {
		switch nr.Kernel {
		case "nccl_allreduce_nvlink":
			foundNVLink = true
			if nr.Bottleneck != timeline.RooflineNVLinkBound || nr.NVLinkGBps == nil || math.Abs(nr.NVLinkGBps.Mean-120.0) > 1e-6 {
				t.Errorf("nccl_allreduce_nvlink roofline = %+v", nr)
			}
		case "short_barrier_control":
			foundUndersampled = true
			if nr.Bottleneck != timeline.RooflineUndersampled || nr.SampleHits != 0 || nr.SMActivePct != nil {
				t.Errorf("short_barrier_control roofline = %+v, want undersampled with 0 hits and nil SM", nr)
			}
		}
	}
	if !foundNVLink || !foundUndersampled {
		t.Errorf("missing expected nodes: foundNVLink=%v foundUndersampled=%v", foundNVLink, foundUndersampled)
	}

	// 2. Text output.
	buf.Reset()
	if err := runGraphsCommand([]string{
		"-roofline", "-visit-anchor", `^fused_add_rmsnorm$`, "-loop-range", "1:3:3", "-top", "0", pprofPath,
	}, &buf); err != nil {
		t.Fatalf("runGraphsCommand -roofline text: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"pm-roofline: 34 PM sample(s)",
		"pass PM roofline:",
		"pass-over-pass PM roofline deltas:",
		"Pass 2 vs Pass 1: SM +42.0pp, tensor +38.0pp, DRAM -58.0pp",
		"Pass 3 vs Pass 1: SM +48.0pp, tensor +44.0pp, DRAM -64.0pp",
		"node PM roofline (showing 18):",
		"tensor-bound",
		"nvlink-bound",
		"memory-or-latency-bound",
		"undersampled",
		"short_barrier_control",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q:\n%s", want, out)
		}
	}
}

func TestGraphsCLIPMRooflineWithoutPMSamples(t *testing.T) {
	pprofPath := looped3xGraphCapture(t)
	var buf bytes.Buffer
	if err := runGraphsCommand([]string{"-roofline", "-top", "5", pprofPath}, &buf); err != nil {
		t.Fatalf("runGraphsCommand -roofline without PM samples: %v", err)
	}
	out := buf.String()
	for _, want := range []string{
		"pm-roofline: 0 PM samples (capture with --pm-sampling",
		"node PM roofline (showing 5):",
		"undersampled",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q:\n%s", want, out)
		}
	}
}
