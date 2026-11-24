package main

import (
	"bytes"
	"encoding/json"
	"fmt"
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
	}
	for _, args := range cases {
		if err := runGraphsCommand(args, &bytes.Buffer{}); err == nil {
			t.Errorf("runGraphsCommand(%q) succeeded, want error", args)
		}
	}
}
