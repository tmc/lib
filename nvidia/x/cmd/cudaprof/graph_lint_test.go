package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func graphLintTestCapture(t *testing.T) string {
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

	// Rank 0 (pid 30):
	// - Breakable prefill with intentional FA4 attention split between graph 10 and graph 11 (num_tokens=130)
	// - Real decode fallback triggered by cuStreamSynchronize with overlapping Python wall stack sample (num_tokens=5)
	{
		const pid = 30
		b := newProcessJournalBuilder(pid, 1)
		addNVTXRange(b, pid, 1, 1, "sglang:tp_worker.forward_batch_generation mode=extend bs=1 num_tokens=130 cuda_graph=true", 1_990_000, 2_500_000)
		addNVTXRange(b, pid, 1, 2, "sglang:tp_worker.forward_batch_generation mode=decode bs=5 num_tokens=5 cuda_graph=true", 2_990_000, 3_500_000)

		// Prefill segment 0 (graph 10) -> intentional FA4 attention -> prefill segment 1 (graph 11)
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": pid, "thread_id": 1, "correlation": 1, "start": 2_000_000, "end": 2_005_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "cutlass_gemm_prefill_seg0",
			"start": 2_010_000, "end": 2_100_000, "device": 0, "stream": 7, "correlation": 1, "graph_id": 10, "graph_node_id": 101,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": pid, "thread_id": 1, "correlation": 2, "start": 2_110_000, "end": 2_115_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "fa4_prefill_fwd_bf16",
			"start": 2_120_000, "end": 2_220_000, "device": 0, "stream": 7, "correlation": 2, "graph_id": 0,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": pid, "thread_id": 1, "correlation": 3, "start": 2_230_000, "end": 2_235_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "cutlass_gemm_prefill_seg1",
			"start": 2_240_000, "end": 2_330_000, "device": 0, "stream": 7, "correlation": 3, "graph_id": 11, "graph_node_id": 102,
		})

		// Decode graph 20 -> cuStreamSynchronize -> real eager fallback
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": pid, "thread_id": 1, "correlation": 4, "start": 3_000_000, "end": 3_005_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "gemv_decode_qkv",
			"start": 3_010_000, "end": 3_100_000, "device": 0, "stream": 7, "correlation": 4, "graph_id": 20, "graph_node_id": 201,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuStreamSynchronize),
			"process_id": pid, "thread_id": 1, "correlation": 5, "start": 3_120_000, "end": 3_130_000,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": pid, "thread_id": 1, "correlation": 6, "start": 3_135_000, "end": 3_140_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "rms_norm_eager_fallback",
			"start": 3_145_000, "end": 3_210_000, "device": 0, "stream": 7, "correlation": 6, "graph_id": 0,
		})

		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": "sglang::scheduler_TP0",
			"state": "finalized", "selected": true, "disposition": "finalized",
		})

		// Python wall stack sample overlapping pid 30's cuStreamSynchronize fallback.
		stackLines := strings.Join([]string{
			`{"version":1,"type":"sample","process":"p30","pid":30,"session":"s1","generation":1,"language":"python","tid":1,"time":3125000,"clock":"monotonic","status":"clock_unavailable","provenance":"wall_stack_snapshot","frames":[{"file":"sglang/srt/model_executor/cuda_graph_runner.py","line":412,"function":"replay_prepare"},{"file":"sglang/srt/model_executor/model_runner.py","line":800,"function":"forward_decode"}]}`,
			`{"version":1,"type":"coverage","process":"p30","pid":30,"session":"s1","generation":1,"language":"python","clock":"monotonic","status":"clock_unavailable","provenance":"wall_stack_snapshot","attempted":1,"recorded":1,"dropped":0,"final":true}`,
		}, "\n") + "\n"
		files["stacks-python-wall-30-1.jsonl"] = []byte(stackLines)
	}

	// Rank 1 (pid 31): no Python stacks, real fallback triggered by cuMemcpyDtoH_v2,
	// plus two decode step token counts (M=5, M=17).
	{
		const pid = 31
		b := newProcessJournalBuilder(pid, 1)
		addNVTXRange(b, pid, 1, 10, "sglang:tp_worker.forward_batch_generation mode=decode bs=5 num_tokens=5 cuda_graph=true", 1_990_000, 2_500_000)
		addNVTXRange(b, pid, 1, 11, "sglang:tp_worker.forward_batch_generation mode=decode bs=17 num_tokens=17 cuda_graph=true", 2_990_000, 3_500_000)

		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": pid, "thread_id": 1, "correlation": 10, "start": 2_000_000, "end": 2_005_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "gemv_decode_qkv",
			"start": 2_010_000, "end": 2_100_000, "device": 1, "stream": 8, "correlation": 10, "graph_id": 21, "graph_node_id": 301,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuMemcpyDtoHV2),
			"process_id": pid, "thread_id": 1, "correlation": 11, "start": 2_120_000, "end": 2_130_000,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": pid, "thread_id": 1, "correlation": 12, "start": 2_135_000, "end": 2_140_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "eager_dtoh_fallback_op",
			"start": 2_145_000, "end": 2_210_000, "device": 1, "stream": 8, "correlation": 12, "graph_id": 0,
		})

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

	path := filepath.Join(t.TempDir(), "graph_lint.pprof")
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

func TestGraphLintCLIPerProcessAndAttribution(t *testing.T) {
	pprofPath := graphLintTestCapture(t)

	var out bytes.Buffer
	if err := runGraphLintCommand([]string{"-per-process", "-json", pprofPath}, &out); err != nil {
		t.Fatalf("runGraphLintCommand(-per-process -json): %v", err)
	}
	var report GraphLintCLIReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, out.String())
	}
	if len(report.Ranks) != 2 {
		t.Fatalf("len(Ranks) = %d, want 2", len(report.Ranks))
	}

	// TP0: 1 intentional attention split + 1 real fallback with Python stack + CUDA API.
	tp0 := report.Ranks[0]
	if tp0.IntentionalAttentionSplits != 1 || tp0.RealFallbacks != 1 {
		t.Fatalf("TP0 splits=%d fallbacks=%d, want 1 and 1", tp0.IntentionalAttentionSplits, tp0.RealFallbacks)
	}
	var foundSplit, foundPyFallback bool
	for _, b := range tp0.Bursts {
		if b.Class == advise.EagerClassIntentionalAttentionSplit {
			foundSplit = true
		}
		if b.Class == advise.EagerClassRealFallback {
			foundPyFallback = true
			if b.PythonCause == nil || b.PythonCause.Function != "replay_prepare" || b.PythonCause.Line != 412 {
				t.Errorf("TP0 PythonCause = %+v, want replay_prepare:412", b.PythonCause)
			}
			if b.Trigger == nil || b.Trigger.API != "cuStreamSynchronize" {
				t.Errorf("TP0 Trigger = %+v, want cuStreamSynchronize", b.Trigger)
			}
		}
	}
	if !foundSplit || !foundPyFallback {
		t.Errorf("TP0 missing expected bursts: foundSplit=%v foundPyFallback=%v", foundSplit, foundPyFallback)
	}
	if tp0.PrefillPadWaste == nil || tp0.PrefillPadWaste.CurrentBucketCount != 58 || tp0.PrefillPadWaste.SavedGraphs != 57 {
		t.Errorf("TP0 PrefillPadWaste = %+v, want 58 buckets and 57 saved graphs", tp0.PrefillPadWaste)
	}

	// TP1: 0 intentional splits, 1 real fallback without Python stacks -> CUDA API + stream position.
	tp1 := report.Ranks[1]
	if tp1.IntentionalAttentionSplits != 0 || tp1.RealFallbacks != 1 {
		t.Fatalf("TP1 splits=%d fallbacks=%d, want 0 and 1", tp1.IntentionalAttentionSplits, tp1.RealFallbacks)
	}
	fb := tp1.Bursts[0]
	if fb.PythonCause != nil {
		t.Errorf("TP1 PythonCause = %+v, want nil (no stacks for pid 31)", fb.PythonCause)
	}
	if fb.Trigger == nil || fb.Trigger.API != "cuMemcpyDtoH_v2" {
		t.Errorf("TP1 Trigger = %+v, want cuMemcpyDtoH_v2", fb.Trigger)
	}
	if fb.StreamPosition.Stream != 8 || fb.StreamPosition.StreamOrdinal != 2 {
		t.Errorf("TP1 StreamPosition = %+v, want stream=8 ordinal=2", fb.StreamPosition)
	}
}

func TestGraphLintCLIRankCustomBucketsAndWindow(t *testing.T) {
	pprofPath := graphLintTestCapture(t)

	var out bytes.Buffer
	err := runGraphLintCommand([]string{
		"-rank", "TP1",
		"-decode-buckets", "1,8,32,128",
		"-max-buckets", "2",
		"-json",
		pprofPath,
	}, &out)
	if err != nil {
		t.Fatalf("runGraphLintCommand(-rank TP1): %v", err)
	}
	var report GraphLintCLIReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("unmarshal json: %v", err)
	}
	if len(report.Ranks) != 1 {
		t.Fatalf("len(Ranks) = %d, want 1", len(report.Ranks))
	}
	pad := report.Ranks[0].DecodePadWaste
	if pad == nil {
		t.Fatal("DecodePadWaste is nil")
	}
	if !slices.Equal(pad.CurrentBuckets, []int{1, 8, 32, 128}) {
		t.Errorf("CurrentBuckets = %v, want [1 8 32 128]", pad.CurrentBuckets)
	}
	if !slices.Equal(pad.RecommendedBuckets, []int{5, 17}) {
		t.Errorf("RecommendedBuckets = %v, want [5 17]", pad.RecommendedBuckets)
	}
	if pad.SavedGraphs != 2 || pad.RecommendedPadWastePct != 0 {
		t.Errorf("SavedGraphs=%d RecommendedPadWastePct=%.2f, want 2 and 0", pad.SavedGraphs, pad.RecommendedPadWastePct)
	}

	// Text output with -window and help flag.
	var textOut bytes.Buffer
	if err := runGraphLintCommand([]string{"-window", "1900000:3600000", pprofPath}, &textOut); err != nil {
		t.Fatalf("runGraphLintCommand(-window text): %v", err)
	}
	for _, want := range []string{"CUDA Graph Lint", "intentional_attention_split", "real_fallback", "cuStreamSynchronize", "Bucket pad-waste"} {
		if !strings.Contains(textOut.String(), want) {
			t.Errorf("text output missing %q:\n%s", want, textOut.String())
		}
	}

	var helpOut bytes.Buffer
	if err := runGraphLintCommand([]string{"-h"}, &helpOut); err != nil {
		t.Fatalf("runGraphLintCommand(-h): %v", err)
	}
	if !strings.Contains(helpOut.String(), "cudaprof graph-lint") {
		t.Errorf("help output missing usage:\n%s", helpOut.String())
	}
}
