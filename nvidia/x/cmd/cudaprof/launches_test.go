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

// mixedLaunchCapture builds a multi-process .pprof capture with two TP ranks
// (renamed via setproctitle) and mixed graphed + eager kernels both inside and
// outside a named window [2_000_000, 4_000_000].
func mixedLaunchCapture(t *testing.T, commands map[uint64]string) string {
	t.Helper()
	files := map[string][]byte{"capture.journal": newProcessJournalBuilder(10, 1).finalize()}
	generations := []map[string]any{{
		"process": 10, "generation": 1, "role": "target", "command": "python3 -m sglang.launch_server",
		"state": "empty", "selected": true, "disposition": "finalized",
	}}
	for rank := uint64(0); rank < 2; rank++ {
		pid := 20 + rank
		b := newProcessJournalBuilder(pid, 1)
		// Warmup outside window (at 500_000).
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 1, "start": 500_000, "end": 505_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "warmup_init",
			"start": 510_000, "end": 550_000, "device": rank, "stream": 7, "correlation": 1,
		})

		// Inside window [2_000_000, 4_000_000]:
		// 1 graph replay launching 2 graphed kernels (GraphID=9)
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 10, "start": 2_100_000, "end": 2_110_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "decode_attn",
			"start": 2_120_000, "end": 2_220_000, "device": rank, "stream": 7, "correlation": 10, "graph_id": 9,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "decode_ffn",
			"start": 2_220_000, "end": 2_370_000, "device": rank, "stream": 7, "correlation": 10, "graph_id": 9,
		})

		// Eager launches: rank 0 has 3 eager launches (2x prefill_gemm + 1x prefill_norm),
		// rank 1 has 2 eager launches (2x prefill_gemm).
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 11, "start": 2_500_000, "end": 2_505_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "prefill_gemm",
			"start": 2_510_000, "end": 2_610_000, "device": rank, "stream": 7, "correlation": 11,
		})
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaLaunchKernelV7000),
			"process_id": uint32(pid), "thread_id": 1, "correlation": 12, "start": 2_700_000, "end": 2_705_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "prefill_gemm",
			"start": 2_710_000, "end": 2_810_000, "device": rank, "stream": 7, "correlation": 12,
		})
		if rank == 0 {
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernelEx),
				"process_id": uint32(pid), "thread_id": 1, "correlation": 13, "start": 2_900_000, "end": 2_905_000,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "prefill_norm",
				"start": 2_910_000, "end": 2_960_000, "device": rank, "stream": 7, "correlation": 13,
			})
		}

		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": commands[pid],
			"state": "finalized", "selected": true, "disposition": "finalized",
		})
	}
	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 2, "empty": 1, "generations": generations,
	}
	cap := testCapture(files, status)

	path := filepath.Join(t.TempDir(), "serve.pprof")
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

func TestLaunchesCLIMultiProcessNamedWindow(t *testing.T) {
	pprofPath := mixedLaunchCapture(t, map[uint64]string{
		20: "sglang::scheduler_TP0",
		21: "sglang::scheduler_TP1",
	})
	// Verify cudaprof.Open loads the multi-process .pprof cleanly.
	if _, err := cudaprof.Open(pprofPath); err != nil {
		t.Fatalf("cudaprof.Open(%q): %v", pprofPath, err)
	}

	winFile := filepath.Join(t.TempDir(), "windows.txt")
	if err := os.WriteFile(winFile, []byte("prefill 2000000 4000000\n"), 0600); err != nil {
		t.Fatal(err)
	}

	// 1. Named window + -per-process + -rank-pattern + -json
	var buf bytes.Buffer
	if err := runLaunchesCommand([]string{"-per-process", "-rank-pattern", `TP\d+`, "-window", "prefill", "-window-file", winFile, "-top", "5", "-json", pprofPath}, &buf); err != nil {
		t.Fatalf("runLaunchesCommand: %v", err)
	}
	var got LaunchReport
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, buf.String())
	}
	if got.Window != "prefill" || got.WindowNanos != 2_000_000 || got.WindowCount != 1 {
		t.Fatalf("window = (%q, %d, %d), want (prefill, 2000000, 1)", got.Window, got.WindowNanos, got.WindowCount)
	}
	if len(got.Ranks) != 2 {
		t.Fatalf("len(Ranks) = %d, want 2", len(got.Ranks))
	}

	r0 := got.Ranks[0]
	if r0.Rank != "TP0" || r0.Process != 20 {
		t.Errorf("rank 0 = (%q, pid %d), want (TP0, pid 20)", r0.Rank, r0.Process)
	}
	if r0.TotalLaunchCalls != 4 || r0.GraphReplays != 1 {
		t.Errorf("TP0 launches=%d graph_replays=%d, want 4 and 1", r0.TotalLaunchCalls, r0.GraphReplays)
	}
	if r0.GraphKernels.Count != 2 || r0.GraphKernels.TotalNanos != 250_000 {
		t.Errorf("TP0 GraphKernels = %+v, want {2 250000}", r0.GraphKernels)
	}
	if r0.EagerKernels.Count != 3 || r0.EagerKernels.TotalNanos != 250_000 {
		t.Errorf("TP0 EagerKernels = %+v, want {3 250000}", r0.EagerKernels)
	}
	if len(r0.TopEagerKernels) != 2 || r0.TopEagerKernels[0].Kernel != "prefill_gemm" || r0.TopEagerKernels[0].Count != 2 {
		t.Errorf("TP0 TopEagerKernels = %+v", r0.TopEagerKernels)
	}

	r1 := got.Ranks[1]
	if r1.Rank != "TP1" || r1.TotalLaunchCalls != 3 || r1.EagerKernels.Count != 2 {
		t.Errorf("TP1 = %+v, want rank=TP1 launches=3 eager=2", r1)
	}

	// 2. Without -rank-pattern: respects refreshed setproctitle rank names.
	buf.Reset()
	if err := runLaunchesCommand([]string{"-per-process", "-window", "2000000:4000000", "-json", pprofPath}, &buf); err != nil {
		t.Fatalf("runLaunchesCommand start:end: %v", err)
	}
	var rangeReport LaunchReport
	if err := json.Unmarshal(buf.Bytes(), &rangeReport); err != nil {
		t.Fatalf("unmarshal start:end json: %v", err)
	}
	if rangeReport.Ranks[0].Rank != "sglang::scheduler_TP0" || rangeReport.Ranks[1].Rank != "sglang::scheduler_TP1" {
		t.Errorf("setproctitle ranks = [%q, %q], want sglang::scheduler_TP0/TP1", rangeReport.Ranks[0].Rank, rangeReport.Ranks[1].Rank)
	}

	// 3. Single rank selection with -rank and text output.
	buf.Reset()
	if err := runLaunchesCommand([]string{"-rank", "TP0", "-window", "2000000:4000000", pprofPath}, &buf); err != nil {
		t.Fatalf("runLaunchesCommand -rank TP0: %v", err)
	}
	out := buf.String()
	for _, want := range []string{"rank TP0", "cuGraphLaunch", "cuLaunchKernelEx", "prefill_gemm", "graphed: 2 kernels", "eager:   3 kernels"} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q:\n%s", want, out)
		}
	}
}

func TestLaunchesFallbackPIDName(t *testing.T) {
	// Commands with spaces (non-setproctitle argv) fall back to pidP.
	pprofPath := mixedLaunchCapture(t, map[uint64]string{
		20: "python3 -c spawn_main",
		21: "python3 -c spawn_main",
	})
	var buf bytes.Buffer
	if err := runLaunchesCommand([]string{"-per-process", "-window", "2000000:4000000", "-json", pprofPath}, &buf); err != nil {
		t.Fatalf("runLaunchesCommand: %v", err)
	}
	var got LaunchReport
	if err := json.Unmarshal(buf.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Ranks) != 2 || got.Ranks[0].Rank != "pid20" || got.Ranks[1].Rank != "pid21" {
		t.Errorf("fallback ranks = %+v, want pid20 and pid21", got.Ranks)
	}
}

func TestLaunchesFlagErrors(t *testing.T) {
	pprofPath := mixedLaunchCapture(t, map[uint64]string{20: "sglang::scheduler_TP0", 21: "sglang::scheduler_TP1"})
	cases := [][]string{
		{"-per-process", "-process", "20", pprofPath},
		{"-per-process", "-rank", "TP0", pprofPath},
		{"-window", "4000000:2000000", pprofPath},
		{"-top", "-1", pprofPath},
	}
	for _, args := range cases {
		if err := runLaunchesCommand(args, &bytes.Buffer{}); err == nil {
			t.Errorf("runLaunchesCommand(%q) succeeded, want error", args)
		}
	}
}

func prefillDecodeCapture(t *testing.T, graphedPrefill bool) string {
	t.Helper()
	files := map[string][]byte{"capture.journal": newProcessJournalBuilder(10, 1).finalize()}
	generations := []map[string]any{{
		"process": 10, "generation": 1, "role": "target", "command": "python3 -m sglang.launch_server",
		"state": "empty", "selected": true, "disposition": "finalized",
	}}
	for rank := uint64(0); rank < 2; rank++ {
		pid := 30 + rank
		b := newProcessJournalBuilder(pid, 1)

		// 2 graphed decode replays (4 kernels each, 0 staging memcpys).
		for rep := range 2 {
			corr := uint32(10 + rep)
			base := int64(2_000_000 + rep*500_000)
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
				"process_id": uint32(pid), "thread_id": 1, "correlation": corr, "start": base, "end": base + 5_000,
			})
			for k, name := range []string{"BatchDecodeWithPagedKVCacheKernel", "nvjet_bf16_16x64_gemm", "rmsnorm_kernel", "custom_all_reduce_2shot_bf16"} {
				ks := base + 10_000 + int64(k)*20_000
				b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "kernel", "valid": true, "name": name,
					"start": ks, "end": ks + 20_000, "device": rank, "stream": 7, "correlation": corr, "graph_id": 7,
				})
			}
		}

		// Prefill window: either eager (20 eager launches + 4 staging memcpys)
		// or breakable prefill graph (19 graphed + 1 eager, 0 staging memcpys).
		if !graphedPrefill {
			ts := int64(4_000_000)
			for i := range 20 {
				corr := uint32(100 + i)
				name := "rmsnorm_kernel"
				switch i % 5 {
				case 0:
					name = "fa4_prefill_fwd_kernel"
				case 1:
					name = "cutlass_gemm_128x256_bf16"
				case 4:
					name = "custom_all_reduce_2shot_bf16"
					mcCorr := uint32(500 + i)
					b.append(wire.KindAPI, map[string]any{
						"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaMemcpyAsyncV3020),
						"process_id": uint32(pid), "thread_id": 1, "correlation": mcCorr, "start": ts - 5_000, "end": ts - 2_000,
					})
					b.append(wire.KindActivity, map[string]any{
						"kind": "activity", "subtype": "memcpy", "valid": true, "name": "DtoD",
						"start": ts - 2_000, "end": ts, "device": rank, "stream": 7, "correlation": mcCorr,
					})
				}
				b.append(wire.KindAPI, map[string]any{
					"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
					"process_id": uint32(pid), "thread_id": 1, "correlation": corr, "start": ts, "end": ts + 2_000,
				})
				b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "kernel", "valid": true, "name": name,
					"start": ts + 5_000, "end": ts + 45_000, "device": rank, "stream": 7, "correlation": corr,
				})
				ts += 60_000
			}
		} else {
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
				"process_id": uint32(pid), "thread_id": 1, "correlation": 200, "start": 4_000_000, "end": 4_002_000,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "prefill_prepare_metadata",
				"start": 4_005_000, "end": 4_025_000, "device": rank, "stream": 7, "correlation": 200,
			})
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
				"process_id": uint32(pid), "thread_id": 1, "correlation": 201, "start": 4_050_000, "end": 4_055_000,
			})
			gts := int64(4_060_000)
			for i := range 19 {
				name := "rmsnorm_kernel"
				switch i % 5 {
				case 0:
					name = "fa4_prefill_fwd_kernel"
				case 1:
					name = "cutlass_gemm_128x256_bf16"
				case 4:
					name = "custom_all_reduce_2shot_bf16"
				}
				b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "kernel", "valid": true, "name": name,
					"start": gts, "end": gts + 40_000, "device": rank, "stream": 7, "correlation": 201, "graph_id": 42,
				})
				gts += 40_000
			}
		}

		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": fmt.Sprintf("sglang::scheduler_TP%d", rank),
			"state": "finalized", "selected": true, "disposition": "finalized",
		})
	}
	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 2, "empty": 1, "generations": generations,
	}
	cap := testCapture(files, status)
	path := filepath.Join(t.TempDir(), fmt.Sprintf("prefill-decode-%v.pprof", graphedPrefill))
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

func TestLaunchesCLIPrefillDecodeSplitAndBreakableGraph(t *testing.T) {
	eagerPath := prefillDecodeCapture(t, false)
	graphedPath := prefillDecodeCapture(t, true)

	runJSON := func(path string) LaunchReport {
		t.Helper()
		var buf bytes.Buffer
		if err := runLaunchesCommand([]string{"-per-process", "-rank-pattern", `TP\d+`, "-json", path}, &buf); err != nil {
			t.Fatalf("runLaunchesCommand(%s): %v", path, err)
		}
		var rep LaunchReport
		if err := json.Unmarshal(buf.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal %s: %v\n%s", path, err, buf.String())
		}
		return rep
	}

	eagerRep := runJSON(eagerPath)
	graphedRep := runJSON(graphedPath)

	if len(eagerRep.Ranks) != 2 || len(graphedRep.Ranks) != 2 {
		t.Fatalf("rank counts = (%d, %d), want (2, 2)", len(eagerRep.Ranks), len(graphedRep.Ranks))
	}
	for i := range 2 {
		ePF := eagerRep.Ranks[i].PhaseStats(timeline.PhasePrefill)
		eDC := eagerRep.Ranks[i].PhaseStats(timeline.PhaseDecode)
		gPF := graphedRep.Ranks[i].PhaseStats(timeline.PhasePrefill)
		gDC := graphedRep.Ranks[i].PhaseStats(timeline.PhaseDecode)

		if ePF.EagerKernels != 20 || ePF.GraphedKernels != 0 || ePF.GraphReplays != 0 || ePF.MemcpyAround2Shot != 4 {
			t.Errorf("rank %d eager prefill = %+v, want eager=20 graphed=0 replays=0 memcpy=4", i, ePF)
		}
		if eDC.GraphedKernels != 8 || eDC.EagerKernels != 0 || eDC.GraphReplays != 2 || eDC.MemcpyAround2Shot != 0 {
			t.Errorf("rank %d eager decode = %+v, want graphed=8 eager=0 replays=2 memcpy=0", i, eDC)
		}
		if gPF.EagerKernels != 1 || gPF.GraphedKernels != 19 || gPF.GraphReplays != 1 || gPF.MemcpyAround2Shot != 0 {
			t.Errorf("rank %d graphed prefill = %+v, want eager=1 graphed=19 replays=1 memcpy=0", i, gPF)
		}
		if gDC.GraphedKernels != 8 || gDC.EagerKernels != 0 || gDC.GraphReplays != 2 || gDC.MemcpyAround2Shot != 0 {
			t.Errorf("rank %d graphed decode = %+v, want graphed=8 eager=0 replays=2 memcpy=0", i, gDC)
		}
		dropPct := float64(ePF.EagerKernels-gPF.EagerKernels) * 100 / float64(ePF.EagerKernels)
		if dropPct < 90.0 {
			t.Errorf("rank %d eager prefill launch drop = %.1f%%, want >= 90%%", i, dropPct)
		}
	}

	// Verify aligned text table output includes the phases section and columns.
	var textBuf bytes.Buffer
	if err := runLaunchesCommand([]string{"-rank", "TP0", eagerPath}, &textBuf); err != nil {
		t.Fatalf("runLaunchesCommand text: %v", err)
	}
	out := textBuf.String()
	for _, want := range []string{"phases:", "PHASE", "GRAPHED", "EAGER", "REPLAYS", "2SHOT_MEMCPY", "GPU_MS", "prefill", "decode"} {
		if !strings.Contains(out, want) {
			t.Errorf("text output missing %q:\n%s", want, out)
		}
	}
}
