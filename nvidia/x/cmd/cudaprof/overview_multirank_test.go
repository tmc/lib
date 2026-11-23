package main

import (
	"bytes"
	"context"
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
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestMultiRankCollectiveClassification(t *testing.T) {
	cases := []struct {
		kernel         string
		wantOverview   string
		wantSimplified string
	}{
		{"ncclDevKernel_AllReduce_SUM_f16_RING_LL", "comm", "Collective / NVLink"},
		{"sgl_kernel::custom_all_reduce_2shot_multimem", "comm", "Collective / NVLink"},
		{"custom_all_reduce_stage1", "comm", "Collective / NVLink"},
		{"all_reduce_bf16_kernel", "comm", "Collective / NVLink"},
		{"all_gather_nvlink_kernel", "comm", "Collective / NVLink"},
		{"reduce_scatter_fp8_kernel", "comm", "Collective / NVLink"},
		{"all_to_all_moe_dispatch", "comm", "Collective / NVLink"},
		{"multimem_ld_reduce_bf16", "comm", "Collective / NVLink"},
		{"nvls_allreduce_sm100_kernel", "comm", "Collective / NVLink"},
		{"symm_mem_all_reduce_two_shot", "comm", "Collective / NVLink"},
		{"mscclpp_allreduce_kernel", "comm", "Collective / NVLink"},
		{"flashinfer::trtllm_allreduce_fusion_kernel", "comm", "Collective / NVLink"},
		{"flashinfer::allreduce::TwoShotKernel<bf16>", "comm", "Collective / NVLink"},
		// Ensure non-collective FlashInfer attention still classifies as attention.
		{"flashinfer::BatchDecodeWithPagedKVCacheKernel<bf16>", "attn", "FlashInfer / Attention"},
	}
	for _, tc := range cases {
		if got := classifyOverviewKernelFamily("kernel", tc.kernel); got != tc.wantOverview {
			t.Errorf("classifyOverviewKernelFamily(%q) = %q, want %q", tc.kernel, got, tc.wantOverview)
		}
		if got, _ := classifySimplifiedKernelFamily(tc.kernel); got != tc.wantSimplified {
			t.Errorf("classifySimplifiedKernelFamily(%q) = %q, want %q", tc.kernel, got, tc.wantSimplified)
		}
	}
}

func TestMultiRankIdentityAndLabeling(t *testing.T) {
	rankMeta, err := json.Marshal(map[string]any{
		"world_size": 4,
		"ranks": []map[string]any{
			{"tp_rank": 0, "local_rank": 0, "world_size": 4, "device_id": 0, "gpu_uuid": "GPU-gb300-0000", "pid": 2000, "journal": "j0"},
			{"tp_rank": 1, "local_rank": 1, "world_size": 4, "device_id": 1, "gpu_uuid": "GPU-gb300-0001", "pid": 2001, "journal": "j1"},
			{"tp_rank": 2, "local_rank": 2, "world_size": 4, "device_id": 2, "gpu_uuid": "GPU-gb300-0002", "pid": 2002, "journal": "j2"},
			{"tp_rank": 3, "local_rank": 3, "world_size": 4, "device_id": 3, "gpu_uuid": "GPU-gb300-0003", "pid": 2003, "journal": "j3"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	cap := &cudaprof.Capture{
		Files: map[string][]byte{
			"rank-metadata.json": rankMeta,
		},
	}
	procMap := map[uint32]hostProcessInfo{
		1998: {PID: 1998, Name: "sglang::tokenizer", Role: "Tokenizer", Label: "Tokenizer · PID 1998"},
		1999: {PID: 1999, Name: "sglang::scheduler", Role: "Scheduler", Label: "Scheduler · PID 1999"},
		2000: {PID: 2000, Name: "sglang::tp_worker_0", Role: "GPU Worker", Label: "GPU Worker · PID 2000"},
		2001: {PID: 2001, Name: "sglang::tp_worker_1", Role: "GPU Worker", Label: "GPU Worker · PID 2001"},
		2002: {PID: 2002, Name: "sglang::tp_worker_2", Role: "GPU Worker", Label: "GPU Worker · PID 2002"},
		2003: {PID: 2003, Name: "sglang::tp_worker_3", Role: "GPU Worker", Label: "GPU Worker · PID 2003"},
	}

	mr := resolveMultiRankFromRecords(cap, timeline.Records{}, procMap)
	if mr == nil || !mr.active() {
		t.Fatal("expected active multiRankInfo for TP=4 metadata")
	}
	if mr.WorldSize != 4 || len(mr.Ranks) != 4 {
		t.Fatalf("WorldSize=%d len(Ranks)=%d, want 4/4", mr.WorldSize, len(mr.Ranks))
	}
	applyMultiRankToProcesses(procMap, mr)
	for r := 0; r < 4; r++ {
		pid := uint32(2000 + r)
		wantLabel := fmt.Sprintf("TP Rank %d (GPU %d)", r, r)
		if got := procMap[pid].Label; got != wantLabel {
			t.Errorf("PID %d label = %q, want %q", pid, got, wantLabel)
		}
		if procMap[pid].GPUUUID != fmt.Sprintf("GPU-gb300-000%d", r) {
			t.Errorf("PID %d GPUUUID = %q", pid, procMap[pid].GPUUUID)
		}
	}
	if procMap[1998].Label != "Tokenizer · PID 1998" || procMap[1999].Label != "Scheduler · PID 1999" {
		t.Errorf("non-worker roles unexpectedly modified: tok=%q sched=%q", procMap[1998].Label, procMap[1999].Label)
	}
}

func TestMultiRankCrossRankSkewAndGB300FixtureRender(t *testing.T) {
	srcDir := t.TempDir()
	pyFiles := map[string]string{
		"sglang/srt/managers/tokenizer_manager.py": strings.Join([]string{
			"# tokenizer_manager.py",
			"class TokenizerManager:",
			"    def tokenize_request(self, prompt):",
			"        ids = self.tokenizer.encode(prompt)",
			"        self.send_to_scheduler.send_pyobj(ids)",
			"        return ids",
		}, "\n"),
		"sglang/srt/managers/scheduler.py": strings.Join([]string{
			"# scheduler.py",
			"class Scheduler:",
			"    def event_loop_normal(self):",
			"        batch = self.get_next_batch_to_run()",
			"        self.broadcast_batch_metadata(batch)",
			"        return self.run_batch(batch)",
		}, "\n"),
		"sglang/srt/model_executor/model_runner.py": strings.Join([]string{
			"# model_runner.py",
			"import torch",
			"class ModelRunner:",
			"    def forward_decode_tp4(self, batch):",
			"        # GB300 NVLink Multimem 2-shot AllReduce after MLP",
			"        hidden = self.mlp_down_proj(batch.hidden_states)",
			"        hidden = self.tp_group.custom_all_reduce_2shot_multimem(hidden)",
			"        return hidden",
		}, "\n"),
		"sglang/srt/distributed/communication_op.py": strings.Join([]string{
			"# communication_op.py",
			"import threading",
			"def tensor_model_parallel_all_reduce(tensor):",
			"    # Rank 2 Python GIL / host prep stall before NVLS barrier",
			"    with _py_dispatch_lock:",
			"        return custom_all_reduce_2shot_multimem(tensor)",
		}, "\n"),
	}
	for rel, content := range pyFiles {
		full := filepath.Join(srcDir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(full, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	const base = int64(500_000_000_000)
	const us = int64(1_000)
	const ms = int64(1_000_000)

	// 4-GPU GB300 TP=4 metadata.
	rankMeta, err := json.Marshal(map[string]any{
		"world_size": 4,
		"ranks": []map[string]any{
			{"tp_rank": 0, "local_rank": 0, "world_size": 4, "device_id": 0, "gpu_uuid": "GPU-gb300-a1b0", "pid": 4000, "journal": "j0"},
			{"tp_rank": 1, "local_rank": 1, "world_size": 4, "device_id": 1, "gpu_uuid": "GPU-gb300-a1b1", "pid": 4001, "journal": "j1"},
			{"tp_rank": 2, "local_rank": 2, "world_size": 4, "device_id": 2, "gpu_uuid": "GPU-gb300-a1b2", "pid": 4002, "journal": "j2"},
			{"tp_rank": 3, "local_rank": 3, "world_size": 4, "device_id": 3, "gpu_uuid": "GPU-gb300-a1b3", "pid": 4003, "journal": "j3"},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Tokenizer (PID 3998) + Scheduler (PID 3999) + 4 TP workers (PIDs 4000..4003).
	tokWall := mustMarshalJSONL(t,
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::tokenizer", PID: 3998, Session: "gb300", Generation: 1,
			Language: "python", TID: 3998, Time: uint64(base + 400*us), Clock: "monotonic",
			Status: "clock_unavailable", Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "TokenizerManager.tokenize_request", File: "/opt/sglang/python/sglang/srt/managers/tokenizer_manager.py", Line: 4},
			},
		},
	)
	schedWall := mustMarshalJSONL(t,
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::scheduler", PID: 3999, Session: "gb300", Generation: 1,
			Language: "python", TID: 3999, Time: uint64(base + 800*us), Clock: "monotonic",
			Status: "clock_unavailable", Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "Scheduler.event_loop_normal", File: "/opt/sglang/python/sglang/srt/managers/scheduler.py", Line: 4},
			},
		},
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::scheduler", PID: 3999, Session: "gb300", Generation: 1,
			Language: "python", TID: 3999, Time: uint64(base + 1200*us), Clock: "monotonic",
			Status: "clock_unavailable", Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "Socket.send_pyobj", File: "/usr/lib/python3/zmq/sugar/socket.py", Line: 740},
				{Function: "Scheduler.event_loop_normal", File: "/opt/sglang/python/sglang/srt/managers/scheduler.py", Line: 5},
			},
		},
	)

	// Rank 0, 1, 3 normal PyTorch dispatch; Rank 2 hits a 185 us GIL/Wait stall
	// right before the first custom_all_reduce_2shot_multimem barrier (at +3000 us .. +3185 us).
	makeWorkerWall := func(rank int, pid int, stall bool) []byte {
		var samples []any
		samples = append(samples, cudaprof.StackSample{
			Version: 1, Type: "sample", Process: fmt.Sprintf("sglang::tp_worker_%d", rank), PID: pid, Session: "gb300", Generation: 1,
			Language: "python", TID: uint64(pid), Time: uint64(base + 1800*us), Clock: "monotonic",
			Status: "clock_unavailable", Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "ModelRunner.forward_decode_tp4", File: "/opt/sglang/python/sglang/srt/model_executor/model_runner.py", Line: 6},
			},
		})
		if stall {
			samples = append(samples,
				cudaprof.StackSample{
					Version: 1, Type: "sample", Process: fmt.Sprintf("sglang::tp_worker_%d", rank), PID: pid, Session: "gb300", Generation: 1,
					Language: "python", TID: uint64(pid), Time: uint64(base + 2980*us), Clock: "monotonic",
					Status: "clock_unavailable", Provenance: "wall_stack_snapshot",
					Frames: []cudaprof.StackFrame{
						{Function: "threading.Lock.acquire", File: "/usr/lib/python3.11/threading.py", Line: 112},
						{Function: "tensor_model_parallel_all_reduce", File: "/opt/sglang/python/sglang/srt/distributed/communication_op.py", Line: 5},
					},
				},
				cudaprof.StackSample{
					Version: 1, Type: "sample", Process: fmt.Sprintf("sglang::tp_worker_%d", rank), PID: pid, Session: "gb300", Generation: 1,
					Language: "python", TID: uint64(pid), Time: uint64(base + 3120*us), Clock: "monotonic",
					Status: "clock_unavailable", Provenance: "wall_stack_snapshot",
					Frames: []cudaprof.StackFrame{
						{Function: "threading.Lock.acquire", File: "/usr/lib/python3.11/threading.py", Line: 112},
						{Function: "tensor_model_parallel_all_reduce", File: "/opt/sglang/python/sglang/srt/distributed/communication_op.py", Line: 5},
					},
				},
			)
		}
		return mustMarshalJSONL(t, samples...)
	}

	cap := &cudaprof.Capture{
		Files: map[string][]byte{
			"rank-metadata.json":            rankMeta,
			"stacks-python-wall-3998.jsonl": tokWall,
			"stacks-python-wall-3999.jsonl": schedWall,
			"stacks-python-wall-4000.jsonl": makeWorkerWall(0, 4000, false),
			"stacks-python-wall-4001.jsonl": makeWorkerWall(1, 4001, false),
			"stacks-python-wall-4002.jsonl": makeWorkerWall(2, 4002, true),
			"stacks-python-wall-4003.jsonl": makeWorkerWall(3, 4003, false),
		},
	}

	// Build 4 aligned GPU journals (j0..j3) for GB300 TP=4 decode step.
	var activities []timeline.Activity
	var journals []timeline.Journal
	for r := 0; r < 4; r++ {
		jname := fmt.Sprintf("j%d", r)
		journals = append(journals, timeline.Journal{Name: jname, Process: uint64(4000 + r), Generation: 1})
		dev := uint32(r)

		// Decode layer 0 compute: RMSNorm -> FlashInfer Attention -> CUTLASS FP4/BF16 GEMM
		activities = append(activities,
			timeline.Activity{Journal: jname, Device: dev, Stream: 7, Subtype: "kernel", Name: "sgl_kernel::fused_add_rms_norm_kernel", Start: base + 1500*us, End: base + 1720*us},
			timeline.Activity{Journal: jname, Device: dev, Stream: 7, Subtype: "kernel", Name: "flashinfer::BatchDecodeWithPagedKVCacheKernel<bf16>", Start: base + 1740*us, End: base + 2350*us},
			timeline.Activity{Journal: jname, Device: dev, Stream: 7, Subtype: "kernel", Name: "cutlass_100_tensorop_bf16_gemm_128x128", Start: base + 2370*us, End: base + 2960*us},
		)

		// Barrier 1: custom_all_reduce_2shot_multimem — Ranks 0,1,3 arrive at +3000 us;
		// Rank 2 is delayed by exactly 185 us (arrives at +3185 us), all finish at +3420 us.
		arr1 := base + 3000*us
		if r == 2 {
			arr1 = base + 3185*us // 185 us straggler skew!
		}
		activities = append(activities,
			timeline.Activity{Journal: jname, Device: dev, Stream: 7, Subtype: "kernel", Name: "sgl_kernel::custom_all_reduce_2shot_multimem", Start: arr1, End: base + 3420*us},
		)

		// Decode layer 1 compute: Triton MoE -> CUTLASS GEMM -> FlashInfer NVLS AllReduce
		activities = append(activities,
			timeline.Activity{Journal: jname, Device: dev, Stream: 7, Subtype: "kernel", Name: "triton_poi_fused_silu_mul_0", Start: base + 3460*us, End: base + 3920*us},
			timeline.Activity{Journal: jname, Device: dev, Stream: 7, Subtype: "kernel", Name: "cutlass_100_tensorop_fp8_gemm_256x128", Start: base + 3950*us, End: base + 4650*us},
		)

		// Barrier 2: flashinfer::trtllm_allreduce_fusion_kernel (small 25 us skew on Rank 1)
		arr2 := base + 4700*us
		if r == 1 {
			arr2 = base + 4725*us
		}
		activities = append(activities,
			timeline.Activity{Journal: jname, Device: dev, Stream: 7, Subtype: "kernel", Name: "flashinfer::trtllm_allreduce_fusion_kernel", Start: arr2, End: base + 4980*us},
			timeline.Activity{Journal: jname, Device: dev, Stream: 7, Subtype: "kernel", Name: "top_k_top_p_sampling_from_probs_kernel", Start: base + 5020*us, End: base + 5280*us},
		)
	}

	records := timeline.Records{
		Journals: journals,
		Ranges: []timeline.Range{
			{Journal: "j0", Name: "nvtx:batch decode_tp4", Process: 4000, Thread: 4000, Start: base, End: base + 5500*us},
			{Journal: "j0", Name: "nvtx:token 0", Process: 4000, Thread: 4000, Start: base + 1450*us, End: base + 5350*us},
		},
		Activities: activities,
	}

	host := resolveOverviewHost(cap, records, srcDir)
	if host == nil {
		t.Fatal("expected non-nil overviewHostData for GB300 TP=4 capture")
	}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimelineWithHost(records, report, nil, host)

	if tl.WorldSize != 4 || len(tl.Ranks) != 4 {
		t.Fatalf("WorldSize=%d len(Ranks)=%d, want 4/4", tl.WorldSize, len(tl.Ranks))
	}
	if len(tl.Streams) != 4 {
		t.Fatalf("len(Streams) = %d, want 4", len(tl.Streams))
	}
	for r := 0; r < 4; r++ {
		want := fmt.Sprintf("TP Rank %d (GPU %d)", r, r)
		if tl.Streams[r].Label != want {
			t.Errorf("Streams[%d].Label = %q, want %q", r, tl.Streams[r].Label, want)
		}
		if tl.Ranks[r].DutyPct <= 0 || tl.Ranks[r].ExposedCommPct <= 0 {
			t.Errorf("Ranks[%d] duty=%.2f%% exposedComm=%.2f%%, expected >0", r, tl.Ranks[r].DutyPct, tl.Ranks[r].ExposedCommPct)
		}
	}

	if len(tl.SkewEvents) != 2 {
		t.Fatalf("len(SkewEvents) = %d, want 2: %+v", len(tl.SkewEvents), tl.SkewEvents)
	}
	first := tl.SkewEvents[0]
	if first.SkewNanos != 185*us {
		t.Errorf("first skew = %d ns, want %d ns (185 us)", first.SkewNanos, 185*us)
	}
	if first.StragglerRank != 2 {
		t.Errorf("first straggler rank = %d, want 2", first.StragglerRank)
	}
	wantLabel := "AllReduce skew 185 us (straggler: Rank 2)"
	if first.Label != wantLabel {
		t.Errorf("first skew label = %q, want %q", first.Label, wantLabel)
	}
	if first.StragglerHostLabel == "" || first.StragglerSiteID == "" {
		t.Errorf("expected straggler linked to Rank 2 Host · Python span & source site, got host=%q site=%q", first.StragglerHostLabel, first.StragglerSiteID)
	}
	if first.StragglerIdleNanos <= 0 {
		t.Errorf("expected positive pre-barrier idle on Rank 2, got %d", first.StragglerIdleNanos)
	}
	if tl.Summary.MaxSkewNanos != 185*us || tl.Summary.MaxSkewStraggler != "Rank 2" {
		t.Errorf("Summary max skew = %d (%s), want 185us (Rank 2)", tl.Summary.MaxSkewNanos, tl.Summary.MaxSkewStraggler)
	}

	// Render standalone HTML and verify structure + write fixture to requested path if parent exists.
	res := overviewResult{
		Capture:      "gb300-tp4-sglang.pprof",
		Completeness: "passed",
		Overview:     report,
		Raw:          overviewRaw(records, report),
		timeline:     &tl,
	}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, res); err != nil {
		t.Fatal(err)
	}
	html := buf.String()
	for _, want := range []string{
		`TP=4`,
		`TP Rank 0 (GPU 0)`,
		`TP Rank 1 (GPU 1)`,
		`TP Rank 2 (GPU 2)`,
		`TP Rank 3 (GPU 3)`,
		`Cross-Rank Skew`,
		`AllReduce skew 185 us (straggler: Rank 2)`,
		`Collective / NVLink`,
		`id="tl-max-skew"`,
		`communication_op.py`,
	} {
		if !strings.Contains(html, want) {
			t.Errorf("rendered HTML missing %q", want)
		}
	}
	if strings.Contains(html, "<script>") {
		t.Error("HTML must not contain bare <script> tag")
	}
	if buf.Len() >= 2*1024*1024 {
		t.Errorf("HTML size %d exceeds 2 MB cap", buf.Len())
	}

	// If GB300_TP4_RENDER_OUT is set, write the rendered fixture HTML to disk.
	if outPath := os.Getenv("GB300_TP4_RENDER_OUT"); outPath != "" {
		if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(outPath, buf.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	_ = ms
}

func TestExportSimplifiedMultiRankTracksAndSkew(t *testing.T) {
	const base = uint64(10_000_000)
	const us = uint64(1_000)

	rankMeta, err := json.Marshal(map[string]any{
		"world_size": 4,
		"ranks": []map[string]any{
			{"tp_rank": 0, "local_rank": 0, "world_size": 4, "device_id": 0, "gpu_uuid": "GPU-gb300-0", "pid": 5000},
			{"tp_rank": 1, "local_rank": 1, "world_size": 4, "device_id": 1, "gpu_uuid": "GPU-gb300-1", "pid": 5001},
			{"tp_rank": 2, "local_rank": 2, "world_size": 4, "device_id": 2, "gpu_uuid": "GPU-gb300-2", "pid": 5002},
			{"tp_rank": 3, "local_rank": 3, "world_size": 4, "device_id": 3, "gpu_uuid": "GPU-gb300-3", "pid": 5003},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	files := map[string][]byte{
		"rank-metadata.json": rankMeta,
	}
	for r := 0; r < 4; r++ {
		b := newJournalBuilder()
		pid := uint32(5000 + r)
		dev := uint32(r)
		if r == 0 {
			b.traceMarker("batch_tp4", "sglang", 1, markerFlagStart, pid, pid, base)
			b.traceMarker("batch_tp4", "sglang", 1, markerFlagEnd, pid, pid, base+4_000*us)
		}
		b.traceActivity("kernel", "flashinfer::BatchDecodeWithPagedKVCacheKernel<bf16>", dev, 7, base+500*us, base+1_500*us, uint32(10+r))
		arr := base + 1_600*us
		if r == 2 {
			arr = base + 1_785*us // 185 us straggler skew on Rank 2
		}
		b.traceActivity("kernel", "sgl_kernel::custom_all_reduce_2shot_multimem", dev, 7, arr, base+2_100*us, uint32(20+r))
		b.traceActivity("kernel", "cutlass_100_tensorop_bf16_gemm", dev, 7, base+2_200*us, base+3_200*us, uint32(30+r))
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver",
			"start": base + 400*us, "end": base + 450*us,
			"process_id": pid, "thread_id": pid,
			"correlation": uint32(10 + r), "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
		})
		files[fmt.Sprintf("timeline-rank%d.jsonl", r)] = b.build(uint64(pid), 1)
	}

	dir := t.TempDir()
	capturePath := filepath.Join(dir, "gb300-tp4.pprof")
	writeCompleteTraceCapture(t, capturePath, files, completeStatus())

	outPath := filepath.Join(dir, "gb300-tp4-simplified.pftrace")
	if err := runExport(context.Background(), []string{"-simplified", "-o", outPath, capturePath}, &bytes.Buffer{}); err != nil {
		t.Fatalf("runExport(-simplified) failed: %v", err)
	}
	data, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	parsed := parseSimplifiedTrace(t, data)

	for _, wantTrack := range []string{
		simplifiedTrackFindings,
		simplifiedTrackCrossRankSkew,
		"4. Coalesced Op/Family Rollup [TP Rank 0 (GPU 0)]",
		"4. Coalesced Op/Family Rollup [TP Rank 1 (GPU 1)]",
		"4. Coalesced Op/Family Rollup [TP Rank 2 (GPU 2)]",
		"4. Coalesced Op/Family Rollup [TP Rank 3 (GPU 3)]",
	} {
		if !slices.Contains(parsed.trackOrder, wantTrack) {
			t.Errorf("missing expected track %q in trackOrder %v", wantTrack, parsed.trackOrder)
		}
	}

	skewEvs := parsed.eventsByTrack[simplifiedTrackCrossRankSkew]
	sawSkew := false
	for _, ev := range skewEvs {
		if ev.name == "AllReduce skew 185 us (straggler: Rank 2)" {
			sawSkew = true
		}
	}
	if !sawSkew {
		t.Errorf("Cross-Rank Skew track missing expected 185 us Rank 2 straggler slice; got %+v", skewEvs)
	}

	sawCollective := false
	for _, ev := range parsed.eventsByTrack["4. Coalesced Op/Family Rollup [TP Rank 2 (GPU 2)]"] {
		if strings.Contains(ev.name, "Collective / NVLink") {
			sawCollective = true
		}
	}
	if !sawCollective {
		t.Errorf("Rank 2 op rollup track missing Collective / NVLink slice")
	}

	sawRankSummary := false
	sawSkewFinding := false
	for _, ev := range parsed.eventsByTrack[simplifiedTrackFindings] {
		if strings.Contains(ev.name, "Multi-rank:") && strings.Contains(ev.name, "TP Rank 0 (GPU 0)") {
			sawRankSummary = true
		}
		if strings.Contains(ev.name, "Max cross-rank skew: AllReduce skew 185 us (straggler: Rank 2)") {
			sawSkewFinding = true
		}
	}
	if !sawRankSummary || !sawSkewFinding {
		t.Errorf("Findings track missing multi-rank summary (%v) or skew finding (%v)", sawRankSummary, sawSkewFinding)
	}
}
