package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func mustMarshalJSONL(t *testing.T, items ...any) []byte {
	t.Helper()
	var buf bytes.Buffer
	for _, it := range items {
		b, err := json.Marshal(it)
		if err != nil {
			t.Fatal(err)
		}
		buf.Write(b)
		buf.WriteByte('\n')
	}
	return buf.Bytes()
}

func TestOverviewPythonOpFamilyClassification(t *testing.T) {
	cases := []struct {
		kernel string
		want   string
	}{
		{"flashinfer::BatchDecodeWithPagedKVCacheKernel<half>", "attn"},
		{"flashinfer::BatchPrefillWithPagedKVCacheKernel", "attn"},
		{"triton_poi_fused_silu_mul_0", "triton"},
		{"triton_red_fused_add_0", "triton"},
		{"fused_moe_kernel_bf16", "triton"},
		{"cutlass_80_tensorop_bf16_s16816gemm_bf16_128x128", "gemm"},
		{"nvjet_tst_128x128_64x4_2x1_v_bz_TNT", "gemm"},
		{"ampere_bf16_s16816gemm_bf16_64x64", "gemm"},
		{"ncclDevKernel_AllReduce_SUM_f16_RING_LL", "comm"},
		{"sgl_kernel::custom_all_reduce_stage1", "comm"},
		{"sgl_kernel::fused_add_rms_norm_kernel", "norm"},
		{"apply_rotary_pos_emb_kernel", "norm"},
		{"top_k_top_p_sampling_from_probs_kernel", "sample"},
		{"flashinfer::sampling::MinPSamplingFromProbs", "attn"},
		{"sgl_kernel::top_k_renorm_prob", "sample"},
	}
	for _, tc := range cases {
		got := classifyOverviewKernelFamily("kernel", tc.kernel)
		if got != tc.want {
			t.Errorf("classifyOverviewKernelFamily(%q) = %q, want %q", tc.kernel, got, tc.want)
		}
	}
}

func TestOverviewPythonMultiProcessWallAndLaunchStacks(t *testing.T) {
	srcDir := t.TempDir()
	// Create nested Python source files mirroring an SGLang checkout.
	pyFiles := map[string]string{
		"sglang/srt/managers/tokenizer_manager.py": strings.Join([]string{
			"# tokenizer_manager.py",
			"import zmq",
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
			"        recv_reqs = self.recv_requests()",
			"        batch = self.get_next_batch_to_run()",
			"        return self.run_batch(batch)",
		}, "\n"),
		"sglang/srt/model_executor/model_runner.py": strings.Join([]string{
			"# model_runner.py",
			"import torch",
			"class ModelRunner:",
			"    def forward_decode(self, batch):",
			"        # launch FlashInfer + CUTLASS kernels",
			"        out = self.model.forward(batch.input_ids)",
			"        return out",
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

	const base = int64(100_000_000_000)
	const ms = int64(1_000_000)

	// Build stacks-python-wall-*.jsonl for 3 SGLang processes:
	// PID 1001: Tokenizer (tokenizer + ZMQ/IPC)
	// PID 1002: Scheduler (scheduler + GIL/wait during 12 ms GPU idle canyon)
	// PID 1003: GPU Worker (PyTorch dispatch)
	tokWall := mustMarshalJSONL(t,
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::tokenizer", PID: 1001, Session: "s1", Generation: 1,
			Language: "python", TID: 1001, Time: uint64(base + 3*ms), Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "TokenizerManager.tokenize_request", File: "/opt/sglang/python/sglang/srt/managers/tokenizer_manager.py", Line: 5},
			},
		},
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::tokenizer", PID: 1001, Session: "s1", Generation: 1,
			Language: "python", TID: 1001, Time: uint64(base + 5*ms), Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "Socket.send_pyobj", File: "/usr/lib/python3/zmq/sugar/socket.py", Line: 740},
				{Function: "TokenizerManager.tokenize_request", File: "/opt/sglang/python/sglang/srt/managers/tokenizer_manager.py", Line: 6},
			},
		},
	)
	schedWall := mustMarshalJSONL(t,
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::scheduler", PID: 1002, Session: "s1", Generation: 1,
			Language: "python", TID: 1002, Time: uint64(base + 4*ms), Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "Scheduler.get_next_batch_to_run", File: "/opt/sglang/python/sglang/srt/managers/scheduler.py", Line: 5},
			},
		},
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::scheduler", PID: 1002, Session: "s1", Generation: 1,
			Language: "python", TID: 1002, Time: uint64(base + 8*ms), Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "Scheduler.get_next_batch_to_run", File: "/opt/sglang/python/sglang/srt/managers/scheduler.py", Line: 5},
			},
		},
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::scheduler", PID: 1002, Session: "s1", Generation: 1,
			Language: "python", TID: 1002, Time: uint64(base + 11*ms), Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "threading.Condition.wait", File: "/usr/lib/python3.11/threading.py", Line: 320},
				{Function: "Scheduler.event_loop_normal", File: "/opt/sglang/python/sglang/srt/managers/scheduler.py", Line: 4},
			},
		},
	)
	workerLaunch := mustMarshalJSONL(t,
		cudaprof.StackRecord{
			Version: 1, Process: "sglang::tp_worker", PID: 1003, Session: "s1", Generation: 1,
			Language: "python", Attribution: "submission", ExternalKind: 1, ExternalID: 42, Status: "attached",
			Frames: []cudaprof.StackFrame{
				{Function: "ModelRunner.forward_decode", File: "/opt/sglang/python/sglang/srt/model_executor/model_runner.py", Line: 6},
			},
		},
	)
	workerWall := mustMarshalJSONL(t,
		cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "sglang::tp_worker", PID: 1003, Session: "s1", Generation: 1,
			Language: "python", TID: 1003, Time: uint64(base + 1*ms), Clock: "monotonic", Status: "clock_unavailable",
			Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{
				{Function: "ModelRunner.forward_decode", File: "/opt/sglang/python/sglang/srt/model_executor/model_runner.py", Line: 6},
			},
		},
	)

	cap := &cudaprof.Capture{
		Files: map[string][]byte{
			"stacks-python-wall-1001.jsonl": tokWall,
			"stacks-python-wall-1002.jsonl": schedWall,
			"stacks-python-wall-1003.jsonl": workerWall,
			"stacks-python-1003.jsonl":      workerLaunch,
		},
	}

	records := timeline.Records{
		Ranges: []timeline.Range{
			{Journal: "j0", Name: "nvtx:batch decode", Process: 1003, Thread: 1003, Start: base, End: base + 22*ms},
		},
		Calls: []timeline.Call{
			{Journal: "j0", Domain: "driver", CallbackID: 1, Process: 1003, Thread: 1003, Start: base + 12*ms, End: base + 14*ms},
		},
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "sgl_kernel::fused_add_rms_norm_kernel", Start: base + 1*ms, End: base + 2*ms},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "flashinfer::BatchDecodeWithPagedKVCacheKernel", Start: base + 2*ms, End: base + 3*ms},
			// 12 ms GPU idle canyon (3 ms .. 15 ms) while Tokenizer + Scheduler + ZMQ/IPC run!
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "cutlass_80_tensorop_bf16_gemm", Start: base + 15*ms, End: base + 17*ms},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "triton_poi_fused_silu_mul_0", Start: base + 17*ms, End: base + 18*ms},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "ncclDevKernel_AllReduce_SUM_f16", Start: base + 18*ms, End: base + 20*ms},
			{Journal: "j0", Device: 0, Stream: 7, Subtype: "kernel", Name: "top_k_top_p_sampling_from_probs_kernel", Start: base + 20*ms, End: base + 21*ms},
		},
	}

	host := resolveOverviewHost(cap, records, srcDir)
	if host == nil {
		t.Fatal("expected non-nil overviewHostData for Python capture")
	}
	if host.HostLabel != "Host · Python" || host.HostLang != "python" {
		t.Fatalf("HostLabel=%q HostLang=%q, want Host · Python / python", host.HostLabel, host.HostLang)
	}
	if len(host.Processes) != 3 {
		t.Fatalf("HostProcesses = %+v, want 3 (Tokenizer, Scheduler, GPU Worker)", host.Processes)
	}
	if host.Processes[0].Role != "Tokenizer" || host.Processes[1].Role != "Scheduler" || host.Processes[2].Role != "GPU Worker" {
		t.Fatalf("unexpected process role ordering: %+v", host.Processes)
	}

	// Verify ±10-line Python snippets were loaded via suffix match from -src.
	var sawSchedSnippet, sawTokSnippet, sawRunnerSnippet bool
	for _, s := range host.Sources {
		if s.Lang != "python" {
			t.Errorf("expected lang=python on site %+v", s)
		}
		if strings.HasSuffix(s.File, "scheduler.py") && s.Snippet != nil && s.Snippet.FocusLine == 5 {
			sawSchedSnippet = true
		}
		if strings.HasSuffix(s.File, "tokenizer_manager.py") && s.Snippet != nil {
			sawTokSnippet = true
		}
		if strings.HasSuffix(s.File, "model_runner.py") && s.Snippet != nil && s.Snippet.FocusLine == 6 {
			sawRunnerSnippet = true
		}
	}
	if !sawSchedSnippet || !sawTokSnippet || !sawRunnerSnippet {
		t.Fatalf("missing Python snippets: sched=%v tok=%v runner=%v", sawSchedSnippet, sawTokSnippet, sawRunnerSnippet)
	}

	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimelineWithHost(records, report, nil, host)
	if tl.HostLabel != "Host · Python" || tl.HostLang != "python" {
		t.Fatalf("timeline HostLabel=%q HostLang=%q", tl.HostLabel, tl.HostLang)
	}
	if len(tl.HostLaneLabels) < 3 {
		t.Fatalf("expected >= 3 per-PID host lane labels, got %v", tl.HostLaneLabels)
	}
	joinedLabels := strings.Join(tl.HostLaneLabels, " | ")
	for _, want := range []string{"Tokenizer · PID 1001", "Scheduler · PID 1002", "GPU Worker · PID 1003"} {
		if !strings.Contains(joinedLabels, want) {
			t.Errorf("HostLaneLabels %q missing %q", joinedLabels, want)
		}
	}

	// Verify all 6 kernels classified cleanly (none "other").
	for _, k := range tl.Streams[0].Kernels {
		if k.Family == "other" {
			t.Errorf("kernel %q fell back to family=other", k.Name)
		}
	}

	res := overviewResult{
		Capture:      "sglang-python.pprof",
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
		`tl-pill-py`,
		`id="tl-src-drawer"`,
		`Host · Python`,
		`Tokenizer · PID 1001`,
		`Scheduler · PID 1002`,
		`GPU Worker · PID 1003`,
		`get_next_batch_to_run`,
		`FlashInfer / Attention`,
		`Triton`,
		`Sampling / Top-K`,
		`Collective / NVLink`,
	} {
		if !strings.Contains(html, want) {
			t.Errorf("HTML missing %q", want)
		}
	}
	if strings.Contains(html, `class="tl-pill tl-pill-go"`) {
		t.Error("Python-only capture should not render Go pill")
	}
	if strings.Contains(html, "<script>") {
		t.Error("HTML must not contain bare <script> tag")
	}
	if buf.Len() >= 2*1024*1024 {
		t.Errorf("HTML size %d exceeds 2 MB cap", buf.Len())
	}
}

func TestOverviewPythonSiteCapAndXSS(t *testing.T) {
	// Generate >300 unique Python sites including XSS payloads to verify 256 cap & escaping.
	var samples []any
	const base = uint64(10_000_000)
	for i := 0; i < 300; i++ {
		fn := fmt.Sprintf("step_%d", i)
		file := fmt.Sprintf("/app/mod_%d.py", i)
		if i == 0 {
			fn = `</script><script>alert("pyxss")</script>`
			file = `/app/<img src=x onerror=alert(1)>.py`
		}
		samples = append(samples, cudaprof.StackSample{
			Version: 1, Type: "sample", Process: "python", PID: 500, Session: "s1", Generation: 1,
			Language: "python", TID: 500, Time: base + uint64(i)*1_000_000, Clock: "monotonic",
			Status: "clock_unavailable", Provenance: "wall_stack_snapshot",
			Frames: []cudaprof.StackFrame{{Function: fn, File: file, Line: uint32(i + 1)}},
		})
	}
	cap := &cudaprof.Capture{
		Files: map[string][]byte{
			"stacks-python-wall-500.jsonl": mustMarshalJSONL(t, samples...),
		},
	}
	records := timeline.Records{
		Activities: []timeline.Activity{
			{Journal: "j0", Device: 0, Stream: 0, Subtype: "kernel", Name: "triton_poi_0", Start: int64(base), End: int64(base + 1_000_000)},
		},
	}
	host := resolveOverviewHost(cap, records, "")
	if host == nil {
		t.Fatal("expected non-nil host")
	}
	if len(host.Sources) > hostMaxSites {
		t.Fatalf("Sources len = %d, exceeds cap %d", len(host.Sources), hostMaxSites)
	}
	report := cudaprof.AnalyzeOverview(records, "driver", nil)
	tl := buildOverviewTimelineWithHost(records, report, nil, host)
	res := overviewResult{Capture: "xss.pprof", Completeness: "passed", Overview: report, Raw: overviewRaw(records, report), timeline: &tl}
	var buf bytes.Buffer
	if err := writeOverviewHTML(&buf, res); err != nil {
		t.Fatal(err)
	}
	html := buf.String()
	if strings.Contains(html, "<script>") || strings.Contains(html, "<img src=x") {
		t.Fatal("unescaped XSS payload found in HTML")
	}
	if strings.Count(html, "</script>") != 1 {
		t.Fatalf("expected exactly 1 </script>, got %d", strings.Count(html, "</script>"))
	}
}
