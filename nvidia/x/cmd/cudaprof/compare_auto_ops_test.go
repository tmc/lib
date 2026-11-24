package main

import (
	"bytes"
	"encoding/json"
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

type autoGraphKernelSpec struct {
	module   string
	name     string
	duration uint64
}

// buildAnnotatedGraphCapture builds a synthetic capture with one CUDA graph
// captured with module NVTX ranges (e.g. model.layers.7#1) and replayed inside
// the profiling window [2_000_000, 10_000_000).
func buildAnnotatedGraphCapture(t *testing.T, graphID uint32, specs []autoGraphKernelSpec, replays int) *cudaprof.Capture {
	t.Helper()
	const pid, tid = 42, 1
	b := newJournalBuilder()

	addNVTX := func(id uint32, name string, start, end uint64) {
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

	// Capture window in [100_000, 1_000_000).
	b.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaStreamBeginCaptureV10000),
		"process_id": pid, "thread_id": tid, "correlation": 1, "start": 100_000, "end": 101_000,
	})

	// Group contiguous kernels by module so each module gets one NVTX range.
	var corr uint32 = 2
	var markerID uint32 = 1
	curTime := uint64(110_000)
	for i := 0; i < len(specs); {
		mod := specs[i].module
		j := i + 1
		for j < len(specs) && specs[j].module == mod {
			j++
		}
		modStart := curTime
		curTime += 2_000
		for k := i; k < j; k++ {
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
				"process_id": pid, "thread_id": tid, "correlation": corr,
				"start": curTime, "end": curTime + 2_000,
			})
			corr++
			curTime += 5_000
		}
		modEnd := curTime + 2_000
		curTime = modEnd + 5_000
		if mod != "" {
			addNVTX(markerID, mod, modStart, modEnd)
			markerID++
		}
		i = j
	}

	b.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "runtime", "callback_id": uint32(cupti.RuntimeCBIDCudaStreamEndCaptureV10000),
		"process_id": pid, "thread_id": tid, "correlation": corr, "start": curTime, "end": curTime + 1_000,
	})
	corr++

	// Replays inside [2_000_000, 10_000_000).
	replayStart := uint64(2_100_000)
	for r := 0; r < replays; r++ {
		rcorr := corr
		corr++
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": pid, "thread_id": tid, "correlation": rcorr,
			"start": replayStart, "end": replayStart + 1_000,
		})
		ts := replayStart + 10_000
		for idx, sp := range specs {
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": sp.name,
				"start": ts, "end": ts + sp.duration, "device": 0, "stream": 7,
				"correlation": rcorr, "graph_id": graphID, "graph_node_id": uint64(100 + idx),
			})
			ts += sp.duration
		}
		replayStart = ts + 50_000
	}

	return testCapture(map[string][]byte{"capture.journal": b.finalize()}, phaseStatus(2_000_000, 10_000_000))
}

func TestCompareAutoOpsModuleAnchoredFusion(t *testing.T) {
	// Model FA52's PL20_FUSE_* toggle:
	// - model.layers.7#1: base [rmsnorm + quant + gemm] (1.50 ms) -> target [fused_rmsnorm_quant_gemm] (1.05 ms)
	// - model.layers.8#1: unchanged [attention] (0.80 ms) on both sides
	base := buildAnnotatedGraphCapture(t, 7, []autoGraphKernelSpec{
		{module: "model.layers.7#1", name: "rmsnorm", duration: 300_000},
		{module: "model.layers.7#1", name: "quant", duration: 200_000},
		{module: "model.layers.7#1", name: "gemm", duration: 1_000_000},
		{module: "model.layers.8#1", name: "attention", duration: 800_000},
	}, 1)
	target := buildAnnotatedGraphCapture(t, 7, []autoGraphKernelSpec{
		{module: "model.layers.7#1", name: "fused_rmsnorm_quant_gemm", duration: 1_050_000},
		{module: "model.layers.8#1", name: "attention", duration: 800_000},
	}, 1)

	c, err := compareCaptures(base, target, nil, nil, compareOptions{phase: -1, autoOps: true})
	if err != nil {
		t.Fatalf("compareCaptures(-auto-ops): %v", err)
	}
	if len(c.AutoFusions) != 2 {
		t.Fatalf("got %d auto fusions, want 2: %+v", len(c.AutoFusions), c.AutoFusions)
	}

	// First entry must be the fused scope; second must be the unchanged scope.
	fused := c.AutoFusions[0]
	if fused.Scope != "model.layers.7#1" || fused.Anchor != autoAnchorModule || fused.Status != autoStatusFused {
		t.Fatalf("fused scope = %+v, want model.layers.7#1 / module / fused", fused)
	}
	if want := "[rmsnorm + quant + gemm] -> [fused_rmsnorm_quant_gemm]"; fused.Summary != want {
		t.Errorf("summary = %q, want %q", fused.Summary, want)
	}
	if fused.DeltaLaunches != -2 {
		t.Errorf("delta launches = %d, want -2", fused.DeltaLaunches)
	}
	if fused.DeltaExclusiveNanos != -450_000 || fused.DeltaExclusiveMS != -0.45 || fused.DeltaPct != -30.0 {
		t.Errorf("delta time = (%d ns, %.2f ms, %.1f%%), want (-450000 ns, -0.45 ms, -30.0%%)",
			fused.DeltaExclusiveNanos, fused.DeltaExclusiveMS, fused.DeltaPct)
	}

	unchanged := c.AutoFusions[1]
	if unchanged.Scope != "model.layers.8#1" || unchanged.Anchor != autoAnchorModule || unchanged.Status != autoStatusUnchanged {
		t.Fatalf("unchanged scope = %+v, want model.layers.8#1 / module / unchanged", unchanged)
	}
	if unchanged.DeltaLaunches != 0 || unchanged.DeltaExclusiveNanos != 0 {
		t.Errorf("unchanged deltas = (%d launches, %d ns), want (0, 0)", unchanged.DeltaLaunches, unchanged.DeltaExclusiveNanos)
	}

	// Auto-generated combine group should cover only the fused scope (not unchanged).
	if len(c.Combines) != 1 {
		t.Fatalf("got %d auto combines, want 1: %+v", len(c.Combines), c.Combines)
	}
	cb := c.Combines[0]
	if cb.Name != "auto:model.layers.7#1" || cb.BaseLaunches != 3 || cb.TargetLaunches != 1 || cb.DeltaExclusiveNanos != -450_000 {
		t.Errorf("auto combine = %+v", cb)
	}

	// Reverse direction (1 kernel -> 3 kernels) must classify as split with +2 launches.
	rev, err := compareCaptures(target, base, nil, nil, compareOptions{phase: -1, autoOps: true})
	if err != nil {
		t.Fatalf("reverse compareCaptures: %v", err)
	}
	if len(rev.AutoFusions) == 0 || rev.AutoFusions[0].Status != autoStatusSplit || rev.AutoFusions[0].DeltaLaunches != 2 {
		t.Errorf("reverse auto fusion = %+v, want status=split delta_launches=+2", rev.AutoFusions)
	}
}

func TestCompareAutoOpsGraphBoundaryFallback(t *testing.T) {
	// Unannotated captures with CUDA graph IDs (disjoint runtime IDs: base 10/11, target 20/21).
	base := compareCapture([]rec{
		{subtype: "kernel", name: "rmsnorm", start: 1_000_000, end: 1_300_000, graphID: 10},
		{subtype: "kernel", name: "quant", start: 1_300_000, end: 1_500_000, graphID: 10},
		{subtype: "kernel", name: "gemm", start: 1_500_000, end: 2_500_000, graphID: 10},
		{subtype: "kernel", name: "attention", start: 2_600_000, end: 3_400_000, graphID: 11},
	}, phaseStatus(1_000_000, 4_000_000))
	target := compareCapture([]rec{
		{subtype: "kernel", name: "fused_rmsnorm_quant_gemm", start: 1_000_000, end: 2_050_000, graphID: 20},
		{subtype: "kernel", name: "attention", start: 2_100_000, end: 2_900_000, graphID: 21},
	}, phaseStatus(1_000_000, 4_000_000))

	c, err := compareCaptures(base, target, nil, nil, compareOptions{phase: -1, autoOps: true})
	if err != nil {
		t.Fatalf("compareCaptures(graph fallback): %v", err)
	}
	if len(c.AutoFusions) != 2 {
		t.Fatalf("got %d auto fusions, want 2: %+v", len(c.AutoFusions), c.AutoFusions)
	}
	if f := c.AutoFusions[0]; f.Anchor != autoAnchorGraph || f.Status != autoStatusFused || f.Scope != "graph#1" || f.DeltaLaunches != -2 {
		t.Errorf("graph#1 = %+v, want graph / fused / -2 launches", f)
	}
	if u := c.AutoFusions[1]; u.Anchor != autoAnchorGraph || u.Status != autoStatusUnchanged || u.Scope != "graph#2" {
		t.Errorf("graph#2 = %+v, want graph / unchanged", u)
	}
}

func TestCompareAutoOpsCollectiveBoundaryFallback(t *testing.T) {
	// Unannotated eager captures (GraphID == 0) separated by an nccl all_reduce boundary.
	base := compareCapture([]rec{
		{subtype: "kernel", name: "rmsnorm", start: 1_000_000, end: 1_250_000},
		{subtype: "kernel", name: "quant", start: 1_250_000, end: 1_450_000},
		{subtype: "kernel", name: "gemm", start: 1_450_000, end: 2_250_000},
		{subtype: "kernel", name: "ncclDevKernel_AllReduce_Sum_bf16", start: 2_300_000, end: 2_500_000},
		{subtype: "kernel", name: "attention", start: 2_550_000, end: 3_150_000},
	}, phaseStatus(1_000_000, 4_000_000))
	target := compareCapture([]rec{
		{subtype: "kernel", name: "fused_rmsnorm_quant_gemm", start: 1_000_000, end: 1_900_000},
		{subtype: "kernel", name: "ncclDevKernel_AllReduce_Sum_bf16", start: 1_950_000, end: 2_150_000},
		{subtype: "kernel", name: "attention", start: 2_200_000, end: 2_800_000},
	}, phaseStatus(1_000_000, 4_000_000))

	c, err := compareCaptures(base, target, nil, nil, compareOptions{phase: -1, autoOps: true})
	if err != nil {
		t.Fatalf("compareCaptures(collective fallback): %v", err)
	}
	if len(c.AutoFusions) != 3 {
		t.Fatalf("got %d auto fusions, want 3: %+v", len(c.AutoFusions), c.AutoFusions)
	}
	f := c.AutoFusions[0]
	if f.Anchor != autoAnchorCollective || f.Status != autoStatusFused || f.Scope != "collective#0" {
		t.Fatalf("collective#0 = %+v, want collective / fused", f)
	}
	if f.Summary != "[rmsnorm + quant + gemm] -> [fused_rmsnorm_quant_gemm]" || f.DeltaLaunches != -2 || f.DeltaExclusiveNanos != -350_000 {
		t.Errorf("collective#0 details = %+v", f)
	}
	for _, u := range c.AutoFusions[1:] {
		if u.Anchor != autoAnchorCollective || u.Status != autoStatusUnchanged {
			t.Errorf("expected unchanged collective scope, got %+v", u)
		}
	}
}

func TestCompareAutoOpsCLIAndJSON(t *testing.T) {
	base := buildAnnotatedGraphCapture(t, 7, []autoGraphKernelSpec{
		{module: "model.layers.7#1", name: "rmsnorm", duration: 300_000},
		{module: "model.layers.7#1", name: "quant", duration: 200_000},
		{module: "model.layers.7#1", name: "gemm", duration: 1_000_000},
		{module: "model.layers.8#1", name: "attention", duration: 800_000},
	}, 1)
	target := buildAnnotatedGraphCapture(t, 7, []autoGraphKernelSpec{
		{module: "model.layers.7#1", name: "fused_rmsnorm_quant_gemm", duration: 1_050_000},
		{module: "model.layers.8#1", name: "attention", duration: 800_000},
	}, 1)

	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.pprof")
	targetPath := filepath.Join(dir, "target.pprof")
	writeCap := func(path string, cap *cudaprof.Capture) {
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
	}
	writeCap(basePath, base)
	writeCap(targetPath, target)

	var textBuf bytes.Buffer
	if err := runCompareCommand([]string{"-auto-ops", basePath, targetPath}, &textBuf); err != nil {
		t.Fatalf("runCompareCommand(-auto-ops): %v", err)
	}
	text := textBuf.String()
	for _, want := range []string{
		"auto-ops fusion summary (1 changed, 1 unchanged):",
		"[module] model.layers.7#1 (fused): [rmsnorm + quant + gemm] -> [fused_rmsnorm_quant_gemm]",
		"-2 launches, -0.45 ms / -30.0%",
		"unchanged scopes (1):",
		"[module] model.layers.8#1 (unchanged): [attention] -> [attention]",
		"auto:model.layers.7#1 =",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("CLI text output missing %q:\n%s", want, text)
		}
	}

	var jsonBuf bytes.Buffer
	if err := runCompareCommand([]string{"-auto-ops", "-json", basePath, targetPath}, &jsonBuf); err != nil {
		t.Fatalf("runCompareCommand(-auto-ops -json): %v", err)
	}
	var got Comparison
	if err := json.Unmarshal(jsonBuf.Bytes(), &got); err != nil {
		t.Fatalf("unmarshal compare JSON: %v", err)
	}
	if len(got.AutoFusions) != 2 || got.AutoFusions[0].Status != autoStatusFused || got.AutoFusions[1].Status != autoStatusUnchanged {
		t.Errorf("JSON auto_fusions = %+v", got.AutoFusions)
	}
	if len(got.Combines) != 1 || got.Combines[0].Name != "auto:model.layers.7#1" {
		t.Errorf("JSON combines = %+v", got.Combines)
	}
}

func TestCompareAcceptsFinalizedSGLangSIGKILLAfterFinalize(t *testing.T) {
	recs := []rec{{subtype: "kernel", name: "gemm", start: 1100, end: 1500}}
	reference := compareCapture(recs, phaseStatus(1000, 2000))

	tests := []struct {
		name string
		edit func(status map[string]any)
	}{
		{
			name: "shell exit 137 after finalize",
			edit: func(s map[string]any) {
				s["collector_finalized"] = true
				s["dropped_records"] = 0
				s["run_completeness"] = runComplete
				s["target_exit_code"] = 137
			},
		},
		{
			name: "exit -9 after finalize",
			edit: func(s map[string]any) {
				s["collector_finalized"] = true
				s["dropped_records"] = 0
				s["run_completeness"] = runComplete
				s["target_exit_code"] = -9
			},
		},
		{
			name: "SIGKILL signal after cudaprof_finalize",
			edit: func(s map[string]any) {
				s["collector_finalized"] = true
				s["dropped_records"] = 0
				s["run_completeness"] = runComplete
				s["finalize_trigger"] = "host"
				s["target_signal"] = "SIGKILL"
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			st := phaseStatus(1000, 2000)
			st["activity_records"] = 1
			tt.edit(st)
			cap := compareCapture(recs, st)
			c, err := compareCaptures(cap, reference, nil, nil, compareOptions{phase: -1})
			if err != nil {
				t.Fatalf("compareCaptures rejected finalized SGLang capture: %v", err)
			}
			if c.Base.KernelCount != 1 {
				t.Errorf("base kernel count = %d, want 1", c.Base.KernelCount)
			}
			if c.Base.TargetEnd == "" {
				t.Errorf("expected non-empty TargetEnd note for non-zero exit after finalize")
			}
		})
	}
}

func TestDefaultOpsGB300SGLangKernels(t *testing.T) {
	kernels := []string{
		"fused_moe_dispatch_index_triton_kernel",
		"per_token_quant_ue8m0_scatter_kernel",
		"TgvGemmCuteExtKernel",
		"_online_partial_kernel",
	}

	defaultRules, _, err := parseOpsFile(strings.NewReader(defaultOpsText))
	if err != nil {
		t.Fatalf("parse defaultOpsText: %v", err)
	}
	for _, k := range kernels {
		op, _ := defaultRules.kernelOp(k)
		if op == "other" || op == unmatchedOp {
			t.Errorf("defaultops.txt mapped %q to %q, want a specific op group", k, op)
		}
	}

	deltaRules, _, err := parseOpsFile(strings.NewReader(defaultDeltaOpsText))
	if err != nil {
		t.Fatalf("parse defaultDeltaOpsText: %v", err)
	}
	wantDelta := map[string]string{
		"fused_moe_dispatch_index_triton_kernel": "moe",
		"per_token_quant_ue8m0_scatter_kernel":   "quant",
		"TgvGemmCuteExtKernel":                   "gemm",
		"_online_partial_kernel":                 "attention_decode",
	}
	for _, k := range kernels {
		op, _ := deltaRules.kernelOp(k)
		if op != wantDelta[k] {
			t.Errorf("ops_default.txt mapped %q to %q, want %q", k, op, wantDelta[k])
		}
	}
	if !slices.Contains([]string{"moe", "quant", "gemm", "attention_decode"}, wantDelta[kernels[0]]) {
		t.Fatal("sanity check")
	}
}
