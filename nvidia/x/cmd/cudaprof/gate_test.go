package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func writeSingleProcessGateCapture(t *testing.T, path string, kernelNS int64, eagerCount, graphCount int, throttled, annotateGraphs bool) {
	t.Helper()
	b := newProcessJournalBuilder(4001, 1)
	const base = int64(20_000_000)
	cur := base

	// Prefill NVTX marker start/end
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "marker", "valid": true,
		"name": "sglang:prefill batch_size=64", "marker_id": 1, "marker_flags": 2,
		"process_id": 4001, "thread_id": 1, "start": cur, "end": cur,
	})
	for i := 0; i < eagerCount; i++ {
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
			"process_id": 4001, "thread_id": 1, "correlation": uint32(10 + i),
			"start": cur, "end": cur + 2_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "cutlass_gemm_prefill", "device": 0, "context": 1, "stream": 7,
			"correlation": uint32(10 + i), "start": cur + 5_000, "end": cur + 5_000 + kernelNS,
		})
		cur += kernelNS + 10_000
	}
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "marker", "valid": true,
		"name": "", "marker_id": 1, "marker_flags": 4,
		"process_id": 4001, "thread_id": 1, "start": cur, "end": cur,
	})

	decStart := cur
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "marker", "valid": true,
		"name": "sglang:decode batch_size=8", "marker_id": 2, "marker_flags": 2,
		"process_id": 4001, "thread_id": 1, "start": decStart, "end": decStart,
	})
	for i := 0; i < graphCount; i++ {
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuGraphLaunch),
			"process_id": 4001, "thread_id": 1, "correlation": uint32(100 + i),
			"start": cur, "end": cur + 1_000,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "gemv_decode_f16", "device": 0, "context": 1, "stream": 7,
			"graph_id": 7, "graph_node_id": uint64(i + 1),
			"correlation": uint32(100 + i), "start": cur + 2_000, "end": cur + 2_000 + kernelNS,
		})
		cur += kernelNS + 5_000
	}
	b.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "marker", "valid": true,
		"name": "", "marker_id": 2, "marker_flags": 4,
		"process_id": 4001, "thread_id": 1, "start": cur, "end": cur,
	})

	reasons := []string{}
	if throttled {
		reasons = []string{"sw_power_cap"}
	}
	status := completeStatus()
	status["annotate_graphs"] = map[string]any{"active": annotateGraphs}
	status["gpu_telemetry"] = map[string]any{
		"sample_count":     3,
		"throttled":        throttled,
		"throttle_reasons": reasons,
		"devices": []map[string]any{
			{
				"index":              0,
				"min_sm_clock_mhz":   2000,
				"max_sm_clock_mhz":   2500,
				"max_mem_clock_mhz":  1200,
				"peak_temperature_c": 58,
				"peak_power_mw":      22000,
				"throttled":          throttled,
				"throttle_reasons":   reasons,
			},
		},
	}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 1,
		"generations": []map[string]any{
			{"process": 4001, "generation": 1, "role": "target", "command": "python3 infer.py", "state": "finalized", "selected": true, "disposition": "finalized"},
		},
	}
	writeTestCaptureFile(t, path, testCapture(map[string][]byte{"capture.journal": b.finalize()}, status))
}

func TestFleetSingleProcessCLIAndHTML(t *testing.T) {
	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.pprof")
	candPath := filepath.Join(dir, "cand.pprof")
	writeSingleProcessGateCapture(t, basePath, 100_000, 2, 4, false, false)
	writeSingleProcessGateCapture(t, candPath, 102_000, 2, 4, false, false)

	t.Run("replica mode JSON and HTML", func(t *testing.T) {
		htmlPath := filepath.Join(dir, "replica.html")
		var out, errBuf bytes.Buffer
		if err := runFleetCommand([]string{"-json", "-html", htmlPath, basePath}, &out, &errBuf); err != nil {
			t.Fatalf("runFleetCommand replica: %v (stderr=%s)", err, errBuf.String())
		}
		var rep advise.FleetReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal replica JSON: %v", err)
		}
		if rep.Replicas != 1 || len(rep.Samples) != 1 || rep.Samples[0].Ranks != 1 {
			t.Fatalf("unexpected replica report: %+v", rep)
		}
		if !rep.Samples[0].HasGPUActive || rep.Samples[0].GPUTelemetry == nil {
			t.Fatalf("expected GPUActive and GPUTelemetry on single-process sample: %+v", rep.Samples[0])
		}
		htmlBytes, err := os.ReadFile(htmlPath)
		if err != nil {
			t.Fatal(err)
		}
		html := string(htmlBytes)
		for _, want := range []string{"GPU Active (%)", "Prefill / Decode", "Batch-M", "NVML", "2500 MHz"} {
			if !strings.Contains(html, want) {
				t.Errorf("single-process replica HTML missing %q", want)
			}
		}
		for _, forbid := range []string{`id="straggler-heatmap"`, "Exposed Comm (%)"} {
			if strings.Contains(html, forbid) {
				t.Errorf("single-process replica HTML should omit %q", forbid)
			}
		}
	})

	t.Run("A/B mode HTML", func(t *testing.T) {
		htmlPath := filepath.Join(dir, "ab.html")
		var out, errBuf bytes.Buffer
		if err := runFleetCommand([]string{"-a", basePath, "-b", candPath, "-html", htmlPath}, &out, &errBuf); err != nil {
			t.Fatalf("runFleetCommand A/B: %v (stderr=%s)", err, errBuf.String())
		}
		if !strings.Contains(out.String(), "GPU active (%)") {
			t.Errorf("single-process A/B table missing GPU active: %s", out.String())
		}
		htmlBytes, err := os.ReadFile(htmlPath)
		if err != nil {
			t.Fatal(err)
		}
		html := string(htmlBytes)
		if strings.Contains(html, `id="straggler-heatmap"`) {
			t.Errorf("single-process A/B HTML should omit straggler heatmap")
		}
		if !strings.Contains(html, "2500 MHz") {
			t.Errorf("single-process A/B HTML missing NVML clock")
		}
	})
}

func TestGateCLI(t *testing.T) {
	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.pprof")
	passCandPath := filepath.Join(dir, "cand_pass.pprof")
	slowCandPath := filepath.Join(dir, "cand_slow.pprof")
	eagerCandPath := filepath.Join(dir, "cand_eager.pprof")
	throttledCandPath := filepath.Join(dir, "cand_throttled.pprof")
	annotatedCandPath := filepath.Join(dir, "cand_annotated.pprof")

	writeSingleProcessGateCapture(t, basePath, 100_000, 2, 4, false, false)
	writeSingleProcessGateCapture(t, passCandPath, 102_000, 2, 4, false, false)
	writeSingleProcessGateCapture(t, slowCandPath, 130_000, 2, 4, false, false)
	writeSingleProcessGateCapture(t, eagerCandPath, 100_000, 5, 1, false, false)
	writeSingleProcessGateCapture(t, throttledCandPath, 100_000, 2, 4, true, false)
	writeSingleProcessGateCapture(t, annotatedCandPath, 100_000, 2, 4, false, true)

	tests := []struct {
		name         string
		args         []string
		wantCode     int
		wantVerdict  string
		wantContains []string
	}{
		{
			name:         "pass within threshold",
			args:         []string{"-base", basePath, "-cand", passCandPath, "-max-regress-pct", "5.0"},
			wantCode:     0,
			wantVerdict:  "PASS",
			wantContains: []string{"cudaprof gate: PASS", "comparability", "window_ms", "nvml_throttle"},
		},
		{
			name:         "pass json output",
			args:         []string{"-base", basePath, "-cand", passCandPath, "-json"},
			wantCode:     0,
			wantVerdict:  "PASS",
			wantContains: []string{`"verdict": "PASS"`, `"pass": true`},
		},
		{
			name:         "fail on timing regression",
			args:         []string{"-base", basePath, "-cand", slowCandPath, "-max-regress-pct", "5.0"},
			wantCode:     1,
			wantVerdict:  "FAIL",
			wantContains: []string{"cudaprof gate: FAIL", "window_ms", "regressed"},
		},
		{
			name:         "fail on eager ratio regression",
			args:         []string{"-base", basePath, "-cand", eagerCandPath, "-max-eager-regress-pp", "5.0"},
			wantCode:     1,
			wantVerdict:  "FAIL",
			wantContains: []string{"cudaprof gate: FAIL", "eager_kernel_ratio"},
		},
		{
			name:         "fail on NVML throttling",
			args:         []string{"-base", basePath, "-cand", throttledCandPath},
			wantCode:     1,
			wantVerdict:  "FAIL",
			wantContains: []string{"cudaprof gate: FAIL", "nvml_throttle", "sw_power_cap"},
		},
		{
			name:         "pass when allow-throttled set",
			args:         []string{"-base", basePath, "-cand", throttledCandPath, "-allow-throttled"},
			wantCode:     0,
			wantVerdict:  "PASS",
			wantContains: []string{"cudaprof gate: PASS", "WARN"},
		},
		{
			name:         "fail on incomparable captures",
			args:         []string{"-base", basePath, "-cand", annotatedCandPath},
			wantCode:     1,
			wantVerdict:  "FAIL",
			wantContains: []string{"cudaprof gate: FAIL", "comparability", "annotate_graphs"},
		},
		{
			name:         "pass when allow-incomparable set",
			args:         []string{"-base", basePath, "-cand", annotatedCandPath, "-allow-incomparable"},
			wantCode:     0,
			wantVerdict:  "PASS",
			wantContains: []string{"cudaprof gate: PASS", "WARN"},
		},
		{
			name:     "usage error missing cand",
			args:     []string{"-base", basePath},
			wantCode: 2,
		},
		{
			name:     "usage error invalid tax level",
			args:     []string{"-base", basePath, "-cand", passCandPath, "-max-overhead-tax", "extreme"},
			wantCode: 2,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out, errBuf bytes.Buffer
			err := runGateCommand(tc.args, &out, &errBuf)
			gotCode := 0
			if err != nil {
				var ce *exitCodeError
				if errors.As(err, &ce) {
					gotCode = ce.Code
				} else {
					gotCode = 1
				}
			}
			if gotCode != tc.wantCode {
				t.Fatalf("exit code = %d (err=%v), want %d\nstdout:\n%s", gotCode, err, tc.wantCode, out.String())
			}
			for _, want := range tc.wantContains {
				if !strings.Contains(out.String(), want) {
					t.Errorf("stdout missing %q:\n%s", want, out.String())
				}
			}
		})
	}
}

func TestEvaluateGateOverheadTaxFail(t *testing.T) {
	opts := gateOptions{
		base:              []string{"base.pprof"},
		cand:              []string{"cand.pprof"},
		maxRegressPct:     5.0,
		maxEagerRegressPP: 5.0,
		maxOverheadTax:    "moderate",
	}
	baseS := []advise.FleetSample{{Name: "base.pprof", Ranks: 1, WindowNanos: 100_000_000, MeanRankComputeNanos: 80_000_000, EagerKernelRatio: 0.1}}
	candS := []advise.FleetSample{{Name: "cand.pprof", Ranks: 1, WindowNanos: 101_000_000, MeanRankComputeNanos: 80_500_000, EagerKernelRatio: 0.1}}
	baseOv := []*advise.OverheadReport{{Capture: "base.pprof", Summary: advise.OverheadSummary{TaxLevel: "low"}}}
	candOv := []*advise.OverheadReport{{Capture: "cand.pprof", Summary: advise.OverheadSummary{TaxLevel: "high"}}}

	rep := evaluateGate(opts, baseS, candS, baseOv, candOv, nil)
	if rep.Pass || rep.Verdict != "FAIL" {
		t.Fatalf("expected FAIL on high overhead tax, got %+v", rep)
	}
	found := false
	for _, f := range rep.Failures {
		if strings.Contains(f, "overhead_tax") && strings.Contains(f, "cand.pprof=high") {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected overhead_tax failure detail, got %+v", rep.Failures)
	}
}

func TestEvaluateGateAllMetricsSkipFail(t *testing.T) {
	opts := gateOptions{
		base:              []string{"base.pprof"},
		cand:              []string{"cand.pprof"},
		maxRegressPct:     5.0,
		maxEagerRegressPP: 5.0,
		maxOverheadTax:    "moderate",
	}
	// Empty arms cause window_ms, mean_rank_compute_ms, and eager_kernel_ratio
	// to all be SKIP. The gate must fail rather than pass.
	rep := evaluateGate(opts, nil, nil, nil, nil, nil)
	if rep.Pass || rep.Verdict != "FAIL" {
		t.Fatalf("expected FAIL when every metric check is SKIP, got pass=%v verdict=%s checks=%+v", rep.Pass, rep.Verdict, rep.Checks)
	}
	found := false
	for _, f := range rep.Failures {
		if strings.Contains(f, "metrics_measured") {
			found = true
			break
		}
	}
	if !found {
		t.Fatalf("expected metrics_measured failure detail, got %+v", rep.Failures)
	}
}

func TestResolveSASSArchRefusesUnknown(t *testing.T) {
	if got, err := resolveSASSArch("", nil); err == nil {
		t.Fatalf("resolveSASSArch(\"\", nil) = %q, want error", got)
	}
	if got, err := resolveSASSArch("not_an_arch", nil); err == nil {
		t.Fatalf("resolveSASSArch(\"not_an_arch\", nil) = %q, want error", got)
	}
	if got, err := resolveSASSArch("sm_90a", nil); err != nil || string(got) != "sm_90a" {
		t.Fatalf("resolveSASSArch(\"sm_90a\", nil) = (%q, %v), want (\"sm_90a\", nil)", got, err)
	}
}
