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
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// writeOutliersTestCapture writes a 4-rank (TP0..TP3) multi-process capture
// with 20 normal CUDA Graph steps (700us) plus 2 p99 spikes:
//   - Step 20: 1200us python-gc spike on TP2
//   - Step 21: 800us eager-launch burst on TP1
func writeOutliersTestCapture(t *testing.T, dir, name string) string {
	t.Helper()
	return writeOutliersTestCaptureWithFiles(t, dir, name, nil)
}

func writeOutliersTestCaptureWithFiles(t *testing.T, dir, name string, extraFiles map[string][]byte) string {
	t.Helper()
	const (
		us                       = uint64(1_000)
		baseTime                 = 10_000 * us
		stepStride               = 5_000 * us
		runtimeCBIDCudaLaunchKrn = uint32(211)
	)
	cmds := sglangCommands()
	files := map[string][]byte{"capture.journal": newProcessJournalBuilder(10, 1).finalize()}
	for k, v := range extraFiles {
		files[k] = v
	}
	generations := []map[string]any{{
		"process": 10, "generation": 1, "role": "target", "command": "python3 -m sglang.launch_server",
		"state": "empty", "selected": true, "disposition": "finalized",
	}}
	for rank := uint64(0); rank < 4; rank++ {
		pid := 20 + rank
		b := newProcessJournalBuilder(pid, 1)
		corr := uint32(1)
		for step := uint64(0); step < 22; step++ {
			t0 := baseTime + step*stepStride
			gemmEnd := t0 + 500*us
			peerArrival := gemmEnd + 50*us
			stepLag := uint64(0)
			if step == 20 {
				stepLag = 1_200 * us
			} else if step == 21 {
				stepLag = 800 * us
			}

			collStart := peerArrival
			if step == 20 && rank == 2 {
				collStart = peerArrival + stepLag
				b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "marker", "valid": true, "name": "python:gc.collect.gen2",
					"marker_domain": "", "marker_id": 500 + step, "marker_flags": timeline.MarkerStart,
					"start": peerArrival + 10*us, "end": peerArrival + 10*us,
				})
				b.append(wire.KindActivity, map[string]any{
					"kind": "activity", "subtype": "marker", "valid": true, "name": "",
					"marker_domain": "", "marker_id": 500 + step, "marker_flags": timeline.MarkerEnd,
					"start": collStart - 10*us, "end": collStart - 10*us,
				})
			} else if step == 21 && rank == 1 {
				collStart = peerArrival + stepLag
				const nLaunches = 10
				stride := (stepLag - 40*us) / nLaunches
				for k := uint64(0); k < nLaunches; k++ {
					ls := peerArrival + 10*us + k*stride
					le := ls + 5*us
					lc := uint32(3000 + step*100 + k)
					b.append(wire.KindAPI, map[string]any{
						"kind": "api", "domain": "runtime", "callback_id": runtimeCBIDCudaLaunchKrn,
						"thread_id": 7, "start": ls, "end": le, "correlation": lc,
					})
					b.append(wire.KindAPI, map[string]any{
						"kind": "api", "domain": "driver", "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
						"thread_id": 7, "start": ls + 500, "end": le - 500, "correlation": lc,
					})
				}
			}
			collEnd := peerArrival + stepLag + 150*us

			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "graph_trace", "valid": true,
				"start": t0, "end": collEnd, "device": rank, "graph_id": 1, "correlation": corr,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "gemm_bf16_tn",
				"start": t0, "end": gemmEnd, "device": rank, "stream": 7, "graph_id": 1, "correlation": corr,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL",
				"start": collStart, "end": collEnd, "device": rank, "stream": 7, "graph_id": 1, "correlation": corr,
			})
			corr++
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

func TestOutliersCommand(t *testing.T) {
	dir := t.TempDir()
	path := writeOutliersTestCapture(t, dir, "tp4-outliers.pprof")

	// 1. JSON mode with -rank-pattern and -top.
	var out, errBuf bytes.Buffer
	args := []string{
		"-rank-pattern", `TP\d+`,
		"-align", "clock",
		"-top", "5",
		"-json",
		path,
	}
	if err := runOutliersCommand(args, &out, &errBuf); err != nil {
		t.Fatalf("runOutliersCommand json: %v", err)
	}
	var rep advise.OutlierReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, out.String())
	}
	if rep.RankCount != 4 || rep.TotalSteps != 22 || len(rep.Outliers) != 2 {
		t.Fatalf("ranks=%d steps=%d outliers=%d, want 4, 22, 2", rep.RankCount, rep.TotalSteps, len(rep.Outliers))
	}
	if rep.Outliers[0].StepIndex != 20 || rep.Outliers[0].Straggler != "TP2" || rep.Outliers[0].DominantCause != advise.HostStragglerPythonGC {
		t.Errorf("outlier[0] = %+v, want step 20 TP2 python-gc", rep.Outliers[0])
	}
	if rep.Outliers[1].StepIndex != 21 || rep.Outliers[1].Straggler != "TP1" || rep.Outliers[1].DominantCause != advise.HostStragglerEagerLaunch {
		t.Errorf("outlier[1] = %+v, want step 21 TP1 eager-launch", rep.Outliers[1])
	}

	// 2. Table mode with -top 1.
	out.Reset()
	errBuf.Reset()
	tableArgs := []string{
		"-rank-pattern", `TP\d+`,
		"-top", "1",
		path,
	}
	if err := runOutliersCommand(tableArgs, &out, &errBuf); err != nil {
		t.Fatalf("runOutliersCommand table: %v", err)
	}
	txt := out.String()
	for _, want := range []string{"Step outlier autopsy", "graph:1", "TP2", "python-gc", "Per-rank autopsy:"} {
		if !strings.Contains(txt, want) {
			t.Errorf("table output missing %q:\n%s", want, txt)
		}
	}

	// 3. Flag validation errors.
	if err := runOutliersCommand([]string{"-top", "0", path}, &out, &errBuf); err == nil {
		t.Error("expected error for -top 0")
	}
	if err := runOutliersCommand([]string{"-align", "bogus", path}, &out, &errBuf); err == nil {
		t.Error("expected error for unknown -align")
	}
}

func TestOutliersCommandMetricsFileAndEmbeddedSidecar(t *testing.T) {
	dir := t.TempDir()
	path := writeOutliersTestCapture(t, dir, "tp4-outliers-kv.pprof")

	// In writeOutliersTestCapture: baseTime=10ms, stepStride=5ms.
	// Step 20: [110ms, 111.9ms], Step 21: [115ms, 116.5ms].
	metricsPath := filepath.Join(dir, "sglang-metrics.jsonl")
	metricsData := strings.Join([]string{
		`{"kind":"capacity","total_bytes":17179869184,"target_bytes":15032385536,"draft_bytes":2147483648}`,
		`{"ts_ns":108000000,"kv_occupancy_pct":84.0,"evictions":2,"preemptions":0,"retractions":0}`,
		`{"ts_ns":111000000,"kv_occupancy_pct":98.4,"evictions":5,"preemptions":1,"retractions":0}`,
		`{"ts_ns":116000000,"kv_occupancy_pct":96.1,"evictions":5,"preemptions":1,"retractions":2}`,
	}, "\n")
	if err := os.WriteFile(metricsPath, []byte(metricsData), 0600); err != nil {
		t.Fatal(err)
	}

	// 1. -metrics-file with -json.
	var out, errBuf bytes.Buffer
	args := []string{
		"-rank-pattern", `TP\d+`,
		"-align", "clock",
		"-metrics-file", metricsPath,
		"-json",
		path,
	}
	if err := runOutliersCommand(args, &out, &errBuf); err != nil {
		t.Fatalf("runOutliersCommand -metrics-file json: %v", err)
	}
	var rep advise.OutlierReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, out.String())
	}
	if rep.KVCapacity == nil || rep.KVCapacity.DraftBytes != 2147483648 {
		t.Fatalf("KVCapacity = %+v", rep.KVCapacity)
	}
	if len(rep.Outliers) != 2 {
		t.Fatalf("len(Outliers) = %d, want 2", len(rep.Outliers))
	}
	if rep.Outliers[0].KVPressure == nil || rep.Outliers[0].KVPressure.EvictionsDelta != 3 || rep.Outliers[0].KVPressure.PreemptionsDelta != 1 {
		t.Errorf("outlier[0].KVPressure = %+v", rep.Outliers[0].KVPressure)
	}
	if rep.Outliers[1].KVPressure == nil || rep.Outliers[1].KVPressure.RetractionsDelta != 2 {
		t.Errorf("outlier[1].KVPressure = %+v", rep.Outliers[1].KVPressure)
	}

	// 2. -metrics-file with table output.
	out.Reset()
	errBuf.Reset()
	tableArgs := []string{
		"-rank-pattern", `TP\d+`,
		"-align", "clock",
		"-metrics-file", metricsPath,
		path,
	}
	if err := runOutliersCommand(tableArgs, &out, &errBuf); err != nil {
		t.Fatalf("runOutliersCommand -metrics-file table: %v", err)
	}
	txt := out.String()
	for _, want := range []string{
		"KV capacity:",
		"kv_pressure: occupancy=98.4% evictions=+3 preemptions=+1",
		"kv_pressure: occupancy=96.1% retractions=+2",
	} {
		if !strings.Contains(txt, want) {
			t.Errorf("table output missing %q:\n%s", want, txt)
		}
	}

	// 3. Embedded sglang-metrics.jsonl sidecar auto-discovery without -metrics-file.
	embeddedPath := writeOutliersTestCaptureWithFiles(t, dir, "tp4-embedded-kv.pprof", map[string][]byte{
		"sglang-metrics.jsonl": []byte(metricsData),
	})

	out.Reset()
	errBuf.Reset()
	if err := runOutliersCommand([]string{"-rank-pattern", `TP\d+`, "-align", "clock", "-json", embeddedPath}, &out, &errBuf); err != nil {
		t.Fatalf("runOutliersCommand embedded sidecar: %v", err)
	}
	var embeddedRep advise.OutlierReport
	if err := json.Unmarshal(out.Bytes(), &embeddedRep); err != nil {
		t.Fatalf("unmarshal embedded json: %v", err)
	}
	if embeddedRep.KVTelemetrySource != "sglang-metrics.jsonl" {
		t.Errorf("KVTelemetrySource = %q, want sglang-metrics.jsonl", embeddedRep.KVTelemetrySource)
	}
	if len(embeddedRep.Outliers) == 0 || embeddedRep.Outliers[0].KVPressure == nil || embeddedRep.Outliers[0].KVPressure.EvictionsDelta != 3 {
		t.Errorf("embedded outlier[0].KVPressure = %+v", embeddedRep.Outliers[0].KVPressure)
	}

	// 4. Missing -metrics-file returns error.
	if err := runOutliersCommand([]string{"-metrics-file", filepath.Join(dir, "missing.jsonl"), path}, &out, &errBuf); err == nil {
		t.Error("expected error for missing -metrics-file")
	}
}
