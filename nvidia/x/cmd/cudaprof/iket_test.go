package main

import (
	"bytes"
	"compress/gzip"
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudacmp"
	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func writeSampleIKETTraceFile(t *testing.T, dir string, invert bool) string {
	t.Helper()
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	mmaStart := uint64(1600)
	if invert {
		mmaStart = 1200 // before load_gmem ends at 1500
	}
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1500, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 2},
			{Start: mmaStart, End: 2100, SM: 0, Block: 0, Warp: 0, ID: 3},
		},
	}
	names := map[uint16]string{
		1: "load_gmem",
		2: "barrier_arrive",
		3: "mma_main",
	}
	path := filepath.Join(dir, "sample.iket.json")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := iket.WriteSpanTrace(f, tr, "sm100_gemm", [3]int{1, 1, 1}, [3]int{128, 1, 1}, names); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeFasterIKETTraceFile(t *testing.T, dir string) string {
	t.Helper()
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1250, SM: 0, Block: 0, Warp: 0, ID: 1}, // 250ns (vs 500ns)
			{Start: 1250, End: 1250, SM: 0, Block: 0, Warp: 0, ID: 2},
			{Start: 1350, End: 1600, SM: 0, Block: 0, Warp: 0, ID: 3}, // 250ns (vs 500ns)
		},
	}
	names := map[uint16]string{
		1: "load_gmem",
		2: "barrier_arrive",
		3: "mma_main",
	}
	path := filepath.Join(dir, "faster.iket.json")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := iket.WriteSpanTrace(f, tr, "sm100_gemm", [3]int{1, 1, 1}, [3]int{128, 1, 1}, names); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeSampleIKETDAGFile(t *testing.T, dir string) string {
	t.Helper()
	dag, err := iket.NewDAG("gemm_pipeline")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("load_gmem", "mma_main", "tma_to_mma", "mbarrier"); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "sample.iket_dag.json")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := dag.WriteJSON(f); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeWarpSpecializedIKETTraceFile(t *testing.T, dir string) string {
	t.Helper()
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1500, SM: 0, Block: 0, Warp: 0, ID: 1}, // producer warp 0
			{Start: 1600, End: 2300, SM: 0, Block: 0, Warp: 1, ID: 2}, // consumer warp 1
			{Start: 2350, End: 2400, SM: 0, Block: 0, Warp: 0, ID: 3}, // smem_flush range
		},
	}
	names := map[uint16]string{
		1: "load_gmem",
		2: "mma_main",
		3: "smem_flush",
	}
	path := filepath.Join(dir, "warp_spec.iket.json")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := iket.WriteSpanTrace(f, tr, "sm100_ws_gemm", [3]int{1, 1, 1}, [3]int{128, 1, 1}, names); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestIKETCommand(t *testing.T) {
	dir := t.TempDir()
	validTrace := writeSampleIKETTraceFile(t, dir, false)
	fasterTrace := writeFasterIKETTraceFile(t, dir)
	invertedTrace := writeSampleIKETTraceFile(t, filepath.Join(dir, "inv"), true)
	warpSpecTrace := writeWarpSpecializedIKETTraceFile(t, dir)
	validDAG := writeSampleIKETDAGFile(t, dir)
	badFile := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(badFile, []byte("{not json"), 0644); err != nil {
		t.Fatal(err)
	}
	chromeOut := filepath.Join(dir, "chrome.json")
	perfettoOut := filepath.Join(dir, "trace.pftrace")
	flowOut := filepath.Join(dir, "flow.json")

	tests := []struct {
		name       string
		args       []string
		wantErr    bool
		wantSubstr []string
	}{
		{
			name:       "help",
			args:       []string{"-h"},
			wantSubstr: []string{"usage: cudaprof iket"},
		},
		{
			name:    "missing_arg",
			args:    []string{},
			wantErr: true,
		},
		{
			name:    "invalid_trace",
			args:    []string{badFile},
			wantErr: true,
		},
		{
			name:    "invalid_dag",
			args:    []string{"-dag", badFile, validTrace},
			wantErr: true,
		},
		{
			name: "text_summary",
			args: []string{validTrace},
			wantSubstr: []string{
				"IKET trace: 1 launch(es), 0 graph launch(es), 3 region(s)",
				"REGION",
				"barrier_arrive",
				"load_gmem",
				"mma_main",
			},
		},
		{
			name: "dag_pass_and_chrome",
			args: []string{"-dag", validDAG, "-chrome", chromeOut, "-perfetto", perfettoOut, validTrace},
			wantSubstr: []string{
				"DAG gemm_pipeline (1 edge(s), 0 violation(s)):",
				"load_gmem -> mma_main",
				"mbarrier",
			},
		},
		{
			name:    "dag_violation_fails",
			args:    []string{"-dag", validDAG, invertedTrace},
			wantErr: true,
			wantSubstr: []string{
				"DAG gemm_pipeline (1 edge(s), 1 violation(s)):",
				"load_gmem -> mma_main",
			},
		},
		{
			name: "diff_text_faster",
			args: []string{"-diff", fasterTrace, "-dag", validDAG, validTrace},
			wantSubstr: []string{
				"REGION",
				"BASE_NS",
				"CAND_NS",
				"DELTA_NS",
				"SPEEDUP",
				"STATUS",
				"load_gmem",
				"FASTER",
				"OVERALL",
				"2.00x",
				"DAG EDGE DIFF",
			},
		},
		{
			name:    "diff_dag_candidate_violation_fails",
			args:    []string{"-diff", invertedTrace, "-dag", validDAG, validTrace},
			wantErr: true,
			wantSubstr: []string{
				"REGION",
				"REGRESSED",
				"DAG EDGE DIFF (baseline_violations=0, candidate_violations=1):",
				"load_gmem -> mma_main",
			},
		},
		{
			name: "scope_block_critical_path_flow_and_flush",
			args: []string{
				"-dag", validDAG,
				"-scope", "block",
				"-critical-path",
				"-flow", flowOut,
				"-flush-region", "smem_flush",
				warpSpecTrace,
			},
			wantSubstr: []string{
				"IKET trace: 1 launch(es), 0 graph launch(es), 2 region(s)",
				"DAG gemm_pipeline (1 edge(s), 0 violation(s)):",
				"CRITICAL PATH:",
				"MakespanNs: 1200",
				"BottleneckRegion: mma_main",
				"CriticalChain: load_gmem -> mma_main",
				"SLACK_NS",
			},
		},
		{
			name:    "invalid_scope",
			args:    []string{"-dag", validDAG, "-scope", "cluster", validTrace},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var out bytes.Buffer
			err := runIKETCommand(tc.args, &out)
			if (err != nil) != tc.wantErr {
				t.Fatalf("runIKETCommand(%v) error = %v, wantErr %v (out=%s)", tc.args, err, tc.wantErr, out.String())
			}
			got := out.String()
			for _, sub := range tc.wantSubstr {
				if !strings.Contains(got, sub) {
					t.Errorf("output missing %q:\n%s", sub, got)
				}
			}
		})
	}

	// Verify Chrome trace file written by dag_pass_and_chrome.
	chromeBytes, err := os.ReadFile(chromeOut)
	if err != nil {
		t.Fatalf("read chrome trace: %v", err)
	}
	chromeStr := string(chromeBytes)
	for _, want := range []string{`"ph":"X"`, `"ph":"i","s":"t"`, `"load_gmem"`, `"barrier_arrive"`, `"mma_main"`} {
		if !strings.Contains(chromeStr, want) {
			t.Errorf("chrome trace missing %s:\n%s", want, chromeStr)
		}
	}

	// Verify Perfetto .pftrace file written by dag_pass_and_chrome.
	perfettoBytes, err := os.ReadFile(perfettoOut)
	if err != nil {
		t.Fatalf("read perfetto trace: %v", err)
	}
	pfSummary, err := iket.SummarizePerfettoTrace(bytes.NewReader(perfettoBytes))
	if err != nil {
		t.Fatalf("SummarizePerfettoTrace: %v", err)
	}
	for _, want := range []string{
		"launch 0: sm100_gemm (gridId=0)/sm0/CTA (0,0,0)/warp 0/WarpLifeTime\tslice_begin=1 slice_end=1",
		"launch 0: sm100_gemm (gridId=0)/sm0/CTA (0,0,0)/warp 0/load_gmem\tslice_begin=1 slice_end=1",
		"launch 0: sm100_gemm (gridId=0)/sm0/CTA (0,0,0)/warp 0/mma_main\tslice_begin=1 slice_end=1",
		"launch 0: sm100_gemm (gridId=0)/sm0/CTA (0,0,0)/warp 0/Marker\tslice_begin=0 slice_end=0 instant=1",
	} {
		if !strings.Contains(pfSummary, want) {
			t.Errorf("perfetto summary missing %q:\n%s", want, pfSummary)
		}
	}

	// Verify -json output schema round-trip.
	var jsonBuf bytes.Buffer
	if err := runIKETCommand([]string{"-dag", validDAG, "-json", validTrace}, &jsonBuf); err != nil {
		t.Fatalf("runIKETCommand -json: %v", err)
	}
	var rep IKETReport
	if err := json.Unmarshal(jsonBuf.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal IKETReport: %v", err)
	}
	if rep.Launches != 1 || len(rep.Regions) != 3 || rep.DAGName != "gemm_pipeline" || len(rep.Edges) != 1 || len(rep.Violations) != 0 {
		t.Fatalf("unexpected IKETReport: %+v", rep)
	}

	// Verify -diff -json output schema round-trip.
	var diffJSONBuf bytes.Buffer
	if err := runIKETCommand([]string{"-diff", fasterTrace, "-dag", validDAG, "-json", validTrace}, &diffJSONBuf); err != nil {
		t.Fatalf("runIKETCommand -diff -json: %v", err)
	}
	var comp cudacmp.IKETComparison
	if err := json.Unmarshal(diffJSONBuf.Bytes(), &comp); err != nil {
		t.Fatalf("unmarshal IKETComparison: %v", err)
	}
	if comp.Kernel != "sm100_gemm" || comp.BaselineTotalNs != 1000 || comp.CandidateTotalNs != 500 || comp.OverallSpeedup != 2.0 || len(comp.Edges) != 1 {
		t.Fatalf("unexpected IKETComparison: %+v", comp)
	}

	// Verify -flow output written by scope_block_critical_path_flow_and_flush.
	flowBytes, err := os.ReadFile(flowOut)
	if err != nil {
		t.Fatalf("read flow trace: %v", err)
	}
	flowStr := string(flowBytes)
	for _, want := range []string{`"ph":"X"`, `"load_gmem"`, `"mma_main"`} {
		if !strings.Contains(flowStr, want) {
			t.Errorf("flow trace missing %s:\n%s", want, flowStr)
		}
	}
	if strings.Contains(flowStr, `"smem_flush"`) {
		t.Errorf("flow trace should not contain promoted flush region smem_flush:\n%s", flowStr)
	}

	// Verify -critical-path -scope block -flush-region -json output schema round-trip.
	var cpJSONBuf bytes.Buffer
	if err := runIKETCommand([]string{
		"-dag", validDAG,
		"-scope", "block",
		"-critical-path",
		"-flush-region", "smem_flush",
		"-json",
		warpSpecTrace,
	}, &cpJSONBuf); err != nil {
		t.Fatalf("runIKETCommand -critical-path -json: %v", err)
	}
	var cpRep IKETReport
	if err := json.Unmarshal(cpJSONBuf.Bytes(), &cpRep); err != nil {
		t.Fatalf("unmarshal IKETReport with critical_path: %v", err)
	}
	if len(cpRep.Regions) != 2 || len(cpRep.Edges) != 1 || cpRep.Edges[0].Count != 1 {
		t.Fatalf("unexpected scoped/flushed IKETReport: %+v", cpRep)
	}
	if cpRep.CriticalPath == nil || cpRep.CriticalPath.MakespanNs != 1200 || cpRep.CriticalPath.BottleneckRegion != "mma_main" {
		t.Fatalf("unexpected CriticalPath: %+v", cpRep.CriticalPath)
	}
}

func extractTxtarFiles(t *testing.T, txtarPath string) map[string]string {
	t.Helper()
	raw, err := os.ReadFile(txtarPath)
	if err != nil {
		t.Fatalf("read %s: %v", txtarPath, err)
	}
	files := make(map[string]string)
	lines := strings.Split(string(raw), "\n")
	var curName string
	var curBuf strings.Builder
	flush := func() {
		if curName != "" {
			files[curName] = curBuf.String()
		}
	}
	for _, line := range lines {
		if strings.HasPrefix(line, "-- ") && strings.HasSuffix(line, " --") {
			flush()
			curName = strings.TrimSuffix(strings.TrimPrefix(line, "-- "), " --")
			curBuf.Reset()
			continue
		}
		if curName != "" {
			curBuf.WriteString(line)
			curBuf.WriteByte('\n')
		}
	}
	flush()
	if curName != "" {
		// Trim trailing extra newline added by splitting if file ended with newline.
		files[curName] = strings.TrimSuffix(files[curName], "\n")
	}
	return files
}

func TestIKETScriptGoldenAndMutation(t *testing.T) {
	files := extractTxtarFiles(t, filepath.Join("testdata", "script", "iket.txtar"))
	dir := t.TempDir()
	for name, content := range files {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0644); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}

	dagPath := filepath.Join(dir, "gemm.iket_dag.json")
	basePath := filepath.Join(dir, "baseline.iket.json")
	golden := files["baseline_cp.golden"]
	if golden == "" {
		t.Fatal("missing baseline_cp.golden in testdata/script/iket.txtar")
	}

	var out bytes.Buffer
	if err := runIKETCommand([]string{"-dag", dagPath, "-scope", "block", "-critical-path", basePath}, &out); err != nil {
		t.Fatalf("runIKETCommand baseline: %v", err)
	}
	if out.String() != golden {
		t.Fatalf("output does not match baseline_cp.golden:\ngot:\n%s\nwant:\n%s", out.String(), golden)
	}

	// Mutation check 1: mutate the golden expectation and verify the comparison catches it.
	mutatedGolden := strings.Replace(golden, "MakespanNs: 1100", "MakespanNs: 9999", 1)
	if mutatedGolden == golden {
		t.Fatal("golden mutation did not change content")
	}
	if out.String() == mutatedGolden {
		t.Fatal("mutation check failed: unmutated output matched mutated golden")
	}

	// Mutation check 2: corrupt the input trace fixture timing and verify output diverges from golden.
	mutatedTrace := strings.Replace(files["baseline.iket.json"], `"endTs": 2200`, `"endTs": 2500`, 1)
	mutatedTracePath := filepath.Join(dir, "mutated.iket.json")
	if err := os.WriteFile(mutatedTracePath, []byte(mutatedTrace), 0644); err != nil {
		t.Fatal(err)
	}
	var mutatedOut bytes.Buffer
	if err := runIKETCommand([]string{"-dag", dagPath, "-scope", "block", "-critical-path", mutatedTracePath}, &mutatedOut); err != nil {
		t.Fatalf("runIKETCommand mutated trace: %v", err)
	}
	if mutatedOut.String() == golden {
		t.Fatal("mutation check failed: mutated trace output still matched baseline_cp.golden")
	}
}

func makeIKETTestCapture(files map[string][]byte) *cudacapture.Capture {
	merged := map[string][]byte{
		"kernels.cu":    []byte("void sm100_gemm() {}\n"),
		"kernels.ptx":   []byte("// PTX\n"),
		"kernels.cubin": []byte("CUBIN_DATA"),
		"kernels.sass":  []byte("// SASS\n"),
	}
	maps.Copy(merged, files)
	return &cudacapture.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}},
		},
		Code: cudacapture.CodeFiles{
			Source: "kernels.cu",
			PTX:    "kernels.ptx",
			CUBIN:  "kernels.cubin",
			SASS:   "kernels.sass",
		},
		Files: merged,
	}
}

func writeIKETBundleTarGz(t *testing.T, path string, files map[string][]byte) {
	t.Helper()
	b := cudaflightrecorder.NewBundle(cudaflightrecorder.Manifest{
		Timestamp: time.Now().UTC().Truncate(time.Second),
		Reason:    "iket bundle test",
	})
	maps.Copy(b.Files, files)
	var tarBuf bytes.Buffer
	if err := cudaflightrecorder.WriteBundle(&tarBuf, b); err != nil {
		t.Fatalf("WriteBundle: %v", err)
	}
	var gzBuf bytes.Buffer
	gw := gzip.NewWriter(&gzBuf)
	if _, err := gw.Write(tarBuf.Bytes()); err != nil {
		t.Fatalf("gzip write: %v", err)
	}
	if err := gw.Close(); err != nil {
		t.Fatalf("gzip close: %v", err)
	}
	if err := os.WriteFile(path, gzBuf.Bytes(), 0644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestIKETCaptureInputs(t *testing.T) {
	root := t.TempDir()
	tracePath := writeSampleIKETTraceFile(t, root, false)
	dagPath := writeSampleIKETDAGFile(t, root)
	traceBytes, err := os.ReadFile(tracePath)
	if err != nil {
		t.Fatal(err)
	}
	dagBytes, err := os.ReadFile(dagPath)
	if err != nil {
		t.Fatal(err)
	}

	var wantOut bytes.Buffer
	if err := runIKETCommand([]string{"-dag", dagPath, tracePath}, &wantOut); err != nil {
		t.Fatalf("runIKETCommand raw trace: %v", err)
	}

	cap := makeIKETTestCapture(map[string][]byte{
		"iket.trace.json": traceBytes,
		"iket.dag.json":   dagBytes,
	})

	capDir := filepath.Join(root, "capdir")
	if err := cudacapture.WriteDir(capDir, cap); err != nil {
		t.Fatalf("WriteDir: %v", err)
	}

	cudaprofFile := filepath.Join(root, "sample.cudaprof")
	f, err := os.Create(cudaprofFile)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudacapture.Write(f, cap); err != nil {
		f.Close()
		t.Fatalf("Write: %v", err)
	}
	f.Close()

	bundleFile := filepath.Join(root, "sample.tar.gz")
	writeIKETBundleTarGz(t, bundleFile, map[string][]byte{
		"iket.trace.json": traceBytes,
		"iket.dag.json":   dagBytes,
	})

	for _, tc := range []struct {
		name string
		path string
	}{
		{name: "capture_dir", path: capDir},
		{name: "cudaprof_file", path: cudaprofFile},
		{name: "tar_gz_bundle", path: bundleFile},
	} {
		var out bytes.Buffer
		if err := runIKETCommand([]string{tc.path}, &out); err != nil {
			t.Fatalf("runIKETCommand(%s = %s): %v", tc.name, tc.path, err)
		}
		if out.String() != wantOut.String() {
			t.Fatalf("%s output mismatch:\ngot:\n%s\nwant:\n%s", tc.name, out.String(), wantOut.String())
		}
	}

	// Verify -dag overrides embedded DAG.
	overrideDAG, err := iket.NewDAG("override_pipeline")
	if err != nil {
		t.Fatal(err)
	}
	if err := overrideDAG.AddEdge("load_gmem", "mma_main", "override_edge", "mbarrier"); err != nil {
		t.Fatal(err)
	}
	overrideDAGPath := filepath.Join(root, "override.iket_dag.json")
	df, err := os.Create(overrideDAGPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := overrideDAG.WriteJSON(df); err != nil {
		df.Close()
		t.Fatal(err)
	}
	df.Close()

	var wantOverride bytes.Buffer
	if err := runIKETCommand([]string{"-dag", overrideDAGPath, tracePath}, &wantOverride); err != nil {
		t.Fatalf("runIKETCommand override raw: %v", err)
	}
	var gotOverride bytes.Buffer
	if err := runIKETCommand([]string{"-dag", overrideDAGPath, capDir}, &gotOverride); err != nil {
		t.Fatalf("runIKETCommand override capDir: %v", err)
	}
	if gotOverride.String() != wantOverride.String() {
		t.Fatalf("-dag override output mismatch:\ngot:\n%s\nwant:\n%s", gotOverride.String(), wantOverride.String())
	}
	if !strings.Contains(gotOverride.String(), "DAG override_pipeline") {
		t.Fatalf("expected override_pipeline in output:\n%s", gotOverride.String())
	}

	// Verify two candidate *.iket.json files fail closed naming both files.
	twoCandDir := filepath.Join(root, "twocand")
	twoCandCap := makeIKETTestCapture(map[string][]byte{
		"a.iket.json": traceBytes,
		"b.iket.json": traceBytes,
	})
	if err := cudacapture.WriteDir(twoCandDir, twoCandCap); err != nil {
		t.Fatalf("WriteDir twoCandDir: %v", err)
	}
	var twoCandOut bytes.Buffer
	err = runIKETCommand([]string{twoCandDir}, &twoCandOut)
	if err == nil {
		t.Fatal("expected error for two candidate *.iket.json files, got nil")
	}
	if !strings.Contains(err.Error(), "a.iket.json") || !strings.Contains(err.Error(), "b.iket.json") {
		t.Fatalf("expected error naming both a.iket.json and b.iket.json, got: %v", err)
	}

	// Verify capture with no IKET sidecar fails closed with "no IKET trace in capture".
	noSidecarDir := filepath.Join(root, "nosidecar")
	noSidecarCap := makeIKETTestCapture(nil)
	if err := cudacapture.WriteDir(noSidecarDir, noSidecarCap); err != nil {
		t.Fatalf("WriteDir noSidecarDir: %v", err)
	}
	var noSidecarOut bytes.Buffer
	err = runIKETCommand([]string{noSidecarDir}, &noSidecarOut)
	if err == nil {
		t.Fatal("expected error for capture without IKET sidecar, got nil")
	}
	if !strings.Contains(err.Error(), "no IKET trace in capture") {
		t.Fatalf("expected error containing %q, got: %v", "no IKET trace in capture", err)
	}
}

func TestIKETCUTLASSDocAndDir(t *testing.T) {
	docPath := filepath.Join("..", "..", "cudaprofile", "iket", "testdata", "cutlass_doc_example.trace.json")
	var out bytes.Buffer
	if err := runIKETCommand([]string{docPath}, &out); err != nil {
		t.Fatalf("runIKETCommand(cutlass_doc_example.trace.json): %v", err)
	}
	if !strings.Contains(out.String(), "IKET trace: 1 launch(es), 1 graph launch(es), 2 region(s)") {
		t.Fatalf("unexpected doc trace summary:\n%s", out.String())
	}

	// Single iket_pid_<pid>.trace.json in a plain directory.
	dir := t.TempDir()
	docBytes, err := os.ReadFile(docPath)
	if err != nil {
		t.Fatal(err)
	}
	pid1Path := filepath.Join(dir, "iket_pid_12345.trace.json")
	if err := os.WriteFile(pid1Path, docBytes, 0644); err != nil {
		t.Fatal(err)
	}
	var dirOut bytes.Buffer
	if err := runIKETCommand([]string{dir}, &dirOut); err != nil {
		t.Fatalf("runIKETCommand(dir with 1 iket_pid_*.trace.json): %v", err)
	}
	if dirOut.String() != out.String() {
		t.Fatalf("dir output mismatch:\ngot:\n%s\nwant:\n%s", dirOut.String(), out.String())
	}

	// Two iket_pid_*.trace.json files in a plain directory must fail closed naming both.
	pid2Path := filepath.Join(dir, "iket_pid_67890.trace.json")
	if err := os.WriteFile(pid2Path, docBytes, 0644); err != nil {
		t.Fatal(err)
	}
	var twoOut bytes.Buffer
	err = runIKETCommand([]string{dir}, &twoOut)
	if err == nil || !strings.Contains(err.Error(), "iket_pid_12345.trace.json") || !strings.Contains(err.Error(), "iket_pid_67890.trace.json") {
		t.Fatalf("runIKETCommand(dir with 2 iket_pid_*.trace.json) = %v, want error naming both files", err)
	}

	// >30 stringTable entries emits a warning.
	it, err := iket.ParseTrace(bytes.NewReader(docBytes))
	if err != nil {
		t.Fatal(err)
	}
	for len(it.StringTable) <= iket.StringTableWarnThreshold {
		it.StringTable = append(it.StringTable, "extra_"+string(rune('0'+len(it.StringTable)/10))+string(rune('0'+len(it.StringTable)%10)))
	}
	warnPath := filepath.Join(t.TempDir(), "iket_pid_99999.trace.json")
	wf, err := os.Create(warnPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := it.WriteJSON(wf); err != nil {
		wf.Close()
		t.Fatal(err)
	}
	wf.Close()
	var warnOut bytes.Buffer
	if err := runIKETCommand([]string{warnPath}, &warnOut); err != nil {
		t.Fatalf("runIKETCommand(>30 stringTable): %v", err)
	}
	if !strings.Contains(warnOut.String(), "warning: stringTable has 31 entries (> 30)") {
		t.Fatalf("expected >30 stringTable warning in output:\n%s", warnOut.String())
	}
}
