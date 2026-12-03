package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func writeFleetTestCapture(t *testing.T, dir, name string, stepNs, gemmNs, stragglerExtraNs uint64, stragglerRank uint64) string {
	t.Helper()
	cmds := sglangCommands()
	files := map[string][]byte{"capture.journal": newProcessJournalBuilder(10, 1).finalize()}
	generations := []map[string]any{{
		"process": 10, "generation": 1, "role": "target", "command": "python3 -m sglang.launch_server",
		"state": "empty", "selected": true, "disposition": "finalized",
	}}
	for rank := uint64(0); rank < 4; rank++ {
		pid := 20 + rank
		b := newProcessJournalBuilder(pid, 1)
		extra := uint64(0)
		if rank == stragglerRank {
			extra = stragglerExtraNs
		}
		for step := uint64(0); step < 4; step++ {
			base := 1_000_000 + step*stepNs
			gemmEnd := base + gemmNs + extra
			collStart := gemmEnd + 10_000
			collEnd := base + gemmNs + stragglerExtraNs + 150_000
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "gemm_bf16_tn",
				"start": base, "end": gemmEnd, "device": rank, "stream": 7, "correlation": 2*step + 1,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "all_reduce_1shot_push_kernel",
				"start": collStart, "end": collEnd, "device": rank, "stream": 7, "graph_id": 1, "correlation": 2*step + 2,
			})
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

func TestFleetCommandReplicaAndAB(t *testing.T) {
	dir := t.TempDir()

	// 5 trays of config A: step=1000us, gemm=300us (+/-2us jitter), straggler TP2 (+50us).
	jitters := []int64{-2000, -1000, 0, 1000, 2000}
	var pathsA, pathsB []string
	for i, j := range jitters {
		pathsA = append(pathsA, writeFleetTestCapture(t, dir, fmt.Sprintf("a%d.pprof", i),
			1_000_000, uint64(300_000+j), 50_000, 2))
		// Config B: gemm improved to 240us (-20%, strong SIGNAL), straggler TP2 reduced to +50us -> +10us (strong wait SIGNAL).
		pathsB = append(pathsB, writeFleetTestCapture(t, dir, fmt.Sprintf("b%d.pprof", i),
			1_000_000, uint64(240_000+j), 10_000, 2))
	}

	// 1. Replica mode with positional files + -rank-pattern.
	var out, errBuf bytes.Buffer
	args := append([]string{"-rank-pattern", `TP\d+`}, pathsA...)
	if err := runFleetCommand(args, &out, &errBuf); err != nil {
		t.Fatalf("replica mode: %v", err)
	}
	if !strings.Contains(out.String(), "Fleet replica noise floor (5 capture(s))") {
		t.Errorf("replica table missing header:\n%s", out.String())
	}
	if !strings.Contains(out.String(), "TP2 5 (100%)") {
		t.Errorf("replica table missing TP2 straggler:\n%s", out.String())
	}

	// 2. A/B mode with comma-separated -a and repeatable -b, JSON output.
	out.Reset()
	errBuf.Reset()
	abArgs := []string{"-rank-pattern", `TP\d+`, "-json", "-a", strings.Join(pathsA, ",")}
	for _, p := range pathsB {
		abArgs = append(abArgs, "-b", p)
	}
	if err := runFleetCommand(abArgs, &out, &errBuf); err != nil {
		t.Fatalf("A/B json mode: %v", err)
	}
	var cmp advise.FleetCompareReport
	if err := json.Unmarshal(out.Bytes(), &cmp); err != nil {
		t.Fatalf("unmarshal A/B json: %v\n%s", err, out.String())
	}
	if cmp.A.Replicas != 5 || cmp.B.Replicas != 5 {
		t.Fatalf("replicas = %d vs %d, want 5 vs 5", cmp.A.Replicas, cmp.B.Replicas)
	}
	var gotCompute, gotWait advise.FleetVerdict
	for _, m := range cmp.Metrics {
		switch m.Metric {
		case "mean_rank_compute_ms":
			gotCompute = m.Verdict
		case "mean_coll_wait_ms":
			gotWait = m.Verdict
		}
	}
	if gotCompute != advise.FleetVerdictSignal {
		t.Errorf("mean_rank_compute_ms verdict = %s, want SIGNAL", gotCompute)
	}
	if gotWait != advise.FleetVerdictSignal {
		t.Errorf("mean_coll_wait_ms verdict = %s, want SIGNAL", gotWait)
	}

	// 3. A/B text table with -window and -window-file selecting only steps 2..3.
	winFile := filepath.Join(dir, "windows.txt")
	if err := os.WriteFile(winFile, []byte("steady 2900000 5000000\n"), 0600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errBuf.Reset()
	winArgs := []string{
		"-rank-pattern", `TP\d+`,
		"-window", "steady",
		"-window-file", winFile,
		"-a", strings.Join(pathsA[:3], ","),
		"-b", strings.Join(pathsB[:3], ","),
	}
	if err := runFleetCommand(winArgs, &out, &errBuf); err != nil {
		t.Fatalf("A/B windowed mode: %v", err)
	}
	if !strings.Contains(out.String(), "Fleet A/B comparison (A: 3 capture(s), B: 3 capture(s)") {
		t.Errorf("A/B table missing header:\n%s", out.String())
	}
	if !strings.Contains(out.String(), "SIGNAL") {
		t.Errorf("A/B table missing SIGNAL:\n%s", out.String())
	}
}

func TestParseFleetArgsErrors(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		wantErr string
	}{
		{name: "no captures", args: nil, wantErr: "need at least one capture"},
		{name: "bad align", args: []string{"-align", "bogus", "a.pprof"}, wantErr: "unknown -align"},
		{name: "bad rank pattern", args: []string{"-rank-pattern", "(", "a.pprof"}, wantErr: "-rank-pattern"},
		{name: "b with positional", args: []string{"-b", "b.pprof", "a.pprof"}, wantErr: "cannot be combined with -b"},
		{name: "window file without spec", args: []string{"-window-file", "w.txt", "a.pprof"}, wantErr: "-window"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := parseFleetArgs(tt.args)
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("parseFleetArgs(%q) = %v, want %q", tt.args, err, tt.wantErr)
			}
		})
	}
}

func TestFleetCommandSummaryDirAndSampleFile(t *testing.T) {
	dir := t.TempDir()
	jitters := []int64{-2000, -1000, 0, 1000, 2000}

	var pprofA, pprofB []string
	var sumDirsA, sumDirsB []string
	var sampleFilesA, sampleFilesB []string

	makeSummary := func(pprofPath, sumDir string) string {
		t.Helper()
		if err := writeSummaryDir(sumDir, captureOptions{Output: pprofPath}, &captureStatus{}); err != nil {
			t.Fatalf("writeSummaryDir(%s): %v", sumDir, err)
		}
		samplePath := filepath.Join(sumDir, fleetSampleFileName)
		if _, err := os.Stat(samplePath); err != nil {
			t.Fatalf("missing %s: %v", samplePath, err)
		}
		return samplePath
	}

	for i, j := range jitters {
		pa := writeFleetTestCapture(t, dir, fmt.Sprintf("a%d.pprof", i), 1_000_000, uint64(300_000+j), 50_000, 2)
		pb := writeFleetTestCapture(t, dir, fmt.Sprintf("b%d.pprof", i), 1_000_000, uint64(240_000+j), 10_000, 2)
		pprofA = append(pprofA, pa)
		pprofB = append(pprofB, pb)

		da := filepath.Join(dir, fmt.Sprintf("sum-a%d", i))
		db := filepath.Join(dir, fmt.Sprintf("sum-b%d", i))
		sumDirsA = append(sumDirsA, da)
		sumDirsB = append(sumDirsB, db)
		sampleFilesA = append(sampleFilesA, makeSummary(pa, da))
		sampleFilesB = append(sampleFilesB, makeSummary(pb, db))
	}

	run := func(args []string) string {
		t.Helper()
		var out, errBuf bytes.Buffer
		if err := runFleetCommand(args, &out, &errBuf); err != nil {
			t.Fatalf("runFleetCommand(%q): %v", args, err)
		}
		return out.String()
	}

	// 1. Replica mode: .pprof vs --summary-dir vs direct fleet-sample.json must match identically.
	wantReplicaJSON := run(append([]string{"-json"}, pprofA...))
	if got := run(append([]string{"-json"}, sumDirsA...)); got != wantReplicaJSON {
		t.Errorf("replica JSON from --summary-dir differs from .pprof:\ngot:\n%s\nwant:\n%s", got, wantReplicaJSON)
	}
	if got := run(append([]string{"-json"}, sampleFilesA...)); got != wantReplicaJSON {
		t.Errorf("replica JSON from fleet-sample.json differs from .pprof:\ngot:\n%s\nwant:\n%s", got, wantReplicaJSON)
	}
	wantReplicaTable := run(pprofA)
	if got := run(sumDirsA); got != wantReplicaTable {
		t.Errorf("replica table from --summary-dir differs from .pprof:\ngot:\n%s\nwant:\n%s", got, wantReplicaTable)
	}

	// 2. A/B mode: .pprof vs --summary-dir vs direct fleet-sample.json must match identically.
	wantABJSON := run([]string{"-json", "-a", strings.Join(pprofA, ","), "-b", strings.Join(pprofB, ",")})
	if got := run([]string{"-json", "-a", strings.Join(sumDirsA, ","), "-b", strings.Join(sumDirsB, ",")}); got != wantABJSON {
		t.Errorf("A/B JSON from --summary-dir differs from .pprof:\ngot:\n%s\nwant:\n%s", got, wantABJSON)
	}
	if got := run([]string{"-json", "-a", strings.Join(sampleFilesA, ","), "-b", strings.Join(sampleFilesB, ",")}); got != wantABJSON {
		t.Errorf("A/B JSON from fleet-sample.json differs from .pprof:\ngot:\n%s\nwant:\n%s", got, wantABJSON)
	}
	wantABTable := run([]string{"-a", strings.Join(pprofA, ","), "-b", strings.Join(pprofB, ",")})
	if got := run([]string{"-a", strings.Join(sumDirsA, ","), "-b", strings.Join(sumDirsB, ",")}); got != wantABTable {
		t.Errorf("A/B table from --summary-dir differs from .pprof:\ngot:\n%s\nwant:\n%s", got, wantABTable)
	}

	// 3. Multi-window fleet-sample.json selection via -window.
	winFile := filepath.Join(dir, "windows.txt")
	if err := os.WriteFile(winFile, []byte("steady 2900000 5000000\n"), 0600); err != nil {
		t.Fatal(err)
	}
	wantWinJSON := run([]string{
		"-json",
		"-window", "steady",
		"-window-file", winFile,
		"-a", strings.Join(pprofA[:3], ","),
		"-b", strings.Join(pprofB[:3], ","),
	})

	// Populate a "steady" window entry in each fleet-sample.json from the .pprof reference.
	var wantWinCmp advise.FleetCompareReport
	if err := json.Unmarshal([]byte(wantWinJSON), &wantWinCmp); err != nil {
		t.Fatalf("unmarshal wantWinJSON: %v", err)
	}
	attachWindow := func(samplePath string, ws advise.FleetSample) {
		t.Helper()
		raw, err := os.ReadFile(samplePath)
		if err != nil {
			t.Fatal(err)
		}
		var doc fleetSampleFile
		if err := json.Unmarshal(raw, &doc); err != nil {
			t.Fatal(err)
		}
		doc.Windows = map[string]advise.FleetSample{"steady": ws}
		updated, err := json.MarshalIndent(doc, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(samplePath, updated, 0600); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; i < 3; i++ {
		attachWindow(sampleFilesA[i], wantWinCmp.A.Samples[i])
		attachWindow(sampleFilesB[i], wantWinCmp.B.Samples[i])
	}

	if got := run([]string{
		"-json",
		"-window", "steady",
		"-a", strings.Join(sumDirsA[:3], ","),
		"-b", strings.Join(sumDirsB[:3], ","),
	}); got != wantWinJSON {
		t.Errorf("windowed A/B JSON from --summary-dir differs from .pprof:\ngot:\n%s\nwant:\n%s", got, wantWinJSON)
	}

	// Missing window returns a helpful error listing available windows.
	var out, errBuf bytes.Buffer
	err := runFleetCommand([]string{"-window", "nonexistent", sampleFilesA[0]}, &out, &errBuf)
	if err == nil || !strings.Contains(err.Error(), `window "nonexistent" not found`) || !strings.Contains(err.Error(), "steady") {
		t.Errorf("missing window error = %v, want error naming missing and available windows", err)
	}

	// Bad schema version is rejected cleanly.
	badPath := filepath.Join(dir, "bad-fleet-sample.json")
	if err := os.WriteFile(badPath, []byte(`{"schema":"cudaprof.fleet-sample","version":999}`), 0600); err != nil {
		t.Fatal(err)
	}
	err = runFleetCommand([]string{badPath}, &out, &errBuf)
	if err == nil || !strings.Contains(err.Error(), "unsupported fleet-sample schema") {
		t.Errorf("bad schema error = %v, want unsupported schema error", err)
	}
}

func TestFleetCommandComparabilityGate(t *testing.T) {
	dir := t.TempDir()

	writeSampleJSON := func(name string, s advise.FleetSample) string {
		t.Helper()
		path := filepath.Join(dir, name)
		doc := fleetSampleFile{
			Schema:  fleetSampleSchema,
			Version: fleetSampleVersion,
			Sample:  s,
		}
		raw, err := json.MarshalIndent(doc, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, raw, 0600); err != nil {
			t.Fatal(err)
		}
		return path
	}

	makeSample := func(name string, steps, collectives int, rate float64) advise.FleetSample {
		return advise.FleetSample{
			Name:        name,
			Ranks:       4,
			Steps:       steps,
			Collectives: collectives,
			CollectiveByKernel: map[string]int{
				"all_reduce_1shot_push_kernel": collectives,
			},
			WindowNanos:             100_000_000,
			MeanRankComputeNanos:    70_000_000,
			MaxRankComputeNanos:     72_000_000,
			MeanCollectiveWaitNanos: 8_000_000,
			MaxCollectiveWaitNanos:  10_000_000,
			ExposedCommPct:          12.0,
			TotalLaunchRatePerSec:   rate,
			EagerKernelRatio:        0.2,
		}
	}

	// 1. Replica mode with split-batch outlier (11508 vs 6720 collectives).
	var repPaths []string
	for i := 0; i < 4; i++ {
		repPaths = append(repPaths, writeSampleJSON(fmt.Sprintf("r%d.json", i), makeSample(fmt.Sprintf("tray%d", i), 128, 6720, 12000)))
	}
	repPaths = append(repPaths, writeSampleJSON("r4.json", makeSample("tray4", 128, 11508, 12000)))

	// Default mode: exits non-zero, still prints INCOMPARABLE banner and HTML banner.
	htmlPath := filepath.Join(dir, "incomp.html")
	var out, errBuf bytes.Buffer
	err := runFleetCommand(append([]string{"-html", htmlPath}, repPaths...), &out, &errBuf)
	if err == nil || !strings.Contains(err.Error(), "INCOMPARABLE") {
		t.Fatalf("replica incomparable error = %v, want INCOMPARABLE error", err)
	}
	for _, want := range []string{"INCOMPARABLE", "6720", "11508", "all_reduce_1shot_push_kernel", "tray4"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("replica stdout missing %q:\n%s", want, out.String())
		}
	}
	htmlBytes, err := os.ReadFile(htmlPath)
	if err != nil {
		t.Fatalf("read HTML: %v", err)
	}
	if !strings.Contains(string(htmlBytes), "INCOMPARABLE CAPTURES") || !strings.Contains(string(htmlBytes), "all_reduce_1shot_push_kernel") {
		t.Errorf("HTML missing comparability warning banner")
	}

	// With -allow-incomparable and -json: exits 0 and emits comparable=false.
	out.Reset()
	errBuf.Reset()
	if err := runFleetCommand(append([]string{"-allow-incomparable", "-json"}, repPaths...), &out, &errBuf); err != nil {
		t.Fatalf("replica -allow-incomparable: %v", err)
	}
	var rep advise.FleetReport
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal replica json: %v", err)
	}
	if rep.Comparable || len(rep.ComparabilityIssues) == 0 {
		t.Fatalf("expected comparable=false with issues, got %+v", rep)
	}

	// 2. A/B mode with decode-step mismatch across A vs B.
	aPaths := []string{
		writeSampleJSON("ab-a0.json", makeSample("a0", 128, 6720, 12000)),
		writeSampleJSON("ab-a1.json", makeSample("a1", 128, 6720, 12050)),
	}
	bPaths := []string{
		writeSampleJSON("ab-b0.json", makeSample("b0", 96, 6720, 12000)),
		writeSampleJSON("ab-b1.json", makeSample("b1", 96, 6720, 12050)),
	}
	out.Reset()
	errBuf.Reset()
	err = runFleetCommand([]string{"-a", strings.Join(aPaths, ","), "-b", strings.Join(bPaths, ",")}, &out, &errBuf)
	if err == nil || !strings.Contains(err.Error(), "INCOMPARABLE") {
		t.Fatalf("A/B step mismatch error = %v, want INCOMPARABLE error", err)
	}
	if !strings.Contains(out.String(), "A vs B") || !strings.Contains(out.String(), "128") || !strings.Contains(out.String(), "96") {
		t.Errorf("A/B stdout missing step mismatch details:\n%s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if err := runFleetCommand([]string{"-allow-incomparable", "-a", strings.Join(aPaths, ","), "-b", strings.Join(bPaths, ",")}, &out, &errBuf); err != nil {
		t.Fatalf("A/B -allow-incomparable: %v", err)
	}

	// 3. Refuse comparing annotate_graphs=true vs annotate_graphs=false and warn on build_version/window_name mismatch.
	annA := makeSample("ann-a0", 128, 6720, 12000)
	annA.AnnotateGraphs = true
	annA.BuildVersion = "rev-111"
	annA.WindowName = "decode"
	annA1 := makeSample("ann-a1", 128, 6720, 12050)
	annA1.AnnotateGraphs = true
	annA1.BuildVersion = "rev-111"
	annA1.WindowName = "decode"

	unannB := makeSample("unann-b0", 128, 6720, 12000)
	unannB.AnnotateGraphs = false
	unannB.BuildVersion = "rev-222"
	unannB.WindowName = "prefill"
	unannB1 := makeSample("unann-b1", 128, 6720, 12050)
	unannB1.AnnotateGraphs = false
	unannB1.BuildVersion = "rev-222"
	unannB1.WindowName = "prefill"

	annAPaths := []string{writeSampleJSON("ann-a0.json", annA), writeSampleJSON("ann-a1.json", annA1)}
	unannBPaths := []string{writeSampleJSON("unann-b0.json", unannB), writeSampleJSON("unann-b1.json", unannB1)}

	out.Reset()
	errBuf.Reset()
	err = runFleetCommand([]string{"-a", strings.Join(annAPaths, ","), "-b", strings.Join(unannBPaths, ",")}, &out, &errBuf)
	if err == nil || !strings.Contains(err.Error(), "INCOMPARABLE") {
		t.Fatalf("annotated vs unannotated error = %v, want INCOMPARABLE", err)
	}
	for _, want := range []string{"annotate_graphs", "build_version", "rev-111", "rev-222", "window_name", "decode", "prefill"} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("stdout missing %q:\n%s", want, out.String())
		}
	}
}

func TestFleetCommandDiagnoseHardware(t *testing.T) {
	dir := t.TempDir()

	writeSampleDir := func(tray string, s advise.FleetSample) string {
		t.Helper()
		sumDir := filepath.Join(dir, "sum-"+tray)
		if err := os.MkdirAll(sumDir, 0755); err != nil {
			t.Fatal(err)
		}
		doc := fleetSampleFile{
			Schema:  fleetSampleSchema,
			Version: fleetSampleVersion,
			Sample:  s,
		}
		raw, err := json.MarshalIndent(doc, "", "  ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(sumDir, fleetSampleFileName), raw, 0600); err != nil {
			t.Fatal(err)
		}
		return sumDir
	}

	makeTray := func(name string) advise.FleetSample {
		cls := func(g, a, c float64) map[string]float64 {
			return map[string]float64{"gemm": g, "attention": a, "collective": c}
		}
		return advise.FleetSample{
			Name:                    name,
			Ranks:                   4,
			Steps:                   128,
			Collectives:             6720,
			CollectiveByKernel:      map[string]int{"all_reduce_1shot_push_kernel": 6720},
			WindowNanos:             100_000_000,
			MeanRankComputeNanos:    55_000_000,
			MaxRankComputeNanos:     56_000_000,
			MeanCollectiveWaitNanos: 3_000_000,
			HasIKET:                 true,
			IKETTransferMS:          2.0,
			IKETSpinMS:              1.5,
			RankIKETTransferMS:      map[string]float64{"TP0": 2.0, "TP1": 2.0, "TP2": 2.0, "TP3": 2.0},
			RankIKETSpinMS:          map[string]float64{"TP0": 1.5, "TP1": 1.5, "TP2": 1.5, "TP3": 1.5},
			ComputeByClass:          cls(30, 15, 8),
			RankComputeByClass: map[string]map[string]float64{
				"TP0": cls(30, 15, 8),
				"TP1": cls(30, 15, 8),
				"TP2": cls(30, 15, 8),
				"TP3": cls(30, 15, 8),
			},
			SMClockMHz:      1980,
			MemClockMHz:     8000,
			RankSMClockMHz:  map[string]float64{"TP0": 1980, "TP1": 1980, "TP2": 1980, "TP3": 1980},
			RankMemClockMHz: map[string]float64{"TP0": 8000, "TP1": 8000, "TP2": 8000, "TP3": 8000},
		}
	}

	// 1. Healthy trays + all 4 outlier buckets loaded purely from --summary-dir (no .pprof).
	dpm01 := makeTray("dpm-01")
	dpm02 := makeTray("dpm-02")
	dpm03 := makeTray("dpm-03")

	dpm16 := makeTray("dpm-16")
	dpm16.Collectives = 11508
	dpm16.CollectiveByKernel["all_reduce_1shot_push_kernel"] = 11508
	dpm16.WindowNanos = 165_000_000
	dpm16.ComputeByClass["gemm"] = 51.0

	dpm05 := makeTray("dpm-05")
	dpm05.Straggler = "TP1"
	dpm05.RankSMClockMHz["TP1"] = 1400
	dpm05.RankComputeByClass["TP1"]["gemm"] = 43.0
	dpm05.ComputeByClass["gemm"] = 33.25

	dpm08 := makeTray("dpm-08")
	dpm08.IKETTransferMS = 3.5
	dpm08.RankIKETTransferMS["TP2"] = 5.0
	dpm08.ComputeByClass["collective"] = 11.5

	dpm09 := makeTray("dpm-09")
	dpm09.Straggler = "TP1"
	dpm09.WindowNanos = 120_000_000
	dpm09.IKETSpinMS = 4.2

	sumDirs := []string{
		writeSampleDir("dpm-01", dpm01),
		writeSampleDir("dpm-02", dpm02),
		writeSampleDir("dpm-03", dpm03),
		writeSampleDir("dpm-16", dpm16),
		writeSampleDir("dpm-05", dpm05),
		writeSampleDir("dpm-08", dpm08),
		writeSampleDir("dpm-09", dpm09),
	}

	// Text table output.
	var out, errBuf bytes.Buffer
	if err := runFleetCommand(append([]string{"--diagnose-hardware"}, sumDirs...), &out, &errBuf); err != nil {
		t.Fatalf("fleet --diagnose-hardware: %v", err)
	}
	for _, want := range []string{
		"Fleet hardware diagnosis (7 tray(s); 6 in baseline, 1 excluded: dpm-16)",
		"workload-split-batch",
		"clock-cap",
		"nvlink-lane-suspect",
		"host-or-other-slowdown",
		"healthy",
	} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("text output missing %q:\n%s", want, out.String())
		}
	}

	// JSON output.
	out.Reset()
	errBuf.Reset()
	if err := runFleetCommand(append([]string{"--diagnose-hardware", "-json"}, sumDirs...), &out, &errBuf); err != nil {
		t.Fatalf("fleet --diagnose-hardware -json: %v", err)
	}
	var diag advise.FleetHardwareDiagnosis
	if err := json.Unmarshal(out.Bytes(), &diag); err != nil {
		t.Fatalf("unmarshal diagnose-hardware JSON: %v\n%s", err, out.String())
	}
	wantByTray := map[string]advise.HardwareDiagnosisKind{
		"dpm-01": advise.HardwareDiagnosisHealthy,
		"dpm-02": advise.HardwareDiagnosisHealthy,
		"dpm-03": advise.HardwareDiagnosisHealthy,
		"dpm-16": advise.HardwareDiagnosisWorkloadSplitBatch,
		"dpm-05": advise.HardwareDiagnosisClockCap,
		"dpm-08": advise.HardwareDiagnosisNVLinkLaneSuspect,
		"dpm-09": advise.HardwareDiagnosisHostOrOther,
	}
	for _, f := range diag.Findings {
		if f.Diagnosis != wantByTray[f.Tray] {
			t.Errorf("JSON tray %s: got %q, want %q (detail: %s)", f.Tray, f.Diagnosis, wantByTray[f.Tray], f.Detail)
		}
	}

	// 2. End-to-end summary-dir-only loading from writeSummaryDir (delete .pprof after writing summary-dir).
	var pprofSumDirs []string
	for i := 0; i < 3; i++ {
		p := writeFleetTestCapture(t, dir, fmt.Sprintf("e2e-%d.pprof", i), 1_000_000, 300_000, 10_000, 2)
		sd := filepath.Join(dir, fmt.Sprintf("e2e-sum-%d", i))
		if err := writeSummaryDir(sd, captureOptions{Output: p}, &captureStatus{}); err != nil {
			t.Fatalf("writeSummaryDir(%s): %v", sd, err)
		}
		if err := os.Remove(p); err != nil {
			t.Fatalf("remove .pprof: %v", err)
		}
		pprofSumDirs = append(pprofSumDirs, sd)
	}
	out.Reset()
	errBuf.Reset()
	if err := runFleetCommand(append([]string{"--diagnose-hardware", "-json"}, pprofSumDirs...), &out, &errBuf); err != nil {
		t.Fatalf("summary-dir-only --diagnose-hardware: %v", err)
	}
	var e2eDiag advise.FleetHardwareDiagnosis
	if err := json.Unmarshal(out.Bytes(), &e2eDiag); err != nil {
		t.Fatalf("unmarshal e2e diagnose JSON: %v", err)
	}
	if e2eDiag.Trays != 3 || e2eDiag.Baseline.ComputeByClass["gemm"] <= 0 {
		t.Errorf("expected populated ComputeByClass from summary-dir-only load, got %+v", e2eDiag.Baseline)
	}
}
