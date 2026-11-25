package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// tpCapture is one capture of a launcher, which runs no CUDA, and four
// tensor-parallel workers, one device each, all on stream 7. Each decode
// step is a GEMM and then an all-reduce that ends at the same moment on
// every rank; the worker whose GEMM takes longer, TP2, enters the
// all-reduce late. commands maps each worker pid to its command line.
func tpCapture(commands map[uint64]string) *cudaprof.Capture {
	files := map[string][]byte{"capture.journal": newProcessJournalBuilder(10, 1).finalize()}
	generations := []map[string]any{{
		"process": 10, "generation": 1, "role": "target", "command": "python3 -m sglang.launch_server",
		"state": "empty", "selected": true, "disposition": "finalized",
	}}
	for rank := uint64(0); rank < 4; rank++ {
		pid := 20 + rank
		b := newProcessJournalBuilder(pid, 1)
		extra := uint64(0)
		if rank == 2 {
			extra = 50_000
		}
		for step := uint64(0); step < 5; step++ {
			t := 1_000_000 + step*1_000_000
			gemmEnd := t + 300_000 + extra
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "gemm_bf16_tn",
				"start": t, "end": gemmEnd, "device": rank, "stream": 7, "correlation": 2*step + 1,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "all_reduce_1shot_push_kernel",
				"start": gemmEnd + 10_000, "end": t + 500_000, "device": rank, "stream": 7, "correlation": 2*step + 2,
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
		"schema": 1, "selection": "all", "complete": true, "finalized": 4, "empty": 1, "generations": generations,
	}
	return testCapture(files, status)
}

func sglangCommands() map[uint64]string {
	return map[uint64]string{
		20: "sglang::scheduler_TP0", 21: "sglang::scheduler_TP1",
		22: "sglang::scheduler_TP2", 23: "sglang::scheduler_TP3",
	}
}

func TestProcessRanks(t *testing.T) {
	tests := []struct {
		name     string
		commands map[uint64]string
		pattern  string
		ranks    []string
		wantErr  string
	}{
		{name: "auto from cmdline TP", commands: sglangCommands(), ranks: []string{"TP0", "TP1", "TP2", "TP3"}},
		{name: "auto from device ordinal", commands: map[uint64]string{20: "python3 -c spawn_main", 21: "python3 -c spawn_main", 22: "python3 -c spawn_main", 23: "python3 -c spawn_main"}, ranks: []string{"rank0", "rank1", "rank2", "rank3"}},
		{name: "by pattern", commands: sglangCommands(), pattern: `TP\d+`, ranks: []string{"TP0", "TP1", "TP2", "TP3"}},
		{name: "by submatch", commands: sglangCommands(), pattern: `TP(\d+)`, ranks: []string{"0", "1", "2", "3"}},
		{name: "unmatched command", commands: map[uint64]string{20: "sglang::scheduler_TP0", 21: "python3 -c spawn_main", 22: "sglang::scheduler_TP2", 23: "sglang::scheduler_TP3"},
			pattern: `TP\d+`, wantErr: `command "python3 -c spawn_main" does not match`},
		{name: "no command", commands: map[uint64]string{20: "sglang::scheduler_TP0"}, pattern: `TP\d+`, wantErr: "has no recorded command"},
		{name: "duplicate names", commands: sglangCommands(), pattern: `scheduler`, wantErr: `both named rank "scheduler"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var re *regexp.Regexp
			if tt.pattern != "" {
				re = regexp.MustCompile(tt.pattern)
			}
			var log strings.Builder
			ranks, err := processRanks(tpCapture(tt.commands), re, &log)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("processRanks error = %v, want %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			var names []string
			for _, r := range ranks {
				names = append(names, r.Name)
			}
			if strings.Join(names, ",") != strings.Join(tt.ranks, ",") {
				t.Errorf("ranks %v, want %v", names, tt.ranks)
			}
			if !strings.Contains(log.String(), "pid 22 generation 1 devices [2]") {
				t.Errorf("mapping does not bind pid 22 to device 2:\n%s", log.String())
			}
		})
	}
}

func TestProcessRanksFallbackPIDWhenDevicesShared(t *testing.T) {
	files := map[string][]byte{}
	var generations []map[string]any
	for i, pid := range []uint64{20, 21} {
		b := newProcessJournalBuilder(pid, 1)
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "gemm_bf16_tn",
			"start": uint64(1_000_000), "end": uint64(2_000_000), "device": uint32(0), "stream": 7, "correlation": uint32(i + 1),
		})
		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": "python3 -c spawn_main",
			"state": "finalized", "selected": true, "disposition": "finalized",
		})
	}
	status := completeStatus()
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 2, "generations": generations,
	}
	ranks, err := processRanks(testCapture(files, status), nil, &strings.Builder{})
	if err != nil {
		t.Fatalf("processRanks: %v", err)
	}
	if len(ranks) != 2 || ranks[0].Name != "pid20" || ranks[1].Name != "pid21" {
		t.Errorf("ranks = [%q, %q], want [pid20, pid21]", ranks[0].Name, ranks[1].Name)
	}
}

func TestAdviseProcessesGraphTraceSpan(t *testing.T) {
	files := map[string][]byte{}
	var generations []map[string]any
	for rank := uint64(0); rank < 2; rank++ {
		pid := 30 + rank
		b := newProcessJournalBuilder(pid, 1)
		for step := uint64(0); step < 3; step++ {
			st := 1_000_000 + step*2_000_000
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "graph_trace", "valid": true, "name": "",
				"start": st, "end": st + 1_500_000, "device": uint32(rank), "stream": 7,
				"correlation": uint32(step + 1), "graph_id": uint32(9),
			})
		}
		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": fmt.Sprintf("sglang::scheduler_TP%d", rank),
			"state": "finalized", "selected": true, "disposition": "finalized",
		})
	}
	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true, "graph_traces": true, "graph_trace_mode": "graph"}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 2, "generations": generations,
	}
	ranks, err := processRanks(testCapture(files, status), nil, &strings.Builder{})
	if err != nil {
		t.Fatalf("processRanks(graph_trace): %v", err)
	}
	if len(ranks) != 2 || ranks[0].Name != "TP0" || ranks[1].Name != "TP1" {
		t.Fatalf("ranks = %+v, want TP0 and TP1", ranks)
	}
	rep, err := advise.AnalyzeRanks(ranks, advise.AlignClock)
	if err != nil {
		t.Fatalf("AnalyzeRanks(graph_trace): %v", err)
	}
	for _, rs := range rep.Ranks.Ranks {
		if rs.SpanNanos != 5_500_000 {
			t.Errorf("%s SpanNanos = %d, want 5500000", rs.Name, rs.SpanNanos)
		}
		if rs.ComputeNanos != 4_500_000 {
			t.Errorf("%s ComputeNanos = %d, want 4500000", rs.Name, rs.ComputeNanos)
		}
	}
}

// TestAdviseProcessesStraggler checks the whole analysis on one capture:
// the four workers share a stream id, and the late rank is found and named.
func TestAdviseProcessesStraggler(t *testing.T) {
	ranks, err := processRanks(tpCapture(sglangCommands()), regexp.MustCompile(`TP\d+`), &strings.Builder{})
	if err != nil {
		t.Fatal(err)
	}
	report, err := advise.AnalyzeRanks(ranks, advise.AlignClock)
	if err != nil {
		t.Fatal(err)
	}
	tl := report.Ranks
	if tl.Collectives != 5 || tl.Straggler != "TP2" {
		t.Fatalf("collectives %d straggler %q, want 5 and TP2", tl.Collectives, tl.Straggler)
	}
	if tl.MaxSkewNanos != 50_000 {
		t.Errorf("max skew %d, want 50000", tl.MaxSkewNanos)
	}
}

func TestParseAdvisePerProcess(t *testing.T) {
	tests := []struct {
		args    []string
		align   advise.Alignment
		wantErr string
	}{
		{args: []string{"-per-process", "serve.pprof"}, align: advise.AlignClock},
		{args: []string{"-per-process", "-align=collective", "serve.pprof"}, align: advise.AlignCollective},
		{args: []string{"-per-process", "-rank-pattern", `TP\d+`, "serve.pprof"}, align: advise.AlignClock},
		{args: []string{"-rank-pattern", `TP\d+`, "serve.pprof"}, wantErr: "-rank-pattern needs -per-process"},
		{args: []string{"-per-process", "a.pprof", "b.pprof"}, wantErr: "-per-process takes one capture"},
		{args: []string{"-per-process", "-window", "decode", "serve.pprof"}, align: advise.AlignClock},
		{args: []string{"-per-process", "-warmup-ms", "5", "serve.pprof"}, wantErr: "-per-process takes one capture"},
		{args: []string{"-per-process", "-rank-pattern", "(", "serve.pprof"}, wantErr: "missing closing )"},
	}
	for _, tt := range tests {
		opts, err := parseAdviseArgs(tt.args)
		if tt.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("parseAdviseArgs(%q) error = %v, want %q", tt.args, err, tt.wantErr)
			}
			continue
		}
		if err != nil {
			t.Errorf("parseAdviseArgs(%q): %v", tt.args, err)
			continue
		}
		if !opts.perProcess || opts.align != tt.align {
			t.Errorf("parseAdviseArgs(%q): perProcess %v align %q, want true and %q", tt.args, opts.perProcess, opts.align, tt.align)
		}
	}
}

// TestProcessWindow checks that a supplied window selects the same steps on
// every rank: the last two of five.
func TestProcessWindow(t *testing.T) {
	cap := tpCapture(sglangCommands())
	file := filepath.Join(t.TempDir(), "windows.txt")
	// Steps start every 1 ms from 1 ms; steps 3 and 4 run from 4 ms to 5.5 ms.
	if err := os.WriteFile(file, []byte("waves 3999000 5600000\n"), 0600); err != nil {
		t.Fatal(err)
	}
	var log strings.Builder
	keep, err := processWindow(cap, windowFlags{spec: "waves", file: file}, &log)
	if err != nil {
		t.Fatal(err)
	}
	ranks, err := processRanks(cap, regexp.MustCompile(`TP\d+`), &strings.Builder{})
	if err != nil {
		t.Fatal(err)
	}
	for i := range ranks {
		ranks[i].Keep = keep
	}
	report, err := advise.AnalyzeRanks(ranks, advise.AlignClock)
	if err != nil {
		t.Fatal(err)
	}
	if got := report.Ranks.Collectives; got != 2 {
		t.Errorf("window kept %d collectives, want 2", got)
	}
	if !strings.Contains(log.String(), "window waves: 1 occurrence(s) covering 1601000 ns") {
		t.Errorf("window line: %q", log.String())
	}
	if _, err := processWindow(cap, windowFlags{spec: "nope", file: file}, &log); err == nil {
		t.Error("an unknown window was accepted")
	}
}

// TestAdviseProcessesWindowCadence checks that cudaprof advise -per-process
// clips rank-launch-cadence host launches, graph replays, and gaps to -window
// rather than counting the whole capture identically across windows.
func TestAdviseProcessesWindowCadence(t *testing.T) {
	const (
		cbidCuLaunchKernel = 307
		cbidCuGraphLaunch  = 514
	)
	files := map[string][]byte{"capture.journal": newProcessJournalBuilder(10, 1).finalize()}
	generations := []map[string]any{{
		"process": 10, "generation": 1, "role": "target", "command": "python3 -m sglang.launch_server",
		"state": "empty", "selected": true, "disposition": "finalized",
	}}
	cmds := sglangCommands()
	for rank := uint64(0); rank < 4; rank++ {
		pid := 20 + rank
		b := newProcessJournalBuilder(pid, 1)
		var corr uint32 = 1

		// Window c1 [1_000_000, 2_000_000]: 3 kernel launches + 1 graph replay = 4 launches.
		// TP2 has 80 us gap vs 10 us on other ranks.
		c1Gap := uint64(10_000)
		if rank == 2 {
			c1Gap = 80_000
		}
		ht := uint64(1_000_000)
		for i := 0; i < 3; i++ {
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "cbid": cbidCuLaunchKernel, "thread": 7,
				"start": ht, "end": ht + 2_000, "correlation": corr,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "gemm_bf16_tn",
				"start": ht + 2_500, "end": ht + 6_000, "device": rank, "stream": 7, "correlation": corr,
			})
			corr++
			ht += 2_000 + c1Gap
		}
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "cbid": cbidCuGraphLaunch, "thread": 7,
			"start": ht, "end": ht + 2_000, "correlation": corr,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "graph_trace", "valid": true, "name": "graph_trace",
			"start": ht + 2_500, "end": ht + 8_000, "device": rank, "stream": 7, "graph_id": 1, "correlation": corr,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true, "name": "all_reduce_1shot_push_kernel",
			"start": ht + 3_000, "end": ht + 8_000, "device": rank, "stream": 7, "graph_id": 1, "graph_node_id": 1, "correlation": corr,
		})
		corr++

		// Window c32 [5_000_000, 7_000_000]: 5 kernel launches + 2 graph replays = 7 launches.
		// TP1 has 100 us gap vs 12 us on other ranks.
		c32Gap := uint64(12_000)
		if rank == 1 {
			c32Gap = 100_000
		}
		ht = 5_000_000
		for i := 0; i < 5; i++ {
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "cbid": cbidCuLaunchKernel, "thread": 7,
				"start": ht, "end": ht + 2_000, "correlation": corr,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "gemm_bf16_tn",
				"start": ht + 2_500, "end": ht + 6_000, "device": rank, "stream": 7, "correlation": corr,
			})
			corr++
			ht += 2_000 + c32Gap
		}
		for i := 0; i < 2; i++ {
			b.append(wire.KindAPI, map[string]any{
				"kind": "api", "domain": "driver", "cbid": cbidCuGraphLaunch, "thread": 7,
				"start": ht, "end": ht + 2_000, "correlation": corr,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "graph_trace", "valid": true, "name": "graph_trace",
				"start": ht + 2_500, "end": ht + 8_000, "device": rank, "stream": 7, "graph_id": 2, "correlation": corr,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true, "name": "all_reduce_1shot_push_kernel",
				"start": ht + 3_000, "end": ht + 8_000, "device": rank, "stream": 7, "graph_id": 2, "graph_node_id": 1, "correlation": corr,
			})
			corr++
			ht += 2_000 + c32Gap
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

	dir := t.TempDir()
	capPath := filepath.Join(dir, "tp.pprof")
	f, err := os.Create(capPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	winFile := filepath.Join(dir, "windows.txt")
	if err := os.WriteFile(winFile, []byte("c1 1000000 2000000\nc32 5000000 7000000\n"), 0600); err != nil {
		t.Fatal(err)
	}

	run := func(extra ...string) advise.Report {
		t.Helper()
		args := append([]string{"--format=json", "-per-process", "-rank-pattern", `TP\d+`}, extra...)
		args = append(args, capPath)
		out := captureStdout(t, func() error { return runAdviseCommand(args) })
		var rep advise.Report
		if err := json.Unmarshal([]byte(out), &rep); err != nil {
			t.Fatalf("unmarshal json (%v): %v\n%s", extra, err, out)
		}
		return rep
	}

	repAll := run()
	repC1 := run("-window", "c1", "-window-file", winFile)
	repC32 := run("-window", "c32", "-window-file", winFile)

	checkCounts := func(label string, rep advise.Report, wantLaunches, wantReplays int) {
		t.Helper()
		if rep.Ranks == nil || len(rep.Ranks.Ranks) != 4 {
			t.Fatalf("%s: got %+v ranks, want 4", label, rep.Ranks)
		}
		for _, r := range rep.Ranks.Ranks {
			if r.HostLaunches != wantLaunches || r.GraphReplays != wantReplays {
				t.Errorf("%s rank %s: HostLaunches=%d GraphReplays=%d, want %d/%d",
					label, r.Name, r.HostLaunches, r.GraphReplays, wantLaunches, wantReplays)
			}
		}
	}
	checkCounts("all", repAll, 11, 3)
	checkCounts("c1", repC1, 4, 1)
	checkCounts("c32", repC32, 7, 2)

	cadenceFinding := func(label string, rep advise.Report) string {
		t.Helper()
		for _, it := range rep.Items {
			if it.Rule == "rank-launch-cadence" {
				return it.Finding
			}
		}
		t.Fatalf("%s: missing rank-launch-cadence item in %+v", label, rep.Items)
		return ""
	}
	if f := cadenceFinding("c1", repC1); !strings.Contains(f, "TP2 submitted 4 launches") {
		t.Errorf("c1 cadence finding = %q, want 'TP2 submitted 4 launches'", f)
	}
	if f := cadenceFinding("c32", repC32); !strings.Contains(f, "TP1 submitted 7 launches") {
		t.Errorf("c32 cadence finding = %q, want 'TP1 submitted 7 launches'", f)
	}
	if f := cadenceFinding("all", repAll); !strings.Contains(f, "submitted 11 launches") && !strings.Contains(f, "Systemic host launch overhead") {
		t.Errorf("all cadence finding = %q, want 11 launches or systemic overhead", f)
	}
}

// TestAdviseProcessesIKETSidecarRouting checks that cudaprof advise -per-process
// routes top-level per-PID IKET sidecars (iket-pid-<pid>.iket.json and .cprf)
// to each split rank capture so analyzeMultiRankIKET joins them and emits the
// iket-collective-spin finding (including under -window).
func TestAdviseProcessesIKETSidecarRouting(t *testing.T) {
	cap := tpCapture(sglangCommands())
	for rank := uint64(0); rank < 4; rank++ {
		pid := 20 + rank
		// Earlier-arriving ranks spin longer; TP2 (straggler) spins least.
		spinNs := uint64(45_000)
		if rank == 2 {
			spinNs = 5_000
		}
		transferNs := uint64(30_000)
		var launches []iket.Launch
		for step := uint64(0); step < 5; step++ {
			base := 1_000_000 + step*1_000_000
			launches = append(launches, iket.Launch{
				KernelName: "all_reduce_1shot_push_kernel",
				GridDimX:   1,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  32,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{WarpLocIdxs: []int{0}, StartTs: base, EndTs: base + spinNs, RangeNameIdx: 0},
					{WarpLocIdxs: []int{0}, StartTs: base + spinNs, EndTs: base + spinNs + transferNs, RangeNameIdx: 1},
				},
				Markers: []iket.Marker{},
				WarpLifetimes: []iket.WarpLifetime{
					{LocIdx: 0, StartTs: base, EndTs: base + spinNs + transferNs},
				},
			})
		}
		tr := &iket.Trace{
			StringTable:   []string{"peer_spin_wait", "nvlink_transfer"},
			LocationTable: []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
			Launches:      launches,
		}
		traceJSON, err := json.Marshal(tr)
		if err != nil {
			t.Fatal(err)
		}
		cap.Files[fmt.Sprintf("iket-pid-%d.iket.json", pid)] = traceJSON
		// Also attach a per-PID .cprf binary sidecar to verify it is routed cleanly too.
		cap.Files[fmt.Sprintf("iket-pid-%d.cprf", pid)] = []byte("not-a-real-cprf")
	}

	dir := t.TempDir()
	capPath := filepath.Join(dir, "tp-iket.pprof")
	f, err := os.Create(capPath)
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

	winFile := filepath.Join(dir, "windows.txt")
	if err := os.WriteFile(winFile, []byte("c32 2999000 5600000\n"), 0600); err != nil {
		t.Fatal(err)
	}

	out := captureStdout(t, func() error {
		return runAdviseCommand([]string{
			"--format=json", "-per-process", "-rank-pattern", `TP\d+`,
			"-window", "c32", "-window-file", winFile, capPath,
		})
	})
	var rep advise.Report
	if err := json.Unmarshal([]byte(out), &rep); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, out)
	}
	if rep.Ranks == nil || rep.Ranks.IKETCollective == nil {
		t.Fatalf("expected rep.Ranks.IKETCollective to be populated, got %+v", rep.Ranks)
	}
	if rep.Ranks.IKETCollective.RanksWithIKET != 4 {
		t.Errorf("RanksWithIKET = %d, want 4", rep.Ranks.IKETCollective.RanksWithIKET)
	}
	if rep.Ranks.IKETCollective.JoinedLaunches != 12 {
		t.Errorf("JoinedLaunches = %d, want 12 (3 window steps x 4 ranks)", rep.Ranks.IKETCollective.JoinedLaunches)
	}
	foundSpin := false
	for _, it := range rep.Items {
		if it.Rule == "iket-collective-spin" {
			foundSpin = true
			if !strings.Contains(it.Finding, "4/4 rank(s)") {
				t.Errorf("iket-collective-spin finding = %q, want 4/4 rank(s)", it.Finding)
			}
			break
		}
	}
	if !foundSpin {
		t.Fatalf("missing iket-collective-spin item in %+v", rep.Items)
	}
}
