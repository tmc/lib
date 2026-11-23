package main

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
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
		{name: "by pid", commands: sglangCommands(), ranks: []string{"pid20", "pid21", "pid22", "pid23"}},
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
