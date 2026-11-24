package main

import (
	"bytes"
	"context"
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

func TestReadableProcessName(t *testing.T) {
	tests := []struct {
		command string
		want    string
	}{
		{"sglang::scheduler_TP0", "sglang::scheduler_TP0"},
		{"sglang::scheduler_TP3\x00", "sglang::scheduler_TP3"},
		{"  sglang::tokenizer  ", "sglang::tokenizer"},
		{"python3 -c from multiprocessing.spawn import spawn_main", ""},
		{"/usr/bin/python3 -m sglang.launch_server --tp-size 4", ""},
		{"/usr/bin/python3", ""},
		{"python3.12", ""},
		{"", ""},
	}
	for _, tt := range tests {
		if got := readableProcessName(tt.command); got != tt.want {
			t.Errorf("readableProcessName(%q) = %q, want %q", tt.command, got, tt.want)
		}
	}
}

// singleGPUSharedStreamTPCapture builds a synthetic GB10-style multi-process
// TP capture where all workers run on device 0, stream 13. commands maps each
// worker PID to its recorded command line in capture-status.json.
func singleGPUSharedStreamTPCapture(commands map[uint64]string) *cudaprof.Capture {
	const base = uint64(10_000_000)
	const us = uint64(1_000)
	files := map[string][]byte{
		"capture.journal": newProcessJournalBuilder(3309500, 1).finalize(),
	}
	generations := []map[string]any{{
		"process": 3309500, "generation": 1, "role": "target",
		"command": "python3 -m sglang.launch_server --tp-size 4",
		"state":   "empty", "selected": true, "disposition": "finalized",
	}}
	for rank := uint64(0); rank < 4; rank++ {
		pid := 3309524 + rank
		b := newProcessJournalBuilder(pid, 1)
		b.append(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver",
			"start": base + 100*us, "end": base + 150*us,
			"process_id": pid, "thread_id": pid,
			"correlation": uint32(10 + rank), "callback_id": uint32(cupti.DriverCBIDCuLaunchKernel),
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": fmt.Sprintf("gemm_tp%d", rank), "device": 0, "context": 1, "stream": 13,
			"start": base + 200*us + rank*10*us, "end": base + 600*us + rank*10*us,
			"correlation": uint32(10 + rank),
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "sgl_kernel::custom_all_reduce_2shot_multimem", "device": 0, "context": 1, "stream": 13,
			"start": base + 700*us + rank*25*us, "end": base + 950*us,
			"correlation": uint32(20 + rank),
		})
		files[fmt.Sprintf("worker-process-%d-1-capture.journal", pid)] = b.finalize()
		generations = append(generations, map[string]any{
			"process": pid, "generation": 1, "role": "child", "command": commands[pid],
			"state": "finalized", "selected": true, "disposition": "finalized",
		})
	}
	status := completeStatus()
	status["capability"] = map[string]any{"clocks_unified": true}
	status["process_completeness"] = map[string]any{
		"schema": 1, "selection": "all", "complete": true, "finalized": 4, "empty": 1,
		"generations": generations,
	}
	return testCapture(files, status)
}

func TestExportPerfettoSetproctitleNames(t *testing.T) {
	renamed := map[uint64]string{
		3309524: "sglang::scheduler_TP0",
		3309525: "sglang::scheduler_TP1",
		3309526: "sglang::scheduler_TP2",
		3309527: "sglang::scheduler_TP3",
	}

	t.Run("full export emits renamed setproctitle track descriptors", func(t *testing.T) {
		dir := t.TempDir()
		capPath := filepath.Join(dir, "gb10-tp4.pprof")
		outPath := filepath.Join(dir, "gb10-tp4.pftrace")
		writeCaptureToFile(t, capPath, singleGPUSharedStreamTPCapture(renamed))

		if err := runExport(context.Background(), []string{"-o", outPath, capPath}); err != nil {
			t.Fatalf("runExport: %v", err)
		}
		data, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		parsed := parseSimplifiedTrace(t, data)
		for rank := 0; rank < 4; rank++ {
			pid := 3309524 + rank
			wantDev := fmt.Sprintf("sglang::scheduler_TP%d (pid %d) device 0 stream 13", rank, pid)
			if !slices.Contains(parsed.trackOrder, wantDev) {
				t.Errorf("full export missing device track %q in %v", wantDev, parsed.trackOrder)
			}
			wantHost := fmt.Sprintf("sglang::scheduler_TP%d (pid %d) thread %d", rank, pid, pid)
			if !slices.Contains(parsed.trackOrder, wantHost) {
				t.Errorf("full export missing host track %q in %v", wantHost, parsed.trackOrder)
			}
		}
	})

	t.Run("simplified export emits renamed setproctitle rank tracks", func(t *testing.T) {
		dir := t.TempDir()
		capPath := filepath.Join(dir, "gb10-tp4.pprof")
		outPath := filepath.Join(dir, "gb10-tp4-simplified.pftrace")
		writeCaptureToFile(t, capPath, singleGPUSharedStreamTPCapture(renamed))

		if err := runExport(context.Background(), []string{"-simplified", "-o", outPath, capPath}); err != nil {
			t.Fatalf("runExport -simplified: %v", err)
		}
		data, err := os.ReadFile(outPath)
		if err != nil {
			t.Fatal(err)
		}
		parsed := parseSimplifiedTrace(t, data)
		for rank := 0; rank < 4; rank++ {
			want := fmt.Sprintf("4. Coalesced Op/Family Rollup [sglang::scheduler_TP%d]", rank)
			if !slices.Contains(parsed.trackOrder, want) {
				t.Errorf("simplified export missing track %q in %v", want, parsed.trackOrder)
			}
		}
	})

	t.Run("fallback to pid when setproctitle is absent", func(t *testing.T) {
		unrenamed := map[uint64]string{
			3309524: "python3 -c from multiprocessing.spawn import spawn_main",
			3309525: "",
			3309526: "",
			3309527: "",
		}
		dir := t.TempDir()
		capPath := filepath.Join(dir, "gb10-unrenamed.pprof")
		fullPath := filepath.Join(dir, "gb10-unrenamed.pftrace")
		simpPath := filepath.Join(dir, "gb10-unrenamed-simplified.pftrace")
		writeCaptureToFile(t, capPath, singleGPUSharedStreamTPCapture(unrenamed))

		if err := runExport(context.Background(), []string{"-o", fullPath, capPath}); err != nil {
			t.Fatalf("runExport: %v", err)
		}
		fullData, err := os.ReadFile(fullPath)
		if err != nil {
			t.Fatal(err)
		}
		fullParsed := parseSimplifiedTrace(t, fullData)
		for rank := 0; rank < 4; rank++ {
			pid := 3309524 + rank
			want := fmt.Sprintf("pid %d device 0 stream 13", pid)
			if !slices.Contains(fullParsed.trackOrder, want) {
				t.Errorf("full export fallback missing %q in %v", want, fullParsed.trackOrder)
			}
		}

		if err := runExport(context.Background(), []string{"-simplified", "-o", simpPath, capPath}); err != nil {
			t.Fatalf("runExport -simplified: %v", err)
		}
		simpData, err := os.ReadFile(simpPath)
		if err != nil {
			t.Fatal(err)
		}
		simpParsed := parseSimplifiedTrace(t, simpData)
		for rank := 0; rank < 4; rank++ {
			pid := 3309524 + rank
			want := fmt.Sprintf("4. Coalesced Op/Family Rollup [pid%d]", pid)
			if !slices.Contains(simpParsed.trackOrder, want) {
				t.Errorf("simplified export fallback missing %q in %v", want, simpParsed.trackOrder)
			}
		}
	})
}

func TestOverviewHTMLMultiProcessSharedStreamAndRankNames(t *testing.T) {
	renamed := map[uint64]string{
		3309524: "sglang::scheduler_TP0",
		3309525: "sglang::scheduler_TP1",
		3309526: "sglang::scheduler_TP2",
		3309527: "sglang::scheduler_TP3",
	}

	t.Run("separates shared (device 0, stream 13) rows by process with rank names", func(t *testing.T) {
		cap := singleGPUSharedStreamTPCapture(renamed)
		journals, err := requireJournals(cap)
		if err != nil {
			t.Fatal(err)
		}
		records, err := timeline.Decode(journals, controllerMaxJournalRecords, 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		report := cudaprof.AnalyzeOverview(records, "driver", nil)
		links := timeline.Correlations(records, "driver")
		host := resolveOverviewHost(cap, records, "")
		tl := buildOverviewTimelineWithCapture(cap, records, report, links, host)

		if len(tl.Streams) != 4 {
			t.Fatalf("len(tl.Streams) = %d, want 4 separate per-process rows for shared (device 0, stream 13): %+v", len(tl.Streams), tl.Streams)
		}
		for rank := 0; rank < 4; rank++ {
			st := tl.Streams[rank]
			wantPID := uint32(3309524 + rank)
			wantLabel := fmt.Sprintf("sglang::scheduler_TP%d · S13", rank)
			if st.Device != 0 || st.Stream != 13 || st.Process != wantPID {
				t.Errorf("Streams[%d] = (dev=%d, stream=%d, pid=%d), want (0, 13, %d)", rank, st.Device, st.Stream, st.Process, wantPID)
			}
			if st.Label != wantLabel {
				t.Errorf("Streams[%d].Label = %q, want %q", rank, st.Label, wantLabel)
			}
		}

		// End-to-end overview -html rendering check.
		dir := t.TempDir()
		capPath := filepath.Join(dir, "gb10-tp4.pprof")
		htmlPath := filepath.Join(dir, "overview.html")
		writeCaptureToFile(t, capPath, cap)
		var out bytes.Buffer
		if err := runOverview([]string{"-html", htmlPath, capPath}, &out); err != nil {
			t.Fatalf("runOverview -html: %v", err)
		}
		htmlBytes, err := os.ReadFile(htmlPath)
		if err != nil {
			t.Fatal(err)
		}
		html := string(htmlBytes)
		for rank := 0; rank < 4; rank++ {
			want := fmt.Sprintf("sglang::scheduler_TP%d · S13", rank)
			if !strings.Contains(html, want) {
				t.Errorf("overview HTML missing stream row label %q", want)
			}
		}
	})

	t.Run("separates shared stream rows with pid fallback when commands absent", func(t *testing.T) {
		cap := singleGPUSharedStreamTPCapture(map[uint64]string{})
		journals, err := requireJournals(cap)
		if err != nil {
			t.Fatal(err)
		}
		records, err := timeline.Decode(journals, controllerMaxJournalRecords, 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		report := cudaprof.AnalyzeOverview(records, "driver", nil)
		tl := buildOverviewTimelineWithCapture(cap, records, report, nil, nil)
		if len(tl.Streams) != 4 {
			t.Fatalf("len(tl.Streams) = %d, want 4", len(tl.Streams))
		}
		for rank := 0; rank < 4; rank++ {
			wantLabel := fmt.Sprintf("pid%d · S13", 3309524+rank)
			if tl.Streams[rank].Label != wantLabel {
				t.Errorf("Streams[%d].Label = %q, want %q", rank, tl.Streams[rank].Label, wantLabel)
			}
		}
	})

	t.Run("single-process capture stream label stays unchanged", func(t *testing.T) {
		b := newProcessJournalBuilder(4242, 1)
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "gemm_single", "device": 0, "context": 1, "stream": 13,
			"start": uint64(1000), "end": uint64(2000), "correlation": uint32(1),
		})
		cap := testCapture(map[string][]byte{"capture.journal": b.finalize()}, completeStatus())
		journals, err := requireJournals(cap)
		if err != nil {
			t.Fatal(err)
		}
		records, err := timeline.Decode(journals, controllerMaxJournalRecords, 1<<20)
		if err != nil {
			t.Fatal(err)
		}
		report := cudaprof.AnalyzeOverview(records, "driver", nil)
		tl := buildOverviewTimelineWithCapture(cap, records, report, nil, nil)
		if len(tl.Streams) != 1 || tl.Streams[0].Label != "GPU Stream 13" || tl.Streams[0].Process != 0 {
			t.Fatalf("single-process Streams = %+v, want 1 row labeled \"GPU Stream 13\" with Process=0", tl.Streams)
		}
	})
}
