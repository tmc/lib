package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func multiProcessStream7Journals(t *testing.T) map[string][]byte {
	t.Helper()
	buildWorker := func(pid uint64, name1, name2 string, s1, e1, s2, e2 uint64) []byte {
		var buf bytes.Buffer
		var seq uint64
		var session [16]byte
		session[0] = 0x77
		appendRec := func(kind uint16, payload map[string]any) {
			data, err := json.Marshal(payload)
			if err != nil {
				t.Fatal(err)
			}
			seq++
			rec := wire.Record{
				Kind:     kind,
				Identity: wire.Identity{Session: session, Process: pid, Generation: 1},
				Sequence: seq,
				Payload:  data,
			}
			if err := wire.Write(&buf, rec, wire.Limits{}); err != nil {
				t.Fatal(err)
			}
		}
		appendRec(wire.KindBootstrap, map[string]any{"kind": "bootstrap"})
		appendRec(wire.KindCapability, map[string]any{"kind": "capability", "clocks_unified": true})
		ok := true
		dep := func(ord uint64, site, kind string, corr uint32, extra map[string]any) {
			m := map[string]any{
				"kind":             "dependency",
				"domain":           "driver",
				"dependency_event": kind,
				"site":             site,
				"ordinal":          ord,
				"callback_id":      1,
				"correlation":      corr,
				"context":          1,
				"stream_handle":    uint64(7),
				"timestamp_domain": "monotonic",
				"success":          &ok,
			}
			for k, v := range extra {
				m[k] = v
			}
			appendRec(wire.KindAPI, m)
		}
		kernel := func(name string, start, end uint64, corr uint32) {
			appendRec(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "name": name, "valid": true,
				"device": 0, "context": 1, "stream": 7, "start": start, "end": end, "correlation": corr,
			})
		}
		// Non-blocking stream handle 7 in this process.
		dep(1, "enter", "create_stream", 10, map[string]any{"flags": 1})
		dep(2, "exit", "create_stream", 10, map[string]any{"flags": 1})
		// Launch 1 on stream 7.
		dep(3, "enter", "launch", 1, nil)
		dep(4, "exit", "launch", 1, nil)
		appendRec(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "start": s1 - 100, "end": s1 - 50,
			"process_id": pid, "thread_id": 1, "correlation": 1, "callback_id": 1,
		})
		kernel(name1, s1, e1, 1)
		// Launch 2 on stream 7.
		dep(5, "enter", "launch", 2, nil)
		dep(6, "exit", "launch", 2, nil)
		appendRec(wire.KindAPI, map[string]any{
			"kind": "api", "domain": "driver", "start": s2 - 100, "end": s2 - 50,
			"process_id": pid, "thread_id": 1, "correlation": 2, "callback_id": 1,
		})
		kernel(name2, s2, e2, 2)
		appendRec(wire.KindFinalized, map[string]any{"kind": "finalized", "dropped": 0})
		return buf.Bytes()
	}

	return map[string][]byte{
		// Process A stream 7: [1000, 3000], gap 2000 ns, [5000, 7000]
		"worker-process-1001-1-capture.journal": buildWorker(1001, "tp_a1", "tp_a2", 1_000, 3_000, 5_000, 7_000),
		// Process B stream 7: [2000, 6000] (overlapping A!), gap 3000 ns, [9000, 11000]
		"worker-process-1002-1-capture.journal": buildWorker(1002, "tp_b1", "tp_b2", 2_000, 6_000, 9_000, 11_000),
	}
}

// TestMultiProcessSharedStream7Readers verifies every single-capture reader on
// a synthetic two-process capture where Process A and Process B both use stream
// ID 7 at overlapping timestamps.
func TestMultiProcessSharedStream7Readers(t *testing.T) {
	journals := multiProcessStream7Journals(t)
	cap := testCapture(journals, completeStatus())

	t.Run("gaps refuses multi-process with -process PID guidance", func(t *testing.T) {
		_, err := analyzeGaps(cap, gapOptions{warmupMS: 0, maxRecords: controllerMaxJournalRecords})
		if !errors.Is(err, timeline.ErrMultiProcess) {
			t.Fatalf("analyzeGaps err = %v, want ErrMultiProcess", err)
		}
		if !strings.Contains(err.Error(), "-process PID") {
			t.Errorf("analyzeGaps err = %q, want -process PID guidance", err.Error())
		}
	})

	t.Run("iterations refuses multi-process with -process PID guidance", func(t *testing.T) {
		_, err := measureIterations(cap, regexp.MustCompile("tp_"), nil, iterationsOptions{skip: 0}, nil)
		if !errors.Is(err, timeline.ErrMultiProcess) {
			t.Fatalf("measureIterations err = %v, want ErrMultiProcess", err)
		}
		if !strings.Contains(err.Error(), "-process PID") {
			t.Errorf("measureIterations err = %q, want -process PID guidance", err.Error())
		}
	})

	t.Run("kernels refuses multi-process with -process PID guidance", func(t *testing.T) {
		_, err := kernelReport(cap, regexp.MustCompile(""), compareOptions{phase: -1, allowUnresolved: true}, kernelOptions{})
		if !errors.Is(err, timeline.ErrMultiProcess) {
			t.Fatalf("kernelReport err = %v, want ErrMultiProcess", err)
		}
		if !strings.Contains(err.Error(), "-process PID") {
			t.Errorf("kernelReport err = %q, want -process PID guidance", err.Error())
		}
		_, err = listWindows(cap, compareOptions{phase: -1})
		if !errors.Is(err, timeline.ErrMultiProcess) {
			t.Fatalf("listWindows err = %v, want ErrMultiProcess", err)
		}
	})

	t.Run("export isolates Process A and Process B stream 7 tracks", func(t *testing.T) {
		records, _, _, err := decodeTraceJournals(journals, controllerMaxJournalRecords, 1<<20, false)
		if err != nil {
			t.Fatalf("decodeTraceJournals: %v", err)
		}
		uuids, names := assignTracks(records)
		devTracks := make(map[string]uint64)
		for i, r := range records {
			if r.kind != trackDevice {
				continue
			}
			track := names[uuids[i]-1]
			if strings.Contains(track, "overlap") {
				t.Errorf("unexpected overlap lane %q for %s in %s: streams merged across processes", track, r.rec.Name, r.journal)
			}
			if prev, ok := devTracks[r.journal]; ok && prev != uuids[i] {
				t.Errorf("journal %s split across track %d and %d", r.journal, prev, uuids[i])
			}
			devTracks[r.journal] = uuids[i]
		}
		if len(devTracks) != 2 {
			t.Fatalf("device tracks = %v, want 2 distinct journals", devTracks)
		}
		uA := devTracks["worker-process-1001-1-capture.journal"]
		uB := devTracks["worker-process-1002-1-capture.journal"]
		if uA == uB {
			t.Fatalf("Process A and Process B share device track UUID %d", uA)
		}
		nameA, nameB := names[uA-1], names[uB-1]
		if nameA == nameB {
			t.Errorf("Process A and Process B share identical track name %q", nameA)
		}
		if nameA != "pid 1001 device 0 stream 7" || nameB != "pid 1002 device 0 stream 7" {
			t.Errorf("track names = (%q, %q), want (\"pid 1001 device 0 stream 7\", \"pid 1002 device 0 stream 7\")", nameA, nameB)
		}
	})

	t.Run("dependency keeps Process A and Process B stream 7 edges isolated", func(t *testing.T) {
		records, err := timeline.Decode(journals, controllerMaxJournalRecords, 1<<20)
		if err != nil {
			t.Fatalf("timeline.Decode: %v", err)
		}
		graph, _ := dependencyInventory(records)
		if len(graph.Nodes) != 4 {
			t.Fatalf("len(graph.Nodes) = %d, want 4", len(graph.Nodes))
		}
		if len(graph.Edges) != 2 {
			t.Fatalf("len(graph.Edges) = %d, want 2 (one stream_order edge per process): %+v", len(graph.Edges), graph.Edges)
		}
		nodeClock := make(map[string]string, len(graph.Nodes))
		for _, n := range graph.Nodes {
			nodeClock[n.ID] = n.Clock
		}
		clocks := make(map[string]int)
		for _, e := range graph.Edges {
			if e.Kind != "stream_order" {
				t.Errorf("edge %+v kind = %q, want stream_order", e, e.Kind)
			}
			if nodeClock[e.From] != nodeClock[e.To] {
				t.Errorf("cross-process dependency edge %+v: %s -> %s", e, nodeClock[e.From], nodeClock[e.To])
			}
			clocks[nodeClock[e.From]]++
		}
		if clocks["worker-process-1001-1-capture.journal"] != 1 || clocks["worker-process-1002-1-capture.journal"] != 1 {
			t.Errorf("stream_order edges by journal = %v, want 1 per process", clocks)
		}
		// Ensure AnalyzeDependency accepts the multi-process inventory cleanly.
		if _, err := cudaprof.AnalyzeDependency(graph); err != nil {
			t.Fatalf("AnalyzeDependency: %v", err)
		}
	})
}

// A compiler helper can finalize its journal without launching any work.
// Keep the journal for provenance, but do not count it as a GPU worker.
func TestGapsEmptyHelper(t *testing.T) {
	journals := map[string][]byte{
		"worker-process-1001-1-capture.journal": newProcessJournalBuilder(1001, 1).kernel(1000, 2000, 1).finalize(),
		"worker-process-1002-1-capture.journal": newProcessJournalBuilder(1002, 1).finalize(),
	}
	r, err := analyzeGaps(testCapture(journals, completeStatus()), gapOptions{maxRecords: controllerMaxJournalRecords})
	if err != nil {
		t.Fatal(err)
	}
	if r.Activities != 1 || len(r.Journals) != 2 {
		t.Fatalf("got %d activities in %d journals, want 1 in 2", r.Activities, len(r.Journals))
	}
}

// A set-aside interval must not turn a second worker into an empty helper.
func TestGapsGraphWorker(t *testing.T) {
	journals := map[string][]byte{
		"worker-process-1001-1-capture.journal": newProcessJournalBuilder(1001, 1).kernel(1000, 2000, 1).finalize(),
		"worker-process-1002-1-capture.journal": newProcessJournalBuilder(1002, 1).graphTrace(0, 3000, 4000, 1, 1).finalize(),
	}
	opts := gapOptions{maxRecords: controllerMaxJournalRecords}.analysis()
	opts.SetAside = []timeline.Span{{Start: 3000, End: 4000}}
	if _, err := cudaprof.AnalyzeGaps(testCapture(journals, completeStatus()), opts); !errors.Is(err, timeline.ErrMultiProcess) {
		t.Fatalf("AnalyzeGaps returned %v, want ErrMultiProcess", err)
	}
}
