package main

import (
	"bytes"
	"encoding/json"
	"math"
	"path/filepath"
	"strings"
	"testing"
)

func TestTraceGenerationAndDualStreamOverlap(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	doc, err := GenerateTraceDocument(topo, TraceOptions{
		Preset:         "small",
		TargetArch:     "sm_90a",
		Device:         "NVIDIA H200",
		Steps:          4,
		SpecK:          4,
		EPDegree:       4,
		UseCUGraphExec: true,
	})
	if err != nil {
		t.Fatalf("GenerateTraceDocument: %v", err)
	}

	if len(doc.StepRecords) != 4 {
		t.Fatalf("len(StepRecords) = %d, want 4", len(doc.StepRecords))
	}
	if len(doc.Spans) == 0 {
		t.Fatal("expected non-empty TraceDocument.Spans")
	}

	var stream0Spans, stream1Spans, specControlSpans []TraceSpan
	for _, sp := range doc.Spans {
		if sp.DurationUs <= 0 {
			t.Errorf("span %q has non-positive DurationUs=%v", sp.Name, sp.DurationUs)
		}
		if sp.TrackID == TrackIDStreamCompute && sp.StreamID == 0 {
			stream0Spans = append(stream0Spans, sp)
		}
		if sp.TrackID == TrackIDStreamNVLink && sp.StreamID == 1 {
			stream1Spans = append(stream1Spans, sp)
		}
		if sp.TrackID == TrackIDSpecControl {
			specControlSpans = append(specControlSpans, sp)
		}
	}

	if len(stream0Spans) == 0 {
		t.Fatal("expected Stream 0 (Compute) spans")
	}
	if len(stream1Spans) == 0 {
		t.Fatal("expected Stream 1 (NVLink / Dual-Stream Overlap) spans under EP=4")
	}
	if len(specControlSpans) == 0 {
		t.Fatal("expected Track 3 (Speculative Control & KV Frontier) spans")
	}

	// Verify true concurrent interval overlap between Stream 0 and Stream 1.
	overlapIntervals := 0
	var measuredOverlapUs float64
	for _, s0 := range stream0Spans {
		s0End := s0.StartUs + s0.DurationUs
		for _, s1 := range stream1Spans {
			s1End := s1.StartUs + s1.DurationUs
			ovStart := math.Max(s0.StartUs, s1.StartUs)
			ovEnd := math.Min(s0End, s1End)
			if ovEnd > ovStart {
				overlapIntervals++
				measuredOverlapUs += ovEnd - ovStart
			}
		}
	}
	if overlapIntervals == 0 || measuredOverlapUs <= 0 {
		t.Fatalf("expected concurrent overlapping spans between Stream 0 and Stream 1, got intervals=%d overlap=%v",
			overlapIntervals, measuredOverlapUs)
	}

	summary := SummarizeTraceRoofline(doc)
	if summary.OverlappedSavingsUs <= 0 {
		t.Fatalf("Summary.OverlappedSavingsUs = %v, want > 0", summary.OverlappedSavingsUs)
	}
	if summary.CriticalPathDurationUs <= 0 {
		t.Fatalf("Summary.CriticalPathDurationUs = %v, want > 0", summary.CriticalPathDurationUs)
	}
	if summary.WeightedSOLPct <= 0 || summary.WeightedSOLPct > 100 {
		t.Fatalf("Summary.WeightedSOLPct = %v, want in (0, 100]", summary.WeightedSOLPct)
	}
	if summary.GraphLaunchesPerStep != 1 {
		t.Fatalf("Summary.GraphLaunchesPerStep = %d, want 1 under CUgraphExec", summary.GraphLaunchesPerStep)
	}

	// Verify counter events (ph: "C") with KV cache bytes, HBM GB/s, and NVLink GB/s.
	counterCount := 0
	for _, ev := range doc.TraceEvents {
		if ev.Ph != "C" {
			continue
		}
		counterCount++
		for _, key := range []string{
			"kv_cache_full_bytes",
			"kv_cache_sliding_bytes",
			"hbm_bandwidth_gbs",
			"nvlink_bandwidth_gbs",
		} {
			if _, ok := ev.Args[key]; !ok {
				t.Errorf("counter event missing arg %q: %+v", key, ev.Args)
			}
		}
	}
	if counterCount != 4 {
		t.Fatalf("counter events (ph='C') = %d, want 4", counterCount)
	}
}

func TestChromeTraceJSONAndEngineStepJSONLRoundTrip(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	doc, err := GenerateTraceDocument(topo, TraceOptions{
		Preset:         "small",
		TargetArch:     "sm_90a",
		Device:         "NVIDIA H200",
		Steps:          3,
		SpecK:          4,
		EPDegree:       4,
		UseCUGraphExec: true,
	})
	if err != nil {
		t.Fatalf("GenerateTraceDocument: %v", err)
	}

	// 1. Round-trip Chrome Trace JSON
	var chromeBuf bytes.Buffer
	if err := WriteChromeTraceJSON(&chromeBuf, doc); err != nil {
		t.Fatalf("WriteChromeTraceJSON: %v", err)
	}

	var parsedDoc TraceDocument
	if err := json.Unmarshal(chromeBuf.Bytes(), &parsedDoc); err != nil {
		t.Fatalf("Unmarshal ChromeTraceJSON: %v", err)
	}
	if len(parsedDoc.TraceEvents) == 0 {
		t.Fatal("parsed traceEvents is empty")
	}

	phCounts := map[string]int{}
	lastTsByTid := map[int]float64{}
	var globalLastNonMetaTs float64

	for i, ev := range parsedDoc.TraceEvents {
		switch ev.Ph {
		case "M", "X", "C":
			phCounts[ev.Ph]++
		default:
			t.Fatalf("event[%d] has unexpected ph=%q", i, ev.Ph)
		}

		if ev.Ph == "X" {
			if ev.Dur <= 0 {
				t.Errorf("event[%d] (%s) has non-positive dur=%v", i, ev.Name, ev.Dur)
			}
			if ev.Args == nil {
				t.Errorf("event[%d] (%s) missing args", i, ev.Name)
			} else {
				if _, ok := ev.Args["eclass_id"]; !ok {
					t.Errorf("event[%d] (%s) missing eclass_id annotation", i, ev.Name)
				}
				if _, ok := ev.Args["rewrite_rule"]; !ok {
					t.Errorf("event[%d] (%s) missing rewrite_rule annotation", i, ev.Name)
				}
				if _, ok := ev.Args["achieved_sol_pct"]; !ok {
					t.Errorf("event[%d] (%s) missing achieved_sol_pct annotation", i, ev.Name)
				}
			}
		}

		if ev.Ph != "M" {
			if ev.Ts+1e-9 < globalLastNonMetaTs {
				t.Errorf("non-monotonic global timestamp at event[%d]: ts=%v < prev=%v", i, ev.Ts, globalLastNonMetaTs)
			}
			globalLastNonMetaTs = ev.Ts

			if prevTidTs, ok := lastTsByTid[ev.Tid]; ok && ev.Ts+1e-9 < prevTidTs {
				t.Errorf("non-monotonic track %d timestamp at event[%d]: ts=%v < prev=%v", ev.Tid, i, ev.Ts, prevTidTs)
			}
			lastTsByTid[ev.Tid] = ev.Ts
		}
	}

	if phCounts["M"] < 5 {
		t.Errorf("metadata events ph='M' = %d, want >= 5", phCounts["M"])
	}
	if phCounts["X"] == 0 {
		t.Error("complete events ph='X' = 0, want > 0")
	}
	if phCounts["C"] != 3 {
		t.Errorf("counter events ph='C' = %d, want 3", phCounts["C"])
	}

	// 2. Round-trip ENGINE_STEP JSONL
	var jsonlBuf bytes.Buffer
	if err := WriteEngineStepJSONL(&jsonlBuf, doc.StepRecords); err != nil {
		t.Fatalf("WriteEngineStepJSONL: %v", err)
	}

	lines := strings.Split(strings.TrimSpace(jsonlBuf.String()), "\n")
	if len(lines) != 3 {
		t.Fatalf("JSONL line count = %d, want 3", len(lines))
	}

	var prevEndUs float64
	for idx, line := range lines {
		var rec EngineStepRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatalf("Unmarshal ENGINE_STEP line %d: %v", idx, err)
		}
		if rec.Type != "ENGINE_STEP" {
			t.Errorf("line %d: Type = %q, want ENGINE_STEP", idx, rec.Type)
		}
		if rec.Step != idx {
			t.Errorf("line %d: Step = %d, want %d", idx, rec.Step, idx)
		}
		if rec.DurationUs <= 0 {
			t.Errorf("line %d: DurationUs = %v, want > 0", idx, rec.DurationUs)
		}
		if rec.StartUs+1e-9 < prevEndUs {
			t.Errorf("line %d: StartUs = %v < previous step end %v", idx, rec.StartUs, prevEndUs)
		}
		prevEndUs = rec.StartUs + rec.DurationUs
		if rec.OverlappedSavingsUs <= 0 {
			t.Errorf("line %d: OverlappedSavingsUs = %v, want > 0", idx, rec.OverlappedSavingsUs)
		}
	}
}

func TestTraceCLI(t *testing.T) {
	// 1. -format summary
	var sumOut, sumErr bytes.Buffer
	code := run([]string{
		"trace",
		"-preset", "small",
		"-steps", "4",
		"-spec-k", "4",
		"-ep", "4",
		"-arch", "sm_90a",
		"-device", "NVIDIA H200",
		"-format", "summary",
	}, &sumOut, &sumErr)
	if code != 0 {
		t.Fatalf("mk trace -format summary exited %d: %s", code, sumErr.String())
	}
	if !strings.Contains(sumOut.String(), "Dual-Stream Overlap") || !strings.Contains(sumOut.String(), "CUgraphExec Launches") {
		t.Fatalf("unexpected summary output:\n%s", sumOut.String())
	}

	// 2. -format chrome (with -out file)
	chromePath := filepath.Join(t.TempDir(), "trace.json")
	var chrOut, chrErr bytes.Buffer
	code = run([]string{
		"trace",
		"-preset", "small",
		"-steps", "4",
		"-spec-k", "4",
		"-ep", "4",
		"-arch", "sm_90a",
		"-device", "NVIDIA H200",
		"-format", "chrome",
		"-out", chromePath,
	}, &chrOut, &chrErr)
	if code != 0 {
		t.Fatalf("mk trace -format chrome exited %d: %s", code, chrErr.String())
	}

	// Also verify stdout emission for -format chrome without -out.
	code = run([]string{
		"trace",
		"-preset", "small",
		"-steps", "2",
		"-spec-k", "4",
		"-ep", "4",
		"-arch", "sm_90a",
		"-device", "NVIDIA H200",
		"-format", "chrome",
	}, &chrOut, &chrErr)
	if code != 0 {
		t.Fatalf("mk trace -format chrome (stdout) exited %d: %s", code, chrErr.String())
	}
	var parsedChrome TraceDocument
	if err := json.Unmarshal(chrOut.Bytes(), &parsedChrome); err != nil {
		t.Fatalf("unmarshal chrome stdout: %v", err)
	}
	if len(parsedChrome.TraceEvents) == 0 {
		t.Fatal("expected traceEvents in chrome stdout")
	}

	// 3. -format jsonl
	var jsonlOut, jsonlErr bytes.Buffer
	code = run([]string{
		"trace",
		"-preset", "small",
		"-steps", "4",
		"-spec-k", "4",
		"-ep", "4",
		"-arch", "sm_90a",
		"-device", "NVIDIA H200",
		"-format", "jsonl",
	}, &jsonlOut, &jsonlErr)
	if code != 0 {
		t.Fatalf("mk trace -format jsonl exited %d: %s", code, jsonlErr.String())
	}
	lines := strings.Split(strings.TrimSpace(jsonlOut.String()), "\n")
	if len(lines) != 4 {
		t.Fatalf("jsonl output lines = %d, want 4", len(lines))
	}
}
