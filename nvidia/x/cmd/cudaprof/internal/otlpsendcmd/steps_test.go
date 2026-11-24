package otlpsendcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

type stepJournalBuilder struct {
	buf        bytes.Buffer
	session    [16]byte
	process    uint64
	generation uint64
	sequence   uint64
}

func newStepJournalBuilder(process, generation uint64) *stepJournalBuilder {
	b := &stepJournalBuilder{process: process, generation: generation}
	b.session[0] = 0x42
	b.append(wire.KindBootstrap, map[string]any{"kind": "bootstrap"})
	b.append(wire.KindCapability, map[string]any{"kind": "capability"})
	return b
}

func (b *stepJournalBuilder) append(kind uint16, payload map[string]any) {
	data, err := json.Marshal(payload)
	if err != nil {
		panic(err)
	}
	b.sequence++
	rec := wire.Record{
		Kind:     kind,
		Identity: wire.Identity{Session: b.session, Process: b.process, Generation: b.generation},
		Sequence: b.sequence,
		Payload:  data,
	}
	if err := wire.Write(&b.buf, rec, wire.Limits{}); err != nil {
		panic(err)
	}
}

func (b *stepJournalBuilder) finalize() []byte {
	b.append(wire.KindFinalized, map[string]any{"kind": "finalized", "state": "collected"})
	return append([]byte(nil), b.buf.Bytes()...)
}

func writeCapturePprof(t *testing.T, path string, cap *cudaprof.Capture) {
	t.Helper()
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

func buildMultiProcessStepCapture(t *testing.T, path string) {
	t.Helper()
	const us = uint64(1_000)

	type rankSpec struct {
		pid   uint64
		cmd   string
		extra []uint64
	}
	specs := []rankSpec{
		{pid: 5100, cmd: "sglang::scheduler_TP0", extra: []uint64{0, 0, 0}},
		{pid: 5101, cmd: "sglang::scheduler_TP1", extra: []uint64{0, 150 * us, 300 * us}},
	}

	files := make(map[string][]byte)
	var gens []map[string]any
	for _, sp := range specs {
		b := newStepJournalBuilder(sp.pid, 1)
		corr := uint32(1)
		for step, ex := range sp.extra {
			start := uint64(10_000+step*5_000) * us
			gemmEnd := start + 500*us + ex
			commStart := gemmEnd + 50*us
			stepEnd := start + 2_000*us

			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "graph_trace", "valid": true,
				"start": start, "end": stepEnd, "device": 0, "graph_id": 1, "correlation": corr,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "gemm_bf16_tn", "start": start, "end": gemmEnd,
				"device": 0, "context": 1, "stream": 7, "graph_id": 1, "correlation": corr,
			})
			b.append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "start": commStart, "end": stepEnd,
				"device": 0, "context": 1, "stream": 7, "graph_id": 1, "correlation": corr,
			})
			corr++
		}
		files[fmt.Sprintf("worker-process-%d-1-capture.journal", sp.pid)] = b.finalize()
		gens = append(gens, map[string]any{
			"process":    sp.pid,
			"generation": 1,
			"role":       "child",
			"selected":   true,
			"command":    sp.cmd,
		})
	}

	status, err := json.Marshal(map[string]any{
		"status": map[string]any{
			"status":       "complete",
			"complete":     true,
			"journal_mode": "cdw1",
			"process_completeness": map[string]any{
				"generations": gens,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	files["capture-status.json"] = status
	files["kernel.cu"] = []byte("// synthetic\n")
	files["kernel.ptx"] = []byte("// synthetic\n")
	files["kernel.cubin"] = []byte("synthetic")
	files["kernel.sass"] = []byte("// synthetic\n")
	cap := &cudaprof.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "gpu_nanoseconds", Unit: "nanoseconds"}},
		},
		Code: cudaprof.CodeFiles{
			Source: "kernel.cu",
			PTX:    "kernel.ptx",
			CUBIN:  "kernel.cubin",
			SASS:   "kernel.sass",
		},
		Files: files,
	}
	writeCapturePprof(t, path, cap)
}

func TestOTLPSendMultiRankStepsHTTPAndJSONL(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key-multirank")
	dir := t.TempDir()
	capPath := filepath.Join(dir, "tp2.pprof")
	buildMultiProcessStepCapture(t, capPath)

	srv := otlp.NewSink(protobufOK)
	defer srv.Close()

	// 1. Send multi-rank steps directly over OTLP HTTP to local httptest.Server,
	// filtering to steps 1 and 2 via -window and naming ranks with -rank-pattern.
	jsonlOut := filepath.Join(dir, "steps.jsonl")
	var outBuf, errBuf bytes.Buffer
	err := run(
		context.Background(),
		[]string{
			"-steps",
			"-detail", "steps",
			"-align", "clock",
			"-rank-pattern", `TP\d+`,
			"-window", "14000000:25000000",
			"-out", jsonlOut,
			"-endpoint", srv.URL,
			"-service", "sr3-tp2",
			"-no-redact",
			capPath,
		},
		strings.NewReader(""),
		&outBuf,
		&errBuf,
	)
	if err != nil {
		t.Fatalf("run(-steps HTTP): %v (stderr=%s)", err, errBuf.String())
	}

	reqs := srv.Requests()
	if len(reqs) != 1 {
		t.Fatalf("got %d HTTP requests, want 1", len(reqs))
	}
	if len(reqs[0].Body) == 0 {
		t.Fatal("empty OTLP protobuf body")
	}

	var sum sendSummary
	if err := json.Unmarshal(outBuf.Bytes(), &sum); err != nil {
		t.Fatalf("unmarshal summary: %v", err)
	}
	// Window [14ms, 25ms] includes steps 1 (15..17ms) and 2 (20..22ms) -> 2 steps, 6 spans.
	if sum.Steps != 2 || sum.SpansSent != 6 || sum.SpansAccepted != 6 || sum.StatusCode != 200 {
		t.Fatalf("unexpected summary: %+v", sum)
	}

	// Inspect the JSONL spans written alongside the HTTP post.
	f, err := os.Open(jsonlOut)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaprof.ReadSpansJSONL(f)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	if len(spans) != 6 {
		t.Fatalf("len(spans) = %d, want 6", len(spans))
	}
	if spans[0].Name != "tp.step.1" || spans[1].Name != "tp.step.1.TP0" || spans[2].Name != "tp.step.1.TP1" {
		t.Errorf("step 1 names = (%q, %q, %q)", spans[0].Name, spans[1].Name, spans[2].Name)
	}
	if spans[0].Attrs["window"] != "14000000:25000000" {
		t.Errorf("step 1 window = %v, want 14000000:25000000", spans[0].Attrs["window"])
	}
	if spans[2].Attrs["straggler"] != true || spans[1].Attrs["straggler"] != false {
		t.Errorf("step 1 straggler flags = (TP0:%v, TP1:%v), want (false, true)", spans[1].Attrs["straggler"], spans[2].Attrs["straggler"])
	}
	if spans[3].Name != "tp.step.2" || spans[4].Name != "tp.step.2.TP0" || spans[5].Name != "tp.step.2.TP1" {
		t.Errorf("step 2 names = (%q, %q, %q)", spans[3].Name, spans[4].Name, spans[5].Name)
	}
}

func TestOTLPSendMultiRankStepsOutOnlyNoAPIKey(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "")
	t.Setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "")

	dir := t.TempDir()
	capPath := filepath.Join(dir, "tp2.pprof")
	buildMultiProcessStepCapture(t, capPath)

	jsonlOut := filepath.Join(dir, "local-steps.jsonl")
	var outBuf, errBuf bytes.Buffer
	err := run(
		context.Background(),
		[]string{
			"-steps",
			"-detail", "steps",
			"-align", "collective",
			"-out", jsonlOut,
			capPath,
		},
		strings.NewReader(""),
		&outBuf,
		&errBuf,
	)
	if err != nil {
		t.Fatalf("run(-steps -out): %v (stderr=%s)", err, errBuf.String())
	}

	var sum sendSummary
	if err := json.Unmarshal(outBuf.Bytes(), &sum); err != nil {
		t.Fatalf("unmarshal summary: %v", err)
	}
	// All 3 steps * (1 parent + 2 ranks) = 9 spans.
	if sum.Steps != 3 || sum.SpansSent != 9 || sum.Endpoint != jsonlOut {
		t.Fatalf("unexpected local summary: %+v", sum)
	}

	// Verify invalid flags fail cleanly.
	if err := run(context.Background(), []string{"-steps", "-stream", capPath}, strings.NewReader(""), &outBuf, &errBuf); err == nil {
		t.Error("expected error for -steps -stream")
	}
	if err := run(context.Background(), []string{"-steps", "-align", "bogus", capPath}, strings.NewReader(""), &outBuf, &errBuf); err == nil {
		t.Error("expected error for invalid -align")
	}
	if err := run(context.Background(), []string{"-steps", "-window", "1:2", "-out", jsonlOut, capPath}, strings.NewReader(""), &outBuf, &errBuf); err == nil {
		t.Error("expected error for empty -window")
	}
}

func buildSingleRankStepCapture(t *testing.T, path string, pid uint64, extra []uint64) {
	t.Helper()
	const us = uint64(1_000)

	b := newStepJournalBuilder(pid, 1)
	corr := uint32(1)
	for step, ex := range extra {
		start := uint64(10_000+step*5_000) * us
		gemmEnd := start + 500*us + ex
		commStart := gemmEnd + 50*us
		stepEnd := start + 2_000*us

		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "graph_trace", "valid": true,
			"start": start, "end": stepEnd, "device": 0, "graph_id": 1, "correlation": corr,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "gemm_bf16_tn", "start": start, "end": gemmEnd,
			"device": 0, "context": 1, "stream": 7, "graph_id": 1, "correlation": corr,
		})
		b.append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "start": commStart, "end": stepEnd,
			"device": 0, "context": 1, "stream": 7, "graph_id": 1, "correlation": corr,
		})
		corr++
	}
	status, err := json.Marshal(map[string]any{
		"status": map[string]any{
			"status":       "complete",
			"complete":     true,
			"journal_mode": "cdw1",
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	cap := &cudaprof.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "gpu_nanoseconds", Unit: "nanoseconds"}},
		},
		Code: cudaprof.CodeFiles{
			Source: "kernel.cu",
			PTX:    "kernel.ptx",
			CUBIN:  "kernel.cubin",
			SASS:   "kernel.sass",
		},
		Files: map[string][]byte{
			"capture.journal":     b.finalize(),
			"capture-status.json": status,
			"kernel.cu":           []byte("// synthetic\n"),
			"kernel.ptx":          []byte("// synthetic\n"),
			"kernel.cubin":        []byte("synthetic"),
			"kernel.sass":         []byte("// synthetic\n"),
		},
	}
	writeCapturePprof(t, path, cap)
}

func TestOTLPSendStepsJournalLimitsAndWindowFiltering(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "")
	t.Setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "")

	dir := t.TempDir()
	capPath := filepath.Join(dir, "tp2.pprof")
	buildMultiProcessStepCapture(t, capPath)
	jsonlOut := filepath.Join(dir, "out.jsonl")

	// 1. -journal-bytes too small must fail with decompressed byte limit error.
	var outBuf, errBuf bytes.Buffer
	err := run(context.Background(), []string{
		"-steps", "-align", "clock", "-journal-bytes", "128", "-out", jsonlOut, capPath,
	}, strings.NewReader(""), &outBuf, &errBuf)
	if err == nil || !strings.Contains(err.Error(), "bytes decompressed") {
		t.Fatalf("small -journal-bytes: err = %v, want decompressed byte limit error", err)
	}

	// 2. Raising -journal-bytes succeeds.
	outBuf.Reset()
	errBuf.Reset()
	if err := run(context.Background(), []string{
		"-steps", "-align", "clock", "-journal-bytes", "1048576", "-out", jsonlOut, capPath,
	}, strings.NewReader(""), &outBuf, &errBuf); err != nil {
		t.Fatalf("raised -journal-bytes: %v", err)
	}

	// 3. -journal-bytes=-1 (unlimited) succeeds.
	outBuf.Reset()
	errBuf.Reset()
	if err := run(context.Background(), []string{
		"-steps", "-align", "clock", "-journal-bytes", "-1", "-max-records", "-1", "-out", jsonlOut, capPath,
	}, strings.NewReader(""), &outBuf, &errBuf); err != nil {
		t.Fatalf("unlimited limits: %v", err)
	}

	// 4. -max-records too small must fail; raising it succeeds.
	outBuf.Reset()
	errBuf.Reset()
	err = run(context.Background(), []string{
		"-steps", "-align", "clock", "-max-records", "4", "-out", jsonlOut, capPath,
	}, strings.NewReader(""), &outBuf, &errBuf)
	if err == nil || !strings.Contains(err.Error(), "record count exceeds limit") {
		t.Fatalf("small -max-records: err = %v, want record limit error", err)
	}
	outBuf.Reset()
	errBuf.Reset()
	if err := run(context.Background(), []string{
		"-steps", "-align", "clock", "-max-records", "100", "-out", jsonlOut, capPath,
	}, strings.NewReader(""), &outBuf, &errBuf); err != nil {
		t.Fatalf("raised -max-records: %v", err)
	}

	// 5. Multi-file rank captures also enforce -journal-bytes and -max-records
	// through advise.AnalyzeRankSteps (not silently swallowed).
	r0 := filepath.Join(dir, "rank0.pprof")
	r1 := filepath.Join(dir, "rank1.pprof")
	buildSingleRankStepCapture(t, r0, 6100, []uint64{0, 0, 0})
	buildSingleRankStepCapture(t, r1, 6101, []uint64{0, 150_000, 300_000})

	err = run(context.Background(), []string{
		"-steps", "-align", "clock", "-journal-bytes", "128", "-out", jsonlOut, r0, r1,
	}, strings.NewReader(""), &outBuf, &errBuf)
	if err == nil || !strings.Contains(err.Error(), "bytes decompressed") {
		t.Fatalf("multi-file small -journal-bytes: err = %v, want decompressed byte limit error", err)
	}

	err = run(context.Background(), []string{
		"-steps", "-align", "clock", "-max-records", "4", "-out", jsonlOut, r0, r1,
	}, strings.NewReader(""), &outBuf, &errBuf)
	if err == nil || !strings.Contains(err.Error(), "record count exceeds limit") {
		t.Fatalf("multi-file small -max-records: err = %v, want record limit error", err)
	}

	// 6. Named window via -window-file filters early and emits only matching step.
	winFile := filepath.Join(dir, "windows.txt")
	if err := os.WriteFile(winFile, []byte("steady 19000000 23000000\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	outBuf.Reset()
	errBuf.Reset()
	if err := run(context.Background(), []string{
		"-steps", "-detail", "steps", "-align", "clock", "-window", "steady", "-window-file", winFile, "-journal-bytes", "1048576", "-max-records", "100", "-out", jsonlOut, r0, r1,
	}, strings.NewReader(""), &outBuf, &errBuf); err != nil {
		t.Fatalf("multi-file -window steady: %v", err)
	}
	var sum sendSummary
	if err := json.Unmarshal(outBuf.Bytes(), &sum); err != nil {
		t.Fatalf("unmarshal summary: %v", err)
	}
	// Window [19ms, 23ms] contains only step 2 (20..22ms) -> 1 step, 3 spans.
	if sum.Steps != 1 || sum.SpansSent != 3 {
		t.Fatalf("window steady summary = %+v, want Steps=1 SpansSent=3", sum)
	}
}

func TestOTLPSendSummaryModeWallClockFreshTracePlanAndBudget(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key-summary")
	dir := t.TempDir()
	capPath := filepath.Join(dir, "tp2.pprof")
	buildMultiProcessStepCapture(t, capPath)

	// 1. Default -detail summary: verify hierarchy, wall-clock rebase (> year 2020),
	// and fresh random trace IDs across 2 sends.
	srv := otlp.NewSink(protobufOK, protobufOK)
	defer srv.Close()

	jsonl1 := filepath.Join(dir, "summary1.jsonl")
	jsonl2 := filepath.Join(dir, "summary2.jsonl")
	var out1, err1, out2, err2 bytes.Buffer
	args1 := []string{
		"-steps", "-align", "clock", "-rank-pattern", `TP\d+`,
		"-out", jsonl1, "-endpoint", srv.URL, "-no-redact", capPath,
	}
	if err := run(context.Background(), args1, strings.NewReader(""), &out1, &err1); err != nil {
		t.Fatalf("summary send 1: %v (stderr=%s)", err, err1.String())
	}
	args2 := []string{
		"-steps", "-align", "clock", "-rank-pattern", `TP\d+`,
		"-out", jsonl2, "-endpoint", srv.URL, "-no-redact", capPath,
	}
	if err := run(context.Background(), args2, strings.NewReader(""), &out2, &err2); err != nil {
		t.Fatalf("summary send 2: %v (stderr=%s)", err, err2.String())
	}

	var sum1, sum2 sendSummary
	if err := json.Unmarshal(out1.Bytes(), &sum1); err != nil {
		t.Fatalf("unmarshal sum1: %v", err)
	}
	if err := json.Unmarshal(out2.Bytes(), &sum2); err != nil {
		t.Fatalf("unmarshal sum2: %v", err)
	}
	if len(sum1.TraceIDs) != 1 || len(sum2.TraceIDs) != 1 {
		t.Fatalf("expected 1 trace ID per send, got %v and %v", sum1.TraceIDs, sum2.TraceIDs)
	}
	if sum1.TraceIDs[0] == sum2.TraceIDs[0] {
		t.Fatalf("two default sends reused trace ID %q; want fresh trace IDs", sum1.TraceIDs[0])
	}

	f, err := os.Open(jsonl1)
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaprof.ReadSpansJSONL(f)
	f.Close()
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	// Summary mode for 3 steps x 2 ranks: 1 window + 1 phase.decode.0 + 2 rank spans = 4 spans (< 9 per-step spans).
	if len(spans) >= 9 {
		t.Fatalf("summary span count = %d, want < 9 (per-step count)", len(spans))
	}
	if spans[0].Name != "window.tp2" {
		t.Errorf("root span name = %q, want window.tp2", spans[0].Name)
	}
	for _, sp := range spans {
		if sp.Start < uint64(minWallClockNanos) || sp.End < uint64(minWallClockNanos) {
			t.Errorf("span %q [%d,%d] not rebased to wall clock (> year 2020)", sp.Name, sp.Start, sp.End)
		}
	}

	// 2. -monotonic keeps raw monotonic timestamps; -deterministic-trace-id is reproducible.
	jsonlMono := filepath.Join(dir, "mono.jsonl")
	var outM, errM bytes.Buffer
	if err := run(context.Background(), []string{
		"-steps", "-align", "clock", "-monotonic", "-deterministic-trace-id", "-out", jsonlMono, capPath,
	}, strings.NewReader(""), &outM, &errM); err != nil {
		t.Fatalf("-monotonic run: %v", err)
	}
	fm, err := os.Open(jsonlMono)
	if err != nil {
		t.Fatal(err)
	}
	monoSpans, err := cudaprof.ReadSpansJSONL(fm)
	fm.Close()
	if err != nil {
		t.Fatal(err)
	}
	if monoSpans[0].Start >= uint64(minWallClockNanos) {
		t.Errorf("-monotonic span Start = %d, expected raw monotonic < year 2020", monoSpans[0].Start)
	}

	// 3. -plan dry-run: no API key needed, no HTTP request sent, reports counts/bytes/bounds/trace_id.
	t.Setenv("HONEYCOMB_API_KEY", "")
	srvPlan := otlp.NewSink(protobufOK)
	defer srvPlan.Close()
	var outP, errP bytes.Buffer
	if err := run(context.Background(), []string{
		"-steps", "-align", "clock", "-plan", "-endpoint", srvPlan.URL, capPath,
	}, strings.NewReader(""), &outP, &errP); err != nil {
		t.Fatalf("-plan run: %v (stderr=%s)", err, errP.String())
	}
	if len(srvPlan.Requests()) != 0 {
		t.Fatalf("-plan sent %d HTTP requests, want 0", len(srvPlan.Requests()))
	}
	var plan sendPlan
	if err := json.Unmarshal(outP.Bytes(), &plan); err != nil {
		t.Fatalf("unmarshal plan: %v", err)
	}
	if plan.TotalSpans == 0 || plan.EstimatedPayloadBytes == 0 || len(plan.TraceIDs) != 1 || plan.WallStart == "" || plan.WallEnd == "" || !plan.WithinBudget {
		t.Fatalf("unexpected plan: %+v", plan)
	}
	if plan.SpansByKind["window"] != 1 || plan.SpansByKind["phase_burst"] != 1 || plan.SpansByKind["rank_phase"] != 2 {
		t.Fatalf("unexpected plan spans_by_kind: %+v", plan.SpansByKind)
	}

	// 4. Budget guard refuses to send when over -max-spans or -max-bytes, unless -force is set.
	t.Setenv("HONEYCOMB_API_KEY", "test-key-budget")
	srvBudget := otlp.NewSink(protobufOK)
	defer srvBudget.Close()
	var outB, errB bytes.Buffer
	err = run(context.Background(), []string{
		"-steps", "-detail", "steps", "-align", "clock", "-max-spans", "5", "-endpoint", srvBudget.URL, "-no-redact", capPath,
	}, strings.NewReader(""), &outB, &errB)
	if err == nil || !strings.Contains(err.Error(), "-detail summary") || !strings.Contains(err.Error(), "-force") {
		t.Fatalf("budget refusal err = %v, want actionable error mentioning -detail summary and -force", err)
	}
	if len(srvBudget.Requests()) != 0 {
		t.Fatalf("budget refusal still posted %d requests", len(srvBudget.Requests()))
	}

	// With -force, the same send succeeds.
	outB.Reset()
	errB.Reset()
	if err := run(context.Background(), []string{
		"-steps", "-detail", "steps", "-align", "clock", "-max-spans", "5", "-force", "-endpoint", srvBudget.URL, "-no-redact", capPath,
	}, strings.NewReader(""), &outB, &errB); err != nil {
		t.Fatalf("-force override failed: %v", err)
	}
	if len(srvBudget.Requests()) != 1 {
		t.Fatalf("-force posted %d requests, want 1", len(srvBudget.Requests()))
	}
}

func TestOTLPSendWallClockAnchorFromCaptureStatus(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "")
	dir := t.TempDir()
	basePath := filepath.Join(dir, "base.pprof")
	buildMultiProcessStepCapture(t, basePath)

	orig, err := cudaprof.Open(basePath)
	if err != nil {
		t.Fatal(err)
	}
	var env map[string]any
	if err := json.Unmarshal(orig.Files["capture-status.json"], &env); err != nil {
		t.Fatal(err)
	}
	// Anchor monotonic=10_000_000 (10ms) to exact Unix epoch 2025-01-01T00:00:00Z.
	const anchorUnix int64 = 1_735_689_600_000_000_000
	env["status"].(map[string]any)["wall_clock"] = map[string]any{
		"monotonic_nanos": 10_000_000,
		"unix_nanos":      anchorUnix,
	}
	updated, err := json.Marshal(env)
	if err != nil {
		t.Fatal(err)
	}
	files := make(map[string][]byte, len(orig.Files))
	for k, v := range orig.Files {
		files[k] = v
	}
	files["capture-status.json"] = updated
	capPath := filepath.Join(dir, "anchored.pprof")
	writeCapturePprof(t, capPath, &cudaprof.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "gpu_nanoseconds", Unit: "nanoseconds"}},
		},
		Code:  orig.Code,
		Files: files,
	})

	jsonlOut := filepath.Join(dir, "anchored.jsonl")
	var outBuf, errBuf bytes.Buffer
	if err := run(context.Background(), []string{
		"-steps", "-align", "clock", "-out", jsonlOut, capPath,
	}, strings.NewReader(""), &outBuf, &errBuf); err != nil {
		t.Fatalf("anchored run: %v", err)
	}
	f, err := os.Open(jsonlOut)
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaprof.ReadSpansJSONL(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	// Step 0 starts at monotonic 10_000_000 -> anchored Start must equal anchorUnix exactly.
	if spans[0].Start != uint64(anchorUnix) {
		t.Errorf("anchored root Start = %d, want %d", spans[0].Start, anchorUnix)
	}
}
