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
