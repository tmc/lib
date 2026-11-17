//go:build !tpu

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestRequestTraceRichnessAdmission(t *testing.T) {
	const parent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
	for _, tc := range []struct {
		name, header, state, tp, token string
		want                           bool
		reason                         string
	}{
		{"rich", "iket=sub;level=full;layers=0-2;steps=decode:2;perfetto=1;max_spans=123", "", parent, "secret", true, ""},
		{"vendor", "", "other=opaque,iket=level:kernel;steps:prefill;perfetto:0", parent, "secret", false, ""},
		{"vendor_without_parent", "", "iket=level:full", "", "secret", false, ""},
		{"gated", "iket;level=kernel", "", parent, "wrong", false, traceSuppressToken},
		{"invalid_steps", "iket;steps=decode:0", "", parent, "secret", false, traceSuppressInvalid},
		{"duplicate_vendor", "", "iket=kernel,iket=full", parent, "secret", false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			trc := newRequestTracer(requestTraceOptions{Enabled: true, Token: "secret", Dir: t.TempDir()}, true)
			h := traceHeaders(traceHeader, tc.header, "tracestate", tc.state, "traceparent", tc.tp, traceTokenHeader, tc.token)
			tr, reason := trc.admit(h, "request", true)
			if (tr != nil) != tc.want || reason != tc.reason {
				t.Fatalf("admit=%v,%s", tr != nil, reason)
			}
			if tr == nil {
				return
			}
			if tr.TraceID != "4bf92f3577b34da6a3ce929d0e0e4736" {
				t.Fatal("caller trace not adopted")
			}
			if tc.name == "rich" {
				if tr.opts.Level != "full" || tr.opts.StepPhase != "decode" || tr.opts.DecodeSteps != 2 || tr.opts.MaxSpans != 123 {
					t.Fatal(tr.opts)
				}
				if tr.selectStep("prefill") || !tr.selectStep("decode") || !tr.selectStep("decode") || tr.selectStep("decode") {
					t.Fatal("step filter failed")
				}
			}
			if tc.name == "vendor" && (tr.TraceState != tc.state || tr.opts.Perfetto || tr.opts.StepPhase != "prefill") {
				t.Fatal(tr.opts)
			}
			tr.finish()
			<-tr.done
		})
	}
}
func TestRequestTraceHostIntervalsAndTokens(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket;perfetto=0"), "req", true)
	base := time.Unix(100, 0)
	tr.httpTiming("POST", "/v1/chat/completions", base, base.Add(time.Millisecond), base.Add(2*time.Millisecond))
	tr.queuedAt = base.Add(2 * time.Millisecond)
	tr.admittedAt = base.Add(5 * time.Millisecond)
	tr.prefillAt = tr.admittedAt
	tr.token(42, base.Add(10*time.Millisecond), true)
	tr.token(43, base.Add(15*time.Millisecond), true)
	tr.finish()
	<-tr.done
	if tr.err != nil {
		t.Fatal(tr.err)
	}
	data, err := os.ReadFile(tr.path)
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaprof.ReadSpansJSONL(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) != 5 || len(spans[0].Events) != 2 {
		t.Fatalf("got %d spans", len(spans))
	}
	events := spans[0].Events
	if fmt.Sprint(events[0].Attrs["ttft_ms"]) != "10" || fmt.Sprint(events[1].Attrs["itl_ms"]) != "5" || fmt.Sprint(events[1].Attrs["token_id"]) != "43" {
		t.Fatal(events)
	}
	for _, s := range spans[1:] {
		if s.ParentID != tr.SpanID || s.Attrs["clock.calibration"] != "host_wall" {
			t.Fatalf("bad host interval %+v", s)
		}
	}
	if _, err = cudaprof.InspectExport(spans); err != nil {
		t.Fatal(err)
	}
}
func TestRequestTraceWholeRequestBudget(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket;max_spans=10;perfetto=0"), "req", true)
	for step := 0; step < 2; step++ {
		tr.joinStep(1)
		spans := []cudaprof.Span{{TraceID: tr.TraceID, SpanID: cudaprof.DeterministicSpanID(fmt.Sprint(step)), ParentID: tr.SpanID, Name: "llama_infer.step.decode", Start: 1, End: 2, Attrs: map[string]any{"span_kind": "step"}}}
		tr.endStep(spans, nil)
	}
	// Reserve eight host/root spans, so these two one-span steps fit exactly.
	tr.joinStep(1)
	tr.endStep([]cudaprof.Span{{Name: "llama_infer.step.decode"}}, nil)
	if len(tr.spans) != 2 || tr.suppressed["span_budget"] != 1 {
		t.Fatalf("budget lost: %d %v", len(tr.spans), tr.suppressed)
	}
	tr.finish()
	<-tr.done
	if tr.err != nil {
		t.Fatal(tr.err)
	}
	if tr.spans != nil || tr.fullSpans != nil || tr.tokenEvents != nil {
		t.Fatal("completed trace retained heavy buffers")
	}
}

// TestRequestTraceStepOverBudgetRefusedWhole gives a request with room for
// four step spans a step of three, a step of three that does not fit, and
// a step of one. The second step must be refused whole and counted, not cut
// to the one span that fits, and the third, which fits, kept.
func TestRequestTraceStepOverBudgetRefusedWhole(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket;max_spans=12"), "req", true) // eight reserved, four for steps
	for i, n := range []int{3, 3, 1} {
		tr.joinStep(int64(i))
		var spans []cudaprof.Span
		for j := range n {
			spans = append(spans, cudaprof.Span{Name: fmt.Sprintf("step%d.%d", i, j)})
		}
		tr.endStep(spans, nil)
	}
	var names []string
	for _, s := range tr.spans {
		names = append(names, s.Name)
	}
	if got, want := strings.Join(names, " "), "step0.0 step0.1 step0.2 step2.0"; got != want {
		t.Errorf("kept spans %q, want %q", got, want)
	}
	if n := tr.suppressed["span_budget"]; n != 1 {
		t.Errorf("span_budget suppressions = %d, want 1", n)
	}
}

func requestProfileFixture() []cudaprof.Span {
	tid := cudaprof.DeterministicTraceID("batch")
	span := func(id, parent, kind string, start, end uint64, attrs map[string]any) cudaprof.Span {
		if attrs == nil {
			attrs = map[string]any{}
		}
		attrs["span_kind"] = kind
		return cudaprof.Span{TraceID: tid, SpanID: cudaprof.DeterministicSpanID(id), ParentID: parent, Name: id, Start: start, End: end, Attrs: attrs}
	}
	step := span("step", "", "step", 100, 1000, nil)
	layer := span("layer", step.SpanID, "layer", 100, 1000, map[string]any{"layer.index": 0})
	kernel := span("kernel", layer.SpanID, "kernel", 100, 1000, map[string]any{"kernel.name": "ServeRMSNorm", "iket.rmsnorm.block_reduce.payload_p50": 0.5})
	warp := func(id string, index int, end uint64) cudaprof.Span {
		return span(id, kernel.SpanID, "iket_stage", 100, end, map[string]any{"stage_name": "rmsnorm", "warp_id": index, "block_id": 0, "cta_x": 0, "cta_y": 0, "cta_z": 0, "duration_ns": end - 100, "iket_depth": 0})
	}
	a, b := warp("fast", 0, 200), warp("slow", 1, 400)
	sub := span("sub", b.SpanID, "iket_stage", 150, 250, map[string]any{"stage_name": "rmsnorm.load_sum_sq", "warp_id": 1, "block_id": 0, "cta_x": 0, "cta_y": 0, "cta_z": 0, "duration_ns": 100, "iket_depth": 1})
	sub.Events = []cudaprof.Event{{Name: "payload", Time: 200, Attrs: map[string]any{"payload_type": 1, "payload_val": "42", "payload_value": 42.0}}}
	return []cudaprof.Span{step, layer, kernel, a, b, sub}
}
func TestRequestTraceGranularity(t *testing.T) {
	for _, tc := range []struct {
		level        string
		sub, payload bool
		count        int
	}{
		{"step", false, false, 1}, {"layer", false, false, 2}, {"kernel", false, false, 3},
		{"exemplar", false, false, 4}, {"exemplar", true, false, 5}, {"all_warps", false, false, 5}, {"full", true, true, 6},
	} {
		t.Run(tc.level+fmt.Sprint(tc.sub), func(t *testing.T) {
			in := requestProfileFixture()
			before, _ := json.Marshal(in)
			out, err := filterRequestTrace(in, IKETTraceOptions{Level: tc.level, SubStages: tc.sub, Payloads: tc.payload})
			if err != nil {
				t.Fatal(err)
			}
			if len(out) != tc.count {
				t.Fatalf("got %d spans want %d", len(out), tc.count)
			}
			if tc.level == "exemplar" {
				var kernel *cudaprof.Span
				stages := 0
				for i := range out {
					s := &out[i]
					if s.Attrs["span_kind"] == "kernel" {
						kernel = s
					}
					if s.Attrs["span_kind"] == "iket_stage" {
						stages++
						if s.Attrs["warp_id"] != 1 || s.Attrs["iket.exemplar"] != true {
							t.Fatal("wrong exemplar")
						}
					}
				}
				if kernel == nil || len(kernel.Events) == 0 || kernel.Attrs["iket.rmsnorm.p99_ns"] != uint64(300) || stages == 0 {
					t.Fatalf("missing distribution %+v", kernel)
				}
			}
			payloads := 0
			for _, s := range out {
				attrs := []map[string]any{s.Attrs}
				for _, ev := range s.Events {
					attrs = append(attrs, ev.Attrs)
				}
				for _, a := range attrs {
					for _, k := range []string{"payload_val", "payload_value", "iket.rmsnorm.block_reduce.payload_p50"} {
						if a[k] != nil {
							payloads++
						}
					}
				}
			}
			if !tc.payload && payloads != 0 {
				t.Fatalf("%d payload attributes leaked below full", payloads)
			}
			if tc.payload && payloads != 3 {
				t.Fatalf("full kept %d payload attributes, want 3", payloads)
			}
			after, _ := json.Marshal(in)
			if !bytes.Equal(before, after) {
				t.Fatal("profile filter changed raw Perfetto input")
			}
			if _, err = cudaprof.InspectExport(out); err != nil {
				t.Fatal(err)
			}
		})
	}
	in := requestProfileFixture()
	out, err := filterRequestTrace(in, IKETTraceOptions{Level: "full", HasLayerFilter: true, LayerStart: 1, LayerEnd: 2})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 {
		t.Fatal("excluded layer retained children")
	}
}

func TestRequestTraceSharedFileBudget(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir()}, true)
	h := traceHeaders(traceHeader, "iket;max_spans=1", "traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01")
	first, _ := tracer.admit(h, "first", true)
	first.finish()
	<-first.done
	if first.err != nil {
		t.Fatal(first.err)
	}
	second, _ := tracer.admit(h, "second", true)
	second.finish()
	<-second.done
	if second.err == nil || !strings.Contains(second.err.Error(), "shared trace span budget") {
		t.Fatalf("shared budget got %v", second.err)
	}
	data, err := os.ReadFile(first.path)
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaprof.ReadSpansJSONL(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) != 1 {
		t.Fatal("shared file exceeded budget")
	}
	if tracer.metrics().Suppressed["span_budget"] != 1 {
		t.Fatal("shared budget suppression lost")
	}
}

func TestRequestTraceHeaderReflectsLandedDefault(t *testing.T) {
	for _, header := range []string{"iket", "iket;level=exemplar", "iket=sub;level=kernel"} {
		opts, ok := parseRequestTraceOptions(header)
		if !ok {
			t.Fatal(header)
		}
		roundTrip, ok := parseRequestTraceOptions(opts.headerValue())
		if !ok || roundTrip.Level != opts.Level || roundTrip.SubStages != opts.SubStages {
			t.Fatalf("header %q changed options: %+v -> %+v", header, opts, roundTrip)
		}
	}
}
