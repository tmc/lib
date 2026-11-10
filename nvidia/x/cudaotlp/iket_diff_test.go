package cudaotlp

import (
	"bytes"
	"errors"
	"math"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

func readIKETDiffFixtures(t *testing.T) (a, b []Span) {
	t.Helper()
	a, err := ReadSpansFile("testdata/iketdiff/bf16.jsonl", 0)
	if err != nil {
		t.Fatal(err)
	}
	b, err = ReadSpansFile("testdata/iketdiff/fp8.jsonl", 0)
	if err != nil {
		t.Fatal(err)
	}
	return a, b
}

func TestDiffIKETSpans(t *testing.T) {
	a, b := readIKETDiffFixtures(t)
	spans, sum, err := DiffIKETSpans("bf16", a, "fp8", b)
	if err != nil {
		t.Fatal(err)
	}

	const (
		session = "llama_infer.session"
		step    = session + "/llama_infer.step.prefill"
		layer   = step + "/llama_infer.layer.00"
		norm    = layer + "/input_norm"
		stage   = norm + "/rmsnorm"
	)
	tests := []struct {
		path   string
		name   string
		level  string
		status string
		a, b   int64
		span   int64 // emitted span length, when not the compared duration
	}{
		// The session (100000 vs 80000 ns long) compares as its one step.
		{"llama_infer.diff.bf16_vs_fp8", "llama_infer.diff.bf16_vs_fp8", "root", "both", 50000, 30000, 80000},
		{session, "llama_infer.session", "session", "both", 50000, 30000, 80000},
		{step, "llama_infer.step.prefill", "step", "both", 50000, 30000, 0},
		{layer, "llama_infer.layer.00", "layer", "both", 40000, 25000, 0},
		{norm, "cuda.kernel.ServeRMSNormFP8", "kernel", "both", 1000, 900, 0},
		{stage, "rmsnorm", "stage", "both", 700, 850, 0},
		{stage + "/rmsnorm.load_sum_sq", "rmsnorm.load_sum_sq", "sub_stage", "both", 400, 450, 0},
		{stage + "/rmsnorm.scale_pack_store", "rmsnorm.scale_pack_store", "sub_stage", "b_only", 0, 400, 0},
		{stage + "/rmsnorm.scale_store", "rmsnorm.scale_store", "sub_stage", "a_only", 300, 0, 0},
		{layer + "/attn_quant_fp8", "cuda.kernel.ServeQuantRowsBF16ToFP8", "kernel", "b_only", 0, 1000, 0},
		{layer + "/qkv_gemm", "cuda.kernel.cublaslt.qkv_gemm", "kernel", "both", 38000, 23000, 0},
	}
	if len(spans) != len(tests) || len(sum.Nodes) != len(tests) {
		t.Fatalf("got %d spans, %d nodes, want %d", len(spans), len(sum.Nodes), len(tests))
	}
	byPath := make(map[string]Span)
	for i, s := range spans {
		byPath[s.Attrs["diff.path"].(string)] = s
		if p := sum.Nodes[i].Path; p != s.Attrs["diff.path"] {
			t.Errorf("node %d path %q, span path %q", i, p, s.Attrs["diff.path"])
		}
	}
	for i, tt := range tests {
		s, ok := byPath[tt.path]
		if !ok {
			t.Errorf("no span for %s", tt.path)
			continue
		}
		if spans[i].Attrs["diff.path"] != tt.path {
			t.Errorf("span %d is %s, want %s", i, spans[i].Attrs["diff.path"], tt.path)
		}
		dur := tt.b
		if tt.status == "a_only" {
			dur = tt.a
		}
		if tt.span != 0 {
			dur = tt.span
		}
		got := []any{s.Name, s.Attrs["cuda.hierarchy_level"], s.Attrs["diff.status"], s.Attrs["diff.a_dur_ns"], s.Attrs["diff.b_dur_ns"], s.Attrs["diff.delta_ns"], s.Attrs["diff.regression"], int64(s.End - s.Start), s.Attrs["diff.arm_a"], s.Attrs["diff.arm_b"]}
		want := []any{tt.name, tt.level, tt.status, tt.a, tt.b, tt.b - tt.a, tt.b > tt.a, dur, "bf16", "fp8"}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s: got %v, want %v", tt.path, got, want)
		}
		_, hasSpeedup := s.Attrs["diff.speedup_x"]
		if hasSpeedup != (tt.a > 0 && tt.b > 0) {
			t.Errorf("%s: diff.speedup_x present = %v", tt.path, hasSpeedup)
		}
		n := sum.Nodes[i]
		if n.Path != tt.path || n.Level != tt.level || n.Status != tt.status || n.ADurNs != tt.a || n.BDurNs != tt.b || n.DeltaNs != tt.b-tt.a {
			t.Errorf("summary node %+v, want %+v", n, tt)
		}
	}
	if sum.Matched != 7 || sum.AOnly != 1 || sum.BOnly != 2 {
		t.Errorf("matched/a_only/b_only = %d/%d/%d, want 7/1/2", sum.Matched, sum.AOnly, sum.BOnly)
	}

	attrs := []struct {
		path string
		key  string
		want any
	}{
		{step, "diff.speedup_x", 50000.0 / 30000.0},
		{step, "diff.delta_pct", -40.0},
		{step, "diff.a_warp_skew_ns", int64(300)},
		{step, "diff.b_warp_skew_ns", int64(100)},
		{step, "diff.skew_delta_ns", int64(-200)},
		{step, "diff.a_tflops", 2.0},
		{step, "diff.b_tflops", 3.0},
		{step, "diff.tflops_ratio", 1.5},
		{step, "phase", "prefill"},
		{session, "diff.a_gap_ns", int64(50000)},
		{session, "diff.b_gap_ns", int64(50000)},
		{"llama_infer.diff.bf16_vs_fp8", "diff.b_gap_ns", int64(50000)},
		{layer, "diff.tflops_ratio", 4.0 / 2.5},
		{norm, "diff.a_span_name", "cuda.kernel.ServeRMSNorm"},
		{norm, "diff.b_span_name", "cuda.kernel.ServeRMSNormFP8"},
		{norm, "kernel.op", "input_norm"},
		{norm, "diff.skew_delta_ns", int64(-200)},
		{layer + "/qkv_gemm", "diff.tflops_ratio", 3.3 / 2.0},
		{stage, "span_kind", SpanKindIKETStage},
		{stage, "diff.a_p99_ns", int64(700)},
		{stage, "diff.a_max_ns", int64(1000)},
		{stage, "diff.b_max_ns", int64(900)},
		{stage, "diff.max_delta_ns", int64(-100)},
		{stage, "diff.a_warp_skew_ns", int64(300)},
		{stage, "diff.b_warp_skew_ns", int64(100)},
		{stage, "diff.a_warps", 2},
		{stage, "diff.b_warps", 3},
		{stage, "diff.b_p99_ns", int64(850)},
		{stage, "diff.a_straggler_warp_id", int64(1)},
		{stage, "diff.a_straggler_sm_id", int64(1)},
		{stage, "diff.b_straggler_sm_id", int64(2)},
		{stage, "diff.delta_pct", 150.0 / 7},
		{stage + "/rmsnorm.load_sum_sq", "diff.speedup_x", 400.0 / 450},
		{stage + "/rmsnorm.load_sum_sq", "parent_stage", "rmsnorm"},
		{"llama_infer.diff.bf16_vs_fp8", "span_kind", SpanKindIKETDiff},
	}
	for _, tt := range attrs {
		got := byPath[tt.path].Attrs[tt.key]
		if f, ok := tt.want.(float64); ok {
			g, _ := got.(float64)
			if math.Abs(g-f) > 1e-9 {
				t.Errorf("%s %s = %v, want %v", tt.path, tt.key, got, f)
			}
			continue
		}
		if !reflect.DeepEqual(got, tt.want) {
			t.Errorf("%s %s = %#v, want %#v", tt.path, tt.key, got, tt.want)
		}
	}
	for _, key := range []string{"diff.b_p99_ns", "diff.max_delta_ns", "diff.speedup_x", "diff.b_span_name"} {
		if v, ok := byPath[stage+"/rmsnorm.scale_store"].Attrs[key]; ok {
			t.Errorf("a_only node has %s = %v", key, v)
		}
	}

	// The emitted trace keeps arm B's timeline. The a_only sub-stage sits at
	// its arm A offset (400 ns) within the stage that arm B starts at 5000.
	for _, tt := range []struct {
		path       string
		start, end uint64
	}{
		{"llama_infer.diff.bf16_vs_fp8", 5000, 85000},
		{norm, 5000, 5900},
		{stage, 5000, 5850},
		{stage + "/rmsnorm.scale_pack_store", 5400, 5800},
		{stage + "/rmsnorm.scale_store", 5400, 5700},
		{layer + "/qkv_gemm", 6900, 29900},
	} {
		if s := byPath[tt.path]; s.Start != tt.start || s.End != tt.end {
			t.Errorf("%s at [%d, %d], want [%d, %d]", tt.path, s.Start, s.End, tt.start, tt.end)
		}
	}

	ids := make(map[string]bool)
	for _, s := range spans {
		if s.TraceID != sum.TraceID {
			t.Errorf("%s trace %s, want %s", s.Name, s.TraceID, sum.TraceID)
		}
		ids[s.SpanID] = true
	}
	for _, s := range spans[1:] {
		if !ids[s.ParentID] {
			t.Errorf("%s parent %s not emitted", s.Name, s.ParentID)
		}
	}
	if spans[0].ParentID != "" {
		t.Errorf("root has parent %s", spans[0].ParentID)
	}
	if _, err := InspectExport(spans); err != nil {
		t.Errorf("InspectExport: %v", err)
	}
	var buf bytes.Buffer
	if err := WriteSpansJSONL(&buf, spans); err != nil {
		t.Fatal(err)
	}

	again, _, err := DiffIKETSpans("bf16", a, "fp8", b)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(spans, again) {
		t.Error("DiffIKETSpans is not deterministic")
	}
}

// TestDiffIKETSpansOrdinals checks that repeated sibling names align by
// occurrence rather than collapsing into one node.
func TestDiffIKETSpansOrdinals(t *testing.T) {
	arm := func(tid string, durs ...uint64) []Span {
		spans := []Span{{TraceID: tid, SpanID: "0000000000000001", Name: "llama_infer.layer.00", Start: 0, End: 100, Attrs: map[string]any{"span_kind": SpanKindLayer}}}
		var at uint64
		for i, d := range durs {
			spans = append(spans, Span{TraceID: tid, SpanID: "00000000000000" + string(rune('a'+i)) + "0", ParentID: "0000000000000001", Name: "cuda.kernel.ServeRMSNorm", Start: at, End: at + d, Attrs: map[string]any{"span_kind": SpanKindKernel, "kernel.op": "rmsnorm"}})
			at += d
		}
		return spans
	}
	_, sum, err := DiffIKETSpans("a", arm("0000000000000000000000000000000a", 10, 20), "b", arm("0000000000000000000000000000000b", 5, 40, 7))
	if err != nil {
		t.Fatal(err)
	}
	var got []IKETDiffNode
	for _, n := range sum.Nodes[2:] {
		n.SpeedupX = 0
		got = append(got, n)
	}
	want := []IKETDiffNode{
		{Path: "llama_infer.layer.00/rmsnorm", Level: "kernel", Status: "both", ADurNs: 10, BDurNs: 5, DeltaNs: -5},
		{Path: "llama_infer.layer.00/rmsnorm#1", Level: "kernel", Status: "both", ADurNs: 20, BDurNs: 40, DeltaNs: 20},
		{Path: "llama_infer.layer.00/rmsnorm#2", Level: "kernel", Status: "b_only", BDurNs: 7, DeltaNs: 7},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("nodes:\n got %+v\nwant %+v", got, want)
	}
}

func TestDiffIKETSpansErrors(t *testing.T) {
	a, b := readIKETDiffFixtures(t)
	dup := append([]Span(nil), b...)
	dup[3].SpanID = dup[2].SpanID
	cycle := append([]Span(nil), b...)
	cycle[0].ParentID = cycle[2].SpanID
	inverted := append([]Span(nil), b...)
	inverted[4].Start, inverted[4].End = inverted[4].End, inverted[4].Start
	tests := []struct {
		name       string
		armA, armB string
		a, b       []Span
		is         error
	}{
		{"empty name", "", "fp8", a, b, nil},
		{"same names", "x", "x", a, b, nil},
		{"empty arm", "bf16", "fp8", a, nil, ErrEmptyOTLPBatch},
		{"duplicate span id", "bf16", "fp8", a, dup, nil},
		{"parent cycle", "bf16", "fp8", a, cycle, nil},
		{"inverted span", "bf16", "fp8", a, inverted, ErrInvertedStageSpan},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := DiffIKETSpans(tt.armA, tt.a, tt.armB, tt.b)
			if err == nil {
				t.Fatal("DiffIKETSpans succeeded")
			}
			if tt.is != nil && !errors.Is(err, tt.is) {
				t.Errorf("err = %v, want %v", err, tt.is)
			}
		})
	}
}

// TestDiffIKETSpansSessionGap checks that a session compares as the sum of
// its steps, so the host time between steps (which differs between arms)
// moves neither the session nor the root, and is reported as the gap.
func TestDiffIKETSpansSessionGap(t *testing.T) {
	// arm builds a session holding the given steps. Each step starts gap ns
	// after the previous one ends (or after the session starts); the
	// session ends tail ns after the last step.
	type step struct {
		kind     string
		gap, dur uint64
	}
	arm := func(tid string, tail uint64, steps ...step) []Span {
		const sessionID = "0000000000000001"
		spans := []Span{{TraceID: tid, SpanID: sessionID, Name: "llama_infer.session", Attrs: map[string]any{"span_kind": SpanKindCapture}}}
		at := uint64(1000)
		spans[0].Start = at
		for i, s := range steps {
			at += s.gap
			name := "llama_infer.step.decode"
			if s.kind == SpanKindPrefill {
				name = "llama_infer.step.prefill"
			}
			spans = append(spans, Span{TraceID: tid, SpanID: "00000000000000" + string(rune('a'+i)) + "0", ParentID: sessionID, Name: name, Start: at, End: at + s.dur, Attrs: map[string]any{"span_kind": s.kind}})
			at += s.dur
		}
		spans[0].End = at + tail
		return spans
	}
	const (
		ta = "0000000000000000000000000000000a"
		tb = "0000000000000000000000000000000b"
	)
	tests := []struct {
		name       string
		a, b       []Span
		aDur, bDur int64 // session and root
		aGap, bGap int64
		bSpan      int64 // emitted session span length
	}{
		{
			// Steps 30 -> 18 us (1.67x) with gaps 60 -> 70 us: the
			// session spans read 90 -> 88 us (1.02x).
			name:  "unequal gaps",
			a:     arm(ta, 0, step{SpanKindPrefill, 0, 20000}, step{SpanKindStep, 60000, 10000}),
			b:     arm(tb, 0, step{SpanKindPrefill, 0, 12000}, step{SpanKindStep, 70000, 6000}),
			aDur:  30000,
			bDur:  18000,
			aGap:  60000,
			bGap:  70000,
			bSpan: 88000,
		},
		{
			name:  "leading and trailing gaps",
			a:     arm(ta, 500, step{SpanKindPrefill, 100, 20000}, step{SpanKindStep, 1000, 10000}),
			b:     arm(tb, 4000, step{SpanKindPrefill, 3000, 12000}, step{SpanKindStep, 2000, 6000}),
			aDur:  30000,
			bDur:  18000,
			aGap:  1600,
			bGap:  9000,
			bSpan: 27000,
		},
		{
			// A session shorter than its steps' sum clamps its gap at zero.
			name: "overlapping steps",
			a:    arm(ta, 0, step{SpanKindPrefill, 0, 20000}, step{SpanKindStep, 0, 10000}),
			b: func() []Span {
				s := arm(tb, 0, step{SpanKindPrefill, 0, 12000}, step{SpanKindStep, 0, 6000})
				s[2].Start -= 3000
				s[2].End -= 3000
				s[0].End -= 3000
				return s
			}(),
			aDur:  30000,
			bDur:  18000,
			aGap:  0,
			bGap:  0,
			bSpan: 15000,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			spans, sum, err := DiffIKETSpans("bf16", tt.a, "fp8", tt.b)
			if err != nil {
				t.Fatal(err)
			}
			if len(sum.Nodes) != 4 {
				t.Fatalf("got %d nodes, want 4", len(sum.Nodes))
			}
			for i, n := range sum.Nodes[:2] {
				got := []any{n.Level, n.ADurNs, n.BDurNs, n.DeltaNs, n.AGapNs, n.BGapNs}
				want := []any{[]string{"root", "session"}[i], tt.aDur, tt.bDur, tt.bDur - tt.aDur, tt.aGap, tt.bGap}
				if !reflect.DeepEqual(got, want) {
					t.Errorf("%s: level, a, b, delta, a gap, b gap = %v, want %v", n.Path, got, want)
				}
				if want := float64(tt.aDur) / float64(tt.bDur); math.Abs(n.SpeedupX-want) > 1e-9 {
					t.Errorf("%s: speedup %v, want step-sum ratio %v", n.Path, n.SpeedupX, want)
				}
				s := spans[i]
				if s.Attrs["diff.a_dur_ns"] != tt.aDur || s.Attrs["diff.b_dur_ns"] != tt.bDur || s.Attrs["diff.regression"] != (tt.bDur > tt.aDur) {
					t.Errorf("%s: span attrs a=%v b=%v regression=%v", n.Path, s.Attrs["diff.a_dur_ns"], s.Attrs["diff.b_dur_ns"], s.Attrs["diff.regression"])
				}
				if s.Attrs["diff.a_gap_ns"] != tt.aGap || s.Attrs["diff.b_gap_ns"] != tt.bGap {
					t.Errorf("%s: span gap attrs a=%v b=%v, want %d, %d", n.Path, s.Attrs["diff.a_gap_ns"], s.Attrs["diff.b_gap_ns"], tt.aGap, tt.bGap)
				}
				if got := int64(s.End - s.Start); got != tt.bSpan {
					t.Errorf("%s: span length %d, want arm B's %d", n.Path, got, tt.bSpan)
				}
			}
			for i, n := range sum.Nodes[2:] {
				if n.Level != "step" || n.AGapNs != 0 || n.BGapNs != 0 {
					t.Errorf("step node %+v", n)
				}
				for _, k := range []string{"diff.a_gap_ns", "diff.b_gap_ns"} {
					if v, ok := spans[2+i].Attrs[k]; ok {
						t.Errorf("%s has %s = %v", n.Path, k, v)
					}
				}
			}
			if _, err := InspectExport(spans); err != nil {
				t.Errorf("InspectExport: %v", err)
			}
		})
	}
}

// TestIKETDiffTraceID checks that the trace ID changes with the schema
// version and every comparison option, and only with them for fixed inputs.
func TestIKETDiffTraceID(t *testing.T) {
	a, b := readIKETDiffFixtures(t)
	o := defaultIKETDiffOptions
	base := iketDiffTraceID(spanschema.Version, o, "bf16", a, "fp8", b)
	if _, sum, err := DiffIKETSpans("bf16", a, "fp8", b); err != nil {
		t.Fatal(err)
	} else if sum.TraceID != base {
		t.Errorf("DiffIKETSpans trace %s, want %s from the schema version and default options", sum.TraceID, base)
	}
	tests := []struct {
		name    string
		version string
		opts    iketDiffOptions
		same    bool
	}{
		{"identical", spanschema.Version, o, true},
		{"other version", spanschema.Version + ".1", o, false},
		{"stage percentile", spanschema.Version, iketDiffOptions{stagePercentile: 99, stepSum: o.stepSum}, false},
		{"no step sum", spanschema.Version, iketDiffOptions{stagePercentile: o.stagePercentile, stepSum: !o.stepSum}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := iketDiffTraceID(tt.version, tt.opts, "bf16", a, "fp8", b)
			if (got == base) != tt.same {
				t.Errorf("trace %s, base %s: same = %v, want %v", got, base, got == base, tt.same)
			}
		})
	}
}
