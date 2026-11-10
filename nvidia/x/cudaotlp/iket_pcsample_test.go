package cudaotlp

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

var testPCSampleSymbols = map[string]uint32{
	"K_IKET_NORM":        2,
	"K_IKET_NORM_LOAD":   11,
	"K_IKET_NORM_REDUCE": 12,
	"K_IKET_ATTN":        4,
	"K_IKET_ATTN_LOOP":   17,
	"K_IKET_ATTN_MERGE":  18,
}

var testPCSampleStageNames = map[uint32]string{
	2:  "norm",
	11: "norm.load",
	12: "norm.reduce",
	13: "norm.scale",
	4:  "attn",
	17: "attn.loop",
	18: "attn.merge",
}

func readPCSampleFixture(t *testing.T) []byte {
	t.Helper()
	src, err := os.ReadFile(filepath.Join("testdata", "iketpcsample", "kernels.cu"))
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func TestParseIKETSourceStageLineRanges(t *testing.T) {
	got, err := ParseIKETSourceStageLineRanges(readPCSampleFixture(t), testPCSampleSymbols)
	if err != nil {
		t.Fatal(err)
	}
	// Line 20 holds code before its sub-stage begins, so it is the stage's
	// and no sub-stage's. Lines after #line 40 are numbered from 40. The
	// end markers before attention's early return do not end its regions.
	want := []StageLineRange{
		{Function: "Norm", StageID: 2, Depth: 0, StartLine: 20, EndLine: 25},
		{Function: "Norm", StageID: 11, Depth: 1, StartLine: 21, EndLine: 22},
		{Function: "Norm", StageID: 12, Depth: 1, StartLine: 24, EndLine: 24},
		{Function: "attention", StageID: 4, Depth: 0, StartLine: 43, EndLine: 51},
		{Function: "attention", StageID: 17, Depth: 1, StartLine: 43, EndLine: 45},
		{Function: "attention", StageID: 18, Depth: 1, StartLine: 47, EndLine: 51},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("ranges:\n got %+v\nwant %+v", got, want)
	}
}

func TestParseIKETSourceStageLineRangesErrors(t *testing.T) {
	tests := []struct {
		name, src, want string
	}{
		{
			name: "line directive reuses numbers",
			src:  "__device__ void h() {\n  int a = 1;\n}\n#line 1\nvoid f() { X_IKET_BEGIN(1)\n  int b = 2; X_IKET_END()\n}\n",
			want: "#line directive made it ambiguous",
		},
		{
			name: "line directive names a file",
			src:  "#line 10 \"other.cu\"\nvoid f() {}\n",
			want: "naming a file",
		},
		{
			name: "unknown symbol",
			src:  "void f() { X_IKET_BEGIN(NOPE)\n  int a; X_IKET_END()\n}\n",
			want: `unknown stage symbol "NOPE"`,
		},
		{
			name: "nested stage",
			src:  "void f() { X_IKET_BEGIN(1) X_IKET_BEGIN(2)\n  int a; X_IKET_END() X_IKET_END()\n}\n",
			want: "inside stage 1",
		},
		{
			name: "end without begin",
			src:  "void f() {\n  int a; X_IKET_END()\n}\n",
			want: "without a begin",
		},
		{
			name: "sub-stage outside stage",
			src:  "void f() { X_IKET_SUB_BEGIN(1)\n  int a; X_IKET_SUB_END()\n}\n",
			want: "sub-stage outside a stage",
		},
		{
			name: "stage ends inside sub-stage",
			src:  "void f() { X_IKET_BEGIN(1) X_IKET_SUB_BEGIN(2)\n  int a; X_IKET_END()\n}\n",
			want: "ends inside sub-stage 2",
		},
		{
			name: "stage left open",
			src:  "void f() { if (1) { X_IKET_BEGIN(1)\n  int a; }\n}\n",
			want: "left open",
		},
		{
			name: "no line of its own",
			src:  "void f() {\n  int a; X_IKET_BEGIN(1) a++; X_IKET_END() a--;\n}\n",
			want: "no line of its own",
		},
		{
			name: "marker with expression",
			src:  "void f() { X_IKET_BEGIN((1))\n  int a; X_IKET_END()\n}\n",
			want: "not a call with a plain argument",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ParseIKETSourceStageLineRanges([]byte(tt.src), nil)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want it to contain %q", err, tt.want)
			}
		})
	}
}

func TestParseIKETSourceStageLineRangesLiteral(t *testing.T) {
	src := "void f() { X_IKET_BEGIN(7u)\n  int a;\n  X_IKET_END()\n}\n"
	got, err := ParseIKETSourceStageLineRanges([]byte(src), nil)
	if err != nil {
		t.Fatal(err)
	}
	want := []StageLineRange{{Function: "f", StageID: 7, Depth: 0, StartLine: 2, EndLine: 2}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %+v, want %+v", got, want)
	}
}

// testPCSamples are samples shaped as cudalineinfo resolves them for the
// fixture: two kernels of kernels.cu and one library kernel.
func testPCSamples() []PCSampleLine {
	return []PCSampleLine{
		// norm.load, with a _not_issued companion that must not count.
		{Function: "Norm", File: "/build/kernels.cu", Line: 22, Samples: 10, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_long_scoreboard":            6,
			"smsp__pcsamp_warps_issue_stalled_selected":                   4,
			"smsp__pcsamp_warps_issue_stalled_long_scoreboard_not_issued": 3,
		}},
		// block_sum inlined into norm.reduce: charged to its call site.
		{Function: "Norm", File: "kernels.cu", Line: 16, InlinedAt: []SourceLine{{"kernels.cu", 24}}, Samples: 5, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_barrier": 5,
		}},
		// The stage's own line before its first sub-stage.
		{Function: "Norm", File: "kernels.cu", Line: 20, Samples: 2, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_math_pipe_throttle": 2,
		}},
		// A header the map does not cover: the kernel's, no stage's.
		{Function: "Norm", File: "cuda_fp16.hpp", Line: 100, Samples: 1, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_no_instructions": 1,
		}},
		// attention<4> inlined into Attention4.
		{Function: "Attention4", File: "kernels.cu", Line: 44, InlinedAt: []SourceLine{{"kernels.cu", 56}}, Samples: 8, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_long_scoreboard": 8,
		}},
		{Function: "Attention4", File: "kernels.cu", Line: 48, InlinedAt: []SourceLine{{"kernels.cu", 56}}, Samples: 2, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_barrier": 2,
		}},
		{Function: "cublasLt_gemm", Samples: 7, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_math_pipe_throttle": 7,
		}},
	}
}

func testPCSampleSpans() []Span {
	stage := func(id, kernel, name string, depth int) Span {
		return Span{SpanID: id, Name: name, Attrs: map[string]any{
			"span_kind": SpanKindIKETStage, "kernel_name": kernel, "stage_name": name, "iket_depth": depth,
		}}
	}
	return []Span{
		{SpanID: "k1", Name: "cuda.kernel.Norm", Attrs: map[string]any{"span_kind": SpanKindKernel, "kernel.name": "Norm"}},
		stage("s1", "Norm", "norm", 0),
		stage("s2", "Norm", "norm", 0),
		stage("s3", "Norm", "norm.load", 1),
		stage("s4", "Norm", "norm.reduce", 1),
		stage("s5", "Norm", "norm.scale", 1),
		stage("s6", "Norm", "iket_prologue", 0),
		{SpanID: "k2", Name: "cuda.kernel.Attention4", Attrs: map[string]any{"span_kind": SpanKindKernel, "kernel_name": "Attention4"}},
		stage("s7", "Attention4", "attn", 0),
		stage("s8", "Attention4", "attn.loop", 1),
		stage("s9", "Attention4", "attn.merge", 1),
		{SpanID: "k3", Name: "cuda.kernel.Embed", Attrs: map[string]any{"span_kind": SpanKindKernel, "kernel.name": "Embed"}},
	}
}

func TestAttachIKETPCSamples(t *testing.T) {
	ranges, err := ParseIKETSourceStageLineRanges(readPCSampleFixture(t), testPCSampleSymbols)
	if err != nil {
		t.Fatal(err)
	}
	spans := testPCSampleSpans()
	m := IKETSourceMap{File: "kernels.cu", Ranges: ranges, StageNames: testPCSampleStageNames}
	report, err := AttachIKETPCSamples(spans, m, testPCSamples())
	if err != nil {
		t.Fatal(err)
	}
	if want := (PCSampleReport{Samples: 35, Unmatched: 7, Spans: 10}); report != want {
		t.Fatalf("report = %+v, want %+v", report, want)
	}
	pct := func(n, total float64) float64 { return 100 * n / total }
	norm := map[string]any{
		"pcsamp.total_samples":                int64(17),
		"pcsamp.unstaged_samples":             int64(2),
		"pcsamp.top_source_line":              int64(22),
		"pcsamp.top_stall_reason":             "long_scoreboard",
		"pcsamp.top_stall_pct":                pct(6, 17),
		"pcsamp.stall_long_scoreboard_pct":    pct(6, 17),
		"pcsamp.stall_selected_pct":           pct(4, 17),
		"pcsamp.stall_barrier_pct":            pct(5, 17),
		"pcsamp.stall_math_pipe_throttle_pct": pct(2, 17),
		"pcsamp.stall_mio_throttle_pct":       0.0,
	}
	want := map[string]map[string]any{
		"k1": {
			"pcsamp.total_samples":                int64(18),
			"pcsamp.unstaged_samples":             int64(1),
			"pcsamp.top_source_line":              int64(22),
			"pcsamp.top_stall_reason":             "long_scoreboard",
			"pcsamp.top_stall_pct":                pct(6, 18),
			"pcsamp.stall_long_scoreboard_pct":    pct(6, 18),
			"pcsamp.stall_selected_pct":           pct(4, 18),
			"pcsamp.stall_barrier_pct":            pct(5, 18),
			"pcsamp.stall_math_pipe_throttle_pct": pct(2, 18),
			"pcsamp.stall_mio_throttle_pct":       0.0,
			"pcsamp.stall_no_instructions_pct":    pct(1, 18),
		},
		"s1": norm,
		"s2": norm,
		"s3": {
			"pcsamp.total_samples":                int64(10),
			"pcsamp.top_source_line":              int64(22),
			"pcsamp.top_stall_reason":             "long_scoreboard",
			"pcsamp.top_stall_pct":                60.0,
			"pcsamp.stall_long_scoreboard_pct":    60.0,
			"pcsamp.stall_selected_pct":           40.0,
			"pcsamp.stall_barrier_pct":            0.0,
			"pcsamp.stall_math_pipe_throttle_pct": 0.0,
			"pcsamp.stall_mio_throttle_pct":       0.0,
		},
		"s4": {
			"pcsamp.total_samples":                int64(5),
			"pcsamp.top_source_line":              int64(24),
			"pcsamp.top_stall_reason":             "barrier",
			"pcsamp.top_stall_pct":                100.0,
			"pcsamp.stall_long_scoreboard_pct":    0.0,
			"pcsamp.stall_barrier_pct":            100.0,
			"pcsamp.stall_math_pipe_throttle_pct": 0.0,
			"pcsamp.stall_mio_throttle_pct":       0.0,
		},
		"s5": {"pcsamp.total_samples": int64(0)},
		"s6": {},
		"k2": {
			"pcsamp.total_samples":                int64(10),
			"pcsamp.unstaged_samples":             int64(0),
			"pcsamp.top_source_line":              int64(44),
			"pcsamp.top_stall_reason":             "long_scoreboard",
			"pcsamp.top_stall_pct":                80.0,
			"pcsamp.stall_long_scoreboard_pct":    80.0,
			"pcsamp.stall_barrier_pct":            20.0,
			"pcsamp.stall_math_pipe_throttle_pct": 0.0,
			"pcsamp.stall_mio_throttle_pct":       0.0,
		},
		"s7": {
			"pcsamp.total_samples":                int64(10),
			"pcsamp.unstaged_samples":             int64(0),
			"pcsamp.top_source_line":              int64(44),
			"pcsamp.top_stall_reason":             "long_scoreboard",
			"pcsamp.top_stall_pct":                80.0,
			"pcsamp.stall_long_scoreboard_pct":    80.0,
			"pcsamp.stall_barrier_pct":            20.0,
			"pcsamp.stall_math_pipe_throttle_pct": 0.0,
			"pcsamp.stall_mio_throttle_pct":       0.0,
		},
		"s8": {
			"pcsamp.total_samples":                int64(8),
			"pcsamp.top_source_line":              int64(44),
			"pcsamp.top_stall_reason":             "long_scoreboard",
			"pcsamp.top_stall_pct":                100.0,
			"pcsamp.stall_long_scoreboard_pct":    100.0,
			"pcsamp.stall_barrier_pct":            0.0,
			"pcsamp.stall_math_pipe_throttle_pct": 0.0,
			"pcsamp.stall_mio_throttle_pct":       0.0,
		},
		"s9": {
			"pcsamp.total_samples":                int64(2),
			"pcsamp.top_source_line":              int64(48),
			"pcsamp.top_stall_reason":             "barrier",
			"pcsamp.top_stall_pct":                100.0,
			"pcsamp.stall_long_scoreboard_pct":    0.0,
			"pcsamp.stall_barrier_pct":            100.0,
			"pcsamp.stall_math_pipe_throttle_pct": 0.0,
			"pcsamp.stall_mio_throttle_pct":       0.0,
		},
		"k3": {},
	}
	for _, sp := range spans {
		got := pcSampleAttrs(sp.Attrs)
		if w := want[sp.SpanID]; !maps.Equal(got, w) {
			t.Errorf("span %s (%s):\n got %v\nwant %v", sp.SpanID, sp.Name, got, w)
		}
	}
}

// The shares of every span describe one population: a stage's samples are
// the sum of its sub-stages' and its unstaged samples, and a kernel's are the
// sum of its stages' and its unstaged samples.
func TestAttachIKETPCSamplesPartition(t *testing.T) {
	ranges, err := ParseIKETSourceStageLineRanges(readPCSampleFixture(t), testPCSampleSymbols)
	if err != nil {
		t.Fatal(err)
	}
	spans := testPCSampleSpans()
	m := IKETSourceMap{File: "kernels.cu", Ranges: ranges, StageNames: testPCSampleStageNames}
	if _, err := AttachIKETPCSamples(spans, m, testPCSamples()); err != nil {
		t.Fatal(err)
	}
	total := func(id string) int64 {
		for _, sp := range spans {
			if sp.SpanID == id {
				n, _ := sp.Attrs["pcsamp.total_samples"].(int64)
				return n
			}
		}
		t.Fatalf("no span %s", id)
		return 0
	}
	unstaged := func(id string) int64 {
		for _, sp := range spans {
			if sp.SpanID == id {
				n, _ := sp.Attrs["pcsamp.unstaged_samples"].(int64)
				return n
			}
		}
		return 0
	}
	for _, c := range []struct {
		parent   string
		children []string
	}{
		{"k1", []string{"s1"}},
		{"s1", []string{"s3", "s4", "s5"}},
		{"k2", []string{"s7"}},
		{"s7", []string{"s8", "s9"}},
	} {
		sum := unstaged(c.parent)
		for _, ch := range c.children {
			sum += total(ch)
		}
		if got := total(c.parent); got != sum {
			t.Errorf("%s: total %d, children and unstaged sum to %d", c.parent, got, sum)
		}
	}
}

func TestAttachIKETPCSamplesErrors(t *testing.T) {
	good := []StageLineRange{{Function: "f", StageID: 1, Depth: 0, StartLine: 1, EndLine: 5}}
	names := map[uint32]string{1: "a", 2: "b"}
	tests := []struct {
		name    string
		m       IKETSourceMap
		samples []PCSampleLine
		want    string
	}{
		{
			name:    "reasons do not sum to samples",
			m:       IKETSourceMap{Ranges: good, StageNames: names},
			samples: []PCSampleLine{{Function: "f", Line: 2, Samples: 3, Reasons: map[string]uint64{"barrier": 2}}},
			want:    "reasons sum to 2, want 3",
		},
		{
			name: "overlapping ranges",
			m: IKETSourceMap{Ranges: append(good, StageLineRange{Function: "f", StageID: 2, Depth: 0, StartLine: 5, EndLine: 6}),
				StageNames: names},
			want: "line 5 is in stages 1 and 2",
		},
		{
			name: "unnamed stage",
			m:    IKETSourceMap{Ranges: []StageLineRange{{StageID: 9, StartLine: 1, EndLine: 1}}, StageNames: names},
			want: "stage 9 has no name",
		},
		{
			name: "sub-stage outside stage",
			m:    IKETSourceMap{Ranges: []StageLineRange{{StageID: 1, Depth: 1, StartLine: 1, EndLine: 1}}, StageNames: names},
			want: "no stage",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := AttachIKETPCSamples(nil, tt.m, tt.samples)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want it to contain %q", err, tt.want)
			}
		})
	}
}

// Default export folds stage spans into summary events; the shares, which
// every span of a stage shares, must survive the fold.
func TestAggregateStagesKeepsPCSampleAttrs(t *testing.T) {
	ranges, err := ParseIKETSourceStageLineRanges(readPCSampleFixture(t), testPCSampleSymbols)
	if err != nil {
		t.Fatal(err)
	}
	spans := testPCSampleSpans()
	for i := range spans {
		spans[i].TraceID = "t"
		if spans[i].Attrs["span_kind"] == SpanKindIKETStage {
			spans[i].ParentID = "k1"
			if spans[i].Attrs["kernel_name"] == "Attention4" {
				spans[i].ParentID = "k2"
			}
		}
	}
	m := IKETSourceMap{File: "kernels.cu", Ranges: ranges, StageNames: testPCSampleStageNames}
	if _, err := AttachIKETPCSamples(spans, m, testPCSamples()); err != nil {
		t.Fatal(err)
	}
	want := pcSampleAttrs(spans[1].Attrs) // stage "norm"
	out, err := aggregateStages(spans)
	if err != nil {
		t.Fatal(err)
	}
	var found bool
	for _, sp := range out {
		for _, ev := range sp.Events {
			if ev.Attrs["iket.stage.name"] != "norm" {
				continue
			}
			found = true
			if got := pcSampleAttrs(ev.Attrs); !maps.Equal(got, want) {
				t.Errorf("summary pcsamp attrs:\n got %v\nwant %v", got, want)
			}
		}
	}
	if !found {
		t.Fatal("no summary event for stage norm")
	}

	spans = testPCSampleSpans()
	for i := range spans {
		spans[i].TraceID = "t"
		if spans[i].Attrs["span_kind"] == SpanKindIKETStage {
			spans[i].ParentID = "k1"
		}
	}
	spans[1].Attrs["pcsamp.total_samples"] = int64(1)
	spans[2].Attrs["pcsamp.total_samples"] = int64(2)
	if _, err := aggregateStages(spans); err == nil || !strings.Contains(err.Error(), "disagree") {
		t.Fatalf("aggregateStages with disagreeing spans: err = %v", err)
	}
}

// Every key AttachIKETPCSamples writes belongs to the registered vocabulary,
// so an enriched trace passes export validation in both detail modes.
func TestAttachIKETPCSamplesExports(t *testing.T) {
	ranges, err := ParseIKETSourceStageLineRanges(readPCSampleFixture(t), testPCSampleSymbols)
	if err != nil {
		t.Fatal(err)
	}
	spans := testPCSampleSpans()
	ids := make(map[string]string)
	for i := range spans {
		ids[spans[i].SpanID] = fmt.Sprintf("%016x", i+1)
	}
	for i := range spans {
		spans[i].TraceID = "4bf92f3577b34da6a3ce929d0e0e4736"
		spans[i].SpanID = ids[spans[i].SpanID]
		spans[i].End = 10
		if spans[i].Attrs["span_kind"] == SpanKindIKETStage {
			spans[i].ParentID = ids["k1"]
			if spans[i].Attrs["kernel_name"] == "Attention4" {
				spans[i].ParentID = ids["k2"]
			}
		}
	}
	m := IKETSourceMap{File: "kernels.cu", Ranges: ranges, StageNames: testPCSampleStageNames}
	if _, err := AttachIKETPCSamples(spans, m, testPCSamples()); err != nil {
		t.Fatal(err)
	}
	for _, full := range []bool{false, true} {
		if _, _, err := PrepareExport(spans, ExportOptions{FullDetail: full}); err != nil {
			t.Errorf("PrepareExport(FullDetail=%v): %v", full, err)
		}
	}
	for _, sp := range spans {
		for k, v := range sp.Attrs {
			if _, ok := v.(float64); ok && !spanschema.IsFloat(k) {
				t.Errorf("%s is a float but not registered as one", k)
			}
		}
	}
}
