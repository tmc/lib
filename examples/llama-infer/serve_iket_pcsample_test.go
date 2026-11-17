//go:build !tpu

package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// serveLine returns the 1-based line of src holding want, searching from the
// line holding after.
func serveLine(t *testing.T, src, after, want string) int {
	t.Helper()
	lines := strings.Split(src, "\n")
	start := -1
	for i, l := range lines {
		if strings.Contains(l, after) {
			start = i
			break
		}
	}
	if start < 0 {
		t.Fatalf("serve.cu has no line holding %q", after)
	}
	for i := start; i < len(lines); i++ {
		if strings.Contains(lines[i], want) {
			return i + 1
		}
	}
	t.Fatalf("serve.cu has no line holding %q after %q", want, after)
	return 0
}

func serveStageRange(t *testing.T, m cudaprof.IKETSourceMap, function, stage string) cudaprof.StageLineRange {
	t.Helper()
	for _, r := range m.Ranges {
		if r.Function == function && m.StageNames[r.StageID] == stage {
			return r
		}
	}
	t.Fatalf("no range for stage %s in %s", stage, function)
	return cudaprof.StageLineRange{}
}

// serve.cu's #line 19 gives the IKET helpers and the kernels the same line
// numbers in an IKET build. A stage map over that text would charge samples
// in the helpers to kernel stages, so it must be refused.
func TestServeIKETSourceMapRefusesLineDirective(t *testing.T) {
	if !serveLineDirective.MatchString(serveKernelsCUDA) {
		t.Fatal("serve.cu has no #line directive; this test and servePhysicalLines are stale")
	}
	_, err := serveIKETSourceMap(serveKernelsCUDA)
	if err == nil || !strings.Contains(err.Error(), "ambiguous") {
		t.Fatalf("serveIKETSourceMap(serve.cu) err = %v, want an ambiguous line error", err)
	}
}

func TestServePhysicalLines(t *testing.T) {
	src := servePhysicalLines(serveKernelsCUDA)
	if serveLineDirective.MatchString(src) {
		t.Fatal("servePhysicalLines left a #line directive")
	}
	if got, want := strings.Count(src, "\n"), strings.Count(serveKernelsCUDA, "\n"); got != want {
		t.Fatalf("servePhysicalLines has %d lines, serve.cu %d", got, want)
	}
}

func TestServeCompileSource(t *testing.T) {
	t.Setenv("LLAMA_INFER_SERVE_PHYSICAL_LINES", "")
	if serveCompileSource() != serveKernelsCUDA {
		t.Error("serveCompileSource changed serve.cu without LLAMA_INFER_SERVE_PHYSICAL_LINES")
	}
	t.Setenv("LLAMA_INFER_SERVE_PHYSICAL_LINES", "1")
	if got := serveCompileSource(); got != servePhysicalLines(serveKernelsCUDA) {
		t.Error("serveCompileSource with LLAMA_INFER_SERVE_PHYSICAL_LINES=1 is not servePhysicalLines(serve.cu)")
	}
}

func TestServeIKETSymbols(t *testing.T) {
	syms := serveIKETSymbols(serveKernelsCUDA)
	names := serveIKETStageNames()
	ids := make(map[uint32]bool)
	for _, id := range syms {
		ids[id] = true
	}
	for id, name := range names {
		if !ids[uint32(id)] {
			t.Errorf("stage %d (%s) has no SERVE_IKET_* define in serve.cu", id, name)
		}
	}
	if len(syms) != len(names) {
		t.Errorf("serve.cu defines %d SERVE_IKET_* stages, serveIKETStageNames names %d", len(syms), len(names))
	}
}

func TestServeIKETSourceMap(t *testing.T) {
	src := servePhysicalLines(serveKernelsCUDA)
	m, err := serveIKETSourceMap(src)
	if err != nil {
		t.Fatal(err)
	}
	if m.File != serveSourceName {
		t.Fatalf("File = %q, want %q", m.File, serveSourceName)
	}
	seen := make(map[uint32]bool)
	for _, r := range m.Ranges {
		seen[r.StageID] = true
	}
	for id, name := range serveIKETStageNames() {
		if !seen[uint32(id)] {
			t.Errorf("stage %s has no line range", name)
		}
	}
	const rmsnorm = `extern "C" __global__ void ServeRMSNorm(`
	const attn = "void serve_attention("
	tests := []struct {
		function, stage, after, in string
		out                        []string
	}{
		{"ServeRMSNorm", "rmsnorm.load_sum_sq", rmsnorm, "ss += v[k].x * v[k].x", []string{"float scale = rsqrtf("}},
		{"ServeRMSNorm", "rmsnorm.block_reduce", rmsnorm, "float scale = rsqrtf(", []string{"ss += v[k].x * v[k].x", "o4[threadIdx.x + k * blockDim.x] = o;"}},
		{"ServeRMSNorm", "rmsnorm", rmsnorm, "o4[threadIdx.x + k * blockDim.x] = o;", nil},
		{"serve_attention", "decode_attn.kv_loop_softmax", attn, "d += __shfl_xor_sync(FULL, d, o);", []string{"int slot = slots[r];", "if (splits == 1) {"}},
		// The merge stage ends in an early return and continues after it.
		{"serve_attention", "decode_attn.merge_write", attn, "float shift = block_max(local, red);", []string{"d += __shfl_xor_sync(FULL, d, o);"}},
	}
	for _, tt := range tests {
		r := serveStageRange(t, m, tt.function, tt.stage)
		if l := serveLine(t, src, tt.after, tt.in); l < r.StartLine || l > r.EndLine {
			t.Errorf("%s %+v does not hold line %d (%q)", tt.stage, r, l, tt.in)
		}
		for _, out := range tt.out {
			if l := serveLine(t, src, tt.after, out); l >= r.StartLine && l <= r.EndLine {
				t.Errorf("%s %+v holds line %d (%q)", tt.stage, r, l, out)
			}
		}
	}
}

func TestAttachServePCSamples(t *testing.T) {
	src := servePhysicalLines(serveKernelsCUDA)
	const rmsnorm = `extern "C" __global__ void ServeRMSNorm(`
	const attn = "void serve_attention("
	load := serveLine(t, src, rmsnorm, "ss += v[k].x * v[k].x")
	reduce := serveLine(t, src, rmsnorm, "float scale = rsqrtf(")
	blockSum := serveLine(t, src, "__device__ __forceinline__ float block_sum(", "return warp_sum(v);")
	kvLoop := serveLine(t, src, attn, "d += __shfl_xor_sync(FULL, d, o);")
	call4 := serveLine(t, src, "ServeAttention4(", "serve_attention<4>(")
	file := "/tmp/nvrtc/" + serveSourceName

	samples := []cudaprof.PCSampleLine{
		{Function: "ServeRMSNorm", File: file, Line: load, Samples: 6, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_long_scoreboard": 5,
			"smsp__pcsamp_warps_issue_stalled_selected":        1,
		}},
		{Function: "ServeRMSNorm", File: file, Line: blockSum, InlinedAt: []cudaprof.SourceLine{{File: file, Line: reduce}}, Samples: 4, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_barrier": 4,
		}},
		{Function: "ServeAttention4", File: file, Line: kvLoop, InlinedAt: []cudaprof.SourceLine{{File: file, Line: call4}}, Samples: 3, Reasons: map[string]uint64{
			"smsp__pcsamp_warps_issue_stalled_short_scoreboard":   2,
			"smsp__pcsamp_warps_issue_stalled_math_pipe_throttle": 1,
		}},
	}
	stage := func(kernel, name string, depth int) cudaprof.Span {
		return cudaprof.Span{Name: name, Attrs: map[string]any{
			"span_kind": cudaprof.SpanKindIKETStage, "kernel_name": kernel, "stage_name": name, "iket_depth": depth,
		}}
	}
	spans := []cudaprof.Span{
		{Name: "cuda.kernel.ServeRMSNorm", Attrs: map[string]any{"span_kind": cudaprof.SpanKindKernel, "kernel.name": "ServeRMSNorm"}},
		stage("ServeRMSNorm", "rmsnorm", 0),
		stage("ServeRMSNorm", "rmsnorm.load_sum_sq", 1),
		stage("ServeRMSNorm", "rmsnorm.block_reduce", 1),
		stage("ServeRMSNorm", "rmsnorm.scale_pack_store", 1),
		stage("ServeAttention4", "decode_attn.kv_loop_softmax", 1),
	}
	report, err := attachServePCSamples(spans, src, samples)
	if err != nil {
		t.Fatal(err)
	}
	if report.Samples != 13 || report.Unmatched != 0 || report.Spans != len(spans) {
		t.Fatalf("report = %+v", report)
	}
	tests := []struct {
		span    int
		samples int64
		reason  string
		pct     float64
		line    int
	}{
		{0, 10, "long_scoreboard", 50, load},
		{1, 10, "long_scoreboard", 50, load},
		{2, 6, "long_scoreboard", 100 * 5.0 / 6, load},
		{3, 4, "barrier", 100, reduce},
		{5, 3, "short_scoreboard", 100 * 2.0 / 3, kvLoop},
	}
	for _, tt := range tests {
		a := spans[tt.span].Attrs
		if a["pcsamp.total_samples"] != tt.samples || a["pcsamp.top_stall_reason"] != tt.reason ||
			a["pcsamp.top_stall_pct"] != tt.pct || a["pcsamp.top_source_line"] != int64(tt.line) {
			t.Errorf("%s: got samples=%v reason=%v pct=%v line=%v, want %d %s %v %d", spans[tt.span].Name,
				a["pcsamp.total_samples"], a["pcsamp.top_stall_reason"], a["pcsamp.top_stall_pct"], a["pcsamp.top_source_line"],
				tt.samples, tt.reason, tt.pct, tt.line)
		}
	}
	if got := spans[4].Attrs["pcsamp.total_samples"]; got != int64(0) {
		t.Errorf("rmsnorm.scale_pack_store total = %v, want 0", got)
	}

	if _, err := attachServePCSamples(spans, serveKernelsCUDA, samples); err == nil {
		t.Error("attachServePCSamples over serve.cu with #line succeeded")
	}
}
