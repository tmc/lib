package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// egraphIKETMinCoverage is the share of a session span its child spans
// must cover: the steps on the device and the host's measured work between
// them. Less means the host did something no span measures.
const egraphIKETMinCoverage = 0.95

// The timestamp slots a decode step's stamp kernels write
// ([egraphDecoder.emitStep]): before and after the embedding lookup, and
// before and after the argmax.
const (
	stampEmbedStart = iota
	stampEmbedEnd
	stampArgmaxStart
	stampArgmaxEnd
	egraphIKETStamps
)

// egraphIKETHostSpans is the most host spans a step has ([egraphIKET.hostSpans]).
const egraphIKETHostSpans = 5

// egraphStepTimes are a traced decode step's host readings, on
// CLOCK_MONOTONIC, and its stamps, on the device clock. A step with no
// host readings, as in host tests, has no host spans.
type egraphStepTimes struct {
	begin  uint64 // iketBegin entered
	reset  uint64 // the trace buffers were reset
	ran    uint64 // the forward pass returned, its token read back
	read   uint64 // the trace buffers and stamps were read back
	built  uint64 // the step's spans were built
	stamps [egraphIKETStamps]uint64
}

// An egraphIKETPrefill is the host's bracket, on CLOCK_MONOTONIC, of the
// prompt's prefill, which -egraph-iket does not trace on the device.
type egraphIKETPrefill struct {
	begin, end uint64
	tokens     int
}

// prefillBegin and prefillEnd bracket the prefill of a prompt of tokens.
func (ik *egraphIKET) prefillBegin() { ik.prefill = egraphIKETPrefill{begin: monotonic()} }

func (ik *egraphIKET) prefillEnd(tokens int) {
	ik.prefill.end, ik.prefill.tokens = monotonic(), tokens
}

// readStamps reads the step's stamps into t.
func (ik *egraphIKET) readStamps(t *egraphStepTimes) error {
	if err := ik.stamps.Slice(0, egraphIKETStamps).CopyToHost(t.stamps[:]); err != nil {
		return fmt.Errorf("read e-graph iket timestamps: %w", err)
	}
	return nil
}

// glueSpans returns the kernel spans of decode step step's hand-written
// glue, the embedding lookup and the argmax, timed by the stamp kernels
// launched before and after each, and widens step, the step span, to
// cover them. A bracket runs from the stamp before a kernel to the stamp
// after it, so it includes the launch gaps on either side, as
// kernel.timing_source globaltimer_bracket says. It is strict: a stamp
// that did not run, or a bracket out of order with the step's IKET
// launches, is an error.
func (ik *egraphIKET) glueSpans(step int, s *cudaprof.Span, ts []egraphTiming, stamps [egraphIKETStamps]uint64) ([]cudaprof.Span, error) {
	for i, v := range stamps {
		if v == 0 {
			return nil, fmt.Errorf("e-graph iket: timestamp %d not written", i)
		}
	}
	first, last := ts[0].start, ts[len(ts)-1].end
	if !(stamps[stampEmbedStart] <= stamps[stampEmbedEnd] &&
		stamps[stampEmbedEnd] <= first+egraphIKETOrderSlackNs &&
		last <= stamps[stampArgmaxStart]+egraphIKETOrderSlackNs &&
		stamps[stampArgmaxStart] <= stamps[stampArgmaxEnd]) {
		return nil, fmt.Errorf("e-graph iket: glue timestamps %v out of order with launches [%d, %d]", stamps, first, last)
	}
	var out []cudaprof.Span
	for _, g := range []struct {
		role, kernel string
		start, end   uint64
		layer        int
	}{
		{"embed", "EmbeddingLookupBF16", stamps[stampEmbedStart], stamps[stampEmbedEnd], 0},
		{"argmax", "ArgmaxLogits", stamps[stampArgmaxStart], stamps[stampArgmaxEnd], -1},
	} {
		attrs := map[string]any{
			"span_kind":            cudaprof.SpanKindKernel,
			"engine":               "llama-infer",
			"engine.path":          "egraph",
			"phase":                "decode",
			"kernel.category":      "glue",
			"kernel.name":          g.kernel,
			"kernel.role":          g.role,
			"kernel.timing_source": "globaltimer_bracket",
			"layer.index":          g.layer,
			"layer.section":        egraphSection(g.layer),
			"duration_ns":          int64(g.end - g.start),
			"SampleRate":           1,
			"grid_dim_x":           1,
			"block_dim_x":          256,
		}
		ik.tickAttrs(attrs, g.end-g.start)
		out = append(out, cudaprof.Span{
			TraceID: ik.traceID, SpanID: egraphSpanID(ik.traceID, fmt.Sprintf("glue.%d.%s", step, g.role), step), ParentID: s.SpanID,
			Name: "cuda.kernel." + g.kernel, Start: g.start, End: max(g.end, g.start+1), Attrs: attrs,
		})
	}
	s.Start, s.End = min(s.Start, stamps[stampEmbedStart]), max(s.End, stamps[stampArgmaxEnd])
	s.Attrs["step.duration_ns"] = int64(s.End - s.Start)
	s.Attrs["kernels"] = s.Attrs["kernels"].(int) + len(out)
	return out, nil
}

// gapSpan returns the host span of the untraced decode steps g, a child
// of the session span session, which come before traced step before, or
// after the last traced step if before is -1. Its SampleRate is 1: it
// measures every untraced step, not a sample of them.
func (ik *egraphIKET) gapSpan(g egraphIKETGap, before int, session string) cudaprof.Span {
	ns := max(int64(g.end)-int64(g.begin), 1)
	start := ik.clock.host(g.begin)
	return cudaprof.Span{
		TraceID: ik.traceID, SpanID: egraphSpanID(ik.traceID, "host.untraced", before), ParentID: session,
		Name: "llama_infer.host.untraced_steps", Start: start, End: start + uint64(ns),
		Attrs: map[string]any{
			"span_kind":             "host",
			"cuda.hierarchy_level":  "host",
			"engine":                "llama-infer",
			"engine.path":           "egraph",
			"phase":                 "decode",
			"host.step":             "decode",
			"host.name":             "untraced_steps",
			"host.includes":         "untraced_decode_steps",
			"host.calibrated_clock": ik.clock.calibrated(),
			"host.duration_ns":      ns,
			"host.wall_duration_ns": ns,
			"decode_steps":          g.steps,
			"trace.sample":          ik.tracing.Sample.String(),
			"SampleRate":            1,
		},
	}
}

// hostSpans returns the host spans of st, children of the session span
// session, each sized from what the host measured, host.wall_duration_ns,
// and timed on the session clock:
//
//   - iket_reset: resetting the trace buffers before the step;
//   - launch: from then to the step's first stamp on the device, the
//     token's copy, the launches' enqueue and their latency;
//   - sync: from the step's last stamp to the forward pass's return, its
//     synchronization and the token's readback;
//   - iket_readback: reading the trace buffers back;
//   - span_build: decoding them into the step's spans.
//
// launch and sync span a host reading and a calibrated device one; a gap
// the calibration puts below zero has no span. What the host does between
// one step's span_build and the next step's iket_reset, the decode loop's
// own work, has no span, so a stall there lowers the session's coverage.
func (ik *egraphIKET) hostSpans(st egraphIKETStep, session string) []cudaprof.Span {
	var out []cudaprof.Span
	if st.gap.steps > 0 {
		out = append(out, ik.gapSpan(st.gap, st.index, session))
	}
	t := st.times
	if t.begin == 0 {
		return out
	}
	rate := max(1, ik.tracing.Sample.SampleRate())
	// The device clock on CLOCK_MONOTONIC.
	devStart, devEnd := ik.clock.cal.MapTimestamp(t.stamps[stampEmbedStart]), ik.clock.cal.MapTimestamp(t.stamps[stampArgmaxEnd])
	for _, h := range []struct {
		name, includes string
		start, end     uint64
	}{
		{"iket_reset", "trace_buffer_headers_h2d;memset;sync", t.begin, t.reset},
		{"launch", "token_h2d;enqueue;launch_latency;calibrated_device_end", t.reset, devStart},
		{"sync", "calibrated_device_start;sync;token_d2h", devEnd, t.ran},
		{"iket_readback", "trace_buffers_d2h;stamps_d2h", t.ran, t.read},
		{"span_build", "iket_decode;span_build", t.read, t.built},
	} {
		if h.end <= h.start {
			continue
		}
		ns := h.end - h.start
		name := "llama_infer.host." + h.name
		out = append(out, cudaprof.Span{
			TraceID: ik.traceID, SpanID: egraphSpanID(ik.traceID, fmt.Sprintf("host.%d.%s", st.index, h.name), st.index), ParentID: session,
			Name: name, Start: ik.clock.host(h.start), End: ik.clock.host(h.end),
			Attrs: map[string]any{
				"span_kind":             "host",
				"cuda.hierarchy_level":  "host",
				"engine":                "llama-infer",
				"engine.path":           "egraph",
				"phase":                 "decode",
				"step.index":            st.index,
				"host.step":             "decode",
				"host.name":             h.name,
				"host.includes":         h.includes,
				"host.calibrated_clock": ik.clock.calibrated(),
				"host.duration_ns":      int64(ns),
				"host.wall_duration_ns": int64(ns),
				"SampleRate":            rate,
			},
		})
	}
	return out
}

// prefillSpan returns the span of the prompt's prefill, a child of the
// session span session, timed by the host's bracket, or false if there was
// none.
func (ik *egraphIKET) prefillSpan(session string) (cudaprof.Span, bool) {
	p := ik.prefill
	if p.end <= p.begin {
		return cudaprof.Span{}, false
	}
	ns := int64(p.end - p.begin)
	return cudaprof.Span{
		TraceID: ik.traceID, SpanID: egraphSpanID(ik.traceID, "prefill", 0), ParentID: session,
		Name: "llama_infer.step.prefill", Start: ik.clock.host(p.begin), End: ik.clock.host(p.end),
		Attrs: map[string]any{
			"span_kind":             cudaprof.SpanKindPrefill,
			"cuda.hierarchy_level":  "step",
			"engine":                "llama-infer",
			"engine.path":           "egraph",
			"phase":                 "prefill",
			"step.duration_ns":      ns,
			"host.wall_duration_ns": ns,
			"host.includes":         "prefill;host_bracket",
			"serve.prompt_rows":     p.tokens,
			"SampleRate":            1,
		},
	}, true
}
