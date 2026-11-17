package main

import (
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// shiftTimings returns ts moved d ns later.
func shiftTimings(ts []egraphTiming, d uint64) []egraphTiming {
	out := slices.Clone(ts)
	for i := range out {
		out[i].start += d
		out[i].end += d
		out[i].stages = slices.Clone(out[i].stages)
		for j := range out[i].stages {
			out[i].stages[j].start += d
			out[i].stages[j].end += d
		}
	}
	return out
}

// fakeCapture traces steps decode steps of llama32_1B on L4 as iketEnd
// does, from synthetic readings: a prefill, then per step a 50 us reset, a
// 20 us launch, the step on the device bracketed by its glue stamps, a
// 30 us sync, a 120 ms readback and a 10 ms span build, as on the L4,
// with gap ns between one step and the next that no span measures. The
// device clock reads the host's: the zero egraphClock.
func fakeCapture(t *testing.T, steps int, gap uint64) *egraphIKET {
	t.Helper()
	cfg := llama32_1B
	eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "L4"), Attn: true, AttnSplits: -1, IKET: true})
	ik := eg.ik
	ik.traceID = egraphSpanID("test", "trace", 0)
	ik.clock.tickNs = 1024
	base, err := ik.timings(eg, fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 }))
	if err != nil {
		t.Fatal(err)
	}
	now := uint64(1_000_000_000)
	ik.prefill = egraphIKETPrefill{begin: now, end: now + 40_000_000, tokens: 7}
	now = ik.prefill.end + 15_000
	for step := range steps {
		tm := egraphStepTimes{begin: now, reset: now + 50_000}
		first := tm.reset + 20_000 + 4000
		ts := shiftTimings(base, first-base[0].start)
		last := ts[len(ts)-1].end
		tm.stamps = [egraphIKETStamps]uint64{first - 4000, first - 1000, last + 1000, last + 4000}
		tm.ran = tm.stamps[stampArgmaxEnd] + 30_000
		tm.read = tm.ran + 120_000_000
		tm.built = tm.read + 10_000_000
		spans := ik.spans(eg, step, step, ts)
		glue, err := ik.glueSpans(step, &spans[0], ts, tm.stamps)
		if err != nil {
			t.Fatal(err)
		}
		if err := ik.keep(step, append(spans[:1:1], glue...), spans[1:], tm); err != nil {
			t.Fatal(err)
		}
		now = tm.built + 15_000 + gap
	}
	return ik
}

// TestEgraphIKETSessionCoverage is the coverage gate: the host spans
// between steps, sized from what the host measured, and the steps must
// cover at least 95% of the session. The mutation, a 10 ms sleep between
// steps that no span measures, must fail it.
func TestEgraphIKETSessionCoverage(t *testing.T) {
	cfg := llama32_1B
	out, cov, err := fakeCapture(t, 32, 0).export(&cfg)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cudaprof.CheckSessionCoverage(out, egraphIKETMinCoverage); err != nil {
		t.Fatalf("gate: %v", err)
	}
	session := out[0]
	for k, want := range map[string]any{
		"session.kind": "iket_capture", "session.is_request_latency": false, "session.steps": "prefill(P=7)+decode(M=1)x32",
		"session.child_coverage": cov.Ratio, "session.child_coverage_pct": 100 * cov.Ratio,
	} {
		if session.Attrs[k] != want {
			t.Errorf("session %s = %v, want %v", k, session.Attrs[k], want)
		}
	}
	byName := make(map[string]int)
	var hostNs uint64
	for _, s := range out {
		byName[s.Name]++
		if s.Attrs["span_kind"] == "host" {
			hostNs += s.End - s.Start
			if s.ParentID != session.SpanID {
				t.Errorf("%s: parent %s, want the session", s.Name, s.ParentID)
			}
		}
		if s.Attrs["kernel.category"] == "glue" && (s.Attrs["kernel.timing_source"] != "globaltimer_bracket" || s.Attrs["iket.tick_ns"] != int64(1024)) {
			t.Errorf("%s: timing source %v tick %v", s.Name, s.Attrs["kernel.timing_source"], s.Attrs["iket.tick_ns"])
		}
	}
	for _, n := range []string{"llama_infer.host.iket_reset", "llama_infer.host.launch", "llama_infer.host.sync", "llama_infer.host.iket_readback", "llama_infer.host.span_build",
		"llama_infer.step.decode", "cuda.kernel.EmbeddingLookupBF16", "cuda.kernel.ArgmaxLogits"} {
		if byName[n] != 32 {
			t.Errorf("%d spans named %s, want one per step", byName[n], n)
		}
	}
	if byName["llama_infer.step.prefill"] != 1 {
		t.Errorf("%d prefill spans, want 1", byName["llama_infer.step.prefill"])
	}
	t.Logf("GATE 32 steps: session %.1f ms, coverage %.4f%% (device %.1f ms, host %.1f ms, uncovered %.3f ms)",
		float64(cov.SessionNs)/1e6, 100*cov.Ratio, float64(cov.DeviceNs)/1e6, float64(cov.HostNs)/1e6, float64(cov.UncoveredNs)/1e6)

	// The mutation: a 10 ms sleep between steps.
	slept, scov, err := fakeCapture(t, 32, uint64(10*time.Millisecond)).export(&cfg)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := cudaprof.CheckSessionCoverage(slept, egraphIKETMinCoverage); err == nil || !strings.Contains(err.Error(), "below") {
		t.Fatalf("an unspanned 10 ms sleep between steps passed the gate at %.4f: %v", scov.Ratio, err)
	}
	if lost := cov.Ratio - scov.Ratio; lost < 0.05 {
		t.Errorf("the sleep cost %.4f of coverage, want over 0.05", lost)
	}
	t.Logf("MUTATION 10 ms sleep between steps: coverage %.4f%%, gate fails", 100*scov.Ratio)
}

// TestEgraphIKETGlueStrict checks that glue stamps that were not written,
// or that are out of order with the step's launches, are refused.
func TestEgraphIKETGlueStrict(t *testing.T) {
	cfg := llama32_1B
	eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "L4"), Attn: true, AttnSplits: -1, IKET: true})
	ik := eg.ik
	ts, err := ik.timings(eg, fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 }))
	if err != nil {
		t.Fatal(err)
	}
	first, last := ts[0].start, ts[len(ts)-1].end
	good := [egraphIKETStamps]uint64{first - 4000, first - 1000, last + 1000, last + 4000}
	for i, bad := range [][egraphIKETStamps]uint64{
		{0, good[1], good[2], good[3]},
		{good[0], good[1], good[2], 0},
		{good[0], first + 5000, good[2], good[3]}, // embed ends after the first launch starts
		{good[0], good[1], last - 5000, good[3]},  // argmax starts before the last launch ends
		{good[1], good[0], good[2], good[3]},
	} {
		spans := ik.spans(eg, 0, 9, ts)
		if _, err := ik.glueSpans(0, &spans[0], ts, bad); err == nil {
			t.Errorf("case %d: stamps %v accepted", i, bad)
		}
	}
	spans := ik.spans(eg, 0, 9, ts)
	glue, err := ik.glueSpans(0, &spans[0], ts, good)
	if err != nil {
		t.Fatal(err)
	}
	if spans[0].Start != good[0] || spans[0].End != good[3] || len(glue) != 2 || glue[0].Attrs["kernel.role"] != "embed" || glue[1].Attrs["kernel.role"] != "argmax" {
		t.Errorf("step [%d, %d], want [%d, %d]; glue %v", spans[0].Start, spans[0].End, good[0], good[3], fmt.Sprint(glue))
	}
}
