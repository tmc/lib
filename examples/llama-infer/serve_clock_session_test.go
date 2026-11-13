//go:build !tpu

package main

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// TestStepOTLPMeasuresHostClockSlew checks that a step's raw host-end
// reading reaches the causal stitch. The calibration has no slew budget, and
// the raw and monotonic readings show CLOCK_MONOTONIC 100 us behind over the
// 10 s since the anchor, so the scale=1 mapping puts the step's last kernel
// 50 us after its host end. Only the measured slew explains that.
func TestStepOTLPMeasuresHostClockSlew(t *testing.T) {
	step := &serveStep{serveShared: serveShared{cfg: ModelConfig{HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 1, NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256}, layers: make([]serveLayer, 1)}}
	sh := serveShape{rows: 1, outputs: 1, singles: 1}
	const (
		devBase  uint64 = 1_000_000
		hostBase uint64 = 1_000_000_000_000
		rawBase  uint64 = 500_000_000_000
		elapsed  uint64 = 10_000_000_000
	)
	cal := iket.ClockCalibration{
		HostBaseNs: hostBase, DeviceBaseNs: devBase, OffsetNs: int64(hostBase - devBase),
		UncertaintyNs: 1_000, Scale: 1,
		RawBaseNs: rawBase, RawScale: 1, RawDriftBoundPPM: 0.5,
	}
	tr := &iket.Trace{LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}, WarpID: 0}}}
	var ranges []iket.Range
	var lastEnd uint64
	for i, op := range step.expectedStepOps(sh) {
		if op.isGEMM {
			continue
		}
		idx := len(tr.StringTable)
		tr.StringTable = append(tr.StringTable, op.coarseStage)
		start := devBase + elapsed + uint64(i)*1_000
		lastEnd = start + 100
		ranges = append(ranges, iket.Range{RangeID: i, RangeNameIdx: idx, WarpLocIdxs: []int{0}, StartTs: start, EndTs: lastEnd, RangeType: iket.RangePushPop})
	}
	tr.Launches = []iket.Launch{{KernelName: "llama_serve_step", Ranges: ranges}}

	hostEnd := cal.MapTimestamp(lastEnd) - 50_000
	end := iket.HostInstant{MonoNs: hostEnd, RawNs: rawBase + (hostEnd - hostBase) + 100_000, ErrNs: 60}
	opts := func(withRaw bool) *ServeStepOTLPOptions {
		o := &ServeStepOTLPOptions{
			TraceID: cudaotlp.DeterministicTraceID("slew"), SessionSpanID: cudaotlp.DeterministicSpanID("slew"),
			BatchRows: 1, Phase: "decode", Calibration: &cal,
			HostStartNs: hostBase + elapsed - 200_000, HostEndNs: hostEnd,
		}
		if withRaw {
			o.HostEnd = end
		}
		return o
	}

	if _, _, err := step.stepHierarchyToOTLP(sh, tr, opts(false)); !errors.Is(err, iket.ErrCausalStitchViolation) {
		t.Fatalf("without the raw reading: err = %v, want ErrCausalStitchViolation", err)
	}
	spans, _, err := step.stepHierarchyToOTLP(sh, tr, opts(true))
	if err != nil {
		t.Fatalf("with the raw reading: %v", err)
	}
	for _, s := range spans {
		if s.Attrs["span_kind"] != cudaotlp.SpanKindStep {
			continue
		}
		u, _ := s.Attrs["step.device_to_host_gap_uncertainty_ns"].(int64)
		if u < 100_000 || u > 110_000 {
			t.Fatalf("step.device_to_host_gap_uncertainty_ns = %v, want the 100 us measured slew plus about 6 us", s.Attrs["step.device_to_host_gap_uncertainty_ns"])
		}
		return
	}
	t.Fatal("no step span")
}

func TestServeClockSessionStartsFromCalibration(t *testing.T) {
	if cs := newServeClockSession(nil); cs != nil {
		t.Fatal("newServeClockSession(nil) != nil")
	}
	cal := &iket.ClockCalibration{HostBaseNs: 10_000_000_000, DeviceBaseNs: 1_000, UncertaintyNs: 3_300, Scale: 1}
	cs := newServeClockSession(cal)
	if cs == nil || cs.Len() != 1 || cs.Due(10_500_000_000) || !cs.Due(12_000_000_000) {
		t.Fatalf("session from one calibration: %+v", cs)
	}
	later := iket.ClockCalibration{HostBaseNs: 15_000_000_000, DeviceBaseNs: 5_000_001_000, UncertaintyNs: 3_300, Scale: 1}
	if err := cs.Add(later); err != nil {
		t.Fatal(err)
	}
	ik := &serveIKET{cal: cal, clocks: cs}
	// No timestamp bracket: nothing is recalibrated, and the step gets the
	// session's calibration nearest its end, not the first.
	if got := ik.stepCalibration(nil, nil, 20_000_000_000); got == nil || got.HostBaseNs != later.HostBaseNs || ik.recal.count != 0 {
		t.Fatalf("stepCalibration = %+v, recal %+v, want the anchor at %d", got, ik.recal, later.HostBaseNs)
	}
}
