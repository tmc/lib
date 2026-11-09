package main

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/egraph/qualify"
	"github.com/tmc/lib/nvidia/x/nvtelemetry"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
)

type flightClockMonitor struct {
	now            int64
	candidate      bool
	candidateClock float64
	unavailable    bool
	mismatch       bool
	windows        []nvtelemetry.SpanWindow
	arms           []bool
	failAt         int
	failure        error
}

func (m *flightClockMonitor) Now() int64 { return m.now }
func (m *flightClockMonitor) run(candidate bool) (time.Duration, error) {
	m.arms = append(m.arms, candidate)
	m.candidate = candidate
	m.now += int64(100 * time.Millisecond)
	if m.failAt == len(m.arms) {
		return 0, m.failure
	}
	if candidate {
		return 90 * time.Microsecond, nil
	}
	return 100 * time.Microsecond, nil
}
func (m *flightClockMonitor) Window(start, end int64) nvtelemetry.SpanWindow {
	clock := 2000.0
	if m.candidate {
		clock = m.candidateClock
	}
	w := nvtelemetry.SpanWindow{Start: start, End: end, Period: 20 * time.Millisecond, Samples: 5, Coverage: 1, SMClockMHz: nvtelemetry.FieldSummary{Samples: 5, Min: uint64(clock), Max: uint64(clock), Mean: clock}}
	if m.unavailable {
		w.Unavailable = nvtelemetry.ReasonNoSamples
	}
	if m.mismatch {
		w.Start++
	}
	m.windows = append(m.windows, w)
	return w
}
func flightClockEvidence() (HoldoutGateConfig, qualify.HoldoutCandidateEvidence) {
	id := qualify.MeasuredIdentity{Context: sha256.Sum256([]byte("clock context")), Admission: sha256.Sum256([]byte("clock admission"))}
	block := pairedtiming.Block{A1: 100, B1: 90, B2: 90, A2: 100}
	ev := qualify.HoldoutCandidateEvidence{Screen: qualify.MeasuredPair{Identity: id, Reference: "baseline", Candidate: "candidate", Blocks: []pairedtiming.Block{block, block, block}}, HoldoutBlocks: []pairedtiming.Block{block, block, block, block, block, block}, ReferenceTokens: []int{1, 2}, CandidateTokens: []int{1, 2}}
	return HoldoutGateConfig{Identity: id, PairTimeUnit: time.Microsecond}, ev
}
func TestSelectMeasuredHoldoutTelemetry(t *testing.T) {
	for _, tc := range []struct {
		name        string
		clock       float64
		unavailable bool
		wantPass    bool
	}{
		{"stable", 2000, false, true}, {"drift", 2100, false, false}, {"missing window readings", 2000, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, ev := flightClockEvidence()
			// Historical holdout timings cannot pass. Requested telemetry must
			// measure fresh arms rather than stamp windows onto these old blocks.
			for i := range ev.HoldoutBlocks {
				ev.HoldoutBlocks[i] = pairedtiming.Block{A1: 100, B1: 100, B2: 100, A2: 100}
			}
			monitor := &flightClockMonitor{candidateClock: tc.clock, unavailable: tc.unavailable}
			cfg.Telemetry = &HoldoutTelemetry{Monitor: monitor, RunArm: monitor.run}
			got, err := SelectMeasuredWithHoldout(cfg, ev, func(qualify.MeasuredPair) error { return nil })
			if (err == nil) != tc.wantPass {
				t.Fatalf("error=%v, want pass=%v; receipt=%+v", err, tc.wantPass, got)
			}
			promoted := got.Promotion.Status == "EXACT_HOLDOUT_PROMOTED"
			if promoted != tc.wantPass {
				t.Fatalf("promotion=%+v", got.Promotion)
			}
			if got.ABBASummary == nil || !got.ABBASummary.ClocksChecked || got.ABBASummary.Pass != tc.wantPass {
				t.Fatalf("clock receipt=%+v", got.ABBASummary)
			}
			if len(monitor.arms) != 24 || len(monitor.windows) != 24 {
				t.Fatalf("arms/windows=%d/%d", len(monitor.arms), len(monitor.windows))
			}
			for i, candidate := range monitor.arms {
				if candidate != (i%4 == 1 || i%4 == 2) {
					t.Fatalf("wrong ABBA arm %d: candidate=%v", i, candidate)
				}
				if monitor.windows[i].Start != int64(i)*int64(100*time.Millisecond) || monitor.windows[i].End != int64(i+1)*int64(100*time.Millisecond) {
					t.Fatal("window not bound to measured arm")
				}
			}
		})
	}
}
func TestSelectMeasuredHoldoutTelemetryMissingAndErrors(t *testing.T) {
	sentinel := errors.New("arm failed")
	for _, name := range []string{"no monitor", "typed nil monitor", "no runner", "trial failure", "wrong window", "no blocks"} {
		t.Run(name, func(t *testing.T) {
			cfg, ev := flightClockEvidence()
			m := &flightClockMonitor{candidateClock: 2000}
			cfg.Telemetry = &HoldoutTelemetry{Monitor: m, RunArm: m.run}
			switch name {
			case "no monitor":
				cfg.Telemetry.Monitor = nil
			case "typed nil monitor":
				cfg.Telemetry.Monitor = (*nvtelemetry.Monitor)(nil)
			case "no runner":
				cfg.Telemetry.RunArm = nil
			case "trial failure":
				m.failAt = 3
				m.failure = sentinel
			case "wrong window":
				m.mismatch = true
			case "no blocks":
				ev.HoldoutBlocks = nil
			}
			got, err := SelectMeasuredWithHoldout(cfg, ev, func(qualify.MeasuredPair) error { return nil })
			if err == nil || got.Promotion.Status != "REJECTED_GPU_TELEMETRY" || got.Promotion.CandidateState != "MEASURED_NO_PROMOTION" || got.ABBASummary != nil {
				t.Fatalf("receipt=%+v error=%v", got, err)
			}
			if name == "trial failure" && (!errors.Is(err, sentinel) || len(m.arms) != 3) {
				t.Fatalf("lost trial failure: %v, arms=%d", err, len(m.arms))
			}
		})
	}
	cfg, ev := flightClockEvidence()
	got, err := SelectMeasuredWithHoldout(cfg, ev, func(qualify.MeasuredPair) error { return nil })
	if err != nil || got.Promotion.Status != "EXACT_HOLDOUT_PROMOTED" || got.ABBASummary == nil || got.ABBASummary.ClocksChecked {
		t.Fatalf("historical receipt=%+v err=%v", got, err)
	}
}
func ExampleHoldoutTelemetry() {
	monitor := &flightClockMonitor{candidateClock: 2000}
	cfg, ev := flightClockEvidence()
	cfg.Telemetry = &HoldoutTelemetry{Monitor: monitor, RunArm: monitor.run}
	receipt, err := SelectMeasuredWithHoldout(cfg, ev, func(qualify.MeasuredPair) error { return nil })
	// The fake monitor is for this host example. GPU callers use their actual
	// nvtelemetry.Monitor and synchronized candidate/baseline runner.
	fmt.Println(receipt.Promotion.Status, receipt.ABBASummary.ClocksChecked, err)
	// Output: EXACT_HOLDOUT_PROMOTED true <nil>
}

func TestHoldoutGPUBlockMapping(t *testing.T) {
	block := pairedtiming.Block{A1: 100, B1: 90, B2: 91, A2: 101}
	gpu := holdoutGPUBlock{}
	for i := range gpu {
		gpu[i].Start = int64(i + 1)
	}
	pairs, err := HoldoutBlocksToABBAPairs([]pairedtiming.Block{block}, time.Microsecond, true, gpu)
	if err != nil {
		t.Fatal(err)
	}
	if pairs[0].BaselineGPU.Start != 1 || pairs[0].CandidateGPU.Start != 2 || pairs[1].CandidateGPU.Start != 3 || pairs[1].BaselineGPU.Start != 4 {
		t.Fatalf("wrong arm mapping: %+v %+v", pairs[0], pairs[1])
	}
	if _, err := HoldoutBlocksToABBAPairs([]pairedtiming.Block{block, block}, time.Microsecond, true, gpu); err == nil {
		t.Fatal("accepted missing telemetry block")
	}
}
