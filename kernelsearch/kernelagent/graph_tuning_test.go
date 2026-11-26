package kernelagent

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

func TestGraphTuning(t *testing.T) {
	const family = "matmul_batch8"
	abi := sha256.Sum256([]byte("fp32*,fp32*,fp32*,u32"))
	incumbent := GraphKernel{Function: 1, Module: graphTestDigest("baseline"), ABI: abi}
	candidate := GraphKernel{Function: 2, Module: graphTestDigest("candidate"), ABI: abi}
	fault := errors.New("restore fault")
	tests := []struct {
		name                       string
		change                     func(*GraphTrial, *GraphKernel)
		slow, canceled, restoreBad bool
		rejectLogprob, wrongModule bool
		loseLease                  bool
		want                       []string
		message                    string
		cause                      error
	}{
		{name: "retain", want: []string{"quiesce", "candidate", "verify", "release"}},
		{name: "ABI veto", change: func(_ *GraphTrial, k *GraphKernel) { k.ABI[0]++ }, message: "incompatible"},
		{name: "timing veto", slow: true, message: "minimum gain"},
		{name: "logprob rollback", rejectLogprob: true, message: "logprob gate", want: []string{"quiesce", "candidate", "verify", "incumbent", "release"}},
		{name: "misattributed graph rollback", wrongModule: true, message: "module mismatch", want: []string{"quiesce", "candidate", "verify", "incumbent", "release"}},
		{name: "cancellation rollback", canceled: true, cause: context.Canceled, want: []string{"quiesce", "candidate", "verify", "incumbent", "release"}},
		{name: "lost lease quarantine", loseLease: true, cause: timing.ErrHardwareLockRequired, want: []string{"quiesce", "candidate", "verify", "quarantine", "release"}},
		{name: "restore failure quarantine", rejectLogprob: true, restoreBad: true, cause: fault, want: []string{"quiesce", "candidate", "verify", "incumbent", "quarantine", "release"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			next := candidate
			current := incumbent
			var events, measured []string
			locked, leased := false, true
			trial := GraphTrial{
				Family: family, Workload: "pinned-batch8",
				Profile: limiter.Input{Kernel: family, Metrics: map[string]float64{"gpu__time_duration.sum": 100, "dram__throughput.avg.pct_of_peak_sustained_elapsed": 98}},
				Rounds:  2, MinGain: 0.10, Timeout: time.Second,
				Reference: graphTestRecord(family, incumbent.Module, -2),
				Gate:      logprob.Gate{N: 1, Threshold: 0.01},
				Measure: func(_ context.Context, module string) (timing.Receipt, error) {
					if locked || current != incumbent {
						t.Error("dormant measurement touched the live graph")
					}
					measured = append(measured, module)
					duration := 100 * time.Nanosecond
					if module == next.Module && !tc.slow {
						duration = 80 * time.Nanosecond
					}
					return timing.Receipt{Complete: true, TimingKind: timing.TimingCUDAEvent,
						Timings:    map[timing.TimingKind]time.Duration{timing.TimingCUDAEvent: duration},
						Provenance: map[string]string{"executable_identity": module, "workload_key": "pinned-batch8"}}, nil
				},
				Quiesce: func(_ context.Context, expected string) (func(), error) {
					events = append(events, "quiesce")
					locked = true
					if current.Module != expected {
						t.Errorf("quiesce incumbent = %q, want %q", expected, current.Module)
					}
					return func() {
						events = append(events, "release")
						locked = false
					}, nil
				},
				Verify: func(context.Context) (*logprob.Record, error) {
					events = append(events, "verify")
					if !locked || current != next {
						t.Error("canary did not isolate the candidate")
					}
					if tc.canceled {
						cancel()
					}
					if tc.loseLease {
						leased = false
					}
					score := -2.0
					if tc.rejectLogprob {
						score = -2.5
					}
					module := current.Module
					if tc.wrongModule {
						module = incumbent.Module
					}
					return graphTestRecord(family, module, score), nil
				},
				Quarantine: func(err error) {
					events = append(events, "quarantine")
					cause := fault
					if tc.loseLease {
						cause = timing.ErrHardwareLockRequired
					}
					if !locked || !errors.Is(err, cause) {
						t.Errorf("quarantine outside graph boundary or without restore fault: %v", err)
					}
				},
			}
			if tc.change != nil {
				tc.change(&trial, &next)
			}
			decision, err := runGraphTrial(ctx, incumbent, next, trial, func() bool { return leased }, func(k GraphKernel) error {
				if !locked {
					t.Error("swap outside graph boundary")
				}
				if k == next {
					events = append(events, "candidate")
				} else {
					events = append(events, "incumbent")
					if tc.restoreBad {
						return fault
					}
				}
				current = k
				return nil
			})
			switch {
			case tc.cause != nil:
				if !errors.Is(err, tc.cause) {
					t.Errorf("error = %v, want %v", err, tc.cause)
				}
			case tc.message != "":
				if err == nil || !strings.Contains(err.Error(), tc.message) {
					t.Errorf("error = %v, want %q", err, tc.message)
				}
			case err != nil:
				t.Errorf("unexpected error: %v", err)
			}
			if !slices.Equal(events, tc.want) {
				t.Errorf("events = %v, want %v", events, tc.want)
			}
			if tc.change == nil {
				want := []string{incumbent.Module, next.Module, next.Module, incumbent.Module}
				if !slices.Equal(measured, want) || len(decision.Timings) != 4 || decision.Diagnostic == nil {
					t.Errorf("missing ABBA or diagnostic evidence: %+v", decision)
				}
			}
			retain := tc.name == "retain"
			if decision.Retained != retain || decision.RolledBack != (slices.Contains(tc.want, "incumbent") && !tc.restoreBad) {
				t.Errorf("unexpected decision: %+v", decision)
			}
			if retain || tc.restoreBad || tc.loseLease {
				if current != next {
					t.Error("wrong live module after trial")
				}
			} else if current != incumbent {
				t.Error("incumbent was not restored")
			}
		})
	}
}

func graphTestDigest(s string) string {
	return fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(s)))
}

func graphTestRecord(family, module string, score float64) *logprob.Record {
	return &logprob.Record{
		Schema:   logprob.Schema,
		Mode:     "raw",
		Model:    logprob.Model{ID: "model", Weights: &logprob.WeightsDigest{Algo: logprob.DigestAlgo, Root: graphTestDigest("weights")}},
		Sequence: logprob.Sequence{ID: "held-out", PromptLen: 1, TokenIDs: []int32{4, 8}},
		Kernels:  logprob.Kernels{"decode": {{Name: family, ModuleSHA256: module}}},
		Pos:      []logprob.Position{{Pos: 1, Token: 8, LogProb: score, Bits: logprob.Bits(math.Float64bits(score))}},
	}
}
