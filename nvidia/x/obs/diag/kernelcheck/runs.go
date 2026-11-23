package kernelcheck

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

type timingInput struct {
	Base   []byte             `json:"base"`
	Cand   []byte             `json:"cand"`
	Config PairedTimingConfig `json:"config"`
}

// MeasureRuns performs runs independent [MeasurePaired] runs, each in its
// own child process with a fresh device context, its own warmup, and the
// interleaving and bootstrap seed [receipt.RunSeeds](cfg.Seed, runs) gives
// it; cfg.Seed still generates the inputs of every run. It returns a
// gate-version-3 timing section: the runs, the worst run's numbers at top
// level, and their spread. If a run's post-timing parity fails, MeasureRuns
// returns that run's result, whose Correctness is a FAIL and whose Timing
// holds only that run's evidence, as [MeasurePaired] returns it.
//
// The caller's executable must call [RunChild] at startup.
func MeasureRuns(ctx context.Context, baseCubin, candCubin []byte, cfg PairedTimingConfig, runs int) (*PairedTimingResult, error) {
	if runs < receipt.MinTimingRuns {
		return nil, fmt.Errorf("measure runs: %d runs, want >= %d", runs, receipt.MinTimingRuns)
	}
	var first *PairedTimingResult
	tim := receipt.Timing{}
	for i, seed := range receipt.RunSeeds(cfg.Seed, runs) {
		c := cfg
		c.OrderSeed = seed
		resp, err := callChild(ctx, childRequest{Op: "timing", Timing: &timingInput{Base: baseCubin, Cand: candCubin, Config: c}})
		if err != nil {
			return nil, fmt.Errorf("run %d: %w", i, err)
		}
		pt := resp.Timing
		if pt == nil {
			return nil, fmt.Errorf("run %d: no result", i)
		}
		if pt.Correctness.Verdict != receipt.Pass {
			return pt, nil
		}
		if first == nil {
			first, tim = pt, pt.Timing
		}
		if pt.Timing.L2Mode() != tim.L2Mode() || pt.Timing.L2Bytes != tim.L2Bytes || pt.Timing.L2ScrubBytes != tim.L2ScrubBytes {
			return nil, fmt.Errorf("run %d: L2 evidence differs from run 0", i)
		}
		tim.PersistenceReset = tim.PersistenceReset && pt.Timing.PersistenceReset
		t := pt.Timing
		tim.Runs = append(tim.Runs, receipt.TimingRun{
			Seed:              seed,
			BaselineMedianUs:  t.BaselineMedianUs,
			CandidateMedianUs: t.CandidateMedianUs,
			MedianSpeedup:     t.MedianSpeedup,
			CI95:              t.CI95,
			PostParity:        t.PostParity,
		})
	}
	w := tim.Runs[receipt.WorstRun(tim.Runs)]
	tim.Seed = cfg.Seed
	tim.BaselineMedianUs, tim.CandidateMedianUs, tim.MedianSpeedup, tim.CI95 =
		w.BaselineMedianUs, w.CandidateMedianUs, w.MedianSpeedup, w.CI95
	pp := *w.PostParity
	tim.PostParity = &pp
	b := receipt.SummarizeRuns(tim.Runs)
	tim.BetweenRun = &b
	tim.Verdict, tim.Detail = receipt.Fail, fmt.Sprintf("worst of %d runs: 95%% interval lower bound %.4f below %.4f", runs, w.CI95[0], cfg.MinSpeedup)
	if w.CI95[0] >= cfg.MinSpeedup {
		tim.Verdict, tim.Detail = receipt.Pass, ""
	}
	res := *first
	res.Timing = tim
	res.Reason = tim.Detail
	bytesMoved := float64(12 * cfg.N)
	res.BaseGBps = bytesMoved / (tim.BaselineMedianUs * 1e3)
	res.CandGBps = bytesMoved / (tim.CandidateMedianUs * 1e3)
	return &res, nil
}

// runTiming is the child side of [MeasureRuns].
func runTiming(ctx context.Context, in timingInput) (*PairedTimingResult, error) {
	if len(in.Base) == 0 || len(in.Cand) == 0 {
		return nil, errors.New("timing request without cubins")
	}
	return MeasurePaired(ctx, in.Base, in.Cand, in.Config)
}
