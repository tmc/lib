package timing

import (
	"context"
	"fmt"
)

// An Arm is one way of running the workload under test.
type PairedArm interface {
	// Time runs the workload once and returns how long it took, in the
	// unit every sample of a run shares.
	Time(ctx context.Context) (float64, error)
}

// A Plan says how many blocks [Run] times and how it judges them.
type Plan struct {
	Pairs int     // A/B blocks
	AA    int     // A/A blocks; zero means Pairs
	Alpha float64 // sign-test level; zero means 0.05
	Tick  float64 // timer resolution in the samples' unit; zero skips the check
}

// A Report is a [Run]'s verdict and the blocks it was judged on, in the
// order they ran.
type Report struct {
	Verdict
	AB []Block `json:"ab"`
	AA []Block `json:"aa"`
}

// Run times arm a, the baseline, against arm b in ABBA blocks, and a
// against itself in A/A blocks under the same schedule, then applies
// [Judge]. Rounds alternate which kind of block runs first, so neither
// kind always follows the other.
//
// If the verdict's effect is below p.Tick, Run returns the report with
// Outcome set to NoClaim and an error wrapping [ErrBelowResolution]. An
// arm's error stops the run.
func Run(ctx context.Context, a, b PairedArm, p Plan) (Report, error) {
	if p.Pairs <= 0 || p.AA < 0 {
		return Report{}, fmt.Errorf("run: need positive Pairs and non-negative AA, have %d and %d", p.Pairs, p.AA)
	}
	if p.AA == 0 {
		p.AA = p.Pairs
	}
	if p.Alpha == 0 {
		p.Alpha = 0.05
	}
	var r Report
	block := func(cand PairedArm) (Block, error) {
		var blk Block
		for _, s := range [...]struct {
			arm PairedArm
			dst *float64
		}{{a, &blk.A1}, {cand, &blk.B1}, {cand, &blk.B2}, {a, &blk.A2}} {
			if err := ctx.Err(); err != nil {
				return blk, err
			}
			t, err := s.arm.Time(ctx)
			if err != nil {
				return blk, err
			}
			*s.dst = t
		}
		return blk, nil
	}
	for i := range max(p.Pairs, p.AA) {
		// Even rounds run A/B first, odd rounds A/A first.
		for j := range 2 {
			switch {
			case (i+j)%2 == 0 && i < p.Pairs:
				blk, err := block(b)
				if err != nil {
					return r, fmt.Errorf("run: A/B block %d: %w", i, err)
				}
				r.AB = append(r.AB, blk)
			case (i+j)%2 == 1 && i < p.AA:
				blk, err := block(a)
				if err != nil {
					return r, fmt.Errorf("run: A/A block %d: %w", i, err)
				}
				r.AA = append(r.AA, blk)
			}
		}
	}
	v, err := Judge(r.AB, r.AA, p.Alpha)
	if err != nil {
		return r, fmt.Errorf("run: %w", err)
	}
	r.Verdict = v
	if err := v.CheckResolution(p.Tick); err != nil {
		r.Outcome, r.Reason = NoClaim, "effect below timer resolution"
		return r, err
	}
	return r, nil
}
