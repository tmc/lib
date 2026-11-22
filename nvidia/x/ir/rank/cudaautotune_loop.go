package rank

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// ErrOutputMismatch reports a candidate whose output digest differs from
// the incumbent's.
var ErrOutputMismatch = errors.New("cudaautotune: output differs from incumbent")

// A Build is one compiled configuration, ready to run.
type Build struct {
	// Compiled holds the build's ptxas -v report and launch block sizes,
	// for [ResourceGate].
	Compiled

	// Output is a digest of what the build computes on a fixed check
	// input. A candidate must match the incumbent exactly; an evaluator
	// that tolerates rounding digests rounded outputs.
	Output string

	// Arms times the build on each bench. Times are in nanoseconds.
	Arms map[string]timing.PairedArm

	// Close releases the build, if not nil.
	Close func() error
}

func (b *Build) close() error {
	if b == nil || b.Close == nil {
		return nil
	}
	return b.Close()
}

// An Evaluator compiles and loads a configuration's sources.
type LoopEvaluator interface {
	Build(ctx context.Context, c Config, src Sources) (*Build, error)
}

// A Stage is how far a candidate got in a round.
type Stage string

const (
	StageCheck     Stage = "check"     // refused by Space.Check or an edit
	StageBuild     Stage = "build"     // the evaluator failed
	StageResources Stage = "resources" // refused by ResourceGate
	StageOutput    Stage = "output"    // output digest differs
	StageScreen    Stage = "screen"    // screened; see Screen
	StageConfirm   Stage = "confirm"   // confirmed by pairedtiming.Run; see Confirm
)

// A Result is what a round learned about one candidate.
type Result struct {
	Neighbor
	SourceDigest string           `json:"source_sha256,omitempty"`
	Stage        Stage            `json:"stage"`
	Err          error            `json:"-"`
	Resources    []ResourceChange `json:"resources,omitempty"`
	Report       *ptx.Report      `json:"-"`

	// Screen is the screen's suite score over the candidate's benches,
	// with Speedup above 1 when the candidate looked faster.
	Screen *timing.Scored `json:"screen,omitempty"`

	// Confirm holds pairedtiming's report per bench.
	Confirm map[string]timing.Report `json:"confirm,omitempty"`

	// Promoted reports that the confirmation found the candidate Faster
	// on some bench and Slower on none.
	Promoted bool `json:"promoted"`
}

// A RoundResult is one round of a [Loop].
type RoundResult struct {
	Incumbent       Config
	IncumbentDigest string
	IncumbentReport *ptx.Report
	Next            Config // Incumbent, or the promoted candidate
	Results         []Result
}

// Promoted returns the promoted result, or nil.
func (r *RoundResult) Promoted() *Result {
	for i := range r.Results {
		if r.Results[i].Promoted {
			return &r.Results[i]
		}
	}
	return nil
}

// A Loop searches a [Space] by rounds of neighbors.
//
// A round builds the incumbent and every neighbor. A neighbor is refused
// if it fails the space's rules or an anchor, fails to build, fails
// [ResourceGate] against the incumbent, or computes a different output.
// The rest are screened: ScreenBlocks ABBA blocks per bench the move can
// affect, scored by [pairedtiming.ScoreSeries]. A candidate whose screen
// speedup does not exceed ScreenMin goes no further. The screen is a
// filter, not a verdict: it decides which candidates are worth a
// confirmation, never which one wins.
//
// Up to MaxConfirm survivors, best screen first, are confirmed with
// [pairedtiming.Run] under the Confirm plan on each of their benches. The
// first whose verdicts include [pairedtiming.Faster] and no
// [pairedtiming.Slower] is promoted and becomes the next incumbent.
type Loop struct {
	Space   *Space
	Base    Sources
	Eval    LoopEvaluator
	Benches []string // bench names; each Build must have an arm for each

	Arch string // ptxas target, such as "sm_121a"

	ScreenBlocks int     // default 3
	ScreenMin    float64 // default 1

	Confirm    timing.Plan // Pairs must be set
	MaxConfirm int         // default 2
}

// Round runs one round from inc. A refused or unpromoted candidate is not
// an error; an error is returned when the incumbent cannot be built, an
// arm fails, or ctx is done.
func (l *Loop) Round(ctx context.Context, inc Config) (*RoundResult, error) {
	if err := l.check(); err != nil {
		return nil, err
	}
	return l.round(ctx, inc, l.Space.Neighbors(inc))
}

// Sweep judges every configuration in cands against inc, which stays
// the incumbent for all of them. It applies the stages of [Loop.Round]
// (check, build, resources, output, screen, confirm), so a candidate is
// promoted only when [timing.Run] finds it Faster than inc on some bench
// and Slower on none: faster by more than the A/A floor measured in the
// same run. A configuration equal to inc is skipped, and a repeated one
// is judged once. Sweep confirms up to MaxConfirm survivors, best
// screen first, and stops at the first promotion; set MaxConfirm to
// len(cands) to give every survivor a confirmation.
func (l *Loop) Sweep(ctx context.Context, inc Config, cands []Config) (*RoundResult, error) {
	if err := l.check(); err != nil {
		return nil, err
	}
	seen := map[string]bool{inc.Key(): true}
	var ns []Neighbor
	for _, c := range cands {
		key := c.Key()
		if seen[key] {
			continue
		}
		seen[key] = true
		var moved []string
		for _, k := range l.Space.Knobs {
			if c[k.Name] != inc[k.Name] {
				moved = append(moved, k.Name)
			}
		}
		ns = append(ns, Neighbor{Config: c, Moved: moved})
	}
	return l.round(ctx, inc, ns)
}

// check returns an error if l cannot run a round.
func (l *Loop) check() error {
	if l.Space == nil || l.Eval == nil || len(l.Benches) == 0 {
		return errors.New("knob round: Space, Eval and Benches are required")
	}
	if l.Confirm.Pairs <= 0 {
		return errors.New("knob round: Confirm.Pairs must be positive")
	}
	return nil
}

// round runs one round from inc over cands.
func (l *Loop) round(ctx context.Context, inc Config, cands []Neighbor) (rr *RoundResult, err error) {
	src, err := l.Space.Sources(l.Base, inc)
	if err != nil {
		return nil, fmt.Errorf("knob round: incumbent: %w", err)
	}
	ib, err := l.build(ctx, inc, src)
	if err != nil {
		return nil, fmt.Errorf("knob round: incumbent %s: %w", inc.Key(), err)
	}
	var open []*Build
	defer func() {
		errs := []error{err, ib.close()}
		for _, b := range open {
			errs = append(errs, b.close())
		}
		err = errors.Join(errs...)
	}()
	rr = &RoundResult{Incumbent: inc, IncumbentDigest: src.Digest(), IncumbentReport: ib.Report, Next: inc}

	builds := make(map[int]*Build)
	for _, cand := range cands {
		r := Result{Neighbor: cand, Stage: StageCheck}
		b, err := l.prepare(ctx, ib, &r)
		if err != nil {
			return rr, err
		}
		rr.Results = append(rr.Results, r)
		if b != nil {
			builds[len(rr.Results)-1] = b
			open = append(open, b)
		}
	}

	var survivors []int
	for i := range rr.Results {
		b, ok := builds[i]
		if !ok {
			continue
		}
		r := &rr.Results[i]
		r.Stage = StageScreen
		sc, err := l.screen(ctx, ib, b, l.Space.benches(r.Moved, l.Benches))
		if err != nil {
			return rr, fmt.Errorf("knob round: screen %s: %w", r.Config.Key(), err)
		}
		r.Screen = &sc
		if sc.Speedup > l.screenMin() {
			survivors = append(survivors, i)
		}
	}
	slices.SortFunc(survivors, func(a, b int) int {
		return cmp.Or(
			cmp.Compare(rr.Results[b].Screen.Speedup, rr.Results[a].Screen.Speedup),
			cmp.Compare(a, b))
	})
	if len(survivors) > l.maxConfirm() {
		survivors = survivors[:l.maxConfirm()]
	}
	for _, i := range survivors {
		r := &rr.Results[i]
		r.Stage = StageConfirm
		r.Confirm = make(map[string]timing.Report)
		faster, slower := false, false
		for _, bench := range l.Space.benches(r.Moved, l.Benches) {
			rep, err := timing.Run(ctx, ib.Arms[bench], builds[i].Arms[bench], l.Confirm)
			if err != nil && !errors.Is(err, timing.ErrBelowResolution) {
				return rr, fmt.Errorf("knob round: confirm %s on %s: %w", r.Config.Key(), bench, err)
			}
			r.Confirm[bench] = rep
			faster = faster || rep.Outcome == timing.Faster
			slower = slower || rep.Outcome == timing.Slower
		}
		if faster && !slower {
			r.Promoted = true
			rr.Next = r.Config
			break
		}
	}
	return rr, nil
}

// prepare takes r through check, build, resources and output. It returns
// the build if r passed them all, and an error only if ctx is done.
func (l *Loop) prepare(ctx context.Context, ib *Build, r *Result) (*Build, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	src, err := l.Space.Sources(l.Base, r.Config)
	if err != nil {
		r.Err = err
		return nil, nil
	}
	r.SourceDigest = src.Digest()
	r.Stage = StageBuild
	b, err := l.build(ctx, r.Config, src)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		r.Err = err
		return nil, nil
	}
	r.Report = b.Report
	r.Stage = StageResources
	r.Resources, err = ResourceGate(l.Arch, ib.Compiled, b.Compiled)
	if err != nil {
		r.Err = err
		return nil, b.close()
	}
	r.Stage = StageOutput
	if b.Output != ib.Output {
		r.Err = fmt.Errorf("%w: %s, incumbent %s", ErrOutputMismatch, b.Output, ib.Output)
		return nil, b.close()
	}
	return b, nil
}

func (l *Loop) build(ctx context.Context, c Config, src Sources) (*Build, error) {
	b, err := l.Eval.Build(ctx, c, src)
	if err != nil {
		return nil, err
	}
	if b.Report == nil {
		return nil, errors.Join(errors.New("build has no ptxas report"), b.close())
	}
	for _, name := range l.Benches {
		if b.Arms[name] == nil {
			return nil, errors.Join(fmt.Errorf("build has no arm for bench %s", name), b.close())
		}
	}
	return b, nil
}

func (l *Loop) screen(ctx context.Context, ib, cb *Build, benches []string) (timing.Scored, error) {
	var series []timing.Series
	for _, bench := range benches {
		a, b := ib.Arms[bench], cb.Arms[bench]
		s := timing.Series{Name: bench, Load: bench, Weight: 1}
		for range l.screenBlocks() {
			var blk timing.Block
			for _, step := range []struct {
				arm timing.PairedArm
				dst *float64
			}{{a, &blk.A1}, {b, &blk.B1}, {b, &blk.B2}, {a, &blk.A2}} {
				t, err := step.arm.Time(ctx)
				if err != nil {
					return timing.Scored{}, err
				}
				*step.dst = t
			}
			s.Blocks = append(s.Blocks, blk)
		}
		series = append(series, s)
	}
	sc, _, err := timing.ScoreSeries(series, timing.Geometric)
	return sc, err
}

func (l *Loop) screenBlocks() int { return cmp.Or(max(l.ScreenBlocks, 0), 3) }
func (l *Loop) screenMin() float64 {
	if l.ScreenMin > 0 {
		return l.ScreenMin
	}
	return 1
}
func (l *Loop) maxConfirm() int { return cmp.Or(max(l.MaxConfirm, 0), 2) }

// Search runs rounds from start until a round promotes nothing or rounds
// rounds have run, and returns them.
func (l *Loop) Search(ctx context.Context, start Config, rounds int) ([]*RoundResult, error) {
	var out []*RoundResult
	inc := start
	for range rounds {
		rr, err := l.Round(ctx, inc)
		if rr != nil {
			out = append(out, rr)
		}
		if err != nil {
			return out, err
		}
		if rr.Promoted() == nil {
			break
		}
		inc = rr.Next
	}
	return out, nil
}
