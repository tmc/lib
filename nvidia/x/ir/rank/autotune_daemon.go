package rank

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
)

// ErrSpillDisqualified reports a candidate whose compiled kernel spills
// registers to local memory. Such candidates are never selected.
var ErrSpillDisqualified = errors.New("autotune: candidate spills registers")

// ErrNumericalDrift reports a candidate whose outputs disagree with the
// serving kernel's. Such candidates are never selected.
var ErrNumericalDrift = errors.New("autotune: candidate output drifts from serving kernel")

// ErrTokenTrajectoryDrift reports a candidate whose greedy token-ID trajectory
// diverges from the serving kernel's on frozen prompts.
var ErrTokenTrajectoryDrift = errors.New("autotune: candidate greedy token trajectory drifts from serving kernel")

// ErrThrottled reports that a maintenance step was deferred by the bandwidth
// or utilization throttle gate.
var ErrThrottled = errors.New("autotune: daemon step throttled")

// A ThrottleGate reports whether background profiling and hot-swap maintenance
// may proceed without disturbing active serving traffic.
type ThrottleGate interface {
	Allow() bool
}

// ThrottleFunc adapts a function to a [ThrottleGate].
type ThrottleFunc func() bool

// Allow calls f().
func (f ThrottleFunc) Allow() bool { return f() }

// A TuneVariant is a compiled schedule candidate.
type TuneVariant struct {
	Candidate ScheduleCandidate
	Source    hotswap.Source // the kernel source the variant was compiled from
	PTX       string
	Cubin     []byte

	// SpillStores and SpillLoads count local-memory STL and LDL
	// instructions in the entry function's SASS, as found by the Builder.
	SpillStores, SpillLoads int
}

// ProfileObservation is one sampled run of a variant.
type ProfileObservation struct {
	MedianUS float64 // positive finite median; must be representable as nonzero uint64 nanoseconds

	// SamplesUS holds the launch times the median was taken over, in
	// the order they ran, when the collector keeps them. A collector
	// that reports only a median leaves it nil.
	SamplesUS []float64

	Metrics RangeMetrics // register count and local-memory spill bytes

	// Sampling reports what PC sampling returned for the run, when the
	// collector counts it.
	Sampling SamplingCounts
}

// SamplingCounts describes the PC samples behind a [StallHistogram].
// Total, NonUser and Dropped are the sampler's own totals. Records is
// the number of PC records it returned, of which Entry named the
// sampled function, Unnamed had no function name and Other named a
// different function. Only Entry records reach the histogram.
type SamplingCounts struct {
	Total, NonUser, Dropped        uint64
	Records, Entry, Unnamed, Other int
}

// A Builder emits and compiles a variant for a schedule candidate.
type Builder interface {
	Build(ctx context.Context, c ScheduleCandidate) (TuneVariant, error)
}

// A LiveCollector launches a variant iters times under CUPTI PC sampling
// and range profiling.
type LiveCollector interface {
	SampleKernel(ctx context.Context, v TuneVariant, iters int) (ProfileObservation, StallHistogram, error)
}

// A Preloader is a [LiveCollector] that can load a generation of variants
// before it samples any of them. The variants stay loaded, and SampleKernel
// uses the loaded code, until release is called.
type Preloader interface {
	Preload(ctx context.Context, vs []TuneVariant) (release func() error, err error)
}

// An Agreement compares a candidate variant's outputs with the serving
// variant's and returns an error if they differ beyond tolerance.
type Agreement interface {
	Agree(ctx context.Context, serving, candidate TuneVariant) error
}

// A Swapper publishes a variant as the serving kernel. Publication must be
// atomic with respect to in-flight launches.
type Swapper interface {
	Swap(ctx context.Context, v TuneVariant) error
}

// ServiceSwapper publishes variants through a [cudahotswap.Service] (or
// anything with its Push method) under the kernel name Name. The service
// runs its own compile, replay and correctness checks before publishing.
type ServiceSwapper struct {
	Service interface {
		Push(ctx context.Context, name string, source hotswap.Source, label string) (*hotswap.PushResult, error)
	}
	Name string
}

// Swap pushes v's source and reports an error unless the service
// published it.
func (s ServiceSwapper) Swap(ctx context.Context, v TuneVariant) error {
	r, err := s.Service.Push(ctx, s.Name, v.Source, v.Candidate.Name)
	if err != nil {
		return fmt.Errorf("swap %s: %w", v.Candidate.Name, err)
	}
	if r == nil || !r.Published {
		return fmt.Errorf("swap %s: service did not publish the candidate", v.Candidate.Name)
	}
	return nil
}

// DaemonConfig configures a [Daemon].
type DaemonConfig struct {
	Twin              HardwareTwin
	ShapeKey          string        // the workload the candidates implement, e.g. a graph hash
	MaxTrials         int           // candidates sampled per Step; default 2
	Iters             int           // launches per sample; default 20
	ImproveFloor      float64       // fractional speedup required to swap; default 0.03
	TieMargin         float64       // candidates this close to the fastest are tied; default 0.03, negative for none; see Step
	SampleInterval    time.Duration // time between steps in Run; default 1s
	Builder           Builder
	Agreement         Agreement                                                       // nil skips the numerical agreement check
	TokenAgree        func(ctx context.Context, serving, candidate TuneVariant) error // nil skips the pre-exposure greedy token-ID gate
	Swapper           Swapper                                                         // nil records the winner without publishing it
	NewEpochCollector func() (LiveCollector, io.Closer, error)                        // optional factory creating an isolated per-step profiling collector closed before Swap
	Throttle          func() bool                                                     // optional gate; returning false defers Step with ErrThrottled
	ThrottleGate      ThrottleGate                                                    // optional gate interface; Allow() == false defers Step with ErrThrottled

	// Predict, when set, orders the candidates not yet measured by the
	// time it returns, lowest first, in place of
	// [ScheduleWeights.Predict]. A candidate it returns an error for is
	// tried after every candidate it prices. Ties, and the candidates it
	// declines, are ordered by the weights. See [KernelrankPredict].
	Predict func(c ScheduleCandidate) (us float64, err error)
}

// A Trial is one candidate sampled by [Daemon.Step].
type Trial struct {
	Candidate   ScheduleCandidate
	Observation ProfileObservation
	Stalls      StallHistogram
	Err         error // nonnil if the candidate was disqualified
	StallErr    error // wraps ErrNoStallSamples: timed, but the weights learned nothing from it
	FeedbackErr error // model feedback failed; does not disqualify a valid measured winner
}

// DefaultTieMargin is the default [DaemonConfig.TieMargin]. In the three
// captures in testdata, three processes of this package's native
// qualification on a GB10 on 2026-11-12, a candidate's 20-launch median
// was within 2.5% of its median over the processes in 23 of 24 trials (the
// other was disturbed and 11.8% high), and the two fastest candidates,
// whose medians agree to 0.4%, each won. It is one device and one kernel.
const DefaultTieMargin = 0.03

// DefaultImproveFloor is the default [DaemonConfig.ImproveFloor]. It is
// [DefaultTieMargin], so that a swap needs more than the difference the
// daemon already treats as a tie.
const DefaultImproveFloor = DefaultTieMargin

// ErrNoStallSamples reports a trial whose stall histogram is empty. The
// candidate's time stands, but neither [ScheduleWeights.Refine] nor the
// daemon's [OnlineCostModel] was given the histogram: an empty one would
// pass for a candidate that never stalls.
var ErrNoStallSamples = errors.New("autotune: no stall samples")

// Unsampled returns the names of the step's trials that were timed and
// have no stall samples, in trial order.
func (r StepResult) Unsampled() []string {
	var names []string
	for _, t := range r.Trials {
		if t.StallErr != nil {
			names = append(names, t.Candidate.Name)
		}
	}
	return names
}

// A StepResult reports one [Daemon.Step].
type StepResult struct {
	Trials            []Trial
	Winner            ScheduleCandidate // of the qualified candidates within TieMargin of the fastest, the one with the lowest analytical cost
	WinnerUS          float64
	BaselineUS        float64 // measured latency of the analytical model's choice
	Speedup           float64 // BaselineUS / WinnerUS
	Serving           ScheduleCandidate
	Swapped           bool
	TokenRejectReason string
	Weights           ScheduleWeights
}

type measurement struct {
	variant TuneVariant
	obs     ProfileObservation // of the latest trial
	stalls  StallHistogram
	err     error

	// samples holds every launch time reported for the candidate, over
	// all its trials, in microseconds; a trial that reports only a
	// median contributes the median.
	samples []float64
}

// A Daemon runs the closed loop: rank candidates by stall-directed
// weights, compile and sample the best untried ones, reject spilling or
// drifting variants, refine the weights from their stall histograms, and
// swap the serving kernel when a candidate beats it by ImproveFloor.
//
// The loop logic runs on the host; compiling, sampling, agreement and
// swapping are delegated to the configured interfaces, which on a GPU are
// backed by NVRTC, CUPTI and cudahotswap.
type Daemon struct {
	cfg       DaemonConfig
	collector LiveCollector

	mu       sync.Mutex
	weights  ScheduleWeights
	model    *OnlineCostModel
	measured map[string]*measurement
	prebuilt map[string]prebuilt // built for a preload, not yet tried
	releases []func() error      // unload preloaded generations
	serving  string
	warm     string // cached winner to sample first
}

type prebuilt struct {
	variant TuneVariant
	err     error
}

// NewDaemon returns a daemon sampling through collector (or cfg.NewEpochCollector).
func NewDaemon(cfg DaemonConfig, collector LiveCollector) (*Daemon, error) {
	if collector == nil && cfg.NewEpochCollector == nil {
		return nil, errors.New("new daemon: nil collector")
	}
	if cfg.Builder == nil {
		return nil, errors.New("new daemon: nil builder")
	}
	if cfg.MaxTrials <= 0 {
		cfg.MaxTrials = 2
	}
	if cfg.Iters <= 0 {
		cfg.Iters = 20
	}
	if cfg.ImproveFloor <= 0 {
		cfg.ImproveFloor = DefaultImproveFloor
	}
	if cfg.TieMargin == 0 {
		cfg.TieMargin = DefaultTieMargin
	}
	if cfg.SampleInterval <= 0 {
		cfg.SampleInterval = time.Second
	}
	return &Daemon{
		cfg:       cfg,
		collector: collector,
		model:     NewOnlineCostModel(),
		measured:  make(map[string]*measurement),
		prebuilt:  make(map[string]prebuilt),
	}, nil
}

// Close unloads every generation a [Preloader] collector loaded for the
// daemon. The daemon must not be stepped after Close.
func (d *Daemon) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	var errs []error
	for _, release := range d.releases {
		errs = append(errs, release())
	}
	d.releases = nil
	return errors.Join(errs...)
}

// Weights returns the daemon's current schedule weights.
func (d *Daemon) Weights() ScheduleWeights {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.weights
}

// Model returns the online cost model the daemon records observations in.
func (d *Daemon) Model() *OnlineCostModel { return d.model }

// Step runs one closed-loop iteration over candidates. The first step
// samples the candidate with the lowest analytical cost, which is taken to
// be serving. Candidates that fail [ScheduleCandidate.Validate] are
// skipped. Step returns an error only if no candidate could be measured,
// or if a [Preloader] collector fails to preload.
//
// If the collector is a Preloader, Step first builds every valid
// unmeasured candidate and preloads, as one generation, those that built
// without spills; they stay loaded until [Daemon.Close]. On CUPTI 13.x
// with a GB10, loading a module into a context after PC sampling had been
// configured on it made a later enable fail (see package cuptipcsampling),
// while modules loaded before the first configuration did not. A later
// Step that brings new candidates loads them after sampling has been
// configured, so pass every candidate to the first Step and set MaxTrials
// to cover them.
//
// The winner is the fastest qualified candidate measured so far, unless
// others are within TieMargin of it: then it is the one of those with the
// lowest analytical cost, so that a difference inside run-to-run noise
// does not replace the analytical choice. See [DefaultTieMargin].
func (d *Daemon) Step(ctx context.Context, candidates []ScheduleCandidate) (res StepResult, err error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if (d.cfg.Throttle != nil && !d.cfg.Throttle()) || (d.cfg.ThrottleGate != nil && !d.cfg.ThrottleGate.Allow()) {
		return StepResult{}, ErrThrottled
	}
	var valid []ScheduleCandidate
	for _, c := range candidates {
		if c.Validate(d.cfg.Twin) == nil {
			valid = append(valid, c)
		}
	}
	if len(valid) == 0 {
		return StepResult{}, errors.New("daemon step: no valid candidates")
	}

	col := d.collector
	var epochRelease func() error
	var epochCloser io.Closer
	epochClosed := false
	closeEpoch := func() error {
		if epochClosed {
			return nil
		}
		epochClosed = true
		var errs []error
		if epochRelease != nil {
			errs = append(errs, epochRelease())
		}
		if epochCloser != nil {
			errs = append(errs, epochCloser.Close())
		}
		return errors.Join(errs...)
	}
	defer func() {
		err = errors.Join(err, closeEpoch())
	}()

	if d.cfg.NewEpochCollector != nil {
		var newErr error
		col, epochCloser, newErr = d.cfg.NewEpochCollector()
		if newErr != nil {
			return StepResult{}, fmt.Errorf("daemon step: %w", newErr)
		}
		if col == nil {
			return StepResult{}, errors.New("daemon step: nil epoch collector")
		}
		if p, ok := col.(Preloader); ok {
			epochRelease, err = d.preloadEpoch(ctx, p, valid)
			if err != nil {
				return StepResult{}, fmt.Errorf("daemon step: %w", err)
			}
		}
	} else if p, ok := col.(Preloader); ok {
		if err := d.preload(ctx, p, valid); err != nil {
			return StepResult{}, fmt.Errorf("daemon step: %w", err)
		}
	}

	baseline := slices.MinFunc(valid, func(a, b ScheduleCandidate) int {
		return cmp.Compare(a.AnalyticalCostUS, b.AnalyticalCostUS)
	})

	for range d.cfg.MaxTrials {
		c, ok := d.next(valid, baseline)
		if !ok {
			break
		}
		res.Trials = append(res.Trials, d.trialWith(ctx, col, c))
	}
	if len(res.Trials) == 0 && d.serving != "" {
		// Everything is measured: re-sample the serving kernel.
		res.Trials = append(res.Trials, d.trialWith(ctx, col, d.measured[d.serving].variant.Candidate))
	}
	// Close the ephemeral profiling collector before any live serving Swap.
	if err := closeEpoch(); err != nil {
		return res, fmt.Errorf("daemon step: close epoch collector: %w", err)
	}
	if d.serving == "" {
		if m := d.measured[baseline.Name]; m != nil && m.err == nil {
			d.serving = baseline.Name
		}
	}

	winner := ""
	for _, c := range valid {
		m := d.measured[c.Name]
		if m == nil || m.err != nil {
			continue
		}
		if winner == "" || m.obs.MedianUS < d.measured[winner].obs.MedianUS {
			winner = c.Name
		}
	}
	if winner != "" && d.cfg.TieMargin > 0 {
		// Among the candidates tied with the fastest, keep the one the
		// analytical model ranks first.
		limit := d.measured[winner].obs.MedianUS * (1 + d.cfg.TieMargin)
		for _, c := range valid {
			m := d.measured[c.Name]
			if m == nil || m.err != nil || m.obs.MedianUS > limit {
				continue
			}
			if c.AnalyticalCostUS < d.measured[winner].variant.Candidate.AnalyticalCostUS {
				winner = c.Name
			}
		}
	}
	if winner == "" {
		err := errors.Join(trialErrs(res.Trials)...)
		if err == nil {
			err = errors.New("no trials")
		}
		return res, fmt.Errorf("daemon step: no qualified candidate measured: %w", err)
	}
	if d.serving == "" {
		d.serving = winner
	}
	if winner != d.serving {
		cur, w := d.measured[d.serving], d.measured[winner]
		if w.obs.MedianUS < cur.obs.MedianUS*(1-d.cfg.ImproveFloor) {
			swapped, tokenReject, swapErr := d.swap(ctx, cur, w)
			if swapErr != nil {
				return res, swapErr
			}
			res.Swapped = swapped
			res.TokenRejectReason = tokenReject
		}
	}
	// Agreement or TokenAgree may have disqualified the winner.
	if d.measured[winner].err != nil {
		winner = d.serving
	}
	w := d.measured[winner]
	res.Winner, res.WinnerUS = w.variant.Candidate, w.obs.MedianUS
	if b := d.measured[baseline.Name]; b != nil && b.obs.MedianUS > 0 {
		res.BaselineUS = b.obs.MedianUS
		res.Speedup = b.obs.MedianUS / w.obs.MedianUS
	}
	res.Serving = d.measured[d.serving].variant.Candidate
	res.Weights = d.weights
	return res, nil
}

// next returns the next candidate to sample: the analytical baseline if
// unmeasured, else the unmeasured candidate with the lowest predicted cost
// under the configured predictor, or the current weights without one.
func (d *Daemon) next(valid []ScheduleCandidate, baseline ScheduleCandidate) (ScheduleCandidate, bool) {
	if d.measured[baseline.Name] == nil {
		return baseline, true
	}
	if d.warm != "" && d.measured[d.warm] == nil {
		if i := slices.IndexFunc(valid, func(c ScheduleCandidate) bool { return c.Name == d.warm }); i >= 0 {
			return valid[i], true
		}
	}
	var rest []ScheduleCandidate
	for _, c := range valid {
		if d.measured[c.Name] == nil {
			rest = append(rest, c)
		}
	}
	if len(rest) == 0 {
		return ScheduleCandidate{}, false
	}
	// priced[i] is the configured predictor's time for rest[i]; a
	// candidate it declines sorts after all it prices.
	priced := make(map[string]float64)
	if d.cfg.Predict != nil {
		for _, c := range rest {
			if us, err := d.cfg.Predict(c); err == nil && finite(us) && us > 0 {
				priced[c.Name] = us
			}
		}
	}
	return slices.MinFunc(rest, func(a, b ScheduleCandidate) int {
		pa, oka := priced[a.Name]
		pb, okb := priced[b.Name]
		switch {
		case oka != okb && oka:
			return -1
		case oka != okb:
			return 1
		}
		if c := cmp.Compare(pa, pb); c != 0 {
			return c
		}
		if c := cmp.Compare(d.weights.Predict(a), d.weights.Predict(b)); c != 0 {
			return c
		}
		return cmp.Compare(a.Name, b.Name)
	}), true
}

// preload builds every unmeasured candidate in valid and loads those that
// built without spills through p.
func (d *Daemon) preload(ctx context.Context, p Preloader, valid []ScheduleCandidate) error {
	var vs []TuneVariant
	for _, c := range valid {
		if d.measured[c.Name] != nil {
			continue
		}
		if _, ok := d.prebuilt[c.Name]; ok {
			continue
		}
		v, err := d.cfg.Builder.Build(ctx, c)
		d.prebuilt[c.Name] = prebuilt{v, err}
		if err == nil && v.SpillStores == 0 && v.SpillLoads == 0 {
			vs = append(vs, v)
		}
	}
	if len(vs) == 0 {
		return nil
	}
	release, err := p.Preload(ctx, vs)
	if err != nil {
		return fmt.Errorf("preload %d variants: %w", len(vs), err)
	}
	d.releases = append(d.releases, release)
	return nil
}

// preloadEpoch builds any unbuilt unmeasured candidates in valid and loads
// all unmeasured non-spilling variants into the ephemeral Preloader p.
func (d *Daemon) preloadEpoch(ctx context.Context, p Preloader, valid []ScheduleCandidate) (func() error, error) {
	var vs []TuneVariant
	for _, c := range valid {
		if d.measured[c.Name] != nil {
			continue
		}
		pb, ok := d.prebuilt[c.Name]
		if !ok {
			v, err := d.cfg.Builder.Build(ctx, c)
			pb = prebuilt{v, err}
			d.prebuilt[c.Name] = pb
		}
		if pb.err == nil && pb.variant.SpillStores == 0 && pb.variant.SpillLoads == 0 {
			vs = append(vs, pb.variant)
		}
	}
	if len(vs) == 0 && d.serving != "" {
		if m := d.measured[d.serving]; m != nil && m.err == nil {
			vs = append(vs, m.variant)
		}
	}
	if len(vs) == 0 {
		return nil, nil
	}
	release, err := p.Preload(ctx, vs)
	if err != nil {
		return nil, fmt.Errorf("preload %d variants: %w", len(vs), err)
	}
	return release, nil
}

// trialWith builds and samples c on col, records the observation and refines
// the weights. A candidate that fails to build, spills in SASS, or fails to
// sample is recorded as disqualified so it is not tried again.
func (d *Daemon) trialWith(ctx context.Context, col LiveCollector, c ScheduleCandidate) Trial {
	t := Trial{Candidate: c}
	fail := func(v TuneVariant, err error) Trial {
		t.Err = err
		d.measured[c.Name] = &measurement{variant: v, err: err}
		return t
	}
	var v TuneVariant
	var err error
	if pb, ok := d.prebuilt[c.Name]; ok {
		v, err = pb.variant, pb.err
		delete(d.prebuilt, c.Name)
	} else {
		v, err = d.cfg.Builder.Build(ctx, c)
	}
	if err != nil {
		return fail(TuneVariant{Candidate: c}, fmt.Errorf("build %s: %w", c.Name, err))
	}
	if v.SpillStores > 0 || v.SpillLoads > 0 {
		return fail(v, fmt.Errorf("%s: %d STL and %d LDL in SASS: %w", c.Name, v.SpillStores, v.SpillLoads, ErrSpillDisqualified))
	}
	obs, h, err := col.SampleKernel(ctx, v, d.cfg.Iters)
	if err != nil {
		return fail(v, fmt.Errorf("sample %s: %w", c.Name, err))
	}
	t.Observation, t.Stalls = obs, h
	m := &measurement{variant: v, obs: obs, stalls: h}
	if prev := d.measured[c.Name]; prev != nil && prev.err == nil {
		m.samples = prev.samples
	}
	ns := obs.MedianUS * 1000
	validTiming := finite(obs.MedianUS) && ns >= 1 && ns < math.Ldexp(1, 64)
	if obs.Metrics.LocalSpillLoadBytes > 0 || obs.Metrics.LocalSpillStoreBytes > 0 {
		m.err = fmt.Errorf("%s: %d bytes spilled, %d reloaded: %w", c.Name,
			obs.Metrics.LocalSpillStoreBytes, obs.Metrics.LocalSpillLoadBytes, ErrSpillDisqualified)
	} else if !validTiming {
		m.err = fmt.Errorf("%s: bad median %v us", c.Name, obs.MedianUS)
	}
	if m.err != nil {
		m.samples = nil
	} else if len(obs.SamplesUS) > 0 {
		m.samples = append(slices.Clip(m.samples), obs.SamplesUS...)
	} else {
		m.samples = append(slices.Clip(m.samples), obs.MedianUS)
	}
	t.Err = m.err
	d.measured[c.Name] = m
	metrics := obs.Metrics
	metrics.DurationNS = 0
	if validTiming {
		metrics.DurationNS = uint64(ns)
	}
	if h.TotalSamples == 0 {
		n := obs.Sampling
		t.StallErr = fmt.Errorf("%s: %w: sampler counted %d samples, %d of them non-user, in %d PC records",
			c.Name, ErrNoStallSamples, n.Total, n.NonUser, n.Records)
		return t
	}
	if err := d.model.RecordObservation(d.cfg.ShapeKey, c, h.StallProfile(), metrics); err != nil {
		t.FeedbackErr = fmt.Errorf("record feedback %s: %w", c.Name, err)
	}
	d.weights = d.weights.Refine(d.cfg.Twin, c, h)
	return t
}

// swap checks numerical agreement and pre-exposure token-ID agreement before
// publishing w in place of cur.
func (d *Daemon) swap(ctx context.Context, cur, w *measurement) (swapped bool, tokenReject string, err error) {
	if d.cfg.Agreement != nil {
		if err := d.cfg.Agreement.Agree(ctx, cur.variant, w.variant); err != nil {
			w.err = fmt.Errorf("%s: %w: %w", w.variant.Candidate.Name, ErrNumericalDrift, err)
			return false, "", nil
		}
	}
	if d.cfg.TokenAgree != nil {
		if err := d.cfg.TokenAgree(ctx, cur.variant, w.variant); err != nil {
			w.err = fmt.Errorf("%s: %w: %w", w.variant.Candidate.Name, ErrTokenTrajectoryDrift, err)
			return false, err.Error(), nil
		}
	}
	if d.cfg.Swapper != nil {
		if err := d.cfg.Swapper.Swap(ctx, w.variant); err != nil {
			return false, "", fmt.Errorf("daemon step: %w", err)
		}
	}
	d.serving = w.variant.Candidate.Name
	return true, "", nil
}

// Run calls Step every SampleInterval until ctx is done, sending each
// result to results if it is not nil. It returns ctx's error, or the first
// non-throttled Step error.
func (d *Daemon) Run(ctx context.Context, candidates []ScheduleCandidate, results chan<- StepResult) error {
	tick := time.NewTicker(d.cfg.SampleInterval)
	defer tick.Stop()
	for {
		res, err := d.Step(ctx, candidates)
		if errors.Is(err, ErrThrottled) {
			select {
			case <-tick.C:
				continue
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		if err != nil {
			return err
		}
		if results != nil {
			select {
			case results <- res:
			case <-ctx.Done():
				return ctx.Err()
			}
		}
		select {
		case <-tick.C:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

func trialErrs(ts []Trial) []error {
	var errs []error
	for _, t := range ts {
		if t.Err != nil {
			errs = append(errs, t.Err)
		}
	}
	return errs
}
