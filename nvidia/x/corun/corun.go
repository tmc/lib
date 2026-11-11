package corun

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/pairedtiming"
	"github.com/tmc/lib/nvidia/x/parity"
	"github.com/tmc/lib/nvidia/x/samplestat"
)

// A Foreground is the urgent work: one full serving step.
type Foreground interface {
	// Step runs one step and returns how long it took.
	Step(ctx context.Context) (float64, error)
	// WeightBytes returns the distinct weight bytes one step reads.
	WeightBytes() int64
}

// Work is what a background did over a window.
type Work struct {
	Units float64 // work done, in the background's own unit, such as FLOPs
	Time  float64 // the window's length, in the run's time unit
}

// Rate returns Units per unit of Time.
func (w Work) Rate() float64 { return w.Units / w.Time }

// A Background is work to run beside the foreground.
type Background interface {
	// Start begins the work, beside the foreground steps that follow.
	Start(ctx context.Context) error
	// Stop ends the work begun by Start and returns what it did.
	Stop(ctx context.Context) (Work, error)
	// Solo runs the work alone for one window and returns what it did.
	Solo(ctx context.Context) (Work, error)
}

// A GPU is one device's foreground and background.
type GPU struct {
	Name       string
	L2Bytes    int64 // the device's L2 cache size
	Foreground Foreground
	Background Background
}

// A Plan says how [Run] schedules and judges a co-run.
type Plan struct {
	Steps      int     // foreground steps per segment
	Warmup     int     // foreground steps run alone and discarded first
	Blocks     int     // ABBA blocks of alone (A) and together (B) segments
	AA         int     // A/A blocks; zero means Blocks
	Solo       int     // solo background windows; zero means Blocks
	Budget     float64 // on-time limit as a multiple of the alone p99; zero means 1.06
	L2Multiple float64 // least weight bytes per step, in L2 sizes; zero means 4
	Alpha      float64 // sign-test level; zero means 0.05
	Tick       float64 // timer resolution; zero skips the check
}

func (p Plan) norm() (Plan, error) {
	if p.Steps <= 0 || p.Blocks <= 0 || p.Warmup < 0 || p.AA < 0 || p.Solo < 0 {
		return p, fmt.Errorf("corun: need positive Steps and Blocks and non-negative Warmup, AA and Solo, have %d, %d, %d, %d, %d",
			p.Steps, p.Blocks, p.Warmup, p.AA, p.Solo)
	}
	if p.AA == 0 {
		p.AA = p.Blocks
	}
	if p.Solo == 0 {
		p.Solo = p.Blocks
	}
	if p.Budget == 0 {
		p.Budget = 1.06
	}
	if p.L2Multiple == 0 {
		p.L2Multiple = 4
	}
	if !(p.Budget >= 1) || !(p.L2Multiple >= 1) {
		return p, fmt.Errorf("corun: Budget %v and L2Multiple %v must be at least 1", p.Budget, p.L2Multiple)
	}
	return p, nil
}

// ErrL2Resident reports a foreground whose weights could stay in L2, so
// that timing it would measure the cache instead of the step.
var ErrL2Resident = errors.New("corun: foreground weights could stay in L2")

// CheckWeights returns an error wrapping [ErrL2Resident] unless g's
// foreground reads at least multiple times g's L2 size in distinct
// weights per step.
func CheckWeights(g GPU, multiple float64) error {
	if g.L2Bytes <= 0 {
		return fmt.Errorf("corun: gpu %s: L2 size %d not positive", g.Name, g.L2Bytes)
	}
	w := g.Foreground.WeightBytes()
	if float64(w) < multiple*float64(g.L2Bytes) {
		return fmt.Errorf("%w: gpu %s: %d weight bytes per step, need %g x %d L2 bytes",
			ErrL2Resident, g.Name, w, multiple, g.L2Bytes)
	}
	return nil
}

// A Metric is a statistic of the co-run with its A/A counterpart.
type Metric struct {
	Value float64 // the statistic of the co-run
	AA    float64 // the same statistic of the A/A blocks

	// Floor is the spread, over A/A blocks, of how far the statistic
	// lies from what an arm compared with itself should give: zero for
	// a relative change, one for attainment and worth.
	Floor parity.Spread
}

func (m Metric) format(pct bool) string {
	if pct {
		return fmt.Sprintf("%+.2f%% (A/A %+.2f%%, floor %.2f%% over %d)", 100*m.Value, 100*m.AA, 100*m.Floor.Max, m.Floor.N)
	}
	return fmt.Sprintf("%.3f (A/A %.3f, floor %.3f over %d)", m.Value, m.AA, m.Floor.Max, m.Floor.N)
}

// Stats summarizes a set of step times.
type Stats struct {
	P50, P99 float64
	N        int
}

func statsOf(x []float64) Stats {
	s := slices.Sorted(slices.Values(x))
	return Stats{P50: quantile(s, 0.5), P99: quantile(s, 0.99), N: len(s)}
}

// A GPUReport is one GPU's co-run, judged against its own alone steps.
type GPUReport struct {
	Name        string
	WeightBytes int64
	L2Bytes     int64

	Alone    Stats // alone steps of the A/B blocks
	Together Stats // together steps of the A/B blocks

	P50        Metric // Together.P50/Alone.P50 - 1
	P99        Metric // Together.P99/Alone.P99 - 1
	Attainment Metric // share of together steps at most Budget x Alone.P99
	Worth      Metric // Rate / SoloRate

	Rate     float64 // background rate beside the foreground
	SoloRate float64 // best background rate alone

	// Verdict judges the per-segment median step times with
	// [pairedtiming.Judge]: alone is the baseline, together the
	// candidate.
	Verdict pairedtiming.Verdict
}

func (r GPUReport) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "gpu %s: %d weight bytes per step (%.1f x L2)\n", r.Name, r.WeightBytes, float64(r.WeightBytes)/float64(r.L2Bytes))
	fmt.Fprintf(&b, "  alone    p50 %.4g p99 %.4g (%d steps)\n", r.Alone.P50, r.Alone.P99, r.Alone.N)
	fmt.Fprintf(&b, "  together p50 %.4g p99 %.4g (%d steps)\n", r.Together.P50, r.Together.P99, r.Together.N)
	fmt.Fprintf(&b, "  p50        %s\n", r.P50.format(true))
	fmt.Fprintf(&b, "  p99        %s\n", r.P99.format(true))
	fmt.Fprintf(&b, "  attainment %s\n", r.Attainment.format(false))
	fmt.Fprintf(&b, "  worth      %s: rate %.4g, best solo %.4g\n", r.Worth.format(false), r.Rate, r.SoloRate)
	fmt.Fprintf(&b, "  verdict    %v", r.Verdict.Outcome)
	if r.Verdict.Reason != "" {
		fmt.Fprintf(&b, " (%s)", r.Verdict.Reason)
	}
	fmt.Fprintf(&b, ": median delta %+.2f%%, A/A floor %.2f%%, sign p=%.3g\n", 100*r.Verdict.Delta, 100*r.Verdict.Floor, r.Verdict.P)
	return b.String()
}

// A Report holds one [GPUReport] per GPU, in the order given to [Run].
type Report struct {
	GPUs []GPUReport
}

func (r Report) String() string {
	var b strings.Builder
	for _, g := range r.GPUs {
		b.WriteString(g.String())
	}
	return b.String()
}

// Run co-runs each GPU's foreground and background under plan p and
// reports each GPU against its own alone baseline. It first checks every
// GPU with [CheckWeights].
//
// For each GPU in turn, Run takes p.Warmup alone steps, which it
// discards, and half of the p.Solo background windows, rounded up. It
// then runs [pairedtiming.Run] with an alone arm, p.Steps foreground
// steps, as the baseline and a together arm, the same with the
// background started before the first step and stopped after the last, as
// the candidate; each arm's sample is its segment's median step. The
// remaining solo windows follow.
//
// If a GPU's verdict is below p.Tick, Run still reports it and returns
// an error wrapping [pairedtiming.ErrBelowResolution]. Any other error
// stops the run.
func Run(ctx context.Context, p Plan, gpus ...GPU) (Report, error) {
	p, err := p.norm()
	if err != nil {
		return Report{}, err
	}
	if len(gpus) == 0 {
		return Report{}, errors.New("corun: no gpus")
	}
	for _, g := range gpus {
		if err := CheckWeights(g, p.L2Multiple); err != nil {
			return Report{}, err
		}
	}
	runs := make([]*gpuRun, len(gpus))
	var errs []error
	for i, g := range gpus {
		r, err := runGPU(ctx, g, p)
		if errors.Is(err, pairedtiming.ErrBelowResolution) {
			errs = append(errs, fmt.Errorf("corun: gpu %s: %w", g.Name, err))
		} else if err != nil {
			return Report{}, fmt.Errorf("corun: gpu %s: %w", g.Name, err)
		}
		runs[i] = r
	}
	var rep Report
	for i, g := range gpus {
		gr, err := report(g, runs[i], runs[i].alone, p)
		if err != nil {
			return Report{}, fmt.Errorf("corun: gpu %s: %w", g.Name, err)
		}
		rep.GPUs = append(rep.GPUs, gr)
	}
	return rep, errors.Join(errs...)
}

// A gpuRun is what one GPU's co-run recorded.
type gpuRun struct {
	alone, together []float64   // steps of the A/B blocks
	aaFirst         [][]float64 // per A/A block, steps in A1 and A2
	aaSecond        [][]float64 // per A/A block, steps in B1 and B2
	co              Work        // background work beside the foreground
	solo            []Work
	verdict         pairedtiming.Verdict
}

// A segment is one arm call's steps.
type segment struct {
	together bool
	steps    []float64
}

// An arm runs a segment of foreground steps, with the background beside
// them if together, and records it.
type arm struct {
	g        GPU
	steps    int
	together bool
	segs     *[]segment
	co       *Work
}

func (a *arm) Time(ctx context.Context) (float64, error) {
	if a.together {
		if err := a.g.Background.Start(ctx); err != nil {
			return 0, fmt.Errorf("start background: %w", err)
		}
	}
	steps := make([]float64, a.steps)
	for i := range steps {
		t, err := a.g.Foreground.Step(ctx)
		if err != nil {
			if a.together {
				a.g.Background.Stop(ctx)
			}
			return 0, fmt.Errorf("step: %w", err)
		}
		steps[i] = t
	}
	if a.together {
		w, err := a.g.Background.Stop(ctx)
		if err != nil {
			return 0, fmt.Errorf("stop background: %w", err)
		}
		a.co.Units += w.Units
		a.co.Time += w.Time
	}
	*a.segs = append(*a.segs, segment{a.together, steps})
	return samplestat.Median(slices.Sorted(slices.Values(steps))), nil
}

func runGPU(ctx context.Context, g GPU, p Plan) (*gpuRun, error) {
	r := new(gpuRun)
	for range p.Warmup {
		if _, err := g.Foreground.Step(ctx); err != nil {
			return nil, fmt.Errorf("warmup step: %w", err)
		}
	}
	solo := func(n int) error {
		for range n {
			w, err := g.Background.Solo(ctx)
			if err != nil {
				return fmt.Errorf("solo background: %w", err)
			}
			if !(w.Units >= 0 && w.Time > 0) {
				return fmt.Errorf("solo background: work %+v needs non-negative units and positive time", w)
			}
			r.solo = append(r.solo, w)
		}
		return nil
	}
	if err := solo((p.Solo + 1) / 2); err != nil {
		return nil, err
	}
	var segs []segment
	alone := &arm{g: g, steps: p.Steps, segs: &segs}
	together := &arm{g: g, steps: p.Steps, together: true, segs: &segs, co: &r.co}
	pr, runErr := pairedtiming.Run(ctx, alone, together, pairedtiming.Plan{
		Pairs: p.Blocks, AA: p.AA, Alpha: p.Alpha, Tick: p.Tick,
	})
	if runErr != nil && !errors.Is(runErr, pairedtiming.ErrBelowResolution) {
		return nil, runErr
	}
	r.verdict = pr.Verdict
	// pairedtiming times each block as four consecutive arm calls, A1,
	// B1, B2, A2, so a block is an A/B block when its second call ran
	// together.
	if len(segs) != 4*(len(pr.AB)+len(pr.AA)) {
		return nil, fmt.Errorf("recorded %d segments for %d A/B and %d A/A blocks", len(segs), len(pr.AB), len(pr.AA))
	}
	for blk := range slices.Chunk(segs, 4) {
		if blk[1].together {
			r.alone = slices.Concat(r.alone, blk[0].steps, blk[3].steps)
			r.together = slices.Concat(r.together, blk[1].steps, blk[2].steps)
			continue
		}
		r.aaFirst = append(r.aaFirst, slices.Concat(blk[0].steps, blk[3].steps))
		r.aaSecond = append(r.aaSecond, slices.Concat(blk[1].steps, blk[2].steps))
	}
	if err := solo(p.Solo / 2); err != nil {
		return nil, err
	}
	if !(r.co.Time > 0) {
		return nil, fmt.Errorf("background beside the foreground reported time %v", r.co.Time)
	}
	return r, runErr
}

// report judges r against alone, the alone steps that set the baseline.
func report(g GPU, r *gpuRun, alone []float64, p Plan) (GPUReport, error) {
	gr := GPUReport{
		Name:        g.Name,
		WeightBytes: g.Foreground.WeightBytes(),
		L2Bytes:     g.L2Bytes,
		Alone:       statsOf(alone),
		Together:    statsOf(r.together),
		Verdict:     r.verdict,
	}
	aaFirst, aaSecond := slices.Concat(r.aaFirst...), slices.Concat(r.aaSecond...)
	first, second := statsOf(aaFirst), statsOf(aaSecond)
	var err error
	change := func(q func(Stats) float64) (Metric, error) {
		m := Metric{
			Value: q(gr.Together)/q(gr.Alone) - 1,
			AA:    q(second)/q(first) - 1,
		}
		dev := make([]float64, len(r.aaFirst))
		for i := range dev {
			dev[i] = q(statsOf(r.aaSecond[i]))/q(statsOf(r.aaFirst[i])) - 1
		}
		m.Floor, err = parity.SpreadOf(dev)
		return m, err
	}
	if gr.P50, err = change(func(s Stats) float64 { return s.P50 }); err != nil {
		return gr, fmt.Errorf("p50 floor: %w", err)
	}
	if gr.P99, err = change(func(s Stats) float64 { return s.P99 }); err != nil {
		return gr, fmt.Errorf("p99 floor: %w", err)
	}

	gr.Attainment = Metric{
		Value: onTime(r.together, p.Budget*gr.Alone.P99),
		AA:    onTime(aaSecond, p.Budget*first.P99),
	}
	dev := make([]float64, len(r.aaSecond))
	for i, s := range r.aaSecond {
		dev[i] = 1 - onTime(s, p.Budget*first.P99)
	}
	if gr.Attainment.Floor, err = parity.SpreadOf(dev); err != nil {
		return gr, fmt.Errorf("attainment floor: %w", err)
	}

	rates := make([]float64, len(r.solo))
	for i, w := range r.solo {
		rates[i] = w.Rate()
	}
	gr.SoloRate = slices.Max(rates)
	gr.Rate = r.co.Rate()
	if !(gr.SoloRate > 0) {
		return gr, fmt.Errorf("best solo background rate %v not positive", gr.SoloRate)
	}
	dev = make([]float64, len(rates))
	for i, x := range rates {
		rates[i] = x / gr.SoloRate
		dev[i] = 1 - rates[i]
	}
	gr.Worth = Metric{
		Value: gr.Rate / gr.SoloRate,
		AA:    samplestat.Median(slices.Sorted(slices.Values(rates))),
	}
	if gr.Worth.Floor, err = parity.SpreadOf(dev); err != nil {
		return gr, fmt.Errorf("worth floor: %w", err)
	}
	return gr, nil
}

// onTime returns the share of steps at most limit.
func onTime(steps []float64, limit float64) float64 {
	n := 0
	for _, t := range steps {
		if t <= limit {
			n++
		}
	}
	return float64(n) / float64(len(steps))
}

func quantile(sorted []float64, p float64) float64 {
	return samplestat.Quantile(sorted, p, samplestat.NearestRank)
}
