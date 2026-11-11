package corun

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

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

	// YieldBound, if set, is the longest a foreground step waits for the
	// background to leave an SM once asked, such as one block of
	// cudamega's background tile as cudamega.LookupBlockTime records it.
	// Run only reports it.
	YieldBound time.Duration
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

	// With Patience positive, a together step still running at the
	// deadline, Budget times the p99 of the warmup steps, stops the
	// background beneath it and counts as late whatever its time; the
	// background restarts before the next step, and Patience late steps
	// in a row end the segment. This measures a foreground that cannot
	// finish while the background holds SMs it needs, which would
	// otherwise wait for the background's whole budget.
	//
	// Patience is instrumentation: it bounds a measurement arm so that a
	// negative control ends and its misses are counted. It is not a
	// serving policy for when to co-run or preempt.
	Patience int
	Unit     time.Duration // wall time of one unit of step time; needed with Patience

	// Stamp, if set, is read just before and just after every
	// foreground step, in a clock of the caller's choosing, such as a
	// profiler's, so that the steps in [GPUReport.Steps] can be lined up
	// with other records.
	Stamp func() int64
}

func (p Plan) norm() (Plan, error) {
	if p.Steps <= 0 || p.Blocks <= 0 || p.Warmup < 0 || p.AA < 0 || p.Solo < 0 || p.Patience < 0 {
		return p, fmt.Errorf("corun: need positive Steps and Blocks and non-negative Warmup, AA, Solo and Patience, have %d, %d, %d, %d, %d, %d",
			p.Steps, p.Blocks, p.Warmup, p.AA, p.Solo, p.Patience)
	}
	if p.Patience > 0 && (p.Warmup == 0 || p.Unit <= 0) {
		return p, fmt.Errorf("corun: Patience needs warmup steps and a positive Unit, have %d and %v", p.Warmup, p.Unit)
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

// A StepRecord is one foreground step of an A/B block.
type StepRecord struct {
	Block    int     // A/B block, from 0
	Segment  int     // segment of the block, 0 to 3, in the order run
	Index    int     // step of the segment, from 0
	Together bool    // whether the background ran beside the segment
	Time     float64 // the step's time
	Late     bool    // see GPUReport.Late

	// Start and End are [Plan.Stamp] before and after the step; zero
	// without Stamp.
	Start, End int64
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

	// With [Plan.Patience] set, Deadline is the together steps' deadline
	// in the run's time unit, Late counts the together steps still
	// running at it, and Cut counts the together segments Patience ended.
	// Resident counts the together steps that ended before the background
	// beneath them had left, as every step that was not late did, and
	// Tail is the time from the background leaving to the end of each
	// late step. A foreground the background starves has Resident 0 and
	// a Tail like an alone step.
	Deadline  float64
	Late, Cut int
	Resident  int
	Tail      Stats

	// YieldBound is [GPU.YieldBound].
	YieldBound time.Duration

	// Verdict judges the per-segment median step times with
	// [pairedtiming.Judge]: alone is the baseline, together the
	// candidate.
	Verdict pairedtiming.Verdict

	// Steps are the steps of the A/B blocks, in the order run.
	Steps []StepRecord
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
	if r.Deadline > 0 {
		fmt.Fprintf(&b, "  deadline   %.4g: %d of %d together steps late, %d segments cut, %d ended with the background resident\n",
			r.Deadline, r.Late, r.Together.N, r.Cut, r.Resident)
		fmt.Fprintf(&b, "  tail       p50 %.4g p99 %.4g (%d late steps, from the background leaving)\n", r.Tail.P50, r.Tail.P99, r.Tail.N)
	}
	if r.YieldBound > 0 {
		fmt.Fprintf(&b, "  yield      at most %v, one measured background block\n", r.YieldBound)
	}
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
	late            []bool      // per together step, whether it was late
	tail            []float64   // per late step, see GPUReport.Tail
	deadline        float64     // see GPUReport.Deadline
	cut             int         // together segments Patience ended
	aaFirst         [][]float64 // per A/A block, steps in A1 and A2
	aaSecond        [][]float64 // per A/A block, steps in B1 and B2
	co              Work        // background work beside the foreground
	solo            []Work
	verdict         pairedtiming.Verdict
	steps           []StepRecord
}

// A segment is one arm call's steps.
type segment struct {
	together bool
	steps    []float64
	late     []bool    // per step, whether it was still running at the deadline
	tail     []float64 // per late step, from the background leaving to the step's end
	cut      bool      // whether Patience ended the segment
	start    []int64   // per step, Plan.Stamp before it, if set
	end      []int64   // per step, Plan.Stamp after it, if set
}

// An arm runs a segment of foreground steps, with the background beside
// them if together, and records it.
type arm struct {
	g        GPU
	steps    int
	together bool
	segs     *[]segment
	co       *Work

	deadline time.Duration // zero means none
	patience int
	unit     time.Duration // wall time of one unit of step time
	stamp    func() int64  // nil means none
}

func (a *arm) Time(ctx context.Context) (float64, error) {
	seg := segment{together: a.together}
	running := false
	stop := func() error {
		running = false
		w, err := a.g.Background.Stop(ctx)
		if err != nil {
			return fmt.Errorf("stop background: %w", err)
		}
		a.co.Units += w.Units
		a.co.Time += w.Time
		return nil
	}
	inRow := 0
	for range a.steps {
		if a.together && !running {
			if err := a.g.Background.Start(ctx); err != nil {
				return 0, fmt.Errorf("start background: %w", err)
			}
			running = true
		}
		if a.stamp != nil {
			seg.start = append(seg.start, a.stamp())
		}
		t, late, tail, err := a.step(ctx, running)
		if a.stamp != nil {
			seg.end = append(seg.end, a.stamp())
		}
		if late {
			running = false
			seg.tail = append(seg.tail, tail)
		}
		if err != nil {
			if running {
				a.g.Background.Stop(ctx)
			}
			return 0, err
		}
		seg.steps = append(seg.steps, t)
		if a.deadline > 0 && a.together {
			seg.late = append(seg.late, late)
		}
		if !late {
			inRow = 0
			continue
		}
		if inRow++; inRow == a.patience {
			seg.cut = true
			break
		}
	}
	if running {
		if err := stop(); err != nil {
			return 0, err
		}
	}
	*a.segs = append(*a.segs, seg)
	return samplestat.Median(slices.Sorted(slices.Values(seg.steps))), nil
}

// step runs one foreground step. If the background is running and a's
// deadline passes first, step stops the background so that the step can
// finish, and reports the step late, with the wall time from Stop
// returning, when the background has left, to the step's end, in units of
// step time. The tail is negative if the step ended first.
func (a *arm) step(ctx context.Context, running bool) (t float64, late bool, tail float64, err error) {
	if !running || a.deadline <= 0 {
		t, err = a.g.Foreground.Step(ctx)
		if err != nil {
			err = fmt.Errorf("step: %w", err)
		}
		return t, false, 0, err
	}
	var left time.Time
	stopped := make(chan error, 1)
	timer := time.AfterFunc(a.deadline, func() {
		w, err := a.g.Background.Stop(ctx)
		left = time.Now()
		if err == nil {
			a.co.Units += w.Units
			a.co.Time += w.Time
		}
		stopped <- err
	})
	t, err = a.g.Foreground.Step(ctx)
	end := time.Now()
	if !timer.Stop() {
		late = true
		if serr := <-stopped; serr != nil {
			err = errors.Join(err, fmt.Errorf("stop background at the deadline: %w", serr))
		}
		tail = float64(end.Sub(left)) / float64(a.unit)
	}
	if err != nil {
		err = fmt.Errorf("step: %w", err)
	}
	return t, late, tail, err
}

func runGPU(ctx context.Context, g GPU, p Plan) (*gpuRun, error) {
	r := new(gpuRun)
	warm := make([]float64, p.Warmup)
	for i := range warm {
		t, err := g.Foreground.Step(ctx)
		if err != nil {
			return nil, fmt.Errorf("warmup step: %w", err)
		}
		warm[i] = t
	}
	var deadline time.Duration
	if p.Patience > 0 {
		r.deadline = p.Budget * quantile(slices.Sorted(slices.Values(warm)), 0.99)
		if deadline = time.Duration(r.deadline * float64(p.Unit)); deadline <= 0 {
			return nil, fmt.Errorf("deadline %v from warmup steps %v not positive", deadline, warm)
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
	alone := &arm{g: g, steps: p.Steps, segs: &segs, stamp: p.Stamp}
	together := &arm{g: g, steps: p.Steps, together: true, segs: &segs, co: &r.co, deadline: deadline, patience: p.Patience, unit: p.Unit, stamp: p.Stamp}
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
	ab := 0
	for blk := range slices.Chunk(segs, 4) {
		if blk[1].together {
			for j, s := range blk {
				for i, t := range s.steps {
					rec := StepRecord{Block: ab, Segment: j, Index: i, Together: s.together, Time: t}
					if i < len(s.late) {
						rec.Late = s.late[i]
					}
					if i < len(s.start) {
						rec.Start, rec.End = s.start[i], s.end[i]
					}
					r.steps = append(r.steps, rec)
				}
			}
			ab++
			r.alone = slices.Concat(r.alone, blk[0].steps, blk[3].steps)
			r.together = slices.Concat(r.together, blk[1].steps, blk[2].steps)
			r.late = slices.Concat(r.late, blk[1].late, blk[2].late)
			r.tail = slices.Concat(r.tail, blk[1].tail, blk[2].tail)
			for _, s := range blk[1:3] {
				if s.cut {
					r.cut++
				}
			}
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
		Steps:       r.steps,
		Deadline:    r.deadline,
		Cut:         r.cut,
		Tail:        statsOf(r.tail),
		YieldBound:  g.YieldBound,
	}
	if r.deadline > 0 {
		gr.Resident = len(r.together)
		for _, l := range r.late {
			if l {
				gr.Late++
				gr.Resident--
			}
		}
		for _, d := range r.tail {
			if d < 0 {
				gr.Resident++
			}
		}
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
		Value: onTime(r.together, r.late, p.Budget*gr.Alone.P99),
		AA:    onTime(aaSecond, nil, p.Budget*first.P99),
	}
	dev := make([]float64, len(r.aaSecond))
	for i, s := range r.aaSecond {
		dev[i] = 1 - onTime(s, nil, p.Budget*first.P99)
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

// onTime returns the share of steps at most limit and not late, where
// late, if not empty, has one entry per step.
func onTime(steps []float64, late []bool, limit float64) float64 {
	n := 0
	for i, t := range steps {
		if t <= limit && (len(late) == 0 || !late[i]) {
			n++
		}
	}
	return float64(n) / float64(len(steps))
}

func quantile(sorted []float64, p float64) float64 {
	return samplestat.Quantile(sorted, p, samplestat.NearestRank)
}
