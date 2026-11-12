package cudasteprun

import (
	"cmp"
	"errors"
	"fmt"
	"io"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/pairedtiming"
	"github.com/tmc/lib/nvidia/x/samplestat"
)

// A Mode is a way of issuing a step's launches.
type Mode int

const (
	// Queued launches every step directly and waits once, after the last.
	Queued Mode = iota

	// Read launches each step directly and then copies the step's Output
	// to the host, which waits for the step.
	Read

	// Graph replays each step as one CUDA graph and waits once.
	Graph

	// GraphRead replays each step as one CUDA graph and then copies the
	// step's Output to the host.
	GraphRead

	// Events launches directly and queues a device timestamp after every
	// launch, then waits once. It is the only mode that attributes device
	// time to classes, and the timestamps are extra host calls and stream
	// operations: its totals are not those of Queued.
	Events
)

var modeNames = [...]string{"queued", "read", "graph", "graph+read", "events"}

func (m Mode) String() string {
	if m < 0 || int(m) >= len(modeNames) {
		return fmt.Sprintf("Mode(%d)", int(m))
	}
	return modeNames[m]
}

func (m Mode) reads() bool { return m == Read || m == GraphRead }
func (m Mode) graph() bool { return m == Graph || m == GraphRead }

// A Config says how [Plan.Measure] samples a step.
type Config struct {
	// Modes are the modes to compare. Empty means Queued, Graph and Events,
	// and Read and GraphRead as well if the step has an Output.
	Modes []Mode

	// Steps is how many times a sample runs the step. Zero means 1.
	Steps int

	// Rounds is the number of measured rounds. A round runs the modes in
	// order and then in reverse order, so each mode is sampled twice a
	// round and a drift that is linear over the round cancels. Zero means
	// 10. Fewer than 6 rounds cannot support a claim: the sign test cannot
	// fall below 0.05.
	Rounds int

	// Warmup is the number of rounds run first and discarded. Zero means 1;
	// a negative value means none.
	Warmup int
}

// A Stat summarizes one quantity over a mode's samples. Quartiles are
// linearly interpolated ([samplestat.Linear]).
type Stat struct {
	Median, Q1, Q3, Min, Max time.Duration
}

// IQR returns the interquartile range.
func (s Stat) IQR() time.Duration { return s.Q3 - s.Q1 }

func (s Stat) String() string {
	return fmt.Sprintf("%v [%v, %v] (%v..%v)", s.Median, s.Q1, s.Q3, s.Min, s.Max)
}

// A ClassTime is the device time of one class in one sample.
type ClassTime struct {
	Class    string
	Launches int
	Time     time.Duration
}

// A ClassStat is the device time of one class across samples.
type ClassStat struct {
	Class    string
	Launches int // per sample
	Time     Stat
}

// A Partition divides one sample's device span among classes. The class
// times and Unattributed sum to Span exactly.
type Partition struct {
	Sample       int // index among the mode's measured samples
	Span         time.Duration
	Classes      []ClassTime
	Unattributed time.Duration
}

// Sum returns the class times plus Unattributed.
func (p Partition) Sum() time.Duration {
	sum := p.Unattributed
	for _, c := range p.Classes {
		sum += c.Time
	}
	return sum
}

// A ModeResult is what one mode measured. Every time is for one sample, which
// runs the step Report.Steps times.
type ModeResult struct {
	Mode    Mode
	Samples int

	// Device is the device span: the device time between a timestamp
	// queued before the sample's first operation and one queued after its
	// last. It includes time the device sat idle waiting for the host to
	// submit the next operation, and in the reading modes the copies.
	Device Stat

	// Wall is the host's clock from before the first submission until the
	// final wait returned.
	Wall Stat

	// Classes and Partition are set in Events mode only. A class's time is
	// the sum, over its launches, of the device time from the completion of
	// the previous launch to the completion of this one, so it includes any
	// time the device waited for the host to submit the launch. Medians of
	// classes do not sum to the median span; Partition is the one sample
	// with the median span, where the sum is exact.
	Classes   []ClassStat
	Partition *Partition

	// Unattributed says why Classes is empty in the other modes.
	Unattributed string
}

// A Comparison judges a mode's device span against a base mode's, by
// [pairedtiming.Judge]. Each round gives one block: the base's two samples
// and the mode's two, which the round's forward-then-reversed order places as
// A1, B1, B2, A2. The noise floor comes from control blocks: the base mode
// run a second time each round, in the same schedule, and compared with
// itself.
type Comparison struct {
	Base, Mode Mode

	// Diff is the median over rounds of the mode's mean span minus the
	// base's. It is negative when the mode is faster.
	Diff time.Duration

	// Verdict holds the relative difference, the sign test, the floor
	// measured from the control blocks, and the outcome. The outcome is
	// NoClaim, with a reason, unless the difference exceeds the largest
	// difference the base showed against itself and the sign test is below
	// 0.05; then neither mode has been shown to be faster. The floor is a
	// maximum, so one disturbed control sample withholds every claim made
	// against that base: measure on a device nothing else is using.
	Verdict pairedtiming.Verdict
}

// A Report is the result of [Plan.Measure].
type Report struct {
	Launches int // per step
	Steps    int // per sample
	Rounds   int
	Warmup   int // rounds discarded

	Modes []ModeResult

	// Comparisons holds each other mode against Queued, and GraphRead
	// against Read, when both were measured. Events against Queued is the
	// cost of the timestamps themselves.
	Comparisons []Comparison

	// Controls is the number of extra samples per round spent on running
	// a base mode against itself. They are in no ModeResult.
	Controls int
}

type sample struct {
	device, wall time.Duration
	launches     []time.Duration // Events mode: one interval per launch run
}

// Measure runs the plan's step in each configured mode and reports device and
// wall time per mode.
//
// The numbers describe the device and the moment they were taken on. Nothing
// here is a property of CUDA graphs or of a kernel in general, and a report
// from one device says nothing about another.
func (p *Plan) Measure(cfg Config) (*Report, error) {
	modes := slices.Clone(cfg.Modes)
	if len(modes) == 0 {
		modes = []Mode{Queued, Graph, Events}
		if p.step.Output.Bytes > 0 {
			modes = []Mode{Queued, Read, Graph, GraphRead, Events}
		}
	}
	seen := make(map[Mode]bool)
	var host []byte
	for _, m := range modes {
		if m < 0 || int(m) >= len(modeNames) {
			return nil, fmt.Errorf("cudasteprun: unknown mode %d", int(m))
		}
		if seen[m] {
			return nil, fmt.Errorf("cudasteprun: mode %v listed twice", m)
		}
		seen[m] = true
		if m.reads() {
			if err := checkBuffer(p.step.Output); err != nil {
				return nil, fmt.Errorf("cudasteprun: mode %v needs the step's output: %w", m, err)
			}
			host = make([]byte, p.step.Output.Bytes)
		}
		if m.graph() {
			if err := p.buildGraph(); err != nil {
				return nil, err
			}
		}
	}
	steps, rounds, warmup := cfg.Steps, cfg.Rounds, cfg.Warmup
	if steps == 0 {
		steps = 1
	}
	if rounds == 0 {
		rounds = 10
	}
	if warmup == 0 {
		warmup = 1
	}
	if warmup < 0 {
		warmup = 0
	}
	if steps < 0 || rounds < 0 {
		return nil, errors.New("cudasteprun: negative steps or rounds")
	}

	// An arm is a mode, or a second copy of a base mode that serves as its
	// control. Controls run next to their base.
	type arm struct {
		mode    Mode
		control bool
	}
	bases := map[Mode]bool{
		Queued: seen[Queued] && len(modes) > 1,
		Read:   seen[Read] && seen[GraphRead],
	}
	var order []arm
	for _, m := range modes {
		order = append(order, arm{mode: m})
		if bases[m] {
			order = append(order, arm{mode: m, control: true})
		}
	}
	controls := len(order) - len(modes)
	back := slices.Clone(order)
	slices.Reverse(back)
	order = append(order, back...)

	samples := make(map[arm][]sample)
	for r := range warmup + rounds {
		for _, a := range order {
			s, err := p.sample(a.mode, steps, host)
			if err != nil {
				return nil, fmt.Errorf("cudasteprun: mode %v: %w", a.mode, err)
			}
			if r >= warmup {
				samples[a] = append(samples[a], s)
			}
		}
	}

	rep := &Report{Launches: len(p.step.Launches), Steps: steps, Rounds: rounds, Warmup: warmup, Controls: 2 * controls}
	for _, m := range modes {
		rep.Modes = append(rep.Modes, p.summarize(m, samples[arm{mode: m}]))
	}
	compare := func(base, m Mode) {
		if base != m && bases[base] && seen[m] {
			rep.Comparisons = append(rep.Comparisons,
				comparison(base, m, samples[arm{mode: base}], samples[arm{mode: m}], samples[arm{mode: base, control: true}]))
		}
	}
	for _, m := range modes {
		compare(Queued, m)
	}
	compare(Read, GraphRead)
	return rep, nil
}

// sample runs the step steps times in mode m and times it.
func (p *Plan) sample(m Mode, steps int, host []byte) (sample, error) {
	dev, launches := p.dev, p.step.Launches
	if err := dev.Wait(); err != nil {
		return sample{}, fmt.Errorf("wait for idle: %w", err)
	}
	t0 := dev.Clock()
	if err := dev.Stamp(0); err != nil {
		return sample{}, fmt.Errorf("stamp: %w", err)
	}
	last := 0
	for range steps {
		if m.graph() {
			if err := p.graph.Replay(); err != nil {
				return sample{}, fmt.Errorf("replay: %w", err)
			}
		} else {
			for i, l := range launches {
				if err := dev.Launch(l); err != nil {
					return sample{}, fmt.Errorf("launch %d (%s): %w", i, l.Class, err)
				}
				if m == Events {
					last++
					if err := dev.Stamp(last); err != nil {
						return sample{}, fmt.Errorf("stamp: %w", err)
					}
				}
			}
		}
		if m.reads() {
			if err := dev.Read(p.step.Output, host); err != nil {
				return sample{}, fmt.Errorf("read %s: %w", p.step.Output.Name, err)
			}
		}
	}
	if m != Events {
		last = 1
		if err := dev.Stamp(last); err != nil {
			return sample{}, fmt.Errorf("stamp: %w", err)
		}
	}
	if err := dev.Wait(); err != nil {
		return sample{}, fmt.Errorf("wait: %w", err)
	}
	s := sample{wall: dev.Clock() - t0}
	var err error
	if s.device, err = dev.Elapsed(0, last); err != nil {
		return sample{}, fmt.Errorf("elapsed: %w", err)
	}
	if m == Events {
		s.launches = make([]time.Duration, last)
		for k := range s.launches {
			if s.launches[k], err = dev.Elapsed(k, k+1); err != nil {
				return sample{}, fmt.Errorf("elapsed: %w", err)
			}
		}
	}
	return s, nil
}

func stat(ds []time.Duration) Stat {
	if len(ds) == 0 {
		return Stat{}
	}
	s := slices.Clone(ds)
	slices.Sort(s)
	q := func(p float64) time.Duration {
		return time.Duration(samplestat.Quantile(s, p, samplestat.Linear))
	}
	return Stat{Median: q(0.5), Q1: q(0.25), Q3: q(0.75), Min: s[0], Max: s[len(s)-1]}
}

// classes returns the step's classes in order of first appearance and the
// number of launches of each.
func (p *Plan) classes() ([]string, map[string]int) {
	var names []string
	count := make(map[string]int)
	for _, l := range p.step.Launches {
		if count[l.Class] == 0 {
			names = append(names, l.Class)
		}
		count[l.Class]++
	}
	return names, count
}

func (p *Plan) summarize(m Mode, ss []sample) ModeResult {
	r := ModeResult{Mode: m, Samples: len(ss)}
	device := make([]time.Duration, len(ss))
	wall := make([]time.Duration, len(ss))
	for i, s := range ss {
		device[i], wall[i] = s.device, s.wall
	}
	r.Device, r.Wall = stat(device), stat(wall)
	switch {
	case m.graph():
		r.Unattributed = "a graph replay is timed as one envelope: its launches are not timed separately, which is not a measurement of zero"
		return r
	case m != Events:
		r.Unattributed = "no timestamps between launches in this mode"
		return r
	}
	if len(ss) == 0 {
		return r
	}

	names, count := p.classes()
	n := len(p.step.Launches)
	perClass := make(map[string][]time.Duration)
	for _, s := range ss {
		sum := make(map[string]time.Duration)
		for k, d := range s.launches {
			sum[p.step.Launches[k%n].Class] += d
		}
		for _, c := range names {
			perClass[c] = append(perClass[c], sum[c])
		}
	}
	steps := len(ss[0].launches) / n
	for _, c := range names {
		r.Classes = append(r.Classes, ClassStat{Class: c, Launches: count[c] * steps, Time: stat(perClass[c])})
	}

	// The partition is one real sample, the one whose span is the
	// nearest-rank median, so that its parts sum to its span.
	idx := make([]int, len(ss))
	for i := range idx {
		idx[i] = i
	}
	slices.SortStableFunc(idx, func(a, b int) int { return cmp.Compare(ss[a].device, ss[b].device) })
	mid := idx[(len(idx)-1)/2]
	part := &Partition{Sample: mid, Span: ss[mid].device, Unattributed: ss[mid].device}
	for _, c := range names {
		t := perClass[c][mid]
		part.Classes = append(part.Classes, ClassTime{Class: c, Launches: count[c] * steps, Time: t})
		part.Unattributed -= t
	}
	r.Partition = part
	return r
}

// blocks pairs the samples of a base and a candidate by round. Each has two
// samples a round, the first from the forward pass and the second from the
// reversed one.
func blocks(base, cand []sample) []pairedtiming.Block {
	var bs []pairedtiming.Block
	for i := 0; i+1 < len(base) && i+1 < len(cand); i += 2 {
		bs = append(bs, pairedtiming.Block{
			A1: float64(base[i].device), B1: float64(cand[i].device),
			B2: float64(cand[i+1].device), A2: float64(base[i+1].device),
		})
	}
	return bs
}

func comparison(base, m Mode, bs, ms, control []sample) Comparison {
	c := Comparison{Base: base, Mode: m}
	ab := blocks(bs, ms)
	diffs := make([]time.Duration, len(ab))
	for i, b := range ab {
		diffs[i] = time.Duration((b.B1+b.B2)/2 - (b.A1+b.A2)/2)
	}
	c.Diff = stat(diffs).Median
	v, err := pairedtiming.Judge(ab, blocks(bs, control), 0.05)
	if err != nil {
		v = pairedtiming.Verdict{Outcome: pairedtiming.NoClaim, Reason: err.Error()}
	}
	c.Verdict = v
	return c
}

// Mode returns the result for m, or nil if m was not measured.
func (r *Report) Mode(m Mode) *ModeResult {
	for i := range r.Modes {
		if r.Modes[i].Mode == m {
			return &r.Modes[i]
		}
	}
	return nil
}

// WriteText writes the report as text, with the denominator of every number.
func (r *Report) WriteText(w io.Writer) error {
	var err error
	printf := func(format string, args ...any) {
		if err == nil {
			_, err = fmt.Fprintf(w, format, args...)
		}
	}
	printf("step of %d launches; a sample runs it %d times; %d rounds of each mode forward then reversed, after %d discarded warm-up rounds; %d control samples a round\n",
		r.Launches, r.Steps, r.Rounds, r.Warmup, r.Controls)
	printf("times are per sample, as median [q1, q3] (min..max), quartiles linearly interpolated\n")
	printf("device = between device timestamps queued before the first and after the last operation; wall = host clock from first submission to the end of the final wait\n")
	for _, m := range r.Modes {
		printf("%-10s n=%d\n\tdevice %v\n\twall   %v\n", m.Mode, m.Samples, m.Device, m.Wall)
	}
	for _, m := range r.Modes {
		if m.Partition == nil {
			if m.Unattributed != "" {
				printf("%s: no class attribution: %s\n", m.Mode, m.Unattributed)
			}
			continue
		}
		p := m.Partition
		printf("%s: device time by class; a launch's time runs from the previous launch's completion to its own, so it includes the wait for the host to submit it\n", m.Mode)
		printf("\tsample %d of %d (median span): span %v =", p.Sample, m.Samples, p.Span)
		for _, c := range p.Classes {
			printf(" %s[%d launches] %v +", c.Class, c.Launches, c.Time)
		}
		printf(" unattributed %v (sum %v)\n", p.Unattributed, p.Sum())
		printf("\tacross the %d samples (class medians do not sum to the median span):\n", m.Samples)
		for _, c := range m.Classes {
			printf("\t%-12s %d launches  %v\n", c.Class, c.Launches, c.Time)
		}
	}
	for _, c := range r.Comparisons {
		v := c.Verdict
		outcome := v.Outcome.String()
		if v.Reason != "" {
			outcome += " (" + v.Reason + "): neither mode is shown faster"
		}
		printf("%s against %s, device span paired by round: median difference %v (%+.2f%%), faster in %d and slower in %d of %d rounds, sign test p=%.3g, largest %s-against-itself difference %.2f%% over %d control rounds: %s\n",
			c.Mode, c.Base, c.Diff, 100*v.Delta, v.Wins, v.Losses, v.Blocks, v.P, c.Base, 100*v.Floor, v.AA, outcome)
	}
	return err
}
