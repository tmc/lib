package main

import (
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"
)

// This file holds the parts of cudaprof delta that look past the mean steady
// decode step: whether two arms ran the same computation (output digests),
// how many launches each kernel makes per step (-census), and how cost moves
// with token position (-position-start).

// Computation verdicts.
const (
	computationSame      = "same computation"
	computationDifferent = "different computation"
	computationUnknown   = "unknown"
)

// DeltaComputation compares one arm's output digest with the first arm's.
type DeltaComputation struct {
	Base       string `json:"base"`
	Arm        string `json:"arm"`
	BaseDigest string `json:"base_digest,omitempty"`
	ArmDigest  string `json:"arm_digest,omitempty"`
	// Verdict is "same computation", "different computation" or "unknown".
	// A different computation's deltas are a change of work, not a speedup.
	Verdict string `json:"verdict"`
}

// parseArmValues parses ARM=VALUE flag values.
func parseArmValues(flagName string, values []string) (map[string]string, error) {
	out := make(map[string]string, len(values))
	for _, v := range values {
		arm, val, ok := strings.Cut(v, "=")
		arm, val = strings.TrimSpace(arm), strings.TrimSpace(val)
		if !ok || arm == "" || val == "" {
			return nil, fmt.Errorf("%s %q: want ARM=VALUE", flagName, v)
		}
		out[arm] = val
	}
	return out, nil
}

// parsePositionStarts parses -position-start values, ARM=N or N; the key ""
// holds the value for every arm.
func parsePositionStarts(values []string) (map[string]int, error) {
	out := make(map[string]int, len(values))
	for _, v := range values {
		arm, num, ok := strings.Cut(v, "=")
		if !ok {
			arm, num = "", v
		}
		n, err := strconv.Atoi(strings.TrimSpace(num))
		if err != nil || n < 0 {
			return nil, fmt.Errorf("-position-start %q: want ARM=N or N with N >= 0", v)
		}
		out[strings.TrimSpace(arm)] = n
	}
	return out, nil
}

// armDigest returns the output digest of arm's captures: the one they all
// recorded, or the -digest value for those that recorded none. Captures of
// one arm that recorded different digests are an error: they are not
// repeats of one computation.
func armDigest(arm *DeltaArm, flags map[string]string) (string, error) {
	flagged := flags[arm.Name]
	var digest string
	known := 0
	for _, r := range arm.RepeatRuns {
		d := r.OutputDigest
		if d == "" {
			d = flagged
		}
		if d == "" {
			continue
		}
		known++
		if digest != "" && d != digest {
			return "", fmt.Errorf("%s: captures record different output digests (%s and %s), so they are not repeats of one computation", arm.Name, digest, d)
		}
		digest = d
	}
	if known != len(arm.RepeatRuns) {
		return "", nil
	}
	return digest, nil
}

// buildComputation compares every arm's digest with the first arm's. It
// returns nil when no arm has a digest.
func buildComputation(arms []*DeltaArm) []DeltaComputation {
	have := false
	for _, a := range arms {
		have = have || a.OutputDigest != ""
	}
	if !have || len(arms) < 2 {
		return nil
	}
	base := arms[0]
	var out []DeltaComputation
	for _, a := range arms[1:] {
		c := DeltaComputation{Base: base.Name, Arm: a.Name, BaseDigest: base.OutputDigest, ArmDigest: a.OutputDigest, Verdict: computationUnknown}
		switch {
		case base.OutputDigest == "" || a.OutputDigest == "":
		case base.OutputDigest == a.OutputDigest:
			c.Verdict = computationSame
		default:
			c.Verdict = computationDifferent
		}
		out = append(out, c)
	}
	return out
}

func computationVerdict(r *DeltaReport, arm string) string {
	for _, c := range r.Computation {
		if c.Arm == arm {
			return c.Verdict
		}
	}
	return ""
}

// DeltaCensus is the launches per step of each kernel in each arm, counted
// over the steps the validity gates ran on.
type DeltaCensus struct {
	// Steps names each arm's step population and StepCount its size.
	Steps     map[string]string `json:"steps"`
	StepCount map[string]int    `json:"step_count"`
	// TokensPerStep is the mean token count of those steps, which turns
	// launches per step into launches per token.
	TokensPerStep map[string]float64 `json:"tokens_per_step"`
	Rows          []DeltaCensusRow   `json:"rows"`
}

// DeltaCensusRow is one kernel's launches per step. The first row, kernel
// "(all kernels)", is the total.
type DeltaCensusRow struct {
	Kernel       string             `json:"kernel"`
	Op           string             `json:"op"`
	PerStepByArm map[string]float64 `json:"per_step_by_arm"`
	// DeltasVsArm0 is the first arm's launches per step minus this arm's,
	// the sign convention of the decode table.
	DeltasVsArm0 map[string]float64 `json:"deltas_vs_arm0"`
}

const censusAll = "(all kernels)"

func buildCensus(arms []*DeltaArm) *DeltaCensus {
	c := &DeltaCensus{
		Steps:         make(map[string]string),
		StepCount:     make(map[string]int),
		TokensPerStep: make(map[string]float64),
	}
	rows := make(map[string]*DeltaCensusRow)
	row := func(name, op string) *DeltaCensusRow {
		r := rows[name]
		if r == nil {
			r = &DeltaCensusRow{Kernel: name, Op: op, PerStepByArm: make(map[string]float64), DeltasVsArm0: make(map[string]float64)}
			rows[name] = r
		}
		return r
	}
	row(censusAll, "")
	for _, a := range arms {
		if len(a.RepeatRuns) == 0 {
			continue
		}
		run := a.RepeatRuns[0]
		c.Steps[a.Name] = run.gateName
		c.StepCount[a.Name] = len(run.gate)
		if len(run.gate) == 0 {
			continue
		}
		n := float64(len(run.gate))
		var tokens, total int
		counts := make(map[string]int)
		ops := make(map[string]string)
		for _, s := range run.gate {
			tokens += s.Tokens
			for _, wr := range s.WinRecords {
				if wr.act.Subtype != "kernel" {
					continue
				}
				counts[wr.act.key]++
				total++
				if _, ok := ops[wr.act.key]; !ok {
					ops[wr.act.key] = wr.role
				}
			}
		}
		c.TokensPerStep[a.Name] = round2(float64(tokens) / n)
		row(censusAll, "").PerStepByArm[a.Name] = round2(float64(total) / n)
		for k, v := range counts {
			row(k, ops[k]).PerStepByArm[a.Name] = round2(float64(v) / n)
		}
	}
	base := arms[0].Name
	for _, r := range rows {
		for _, a := range arms[1:] {
			r.DeltasVsArm0[a.Name] = round2(r.PerStepByArm[base] - r.PerStepByArm[a.Name])
		}
		c.Rows = append(c.Rows, *r)
	}
	maxDelta := func(r DeltaCensusRow) float64 {
		var m float64
		for _, d := range r.DeltasVsArm0 {
			m = max(m, math.Abs(d))
		}
		return m
	}
	sort.Slice(c.Rows, func(i, j int) bool {
		a, b := c.Rows[i], c.Rows[j]
		if (a.Kernel == censusAll) != (b.Kernel == censusAll) {
			return a.Kernel == censusAll
		}
		if da, db := maxDelta(a), maxDelta(b); da != db {
			return da > db
		}
		if a.PerStepByArm[base] != b.PerStepByArm[base] {
			return a.PerStepByArm[base] > b.PerStepByArm[base]
		}
		return a.Kernel < b.Kernel
	})
	return c
}

// DeltaPositionReport is the position axis of every arm given a
// -position-start, and the comparison of each arm with the first at matched
// positions.
type DeltaPositionReport struct {
	Arms    map[string]*DeltaPositions `json:"arms"`
	Matched []DeltaMatchedSegment      `json:"matched,omitempty"`
}

// DeltaPositions is one arm's steps keyed by token position. A step's
// position is that of its first token: the -position-start value plus the
// tokens of every earlier step in the capture.
type DeltaPositions struct {
	Start int `json:"start"`
	// Error says why positions could not be assigned; the other fields are
	// then empty.
	Error      string                  `json:"error,omitempty"`
	Steps      []DeltaPositionStep     `json:"steps,omitempty"`
	Slopes     []DeltaPositionSlope    `json:"slopes,omitempty"`
	Boundaries []DeltaPositionBoundary `json:"boundaries,omitempty"`
}

// DeltaPositionStep is one step on the position axis.
type DeltaPositionStep struct {
	Step     int     `json:"step"`
	Position int     `json:"position"`
	Tokens   int     `json:"tokens"`
	Class    string  `json:"class"`
	WallUS   float64 `json:"wall_us"`
	BusyUS   float64 `json:"busy_us"`
	Launches int     `json:"launches"`
}

// DeltaPositionSlope is a least-squares fit of a kernel's device time per
// steady decode step against position. Kernel "(step busy)" fits the step's
// busy time.
type DeltaPositionSlope struct {
	Kernel        string  `json:"kernel"`
	Op            string  `json:"op,omitempty"`
	NSPerPosition float64 `json:"ns_per_position"`
	// FirstUS is the fitted time per step at the first position, and
	// ChangeUS the fitted change from the first position to the last.
	FirstUS       float64 `json:"first_us"`
	ChangeUS      float64 `json:"change_us"`
	FirstPosition int     `json:"first_position"`
	LastPosition  int     `json:"last_position"`
}

// DeltaPositionBoundary is a position at which a kernel's launches per
// steady decode step change and stay changed.
type DeltaPositionBoundary struct {
	Kernel   string `json:"kernel"`
	Op       string `json:"op,omitempty"`
	Position int    `json:"position"`
	Before   int    `json:"launches_before"`
	After    int    `json:"launches_after"`
	// Kind is "appears", "disappears" or "count".
	Kind string `json:"kind"`
}

// DeltaMatchedSegment compares one arm with the first over the positions
// both ran as steady decode steps, between two boundaries of either arm.
type DeltaMatchedSegment struct {
	Arm         string  `json:"arm"`
	From        int     `json:"from"`
	To          int     `json:"to"`
	Positions   int     `json:"positions"`
	BaseWallMS  float64 `json:"base_wall_ms"`
	ArmWallMS   float64 `json:"arm_wall_ms"`
	DeltaWallMS float64 `json:"delta_wall_ms"`
	BaseBusyMS  float64 `json:"base_busy_ms"`
	ArmBusyMS   float64 `json:"arm_busy_ms"`
	DeltaBusyMS float64 `json:"delta_busy_ms"`
}

const (
	// minBoundaryRun is how many consecutive steps a launch count must hold
	// on each side of a boundary. A kernel that runs every fourth token,
	// such as a ratio-4 compressor, changes count every step it runs and
	// never holds one that long, so it reports no boundary.
	minBoundaryRun = 4
	// maxPositionSlopes caps the slopes reported per arm.
	maxPositionSlopes = 10
	stepBusyKernel    = "(step busy)"
)

func buildPositions(arms []*DeltaArm, starts map[string]int) *DeltaPositionReport {
	rep := &DeltaPositionReport{Arms: make(map[string]*DeltaPositions)}
	for _, a := range arms {
		start, ok := starts[a.Name]
		if !ok {
			start, ok = starts[""]
		}
		if !ok || len(a.RepeatRuns) == 0 {
			continue
		}
		rep.Arms[a.Name] = positionAxis(a.RepeatRuns[0], start)
	}
	base := rep.Arms[arms[0].Name]
	if base == nil || base.Error != "" {
		return rep
	}
	for _, a := range arms[1:] {
		p := rep.Arms[a.Name]
		if p == nil || p.Error != "" {
			continue
		}
		rep.Matched = append(rep.Matched, matchPositions(a.Name, base, p)...)
	}
	return rep
}

// positionAxis assigns each step of run its position and fits the steady
// decode steps against it.
func positionAxis(run *DeltaCaptureRun, start int) *DeltaPositions {
	p := &DeltaPositions{Start: start}
	pos := start
	for i, s := range run.steps {
		if s.Tokens <= 0 {
			p.Error = fmt.Sprintf("step %d has no %s launch, so its token count and every later position are unknown; set -token-kernel", i, run.TokenKernel)
			p.Steps = nil
			return p
		}
		p.Steps = append(p.Steps, DeltaPositionStep{
			Step:     s.Index,
			Position: pos,
			Tokens:   s.Tokens,
			Class:    s.Class,
			WallUS:   round2(float64(s.Wall) / 1e3),
			BusyUS:   round2(float64(s.Busy) / 1e3),
			Launches: s.Kernels,
		})
		pos += s.Tokens
	}

	type kernelSeries struct {
		op     string
		counts []int
		ns     []float64
	}
	var decode []int // indexes into run.steps and p.Steps
	for i, s := range run.steps {
		if s.Class == "steady_decode" {
			decode = append(decode, i)
		}
	}
	if len(decode) < 3 {
		return p
	}
	series := make(map[string]*kernelSeries)
	xs := make([]float64, len(decode))
	busy := make([]float64, len(decode))
	for j, i := range decode {
		xs[j] = float64(p.Steps[i].Position)
		busy[j] = float64(run.steps[i].Busy)
		for _, wr := range run.steps[i].WinRecords {
			if wr.act.Subtype != "kernel" {
				continue
			}
			ks := series[wr.act.key]
			if ks == nil {
				ks = &kernelSeries{op: wr.role, counts: make([]int, len(decode)), ns: make([]float64, len(decode))}
				series[wr.act.key] = ks
			}
			ks.counts[j]++
			ks.ns[j] += float64(wr.end - wr.start)
		}
	}
	names := make([]string, 0, len(series))
	for k := range series {
		names = append(names, k)
	}
	sort.Strings(names)

	first, last := int(xs[0]), int(xs[len(xs)-1])
	span := xs[len(xs)-1] - xs[0]
	var meanBusy float64
	for _, b := range busy {
		meanBusy += b
	}
	meanBusy /= float64(len(busy))
	fit := func(kernel, op string, ys []float64) (DeltaPositionSlope, bool) {
		slope, intercept, ok := leastSquares(xs, ys)
		if !ok {
			return DeltaPositionSlope{}, false
		}
		return DeltaPositionSlope{
			Kernel:        kernel,
			Op:            op,
			NSPerPosition: round4(slope),
			FirstUS:       round3((intercept + slope*xs[0]) / 1e3),
			ChangeUS:      round3(slope * span / 1e3),
			FirstPosition: first,
			LastPosition:  last,
		}, true
	}
	if s, ok := fit(stepBusyKernel, "", busy); ok {
		p.Slopes = append(p.Slopes, s)
	}
	var slopes []DeltaPositionSlope
	for _, k := range names {
		ks := series[k]
		if s, ok := fit(k, ks.op, ks.ns); ok && math.Abs(s.ChangeUS*1e3) >= max(1000, 0.01*meanBusy) {
			slopes = append(slopes, s)
		}
		p.Boundaries = append(p.Boundaries, launchBoundaries(k, ks.op, ks.counts, xs)...)
	}
	sort.SliceStable(slopes, func(i, j int) bool { return math.Abs(slopes[i].ChangeUS) > math.Abs(slopes[j].ChangeUS) })
	p.Slopes = append(p.Slopes, slopes[:min(len(slopes), maxPositionSlopes)]...)
	sort.SliceStable(p.Boundaries, func(i, j int) bool {
		if p.Boundaries[i].Position != p.Boundaries[j].Position {
			return p.Boundaries[i].Position < p.Boundaries[j].Position
		}
		return p.Boundaries[i].Kernel < p.Boundaries[j].Kernel
	})
	return p
}

// launchBoundaries returns the positions where counts, a kernel's launches
// per step in position order, change from one value held for minBoundaryRun
// steps to another held as long.
func launchBoundaries(kernel, op string, counts []int, xs []float64) []DeltaPositionBoundary {
	type run struct{ value, start, n int }
	var runs []run
	for i, c := range counts {
		if len(runs) > 0 && runs[len(runs)-1].value == c {
			runs[len(runs)-1].n++
			continue
		}
		runs = append(runs, run{value: c, start: i, n: 1})
	}
	var out []DeltaPositionBoundary
	for i := 0; i+1 < len(runs); i++ {
		a, b := runs[i], runs[i+1]
		if a.n < minBoundaryRun || b.n < minBoundaryRun {
			continue
		}
		kind := "count"
		switch {
		case a.value == 0:
			kind = "appears"
		case b.value == 0:
			kind = "disappears"
		}
		out = append(out, DeltaPositionBoundary{Kernel: kernel, Op: op, Position: int(xs[b.start]), Before: a.value, After: b.value, Kind: kind})
	}
	return out
}

// leastSquares fits y = slope*x + intercept. ok is false when x does not
// vary.
func leastSquares(xs, ys []float64) (slope, intercept float64, ok bool) {
	n := float64(len(xs))
	var sx, sy float64
	for i := range xs {
		sx += xs[i]
		sy += ys[i]
	}
	mx, my := sx/n, sy/n
	var sxx, sxy float64
	for i := range xs {
		dx := xs[i] - mx
		sxx += dx * dx
		sxy += dx * (ys[i] - my)
	}
	if sxx == 0 {
		return 0, 0, false
	}
	slope = sxy / sxx
	return slope, my - slope*mx, true
}

// matchPositions compares arm with base at the steady decode positions both
// ran, one segment per stretch between boundaries of either arm. No segment
// spans a boundary: a kernel that appears at a position in one arm makes the
// steps on either side different work.
func matchPositions(arm string, base, other *DeltaPositions) []DeltaMatchedSegment {
	decode := func(p *DeltaPositions) map[int]DeltaPositionStep {
		m := make(map[int]DeltaPositionStep)
		for _, s := range p.Steps {
			if s.Class == "steady_decode" {
				m[s.Position] = s
			}
		}
		return m
	}
	b, o := decode(base), decode(other)
	var matched []int
	for pos := range b {
		if _, ok := o[pos]; ok {
			matched = append(matched, pos)
		}
	}
	if len(matched) == 0 {
		return nil
	}
	sort.Ints(matched)
	var cuts []int
	for _, p := range []*DeltaPositions{base, other} {
		for _, bd := range p.Boundaries {
			cuts = append(cuts, bd.Position)
		}
	}
	sort.Ints(cuts)
	segment := func(pos int) int { return sort.SearchInts(cuts, pos+1) }

	var out []DeltaMatchedSegment
	flush := func(ps []int) {
		if len(ps) == 0 {
			return
		}
		seg := DeltaMatchedSegment{Arm: arm, From: ps[0], To: ps[len(ps)-1], Positions: len(ps)}
		var bw, ow, bb, ob float64
		for _, pos := range ps {
			bw += b[pos].WallUS
			ow += o[pos].WallUS
			bb += b[pos].BusyUS
			ob += o[pos].BusyUS
		}
		n := float64(len(ps)) * 1e3
		seg.BaseWallMS, seg.ArmWallMS = round4(bw/n), round4(ow/n)
		seg.BaseBusyMS, seg.ArmBusyMS = round4(bb/n), round4(ob/n)
		seg.DeltaWallMS = round4(seg.BaseWallMS - seg.ArmWallMS)
		seg.DeltaBusyMS = round4(seg.BaseBusyMS - seg.ArmBusyMS)
		out = append(out, seg)
	}
	start := 0
	for i := 1; i <= len(matched); i++ {
		if i == len(matched) || segment(matched[i]) != segment(matched[i-1]) {
			flush(matched[start:i])
			start = i
		}
	}
	return out
}

// writeDeltaComputation writes the digest verdicts, if any arm differs or is
// unknown.
func writeDeltaComputation(w io.Writer, r *DeltaReport) {
	for _, c := range r.Computation {
		switch c.Verdict {
		case computationDifferent:
			fmt.Fprintf(w, "computation: %s vs %s: different computation (output digest %s vs %s): their deltas are a change of work, not a speedup\n",
				c.Base, c.Arm, c.BaseDigest, c.ArmDigest)
		case computationUnknown:
			fmt.Fprintf(w, "computation: %s vs %s: unknown (an arm has no output digest)\n", c.Base, c.Arm)
		}
	}
}

// maxCensusRows caps the census rows the text report prints.
const maxCensusRows = 25

func writeDeltaCensus(w io.Writer, r *DeltaReport) error {
	c := r.Census
	if c == nil || len(r.Arms) == 0 {
		return nil
	}
	a0 := r.Arms[0]
	fmt.Fprintf(w, "\nlaunch census (launches/step over each arm's %s steps):\n", c.Steps[a0.Name])
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprint(tw, "kernel\top\t")
	for _, a := range r.Arms {
		fmt.Fprintf(tw, "%s (%d steps, %.2f tok/step)\t", a.Name, c.StepCount[a.Name], c.TokensPerStep[a.Name])
	}
	for _, a := range r.Arms[1:] {
		fmt.Fprintf(tw, "Δ(%s-%s)\t", a0.Name, a.Name)
	}
	fmt.Fprintln(tw)
	for i, row := range c.Rows {
		if i == maxCensusRows {
			fmt.Fprintf(tw, "(%d more kernels; -json lists them)\t\n", len(c.Rows)-i)
			break
		}
		fmt.Fprintf(tw, "%s\t%s\t", row.Kernel, row.Op)
		for _, a := range r.Arms {
			fmt.Fprintf(tw, "%.2f\t", row.PerStepByArm[a.Name])
		}
		for _, a := range r.Arms[1:] {
			fmt.Fprintf(tw, "%+.2f\t", row.DeltasVsArm0[a.Name])
		}
		fmt.Fprintln(tw)
	}
	return tw.Flush()
}

// maxPositionLines caps the boundaries and slopes the text report prints
// per arm.
const maxPositionLines = 8

func writeDeltaPositions(w io.Writer, r *DeltaReport) error {
	p := r.Positions
	if p == nil {
		return nil
	}
	fmt.Fprintln(w, "\nposition axis (steady_decode):")
	for _, a := range r.Arms {
		ap := p.Arms[a.Name]
		if ap == nil {
			continue
		}
		if ap.Error != "" {
			fmt.Fprintf(w, "  %s: no positions: %s\n", a.Name, ap.Error)
			continue
		}
		fmt.Fprintf(w, "  %s: %d steps from position %d, %d boundaries\n", a.Name, len(ap.Steps), ap.Start, len(ap.Boundaries))
		for i, b := range ap.Boundaries {
			if i == maxPositionLines {
				fmt.Fprintf(w, "    (%d more boundaries; -json lists them)\n", len(ap.Boundaries)-i)
				break
			}
			fmt.Fprintf(w, "    at %d: %s %s (%d -> %d launches/step)\n", b.Position, b.Kernel, b.Kind, b.Before, b.After)
		}
		for i, s := range ap.Slopes {
			if i == maxPositionLines {
				break
			}
			fmt.Fprintf(w, "    %s: %+.3f ns/position, %.3f us at %d, %+.3f us by %d\n", s.Kernel, s.NSPerPosition, s.FirstUS, s.FirstPosition, s.ChangeUS, s.LastPosition)
		}
	}
	if len(p.Matched) == 0 {
		return nil
	}
	fmt.Fprintf(w, "\nmatched positions (ms/step; never across a boundary of either arm):\n")
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintf(tw, "arm\tpositions\tsteps\t%s wall\tarm wall\tΔ wall\t%s busy\tarm busy\tΔ busy\t\n", r.Arms[0].Name, r.Arms[0].Name)
	for _, s := range p.Matched {
		fmt.Fprintf(tw, "%s\t%d-%d\t%d\t%.4f\t%.4f\t%+.4f\t%.4f\t%.4f\t%+.4f\t\n",
			s.Arm, s.From, s.To, s.Positions, s.BaseWallMS, s.ArmWallMS, s.DeltaWallMS, s.BaseBusyMS, s.ArmBusyMS, s.DeltaBusyMS)
	}
	return tw.Flush()
}
