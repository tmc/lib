package prefetchprobe

import (
	"bufio"
	_ "embed"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"text/tabwriter"
)

// SMRankSource is the CUDA source of the per-SM ranking kernels: sr_map
// times a table of small sections on one thread per SM, keyed by %smid.
//
//go:embed smrank.cu
var SMRankSource string

// Constants of SMRankSource. The global chain has SMRankNodes nodes
// SMRankLine bytes apart unless the source is compiled with SR_N and
// SR_LINE defined otherwise.
const (
	SMRankNodes   = 1024 // nodes of the global chain
	SMRankLine    = 256  // bytes between them
	SMRankSMNodes = 1024 // nodes of the shared-memory chain
	SMRankOps     = 4096 // steps of the compute chain
	SMRankSlots   = 16   // output words per block
)

// An SMSection is one timed section of sr_map: the output word that holds
// its span. The span is of SMRankOps steps if Ops is set, of
// SMRankSMNodes-1 if Shared is, and otherwise of one fewer than the global
// chain has nodes.
type SMSection struct {
	Metric string
	Slot   int
	Ops    bool
	Shared bool
}

// Steps returns the steps the section's span is divided by, for a global
// chain of nodes nodes.
func (s SMSection) Steps(nodes int) int {
	switch {
	case s.Ops:
		return SMRankOps
	case s.Shared:
		return SMRankSMNodes - 1
	}
	return nodes - 1
}

// SMSections lists the sections. The global chain's loads do not allocate
// in L1 except in the two plain sections. l2_hit_ctl_ns is the positive
// control: SMs whose number is a multiple of 4 take twice the steps it is
// divided by, so they must read twice what the others do.
var SMSections = []SMSection{
	{Metric: "compute_ns", Slot: 4, Ops: true},
	{Metric: "smem_load_ns", Slot: 5, Shared: true},
	{Metric: "l2_miss_ns", Slot: 6},
	{Metric: "l2_hit_ns", Slot: 7},
	{Metric: "l2_hit_3rd_ns", Slot: 8},
	{Metric: "l2_hit_4th_ns", Slot: 9},
	{Metric: "plain_ns", Slot: 10},
	{Metric: "plain_again_ns", Slot: 11},
	{Metric: "l2_hit_ctl_ns", Slot: 12},
}

// Output words of sr_map that are not sections.
const (
	SMRankSliceSlot   = 13 // the chain slice the block used
	SMRankComputeSlot = 14 // the compute chain's result
	SMRankCtlSlot     = 12 // the control section
)

// SMRankEnd returns the node a chain of nodes nodes ends on after steps
// steps.
func SMRankEnd(nodes, steps int) uint32 {
	i := uint32(0)
	for range steps {
		i = (5*i + 1) % uint32(nodes)
	}
	return i
}

// SMRankEnds returns the sum sr_map reports for the ends of its chains
// on SM smid, for a global chain of nodes nodes: the shared-memory chain,
// six global chains, and the control, which is twice as long on SMs whose
// number is a multiple of 4.
func SMRankEnds(smid, nodes int) uint32 {
	sum := SMRankEnd(SMRankSMNodes, SMRankSMNodes-1) + 6*SMRankEnd(nodes, nodes-1)
	if smid%4 == 0 {
		return sum + SMRankEnd(nodes, 2*(nodes-1))
	}
	return sum + SMRankEnd(nodes, nodes-1)
}

// SMRankCompute returns the result of the compute chain from seed.
func SMRankCompute(seed uint32) uint32 {
	x := seed
	for range SMRankOps {
		x = x*1664525 + 1013904223
	}
	return x
}

// An SMSample is one line of the ranking's JSONL output: one metric of
// one SM in one run. Arm is the metric with its variant, such as
// "l2_hit_ns/all/r0": every SM measuring at once, address range 0. NS is
// device time per step.
type SMSample struct {
	Sample
	SMID int `json:"smid"`
	N    int `json:"n"` // steps the span was divided by
}

// WriteSM appends s, setting its Order to its position in the file.
func (l *Log) WriteSM(s SMSample) error {
	s.Order = l.order
	l.order++
	if err := l.enc.Encode(s); err != nil {
		return fmt.Errorf("write sample: %w", err)
	}
	return nil
}

// ReadSMSamples reads JSONL samples from r.
func ReadSMSamples(r io.Reader) ([]SMSample, error) {
	var out []SMSample
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 1<<20)
	for sc.Scan() {
		if len(sc.Bytes()) == 0 {
			continue
		}
		var s SMSample
		if err := json.Unmarshal(sc.Bytes(), &s); err != nil {
			return nil, fmt.Errorf("sample %d: %w", len(out), err)
		}
		out = append(out, s)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read samples: %w", err)
	}
	return out, nil
}

// An SMStat is one SM's statistics for a metric over the runs.
type SMStat struct {
	SMID             int
	N                int
	Median, Min, Max float64
}

// Stability says whether the SMs differ from one another by more than
// each differs from itself.
type Stability struct {
	// RankCorr is the Spearman correlation between the SMs' medians over
	// the odd runs and over the even runs: near 1 if the same SMs are
	// fast in both halves, near 0 if not.
	RankCorr float64
	// VarRatio is the variance of the SMs' means over the mean of the
	// SMs' run-to-run variances. Identical SMs give about 1/runs.
	VarRatio float64
}

// An SMRank is a metric's per-SM table.
type SMRank struct {
	Metric           string
	Runs             int
	SMs              []SMStat // by SM number
	Min, Median, Max float64  // of the SMs' medians
	Real             Stability
	// Shuffled is the same statistics with the SM labels permuted within
	// each run: what a table with no per-SM difference looks like.
	Shuffled Stability
}

// SMMetrics returns the distinct arms of the samples, in first-seen order.
func SMMetrics(samples []SMSample) []string {
	var out []string
	seen := make(map[string]bool)
	for _, s := range samples {
		if !seen[s.Arm] {
			seen[s.Arm] = true
			out = append(out, s.Arm)
		}
	}
	return out
}

// Rank builds the per-SM table of one metric. Two samples of one SM in
// one run are averaged.
func Rank(samples []SMSample, metric string) (SMRank, error) {
	byRun := make(map[int]map[int][]float64)
	for _, s := range samples {
		if s.Arm != metric {
			continue
		}
		if byRun[s.Sample.Sample] == nil {
			byRun[s.Sample.Sample] = make(map[int][]float64)
		}
		byRun[s.Sample.Sample][s.SMID] = append(byRun[s.Sample.Sample][s.SMID], s.NS)
	}
	if len(byRun) == 0 {
		return SMRank{}, fmt.Errorf("no samples of metric %s", metric)
	}
	runs := slices.Sorted(mapKeys(byRun))
	table := make([]map[int]float64, len(runs))
	for i, run := range runs {
		table[i] = make(map[int]float64)
		for sm, v := range byRun[run] {
			table[i][sm] = mean(v)
		}
	}
	r := SMRank{Metric: metric, Runs: len(runs), Real: stability(table)}
	perSM := make(map[int][]float64)
	for _, row := range table {
		for sm, v := range row {
			perSM[sm] = append(perSM[sm], v)
		}
	}
	var medians []float64
	for _, sm := range slices.Sorted(mapKeys(perSM)) {
		st := summarize(perSM[sm])
		r.SMs = append(r.SMs, SMStat{SMID: sm, N: st.N, Median: st.Median, Min: st.Min, Max: st.Max})
		medians = append(medians, st.Median)
	}
	r.Min, r.Median, r.Max = slices.Min(medians), median(medians), slices.Max(medians)

	rng := rand.New(rand.NewPCG(7, uint64(len(runs))))
	shuffled := make([]map[int]float64, len(table))
	for i, row := range table {
		sms := slices.Sorted(mapKeys(row))
		perm := rng.Perm(len(sms))
		shuffled[i] = make(map[int]float64)
		for j, sm := range sms {
			shuffled[i][sm] = row[sms[perm[j]]]
		}
	}
	r.Shuffled = stability(shuffled)
	return r, nil
}

func mapKeys[K comparable, V any](m map[K]V) func(yield func(K) bool) {
	return func(yield func(K) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}

func mean(v []float64) float64 {
	var s float64
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

func variance(v []float64) float64 {
	if len(v) < 2 {
		return 0
	}
	m := mean(v)
	var s float64
	for _, x := range v {
		s += (x - m) * (x - m)
	}
	return s / float64(len(v)-1)
}

// stability computes the statistics of a table of runs by SM.
func stability(table []map[int]float64) Stability {
	perSM := make(map[int][]float64)
	halves := [2]map[int][]float64{{}, {}}
	for i, row := range table {
		for sm, v := range row {
			perSM[sm] = append(perSM[sm], v)
			halves[i%2][sm] = append(halves[i%2][sm], v)
		}
	}
	var means, within, a, b []float64
	for _, sm := range slices.Sorted(mapKeys(perSM)) {
		means = append(means, mean(perSM[sm]))
		within = append(within, variance(perSM[sm]))
		if len(halves[0][sm]) > 0 && len(halves[1][sm]) > 0 {
			a = append(a, median(halves[0][sm]))
			b = append(b, median(halves[1][sm]))
		}
	}
	st := Stability{RankCorr: spearman(a, b)}
	if w := mean(within); w > 0 {
		st.VarRatio = variance(means) / w
	}
	return st
}

// ranks returns the rank of each value, ties sharing their mean rank.
func ranks(v []float64) []float64 {
	idx := make([]int, len(v))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool { return v[idx[i]] < v[idx[j]] })
	out := make([]float64, len(v))
	for i := 0; i < len(idx); {
		j := i
		for j < len(idx) && v[idx[j]] == v[idx[i]] {
			j++
		}
		for k := i; k < j; k++ {
			out[idx[k]] = float64(i+j-1) / 2
		}
		i = j
	}
	return out
}

// spearman returns the rank correlation of a and b, or 0 if either is
// constant or they are shorter than 3.
func spearman(a, b []float64) float64 {
	if len(a) < 3 || len(a) != len(b) {
		return 0
	}
	ra, rb := ranks(a), ranks(b)
	ma, mb := mean(ra), mean(rb)
	var sab, saa, sbb float64
	for i := range ra {
		sab += (ra[i] - ma) * (rb[i] - mb)
		saa += (ra[i] - ma) * (ra[i] - ma)
		sbb += (rb[i] - mb) * (rb[i] - mb)
	}
	if saa == 0 || sbb == 0 {
		return 0
	}
	return sab / math.Sqrt(saa*sbb)
}

// Agree returns the Spearman correlation of the SMs' medians in a and in
// b, over the SMs both have: whether two metrics, or one metric measured
// two ways, order the SMs alike.
func Agree(a, b SMRank) float64 {
	in := make(map[int]float64)
	for _, s := range a.SMs {
		in[s.SMID] = s.Median
	}
	var x, y []float64
	for _, s := range b.SMs {
		if v, ok := in[s.SMID]; ok {
			x, y = append(x, v), append(y, s.Median)
		}
	}
	return spearman(x, y)
}

// A GroupStat is the statistics of the SMs of one named group.
type GroupStat struct {
	Group            string
	SMs              int
	Median, Min, Max float64 // of the group's SMs' medians
}

// Groups summarizes r over named sets of SMs, in name order, and returns
// with them the spread of the groups' medians over the median spread
// within a group, each spread a maximum less a minimum. The groups differ
// resolvably only if that ratio is above 1.
func (r SMRank) Groups(groups map[string][]int) ([]GroupStat, float64) {
	bySM := make(map[int]float64)
	for _, s := range r.SMs {
		bySM[s.SMID] = s.Median
	}
	var out []GroupStat
	var medians, spreads []float64
	for _, name := range slices.Sorted(mapKeys(groups)) {
		var v []float64
		for _, sm := range groups[name] {
			if x, ok := bySM[sm]; ok {
				v = append(v, x)
			}
		}
		if len(v) == 0 {
			continue
		}
		g := GroupStat{Group: name, SMs: len(v), Median: median(v), Min: slices.Min(v), Max: slices.Max(v)}
		out = append(out, g)
		medians = append(medians, g.Median)
		spreads = append(spreads, g.Max-g.Min)
	}
	if len(out) < 2 || median(spreads) == 0 {
		return out, 0
	}
	return out, (slices.Max(medians) - slices.Min(medians)) / median(spreads)
}

// Summary writes one line per metric: the spread of the SMs' medians and
// the stability statistics, real and shuffled.
func Summary(w io.Writer, ranks []SMRank) error {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "metric\truns\tSMs\tmin\tmedian\tmax\tmax/min\trank corr\tshuffled\tvar ratio\tshuffled\t")
	for _, r := range ranks {
		fmt.Fprintf(tw, "%s\t%d\t%d\t%.2f\t%.2f\t%.2f\t%.3f\t%.2f\t%.2f\t%.2f\t%.2f\t\n", r.Metric, r.Runs, len(r.SMs),
			r.Min, r.Median, r.Max, r.Max/r.Min, r.Real.RankCorr, r.Shuffled.RankCorr, r.Real.VarRatio, r.Shuffled.VarRatio)
	}
	return tw.Flush()
}

// Table writes the per-SM table of r: each SM's median and its range
// over the runs.
func (r SMRank) Table(w io.Writer) error {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintf(tw, "%s smid\truns\tmedian\tmin\tmax\tvs median SM\t\n", r.Metric)
	for _, s := range r.SMs {
		fmt.Fprintf(tw, "%d\t%d\t%.2f\t%.2f\t%.2f\t%+.1f%%\t\n", s.SMID, s.N, s.Median, s.Min, s.Max, 100*(s.Median/r.Median-1))
	}
	return tw.Flush()
}
