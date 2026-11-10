package advisecheck

import (
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
)

// CauseNull is the Label.Cause of a tuned null-control capture. On a CauseNull
// case Setting is 0, Expect is empty, Cost and Read-first findings count as
// false positives, and Context findings are counted separately in
// RuleScore.NullContextFired. The spelling avoids matching JSON "null" tokens
// inside capture metadata during CheckBlind.
const CauseNull = "null-baseline"

// A Firing is what one case's report says about one rule on the case's
// planted kernel. Every field comes from the report.
type Firing struct {
	Fired bool
	// Rank is the 1-based position, among the report's top-level findings
	// that carry runtime attribution, of the finding holding the firing;
	// 0 when the firing has none.
	Rank     int
	Dose     float64 // share of profile if reported, else device or host nanoseconds
	Severity advise.Severity
}

// fire returns rule's firing on kernel in r. A finding fires on kernel when
// its location names kernel or any member of a kernel chain ("a -> b -> c"),
// when it names no kernel (a finding about the whole capture), or when kernel
// is "" (a cause of the whole capture). Grouped and per-kernel findings are
// searched through their patterns.
func fire(r *advise.Report, rule, kernel string) Firing {
	var f Firing
	rank := 0
	for _, top := range r.Items {
		if !top.NoRuntimeAttribution {
			rank++
		}
		item, ok := find(top, rule, kernel)
		if !ok {
			continue
		}
		dose := item.ShareOfProfile
		if dose == 0 {
			dose = float64(max(item.DeviceTimeNanos, item.HostTimeNanos))
		}
		if dose == 0 && top.Rule == "kernel-patterns" && !top.NoRuntimeAttribution {
			dose = top.ShareOfProfile
			if dose == 0 {
				dose = float64(max(top.DeviceTimeNanos, top.HostTimeNanos))
			}
		}
		if !f.Fired || dose > f.Dose {
			f.Dose = dose
		}
		if !f.Fired {
			f.Fired = true
			f.Severity = item.Severity
			if !top.NoRuntimeAttribution {
				f.Rank = rank
			}
		}
	}
	return f
}

// find returns the finding of rule on kernel in item. A finding that holds
// patterns is a group or a kernel; its patterns say where it fired.
func find(item advise.Item, rule, kernel string) (advise.Item, bool) {
	if len(item.Patterns) > 0 {
		for _, p := range item.Patterns {
			if got, ok := find(p, rule, kernel); ok {
				return got, true
			}
		}
		return advise.Item{}, false
	}
	if item.Rule == rule && onKernel(item.Location.Kernel, kernel) {
		return item, true
	}
	return advise.Item{}, false
}

func onKernel(loc, kernel string) bool {
	if kernel == "" || loc == "" {
		return true
	}
	for _, part := range strings.Split(loc, " -> ") {
		if part == kernel {
			return true
		}
	}
	return false
}

// A RuleScore is one rule's scorecard row. Every rate is a count over a
// stated denominator; a rate with a zero denominator is NaN. Cases whose
// label is circular for the rule count only in Circular.
type RuleScore struct {
	Rule             string
	Circular         int // cases excluded as CIRCULAR; see Label.Circular
	TP, FP, FN       int
	RankFirst        int // positives where the rule fired ranked first
	KnobZero         int // cases with setting 0 whose label names the rule
	KnobZeroFired    int // of those, where it fired anyway
	NullCases        int // non-circular CauseNull cases scored for this rule
	NullCostFired    int // CauseNull cases where the rule fired at Cost or Read-first
	NullContextFired int // CauseNull cases where the rule fired at Context
	Tau              float64
	TauLo, TauHi     float64 // bootstrap 95% interval
	TauN             int     // cases in the dose-response series
	SeverityMonoOK   bool    // severity never falls as the knob rises
}

// Precision returns TP/(TP+FP).
func (s RuleScore) Precision() float64 { return ratio(s.TP, s.TP+s.FP) }

// Recall returns TP/(TP+FN).
func (s RuleScore) Recall() float64 { return ratio(s.TP, s.TP+s.FN) }

// NullFPRate returns NullCostFired/NullCases, or NaN when NullCases is 0.
func (s RuleScore) NullFPRate() float64 { return ratio(s.NullCostFired, s.NullCases) }

// A CauseScore is one planted cause's scorecard row across its cases.
type CauseScore struct {
	Cause         string
	NoRule        bool // true when every case of Cause has an empty Expect list
	Circular      int  // cases excluded because Confirm is empty or circular
	Positives     int  // non-circular cases with Setting != 0
	Recalled      int  // Positives where at least one expected rule fired
	RankFirst     int  // Positives where an expected rule fired ranked first
	KnobZero      int  // non-circular cases with Setting == 0
	KnobZeroFired int  // KnobZero where an expected rule fired anyway
}

// Recall returns Recalled/Positives, or NaN when Positives is 0.
func (c CauseScore) Recall() float64 { return ratio(c.Recalled, c.Positives) }

func ratio(n, d int) float64 {
	if d == 0 {
		return math.NaN()
	}
	return float64(n) / float64(d)
}

// A Scorecard is the result of scoring a corpus.
type Scorecard struct {
	Cases int
	Rules []RuleScore // rules the labels name or the reports fire, by id
	// Circular counts the (case, rule) pairs excluded as CIRCULAR.
	Circular int
	// Micro totals over every other (case, rule) pair of Rules.
	TP, FP, FN int
	// UnmodeledFN counts non-circular positive cases (Setting != 0) whose
	// Expect list is empty because advise has no rule for the planted cause.
	UnmodeledFN int
	// NullCases counts non-circular CauseNull cases in the corpus.
	NullCases int
	// Causes summarizes per-cause recall and knob-0 silence across non-null
	// causes in labels, sorted by Cause.
	Causes []CauseScore
	// PrecisionLo and PrecisionHi bound micro precision, and RecallLo and
	// RecallHi micro recall, by a case bootstrap (95%).
	PrecisionLo, PrecisionHi float64
	RecallLo, RecallHi       float64
	// Chance is the micro precision expected of reports that are
	// independent of the labels: the mean over every relabeling of the
	// cases. Precision is evidence only when it clears Chance.
	Chance float64
	// BaseRate is the fraction of (case, rule) pairs labeled positive.
	BaseRate float64
	// Planted and Plantable count the table's rules with a planted case in
	// the labels that is not circular for them, and the rules the table says
	// can be planted.
	Planted, Plantable int
}

// Precision returns the micro precision.
func (s *Scorecard) Precision() float64 { return ratio(s.TP, s.TP+s.FP) }

// Recall returns the micro recall over rules in the rule table.
func (s *Scorecard) Recall() float64 { return ratio(s.TP, s.TP+s.FN) }

// RecallAllCauses returns TP/(TP+FN+UnmodeledFN), counting positive cases of
// planted causes that have no advise rule as recall misses.
func (s *Scorecard) RecallAllCauses() float64 { return ratio(s.TP, s.TP+s.FN+s.UnmodeledFN) }

// bootstrapN is the number of case resamples behind every interval.
const bootstrapN = 2000

func countsAsFired(l Label, f Firing) bool {
	if !f.Fired {
		return false
	}
	if l.Cause == CauseNull && f.Severity == advise.SeverityContext {
		return false
	}
	return true
}

// Score scores reports against labels. Every label must have a report, and
// every rule a report fires must be in rules. A (case, rule) pair whose
// label is circular for the rule (see Label.Circular) is counted as
// CIRCULAR and excluded from every rate, interval and dose-response series.
// seed fixes the bootstrap.
func Score(rules []Rule, labels *Labels, reports map[string]*advise.Report, seed uint64) (*Scorecard, error) {
	table := make(map[string]Rule)
	for _, r := range rules {
		table[r.ID] = r
	}
	scored := make(map[string]bool)
	for _, l := range labels.Cases {
		if l.Cause == CauseNull && (l.Setting != 0 || len(l.Expect) > 0) {
			return nil, fmt.Errorf("case %s: %q case must have setting 0 and empty expect", l.Case, CauseNull)
		}
		r, ok := reports[l.Case]
		if !ok {
			return nil, fmt.Errorf("case %s: no report", l.Case)
		}
		for _, id := range l.Expect {
			if _, ok := table[id]; !ok {
				return nil, fmt.Errorf("case %s: label expects rule %q, which is not in the rule table", l.Case, id)
			}
			scored[id] = true
		}
		var err error
		walk(r.Items, func(it advise.Item) {
			if _, ok := table[it.Rule]; !ok && err == nil {
				err = fmt.Errorf("case %s: report fires rule %q, which is not in the rule table", l.Case, it.Rule)
			}
			if table[it.Rule].Output != OutputAggregate {
				scored[it.Rule] = true
			}
		})
		if err != nil {
			return nil, err
		}
	}
	ids := sortedKeys(scored)
	idIndex := make(map[string]int, len(ids))
	for j, id := range ids {
		idIndex[id] = j
	}
	n := len(labels.Cases)
	// fired[i][j], truth[i][j] and circular[i][j] are case i, rule ids[j].
	fired := make([][]Firing, n)
	effectiveFired := make([][]bool, n)
	truth := make([][]bool, n)
	circular := make([][]bool, n)
	planted := make(map[string]bool)
	for i, l := range labels.Cases {
		fired[i] = make([]Firing, len(ids))
		effectiveFired[i] = make([]bool, len(ids))
		truth[i] = make([]bool, len(ids))
		circular[i] = make([]bool, len(ids))
		for j, id := range ids {
			fired[i][j] = fire(reports[l.Case], id, l.Kernel)
			effectiveFired[i][j] = countsAsFired(l, fired[i][j])
			truth[i][j] = l.Positive(id)
			circular[i][j] = l.Circular(table[id])
			if !circular[i][j] && contains(l.Expect, id) {
				planted[id] = true
			}
		}
	}
	sc := &Scorecard{Cases: n}
	for _, r := range rules {
		if r.Output == OutputAggregate {
			continue
		}
		if r.Plantable() {
			sc.Plantable++
		}
		if planted[r.ID] {
			sc.Planted++
		}
	}

	// Summarize per-cause recall, null cases, and unmodeled positive cases.
	causeMap := make(map[string]*CauseScore)
	causeHasExpect := make(map[string]bool)
	for i, l := range labels.Cases {
		if l.Cause == CauseNull {
			if strings.TrimSpace(l.Confirm) != "" {
				sc.NullCases++
			}
			continue
		}
		cs := causeMap[l.Cause]
		if cs == nil {
			cs = &CauseScore{Cause: l.Cause}
			causeMap[l.Cause] = cs
		}
		if len(l.Expect) > 0 {
			causeHasExpect[l.Cause] = true
		}
		if strings.TrimSpace(l.Confirm) == "" {
			cs.Circular++
			continue
		}
		if len(l.Expect) == 0 {
			if l.Setting != 0 {
				cs.Positives++
				sc.UnmodeledFN++
			} else {
				cs.KnobZero++
			}
			continue
		}
		anyValid := false
		anyFired := false
		anyRank1 := false
		for _, id := range l.Expect {
			j := idIndex[id]
			if circular[i][j] {
				continue
			}
			anyValid = true
			if fired[i][j].Fired {
				anyFired = true
				if fired[i][j].Rank == 1 {
					anyRank1 = true
				}
			}
		}
		if !anyValid {
			cs.Circular++
			continue
		}
		if l.Setting != 0 {
			cs.Positives++
			if anyFired {
				cs.Recalled++
			}
			if anyRank1 {
				cs.RankFirst++
			}
		} else {
			cs.KnobZero++
			if anyFired {
				cs.KnobZeroFired++
			}
		}
	}
	for _, k := range sortedKeys(causeMap) {
		cs := causeMap[k]
		cs.NoRule = !causeHasExpect[k]
		sc.Causes = append(sc.Causes, *cs)
	}

	rng := rand.New(rand.NewPCG(seed, 0x61647669736563))
	var positives, firedTotal, chanceTP, pairs float64
	for j, id := range ids {
		s := RuleScore{Rule: id, SeverityMonoOK: true}
		var nf, nt, nc int
		for i, l := range labels.Cases {
			if circular[i][j] {
				s.Circular++
				continue
			}
			nc++
			f, ef, t := fired[i][j], effectiveFired[i][j], truth[i][j]
			if l.Cause == CauseNull {
				s.NullCases++
				if f.Fired {
					if f.Severity == advise.SeverityContext {
						s.NullContextFired++
					} else {
						s.NullCostFired++
					}
				}
			}
			switch {
			case ef && t:
				s.TP++
				if f.Rank == 1 {
					s.RankFirst++
				}
			case ef:
				s.FP++
			case t:
				s.FN++
			}
			if l.Setting == 0 && contains(l.Expect, id) {
				s.KnobZero++
				if f.Fired {
					s.KnobZeroFired++
				}
			}
			if ef {
				nf++
			}
			if t {
				nt++
			}
		}
		positives += float64(nt)
		firedTotal += float64(nf)
		pairs += float64(nc)
		if nc > 0 {
			chanceTP += float64(nf) * float64(nt) / float64(nc)
		}
		s.Tau, s.TauLo, s.TauHi, s.TauN, s.SeverityMonoOK = doseResponse(labels.Cases, fired, circular, j, id, rng)
		sc.Circular += s.Circular
		sc.TP += s.TP
		sc.FP += s.FP
		sc.FN += s.FN
		sc.Rules = append(sc.Rules, s)
	}
	sc.BaseRate = positives / pairs
	sc.Chance = chanceTP / firedTotal
	if firedTotal == 0 {
		sc.Chance = math.NaN()
	}
	sc.PrecisionLo, sc.PrecisionHi, sc.RecallLo, sc.RecallHi = bootstrapMicro(effectiveFired, truth, circular, rng)
	return sc, nil
}

func walk(items []advise.Item, f func(advise.Item)) {
	for _, it := range items {
		f(it)
		walk(it.Patterns, f)
	}
}

func contains(s []string, v string) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

// doseResponse returns Kendall's tau-b between the knob setting and rule
// j's dose, over the cases whose label names the rule and is not circular
// for it, with a bootstrap interval, and whether severity never falls as
// the knob rises.
func doseResponse(cases []Label, fired [][]Firing, circular [][]bool, j int, id string, rng *rand.Rand) (tau, lo, hi float64, n int, mono bool) {
	var x, y []float64
	type point struct {
		setting float64
		sev     int
	}
	var pts []point
	for i, l := range cases {
		if !contains(l.Expect, id) || circular[i][j] {
			continue
		}
		f := fired[i][j]
		x = append(x, l.Setting)
		y = append(y, f.Dose)
		if f.Fired {
			pts = append(pts, point{l.Setting, 3 - severityLevel(f.Severity)})
		}
	}
	mono = true
	sort.SliceStable(pts, func(a, b int) bool { return pts[a].setting < pts[b].setting })
	for k := 1; k < len(pts); k++ {
		if pts[k].setting > pts[k-1].setting && pts[k].sev < pts[k-1].sev {
			mono = false
		}
	}
	n = len(x)
	tau = kendallTauB(x, y)
	if n < 2 || math.IsNaN(tau) {
		return tau, math.NaN(), math.NaN(), n, mono
	}
	taus := make([]float64, 0, bootstrapN)
	bx, by := make([]float64, n), make([]float64, n)
	for range bootstrapN {
		for k := range n {
			p := rng.IntN(n)
			bx[k], by[k] = x[p], y[p]
		}
		if t := kendallTauB(bx, by); !math.IsNaN(t) {
			taus = append(taus, t)
		}
	}
	lo, hi = percentiles(taus)
	return tau, lo, hi, n, mono
}

// severityLevel orders severities from most to least urgent.
func severityLevel(s advise.Severity) int {
	switch s {
	case advise.SeverityReadFirst:
		return 0
	case advise.SeverityCost:
		return 1
	case advise.SeverityContext:
		return 2
	}
	return 3
}

// kendallTauB returns Kendall's tau-b of x and y, or NaN when either is
// constant.
func kendallTauB(x, y []float64) float64 {
	var conc, disc, tx, ty float64
	for i := range x {
		for j := i + 1; j < len(x); j++ {
			dx := sign(x[i] - x[j])
			dy := sign(y[i] - y[j])
			switch {
			case dx == 0 && dy == 0:
			case dx == 0:
				tx++
			case dy == 0:
				ty++
			case dx == dy:
				conc++
			default:
				disc++
			}
		}
	}
	d := math.Sqrt((conc + disc + tx) * (conc + disc + ty))
	if d == 0 {
		return math.NaN()
	}
	return (conc - disc) / d
}

func sign(v float64) int {
	switch {
	case v > 0:
		return 1
	case v < 0:
		return -1
	}
	return 0
}

func bootstrapMicro(fired, truth, circular [][]bool, rng *rand.Rand) (plo, phi, rlo, rhi float64) {
	n := len(fired)
	if n == 0 {
		return math.NaN(), math.NaN(), math.NaN(), math.NaN()
	}
	var ps, rs []float64
	for range bootstrapN {
		var tp, fp, fn int
		for range n {
			i := rng.IntN(n)
			for j := range fired[i] {
				if circular[i][j] {
					continue
				}
				f, t := fired[i][j], truth[i][j]
				switch {
				case f && t:
					tp++
				case f:
					fp++
				case t:
					fn++
				}
			}
		}
		if p := ratio(tp, tp+fp); !math.IsNaN(p) {
			ps = append(ps, p)
		}
		if r := ratio(tp, tp+fn); !math.IsNaN(r) {
			rs = append(rs, r)
		}
	}
	plo, phi = percentiles(ps)
	rlo, rhi = percentiles(rs)
	return
}

// percentiles returns the 2.5th and 97.5th percentiles of v.
func percentiles(v []float64) (lo, hi float64) {
	if len(v) == 0 {
		return math.NaN(), math.NaN()
	}
	sort.Float64s(v)
	at := func(q float64) float64 { return v[int(math.Round(q*float64(len(v)-1)))] }
	return at(0.025), at(0.975)
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// WriteText writes the scorecard as a table, stating each denominator.
func (s *Scorecard) WriteText(w io.Writer) error {
	f := func(v float64) string {
		if math.IsNaN(v) {
			return "n/a"
		}
		return fmt.Sprintf("%.3f", v)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "cases %d; null cases %d; rules planted %d of %d plantable; CIRCULAR (case, rule) pairs excluded %d\n",
		s.Cases, s.NullCases, s.Planted, s.Plantable, s.Circular)
	fmt.Fprintf(&b, "micro precision %s [%s, %s] (%d/%d); chance %s; base rate %s\n",
		f(s.Precision()), f(s.PrecisionLo), f(s.PrecisionHi), s.TP, s.TP+s.FP, f(s.Chance), f(s.BaseRate))
	fmt.Fprintf(&b, "micro recall %s [%s, %s] (%d/%d); all-cause recall %s (%d/%d, unmodeled positive cases %d)\n",
		f(s.Recall()), f(s.RecallLo), f(s.RecallHi), s.TP, s.TP+s.FN,
		f(s.RecallAllCauses()), s.TP, s.TP+s.FN+s.UnmodeledFN, s.UnmodeledFN)
	fmt.Fprintf(&b, "rule\tcircular\tprecision\trecall\trank1\tknob0-fired\tnull-fp\tnull-context\ttau [95%%] (n)\tseverity-monotone\n")
	for _, r := range s.Rules {
		fmt.Fprintf(&b, "%s\t%d/%d\t%s (%d/%d)\t%s (%d/%d)\t%d/%d\t%d/%d\t%s (%d/%d)\t%d/%d\t%s [%s, %s] (%d)\t%v\n",
			r.Rule, r.Circular, s.Cases, f(r.Precision()), r.TP, r.TP+r.FP, f(r.Recall()), r.TP, r.TP+r.FN,
			r.RankFirst, r.TP, r.KnobZeroFired, r.KnobZero,
			f(r.NullFPRate()), r.NullCostFired, r.NullCases, r.NullContextFired, r.NullCases,
			f(r.Tau), f(r.TauLo), f(r.TauHi), r.TauN, r.SeverityMonoOK)
	}
	if len(s.Causes) > 0 {
		fmt.Fprintf(&b, "cause\tstatus\trecall\trank1\tknob0-fired\tcircular\n")
		for _, c := range s.Causes {
			status := "modeled"
			if c.NoRule {
				status = "no-rule"
			}
			fmt.Fprintf(&b, "%s\t%s\t%s (%d/%d)\t%d/%d\t%d/%d\t%d\n",
				c.Cause, status, f(c.Recall()), c.Recalled, c.Positives, c.RankFirst, c.Positives, c.KnobZeroFired, c.KnobZero, c.Circular)
		}
	}
	_, err := io.WriteString(w, b.String())
	return err
}
