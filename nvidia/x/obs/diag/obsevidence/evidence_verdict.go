package obsevidence

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// A Verdict states what a planned set of runs established.
//
//   - Complete: every planned run happened and passed every check.
//   - Incomplete: at least one planned run is missing or did not finish, and
//     no check failed. Nothing says the result is wrong; there is not enough
//     of it.
//   - Fail: a check failed on evidence: a run produced a wrong result, an
//     artifact changed, or the record of the runs contradicts the plan.
//   - Unqualified: every planned run happened and passed every check that
//     could be evaluated, and a check the result needs could not be
//     evaluated for this workload: a gate with nothing to match on, or one
//     the caller declared off. A check that cannot be evaluated is not a
//     pass, so the result is not Complete, and it is not a failure on
//     evidence.
//
// Fail takes precedence over Incomplete, Incomplete over Unqualified, and
// all three over Complete.
type EvidenceVerdict string

const (
	Complete    EvidenceVerdict = "COMPLETE"
	Incomplete  EvidenceVerdict = "INCOMPLETE"
	Fail        EvidenceVerdict = "FAIL"
	Unqualified EvidenceVerdict = "UNQUALIFIED"
)

// An Outcome is what became of one planned run.
type EvidenceOutcome string

const (
	// Passed means the run finished and passed every check.
	Passed EvidenceOutcome = "passed"
	// Failed means a check failed on evidence the run produced.
	Failed EvidenceOutcome = "failed"
	// Errored means the run did not finish or produced nothing to check:
	// a nonzero exit, a timeout, an unreadable capture.
	Errored EvidenceOutcome = "errored"
)

// A Run is one run of a plan.
type EvidenceRun struct {
	Arm     string          `json:"arm"`
	Outcome EvidenceOutcome `json:"outcome"`
	Reason  string          `json:"reason,omitempty"`
}

// A Planned arm is an arm of a plan and the number of runs planned for it.
type Planned struct {
	Arm  string `json:"arm"`
	Runs int    `json:"runs"`
}

// An ArmCount compares an arm's planned runs with what happened to them.
// Expected = Got + Failed + Errored + Missing whenever no surplus runs were
// recorded.
type ArmCount struct {
	Arm      string `json:"arm"`
	Expected int    `json:"expected"`
	Got      int    `json:"got"` // runs that passed
	Failed   int    `json:"failed"`
	Errored  int    `json:"errored"`
	Missing  int    `json:"missing"`
}

// A Judgment is the verdict on a plan's runs, the counts it rests on and
// the reasons for anything short of Complete.
type EvidenceJudgment struct {
	Verdict EvidenceVerdict `json:"verdict"`
	Arms    []ArmCount      `json:"arms"`
	Reasons []string        `json:"reasons,omitempty"`
}

// Judge returns the verdict on runs against plan. failures are check
// failures that belong to no single run, such as an artifact that changed
// after the last run; each makes the verdict Fail.
//
// The verdict is Fail if any run failed, any failure is given, a run names
// an arm the plan does not, an arm has more runs than planned, a run has an
// unknown outcome, or the plan itself is invalid (an arm listed twice or
// planned for fewer than one run). Otherwise it is Incomplete if the plan
// is empty or any arm has fewer passed runs than planned, and Complete if
// not.
func Judge(plan []Planned, runs []EvidenceRun, failures []string) EvidenceJudgment {
	var j EvidenceJudgment
	fail := func(format string, args ...any) {
		j.Verdict = Fail
		j.Reasons = append(j.Reasons, fmt.Sprintf(format, args...))
	}
	index := make(map[string]int, len(plan))
	for _, p := range plan {
		if _, dup := index[p.Arm]; dup {
			fail("plan lists arm %q twice", p.Arm)
			continue
		}
		if p.Runs < 1 {
			fail("plan has %d runs for arm %q", p.Runs, p.Arm)
		}
		index[p.Arm] = len(j.Arms)
		j.Arms = append(j.Arms, ArmCount{Arm: p.Arm, Expected: p.Runs})
	}
	for _, r := range runs {
		i, ok := index[r.Arm]
		if !ok {
			fail("run of unplanned arm %q", r.Arm)
			continue
		}
		a := &j.Arms[i]
		switch r.Outcome {
		case Passed:
			a.Got++
		case Failed:
			a.Failed++
			fail("%s: %s", r.Arm, r.Reason)
		case Errored:
			a.Errored++
		default:
			fail("%s: unknown outcome %q", r.Arm, r.Outcome)
		}
	}
	for _, f := range failures {
		fail("%s", f)
	}
	incomplete := len(plan) == 0
	if incomplete {
		j.Reasons = append(j.Reasons, "empty plan")
	}
	for i := range j.Arms {
		a := &j.Arms[i]
		done := a.Got + a.Failed + a.Errored
		if done > a.Expected {
			fail("%s: %d runs recorded, %d planned", a.Arm, done, a.Expected)
		} else {
			a.Missing = a.Expected - done
		}
		if a.Got < a.Expected {
			incomplete = true
			if a.Errored > 0 || a.Missing > 0 {
				j.Reasons = append(j.Reasons, fmt.Sprintf("%s: %d of %d runs passed (%d errored, %d missing)", a.Arm, a.Got, a.Expected, a.Errored, a.Missing))
			}
		}
	}
	switch {
	case j.Verdict == Fail:
	case incomplete:
		j.Verdict = Incomplete
	default:
		j.Verdict = Complete
	}
	return j
}

// Unqualify returns j with reason, a check the result needs that could not
// be evaluated, added to its reasons. A Complete verdict becomes
// Unqualified; any other stands.
func (j EvidenceJudgment) Unqualify(reason string) EvidenceJudgment {
	j.Reasons = append(slices.Clone(j.Reasons), reason)
	if j.Verdict == Complete {
		j.Verdict = Unqualified
	}
	return j
}

// MinRuns is the fewest values from which a summary statistic is reported.
// With fewer, the statistic is Unmeasured and carries no number.
const MinRuns = 6

// The statuses of a Statistic.
const (
	StatusMeasured   = "MEASURED"
	StatusUnmeasured = "UNMEASURED"
)

// A Statistic is the median of one metric over the runs that produced it.
// When it is Unmeasured, Median is nil: an unmeasured metric has no number
// to print.
type Statistic struct {
	Status string   `json:"status"`
	N      int      `json:"n"`
	Need   int      `json:"need"`
	Median *float64 `json:"median,omitempty"`
	Reason string   `json:"reason,omitempty"`
}

// Median returns the median of values, or an Unmeasured statistic when
// there are fewer than MinRuns of them or any is NaN or infinite.
func Median(values []float64) Statistic {
	s := Statistic{Status: StatusUnmeasured, N: len(values), Need: MinRuns}
	for _, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			s.Reason = "non-finite value"
			return s
		}
	}
	if len(values) < MinRuns {
		s.Reason = fmt.Sprintf("n=%d, need %d", len(values), MinRuns)
		return s
	}
	v := slices.Clone(values)
	slices.Sort(v)
	m := timing.Median(v)
	s.Status, s.Median = StatusMeasured, &m
	return s
}

// Format formats a measured statistic's median with format and appends its
// n; an unmeasured one formats as UNMEASURED and its reason, with no number.
func (s Statistic) Format(format string) string {
	if s.Status != StatusMeasured || s.Median == nil {
		return fmt.Sprintf("%s (%s)", StatusUnmeasured, s.Reason)
	}
	return fmt.Sprintf(format+" (n=%d)", *s.Median, s.N)
}
