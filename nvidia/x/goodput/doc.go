// Package goodput finds goodput at an SLO: the highest offered request rate
// at which every run of a fixed-size workload meets both a TTFT p99 and an
// ITL p99 target.
//
// The definition has four parts, and a [Result] records all of them: the
// [SLO], the number of requests in each run, the number of runs per rate,
// and the search. A rate passes only if every one of its runs measures
// exactly [Ladder].Requests requests, none failed, and both p99s are at or
// under their targets. The request count is part of the definition because
// a short run reports a lower p99, so goodput measured with fewer requests
// reads higher.
//
// [Ladder.Search] scans rates Lo, Lo*Step, ... and Hi, then bisects between
// the last passing and the first failing rate until the bracket is within
// Tol. If the scan passes at a rate above one that failed, pass/fail is not
// monotone in rate, and the search stops with [ErrNonMonotone] rather than
// bisect through it.
//
// The caller supplies the measurement: a function that runs one workload at
// one rate and returns its [Outcome]. A simulator and a load generator
// against a live server plug in the same way, so predicted and measured
// goodput come from one definition and one trials table.
//
//	l := goodput.Ladder{Lo: 1, Hi: 64, Tol: 0.05, Runs: 2, Requests: 512, SLO: slo}
//	res, err := l.Search(func(rate float64, run int) (goodput.Outcome, error) {
//		return measure(rate, run, l.Requests)
//	})
package goodput
