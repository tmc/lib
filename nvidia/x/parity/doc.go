// Package parity states numerical contracts between two arms of a model,
// such as a candidate kernel and a reference, and judges them against how
// much an arm disagrees with itself.
//
// There are four contracts, each returning a [Verdict] with its evidence:
//
//   - [Exact]: every request's tokens are equal;
//   - [FirstDivergence]: the first differing token, classified by the
//     reference's logit margin there;
//   - [TVBound]: a bound on the total variation between next-token
//     distributions;
//   - [CorpusLoss]: a bound on the increase in mean loss over a corpus.
//
// Tolerances are the caller's: the package never chooses one. What it
// adds is the A/A floor. A [Floor], measured by [MeasureFloor] from
// repeated runs of the same arm, bounds how often an arm's own token
// streams disagree; a [Spread] does the same for a scalar statistic. A
// contract does not claim a difference the floor cannot resolve: it
// returns [BelowFloor], not [Fail], and every result prints the floor's
// denominator.
//
// [ReadHFLogits] and [ReadHFGreedy] read the Hugging Face goldens that
// examples/llama-infer records. [Bisect] finds a minimal set of launch
// attributes, such as PDL on particular ops, that breaks parity, running
// each configuration repeatedly because such breaks are nondeterministic.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package parity
