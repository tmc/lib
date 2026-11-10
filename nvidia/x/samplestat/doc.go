// Package samplestat computes quantiles of sorted samples under a named
// rule, so a report can say which rule produced each number.
//
// Two rules are common and they disagree on small samples. [NearestRank]
// returns the value of rank ⌈p·n⌉, always an observed value: P90 of ten
// samples is the ninth. [Linear] interpolates between the two values
// around position (n-1)·p, as NumPy's and R's defaults do: P90 of ten
// samples lies between the ninth and tenth. Their medians of an even
// count differ as well: the lower middle value against the mean of the
// two middle values.
//
// A [Method] marshals as text ("nearest_rank" or "linear"), so a JSON report
// can carry the rule beside the numbers it produced.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package samplestat
