// Package advisecheck scores cudaprof advise against ground truth it does
// not produce.
//
// A corpus is two files. The manifest lists each case's capture and the
// advise --format=json report produced from it, with their SHA-256 digests.
// The labels give each case's planted cause, its knob setting and the rule
// ids the cause should fire. Labels never appear inside a capture or a
// report; CheckBlind verifies that, so a blinded benchmark can reuse the
// corpus.
//
// Score reads only the reports' rule ids, kernels, ranks, times and shares,
// and only the labels' truth. It returns per-rule precision, recall,
// rank-first counts, knob-0 silence and Kendall tau of dose against the
// knob, each with its denominator, plus the precision a report independent
// of the labels would score (the chance level). A case is CIRCULAR for a
// rule, and excluded from its score, when no counter confirms its cause or
// the confirming counter is one of the rule's inputs; advise agreeing with
// its own input is not evidence.
//
// Rules returns the frozen rule table, rules.tsv. A rule id in a report
// that is not in the table fails scoring.
package advisecheck
