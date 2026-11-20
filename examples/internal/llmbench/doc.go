// Package llmbench measures single-request generation latency at one fixed
// timing boundary and compares two engines with paired ABBA blocks.
//
// The boundary is the one Luminal's llm_chat benchmark uses, so that a
// Luminal report and a report from any other engine measure the same
// interval:
//
//   - a [Run] records the time of each emitted token, measured from the
//     moment the request starts (before tokenization);
//   - TTFT is the first emission time;
//   - TPOT is (last emission - first emission) / (tokens - 1).
//
// A [Process] is one fresh engine process: its warm runs and the token
// IDs they generated. Engines that search for a plan at startup can pick
// a different plan in each process, so the unit of comparison is the
// per-process median, never a single run.
//
// [Compare] pairs processes from two arms in ABBA order and returns the
// median paired ratio and its bootstrap interval. [Floor] turns A/A
// comparisons into the noise floor F, and [Result.Beats] applies the rule
// that the interval's lower bound must exceed 1+F.
//
// [CompareLogits] checks full-vocabulary logits against a reference under
// an absolute-plus-relative [Tolerance]; [LuminalTolerance] is the one
// Luminal validates its CUDA backend with.
package llmbench
