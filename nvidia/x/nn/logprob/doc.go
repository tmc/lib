// SPDX-License-Identifier: Apache-2.0

// Package logprob records per-token log-probabilities of scored sequences
// and compares records from different engines or paths.
//
// A [Record] is the evidence for one sequence: its token IDs and prompt
// boundary, the log-probability of each scored token with its mode and
// dtype, the sampling settings, a digest of the logical weight tensors,
// and the batch, cache, kernel and pause/resume configuration the values
// came from. Position p holds log P(tokens[p] | tokens[:p]), which a
// causal model reads from the logits row of position p-1.
//
// A [Scorer] turns logits rows into positions with the rules of the
// sampler (see [sample.LogProbsCPU]); every producer uses it, so a record
// from a serving engine and a record from a reference forward pass are
// computed the same way.
//
// The comparisons are:
//
//   - [Align] pairs two records of the same tokens position by position;
//     a position missing or empty in either is a failure, never a skip.
//   - [ZeroDiff] checks exact equality of the raw bits, reported apart
//     from any tolerance result.
//   - [FirstDiv] finds the first divergent position and its pattern: a
//     shift present from the first position points at shared numerics, a
//     jump at a later position points at inputs, cache or state there.
//   - [Split3] compares a reference, a clean-cache prefill and a recorded
//     decode, reporting both differences and their k3 estimates per token
//     separately; k3 is not additive, so they are never summed.
//   - [Localize] compares per-block inputs and outputs and blames a block
//     only when its inputs match.
//
// Every distribution is reported as a [Summary]: N, mean, p99, max and
// the count over a threshold. Maxima are compared only at matched N.
// A [Gate]'s threshold comes from an A/A baseline of the same
// configuration and its allowed over-count from R null replicates, so it
// fails a fresh clean comparison with probability at most 1/(R+1). Its
// detection power is measured with planted errors on inputs not used to
// calibrate it, and [Gate.Reading] states what a PASS rules out.
//
// Records name no host paths, users or hosts: [Record.Validate] and
// [Record.CheckIdentity] run before a record is written.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package logprob
