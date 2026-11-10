// Package blindeval scores predictions against labels the predictor never
// saw, and refuses to claim a score that shuffled labels match.
//
// The protocol has three digests, each recorded (in a commit, a log, a
// receipt) before the next step:
//
//  1. [Seal] writes the labels and returns their digest. [Open] refuses
//     a labels file with any other digest, so the labels scored are the
//     ones fixed before the work they judge.
//  2. The predictor writes [Predictions] without the labels, and their
//     [Predictions.Digest] is recorded before the labels are opened.
//     [Score] refuses predictions with any other digest.
//  3. [HoldOut] scores the predictions and compares the score with the
//     scores of the same predictions against shuffled labels. Unless the
//     real score beats them at the given level, it makes no claim.
//
// [Split] draws the held-out items, one of each group of replicates.
// [Null] is the shuffled-label gate without the commitment, and [Gate]
// the gate alone, for a score the caller computes.
package blindeval
