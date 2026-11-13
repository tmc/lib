// Package cudalitmus runs GPU memory-model litmus tests on a CUDA device
// and checks the outcomes against tables of what the PTX memory model
// allows.
//
// [Source] is one CUDA program holding the suite: message passing between
// blocks with three ways of publishing a payload written by every thread
// of a block (fence then barrier, barrier then fence, and fence with no
// barrier) against consumers with fence.sc, fence.acq_rel, fence.acquire
// or no fence; store buffering; and load buffering. The program only
// counts outcomes. [Tests] says, for each outcome, whether the model
// allows it, forbids it, or requires it of a control.
//
// [Run] builds the program with nvcc for the device present and runs it;
// [Report.Check] fails a forbidden outcome observed or a control outcome
// not observed, and [Report.WriteTable] also lists allowed outcomes the
// hardware never showed. fence.acquire needs sm_90, so on older devices
// its tests report unsupported.
//
//	rep, err := cudalitmus.Run(ctx, "nvcc")
//	if err != nil {
//		return err
//	}
//	rep.WriteTable(os.Stdout)
//	return rep.Check()
//
// On a GB10 every forbidden outcome the suite looks for stayed unobserved,
// and the barrierless publish (mp/no-bar) delivered stale words. Built
// with every fence dropped, the message-passing tests that forbid stale
// words fail; the store- and load-buffering tests do not, because the
// GB10 showed neither 00 in store buffering nor 11 in load buffering even
// without fences, so there those rows are checks no mutation fails.
//
// Package cudaready's TestDeviceLitmus checks ready.cuh's own code; this
// package checks the instructions such protocols are built from.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package cudalitmus
