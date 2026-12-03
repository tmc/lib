// Package cudakorrect implements a staged kernel correctness harness and
// deterministic txtar iteration bundle emitter for CUDA C, PTX, Tile IR,
// and SASS candidates.
//
// Candidates pass through up to four stages, cheapest signal first:
//
//  1. Static ([RunStatic]): parameter ABI checks via [hotswap.CheckABI],
//     PTX syntax and derived memory contracts via [ptxast.Parse] and
//     [hotswap.DeriveContract], Tile IR verification via [tileir.Module.Verify],
//     SASS shared-memory bounds and barrier checks via [sass.CheckSharedBounds]
//     and [sass.CheckBarriers], and caller-supplied static checks.
//  2. HostEmu ([RunHostEmu]): host CPU execution of CUDA C via
//     [hostemu.Run] against frozen inputs and reference outputs. Every output
//     buffer is prefilled with NaN/sentinel bytes ([hostemu.Poison]) before
//     launch so unwritten elements fail explicitly.
//  3. Equiv ([StageEquiv]): optional bounded SASS bisimulation via
//     [sass.CompareEquiv], abstaining as unknown on unmodeled side effects.
//  4. Oracle ([OracleFunc]): an optional external or native GPU oracle hook
//     such as a [hotswap] fixture runner.
//
// This package measures correctness only. Device timing and throughput are
// never measured here and are always listed in [Verdict.Unmeasured]. A
// kernelreceipt/v0 file (receipt/kernelreceipt.json) is bundled only when a
// caller supplies a validated [receipt.Receipt] backed by real compiled
// baseline and candidate identities; HostEmu-only runs never fabricate one.
//
// Basic usage:
//
//	r := &cudakorrect.Runner{HostEmu: spec}
//	sess, err := cudakorrect.NewSession(cudakorrect.SessionConfig{
//		RunID:          "run-001",
//		KernelName:     "saxpy",
//		BaselineSource: baselineCU,
//		Runner:         r,
//	})
//	iter, err := sess.Submit(ctx, cudakorrect.Candidate{Source: candidateCU})
//	archive, err := sess.FormatBundle(iter.Record.Iteration)
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package cudakorrect
