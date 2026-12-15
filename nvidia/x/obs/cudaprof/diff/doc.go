// Package diff implements a pure, stateless 1-, 2-, or 3-way factual diff
// over CUDA profile snapshots.
//
// Call [Compare] with an optional baseline, an optional previous run, and a
// required candidate [Snapshot]:
//
//	d := diff.Compare(base, prev, cand)
//	if d.ExitCode == diff.ExitBlocked {
//		// inspect d.BlockedBy, d.Gates, d.Ops, and d.Memory
//	}
//
// Every telemetry stream and gate carries an explicit [Status]
// ([StatusMeasured], [StatusUnmeasured], or [StatusUnsupported]) so missing
// telemetry is never silently treated as zero or pass.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package diff
