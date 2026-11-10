// Package changeadmission runs a candidate change through a fixed sequence of
// gates and writes a receipt that a reviewer can recheck instead of reread.
//
// A [Candidate] is a patch at a stated base or a change to one setting, and
// names the incumbent it is compared against. A [Sequence] runs five gates in
// a fixed order: host, mutant, parity, paired and held-out. The first gate
// that does not pass stops the run; the gates after it are recorded as
// NOT_RUN. A gate that fails makes the candidate REJECTED, and a gate that
// could not run, or whose evidence is incomplete, makes it WITHHELD. Only a
// candidate that passes every gate is RETAINED.
//
// A gate's verdict is computed from its evidence, never taken from its
// runner: denominators must be nonzero, skips are counted apart from passes,
// a mutant must change what runs and be rejected by a named gate, and a timing
// effect must clear the A/A floors of both arms and the sign test. Every gate
// that passes must cite at least one run record. Records are written by the
// sequence, stamped with the run's ID and hashed as written; evidence files
// shipped inside the candidate are never read and are only listed in the
// receipt.
//
// [Verify] rechecks a receipt against its records: it refuses a record whose
// bytes no longer match the receipt's hash, a record from another run or gate,
// and any gate status or verdict that its evidence does not support. For the
// host and timing gates it also derives the evidence from the records with
// the gate's [Derivation], so a receipt whose evidence was edited
// consistently with its statuses is still refused.
//
// The timing gates are judged by [pairedtiming.Judge] and
// [pairedtiming.Decide], the one rule for timing claims; this package does
// not define its own. [Verdict] is the admission outcome over all gates.
// Lane 99's regime admission (regime.Controller.Admit in
// examples/internal/regime) still reports admission as a nil error rather
// than a Verdict.
package changeadmission
