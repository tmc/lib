package servestrategy

import (
	"fmt"
	"slices"
	"strings"
)

// A Tol is how far a strategy's outputs may be from the baseline's, and
// so which gates must pass before it is believed. Tolerances form a
// lattice under Join:
//
//   - The zero Tol is exact: the server is started with identical
//     settings, so the outputs are those of the baseline bit for bit.
//     Only rewrites that leave the flattened strategy unchanged are
//     exact; nothing measured is.
//   - Batch is batch-variant: the step composition (rows per step,
//     padding, chunk boundaries, kernel choice) may change, so the
//     floating-point reduction order may change, and argmax may flip on
//     near-ties. Bit identity is not claimed. On GB10 bf16 serving the
//     baseline itself is not batch-invariant (2 of 8 outputs change
//     alone against batched, DECISIONS 2026-11-19 serve-trace), so the
//     candidate is judged against the baseline's own spread: servepair
//     -parity and -invariance.
//   - Lossy names the numerics changes (weight or KV precision): their
//     outputs differ beyond reassociation, and need a reference-logits
//     gate and a paired quality gate. A lossy Tol is also Batch.
//
// Join is conservative: batch-variant changes compose to batch-variant
// because one servepair run judges the whole strategy against the
// baseline's spread, but no bound is claimed for two lossy changes
// together, since each was bounded against its own base. Search rejects
// a strategy whose Tol has more than MaxLossy lossy changes.
type Tol struct {
	Batch bool
	Lossy []string // sorted, unique
}

// MaxLossy is the number of lossy changes a strategy may carry.
const MaxLossy = 1

var (
	Exact        = Tol{}
	BatchVariant = Tol{Batch: true}
)

// Lossy returns the tolerance of a lossy change to the named field.
func Lossy(field string) Tol { return Tol{Batch: true, Lossy: []string{field}} }

// Join returns the tolerance of a strategy reached by both changes.
func (a Tol) Join(b Tol) Tol {
	l := append(slices.Clone(a.Lossy), b.Lossy...)
	slices.Sort(l)
	return Tol{Batch: a.Batch || b.Batch || len(l) > 0, Lossy: slices.Compact(l)}
}

// Covers reports whether a claims at least as much as b: every change b
// needs a gate for, a gates.
func (a Tol) Covers(b Tol) bool {
	if b.Batch && !a.Batch {
		return false
	}
	for _, f := range b.Lossy {
		if !slices.Contains(a.Lossy, f) {
			return false
		}
	}
	return true
}

// Rank orders tolerances for extraction: exact, batch-variant, then by
// the number of lossy changes.
func (a Tol) Rank() int {
	switch {
	case len(a.Lossy) > 0:
		return 1 + len(a.Lossy)
	case a.Batch:
		return 1
	}
	return 0
}

func (a Tol) String() string {
	switch {
	case len(a.Lossy) > 0:
		return "lossy(" + strings.Join(a.Lossy, ",") + ")"
	case a.Batch:
		return "batch-variant"
	}
	return "exact"
}

// Gates returns the gates a strategy with tolerance a must pass. The
// reference-logits gate is owed: serve-trace's FP64 logits gate has not
// landed.
func (a Tol) Gates() []string {
	var g []string
	if a.Batch {
		g = append(g, "servepair -parity", "servepair -invariance")
	}
	if len(a.Lossy) > 0 {
		g = append(g, "reference-logits gate (owed)", "ais quality gate")
	}
	return g
}

// fieldTol returns the tolerance of the change d, the numerics table
// rule tolerances are checked against. Precision, serving weight storage
// and an fp8 KV cache change the numbers themselves. Every other change
// alters only which rows share a step, how they are padded or chunked,
// or which kernel or layout runs them: batch-variant. That includes a
// paged KV layout, which holds the same float32 values as the dense one
// (engine_other.go: the block pool holds float32), and max_seq_len,
// since attention split counts may depend on it and no proof says
// otherwise. stages is batch-variant although a one-GB10 PP split
// matched 256/256 outputs (DECISIONS 2026-11-19): a measurement is not
// a proof.
func fieldTol(d FieldDiff) Tol {
	switch {
	case d.Name == "precision", d.Name == "weight_dtype":
		return Lossy(d.Name)
	case d.Name == "kv" && (d.Old == "fp8" || d.New == "fp8"):
		return Lossy("kv")
	}
	return BatchVariant
}

// Required returns the least tolerance that covers changing a to b.
func Required(a, b Strategy) Tol {
	t := Exact
	for _, d := range Diff(a, b) {
		t = t.Join(fieldTol(d))
	}
	return t
}

// checkCovers reports an error if claimed does not cover the change
// from a to b.
func checkCovers(what string, claimed Tol, a, b Strategy) error {
	if need := Required(a, b); !claimed.Covers(need) {
		return fmt.Errorf("%s claims %s but changes %s, which needs %s", what, claimed, fieldNames(Diff(a, b)), need)
	}
	return nil
}

func fieldNames(d []FieldDiff) string {
	n := make([]string, len(d))
	for i, f := range d {
		n[i] = f.Name
	}
	return strings.Join(n, ",")
}
