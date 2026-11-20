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
//   - The zero Tol is exact: the outputs are those of the baseline bit
//     for bit. Only rewrites that leave the flattened strategy unchanged
//     are exact, and batch-shape changes between two batch-invariant
//     strategies (Shape, below); nothing measured is.
//   - Shape is a batch-shape change: it changes only which rows share a
//     step (slots, batch wait, burst coalescing). It is exact when both
//     strategies execute batch-invariantly and batch-variant otherwise;
//     Resolve decides. Batch invariance is the only way a batching
//     rewrite can claim bit identity.
//   - Batch is batch-variant: the step composition (rows per step,
//     padding, chunk boundaries, kernel choice) may change, so the
//     floating-point reduction order may change, and argmax may flip on
//     near-ties. On GB10 bf16 serving the baseline itself is not
//     batch-invariant (2 of 8 outputs change alone against batched,
//     DECISIONS 2026-11-19 serve-trace), so the candidate is judged
//     against the baseline's own spread: servepair -parity and
//     -invariance.
//   - Forms names the computations a phase now does in a different but
//     equivalent form (prefill rows attended by the decode kernel; MLA
//     weight absorption): never exact, and not bounded by the batch
//     spread, so each needs a stated prefill-against-decode tolerance.
//     A form Tol is also Batch.
//   - Lossy names the numerics changes (weight or KV precision): their
//     outputs differ beyond reassociation, and need a reference-logits
//     gate and a paired quality gate. A lossy Tol is also Batch.
//
// Join is conservative: batch-variant changes compose to batch-variant
// because one servepair run judges the whole strategy against the
// baseline's spread, but no bound is claimed for two form or lossy
// changes together, since each was bounded against its own base. Search
// rejects a strategy whose Tol has more than MaxApprox of them.
type Tol struct {
	Shape bool
	Batch bool
	Forms []string // sorted, unique
	Lossy []string // sorted, unique
}

// MaxApprox is the number of form and lossy changes a strategy may carry.
const MaxApprox = 1

var (
	Exact        = Tol{}
	BatchShape   = Tol{Shape: true}
	BatchVariant = Tol{Batch: true}
)

// Lossy returns the tolerance of a lossy change to the named field.
func Lossy(field string) Tol { return Tol{Batch: true, Lossy: []string{field}} }

// Form returns the tolerance of computing name in a different form.
func Form(name string) Tol { return Tol{Batch: true, Forms: []string{name}} }

func union(a, b []string) []string {
	l := append(slices.Clone(a), b...)
	slices.Sort(l)
	return slices.Compact(l)
}

// Join returns the tolerance of a strategy reached by both changes.
func (a Tol) Join(b Tol) Tol {
	t := Tol{Forms: union(a.Forms, b.Forms), Lossy: union(a.Lossy, b.Lossy)}
	t.Batch = a.Batch || b.Batch || len(t.Forms) > 0 || len(t.Lossy) > 0
	t.Shape = (a.Shape || b.Shape) && !t.Batch
	return t
}

// Resolve returns a with a batch-shape change made exact if invariant
// (both strategies execute batch-invariantly) and batch-variant if not.
func (a Tol) Resolve(invariant bool) Tol {
	if a.Shape {
		a.Shape = false
		a.Batch = !invariant
	}
	return a
}

// Approx returns the number of form and lossy changes a carries.
func (a Tol) Approx() int { return len(a.Forms) + len(a.Lossy) }

// Covers reports whether a claims at least as much as b: every change b
// needs a gate for, a gates.
func (a Tol) Covers(b Tol) bool {
	switch {
	case b.Batch && !a.Batch,
		b.Shape && !a.Shape && !a.Batch:
		return false
	}
	for _, f := range b.Forms {
		if !slices.Contains(a.Forms, f) {
			return false
		}
	}
	for _, f := range b.Lossy {
		if !slices.Contains(a.Lossy, f) {
			return false
		}
	}
	return true
}

// Rank orders tolerances for extraction: exact, batch-shape,
// batch-variant, then by the number of form and lossy changes. Shape
// ranks below Batch so that, of two derivations of one strategy, the
// batch-shape one is kept: it may resolve to exact.
func (a Tol) Rank() int {
	switch {
	case a.Approx() > 0:
		return 2 + a.Approx()
	case a.Batch:
		return 2
	case a.Shape:
		return 1
	}
	return 0
}

func (a Tol) String() string {
	var p []string
	if len(a.Forms) > 0 {
		p = append(p, "form("+strings.Join(a.Forms, ",")+")")
	}
	if len(a.Lossy) > 0 {
		p = append(p, "lossy("+strings.Join(a.Lossy, ",")+")")
	}
	switch {
	case len(p) > 0:
		return strings.Join(p, "+")
	case a.Batch:
		return "batch-variant"
	case a.Shape:
		return "batch-shape"
	}
	return "exact"
}

// Gates returns the gates a strategy with resolved tolerance a must
// pass. The reference-logits and form gates are owed: serve-trace's FP64
// logits gate and logprob-parity's prefill-against-forced-decode check
// have not landed.
func (a Tol) Gates() []string {
	var g []string
	if a.Batch {
		g = append(g, "servepair -parity", "servepair -invariance")
	}
	if len(a.Forms) > 0 {
		g = append(g, "prefill-vs-forced-decode parity at a stated tolerance (logprob-parity, owed)")
	}
	if len(a.Lossy) > 0 {
		g = append(g, "reference-logits gate (owed)", "ais quality gate")
	}
	return g
}

// fieldTol returns the tolerance of the change d, the numerics table
// rule tolerances are checked against. Precision, serving weight storage
// and an fp8 KV cache change the numbers themselves. slots, batch wait
// and burst coalescing change only which rows share a step: batch-shape.
// Every other change alters how rows are padded or chunked, or which
// kernel or layout runs them: batch-variant. A chunk change is not
// batch-shape: chunk boundaries decide which prompt rows are attended a
// tile at a time and which one at a time (serve_cuda.go:1147-1166), and
// no batch-invariant contract here fixes that. That includes a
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
	case d.Name == "slots", d.Name == "batch_wait_ms", d.Name == "burst_coalesce_ms":
		return BatchShape
	}
	return BatchVariant
}

// Required returns the least tolerance that covers changing a to b: the
// join of each changed field's and of the kernel forms that change
// (formTol). It is not resolved; Resolve it with
// a.BatchInvariant && b.BatchInvariant for the gates.
func Required(a, b Strategy) Tol {
	t := formTol(Kernels(a), Kernels(b))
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
