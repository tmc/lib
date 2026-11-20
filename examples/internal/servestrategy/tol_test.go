package servestrategy

import (
	"slices"
	"testing"
)

func TestTolJoinCovers(t *testing.T) {
	for _, tt := range []struct {
		name       string
		a, b, want Tol
	}{
		{"exact", Exact, Exact, Exact},
		{"batch", Exact, BatchVariant, BatchVariant},
		{"lossy-implies-batch", Exact, Lossy("kv"), Tol{Batch: true, Lossy: []string{"kv"}}},
		{"same-field", Lossy("kv"), Lossy("kv"), Lossy("kv")},
		{"two-fields", Lossy("precision"), Lossy("kv"), Tol{Batch: true, Lossy: []string{"kv", "precision"}}},
	} {
		got := tt.a.Join(tt.b)
		if got.Batch != tt.want.Batch || !slices.Equal(got.Lossy, tt.want.Lossy) {
			t.Errorf("%s: %s.Join(%s) = %s, want %s", tt.name, tt.a, tt.b, got, tt.want)
		}
		if !got.Covers(tt.a) || !got.Covers(tt.b) {
			t.Errorf("%s: join %s does not cover its operands", tt.name, got)
		}
	}
	if Lossy("kv").Covers(Lossy("precision")) || BatchVariant.Covers(Lossy("kv")) || Exact.Covers(BatchVariant) {
		t.Error("Covers claims a tolerance it does not gate")
	}
}

// TestTwoLossyOverTolerance checks a strategy with two lossy changes is
// refused for tolerance, not ranked: no joint bound is claimed.
func TestTwoLossyOverTolerance(t *testing.T) {
	var rules []Rule
	for _, r := range Rules() {
		if r.Name == "weights-f32" || r.Name == "kv-fp8" {
			rules = append(rules, r)
		}
	}
	res, err := Search(BaselineTerm(), rules, GB10(), shortWorkload(t, 8), Options{})
	if err != nil {
		t.Fatal(err)
	}
	want := Baseline()
	want.Precision, want.KV = "f32", "fp8"
	found := false
	for _, r := range res.OverTolerance {
		if r.Strategy == want {
			found = true
		}
	}
	if !found {
		t.Errorf("%s not over tolerance; over tolerance: %v", want, res.OverTolerance)
	}
}

// TestBatchShapeExactOnlyInvariant checks the one way a batching rewrite
// is exact: from a batch-invariant base, a slots change derived by the
// batch-shape rule resolves to exact; from the baseline it resolves to
// batch-variant.
func TestBatchShapeExactOnlyInvariant(t *testing.T) {
	var rules []Rule
	for _, r := range Rules() {
		if r.Name == "batch-shape" {
			rules = append(rules, r)
		}
	}
	for _, inv := range []bool{false, true} {
		base := BaselineTerm()
		if inv {
			base.Arg = "on" // the outermost operator is invariant
		}
		b, err := Flatten(base)
		if err != nil || b.BatchInvariant != inv {
			t.Fatalf("base %s: %v", base, err)
		}
		g, err := NewGraph(base)
		if err != nil {
			t.Fatal(err)
		}
		if err := g.Saturate(rules, 4); err != nil {
			t.Fatal(err)
		}
		ds, err := g.Derivations(1 << 10)
		if err != nil {
			t.Fatal(err)
		}
		n := 0
		for _, d := range ds {
			s, err := Flatten(d.Term)
			if err != nil || s == b {
				continue
			}
			n++
			got := d.Tol.Resolve(b.BatchInvariant && s.BatchInvariant)
			want := BatchVariant
			if inv {
				want = Exact
			}
			if got.String() != want.String() {
				t.Errorf("invariant=%v: %s resolves to %s, want %s", inv, s, got, want)
			}
		}
		if n == 0 {
			t.Errorf("invariant=%v: no batch-shape derivations", inv)
		}
	}
}
