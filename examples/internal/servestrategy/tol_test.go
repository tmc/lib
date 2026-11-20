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
