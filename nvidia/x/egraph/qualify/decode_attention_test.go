package qualify

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// TestQualifyDecodeAttention qualifies a Llama-3.2-1B decode step on an L4
// and checks the span attributes carry the plan the cost model picked. A
// mutant that drops the barrier between a step's cp.async wait and its
// reads must fail the receipt.
func TestQualifyDecodeAttention(t *testing.T) {
	a := cudalower.DecodeAttention{Name: "qual_dattn", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}
	seqlens := []int32{300, 37}
	cfg := cudalower.CostConfig{Device: "NVIDIA L4"}
	r, err := QualifyDecodeAttention(t.Context(), a, seqlens, cfg)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	want, err := a.Plan(seqlens, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !r.Passed() || r.Plan != want || want.Splits < 2 {
		t.Fatalf("receipt %+v, want a split plan %+v within %g", r, want, DecodeAttentionTolerance)
	}
	attrs := r.SpanAttributes()
	for k, v := range map[string]any{
		"egraph.plan_name":      "qual_dattn",
		"egraph.plan_signature": want.Signature("qual_dattn"),
		"egraph.predicted_ns":   int64(want.PredictedNs + 0.5),
	} {
		if attrs[k] != v {
			t.Errorf("%s = %v (%T), want %v (%T)", k, attrs[k], attrs[k], v, v)
		}
	}

	src, err := a.Source()
	if err != nil {
		t.Fatal(err)
	}
	const wait = "        eg_cp_async_wait<1>();\n"
	if strings.Count(src, wait) != 1 {
		t.Fatalf("%q not in source once", wait)
	}
	mut, err := qualifyDecodeAttention(t.Context(), a, strings.Replace(src, wait, "", 1), seqlens, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if mut.Passed() {
		t.Errorf("mutant without the wait passed: %+v", mut)
	} else {
		t.Logf("mutant: worst head relative L2 error %.2e", mut.WorstHeadErr)
	}
}
