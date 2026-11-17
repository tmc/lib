package rank

import (
	"errors"
	"strings"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// TestQualifyDecodeAttention qualifies a Llama-3.2-1B decode step on an L4
// and checks the span attributes carry the plan the cost model picked. A
// mutant that drops the barrier between a step's cp.async wait and its
// reads must fail the receipt.
func TestQualifyDecodeAttention(t *testing.T) {
	a := cudalower.DecodeAttention{Name: "qual_dattn", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}
	seqlens := []int32{300, 37}
	cfg := cudalower.CostConfig{Device: "NVIDIA L4"}
	r, err := QualifyDecodeAttention(t.Context(), a, cudalower.AttentionVariant{}, seqlens, cfg)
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
	mut, err := qualifyDecodeAttention(t.Context(), a, cudalower.AttentionVariant{}, strings.Replace(src, wait, "", 1), seqlens, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if mut.Passed() {
		t.Errorf("mutant without the wait passed: %+v", mut)
	} else {
		t.Logf("mutant: worst head relative L2 error %.2e", mut.WorstHeadErr)
	}
}

// TestQualifyDecodeAttentionVariant qualifies a Gemma-style local layer
// (window, softcap) with sinks on a kernel compiled with those paths, and
// checks the span signature names them. A kernel without the sinks path
// must refuse the same layer before launch.
func TestQualifyDecodeAttentionVariant(t *testing.T) {
	a := cudalower.DecodeAttention{Name: "qual_dattn_var", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16,
		Variants: cudalower.AttnWindow | cudalower.AttnSoftcap | cudalower.AttnSinks}
	av := cudalower.AttentionVariant{Window: 128, Theta: 10000, Softcap: 1.5, Sinks: true}
	cfg := cudalower.CostConfig{Device: "NVIDIA L4"}
	r, err := QualifyDecodeAttention(t.Context(), a, av, []int32{300, 37}, cfg)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if !r.Passed() {
		t.Fatalf("receipt %+v did not pass", r)
	}
	if sig := r.SpanAttributes()["egraph.plan_signature"].(string); !strings.HasSuffix(sig, "/variants=window+softcap+sinks") {
		t.Errorf("signature %q does not name the variant paths", sig)
	}
	// 300 tokens attend 128 keys: the plan is sized for the window.
	if r.Plan.Splits*r.Plan.Chunk < 128 || r.Plan.Splits*r.Plan.Chunk >= 300 {
		t.Errorf("plan %+v not sized for a 128-key window", r.Plan)
	}

	a.Variants = cudalower.AttnWindow | cudalower.AttnSoftcap
	if _, err := QualifyDecodeAttention(t.Context(), a, av, []int32{300, 37}, cfg); err == nil || !strings.Contains(err.Error(), "needs sinks") {
		t.Errorf("kernel without sinks: error %v, want a refusal naming sinks", err)
	}
}
