package qualify

import (
	"reflect"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// implTestCandidate returns a two-stage plan (a grouped tile gemm and an
// expert sum) and its megakernel as a beam candidate named name.
func implTestCandidate(t *testing.T, name string) StructuralBeamCandidate {
	t.Helper()
	const tokens, local, width, routes = 3, 2, 64, 2
	tensor := func(name string, dt cudalower.DType, shape ...int) cudalower.Tensor {
		return cudalower.Tensor{Name: name, DType: dt, Shape: shape}
	}
	plan := &cudalower.Plan{
		Name: name,
		Inputs: []cudalower.Tensor{
			tensor("inter", cudalower.BF16, tokens*routes, width),
			tensor("w2", cudalower.BF16, local, width, width),
			tensor("offsets", cudalower.I32, local+1),
			tensor("post_w", cudalower.BF16, width),
			tensor("slots", cudalower.I32, tokens*routes),
			tensor("weights", cudalower.F32, tokens, routes),
		},
		Temps: []cudalower.Tensor{
			tensor("y", cudalower.BF16, tokens*routes, width),
			tensor("ss", cudalower.F32, tokens*routes, width/32),
		},
		Output: tensor("out", cudalower.F32, tokens, width),
		Kernels: []cudalower.PlanKernel{
			{
				Tile: &cudalower.TileGEMM{
					Name: name + "_down", N: width, K: width, Weight: cudalower.WeightBF16, Out: cudalower.BF16, BM: 64, BN: 64,
					Grouped: true, SumSq: true,
					Epilogue: cudalower.MustLambda("(mul $0 (add 1 $1))"),
					Extras:   []cudalower.Operand{{Name: "post_w", DType: cudalower.BF16, Broadcast: cudalower.PerCol}},
				},
				M: tokens * routes, MaxRows: tokens * routes, Experts: local,
				Args: []string{"inter", "w2", "offsets", "post_w", "y", "ss"},
			},
			{
				ExpertSum: &cudalower.ExpertSum{Name: name + "_esum", Width: width, K: routes, Y: cudalower.BF16, Out: cudalower.F32, Eps: 1e-8},
				Rows:      tokens,
				Args:      []string{"y", "ss", "slots", "weights", "out"},
			},
		},
	}
	mega, err := plan.Megakernel("")
	if err != nil {
		t.Fatal(err)
	}
	return StructuralBeamCandidate{
		Name:          name,
		Plan:          plan,
		Megakernel:    &mega,
		PlanSignature: ComputePlanSignature(plan, &mega),
		EstimatedNs:   1,
	}
}

// withImpl returns c with its megakernel's record changed by set and its
// signature recomputed.
func withImpl(c StructuralBeamCandidate, name string, set func(m *cudalower.Megakernel)) StructuralBeamCandidate {
	m := *c.Megakernel
	m.Stages = slices.Clone(m.Stages)
	set(&m)
	c.Name = name
	c.Megakernel = &m
	c.PlanSignature = ComputePlanSignature(c.Plan, &m)
	return c
}

// implChanges are megakernel records that each differ from the zero record
// in one field.
var implChanges = []struct {
	name string
	set  func(m *cudalower.Megakernel)
}{
	{"rolled", func(m *cudalower.Megakernel) { m.Stages[1].Impl.Rolled = true }},
	{"rolled_stage0", func(m *cudalower.Megakernel) { m.Stages[0].Impl.Rolled = true }},
	{"dry_pass", func(m *cudalower.Megakernel) { m.Stages[1].Impl.DryPass = true }},
	{"preload_l2", func(m *cudalower.Megakernel) {
		m.Stages[1].Impl.Preload = []cudalower.Preload{{Tensor: "slots", Place: cudalower.LoadL2}}
	}},
	{"preload_ring", func(m *cudalower.Megakernel) {
		m.Stages[1].Impl.Preload = []cudalower.Preload{{Tensor: "slots", Place: cudalower.LoadRing}}
	}},
	{"preload_other", func(m *cudalower.Megakernel) {
		m.Stages[1].Impl.Preload = []cudalower.Preload{{Tensor: "weights", Place: cudalower.LoadL2}}
	}},
	{"sentinel", func(m *cudalower.Megakernel) { m.Stages[0].Impl.Handoff = cudalower.HandoffSentinel }},
	{"hint", func(m *cudalower.Megakernel) {
		m.Stages[0].Impl.Hints = []cudalower.LoadHint{{Tensor: "w2", Policy: cudalower.L2PolicyEvictFirst, Spelling: cudalower.SpellCSNC}}
	}},
	{"hint_tensor", func(m *cudalower.Megakernel) {
		m.Stages[0].Impl.Hints = []cudalower.LoadHint{{Tensor: "inter", Policy: cudalower.L2PolicyEvictFirst, Spelling: cudalower.SpellCSNC}}
	}},
	{"hint_policy", func(m *cudalower.Megakernel) {
		m.Stages[0].Impl.Hints = []cudalower.LoadHint{{Tensor: "w2", Policy: cudalower.L2PolicyEvictLast, Spelling: cudalower.SpellCSNC}}
	}},
	{"hint_spelling", func(m *cudalower.Megakernel) {
		m.Stages[0].Impl.Hints = []cudalower.LoadHint{{Tensor: "w2", Policy: cudalower.L2PolicyEvictFirst, Spelling: cudalower.SpellPolicyNC}}
	}},
	{"warm_code", func(m *cudalower.Megakernel) { m.Impl.WarmCodeBlocks = 2 }},
	{"expert_prefetch", func(m *cudalower.Megakernel) { m.Impl.ExpertPrefetch = 2 }},
	{"groups", func(m *cudalower.Megakernel) {
		m.Stages[0].Impl.Groups = []int{0}
		m.Stages[1].Impl.Groups = []int{1}
	}},
	{"groups_other", func(m *cudalower.Megakernel) {
		m.Stages[0].Impl.Groups = []int{1}
		m.Stages[1].Impl.Groups = []int{0}
	}},
}

// TestPlanSignatureZeroImpl checks that a megakernel that makes no
// implementation choice keeps the signature it had before the signature
// read the choices. The digests were computed on the tree before it did.
func TestPlanSignatureZeroImpl(t *testing.T) {
	c := implTestCandidate(t, "moe")
	const (
		withPlan = "63b9948f8976bc86013f7af5df294386e36ea4ecbb4e39963ac7df304d9f1e92"
		megaOnly = "fdad1a0678e1e3c2a4aa1ef1c1ade01775d025772cde30f5b5feee5ae0bada42"
	)
	if got := ComputePlanSignature(c.Plan, c.Megakernel); got != withPlan {
		t.Errorf("signature of plan and megakernel = %s, want %s", got, withPlan)
	}
	if got := ComputePlanSignature(nil, c.Megakernel); got != megaOnly {
		t.Errorf("signature of megakernel alone = %s, want %s", got, megaOnly)
	}
	empty := withImpl(c, "empty", func(m *cudalower.Megakernel) { m.Stages[1].Impl.Preload = []cudalower.Preload{} })
	if empty.PlanSignature != withPlan {
		t.Errorf("an empty preload list changed the signature to %s", empty.PlanSignature)
	}
}

// TestPlanSignatureImpl checks that each implementation choice changes the
// signature, and that no two of the changes share one.
func TestPlanSignatureImpl(t *testing.T) {
	base := implTestCandidate(t, "moe")
	seen := map[string]string{base.PlanSignature: "the zero record"}
	for _, ch := range implChanges {
		sig := withImpl(base, ch.name, ch.set).PlanSignature
		if other, ok := seen[sig]; ok {
			t.Errorf("%s has the signature of %s", ch.name, other)
		}
		seen[sig] = ch.name
	}

	// implChanges must cover every field of both records, or a field the
	// signature misses goes unnoticed.
	if n := reflect.TypeFor[cudalower.StageImpl]().NumField(); n != 6 {
		t.Errorf("StageImpl has %d fields; add the new ones to implChanges", n)
	}
	if n := reflect.TypeFor[cudalower.Preload]().NumField(); n != 2 {
		t.Errorf("Preload has %d fields; add the new ones to implChanges", n)
	}
	if n := reflect.TypeFor[cudalower.LoadHint]().NumField(); n != 3 {
		t.Errorf("LoadHint has %d fields; add the new ones to implChanges", n)
	}
	if n := reflect.TypeFor[cudalower.MegaImpl]().NumField(); n != 2 {
		t.Errorf("MegaImpl has %d fields; add the new ones to implChanges", n)
	}
}

// TestBeamKeepsImplVariants checks that two megakernels that differ in one
// implementation choice are two beam candidates: the beam's deduplication
// keeps both, and neither is taken for the other as the hold-out baseline.
func TestBeamKeepsImplVariants(t *testing.T) {
	base := implTestCandidate(t, "moe")
	count := func(beam []StructuralBeamCandidate, sig string) int {
		n := 0
		for _, c := range beam {
			if c.PlanSignature == sig {
				n++
			}
		}
		return n
	}

	// Control: the same megakernel twice is one candidate.
	twin := withImpl(base, "moe_twin", func(*cudalower.Megakernel) {})
	got, err := ExpandBeamWithProfile([]StructuralBeamCandidate{base, twin}, nil, nil, 16)
	if err != nil {
		t.Fatalf("expand beam of one megakernel twice: %v", err)
	}
	if count(got, base.PlanSignature) != 1 {
		t.Fatalf("beam of one megakernel twice has %d candidates with its signature, want 1", count(got, base.PlanSignature))
	}

	query := MeasuredIdentity{Context: [32]byte{1}, Admission: [32]byte{2}}
	verify := func(MeasuredPair) error { return nil }
	for _, ch := range implChanges {
		variant := withImpl(base, "moe_"+ch.name, ch.set)
		beam, err := ExpandBeamWithProfile([]StructuralBeamCandidate{base, variant}, nil, nil, 16)
		if err != nil {
			t.Fatalf("%s: expand beam: %v", ch.name, err)
		}
		if count(beam, base.PlanSignature) != 1 || count(beam, variant.PlanSignature) != 1 || variant.PlanSignature == base.PlanSignature {
			t.Errorf("%s: beam keeps %d of the megakernel and %d of its variant, want 1 and 1",
				ch.name, count(beam, base.PlanSignature), count(beam, variant.PlanSignature))
		}

		// With no evidence, a candidate with the baseline's signature is
		// passed over as the baseline; any other is reported unevaluated.
		w, err := SelectStructuralBeamWithHoldout(query, base, []StructuralBeamCandidate{twin, variant}, nil, verify)
		if err != nil {
			t.Fatal(err)
		}
		if len(w.Evaluations) != 1 || w.Evaluations[0].Candidate.Name != variant.Name {
			t.Errorf("%s: hold-out evaluated %d candidates, want the variant alone", ch.name, len(w.Evaluations))
		}
	}
}

// TestPlanSignatureBound checks that a bound megakernel signs its groups
// and the block numbering Bind gives them, and not the placement record
// they were checked against. The digest pins the
// encoding of a binding.
func TestPlanSignatureBound(t *testing.T) {
	c := implTestCandidate(t, "moe")
	m := *c.Megakernel
	m.Stages = slices.Clone(m.Stages)
	m.Placement = cudalower.BlockPlacement{SMOrder: []int{0, 1, 2, 3, 4, 5}, SMGroup: []int{0, 0, 0, 1, 1, 1}}
	if got := ComputePlanSignature(c.Plan, &m); got != c.PlanSignature {
		t.Errorf("a placement record changed the signature of an unbound megakernel to %s", got)
	}
	m.Stages[0].Impl.Groups = []int{1}
	m.Stages[1].Impl.Groups = []int{0}
	bound, err := m.Bind()
	if err != nil {
		t.Fatal(err)
	}
	const want = "4e4c0bcc8812a3e7dff2384322a767e88af14304cb4f67a0059e33f316406ab0"
	sig := ComputePlanSignature(c.Plan, &bound)
	if sig != want {
		t.Errorf("signature of the bound megakernel = %s, want %s", sig, want)
	}
	bound.Placement.SMOrder = []int{3, 4, 5, 0, 1, 2}
	if got := ComputePlanSignature(c.Plan, &bound); got != sig {
		t.Errorf("the placement record changed the signature to %s", got)
	}
}
