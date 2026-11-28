package rank

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// stagingPlan is a four-step plan over 4 rows: norm, projection, gate,
// projection with a residual.
func stagingPlan() *cudalower.Plan {
	const rows, d, n = 4, 256, 256
	norm := cudalower.RowKernel{
		Name:    "sp_norm",
		D:       d,
		Inputs:  []cudalower.RowTensor{{Name: "x", DType: cudalower.F32, Kind: cudalower.RowData}},
		Values:  []cudalower.RowValue{{Name: "ss", Reduce: "sum", Body: cudalower.MustLambda("(mul $0 $0)"), Args: []string{"x"}}, {Name: "y", Body: cudalower.MustLambda("(mul $0 (rsqrt (add (div $1 256) 1e-5)))"), Args: []string{"x", "ss"}}},
		Outputs: []cudalower.RowTensor{{Name: "out", DType: cudalower.BF16, Kind: cudalower.RowData, Value: "y"}},
	}
	up := cudalower.SkinnyGEMM{Name: "sp_up", N: n, K: d, MaxM: rows, Weight: cudalower.WeightBF16, Out: cudalower.F32}
	gate := cudalower.RowKernel{
		Name:    "sp_gate",
		D:       n,
		Inputs:  []cudalower.RowTensor{{Name: "h", DType: cudalower.F32, Kind: cudalower.RowData}},
		Values:  []cudalower.RowValue{{Name: "gv", Body: cudalower.MustLambda("(silu $0)"), Args: []string{"h"}}},
		Outputs: []cudalower.RowTensor{{Name: "out", DType: cudalower.BF16, Kind: cudalower.RowData, Value: "gv"}},
	}
	down := cudalower.SkinnyGEMM{Name: "sp_down", N: d, K: n, MaxM: rows, Weight: cudalower.WeightBF16, Out: cudalower.F32,
		Epilogue: cudalower.MustLambda("(add $0 $1)"),
		Extras:   []cudalower.Operand{{Name: "resid", DType: cudalower.F32, Broadcast: cudalower.Full}}}
	return &cudalower.Plan{
		Name: "sp",
		Inputs: []cudalower.Tensor{
			{Name: "x", DType: cudalower.F32, Shape: []int{rows, d}},
			{Name: "w_up", DType: cudalower.BF16, Shape: []int{n, d}},
			{Name: "w_down", DType: cudalower.BF16, Shape: []int{d, n}},
		},
		Temps: []cudalower.Tensor{
			{Name: "xn", DType: cudalower.BF16, Shape: []int{rows, d}},
			{Name: "h", DType: cudalower.F32, Shape: []int{rows, n}},
			{Name: "g", DType: cudalower.BF16, Shape: []int{rows, n}},
		},
		Output: cudalower.Tensor{Name: "sp_out", DType: cudalower.F32, Shape: []int{rows, d}},
		Kernels: []cudalower.PlanKernel{
			{Row: &norm, Rows: rows, Args: []string{"x", "xn"}},
			{GEMM: &up, M: rows, Args: []string{"xn", "w_up", "h"}},
			{Row: &gate, Rows: rows, Args: []string{"h", "g"}},
			{GEMM: &down, M: rows, Args: []string{"g", "w_down", "x", "sp_out"}},
		},
	}
}

// unstagedSignature is ComputePlanSignature(stagingPlan(), nil) as the
// tree computed it before staged candidates existed.
const unstagedSignature = "1cf0c9aff849fdf39073b95d24cecd02c283bf4e35870f4f6ec2f05d37eed19d"

func TestComputeStagedPlanSignature(t *testing.T) {
	p := stagingPlan()
	if got := ComputePlanSignature(p, nil); got != unstagedSignature {
		t.Errorf("ComputePlanSignature = %s, want %s", got, unstagedSignature)
	}
	if got := ComputeStagedPlanSignature(p, nil, cudalower.Staging{}); got != unstagedSignature {
		t.Errorf("ComputeStagedPlanSignature(zero staging) = %s, want %s", got, unstagedSignature)
	}
	seg := func(groups int, steps ...int) cudalower.Segment {
		return cudalower.Segment{Steps: steps, Groups: groups}
	}
	tests := []struct {
		s    cudalower.Staging
		want string
	}{
		{cudalower.Staging{Segments: []cudalower.Segment{seg(2, 0, 1), seg(2, 2, 3)}, Microbatches: 2}, "dc7918fda5253cc85cde303c18a7375b6be92b0840303bfa79db699ac223d323"},
		{cudalower.Staging{Segments: []cudalower.Segment{seg(2, 0, 1), seg(2, 2, 3)}, Microbatches: 4}, "0e7ae1eaa0938f2a705bcacd5d4ef924009626627ddd2dfb33f421b7dc1987f5"},
		{cudalower.Staging{Segments: []cudalower.Segment{seg(1, 0, 1), seg(3, 2, 3)}, Microbatches: 2}, "8c1b88c1ac3240ca23bff54471ad0f219e11177085d98b0f4587c0aa39657dcb"},
		{cudalower.Staging{Segments: []cudalower.Segment{seg(2, 0), seg(2, 1, 2, 3)}, Microbatches: 2}, "0df1d5e9c49be8ed8651fd1368072654f57a5eadb8b1d5974db5bc7bc91c5df6"},
		{cudalower.Staging{Segments: []cudalower.Segment{seg(1, 0), seg(2, 1, 2), seg(1, 3)}, Microbatches: 2}, "bf2382d6fd9ad3e7766a992e4fa186d25b56ce8a679f6e92274b9600fc2fde0e"},
		{cudalower.Staging{Segments: []cudalower.Segment{seg(1, 0), seg(2, 1, 2), seg(1, 3)}, Microbatches: 2, ShareEnds: true}, "56bb54dc25df998b8c7c39a0fa9f554d7d1b1acfd92b642ce94ba3929c64893f"},
	}
	seen := map[string]bool{unstagedSignature: true}
	for _, tt := range tests {
		if err := p.CheckStaging(tt.s, 4); err != nil {
			t.Fatal(err)
		}
		got := ComputeStagedPlanSignature(p, nil, tt.s)
		if got != tt.want {
			t.Errorf("ComputeStagedPlanSignature(%v) = %s, want %s", tt.s, got, tt.want)
		}
		if seen[got] {
			t.Errorf("ComputeStagedPlanSignature(%v) = %s, which another staging has", tt.s, got)
		}
		seen[got] = true
	}
}

func TestStagedCandidates(t *testing.T) {
	base := StructuralBeamCandidate{Name: "sp", Plan: stagingPlan(), EstimatedNs: 1000}
	base.PlanSignature = ComputePlanSignature(base.Plan, nil)
	space := cudalower.StagingSpace{Groups: 4, MaxSegments: 3, Microbatches: []int{1, 2, 4}, Limit: 1000}
	staged, err := StagedCandidates(base, 0, 4, space)
	if err != nil {
		t.Fatal(err)
	}
	if want := space.Count(4); len(staged) != want {
		t.Errorf("StagedCandidates returned %d, want %d", len(staged), want)
	}
	seen := map[string]bool{base.PlanSignature: true}
	for _, c := range staged {
		if c.Staging.IsZero() {
			t.Fatalf("candidate %s is not staged", c.Name)
		}
		if seen[c.PlanSignature] {
			t.Errorf("candidate %s signs as another: %s", c.Name, c.PlanSignature)
		}
		seen[c.PlanSignature] = true
		if c.EstimatedNs != 0 {
			t.Errorf("candidate %s carries estimate %v", c.Name, c.EstimatedNs)
		}
		raw, err := json.Marshal(c)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(raw), `"staging":`) {
			t.Errorf("candidate %s marshals without its staging: %s", c.Name, raw)
		}
	}
	if raw, _ := json.Marshal(base); strings.Contains(string(raw), `"staging"`) {
		t.Errorf("unstaged candidate marshals a staging: %s", raw)
	}

	mega := base
	mega.Megakernel = &cudalower.Megakernel{Name: "sp_mega"}
	if _, err := StagedCandidates(mega, 0, 4, space); !errors.Is(err, ErrStagedMegakernel) {
		t.Errorf("StagedCandidates(megakernel) = %v, want %v", err, ErrStagedMegakernel)
	}
	if _, err := StagedCandidates(staged[0], 0, 4, space); err == nil {
		t.Errorf("StagedCandidates(staged) succeeded")
	}
}

func TestRankStructuralBeamDeclinesStaged(t *testing.T) {
	plan := stagingPlan()
	base := StructuralBeamCandidate{Name: "sp", Plan: plan, PlanSignature: ComputePlanSignature(plan, nil), EstimatedNs: 1000}
	other := StructuralBeamCandidate{Name: "sp_other", Plan: plan, PlanSignature: "other", EstimatedNs: 900}
	staged, err := StagedCandidates(base, 0, 4, cudalower.StagingSpace{Groups: 4, MaxSegments: 2, Microbatches: []int{2}, Limit: 100})
	if err != nil {
		t.Fatal(err)
	}
	// A staged candidate given the time of a priced one is still declined,
	// not ranked as a tie.
	tie := staged[0]
	tie.EstimatedNs = base.EstimatedNs
	beam := append([]StructuralBeamCandidate{base, tie, other}, staged[1:]...)

	ranked, declined := RankStructuralBeam(beam)
	if len(ranked) != 2 || ranked[0].Name != "sp_other" || ranked[1].Name != "sp" {
		var names []string
		for _, c := range ranked {
			names = append(names, c.Name)
		}
		t.Errorf("ranked %v, want [sp_other sp]", names)
	}
	if len(declined) != len(staged) {
		t.Errorf("declined %d, want %d", len(declined), len(staged))
	}
	for _, d := range declined {
		if d.Reason() != ErrNoConcurrencyFact.Error() {
			t.Errorf("candidate %s declined for %q, want %q", d.Candidate.Name, d.Reason(), ErrNoConcurrencyFact)
		}
	}

	if _, err := ExpandBeamWithProfile([]StructuralBeamCandidate{tie}, nil, nil, 10); !errors.Is(err, ErrNoConcurrencyFact) {
		t.Errorf("ExpandBeamWithProfile(staged) = %v, want %v", err, ErrNoConcurrencyFact)
	}
}
