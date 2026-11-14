package qualify

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
)

// spResources are SYNTHETIC compiled resources for stagingPlan's kernels:
// no cubin was compiled. Each entry its steps launch whole and in two
// microbatches is listed with the same made-up values.
func spResources() map[string]cudalower.Resources {
	r := cudalower.Resources{Registers: 32, StaticShared: 1024, CodeBytes: 4096}
	return map[string]cudalower.Resources{"sp_norm": r, "sp_gate": r, "sp_up<4>": r, "sp_up<2>": r, "sp_down<4>": r, "sp_down<2>": r}
}

// TestPlanDescriber converts stagingPlan, whole and staged, through
// PlanDescriber: each launch carries the work and resources cudalower
// describes, and a staged one its pool's SMs, as the green context
// reports them through poolSMs.
func TestPlanDescriber(t *testing.T) {
	p := stagingPlan()
	pools := func(s cudalower.Staging) ([]int, error) {
		if s.IsZero() {
			return nil, nil // the whole device
		}
		var sms []int
		for i := range s.Pools() {
			sms = append(sms, 8*s.Segments[i].Groups)
		}
		return sms, nil
	}
	describe := PlanDescriber(spResources(), pools)
	whole, err := KernelrankCandidate(StructuralBeamCandidate{Name: "sp", Plan: p}, describe)
	if err != nil {
		t.Fatal(err)
	}
	s := cudalower.Staging{Segments: []cudalower.Segment{{Steps: []int{0, 1}, Groups: 1}, {Steps: []int{2, 3}, Groups: 3}}, Microbatches: 2}
	staged, err := KernelrankCandidate(StructuralBeamCandidate{Name: "sp staged", Plan: p, Staging: s}, describe)
	if err != nil {
		t.Fatal(err)
	}
	for i, k := range p.Kernels {
		w, err := k.Work()
		if err != nil {
			t.Fatal(err)
		}
		if l := whole.Launches[i]; *l.Work != w || l.Count != 1 || l.SMs != 0 {
			t.Errorf("whole launch %d: work %+v count %d SMs %d, want %+v once on the whole device", i, *l.Work, l.Count, l.SMs, w)
		}
		want := []int{8, 8, 24, 24}[i]
		if l := staged.Launches[i]; l.Count != 2 || l.SMs != want || *l.Registers != 32 {
			t.Errorf("staged launch %d (%s): count %d SMs %d registers %d, want 2 on %d with 32", i, l.Kernel, l.Count, l.SMs, *l.Registers, want)
		}
	}
	if got := staged.Launches[1].Kernel; got != "sp_up<2>" {
		t.Errorf("staged up runs %s, want one microbatch's sp_up<2>", got)
	}
}

// TestPlanDescriberDeclines checks that a candidate PlanDescriber cannot
// describe is declined by RankStructuralBeamPriced, naming why.
func TestPlanDescriberDeclines(t *testing.T) {
	p := stagingPlan()
	s := cudalower.Staging{Segments: []cudalower.Segment{{Steps: []int{0, 1}, Groups: 1}, {Steps: []int{2, 3}, Groups: 3}}, Microbatches: 2}
	missing := spResources()
	delete(missing, "sp_up<2>")
	tests := []struct {
		name    string
		res     map[string]cudalower.Resources
		pools   func(cudalower.Staging) ([]int, error)
		staging cudalower.Staging
		reason  string
	}{
		{"entry not compiled", missing, nil, s, "entry sp_up<2> is not in the cubin"},
		{"no pool SMs", spResources(), nil, s, "no pool SMs"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := StructuralBeamCandidate{Name: "sp", Plan: p, Staging: tt.staging}
			_, err := KernelrankCandidate(c, PlanDescriber(tt.res, tt.pools))
			if !errors.Is(err, ErrNotDescribed) || !strings.Contains(err.Error(), tt.reason) {
				t.Errorf("KernelrankCandidate: %v, want ErrNotDescribed naming %q", err, tt.reason)
			}
			pricing := KernelrankPricing{Predict: func(kernelrank.Decision, kernelrank.Candidate) (float64, error) { return 1, nil }, Describe: PlanDescriber(tt.res, tt.pools)}
			ranked, declined := RankStructuralBeamPriced([]StructuralBeamCandidate{c}, pricing)
			if len(ranked) != 0 || len(declined) != 1 || !strings.Contains(strings.Join(declined[0].Reasons, "; "), tt.reason) {
				t.Errorf("ranked %d, declined %+v; want it declined naming %q", len(ranked), declined, tt.reason)
			}
		})
	}
}
