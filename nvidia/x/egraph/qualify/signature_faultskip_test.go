package qualify

import "testing"

// TestPlanSignatureFaultSkip checks that FaultSkip false leaves a plan's
// signature as it was before the option existed (unstagedSignature) and
// that FaultSkip true, which changes the kernels' source, changes it.
func TestPlanSignatureFaultSkip(t *testing.T) {
	p := stagingPlan()
	if got := ComputePlanSignature(p, nil); got != unstagedSignature {
		t.Errorf("FaultSkip false: signature %s, want %s", got, unstagedSignature)
	}
	for i, k := range p.Kernels {
		if k.GEMM == nil {
			continue
		}
		q := stagingPlan()
		g := *q.Kernels[i].GEMM
		g.FaultSkip = true
		q.Kernels[i].GEMM = &g
		if got := ComputePlanSignature(q, nil); got == unstagedSignature {
			t.Errorf("FaultSkip true on kernel %d (%s): signature unchanged", i, g.Name)
		}
	}
}
