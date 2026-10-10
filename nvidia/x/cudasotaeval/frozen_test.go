package cudasotaeval

import (
	"math"
	"testing"
)

func TestFrozenProtocolRejectsMutation(t *testing.T) {
	p := DefaultProtocol(PhaseQualification)
	if err := p.Freeze(); err != nil {
		t.Fatal(err)
	}
	p.Workloads[0].Concurrency++
	if err := p.Validate(); err == nil {
		t.Fatal("accepted mutated frozen workload")
	}
}

func TestProtocolRejectsNonFiniteBudget(t *testing.T) {
	for _, value := range []float64{math.NaN(), math.Inf(1), -1} {
		p := DefaultProtocol(PhaseQualification)
		p.Budgets.MaxRSSGrowthMB = value
		if err := p.Validate(); err == nil {
			t.Fatalf("accepted budget %v", value)
		}
	}
}
