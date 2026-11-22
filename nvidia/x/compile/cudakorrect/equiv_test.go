package cudakorrect

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
)

func TestEquivalenceStage(t *testing.T) {
	const baseline = ".text.k:\n /*0000*/ MOV R0, 0x1 ;\n /*0010*/ STG.E [RZ], R0 ;\n /*0020*/ EXIT ;\n"
	tests := []struct {
		name, sass string
		want       hotswap.Outcome
	}{
		{"same", baseline, hotswap.OutcomeOK},
		{"different", ".text.k:\n /*0000*/ MOV R0, 0x2 ;\n /*0010*/ STG.E [RZ], R0 ;\n /*0020*/ EXIT ;\n", hotswap.OutcomeWrongAnswer},
		{"missing", "", "unknown"},
		{"unmodeled", ".text.k:\n /*0000*/ MADEUP R0 ;\n /*0010*/ EXIT ;\n", "unknown"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			runner := Runner{BaselineSASS: baseline}
			v, err := runner.Evaluate(t.Context(), Candidate{Entry: "k", SASS: tt.sass})
			if err != nil || v.Stage != StageEquiv || v.Outcome != tt.want || v.Pass != (tt.want == hotswap.OutcomeOK) {
				t.Fatalf("verdict = %+v, err = %v, want %s", v, err, tt.want)
			}
			if tt.want == hotswap.OutcomeWrongAnswer && v.Counterexample == nil {
				t.Fatal("difference has no witness")
			}
		})
	}
}
