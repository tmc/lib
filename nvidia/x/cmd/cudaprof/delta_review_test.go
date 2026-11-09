package main

import "testing"

func TestInferEngineKernelEvidenceFirst(t *testing.T) {
	for _, tc := range []struct {
		arm, path string
		keys      []string
		want      string
	}{
		{"ours-vs-ds4", "/Users/tmc/tmp/lib-ds4-parity/ours", []string{"ServeEmbed"}, "ours"},
		{"vllm", "/captures/ds4", []string{"hc_split_test"}, "ds4"},
		{"ds4", "/captures/ours", []string{"vllm::decode"}, "vllm"},
	} {
		if got := inferEngineName(tc.arm, tc.path, tc.keys); got != tc.want {
			t.Errorf("%v: got %s", tc, got)
		}
	}
}

func TestDeltaGateDifferentComputation(t *testing.T) {
	report := &DeltaReport{Arms: []*DeltaArm{{Name: "base"}, {Name: "target"}}, Computation: []DeltaComputation{{Verdict: computationDifferent}}}
	if gate := evaluateDeltaGate(report); gate.Passed {
		t.Fatalf("accepted different computation: %+v", gate)
	}
}
