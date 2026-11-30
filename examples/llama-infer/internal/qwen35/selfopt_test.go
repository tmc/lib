package qwen35

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func TestSelfOptHotspot(t *testing.T) {
	timed := advise.Item{
		Location:        advise.Location{Kernel: selfOptKernel},
		DeviceTimeNanos: 6000,
		EvidenceLevel:   advise.EvidenceObserved,
	}
	for _, test := range []struct {
		name   string
		report *advise.Report
		want   bool
	}{
		{"timed", &advise.Report{Items: []advise.Item{timed}}, true},
		{"missing", nil, false},
		{"compile only", &advise.Report{CompileOnly: true, Items: []advise.Item{timed}}, false},
		{"sample only", &advise.Report{SampleOnly: true, Items: []advise.Item{timed}}, false},
		{"other kernel", &advise.Report{Items: []advise.Item{{Location: advise.Location{Kernel: "other"}, DeviceTimeNanos: 6000, EvidenceLevel: advise.EvidenceObserved}}}, false},
		{"not timed", &advise.Report{Items: []advise.Item{{Location: timed.Location, EvidenceLevel: advise.EvidenceObserved}}}, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			if got := selfOptHotspot(test.report); got != test.want {
				t.Errorf("hotspot = %v, want %v", got, test.want)
			}
		})
	}
}

func TestSelfOptCandidates(t *testing.T) {
	candidates, err := selfOptCandidates()
	if err != nil {
		t.Fatal(err)
	}
	if len(candidates) != 2 {
		t.Fatalf("got %d candidates, want 2", len(candidates))
	}
	const target = "void " + selfOptKernel + "("
	var normalized []string
	for i, blocks := range []int{2, 4} {
		candidate := candidates[i]
		declaration := fmt.Sprintf("void __launch_bounds__(128, %d) %s(", blocks, selfOptKernel)
		if strings.Count(candidate.source, declaration) != 1 || strings.Count(candidate.source, "__global__") != 1 {
			t.Errorf("%s must contain exactly one launch-bounded kernel", candidate.name)
		}
		normalized = append(normalized, strings.Replace(candidate.source, declaration, target, 1))
	}
	if normalized[0] != normalized[1] {
		t.Fatal("candidate bodies differ beyond launch bounds")
	}
	_, body, _ := strings.Cut(normalized[0], target)
	if body == "" || !strings.Contains(KernelSourceCUDA, target+body) {
		t.Fatal("candidate body does not match the serving kernel")
	}
}
