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
	preamble, incumbent, err := selfOptIncumbentSource()
	if err != nil {
		t.Fatal(err)
	}
	candidates, err := selfOptCandidates()
	if err != nil {
		t.Fatal(err)
	}
	if len(candidates) != 3 {
		t.Fatalf("got %d candidates, want 3", len(candidates))
	}
	seen := map[string]bool{preamble + incumbent: true}
	for i, c := range candidates {
		t.Run(c.name, func(t *testing.T) {
			if strings.Count(c.source, "void "+selfOptKernel+"(") != 1 ||
				strings.Count(c.source, "__global__") != 1 {
				t.Fatal("candidate must contain exactly the selected kernel")
			}
			if seen[c.source] || (i < 2 && !strings.Contains(c.source, fmt.Sprintf("int tiles = %d;", 2*(i+1)))) {
				t.Fatal("candidate is not a distinct schedule")
			}
			seen[c.source] = true
			wantRows := 4
			if c.name == "paired-rows" {
				wantRows = 8
			}
			if c.rowsPerBlock != wantRows {
				t.Fatalf("got %d rows per block, want %d", c.rowsPerBlock, wantRows)
			}
		})
	}
}
