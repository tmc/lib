package advisecheck

import (
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"testing"
)

func item(rule, kernel string) advise.Item {
	return advise.Item{Rule: rule, Severity: advise.SeverityCost, Location: advise.Location{Kernel: kernel}}
}

// TestAgree checks the A/A comparison against identical replicates, and
// that each kind of change it exists to see moves its count.
func TestAgree(t *testing.T) {
	ref := &advise.Report{Items: []advise.Item{item("a", "k1"), item("b", "k2"), item("c", "k3"), item("d", "k4")}}
	tests := []struct {
		name                          string
		rep                           *advise.Report
		top1, top3, ruleSet, sequence int
	}{
		{"identical", &advise.Report{Items: append([]advise.Item(nil), ref.Items...)}, 1, 1, 1, 1},
		{"renamed kernel", &advise.Report{Items: []advise.Item{item("a", "x1"), item("b", "k2"), item("c", "k3"), item("d", "k4")}}, 1, 1, 1, 0},
		{"top two swapped", &advise.Report{Items: []advise.Item{item("b", "k2"), item("a", "k1"), item("c", "k3"), item("d", "k4")}}, 0, 0, 1, 0},
		{"rank 4 dropped", &advise.Report{Items: []advise.Item{item("a", "k1"), item("b", "k2"), item("c", "k3")}}, 1, 1, 0, 0},
		{"new rule at rank 3", &advise.Report{Items: []advise.Item{item("a", "k1"), item("b", "k2"), item("e", "k3"), item("d", "k4")}}, 1, 0, 0, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a := Agree([]string{"ref", "rep"}, []*advise.Report{ref, tt.rep})
			if a.Replicates != 1 || a.Top1 != tt.top1 || a.Top3 != tt.top3 || a.RuleSet != tt.ruleSet || a.Sequence != tt.sequence {
				t.Errorf("got %+v, want top1 %d top3 %d rule set %d sequence %d", a, tt.top1, tt.top3, tt.ruleSet, tt.sequence)
			}
			if (tt.sequence == 0) != (len(a.Changes) == 1) {
				t.Errorf("changes = %q", a.Changes)
			}
		})
	}
}
