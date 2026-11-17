package timeline

import (
	"fmt"
	"testing"
)

// TestCorrelationsLaunchDomain covers a PyTorch capture's split domains: a
// framework kernel has only a runtime launch record, a cuBLAS kernel only a
// driver one, so each single domain leaves part of the capture unlinked and
// the launch domain links every kernel to the one record it has.
func TestCorrelationsLaunchDomain(t *testing.T) {
	r := Records{
		Activities: []Activity{
			{Journal: "j", Correlation: 1, Subtype: "kernel"}, // torch: runtime only
			{Journal: "j", Correlation: 2, Subtype: "kernel"}, // cuBLAS: driver only
			{Journal: "j", Correlation: 3, Subtype: "kernel"}, // both: the runtime call is the link
			{Journal: "j", Correlation: 4, Subtype: "kernel"}, // repeated in runtime
			{Journal: "j", Correlation: 5, Subtype: "memcpy"}, // transfers link as in driver
			{Journal: "j", Correlation: 9, Subtype: "kernel"}, // no record
		},
		Calls: []Call{
			{Journal: "j", Domain: "runtime", Process: 1, Thread: 2, Correlation: 1, Start: 1, End: 2},
			{Journal: "j", Domain: "driver", Process: 1, Thread: 2, Correlation: 2, Start: 3, End: 4},
			{Journal: "j", Domain: "runtime", Process: 1, Thread: 2, Correlation: 3, Start: 5, End: 8},
			{Journal: "j", Domain: "driver", Process: 1, Thread: 2, Correlation: 3, Start: 6, End: 7},
			{Journal: "j", Domain: "runtime", Process: 1, Thread: 2, Correlation: 4, Start: 9, End: 10},
			{Journal: "j", Domain: "runtime", Process: 1, Thread: 2, Correlation: 4, Start: 11, End: 12},
			{Journal: "j", Domain: "driver", Process: 1, Thread: 2, Correlation: 5, Start: 13, End: 14},
			{Journal: "j", Domain: "runtime", Process: 1, Thread: 2, Correlation: 5, Start: 13, End: 15},
		},
	}
	type link struct {
		api  string
		call int
	}
	for _, tt := range []struct {
		domain string
		want   []link
	}{
		{"launch", []link{{"matched", 0}, {"matched", 1}, {"matched", 2}, {"ambiguous", -1}, {"matched", 6}, {"missing", -1}}},
		{"runtime", []link{{"matched", 0}, {"missing", -1}, {"matched", 2}, {"ambiguous", -1}, {"unsupported", -1}, {"missing", -1}}},
		{"driver", []link{{"missing", -1}, {"matched", 1}, {"matched", 3}, {"missing", -1}, {"matched", 6}, {"missing", -1}}},
	} {
		got := Correlations(r, tt.domain)
		for i, w := range tt.want {
			if got[i].APIStatus != w.api || got[i].Call != w.call {
				t.Errorf("%s: activity %d (correlation %d): %s call %d, want %s call %d", tt.domain, i, r.Activities[i].Correlation, got[i].APIStatus, got[i].Call, w.api, w.call)
			}
		}
	}
	if got := Correlations(r, "either")[0].APIStatus; got != "unsupported" {
		t.Errorf("unknown domain: %s, want unsupported", got)
	}
}

func ExampleCorrelations_launch() {
	r := Records{
		Activities: []Activity{{Journal: "j", Correlation: 1}, {Journal: "j", Correlation: 2}},
		Calls: []Call{
			{Journal: "j", Domain: "runtime", Process: 1, Thread: 2, Correlation: 1},
			{Journal: "j", Domain: "driver", Process: 1, Thread: 2, Correlation: 2},
		},
	}
	for _, domain := range []string{"runtime", "driver", "launch"} {
		links := Correlations(r, domain)
		fmt.Println(domain, links[0].APIStatus, links[1].APIStatus)
	}
	// Output:
	// runtime matched missing
	// driver missing matched
	// launch matched matched
}
