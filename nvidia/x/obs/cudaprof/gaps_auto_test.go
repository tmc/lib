package cudaprof

import (
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"testing"
)

func TestGapTimingDomainAuto(t *testing.T) {
	records := timeline.Records{
		Activities: []timeline.Activity{{Journal: "worker", Subtype: "kernel", Correlation: 1}},
		Calls:      []timeline.Call{{Journal: "worker", Domain: "runtime", Correlation: 1, Start: 10, End: 20}},
	}
	domain, lookup, coverage, err := selectGapAPIs(records, "auto")
	if err != nil || domain != "runtime" || coverage.DriverMatched != 0 || coverage.RuntimeMatched != 1 || !coverage.RuntimeTried {
		t.Fatalf("selection = %q %+v %v", domain, coverage, err)
	}
	if got, ok := lookup(records.Activities[0]); !ok || got.Start != 10 {
		t.Fatalf("lookup = %+v %t", got, ok)
	}
	records.Calls = append(records.Calls, timeline.Call{Journal: "worker", Domain: "driver", Correlation: 1, Start: 21, End: 22})
	domain, _, coverage, err = selectGapAPIs(records, "auto")
	if err != nil || domain != "driver" || coverage.DriverMatched != 1 || coverage.RuntimeTried {
		t.Fatalf("adequate driver selection = %q %+v %v", domain, coverage, err)
	}
}
