package cudaotlp

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/ncclinspector"
	"github.com/tmc/lib/nvidia/x/nccljoin"
)

func ExampleNCCLCollectiveSpans() {
	// Joined records alone have no calibrated arrival/data-ready timestamps.
	scope := nccljoin.Scope{Capture: "capture", Job: "job", Epoch: "epoch"}
	group := nccljoin.Collective{Communicator: "comm", Name: "allreduce", Expected: []int{0, 1}}
	spans, err := NCCLCollectiveSpans("0123456789abcdef0123456789abcdef", "", scope, group, nil)
	fmt.Println(len(spans), err)
	// Output: 0 <nil>
}

func TestNCCLPhaseProvenance(t *testing.T) {
	r := collectiveFixture()
	group := nccljoin.Collective{Communicator: r.Communicator, Name: r.Operation, Sequence: 17, Expected: r.Expected}
	for _, phase := range r.Ranks {
		group.Observations = append(group.Observations, nccljoin.Observation{Capture: "dump17", Header: ncclinspector.Header{ID: r.Communicator, Rank: phase.Clock.Rank}, Collective: ncclinspector.Collective{Name: r.Operation, Sequence: 17, Bytes: 4096, TimingSource: "globaltimer"}})
	}
	scope := nccljoin.Scope{Capture: "capture", Job: "job", Epoch: "epoch"}
	phases := map[int]CollectiveRank{0: r.Ranks[0], 1: r.Ranks[1]}
	spans, err := NCCLCollectiveSpans("0123456789abcdef0123456789abcdef", "", scope, group, phases)
	if err != nil || len(spans) != 2 {
		t.Fatalf("%v %v", spans, err)
	}
	if _, err = MarshalTraces(spans, nil); err != nil {
		t.Fatal(err)
	}
	for _, span := range spans {
		for key, want := range map[string]any{"bytes": uint64(4096), "collective.observation_capture": "dump17", "collective.job": "job", "collective.timing_source": "globaltimer", "collective.sequence": "17"} {
			if span.Attrs[key] != want {
				t.Fatalf("%s = %v want %v", key, span.Attrs[key], want)
			}
		}
	}
	if _, err := InspectExport(spans); err != nil {
		t.Fatal(err)
	}
	delete(phases, 1)
	if _, err = NCCLCollectiveSpans("0123456789abcdef0123456789abcdef", "", scope, group, phases); err == nil {
		t.Fatal("missing phases accepted")
	}
	phases[1] = r.Ranks[1]
	group.Observations = append(group.Observations, group.Observations[0])
	if _, err = NCCLCollectiveSpans("0123456789abcdef0123456789abcdef", "", scope, group, phases); err == nil {
		t.Fatal("repeated dumps silently selected")
	}
}
