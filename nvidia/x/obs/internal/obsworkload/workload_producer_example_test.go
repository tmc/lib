package obsworkload_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsworkload"
)

func ExampleJoinActivities() {
	p := obsworkload.ProcessGenID{PID: 1, Generation: 2}
	sub := obsworkload.HostSubmission{Process: p, OpID: 9, Symbol: "native", Workload: obsworkload.WorkloadIdentity{Process: p, RunID: "run"}, Provenance: obsworkload.ProvenanceCUPTI, EvidenceRef: "annotation", Context: obsworkload.ContextStreamID{Context: 3, Stream: 4}}
	b := obsworkload.ActivityBatch{Session: "session", Run: "run", Process: p, ClockEpoch: "producer-epoch", EvidenceRef: "capture", ExternalKind: cupti.ExternalCorrelationKindCustom0, Records: []cuptix.ActivityRecord{
		{Kind: cupti.ActivityKindConcurrentKernel, CorrelationID: 7, ContextID: 3, StreamID: 4},
		{Kind: cupti.ActivityKindExternalCorrelation, CorrelationID: 7, ExternalKind: cupti.ExternalCorrelationKindCustom0, ExternalID: 9},
	}}
	joins, err := obsworkload.JoinActivities(b, []obsworkload.HostSubmission{sub})
	fmt.Println(joins[0].Join.Outcome, err)
	// Output: exact <nil>
}
