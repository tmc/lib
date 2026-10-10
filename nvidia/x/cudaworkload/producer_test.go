package cudaworkload

import (
	"context"
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
)

func TestActivityProducerFrozenLinks(t *testing.T) {
	p := ProcessGenID{1, 2}
	sub := HostSubmission{Process: p, OpID: 9, Workload: WorkloadIdentity{Process: p, RunID: "run"}, Provenance: ProvenanceCUPTI, Context: ContextStreamID{3, 4}, EvidenceRef: "annotation"}
	raw := cuptiactivity.Record{Kind: cupti.ActivityKindConcurrentKernel, CorrelationID: 7, ContextID: 3, StreamID: 4, Start: 10, End: 20, Complete: true}
	link := cuptiactivity.Record{Kind: cupti.ActivityKindExternalCorrelation, CorrelationID: 7, ExternalID: 9, ExternalKind: cupti.ExternalCorrelationKindCustom0}
	b := ActivityBatch{Session: "s", Run: "run", ClockEpoch: "epoch", EvidenceRef: "raw", Process: p, ExternalKind: cupti.ExternalCorrelationKindCustom0, Records: []cuptiactivity.Record{raw, link}}
	out, err := JoinActivities(b, []HostSubmission{sub})
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 || out[0].Join.Outcome != OutcomeExact || out[0].Record != raw || out[0].ClockEpoch != "epoch" {
		t.Fatalf("unexpected join: %+v", out)
	}
	bad := link
	bad.ExternalID = 10
	b.Records = append(b.Records, bad)
	out, err = JoinActivities(b, []HostSubmission{sub})
	if err != nil || out[0].Join.Outcome != OutcomeAmbiguous {
		t.Fatalf("contradiction admitted: %+v %v", out, err)
	}
	b.Records = []cuptiactivity.Record{raw}
	out, err = JoinActivities(b, []HostSubmission{sub})
	if err != nil || out[0].Join.Outcome != OutcomeMissing {
		t.Fatal("unmapped identity admitted")
	}
	b.Records = []cuptiactivity.Record{raw, link}
	raw.GraphID = 3
	b.Records[0] = raw
	out, err = JoinActivities(b, []HostSubmission{sub})
	if err != nil || out[0].Join.Outcome == OutcomeExact {
		t.Fatal("graph replay inferred")
	}
	b.MaxRecords = 1
	if _, err = JoinActivities(b, []HostSubmission{sub}); err == nil {
		t.Fatal("bound ignored")
	}
}

type balancedHook struct {
	id        uint64
	push, pop int
}

func (h *balancedHook) Push(_ cupti.ExternalCorrelationKind, id uint64) error {
	h.id = id
	h.push++
	return nil
}
func (h *balancedHook) Pop(_ cupti.ExternalCorrelationKind) (uint64, error) {
	h.pop++
	return h.id, nil
}
func TestNativeOperationCancellation(t *testing.T) {
	h := new(balancedHook)
	a := NewAnnotator(ProcessGenID{1, 2}, "work", WithRunID("run"), WithCorrelationHook(h))
	_, s := a.Begin(context.Background(), "op")
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := s.NativeOperation(ctx, ContextStreamID{}, "native", "ref", func() error { t.Fatal("called after cancellation"); return nil })
	if !errors.Is(err, context.Canceled) || h.push != 1 || h.pop != 1 {
		t.Fatalf("unbalanced cancellation: %v %+v", err, h)
	}
}
