package obsotlp

import (
	"testing"
)

func TestTransferSpan(t *testing.T) {
	r := Transfer{ID: "op1", Operation: "put", Backend: "fabric", SourceDevice: 0, DestinationDevice: 1, Bytes: 4096, StartNs: 100, EndNs: 200, Failed: true, Report: 3}
	s, err := TransferSpan(DeterministicTraceID("capture"), "", r)
	if err != nil {
		t.Fatal(err)
	}
	if s.Status != 2 || s.Attrs["transfer.status"] != "error" {
		t.Fatal("failure lost")
	}
	if _, err = InspectExport([]Span{s}); err != nil {
		t.Fatal(err)
	}
	if _, ok := s.Attrs["transfer.commit_group"]; ok {
		t.Fatal("unknown commit group emitted")
	}
	r.CommitGroup = 1
	s, err = TransferSpan(s.TraceID, "", r)
	if err != nil || s.Attrs["transfer.commit_group"] != uint32(1) {
		t.Fatalf("known commit group lost: %+v, %v", s, err)
	}
	r.EndNs = r.StartNs
	if _, err = TransferSpan(s.TraceID, "", r); err == nil {
		t.Fatal("zero duration admitted")
	}
}
