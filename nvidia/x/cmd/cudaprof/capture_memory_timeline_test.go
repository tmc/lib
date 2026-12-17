package main

import (
	"encoding/hex"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

func TestObserveJournalMemoryTimeline(t *testing.T) {
	for _, tt := range []struct {
		name, payload string
		wantErr       bool
	}{
		{"allocation", `{"kind":"memory_timeline","op":"alloc","api":"cudaMalloc","bytes":512,"start":7,"end":7}`, false},
		{"reversed", `{"kind":"memory_timeline","start":10,"end":9}`, true},
		{"overflow", `{"kind":"memory_timeline","start":1,"end":9223372036854775808}`, true},
		{"unknown kind", `{"kind":"memory_other","start":1,"end":1}`, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "capture.journal")
			sid := [16]byte{1}
			appendRecords(t, path, sid, 1234, 1, []wire.Record{
				{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
				{Kind: wire.KindCapability, Payload: []byte(`{"kind":"capability"}`)},
				{Kind: wire.KindAPI, Payload: []byte(tt.payload)},
				{Kind: wire.KindAPI, Payload: []byte(`{"kind":"api","domain":"driver","start":9,"end":10,"correlation":42}`)},
				{Kind: wire.KindFinalized, Payload: []byte(`{"kind":"finalized","state":"collected"}`)},
			})
			_, _, _, _, apis, _, err := observeJournal(path, hex.EncodeToString(sid[:]), 1234, 0)
			if (err != nil) != tt.wantErr {
				t.Fatalf("observeJournal error = %v, want error %t", err, tt.wantErr)
			}
			if err == nil && (len(apis) != 1 || apis[0].Correlation != 42) {
				t.Errorf("API calls = %+v, want only driver call 42", apis)
			}
		})
	}
}
