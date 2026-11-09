package continuousbatch

import (
	"context"
	"testing"
	"time"
)

func TestRequestObservation(t *testing.T) {
	observations := make(chan RequestObservation, 2)
	s, err := New(&fakeBackend{}, Config{MaxActive: 1, MaxQueue: 2, MaxBatch: 1, ObserveRequest: func(o RequestObservation) { observations <- o }})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	trace := new(int)
	resp, err := s.Submit(context.Background(), Request{ID: "r", Prompt: "x", MaxTokens: 3, Trace: trace})
	if err != nil {
		t.Fatal(err)
	}
	for range resp.Tokens {
	}
	if err := <-resp.Done; err != nil {
		t.Fatal(err)
	}
	select {
	case o := <-observations:
		if o.ID != "r" || o.Trace != trace || !o.FirstToken || o.TTFT < 0 || o.MaxITL < 0 || o.Err != nil {
			t.Fatalf("observation: %+v", o)
		}
	case <-time.After(time.Second):
		t.Fatal("missing completion observation")
	}
	select {
	case o := <-observations:
		t.Fatalf("duplicate observation: %+v", o)
	default:
	}
}
