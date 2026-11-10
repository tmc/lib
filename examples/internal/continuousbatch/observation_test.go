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
	before := time.Now()
	resp, err := s.Submit(context.Background(), Request{ID: "r", Prompt: "x", PromptTokenIDs: []int32{7, 8}, MaxTokens: 3, Trace: trace})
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
		if o.PromptTokens != 2 || o.Generated != 3 || o.SubmittedAt.Before(before) || o.SubmittedAt.After(time.Now()) {
			t.Fatalf("observation load: prompt %d, generated %d, submitted %v (test began %v)", o.PromptTokens, o.Generated, o.SubmittedAt, before)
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

func TestLoadCountsPrefilling(t *testing.T) {
	backend := &pressurePrefillBackend{started: make(chan struct{}), unblock: make(chan struct{})}
	s, err := New(backend, Config{MaxActive: 1, MaxQueue: 2})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	for _, id := range []string{"a", "b"} {
		if _, err := s.Submit(context.Background(), Request{ID: id, Prompt: "x", MaxTokens: 2}); err != nil {
			t.Fatal(err)
		}
	}
	<-backend.started
	want := Load{Queued: 1, Prefilling: 1}
	deadline := time.Now().Add(5 * time.Second)
	for s.Load() != want {
		if time.Now().After(deadline) {
			t.Fatalf("Load() = %+v, want %+v", s.Load(), want)
		}
		time.Sleep(time.Millisecond)
	}
	if m := s.Metrics(); m.Prefilling != 1 {
		t.Fatalf("Metrics().Prefilling = %d, want 1", m.Prefilling)
	}
}
