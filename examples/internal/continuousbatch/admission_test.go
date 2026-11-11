package continuousbatch

import (
	"context"
	"fmt"
	"testing"
	"time"
)

func TestCoalesceDeadline(t *testing.T) {
	now := time.Unix(100, 0)
	old := &sequence{queuedAt: now}
	s := &Scheduler{cfg: Config{BurstCoalesce: 10 * time.Millisecond}}
	for _, tt := range []struct {
		name      string
		age, want time.Duration
	}{
		{"start", 0, 10 * time.Millisecond}, {"arrival", 7 * time.Millisecond, 3 * time.Millisecond}, {"expired", 12 * time.Millisecond, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			queued := []*sequence{old, {queuedAt: now.Add(tt.age)}}
			if got := s.coalesceWaitStep(queued, now.Add(tt.age), s.stepSettings()); got != tt.want {
				t.Fatalf("wait = %v, want %v", got, tt.want)
			}
		})
	}
	s.cfg.BurstCoalesce = 0
	if got := s.coalesceWaitStep([]*sequence{old}, now, s.stepSettings()); got != 0 {
		t.Fatalf("disabled wait = %v", got)
	}
}

type coalesceStreamBackend struct{ fakeBackend }

func (b *coalesceStreamBackend) StartPrefill(reqs []PrefillRequest, report func(int, Result)) {
	b.mu.Lock()
	b.batches = append(b.batches, len(reqs))
	b.mu.Unlock()
	for i := range reqs {
		report(i, Result{Token: Token{ID: 1}})
	}
}

func TestBurstCoalesceDispatch(t *testing.T) {
	backend := &coalesceStreamBackend{}
	s := newTestScheduler(t, backend, Config{MaxActive: 4, MaxBatch: 4, BurstCoalesce: 100 * time.Millisecond})
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	var responses []*Response
	for _, id := range []string{"a", "b", "c"} {
		r, err := s.Submit(ctx, Request{ID: id, MaxTokens: 1})
		if err != nil {
			t.Fatal(err)
		}
		responses = append(responses, r)
	}
	for _, r := range responses {
		select {
		case err := <-r.Done:
			if err != nil {
				t.Fatal(err)
			}
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
	}
	backend.mu.Lock()
	defer backend.mu.Unlock()
	if len(backend.batches) != 1 || backend.batches[0] != 3 {
		t.Fatalf("batches = %v, want [3]", backend.batches)
	}
}

func ExampleAdmissionDecision() {
	d := AdmissionDecision{RequestIDs: []string{"request-1"}, Reason: "burst_coalesce"}
	fmt.Println(d.Reason)
	// Output: burst_coalesce
}

func TestBurstCoalesceCancellationAndBackpressure(t *testing.T) {
	s := newTestScheduler(t, &coalesceStreamBackend{}, Config{MaxActive: 1, MaxQueue: 1, BurstCoalesce: 20 * time.Millisecond})
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	first, err := s.Submit(ctx, Request{ID: "cancel", MaxTokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	second, err := s.Submit(ctx, Request{ID: "keep", MaxTokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Submit(ctx, Request{ID: "full", MaxTokens: 1}); err != ErrQueueFull {
		t.Fatalf("third submit = %v", err)
	}
	first.Cancel()
	select {
	case err := <-first.Done:
		if err != context.Canceled {
			t.Fatalf("canceled = %v", err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	select {
	case err := <-second.Done:
		if err != nil {
			t.Fatal(err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
}

func TestAdmit(t *testing.T) {
	tests := []struct {
		queued, maxActive, running, want int
	}{
		{5, 4, 0, 4},
		{2, 4, 1, 2},
		{5, 4, 3, 1},
		{5, 4, 4, 0},
		{5, 4, 6, 0},
		{0, 4, 0, 0},
	}
	for _, tt := range tests {
		if got := Admit(tt.queued, tt.maxActive, tt.running); got != tt.want {
			t.Errorf("Admit(%d, %d, %d) = %d, want %d", tt.queued, tt.maxActive, tt.running, got, tt.want)
		}
	}
}

func TestCoalesceHold(t *testing.T) {
	t0 := time.Unix(100, 0)
	for _, tt := range []struct {
		name string
		now  time.Duration // since the oldest was queued
		wait time.Duration
		want time.Duration
	}{
		{"off", 0, 0, 0},
		{"off before queued", -time.Second, 0, 0},
		{"negative", 0, -time.Second, 0},
		{"fresh", 0, 30 * time.Millisecond, 30 * time.Millisecond},
		{"part", 10 * time.Millisecond, 30 * time.Millisecond, 20 * time.Millisecond},
		{"due", 30 * time.Millisecond, 30 * time.Millisecond, 0},
		{"late", time.Second, 30 * time.Millisecond, 0},
	} {
		if got := CoalesceHold(t0, t0.Add(tt.now), tt.wait); got != tt.want {
			t.Errorf("%s: CoalesceHold = %v, want %v", tt.name, got, tt.want)
		}
	}
}

func TestDecodeDeadline(t *testing.T) {
	now := time.Unix(100, 0)
	open := now.Add(-5 * time.Millisecond)
	for _, tt := range []struct {
		name     string
		deadline time.Time
		wait     time.Duration
		want     time.Time
	}{
		{"opens", time.Time{}, 20 * time.Millisecond, now.Add(20 * time.Millisecond)},
		{"no wait", time.Time{}, 0, now},
		{"kept", open, 20 * time.Millisecond, open},
	} {
		if got := DecodeDeadline(tt.deadline, now, tt.wait); !got.Equal(tt.want) {
			t.Errorf("%s: DecodeDeadline = %v, want %v", tt.name, got, tt.want)
		}
	}
}
