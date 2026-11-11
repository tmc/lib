package virtualclock_test

import (
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/virtualclock"
)

func TestNow(t *testing.T) {
	c := virtualclock.New(3 * time.Nanosecond)
	for _, want := range []uint64{3, 6, 9} {
		if got := c.Now(); got != want {
			t.Fatalf("Now() = %d, want %d", got, want)
		}
	}
	if got := c.Elapsed(); got != 9 {
		t.Fatalf("Elapsed() = %v, want 9ns", got)
	}
	if got := c.Elapsed(); got != 9 {
		t.Fatalf("second Elapsed() = %v, want 9ns: Elapsed must not advance", got)
	}
	if c.Step() != 3 {
		t.Fatalf("Step() = %v, want 3ns", c.Step())
	}
}

func TestAdvance(t *testing.T) {
	c := virtualclock.New(time.Microsecond)
	for _, tt := range []struct {
		d    time.Duration
		want time.Duration
	}{
		{5 * time.Millisecond, 5 * time.Millisecond},
		{0, 5 * time.Millisecond},
		{-time.Second, 5 * time.Millisecond},
		{time.Nanosecond, 5*time.Millisecond + time.Nanosecond},
	} {
		c.Advance(tt.d)
		if got := c.Elapsed(); got != tt.want {
			t.Fatalf("after Advance(%v), Elapsed() = %v, want %v", tt.d, got, tt.want)
		}
	}
}

// TestConcurrentReads checks that reads from many goroutines each advance
// the shared time once and return distinct times.
func TestConcurrentReads(t *testing.T) {
	const readers, reads = 8, 20000
	c := virtualclock.New(time.Nanosecond)
	seen := make([][]uint64, readers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for r := range readers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start // overlap the reads, or one reader may finish before the next starts
			for range reads {
				seen[r] = append(seen[r], c.Now())
			}
		}()
	}
	close(start)
	wg.Wait()
	all := make(map[uint64]bool)
	for _, s := range seen {
		for _, v := range s {
			if all[v] {
				t.Fatalf("time %d returned twice", v)
			}
			all[v] = true
		}
	}
	if got := c.Elapsed(); got != readers*reads {
		t.Fatalf("Elapsed() = %v, want %dns", got, readers*reads)
	}
}

func TestNewRejectsZeroStep(t *testing.T) {
	for _, step := range []time.Duration{0, -1} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("New(%v) did not panic", step)
				}
			}()
			virtualclock.New(step)
		}()
	}
}

func TestWall(t *testing.T) {
	now := virtualclock.Wall()
	a := now()
	time.Sleep(time.Millisecond)
	if b := now(); b < a+uint64(time.Millisecond) {
		t.Fatalf("Wall advanced %dns over a 1ms sleep", b-a)
	}
}
