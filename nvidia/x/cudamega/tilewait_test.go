package cudamega

import (
	"context"
	"errors"
	"testing"
	"time"
)

func TestPollDone(t *testing.T) {
	errQuery := errors.New("query failed")
	tests := []struct {
		name      string
		timeout   time.Duration // zero means a context canceled before the call
		readyAt   int           // the call that first reports done; 0 never
		fail      bool
		want      []error
		wantCalls int // -1 means any
	}{
		{name: "ready", timeout: time.Minute, readyAt: 3, wantCalls: 3},
		{name: "query error", timeout: time.Minute, fail: true, want: []error{errQuery}, wantCalls: 1},
		{name: "deadline", timeout: 50 * time.Millisecond, want: []error{ErrTileRunning, context.DeadlineExceeded}, wantCalls: -1},
		{name: "canceled", want: []error{ErrTileRunning, context.Canceled}, wantCalls: 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(context.Background())
			if tt.timeout > 0 {
				ctx, cancel = context.WithTimeout(context.Background(), tt.timeout)
			} else {
				cancel()
			}
			defer cancel()
			calls := 0
			done := func() (bool, error) {
				calls++
				if tt.fail {
					return false, errQuery
				}
				return tt.readyAt > 0 && calls >= tt.readyAt, nil
			}
			ch := make(chan error, 1)
			go func() { ch <- pollDone(ctx, done) }()
			var err error
			select {
			case err = <-ch:
			case <-time.After(5 * time.Second):
				t.Fatal("pollDone still running 5 s after a 50 ms deadline")
			}
			if len(tt.want) == 0 && err != nil {
				t.Fatalf("pollDone = %v, want nil", err)
			}
			for _, w := range tt.want {
				if !errors.Is(err, w) {
					t.Errorf("pollDone = %v, want it to match %v", err, w)
				}
			}
			if tt.wantCalls >= 0 && calls != tt.wantCalls {
				t.Errorf("pollDone called done %d times, want %d", calls, tt.wantCalls)
			}
			if tt.wantCalls < 0 && calls < 2 {
				t.Errorf("pollDone called done %d times before the deadline, want it to keep polling", calls)
			}
		})
	}
}
