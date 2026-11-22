package kernelcheck

import (
	"errors"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestPostParityLaunches(t *testing.T) {
	tests := []struct {
		rounds, want int
	}{
		{10, 4},
		{40, 5},
		{200, 25},
		{1000, 125},
	}
	for _, tt := range tests {
		at, err := postParityLaunches(tt.rounds)
		if err != nil {
			t.Fatal(err)
		}
		if len(at) != tt.rounds {
			t.Errorf("postParityLaunches(%d) has %d entries, want %d", tt.rounds, len(at), tt.rounds)
		}
		n := 0
		for _, c := range at {
			if c {
				n++
			}
		}
		if n != tt.want {
			t.Errorf("postParityLaunches(%d) checks %d launches, want %d", tt.rounds, n, tt.want)
		}
	}
}

func TestTimingObservation(t *testing.T) {
	post := &receipt.PostParity{Checked: 5, Passed: 4}
	flushed := receipt.Timing{N: 1 << 20, Rounds: 40, L2: receipt.L2Flushed, L2Bytes: 24 << 20, L2ScrubBytes: 96 << 20,
		PersistenceReset: true, PostParity: post, Verdict: receipt.Fail}
	tests := []struct {
		name    string
		pt      PairedTimingResult
		wantErr error
		want    *receipt.Timing
	}{
		{
			name:    "failed parity before timing",
			pt:      PairedTimingResult{Correctness: receipt.Correctness{Verdict: receipt.Fail}, Reason: "cand: 3 mismatches"},
			wantErr: errNotTimed,
		},
		{
			name: "failed post-timing parity keeps the timing evidence",
			pt:   PairedTimingResult{Correctness: receipt.Correctness{Verdict: receipt.Fail}, Timing: flushed, PostParity: post},
			want: &flushed,
		},
		{
			name: "passed",
			pt: PairedTimingResult{Correctness: receipt.Correctness{Verdict: receipt.Pass},
				Timing:     receipt.Timing{Rounds: 40, PostParity: &receipt.PostParity{Checked: 5, Passed: 5}, Verdict: receipt.Pass},
				PostParity: &receipt.PostParity{Checked: 5, Passed: 5}},
			want: &receipt.Timing{Rounds: 40, PostParity: &receipt.PostParity{Checked: 5, Passed: 5}, Verdict: receipt.Pass},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := timingObservation(&tt.pt)
			if tt.wantErr != nil {
				if !errors.Is(err, tt.wantErr) || got != nil {
					t.Fatalf("timingObservation = %+v, %v; want nil, %v", got, err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("timingObservation = %+v, want %+v", got, tt.want)
			}
		})
	}
}
