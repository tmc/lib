package main

import (
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestBatchArgmaxReceiptPairedRounds(t *testing.T) {
	o := batchArgmaxReceiptOptions{vocab: 128256, warmup: 20, rounds: 24, seed: 1, threshold: 1.02}
	type call struct{ fixture, arm int }
	var seen []call
	fixture := 0
	prepare := func(test int) error { fixture = test; return nil }
	want := batchArgmaxCampaignExpected(o.vocab)
	resets := 0
	reset := func() error { resets++; return nil }
	measure := func(arm int) (int32, time.Duration, error) {
		if resets != len(seen)+1 {
			t.Fatalf("measurement %d has %d resets", len(seen)+1, resets)
		}
		seen = append(seen, call{fixture, arm})
		return want[fixture], time.Duration(2-arm) * time.Microsecond, nil
	}
	pairs, timing, err := measureBatchArgmaxPairs(o, prepare, reset, measure)
	if err != nil || timing == nil || timing.Verdict != receipt.Pass || timing.CI95 != [2]float64{2, 2} ||
		timing.BaselineMedianUs != 2 || timing.CandidateMedianUs != 1 || timing.OrderRandomization != receipt.OrderInterleavedPCG64 {
		t.Fatalf("timing = %+v, %v", timing, err)
	}
	if !timing.PersistenceReset || timing.PostParity == nil ||
		*timing.PostParity != (receipt.PostParity{Checked: o.rounds, Passed: o.rounds}) {
		t.Fatalf("persistence reset = %t, post parity = %+v", timing.PersistenceReset, timing.PostParity)
	}
	firsts := [2]int{}
	for i, pair := range pairs {
		first := 0
		if pair.CandidateFirst {
			first = 1
		}
		firsts[first]++
		if pair.Fixture != i%2 || pair.ElapsedNS != [2]int64{2000, 1000} ||
			seen[2*i] != (call{pair.Fixture, first}) || seen[2*i+1] != (call{pair.Fixture, 1 - first}) {
			t.Fatalf("pair %d records wrong order or events: %+v", i, pair)
		}
	}
	if firsts[0] == 0 || firsts[1] == 0 {
		t.Fatal("fixture draw should exercise both arm orderings")
	}
	replay, _, err := measureBatchArgmaxPairs(o, prepare, reset, measure)
	if err != nil || !reflect.DeepEqual(replay, pairs) {
		t.Fatal("paired order did not replay deterministically")
	}
	_, slower, err := measureBatchArgmaxPairs(o, prepare, reset, func(arm int) (int32, time.Duration, error) {
		return want[fixture], time.Duration(arm+1) * time.Microsecond, nil
	})
	if err != nil || slower == nil || slower.Verdict != receipt.Fail || slower.CI95 != [2]float64{0.5, 0.5} {
		t.Fatalf("regression = %+v, %v", slower, err)
	}
	for _, tt := range []struct {
		name    string
		measure func(int) (int32, time.Duration, error)
		want    string
	}{
		{"zero duration", func(int) (int32, time.Duration, error) { return want[fixture], 0, nil }, "nonpositive CUDA event"},
		{"wrong candidate token", func(arm int) (int32, time.Duration, error) {
			if arm == 1 {
				return -1, time.Microsecond, nil
			}
			return want[fixture], time.Microsecond, nil
		}, "arm 1: BatchArgmax token -1"},
		{"failed read", func(int) (int32, time.Duration, error) { return 0, 0, errors.New("readback failed") }, "readback failed"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, timing, err := measureBatchArgmaxPairs(o, prepare, reset, tt.measure)
			if got != nil || timing != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("failed trial returned %v, %+v, %v", got, timing, err)
			}
		})
	}
	resetErr := errors.New("device reset failed")
	got, timing, err := measureBatchArgmaxPairs(o, prepare, func() error { return resetErr }, func(int) (int32, time.Duration, error) {
		t.Fatal("launched after reset failed")
		return 0, 0, nil
	})
	if got != nil || timing != nil || !errors.Is(err, resetErr) {
		t.Fatalf("failed reset returned %v, %+v, %v", got, timing, err)
	}
}

func TestBatchArgmaxReceiptCleanupRequiresDrain(t *testing.T) {
	for _, drainFailed := range []bool{false, true} {
		var calls []string
		owner := func(name string) func() error {
			return func() error { calls = append(calls, name); return nil }
		}
		o := batchArgmaxReceiptOwners{
			release: []func() error{owner("module"), owner("buffer"), owner("event")},
			streamClose: func() error {
				calls = append(calls, "drain-and-close")
				if drainFailed {
					return errors.New("CUDA synchronization failed")
				}
				return nil
			},
		}
		err := o.close()
		want := []string{"drain-and-close", "event", "buffer", "module"}
		if drainFailed {
			want = want[:1]
		}
		if !reflect.DeepEqual(calls, want) || (err != nil) != drainFailed ||
			errors.Is(err, errBatchArgmaxReceiptOwnersRetained) != drainFailed {
			t.Fatalf("drain failed=%t calls=%v err=%v, want %v", drainFailed, calls, err, want)
		}
	}
}
