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
	measure := func(arm int) (time.Duration, error) {
		seen = append(seen, call{fixture, arm})
		return time.Duration(2-arm) * time.Microsecond, nil
	}
	pairs, timing, err := measureBatchArgmaxPairs(o, prepare, measure)
	if err != nil || timing == nil || timing.Verdict != receipt.Pass || timing.CI95 != [2]float64{2, 2} ||
		timing.BaselineMedianUs != 2 || timing.CandidateMedianUs != 1 || timing.OrderRandomization != receipt.OrderInterleavedPCG64 {
		t.Fatalf("timing = %+v, %v", timing, err)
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
	replay, _, err := measureBatchArgmaxPairs(o, prepare, measure)
	if err != nil || !reflect.DeepEqual(replay, pairs) {
		t.Fatal("paired order did not replay deterministically")
	}
	_, slower, err := measureBatchArgmaxPairs(o, prepare, func(arm int) (time.Duration, error) {
		return time.Duration(arm+1) * time.Microsecond, nil
	})
	if err != nil || slower == nil || slower.Verdict != receipt.Fail || slower.CI95 != [2]float64{0.5, 0.5} {
		t.Fatalf("regression = %+v, %v", slower, err)
	}
	for _, tt := range []struct {
		name    string
		measure func(int) (time.Duration, error)
		want    string
	}{
		{"zero duration", func(int) (time.Duration, error) { return 0, nil }, "nonpositive CUDA event"},
		{"failed read", func(int) (time.Duration, error) { return 0, errors.New("readback failed") }, "readback failed"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got, timing, err := measureBatchArgmaxPairs(o, prepare, tt.measure)
			if got != nil || timing != nil || err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("failed trial returned %v, %+v, %v", got, timing, err)
			}
		})
	}
}
