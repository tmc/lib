//go:build !tpu

package main

import (
	"fmt"
	"math"
	"testing"
)

type specTokenRanking struct {
	IDs    [2]int32
	Logits [2]float32
}

// specFirstDivergence compares only the common trajectory. Once the first
// difference is a documented near-tie, subsequent tokens have different inputs.
func specFirstDivergence(serial, actual []int32, reference, candidate map[int]specTokenRanking) (int, error) {
	for i := 0; i < min(len(serial), len(actual)); i++ {
		if serial[i] == actual[i] {
			continue
		}
		a, okA := reference[i]
		b, okB := candidate[i]
		if !okA || !okB {
			return i, fmt.Errorf("token %d lacks margin evidence", i)
		}
		for _, rank := range []specTokenRanking{a, b} {
			for _, x := range rank.Logits {
				if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
					return i, fmt.Errorf("token %d has nonfinite logits", i)
				}
			}
		}
		margin := a.Logits[0] - a.Logits[1]
		if margin < 0 || margin >= 0.02 || a.IDs != [2]int32{serial[i], actual[i]} || b.IDs != [2]int32{actual[i], serial[i]} || b.Logits[0] < b.Logits[1] {
			return i, fmt.Errorf("token %d is not a swapped-top-two serial near-tie: serial=%+v actual=%+v", i, a, b)
		}
		return i, nil
	}
	if len(serial) != len(actual) {
		return min(len(serial), len(actual)), fmt.Errorf("output lengths differ without a near-tie: %d vs %d", len(serial), len(actual))
	}
	return -1, nil
}

func TestSpecFirstDivergence(t *testing.T) {
	for _, tc := range []struct {
		name                 string
		serial, actual       []int32
		reference, candidate map[int]specTokenRanking
		want                 int
		fail                 bool
	}{
		{name: "equal", serial: []int32{1, 2}, actual: []int32{1, 2}, want: -1},
		{name: "near tie ignores changed suffix", serial: []int32{1, 2, 3}, actual: []int32{1, 4, 9}, reference: map[int]specTokenRanking{1: {IDs: [2]int32{2, 4}, Logits: [2]float32{1.01, 1}}}, candidate: map[int]specTokenRanking{1: {IDs: [2]int32{4, 2}, Logits: [2]float32{1.005, 1}}}, want: 1},
		{name: "wide margin", serial: []int32{2}, actual: []int32{4}, reference: map[int]specTokenRanking{0: {IDs: [2]int32{2, 4}, Logits: [2]float32{1.03, 1}}}, candidate: map[int]specTokenRanking{0: {IDs: [2]int32{4, 2}, Logits: [2]float32{1.01, 1}}}, want: 0, fail: true},
		{name: "missing evidence", serial: []int32{2}, actual: []int32{4}, want: 0, fail: true},
		{name: "wrong candidate", serial: []int32{2}, actual: []int32{4}, reference: map[int]specTokenRanking{0: {IDs: [2]int32{2, 7}, Logits: [2]float32{1.01, 1}}}, candidate: map[int]specTokenRanking{0: {IDs: [2]int32{4, 2}, Logits: [2]float32{1.01, 1}}}, want: 0, fail: true},
		{name: "length mismatch", serial: []int32{2}, actual: []int32{2, 4}, want: 1, fail: true},
		{name: "nonfinite", serial: []int32{2}, actual: []int32{4}, reference: map[int]specTokenRanking{0: {IDs: [2]int32{2, 4}, Logits: [2]float32{float32(math.NaN()), 1}}}, candidate: map[int]specTokenRanking{0: {IDs: [2]int32{4, 2}, Logits: [2]float32{1.01, 1}}}, want: 0, fail: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := specFirstDivergence(tc.serial, tc.actual, tc.reference, tc.candidate)
			if got != tc.want || (err != nil) != tc.fail {
				t.Fatalf("got (%d,%v), want (%d, failure=%v)", got, err, tc.want, tc.fail)
			}
		})
	}
}
