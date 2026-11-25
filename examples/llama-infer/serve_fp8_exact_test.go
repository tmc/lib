//go:build !tpu

package main

import (
	"reflect"
	"testing"
)

func TestExactFP8Waves(t *testing.T) {
	tests := []struct {
		name  string
		rows  []serveRow
		slots int
		want  [][]int
	}{
		{"single-slot prefill", []serveRow{{slot: 0, pos: 31}, {slot: 0, pos: 32}, {slot: 0, pos: 33}}, 8, [][]int{{0}, {1}, {2}}},
		{"mixed", []serveRow{{slot: 3, pos: 99}, {slot: 0, pos: 31}, {slot: 0, pos: 32}, {slot: 1, pos: 0}, {slot: 1, pos: 1}}, 8, [][]int{{0, 1, 3}, {2, 4}}},
		{"invalid slot", []serveRow{{slot: 8, pos: 1}}, 8, nil},
		{"too many slots", []serveRow{{slot: 0, pos: 1}}, 9, nil},
		{"noncausal slot", []serveRow{{slot: 2, pos: 1}, {slot: 2, pos: 3}}, 8, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := exactFP8Waves(tt.rows, tt.slots)
			if tt.want == nil {
				if err == nil {
					t.Fatal("accepted invalid FP8 waves")
				}
				return
			}
			if err != nil || !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("exactFP8Waves = %v, %v; want %v", got, err, tt.want)
			}
		})
	}
}
