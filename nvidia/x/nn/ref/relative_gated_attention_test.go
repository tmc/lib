package ref

import (
	"fmt"
	"math"
	"reflect"
	"testing"
)

func ExampleAttention_RelativeGated() {
	out, err := (Attention{HeadDim: 1}).RelativeGated(RelativeGatedRow{
		Position:       5,
		KeyPositions:   []int{4, 5},
		Scores:         []float64{1000, 1000},
		Values:         []float64{10, 20},
		RelativeLogits: []float64{0, math.Log(3)},
		GateLogits:     []float64{0},
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%.2f\n", out[0])
	// Output:
	// 6.25
}

func TestRelativeGatedAttention(t *testing.T) {
	// At absolute position 10, the distances to keys 5, 8 and 10 are
	// 5, 2 and 0. Key 11 is always outside the causal prefix.
	a := Attention{HeadDim: 2, Sink: 1000, HasSink: true}
	row := RelativeGatedRow{
		Position:       10,
		Window:         3,
		KeyPositions:   []int{5, 8, 10, 11},
		Scores:         []float64{1000, 1000, 1000, math.NaN()},
		Values:         []float64{24, 32, 8, 16, 0, 8, math.NaN(), math.NaN()},
		RelativeLogits: []float64{0, math.Log(7), math.Log(2)},
		GateLogits:     []float64{0, -math.Log(3)},
	}
	for _, tt := range []struct {
		name   string
		window int
		pos    int
		want   []float64
	}{
		// Visible weights are 2, 1, with one additional sink unit.
		{"window and sink", 3, 10, []float64{2, 2.5}},
		// Including key 5 adds one unit, since its distance has no bias.
		{"causal only", 0, 10, []float64{4, 3.6}},
		{"current key only", 1, 10, []float64{0, 1}},
		{"no visible keys", 3, 4, []float64{0, 0}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			row.Window, row.Position = tt.window, tt.pos
			got, err := a.RelativeGated(row)
			if err != nil {
				t.Fatal(err)
			}
			for i, want := range tt.want {
				if !(math.Abs(got[i]-want) <= 1e-12) {
					t.Errorf("channel %d = %g, want %g", i, got[i], want)
				}
			}
		})
	}
}

func TestRelativeGatedEmptyAndExtreme(t *testing.T) {
	a := Attention{HeadDim: 2}
	row := RelativeGatedRow{
		Position:     7, // No key at the query position is required.
		KeyPositions: []int{6},
		Scores:       []float64{42},
		Values:       []float64{-3, 4},
		GateLogits:   []float64{math.Inf(-1), math.Inf(1)},
	}
	got, err := a.RelativeGated(row)
	if err != nil || !reflect.DeepEqual(got, []float64{0, 4}) {
		t.Fatalf("extreme gated output = %v, %v; want [0 4]", got, err)
	}
	row.Scores[0] = math.Inf(-1)
	got, err = a.RelativeGated(row)
	if err != nil || !reflect.DeepEqual(got, []float64{0, 0}) {
		t.Fatalf("all -Inf output = %v, %v; want [0 0]", got, err)
	}
}

func TestRelativeGatedErrors(t *testing.T) {
	for _, tt := range []struct {
		name string
		edit func(*Attention, *RelativeGatedRow)
	}{
		{"zero dimension", func(a *Attention, r *RelativeGatedRow) { a.HeadDim = 0 }},
		{"negative position", func(a *Attention, r *RelativeGatedRow) { r.Position = -1 }},
		{"negative window", func(a *Attention, r *RelativeGatedRow) { r.Window = -1 }},
		{"negative key", func(a *Attention, r *RelativeGatedRow) { r.KeyPositions[0] = -1 }},
		{"duplicate key", func(a *Attention, r *RelativeGatedRow) { r.KeyPositions[1] = 0 }},
		{"wrong score shape", func(a *Attention, r *RelativeGatedRow) { r.Scores = nil }},
		{"wrong value shape", func(a *Attention, r *RelativeGatedRow) { r.Values = r.Values[:3] }},
		{"wrong gate shape", func(a *Attention, r *RelativeGatedRow) { r.GateLogits = nil }},
		{"invalid sink", func(a *Attention, r *RelativeGatedRow) { a.Sink, a.HasSink = math.Inf(1), true }},
		{"invalid bias", func(a *Attention, r *RelativeGatedRow) { r.RelativeLogits = []float64{math.NaN()} }},
		{"invalid value", func(a *Attention, r *RelativeGatedRow) { r.Values[3] = math.Inf(-1) }},
		{"invalid gate", func(a *Attention, r *RelativeGatedRow) { r.GateLogits[1] = math.NaN() }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			a := Attention{HeadDim: 2}
			row := RelativeGatedRow{
				Position: 1, KeyPositions: []int{0, 1},
				Scores: []float64{0, 0}, Values: []float64{0, 1, 2, 3}, GateLogits: []float64{0, 0},
			}
			tt.edit(&a, &row)
			if got, err := a.RelativeGated(row); err == nil || got != nil {
				t.Fatalf("got %v, %v; want error and nil row", got, err)
			}
		})
	}
}
