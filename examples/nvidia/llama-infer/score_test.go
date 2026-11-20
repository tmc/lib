package main

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLogSoftmaxAt(t *testing.T) {
	for _, tt := range []struct {
		name string
		row  []float32
		i    int
		want float64
	}{
		{"uniform", []float32{0, 0, 0, 0}, 2, -math.Log(4)},
		{"shifted", []float32{1000, 1000, 1000, 1000}, 0, -math.Log(4)},
		{"two", []float32{0, float32(math.Log(3))}, 1, math.Log(0.75)},
	} {
		if got := logSoftmaxAt(tt.row, tt.i); math.Abs(got-tt.want) > 1e-6 {
			t.Errorf("%s: logSoftmaxAt = %v, want %v", tt.name, got, tt.want)
		}
	}
}

// TestMeanLogprob checks the positions meanLogprob steps and reads, and
// that it scores each token by the logits of the position before it.
func TestMeanLogprob(t *testing.T) {
	tokens := []int32{3, 1, 2, 0}
	var steps []int
	var last int32
	step := func(tok int32, pos int) error {
		steps = append(steps, pos)
		last = tok
		return nil
	}
	// The logits after token k put all their weight, within float32, on
	// token (k+1) mod 4, except after token 1, where they are uniform.
	read := func() ([]float32, error) {
		row := []float32{-100, -100, -100, -100}
		if last == 1 {
			return []float32{0, 0, 0, 0}, nil
		}
		row[(last+1)%4] = 0
		return row, nil
	}
	got, err := meanLogprob(tokens, step, read)
	if err != nil {
		t.Fatal(err)
	}
	// 3 -> 1: wrong (-100); 1 -> 2: uniform (-log 4); 2 -> 0: wrong (-100).
	want := (logSoftmaxAt([]float32{-100, -100, -100, 0}, 1) - math.Log(4) + logSoftmaxAt([]float32{-100, -100, -100, 0}, 0)) / 3
	if math.Abs(got-want) > 1e-9 {
		t.Errorf("meanLogprob = %v, want %v", got, want)
	}
	if len(steps) != 3 || steps[0] != 0 || steps[2] != 2 {
		t.Errorf("stepped positions %v, want [0 1 2]", steps)
	}
	if _, err := meanLogprob([]int32{5}, step, read); err == nil {
		t.Error("meanLogprob of one token: no error")
	}
}

func TestReadScoreItems(t *testing.T) {
	for _, tt := range []struct {
		name, data, err string
		n               int
	}{
		{"two", `{"id":"a","text":"x"}` + "\n\n" + `{"id":"b","text":"y"}` + "\n", "", 2},
		{"repeated id", `{"id":"a","text":"x"}` + "\n" + `{"id":"a","text":"y"}` + "\n", "repeated", 0},
		{"no id", `{"text":"x"}` + "\n", "empty", 0},
		{"empty", "", "no items", 0},
	} {
		path := filepath.Join(t.TempDir(), "items.jsonl")
		if err := os.WriteFile(path, []byte(tt.data), 0o644); err != nil {
			t.Fatal(err)
		}
		items, err := readScoreItems(path)
		if tt.err != "" {
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Errorf("%s: err = %v, want %q", tt.name, err, tt.err)
			}
			continue
		}
		if err != nil || len(items) != tt.n {
			t.Errorf("%s: %d items, %v; want %d", tt.name, len(items), err, tt.n)
		}
	}
}
