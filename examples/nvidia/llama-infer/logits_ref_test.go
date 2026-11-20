package main

import (
	"encoding/binary"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// TestRefLogitsMatchesLlamaF64 checks the reference against the float64
// training oracle, which computes the same model position by position.
func TestRefLogitsMatchesLlamaF64(t *testing.T) {
	for i, tt := range llamaF64Cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg, w := randomLlama(tt.cfg, tt.bias, tt.tied, uint64(i+1))
			m, err := newLlamaF64(cfg, w)
			if err != nil {
				t.Fatal(err)
			}
			p, err := m.params(w)
			if err != nil {
				t.Fatal(err)
			}
			tokens := []int{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5}
			tape, err := m.forward(p, tokens)
			if err != nil {
				t.Fatal(err)
			}
			ids := make([]int32, len(tokens))
			for j, tok := range tokens {
				ids[j] = int32(tok)
			}
			at := []int{0, 4, 10}
			got, err := refLogits(w, cfg, ids, at)
			if err != nil {
				t.Fatal(err)
			}
			for j, pos := range at {
				for v, want := range tape.logits[pos] {
					if d := math.Abs(got[j][v] - want); d > 1e-12*max(1, math.Abs(want)) {
						t.Fatalf("position %d, logit %d: %v, want %v", pos, v, got[j][v], want)
					}
				}
			}
		})
	}
}

func TestRefLogitsRejects(t *testing.T) {
	cfg, w := randomLlama(llamaF64Cases[0].cfg, false, false, 1)
	for _, tt := range []struct {
		name   string
		tokens []int32
		at     []int
	}{
		{"empty", nil, nil},
		{"past context", make([]int32, cfg.MaxSeqLen+1), []int{0}},
		{"position outside", []int32{1, 2}, []int{2}},
		{"token outside", []int32{1, int32(cfg.VocabSize)}, []int{0}},
	} {
		if _, err := refLogits(w, cfg, tt.tokens, tt.at); err == nil {
			t.Errorf("%s: no error", tt.name)
		}
	}
}

func TestParsePositions(t *testing.T) {
	for _, tt := range []struct {
		spec string
		n    int
		want []int
		bad  bool
	}{
		{"", 3, []int{0, 1, 2}, false},
		{"0:3,4:12:4", 12, []int{0, 1, 2, 4, 8}, false},
		{"5", 6, []int{5}, false},
		{"6", 6, nil, true},
		{"2,1", 6, nil, true},
		{"0:3,2", 6, nil, true},
		{"0:3:0", 6, nil, true},
		{"x", 6, nil, true},
		{"1:2:3:4", 6, nil, true},
	} {
		got, err := parsePositions(tt.spec, tt.n)
		if (err != nil) != tt.bad || !slices.Equal(got, tt.want) {
			t.Errorf("parsePositions(%q, %d) = %v, %v; want %v, error %v", tt.spec, tt.n, got, err, tt.want, tt.bad)
		}
	}
}

// TestTeacherForce checks that the logits read after position p are the
// ones the step at p left, and that no step runs past the last position.
func TestTeacherForce(t *testing.T) {
	var last int32
	steps := 0
	rows, err := teacherForce([]int32{10, 11, 12, 13, 14}, []int{1, 3},
		func(tok int32, pos int) error { last, steps = tok+int32(100*pos), steps+1; return nil },
		func() ([]float32, error) { return []float32{float32(last)}, nil })
	if err != nil {
		t.Fatal(err)
	}
	if want := [][]float32{{111}, {313}}; !slices.EqualFunc(rows, want, slices.Equal) {
		t.Errorf("rows = %v, want %v", rows, want)
	}
	if steps != 4 {
		t.Errorf("%d steps, want 4", steps)
	}
}

func TestWriteLogits(t *testing.T) {
	path := filepath.Join(t.TempDir(), "l.safetensors")
	if err := writeLogits(path, []int32{1, 2, 3}, []int{0, 2}, [][]float64{{1, -2}, {math.Pi, 4}}, "test"); err != nil {
		t.Fatal(err)
	}
	f, err := safetensors.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := f.Close(); err != nil {
			t.Error(err)
		}
	}()
	l, err := f.Tensor("logits")
	if err != nil {
		t.Fatal(err)
	}
	if l.Dtype != safetensors.F64 || !slices.Equal(l.Shape, []int{2, 2}) || math.Float64frombits(binary.LittleEndian.Uint64(l.Data[16:])) != math.Pi {
		t.Errorf("logits tensor %v %v, third value wrong or wrong layout", l.Dtype, l.Shape)
	}
	p, err := f.Tensor("positions")
	if err != nil {
		t.Fatal(err)
	}
	if binary.LittleEndian.Uint32(p.Data[4:]) != 2 {
		t.Errorf("positions = %v", p.Data)
	}
	if err := writeLogits(path, []int32{1}, []int{0}, [][]float32{{1}, {2}}, "test"); err == nil {
		t.Error("two rows for one position: no error")
	}
}
