package cudaref_test

import (
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaref"
)

// The tests below check the float64 attention oracle against values worked
// out by hand. testdata/attention_mutations.json lists mutations of
// attention64.go, each with the test that must catch it; from the nvidia
// module, run them with:
//
//	GOWORK=off go run ./x/cmd/mutate -dir x/cudaref x/cudaref/testdata/attention_mutations.json -- go test -count=1 -run 'Attention|CausalMask' .

const attnTol = 1e-14

func near(t *testing.T, what string, got, want []float64) {
	t.Helper()
	nearTol(t, what, got, want, attnTol)
}

func nearTol(t *testing.T, what string, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len = %d, want %d", what, len(got), len(want))
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > tol || math.IsNaN(got[i]) {
			t.Fatalf("%s: got %v, want %v", what, got, want)
		}
	}
}

func TestAttentionRowClosedForm(t *testing.T) {
	// Scores 0 and ln 3 weigh the two keys 1/4 and 3/4.
	a := cudaref.Attention{HeadDim: 2}
	got, err := a.Row([]float64{0, math.Log(3)}, nil, []float64{1, 0, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	near(t, "row", got, []float64{0.25, 0.75})

	// Shifting every score leaves the row unchanged, even past where exp
	// overflows; the shifted scores carry only about 1e-13 of ln 3.
	got, err = a.Row([]float64{1000, 1000 + math.Log(3)}, nil, []float64{1, 0, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	nearTol(t, "shifted row", got, []float64{0.25, 0.75}, 1e-12)
}

func TestAttentionRowMask(t *testing.T) {
	a := cudaref.Attention{HeadDim: 1}
	scores, v := []float64{0, math.Log(3), 5}, []float64{1, 2, 100}
	got, err := a.Row(scores, []bool{false, false, true}, v)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "masked key 2", got, []float64{0.25*1 + 0.75*2})

	got, err = a.Row(scores, []bool{true, true, true}, v)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "all masked", got, []float64{0})

	got, err = a.Row([]float64{math.Inf(-1), math.Inf(-1)}, nil, []float64{1, 2})
	if err != nil {
		t.Fatal(err)
	}
	near(t, "all -Inf", got, []float64{0})
}

func TestAttentionForwardScale(t *testing.T) {
	// One query against two keys whose dot products are 0 and 4 ln 3.
	// A scale of 1/4 makes the scores 0 and ln 3; 1/sqrt(HeadDim) would not.
	a := cudaref.Attention{HeadDim: 3, Scale: 0.25}
	q := []float64{1, 0, 0}
	k := []float64{0, 1, 0, 4 * math.Log(3), 0, 0}
	v := []float64{1, 0, 0, 0, 1, 0}
	got, err := a.Forward(q, k, v)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "scale 1/4", got, []float64{0.25, 0.75, 0})

	a.Scale = 0.5
	got, err = a.Forward(q, k, v)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "scale 1/2", got, []float64{0.1, 0.9, 0})
}

func TestCausalMask(t *testing.T) {
	// Three queries, three keys, equal scores: query i averages the values
	// of the keys it attends.
	q := []float64{0, 0, 0}
	k := []float64{0, 0, 0}
	v := []float64{1, 10, 100}
	for _, tt := range []struct {
		past int
		want []float64
	}{
		{0, []float64{1, 11.0 / 2, 111.0 / 3}},
		{1, []float64{11.0 / 2, 111.0 / 3, 111.0 / 3}},
		{-1, []float64{0, 1, 11.0 / 2}},
	} {
		a := cudaref.Attention{HeadDim: 1, Scale: 1, Mask: cudaref.CausalMask(tt.past)}
		got, err := a.Forward(q, k, v)
		if err != nil {
			t.Fatal(err)
		}
		near(t, "causal past", got, tt.want)
	}

	// The mask is asked about (query, key), not (key, query).
	a := cudaref.Attention{HeadDim: 1, Scale: 1, Mask: cudaref.CausalMask(0)}
	got, err := a.Forward([]float64{0}, k, v)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "one query", got, []float64{1})
}

func TestAttentionSink(t *testing.T) {
	// Two equal scores and a sink of ln 2: the denominator is 1+1+2, so each
	// key weighs 1/4 and the sink takes the remaining half.
	a := cudaref.Attention{HeadDim: 1, Scale: 1, Sink: math.Log(2), HasSink: true}
	got, err := a.Forward([]float64{0}, []float64{0, 0}, []float64{1, 3})
	if err != nil {
		t.Fatal(err)
	}
	near(t, "sink", got, []float64{1.0/4 + 3.0/4})

	// A sink far above the scores still normalizes without overflow.
	a.Sink = 800
	got, err = a.Row([]float64{800, 800}, nil, []float64{1, 3})
	if err != nil {
		t.Fatal(err)
	}
	near(t, "high sink", got, []float64{1.0/3 + 3.0/3})

	// A row with no attended key stays zero; the sink adds no value.
	got, err = a.Row([]float64{1}, []bool{true}, []float64{5})
	if err != nil {
		t.Fatal(err)
	}
	near(t, "masked with sink", got, []float64{0})
}

func TestAttentionErrors(t *testing.T) {
	for _, tt := range []struct {
		name    string
		a       cudaref.Attention
		q, k, v []float64
		want    string
	}{
		{"zero scale", cudaref.Attention{HeadDim: 1}, []float64{1}, []float64{1}, []float64{1}, "scale 0"},
		{"nan scale", cudaref.Attention{HeadDim: 1, Scale: math.NaN()}, []float64{1}, []float64{1}, []float64{1}, "scale NaN"},
		{"head dim", cudaref.Attention{Scale: 1}, nil, nil, nil, "head dimension 0"},
		{"ragged q", cudaref.Attention{HeadDim: 2, Scale: 1}, []float64{1}, []float64{1, 2}, []float64{1, 2}, "lengths"},
		{"k v", cudaref.Attention{HeadDim: 1, Scale: 1}, []float64{1}, []float64{1, 2}, []float64{1}, "lengths"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := tt.a.Forward(tt.q, tt.k, tt.v)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Forward error = %v, want one containing %q", err, tt.want)
			}
		})
	}
	a := cudaref.Attention{HeadDim: 1}
	if _, err := a.Row([]float64{1, 2}, []bool{false}, []float64{1, 2}); err == nil {
		t.Fatal("Row accepted a short mask")
	}
	if _, err := a.Row([]float64{1, 2}, nil, []float64{1}); err == nil {
		t.Fatal("Row accepted short values")
	}
}

// TestAttentionAgreesWithOnlineRow cross-checks the oracle against the
// float32 online recurrence on random rows with masks, at float32 accuracy.
func TestAttentionAgreesWithOnlineRow(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	const n, d = 37, 8
	for trial := range 20 {
		s32, v32 := make([]float32, n), make([]float32, n*d)
		mask := make([]bool, n)
		for j := range s32 {
			s32[j] = float32(r.NormFloat64() * 3)
			mask[j] = r.IntN(4) == 0
		}
		for i := range v32 {
			v32[i] = float32(r.NormFloat64())
		}
		online, err := cudaref.OnlineAttentionRow(s32, v32, mask, n, d, 5)
		if err != nil {
			t.Fatal(err)
		}
		got, err := cudaref.Attention{HeadDim: d}.Row(widen(s32), mask, widen(v32))
		if err != nil {
			t.Fatal(err)
		}
		for x := range got {
			if diff := math.Abs(got[x] - float64(online[x])); diff > 1e-5 {
				t.Fatalf("trial %d dim %d: oracle %v, online %v", trial, x, got[x], online[x])
			}
		}
	}
}

func widen(xs []float32) []float64 {
	out := make([]float64, len(xs))
	for i, x := range xs {
		out[i] = float64(x)
	}
	return out
}
