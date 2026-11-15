package main

import (
	"math"
	"testing"
)

// TestAction checks act_probability, the action head's output, on synthetic
// weights whose answers are known in closed form.
//
// With pick set, the hidden layer is one unit reading input pick times s and
// the first action logit is that unit over s, the second zero, so the reply
// is sigmoid(feature). s = 4096 puts every nonzero feature at 8 or more,
// where gelu is the identity in float32, and divides back out exactly. With
// pick < 0 the hidden layer is zero and the action logits are bias, so the
// reply is softmax(bias)[0].
func TestAction(t *testing.T) {
	const (
		d = 2 // CLS width; the features follow it
		s = 4096

		cls0    = 0
		top     = d
		margin  = d + 1
		entropy = d + 2
		count   = d + 3
	)
	ln2, ln3 := float32(math.Ln2), float32(math.Log(3))
	sigmoid := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	tests := []struct {
		name   string
		cls    []float32
		logits []float32
		pick   int
		bias   []float32
		want   float64
	}{
		{"top/tie", nil, []float32{0, 0}, top, nil, sigmoid(0.5)},
		{"top/first", nil, []float32{ln3, 0}, top, nil, sigmoid(0.75)},
		{"top/second", nil, []float32{0, ln3}, top, nil, sigmoid(0.75)},
		{"top/one_option", nil, []float32{5}, top, nil, sigmoid(1)},
		{"margin/tie", nil, []float32{0, 0}, margin, nil, sigmoid(0)},
		{"margin/first", nil, []float32{ln3, 0}, margin, nil, sigmoid(0.5)},
		{"margin/second", nil, []float32{0, ln3}, margin, nil, sigmoid(0.5)},
		{"margin/tie_for_top", nil, []float32{0, ln2, ln2}, margin, nil, sigmoid(0)},
		{"margin/tie_below_top", nil, []float32{ln2, 0, 0}, margin, nil, sigmoid(0.25)},
		{"margin/one_option", nil, []float32{5}, margin, nil, sigmoid(1)},
		{"entropy/uniform2", nil, []float32{0, 0}, entropy, nil, sigmoid(1)},
		{"entropy/uniform5", nil, []float32{0, 0, 0, 0, 0}, entropy, nil, sigmoid(1)},
		{"entropy/three_quarters", nil, []float32{ln3, 0}, entropy, nil,
			sigmoid(-(0.75*math.Log(0.75) + 0.25*math.Log(0.25)) / math.Ln2)},
		{"entropy/half_quarter_quarter", nil, []float32{ln2, 0, 0}, entropy, nil,
			sigmoid(1.5 * math.Ln2 / math.Log(3))},
		{"entropy/one_option", nil, []float32{5}, entropy, nil, sigmoid(0)},
		{"count/one", nil, []float32{5}, count, nil, sigmoid(1.0 / 255)},
		{"count/five", nil, []float32{0, 0, 0, 0, 0}, count, nil, sigmoid(5.0 / 255)},
		{"cls", []float32{0.25, -1}, []float32{0, 0}, cls0, nil, sigmoid(0.25)},
		{"bias/one_action", nil, []float32{0, 0}, -1, []float32{7}, 1},
		{"bias/even", nil, []float32{0, 0}, -1, []float32{0, 0}, 0.5},
		{"bias/first_likelier", nil, []float32{0, 0}, -1, []float32{ln3, 0}, 0.75},
		{"bias/second_likelier", nil, []float32{0, 0}, -1, []float32{0, ln3}, 0.25},
		{"bias/three", nil, []float32{0, 0}, -1, []float32{0, ln2, float32(math.Log(5))}, 0.125},
		{"bias/large", nil, []float32{0, 0}, -1, []float32{1000, 0}, 1},
		{"bias/large_other", nil, []float32{0, 0}, -1, []float32{0, 1000}, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			bias := tt.bias
			if bias == nil {
				bias = []float32{0, 0}
			}
			na := len(bias)
			w := &weights{
				ActW1: make([]float32, d+4),
				ActB1: []float32{0},
				ActW2: make([]float32, na),
				ActB2: bias,
			}
			if tt.pick >= 0 {
				w.ActW1[tt.pick] = s
				w.ActW2[0] = 1.0 / s
			}
			m := &model{cfg: &config{D: d, ActHidden: 1, NumAct: na}, w: w}
			cls := tt.cls
			if cls == nil {
				cls = make([]float32, d)
			}
			if got := m.action(cls, tt.logits); !(math.Abs(float64(got)-tt.want) <= 1e-6) { // NaN fails
				t.Errorf("action = %.7f, want %.7f", got, tt.want)
			}
		})
	}
}
