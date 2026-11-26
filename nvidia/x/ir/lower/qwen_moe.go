package lower

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/nn/ckpt"
)

// QwenMoE binds a Qwen text decoder's normalized-input MoE row to named
// checkpoint tensors. It evaluates widened/dequantized weights on the host.
type QwenMoE struct {
	src                  ckpt.Tensors
	hidden, topK, routed int
	prefix               string
	router, sharedGate   moeMatrix
	shared               moeSwiGLU
}

// BindQwenMoE checks the Qwen NVFP4 routed expert and BF16 shared expert
// layout and reads the shared and router tensors. Evaluate reads routed
// tensors on demand using the decimal checkpoint expert index.
func BindQwenMoE(m *graph.Model, layer int, src ckpt.Tensors) (*QwenMoE, error) {
	if m == nil || src == nil || layer < 0 || layer >= len(m.Layers) {
		return nil, fmt.Errorf("mixture of experts: invalid model, layer or tensor reader")
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	f := m.Layers[layer].MLP
	e := f.Experts
	if m.Weights != "bf16" || f.Activation != graph.ActivationSiLU || f.SharedExpertGate == nil ||
		e == nil || e.Score != graph.ScoreSoftmax || e.SelectionBias != "" || !e.Normalize || e.Scale != 1 ||
		e.WeightFormat != "nvfp4" || len(e.TensorPrefix) < 2 || !strings.HasSuffix(e.TensorPrefix, ".") ||
		m.Hidden%64 != 0 || e.Intermediate%64 != 0 {
		return nil, fmt.Errorf("mixture of experts: unsupported router, shared gate or NVFP4 tensor layout")
	}
	if f.Gate.Bias != "" || f.Up.Bias != "" || f.Down.Bias != "" || f.SharedExpertGate.Bias != "" {
		return nil, fmt.Errorf("mixture of experts: projection biases are unsupported")
	}
	b := &QwenMoE{src: src, hidden: m.Hidden, topK: e.TopK, routed: e.Intermediate, prefix: e.TensorPrefix}
	for _, proj := range []struct {
		dst        *moeMatrix
		name       string
		rows, cols int
	}{
		{&b.router, e.Router, e.Count, m.Hidden},
		{&b.sharedGate, f.SharedExpertGate.Weight, 1, m.Hidden},
		{&b.shared.gate, f.Gate.Weight, f.Intermediate, m.Hidden},
		{&b.shared.up, f.Up.Weight, f.Intermediate, m.Hidden},
		{&b.shared.down, f.Down.Weight, m.Hidden, f.Intermediate},
	} {
		matrix, err := readMoEBF16(src, proj.name, proj.rows, proj.cols)
		if err != nil {
			return nil, err
		}
		*proj.dst = matrix
	}
	return b, nil
}

// Evaluate computes the MoE branch for one normalized activation row. It
// returns the routed sum plus the sigmoid-gated shared expert, before the
// residual addition. The W4A16 host path widens BF16 and dequantizes NVFP4
// weights without quantizing the input using the W4A4 input_scale.
func (b *QwenMoE) Evaluate(x []float32) ([]float32, error) {
	if b == nil || b.src == nil || len(x) != b.hidden {
		return nil, fmt.Errorf("mixture of experts: invalid activation row or unbound weights")
	}
	logits := b.router.dot(x)
	order := make([]int, len(logits))
	maxLogit := math.Inf(-1)
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("mixture of experts: router logit %d is not finite", i)
		}
		order[i] = i
		maxLogit = max(maxLogit, float64(v))
	}
	probs := make([]float64, len(logits))
	var total float64
	for i, v := range logits {
		probs[i] = math.Exp(float64(v) - maxLogit)
		total += probs[i]
	}
	// Stable ties keep checkpoint order. Preserve the reference's softmax,
	// selected-set renormalization, and FP32 probability boundary.
	sort.SliceStable(order, func(i, j int) bool { return probs[order[i]] > probs[order[j]] })
	order = order[:b.topK]
	var selectedTotal float64
	for _, expert := range order {
		selectedTotal += probs[expert] / total
	}

	out := make([]float64, b.hidden)
	for _, expert := range order {
		var w moeSwiGLU
		prefix := fmt.Sprintf("%s%d.", b.prefix, expert)
		for _, proj := range []struct {
			dst        *moeMatrix
			name       string
			rows, cols int
		}{
			{&w.gate, "gate_proj", b.routed, b.hidden},
			{&w.up, "up_proj", b.routed, b.hidden},
			{&w.down, "down_proj", b.hidden, b.routed},
		} {
			name := prefix + proj.name
			linear, err := ckpt.ReadNVFP4Linear(b.src, name)
			if err != nil {
				return nil, err
			}
			if linear.Weight.Rows != proj.rows || linear.Weight.Cols != proj.cols {
				return nil, fmt.Errorf("mixture of experts: %s is [%d,%d], want [%d,%d]", name, linear.Weight.Rows, linear.Weight.Cols, proj.rows, proj.cols)
			}
			weight, err := linear.Weight.Dequantize()
			if err != nil {
				return nil, fmt.Errorf("mixture of experts: dequantize %s: %w", name, err)
			}
			*proj.dst = moeMatrix{weight, proj.cols}
		}
		p := float32(probs[expert] / total / selectedTotal)
		for i, v := range w.apply(x) {
			out[i] += float64(float32(p * v))
		}
	}
	shared := b.shared.apply(x)
	gate := moeSigmoid(b.sharedGate.dot(x)[0])
	for i := range shared {
		shared[i] = float32(out[i]) + float32(gate*shared[i])
	}
	return shared, nil
}

type moeMatrix struct {
	values []float32
	cols   int
}

func readMoEBF16(src ckpt.Tensors, name string, rows, cols int) (moeMatrix, error) {
	t, err := src.Tensor(name)
	if err != nil {
		return moeMatrix{}, fmt.Errorf("mixture of experts: %w", err)
	}
	if rows <= 0 || cols <= 0 || rows > math.MaxInt/2/cols ||
		t.Dtype != safetensors.BF16 || !slices.Equal(t.Shape, []int{rows, cols}) || len(t.Data) != rows*cols*2 {
		return moeMatrix{}, fmt.Errorf("mixture of experts: %s is %s %v (%d bytes), want BF16 [%d,%d]", name, t.Dtype, t.Shape, len(t.Data), rows, cols)
	}
	weights := make([]float32, rows*cols)
	for i := range weights {
		weights[i] = cuda.BF16frombits(binary.LittleEndian.Uint16(t.Data[2*i:]))
	}
	return moeMatrix{weights, cols}, nil
}

func (w moeMatrix) dot(x []float32) []float32 {
	out := make([]float32, len(w.values)/w.cols)
	for row := range out {
		var sum float64
		for i, v := range x {
			sum += float64(v) * float64(w.values[row*w.cols+i])
		}
		out[row] = float32(sum)
	}
	return out
}

type moeSwiGLU struct {
	gate, up, down moeMatrix
}

func (w moeSwiGLU) apply(x []float32) []float32 {
	gate, up := w.gate.dot(x), w.up.dot(x)
	for i, v := range gate {
		gate[i] = (v / (1 + float32(math.Exp(float64(-v))))) * up[i]
	}
	return w.down.dot(gate)
}

func moeSigmoid(v float32) float32 {
	return 1 / (1 + float32(math.Exp(float64(-v))))
}
