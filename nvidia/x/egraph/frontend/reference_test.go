package frontend

import (
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/modelfacts"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

// refPositions are far apart so that RoPE's low frequencies, the ones
// llama3 scaling changes, rotate by different angles between tokens: q·k
// depends only on position differences, and adjacent positions would leave
// a dropped scaling undetected.
var refPositions = []int{0, 1000, 3000, 9000, 20000, 60000}

// refTolerance bounds the largest output difference relative to the
// largest output magnitude. The lowered layer rounds activations to BF16
// where it stores them (2⁻⁹ relative); the HF layer runs in float64.
const refTolerance = 2e-2

// A refCase is one decoder layer compared against Hugging Face transformers.
type refCase struct {
	name   string
	config string // HF config.json under testdata/layerref
	facts  string // expected facts under testdata/facts
	layer  int
	// mutants each drop a fact the case exercises.
	mutants []refMutant
}

// A refMutant removes one lowered feature from the facts. The lowered
// layer must then miss the reference by more than refTolerance.
type refMutant struct {
	name   string
	mutate func(*modelfacts.Layer)
}

var (
	dropQKNorm      = refMutant{"qk norm dropped", func(l *modelfacts.Layer) { l.QKNorm = nil }}
	dropScaling     = refMutant{"rope scaling dropped", func(l *modelfacts.Layer) { l.RoPE.Scaling = nil }}
	dropPostNorm    = refMutant{"post norm skipped", func(l *modelfacts.Layer) { l.PostAttnNorm, l.PostMLPNorm = nil, nil }}
	residualOne     = refMutant{"residual scale 1", func(l *modelfacts.Layer) { l.Residual = 1 }}
	swapActivation  = refMutant{"activation swapped", swapAct}
	dropNormOffset  = refMutant{"norm offset dropped", func(l *modelfacts.Layer) { l.AttnNorm.Offset, l.MLPNorm.Offset = 0, 0 }}
	dropBias        = refMutant{"bias dropped", func(l *modelfacts.Layer) { l.Q.Bias, l.K.Bias, l.V.Bias = "", "", "" }}
	wrongTheta      = refMutant{"rope theta from the other layer type", func(l *modelfacts.Layer) { l.RoPE.Theta = 1e6 }}
	defaultAttScale = refMutant{"attention scale default", func(l *modelfacts.Layer) { l.Attention.Scale = 1 / math.Sqrt(float64(l.HeadDim)) }}
)

func swapAct(l *modelfacts.Layer) {
	if l.MLP.Activation == "silu" {
		l.MLP.Activation = "gelu_tanh"
	} else {
		l.MLP.Activation = "silu"
	}
}

var refCases = []refCase{
	{"llama-3.2-1b", "Llama-3.2-1B-Instruct", "Llama-3.2-1B-Instruct", 0, []refMutant{dropScaling, swapActivation}},
	{"qwen3-0.6b", "Qwen3-0.6B", "Qwen3-0.6B", 0, []refMutant{dropQKNorm, swapActivation}},
	{"gemma-3-1b/sliding", "gemma-3-1b-it", "gemma-3-1b-it", 0, []refMutant{dropQKNorm, dropPostNorm, swapActivation, dropNormOffset, wrongTheta}},
	{"gemma-3-1b/global", "gemma-3-1b-it", "gemma-3-1b-it", 5, []refMutant{dropQKNorm, dropPostNorm, swapActivation, dropNormOffset}},
	{"qwen2.5-0.5b", "Qwen2.5-0.5B", "Qwen2.5-0.5B", 0, []refMutant{dropBias}},
	{"granite-synthetic", "granite-synthetic", "granite-synthetic", 0, []refMutant{residualOne, defaultAttScale}},
}

// TestLoweredLayerReference lowers one layer of each model from its facts,
// fills the attention hole with a float64 reference, evaluates the stages
// with [cudalower.Eval], and compares the result with the same layer run by
// Hugging Face transformers on random weights that layer_ref.py generates.
// Each case's mutants drop one fact and must fail the comparison.
//
// It needs python3 with torch, transformers and safetensors, and takes
// about two minutes under -race, so it is opt-in:
//
//	EGRAPH_LAYERREF=1 go test ./x/egraph/frontend -run TestLoweredLayerReference -v
//
// LAYERREF_PYTHON chooses the interpreter. With EGRAPH_LAYERREF_REQUIRED=1
// the test runs, and fails instead of skipping when the interpreter or its
// packages are missing.
func TestLoweredLayerReference(t *testing.T) {
	python := pythonForReference(t)
	for _, tc := range refCases {
		t.Run(tc.name, func(t *testing.T) {
			out := filepath.Join(t.TempDir(), "ref.safetensors")
			pos := make([]string, len(refPositions))
			for i, p := range refPositions {
				pos[i] = strconv.Itoa(p)
			}
			cmd := exec.Command(python, filepath.Join("testdata", "layerref", "layer_ref.py"),
				filepath.Join("testdata", "layerref", tc.config+".config.json"),
				strconv.Itoa(tc.layer), strings.Join(pos, ","), "1", out)
			if b, err := cmd.CombinedOutput(); err != nil {
				t.Fatalf("layer_ref.py: %v\n%s", err, b)
			}
			ref := readReference(t, out)
			m := readFacts(t, tc.facts)

			rel, err := compareLayer(m, tc.layer, ref)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("max |lowered - hf| / max |hf| = %.3g (tolerance %g)", rel, refTolerance)
			if rel > refTolerance {
				t.Errorf("lowered layer misses the reference: %.3g > %g", rel, refTolerance)
			}
			for _, mu := range tc.mutants {
				mm := readFacts(t, tc.facts)
				mu.mutate(&mm.Layers[tc.layer])
				rel, err := compareLayer(mm, tc.layer, ref)
				if err != nil {
					t.Errorf("mutant %s: %v", mu.name, err)
					continue
				}
				t.Logf("mutant %s: %.3g", mu.name, rel)
				if rel <= refTolerance {
					t.Errorf("mutant %s passes the reference (%.3g <= %g)", mu.name, rel, refTolerance)
				}
			}
		})
	}
}

const (
	layerRefEnv         = "EGRAPH_LAYERREF"
	layerRefRequiredEnv = "EGRAPH_LAYERREF_REQUIRED"
)

// pythonForReference returns the interpreter that runs layer_ref.py. It
// skips the test unless EGRAPH_LAYERREF=1, and fails instead of skipping
// when EGRAPH_LAYERREF_REQUIRED=1.
func pythonForReference(t *testing.T) string {
	t.Helper()
	required := os.Getenv(layerRefRequiredEnv) == "1"
	skip := func(format string, args ...any) {
		t.Helper()
		if required {
			t.Fatalf(format+" (%s=1)", append(args, layerRefRequiredEnv)...)
		}
		t.Skipf(format, args...)
	}
	if !required && os.Getenv(layerRefEnv) != "1" {
		skip("set %s=1 to compare lowered layers with transformers", layerRefEnv)
	}
	python := os.Getenv("LAYERREF_PYTHON")
	if python == "" {
		python = "python3"
	}
	out, err := exec.Command(python, "-c", "import torch, transformers, safetensors; print(transformers.__version__, torch.__version__)").CombinedOutput()
	if err != nil {
		skip("%s lacks torch, transformers or safetensors: %v\n%s", python, err, out)
	}
	t.Logf("%s: transformers, torch %s", python, strings.TrimSpace(string(out)))
	return python
}

func readFacts(t *testing.T, name string) *modelfacts.Model {
	t.Helper()
	f, err := os.Open(filepath.Join("testdata", "facts", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := modelfacts.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// readReference returns every tensor of a layer_ref.py output as float64.
func readReference(t *testing.T, path string) map[string]cudalower.Value {
	t.Helper()
	f, err := safetensors.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	vals := make(map[string]cudalower.Value)
	for _, info := range f.Tensors {
		tensor, err := f.Tensor(info.Name)
		if err != nil {
			t.Fatal(err)
		}
		data, err := safetensors.DecodeFloat32(tensor.Dtype, tensor.Data)
		if err != nil {
			t.Fatal(err)
		}
		v := cudalower.Value{Shape: tensor.Shape, Data: make([]float64, len(data))}
		for i, x := range data {
			v.Data[i] = float64(x)
		}
		vals[info.Name] = v
	}
	return vals
}

// compareLayer lowers layer i of m for the reference's tokens, evaluates
// it on the reference's input and weights, and returns the largest output
// difference relative to the largest reference output.
func compareLayer(m *modelfacts.Model, i int, ref map[string]cudalower.Value) (float64, error) {
	in, want := ref["layer_in"], ref["layer_out"]
	tokens := in.Shape[0]
	lay, err := ImportLayer(m, i, tokens)
	if err != nil {
		return 0, err
	}
	got, err := evalLayer(lay, &m.Layers[i], in, ref, refPositions[:tokens])
	if err != nil {
		return 0, err
	}
	var maxDiff, maxRef float64
	for j := range want.Data {
		maxDiff = max(maxDiff, math.Abs(got.Data[j]-want.Data[j]))
		maxRef = max(maxRef, math.Abs(want.Data[j]))
	}
	return maxDiff / maxRef, nil
}

// evalLayer runs the stages of lay in order, filling the attention hole
// with [refAttention] and each weight leaf from weights.
func evalLayer(lay Layer, f *modelfacts.Layer, in cudalower.Value, weights map[string]cudalower.Value, positions []int) (cudalower.Value, error) {
	tokens := in.Shape[0]
	vals := map[string]cudalower.Value{"layer_in": in}
	vals["rope_cos_q"], vals["rope_sin_q"] = RoPETables(f, f.Heads, positions)
	vals["rope_cos_k"], vals["rope_sin_k"] = RoPETables(f, f.KVHeads, positions)
	var out cudalower.Value
	holes := lay.Holes
	for _, s := range lay.Stages {
		// A hole runs once every input it reads exists.
		for len(holes) > 0 && allPresent(vals, holes[0].Inputs) {
			h := holes[0]
			holes = holes[1:]
			if h.Attention == nil {
				return out, fmt.Errorf("no reference for hole %s", h.Name)
			}
			vals[h.Name] = round(refAttention(h.Attention, tokens, vals["q"], vals["k"], vals["v"]), h.Out)
		}
		env := make(map[string]cudalower.Value)
		for _, x := range s.Inputs {
			v, ok := vals[x.Name]
			if !ok {
				return out, fmt.Errorf("stage %s: no value for input %s", s.Name, x.Name)
			}
			env[x.Name] = v
		}
		for _, w := range s.Weights {
			v, ok := weights[w.Name]
			if !ok {
				return out, fmt.Errorf("stage %s: reference has no weight %s", s.Name, w.Name)
			}
			if !slices.Equal(v.Shape, w.Shape) {
				return out, fmt.Errorf("stage %s: weight %s is %v, lowered as %v", s.Name, w.Name, v.Shape, w.Shape)
			}
			env[w.Leaf] = interleaveRows(v, w.Interleave)
		}
		v, err := cudalower.Eval(s.Expr, env)
		if err != nil {
			return out, fmt.Errorf("stage %s: %w", s.Name, err)
		}
		vals[s.Name] = round(v, s.Out)
		out = vals[s.Name]
	}
	return out, nil
}

func allPresent(vals map[string]cudalower.Value, names []string) bool {
	for _, n := range names {
		if _, ok := vals[n]; !ok {
			return false
		}
	}
	return true
}

func round(v cudalower.Value, d cudalower.DType) cudalower.Value {
	if d != cudalower.BF16 {
		return v
	}
	out := cudalower.Value{Shape: v.Shape, Data: make([]float64, len(v.Data))}
	for i, x := range v.Data {
		out.Data[i] = float64(cudalower.BF16.Round(float32(x)))
	}
	return out
}

// interleaveRows applies p to the rows of v, or to its elements when v is
// a vector.
func interleaveRows(v cudalower.Value, p Interleave) cudalower.Value {
	if p.RotaryDim == 0 {
		return v
	}
	cols := 1
	if len(v.Shape) == 2 {
		cols = v.Shape[1]
	}
	out := cudalower.Value{Shape: v.Shape, Data: make([]float64, len(v.Data))}
	for r := range v.Shape[0] {
		src := p.Source(r)
		copy(out.Data[r*cols:(r+1)*cols], v.Data[src*cols:(src+1)*cols])
	}
	return out
}

// refAttention is causal grouped-query attention in float64 over tokens in
// order, with the hole's scale and sliding window.
func refAttention(a *AttentionHole, tokens int, q, k, v cudalower.Value) cudalower.Value {
	hd, group := a.HeadDim, a.Heads/a.KVHeads
	out := cudalower.Value{Shape: []int{tokens, a.Heads * hd}, Data: make([]float64, tokens*a.Heads*hd)}
	scores := make([]float64, tokens)
	for h := range a.Heads {
		kh := h / group
		for i := range tokens {
			qi := q.Data[(i*a.Heads+h)*hd:][:hd]
			mx := math.Inf(-1)
			for j := range tokens {
				scores[j] = math.Inf(-1)
				if j > i || a.SlidingWindow > 0 && i-j >= a.SlidingWindow {
					continue
				}
				kj := k.Data[(j*a.KVHeads+kh)*hd:][:hd]
				s := 0.0
				for c := range hd {
					s += qi[c] * kj[c]
				}
				scores[j] = s * a.Scale
				mx = max(mx, scores[j])
			}
			sum := 0.0
			for j := range tokens {
				scores[j] = math.Exp(scores[j] - mx)
				sum += scores[j]
			}
			o := out.Data[(i*a.Heads+h)*hd:][:hd]
			for j := range tokens {
				vj := v.Data[(j*a.KVHeads+kh)*hd:][:hd]
				for c := range hd {
					o[c] += scores[j] / sum * vj[c]
				}
			}
		}
	}
	return out
}
