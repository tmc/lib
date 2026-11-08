package main

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// The tests in this file require every prompt-batched kernel to reproduce
// the scalar-token kernel forward uses, bit for bit, on random inputs. Token
// counts include 1, the 16-token kernel group, one past it, and more than two
// groups.

func afmoeNativeCore(t *testing.T, dev *cuda.Device) *afmoeCoreModule {
	t.Helper()
	m, err := compileAfmoeCoreModule(dev)
	if m != nil {
		t.Cleanup(func() {
			if err := m.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func afmoeNativeAttention(t *testing.T, dev *cuda.Device) *afmoeAttentionModule {
	t.Helper()
	m, err := compileAfmoeAttentionModule(dev)
	if m != nil {
		t.Cleanup(func() {
			if err := m.Close(); err != nil {
				t.Error(err)
			}
		})
	}
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// afmoeNativeRandom returns n BF16-valued normal samples with deviation sd.
func afmoeNativeRandom(r *rand.Rand, n int, sd float64) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = afmoeBF16(float32(r.NormFloat64() * sd))
	}
	return v
}

func afmoeNativeMatrix(t *testing.T, dev *cuda.Device, values []float32) deviceWeight {
	t.Helper()
	return deviceWeight{buf: afmoeNativeUpload(t, dev, roundBF16(values)), dtype: weightBF16}
}

func afmoeNativeSameBits[T float32 | int32](t *testing.T, name string, got, want []T) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	for i := range got {
		g, w := any(got[i]), any(want[i])
		if f, ok := g.(float32); ok {
			g, w = math.Float32bits(f), math.Float32bits(w.(float32))
		}
		if g != w {
			t.Fatalf("%s[%d] = %v (%v), want %v (%v)", name, i, got[i], g, want[i], w)
		}
	}
}

func TestAFMoENativeLinearTokens(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeCore(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(1, 1))
	for _, tt := range []struct {
		rows, cols, tokens int
		round              bool
	}{
		{37, 300, 1, true}, {37, 300, 16, true}, {37, 300, 17, false}, {64, 2048, 40, true}, {5, 4096, 33, true}, {512, 2048, 128, true},
	} {
		t.Run(fmt.Sprintf("%dx%d_tokens%d", tt.rows, tt.cols, tt.tokens), func(t *testing.T) {
			w := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, tt.rows*tt.cols, 0.05))
			x := afmoeNativeRandom(r, tt.tokens*tt.cols, 1)
			in := afmoeNativeUpload(t, dev, x)
			out := afmoeNativeUpload(t, dev, make([]float32, tt.tokens*tt.rows))
			if err := m.emitLinearTokens(w, in, out, tt.rows, tt.cols, tt.tokens, tt.round, emit); err != nil {
				t.Fatal(err)
			}
			one := afmoeNativeUpload(t, dev, make([]float32, tt.rows))
			var want []float32
			for tok := range tt.tokens {
				if err := m.emitLinear(w, in.Slice(tok*tt.cols, (tok+1)*tt.cols), one, tt.rows, tt.cols, tt.round, emit); err != nil {
					t.Fatal(err)
				}
				afmoeNativeSync(t, dev)
				want = append(want, afmoeNativeDownload(t, one)...)
			}
			afmoeNativeSameBits(t, "linear", afmoeNativeDownload(t, out), want)
		})
	}
}

func TestAFMoENativeRoPETokens(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeAttention(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(2, 2))
	for _, tt := range []struct{ heads, headDim, tokens, pos int }{
		{4, 16, 1, 0}, {4, 16, 17, 3}, {32, 128, 40, 2040}, {4, 128, 128, 11900},
	} {
		t.Run(fmt.Sprintf("heads%d_dim%d_tokens%d_pos%d", tt.heads, tt.headDim, tt.tokens, tt.pos), func(t *testing.T) {
			width := tt.heads * tt.headDim
			x := afmoeNativeRandom(r, tt.tokens*width, 1)
			batched := afmoeNativeUpload(t, dev, x)
			serial := afmoeNativeUpload(t, dev, x)
			if err := m.emitRoPETokens(batched, tt.heads, tt.headDim, tt.tokens, tt.pos, 10000, emit); err != nil {
				t.Fatal(err)
			}
			for tok := range tt.tokens {
				if err := m.emitRoPE(serial.Slice(tok*width, (tok+1)*width), tt.heads, tt.headDim, tt.pos+tok, 10000, emit); err != nil {
					t.Fatal(err)
				}
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, "rope", afmoeNativeDownload(t, batched), afmoeNativeDownload(t, serial))
		})
	}
}

// TestAFMoENativePrefillFusions compares the fused launches prefill uses
// without exactPrefill (embedding, query and key norm with RoPE, and norm,
// residual and norm) with the launches they replace, at Trinity-Mini's
// shapes.
func TestAFMoENativePrefillFusions(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	core, attn, dec := afmoeNativeCore(t, dev), afmoeNativeAttention(t, dev), afmoeNativeDecode(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(18, 18))
	const vocab, h, eps, theta = 300, 2048, 1e-5, 10000
	s := afmoeAttentionShape{32, 4, 128}
	table := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, vocab*h, 0.1))
	weight := func(n int) cudamem.Slice[float32] {
		v := afmoeNativeRandom(r, n, 0.1)
		for i := range v {
			v[i] = afmoeBF16(1 + v[i])
		}
		return afmoeNativeUpload(t, dev, v)
	}
	qw, kw, wy, wx := weight(s.HeadDim), weight(s.HeadDim), weight(h), weight(h)
	for _, tt := range []struct{ tokens, pos int }{{1, 0}, {17, 5}, {128, 0}, {128, 1990}} {
		t.Run(fmt.Sprintf("tokens%d_pos%d", tt.tokens, tt.pos), func(t *testing.T) {
			n := tt.tokens
			ids := make([]int32, n)
			for i := range ids {
				ids[i] = int32(r.IntN(vocab))
			}
			got, want := afmoeNativeUpload(t, dev, make([]float32, n*h)), afmoeNativeUpload(t, dev, make([]float32, n*h))
			if err := core.emitEmbeddingTokensAt(table, got, afmoeNativeUpload(t, dev, ids), vocab, h, 45.25, emit); err != nil {
				t.Fatal(err)
			}
			for i, id := range ids {
				if err := core.emitEmbedding(table, want.Slice(i*h, (i+1)*h), int(id), vocab, h, 45.25, emit); err != nil {
					t.Fatal(err)
				}
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, "embedding", afmoeNativeDownload(t, got), afmoeNativeDownload(t, want))

			for _, rope := range []bool{false, true} {
				qv, kv := afmoeNativeRandom(r, n*s.Heads*s.HeadDim, 1), afmoeNativeRandom(r, n*s.KVHeads*s.HeadDim, 1)
				q, k := afmoeNativeUpload(t, dev, qv), afmoeNativeUpload(t, dev, kv)
				qRef, kRef := afmoeNativeUpload(t, dev, qv), afmoeNativeUpload(t, dev, kv)
				if err := dec.emitQKNormRoPETokens(q, k, qw, kw, tt.pos, n, s, eps, theta, rope, emit); err != nil {
					t.Fatal(err)
				}
				if err := attn.emitHeadNorm(qRef, qRef, qw, n*s.Heads, s.HeadDim, eps, emit); err != nil {
					t.Fatal(err)
				}
				if err := attn.emitHeadNorm(kRef, kRef, kw, n*s.KVHeads, s.HeadDim, eps, emit); err != nil {
					t.Fatal(err)
				}
				if rope {
					if err := attn.emitRoPETokens(qRef, s.Heads, s.HeadDim, n, tt.pos, theta, emit); err != nil {
						t.Fatal(err)
					}
					if err := attn.emitRoPETokens(kRef, s.KVHeads, s.HeadDim, n, tt.pos, theta, emit); err != nil {
						t.Fatal(err)
					}
				}
				afmoeNativeSync(t, dev)
				afmoeNativeSameBits(t, fmt.Sprintf("q rope %v", rope), afmoeNativeDownload(t, q), afmoeNativeDownload(t, qRef))
				afmoeNativeSameBits(t, fmt.Sprintf("k rope %v", rope), afmoeNativeDownload(t, k), afmoeNativeDownload(t, kRef))
			}

			yv, xv := afmoeNativeRandom(r, n*h, 1), afmoeNativeRandom(r, n*h, 1)
			y := afmoeNativeUpload(t, dev, yv)
			x, xRef := afmoeNativeUpload(t, dev, xv), afmoeNativeUpload(t, dev, xv)
			out, outRef, post := afmoeNativeUpload(t, dev, make([]float32, n*h)), afmoeNativeUpload(t, dev, make([]float32, n*h)), afmoeNativeUpload(t, dev, make([]float32, n*h))
			if err := dec.emitAddNormTokens(y, wy, x, wx, out, h, n, eps, emit); err != nil {
				t.Fatal(err)
			}
			if err := attn.emitHeadNorm(y, post, wy, n, h, eps, emit); err != nil {
				t.Fatal(err)
			}
			if err := core.emitResidual(xRef, xRef, post, emit); err != nil {
				t.Fatal(err)
			}
			if err := attn.emitHeadNorm(xRef, outRef, wx, n, h, eps, emit); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, "add norm x", afmoeNativeDownload(t, x), afmoeNativeDownload(t, xRef))
			afmoeNativeSameBits(t, "add norm out", afmoeNativeDownload(t, out), afmoeNativeDownload(t, outRef))
		})
	}
}

func TestAFMoENativeDenseMLPTokens(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeMoEKernels(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(3, 3))
	for _, tt := range []struct{ hidden, inter, tokens int }{
		{64, 96, 1}, {64, 96, 16}, {64, 96, 17}, {300, 48, 40}, {2048, 1024, 33}, {50, 7, 8}, {2048, 6144, 9},
	} {
		t.Run(fmt.Sprintf("h%d_i%d_tokens%d", tt.hidden, tt.inter, tt.tokens), func(t *testing.T) {
			h, inter := tt.hidden, tt.inter
			gate := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.05))
			up := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.05))
			down := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.05))
			x := afmoeNativeRandom(r, tt.tokens*h, 1)
			in := afmoeNativeUpload(t, dev, x)
			act := afmoeNativeUpload(t, dev, make([]float32, tt.tokens*inter))
			out := afmoeNativeUpload(t, dev, make([]float32, tt.tokens*h))
			if err := m.emitDenseMLPTokens(gate, up, down, in, act, out, h, inter, tt.tokens, nil, emit); err != nil {
				t.Fatal(err)
			}
			oneIn := afmoeNativeUpload(t, dev, make([]float32, h))
			oneAct := afmoeNativeUpload(t, dev, make([]float32, inter))
			oneOut := afmoeNativeUpload(t, dev, make([]float32, h))
			var wantAct, wantOut []float32
			for tok := range tt.tokens {
				if err := oneIn.CopyFromHost(x[tok*h : (tok+1)*h]); err != nil {
					t.Fatal(err)
				}
				if err := m.emitDenseMLP(gate, up, down, oneIn, oneAct, oneOut, h, inter, emit); err != nil {
					t.Fatal(err)
				}
				afmoeNativeSync(t, dev)
				wantAct = append(wantAct, afmoeNativeDownload(t, oneAct)...)
				wantOut = append(wantOut, afmoeNativeDownload(t, oneOut)...)
			}
			afmoeNativeSameBits(t, "activation", afmoeNativeDownload(t, act), wantAct)
			afmoeNativeSameBits(t, "output", afmoeNativeDownload(t, out), wantOut)
		})
	}
}

// TestAFMoENativeMoETokens compares emitMoETokens with emitMoE per token,
// including routing ties, experts selected by every token (more than two
// kernel groups) while the rest are selected by none, both scatter
// accumulations, and both 128-expert and non-128-expert configurations.
func TestAFMoENativeMoETokens(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeMoEKernels(t, dev)
	r := rand.New(rand.NewPCG(4, 4))
	const h, inter = 64, 48
	sharedGate := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.1))
	sharedUp := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.1))
	sharedDown := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.1))

	for _, ec := range []struct {
		experts int
		topK    int
	}{
		{128, 8},
		{32, 4},
		{8, 2},
	} {
		t.Run(fmt.Sprintf("experts%d_top%d", ec.experts, ec.topK), func(t *testing.T) {
			gate := make([]deviceWeight, ec.experts)
			up := make([]deviceWeight, ec.experts)
			down := make([]deviceWeight, ec.experts)
			for e := range ec.experts {
				gate[e] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.1))
				up[e] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.1))
				down[e] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, 0.1))
			}
			tables, err := newAFMoEExpertTablesForExperts(dev, gate, up, down, h, inter, ec.experts)
			if tables != nil {
				t.Cleanup(func() {
					if err := tables.Close(); err != nil {
						t.Error(err)
					}
				})
			}
			if err != nil {
				t.Fatal(err)
			}
			randomRouter := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, ec.experts*h, 0.2))
			zeroRouter := afmoeNativeMatrix(t, dev, make([]float32, ec.experts*h))
			cases := []struct {
				name   string
				tokens int
				router deviceWeight
				bias   func(e int) float32
			}{
				{"random1", 1, randomRouter, func(int) float32 { return float32(r.NormFloat64() * 0.01) }},
				{"random17", 17, randomRouter, func(int) float32 { return float32(r.NormFloat64() * 0.01) }},
				{"ties", 17, zeroRouter, func(int) float32 { return float32(r.IntN(2)) / 4 }},
				{"concentrated", 40, randomRouter, func(e int) float32 { return float32(10 * min(1, max(0, ec.topK-e))) }},
			}
			if ec.experts == 128 {
				cases = append(cases,
					struct {
						name   string
						tokens int
						router deviceWeight
						bias   func(e int) float32
					}{"random16", 16, randomRouter, func(int) float32 { return float32(r.NormFloat64() * 0.01) }},
					struct {
						name   string
						tokens int
						router deviceWeight
						bias   func(e int) float32
					}{"random128", 128, randomRouter, func(int) float32 { return float32(r.NormFloat64() * 0.01) }},
				)
			}
			for _, tt := range cases {
				for _, wide := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s_wide%v", tt.name, wide), func(t *testing.T) {
						afmoeNativeMoETokens(t, dev, m, tables, tt.router, sharedGate, sharedUp, sharedDown, r, ec.experts, ec.topK, tt.tokens, tt.bias, wide)
					})
				}
			}
		})
	}
}

func afmoeNativeMoETokens(t *testing.T, dev *cuda.Device, m *afmoeMoEKernels, tables *afmoeExpertTables, router, sharedGate, sharedUp, sharedDown deviceWeight, r *rand.Rand, experts, topK, tokens int, biasFn func(int) float32, wide bool) {
	const h, inter = 64, 48
	emit := afmoeNativeEmit(dev)
	biasValues := make([]float32, experts)
	for e := range biasValues {
		biasValues[e] = biasFn(e)
	}
	bias := afmoeNativeUpload(t, dev, biasValues)
	x := afmoeNativeRandom(r, tokens*h, 1)
	routes := tokens * topK
	alloc := func(n int) cudamem.Slice[float32] { return afmoeNativeUpload(t, dev, make([]float32, n)) }
	allocInt := func(n int) cudamem.Slice[int32] { return afmoeNativeUpload(t, dev, make([]int32, n)) }
	b := &afmoeMoETokenBuffers{
		Input: afmoeNativeUpload(t, dev, x), Logits: alloc(tokens * experts), Weights: alloc(routes),
		SharedAct: alloc(tokens * inter), SharedOut: alloc(tokens * h),
		RoutedAct: alloc(routes * inter), RoutedOut: alloc(routes * h), Output: alloc(tokens * h),
		IDs: allocInt(routes), Pairs: allocInt(routes), Offsets: allocInt(experts + 1), Fault: allocInt(1),
	}
	if err := m.emitMoETokens(tables, router, bias, sharedGate, sharedUp, sharedDown, b, tokens, topK, true, 1e-20, 2.826, wide, nil, emit); err != nil {
		t.Fatal(err)
	}
	afmoeNativeSync(t, dev)
	if err := afmoeCheckFaults(b.Fault, 0); err != nil {
		t.Fatal(err)
	}
	one := &afmoeMoEBuffers{
		Input: alloc(h), Logits: alloc(experts), Weights: alloc(topK), SharedAct: alloc(inter), SharedOut: alloc(h),
		RoutedAct: alloc(topK * inter), RoutedOut: alloc(topK * h), Output: alloc(h), IDs: allocInt(topK), Fault: allocInt(1),
	}
	var ids []int32
	var weights, act, out, output []float32
	for tok := range tokens {
		if err := one.Input.CopyFromHost(x[tok*h : (tok+1)*h]); err != nil {
			t.Fatal(err)
		}
		if err := m.emitMoE(tables, router, bias, sharedGate, sharedUp, sharedDown, one, topK, true, 1e-20, 2.826, wide, emit); err != nil {
			t.Fatal(err)
		}
		afmoeNativeSync(t, dev)
		if err := afmoeCheckFaults(one.Fault, 0); err != nil {
			t.Fatal(err)
		}
		ids = append(ids, afmoeNativeDownload(t, one.IDs)...)
		weights = append(weights, afmoeNativeDownload(t, one.Weights)...)
		act = append(act, afmoeNativeDownload(t, one.RoutedAct)...)
		out = append(out, afmoeNativeDownload(t, one.RoutedOut)...)
		output = append(output, afmoeNativeDownload(t, one.Output)...)
	}
	afmoeNativeSameBits(t, "IDs", afmoeNativeDownload(t, b.IDs), ids)
	afmoeNativeSameBits(t, "weights", afmoeNativeDownload(t, b.Weights), weights)
	afmoeNativeSameBits(t, "routed activation", afmoeNativeDownload(t, b.RoutedAct), act)
	afmoeNativeSameBits(t, "routed output", afmoeNativeDownload(t, b.RoutedOut), out)
	afmoeNativeSameBits(t, "output", afmoeNativeDownload(t, b.Output), output)
	offsets := afmoeNativeDownload(t, b.Offsets)
	if offsets[0] != 0 || offsets[experts] != int32(routes) {
		t.Fatalf("bucket offsets %v, want 0..%d", offsets, routes)
	}
}

// TestAFMoENativeAttentionTokens compares emitDecodeTokens with emitDecode
// per position, across sliding windows and tiles that start past position 0.
func TestAFMoENativeAttentionTokens(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeAttention(t, dev)
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(6, 6))
	for _, tt := range []struct {
		shape               afmoeAttentionShape
		pos, tokens, window int
	}{
		{afmoeAttentionShape{4, 2, 16}, 0, 1, 0}, {afmoeAttentionShape{4, 2, 16}, 0, 17, 5}, {afmoeAttentionShape{4, 2, 16}, 7, 9, 0},
		{afmoeAttentionShape{32, 4, 128}, 0, 128, 0}, {afmoeAttentionShape{32, 4, 128}, 1990, 128, 2048},
	} {
		t.Run(fmt.Sprintf("heads%d_pos%d_tokens%d_window%d", tt.shape.Heads, tt.pos, tt.tokens, tt.window), func(t *testing.T) {
			width, stride := tt.shape.Heads*tt.shape.HeadDim, tt.shape.KVHeads*tt.shape.HeadDim
			rows := tt.pos + tt.tokens
			q := afmoeNativeUpload(t, dev, afmoeNativeRandom(r, tt.tokens*width, 1))
			keys := afmoeNativeUpload(t, dev, afmoeNativeRandom(r, rows*stride, 1))
			values := afmoeNativeUpload(t, dev, afmoeNativeRandom(r, rows*stride, 1))
			batched := afmoeNativeUpload(t, dev, make([]float32, tt.tokens*width))
			serial := afmoeNativeUpload(t, dev, make([]float32, tt.tokens*width))
			if err := m.emitDecodeTokens(q, keys, values, batched, tt.shape, tt.pos, tt.tokens, tt.window, emit); err != nil {
				t.Fatal(err)
			}
			for tok := range tt.tokens {
				if err := m.emitDecode(q.Slice(tok*width, (tok+1)*width), keys, values, serial.Slice(tok*width, (tok+1)*width), tt.shape, tt.pos+tok, tt.window, emit); err != nil {
					t.Fatal(err)
				}
			}
			afmoeNativeSync(t, dev)
			afmoeNativeSameBits(t, "attention", afmoeNativeDownload(t, batched), afmoeNativeDownload(t, serial))
		})
	}
}

// afmoeNativeTinyConfig is a small AFMoE architecture with Mini's expert
// count and routing (128 experts, top 8) and a 5-position sliding window,
// so a short prompt crosses it.
func afmoeNativeTinyConfig() *afmoeConfig {
	return &afmoeConfig{
		ModelConfig: ModelConfig{ModelType: "afmoe", HiddenSize: 64, IntermediateSize: 96, NumHiddenLayers: 4,
			NumAttentionHeads: 4, NumKeyValueHeads: 2, ExplicitHeadDim: 16, VocabSize: 300,
			RmsNormEps: 1e-5, RopeTheta: 10000, MaxSeqLen: 64},
		LayerTypes:    []string{"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"},
		SlidingWindow: 5, NumDenseLayers: 2, MoEIntermediateSize: 32, NumExperts: 128, NumExpertsPerTok: 8,
		NumSharedExperts: 1, RouteNorm: true, RouteScale: 2.826,
	}
}

// TestAFMoENativePrefillMatchesForward runs a synthetic model's prompt
// through forward one position at a time and through prefill with several
// tile sizes, and requires identical KV caches, final logits and token.
func TestAFMoENativePrefillMatchesForward(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	cfg := afmoeNativeTinyConfig()
	r := rand.New(rand.NewPCG(5, 5))
	weights := &afmoeWeights{Tensors: make(map[string]deviceWeight)}
	for _, spec := range cfg.tensors() {
		n := 1
		for _, d := range spec.Shape {
			n *= d
		}
		if len(spec.Shape) == 2 {
			weights.Tensors[spec.Name] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, n, 1/math.Sqrt(float64(spec.Shape[1]))))
			continue
		}
		v := afmoeNativeRandom(r, n, 0.01)
		if !strings.HasSuffix(spec.Name, "bias") {
			for i := range v {
				v[i] = afmoeBF16(1 + 10*v[i])
			}
		}
		weights.Tensors[spec.Name] = deviceWeight{buf: afmoeNativeUpload(t, dev, v), dtype: weightF32}
	}
	const context, promptLen = 16, 13
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(r.IntN(cfg.VocabSize))
	}
	for _, wide := range []bool{false, true} {
		t.Run(fmt.Sprintf("wide%v", wide), func(t *testing.T) {
			d, err := newAfmoeDecoder(dev, cfg, weights, context, wide)
			if d != nil {
				t.Cleanup(func() {
					if err := d.Close(); err != nil {
						t.Error(err)
					}
				})
			}
			if err != nil {
				t.Fatal(err)
			}
			kv := cfg.NumKeyValueHeads * cfg.HeadDim()
			state := func(logits cudamem.Slice[float32]) (cache []float32, out []float32) {
				for _, l := range d.layers {
					cache = append(cache, afmoeNativeDownload(t, l.keys)[:promptLen*kv]...)
					cache = append(cache, afmoeNativeDownload(t, l.values)[:promptLen*kv]...)
				}
				return cache, afmoeNativeDownload(t, logits)
			}
			var want int32
			for pos, tok := range prompt {
				if want, err = d.forward(tok, pos, pos == promptLen-1); err != nil {
					t.Fatal(err)
				}
			}
			wantCache, wantLogits := state(d.f32["logits"])
			tile := d.tile
			for _, tt := range []struct {
				tile  int
				exact bool
			}{{tile, true}, {5, true}, {1, true}, {tile, false}, {5, false}} {
				if err := d.reset(); err != nil {
					t.Fatal(err)
				}
				d.tile, d.exactPrefill = tt.tile, tt.exact
				got, err := d.prefill(prompt)
				d.tile, d.exactPrefill = tile, false
				if err != nil {
					t.Fatal(err)
				}
				cache, logits := state(d.f32["tokens_logits"])
				if got != want {
					t.Errorf("tile %d exact %v: token %d, want %d", tt.tile, tt.exact, got, want)
				}
				if tt.exact {
					afmoeNativeSameBits(t, fmt.Sprintf("tile %d KV", tt.tile), cache, wantCache)
					afmoeNativeSameBits(t, fmt.Sprintf("tile %d logits", tt.tile), logits, wantLogits)
					continue
				}
				// Tensor-core prefill differs from forward by BF16 rounding
				// in every projection, compounded over the layers.
				afmoeNativeRMSClose(t, fmt.Sprintf("tile %d tensor-core KV", tt.tile), cache, wantCache, 1.0/128)
				afmoeNativeRMSClose(t, fmt.Sprintf("tile %d tensor-core logits", tt.tile), logits, wantLogits, 1.0/128)
			}
		})
	}
}

func afmoeMaxAbsDiff(t *testing.T, name string, got, want []float32, tol float64) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	var maxDiff float64
	for i := range got {
		if !afmoeFinite(got[i]) || got[i] != afmoeBF16(got[i]) {
			t.Fatalf("%s[%d] = %v is non-finite or not BF16-rounded", name, i, got[i])
		}
		d := math.Abs(float64(got[i] - want[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > tol {
		t.Fatalf("%s: max_abs_diff = %g exceeds tolerance %g", name, maxDiff, tol)
	}
	return maxDiff
}

// TestAFMoENativeMoETokensMMAAB compares the opt-in Tensor Core m16n8k16
// grouped-MoE prefill kernels (LLAMA_AFMOE_PREFILL_MMA=1 / m.prefillMMA=true)
// against the default CUDA-core prefill kernels (m.prefillMMA=false), reporting
// max_abs_diff on routed activation, routed output, and combined MoE output.
func TestAFMoENativeMoETokensMMAAB(t *testing.T) {
	dev := newAFMoENativeDevice(t)
	m := afmoeNativeMoEKernels(t, dev)
	defer func() { m.prefillMMA = false }()
	emit := afmoeNativeEmit(dev)
	r := rand.New(rand.NewPCG(7, 7))

	for _, shape := range []struct {
		name           string
		experts, topK  int
		h, inter, toks int
		sd             float64
		tol            float64
		skewed         bool
	}{
		{"small_h64_i48_t17_e16", 16, 4, 64, 48, 17, 0.1, 5e-2, false},
		{"tail_h72_i52_t19_e64", 64, 8, 72, 52, 19, 0.1, 5e-2, false},
		{"small_h64_i48_t17", 128, 8, 64, 48, 17, 0.1, 5e-2, false},
		{"small_h64_i48_t128", 128, 8, 64, 48, 128, 0.1, 5e-2, false},
		{"mini_h2048_i1024_p128_uniform", 128, 8, 2048, 1024, 128, 0.02, 5e-2, false},
		{"mini_h2048_i1024_p128_skewed", 128, 8, 2048, 1024, 128, 0.02, 5e-2, true},
	} {
		t.Run(shape.name, func(t *testing.T) {
			experts, topK := shape.experts, shape.topK
			h, inter, tokens := shape.h, shape.inter, shape.toks
			gate, up, down := make([]deviceWeight, experts), make([]deviceWeight, experts), make([]deviceWeight, experts)
			for e := range experts {
				gate[e] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, shape.sd))
				up[e] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, shape.sd))
				down[e] = afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, shape.sd))
			}
			tables, err := newAFMoEExpertTablesForExperts(dev, gate, up, down, h, inter, experts)
			if tables != nil {
				t.Cleanup(func() {
					if err := tables.Close(); err != nil {
						t.Error(err)
					}
				})
			}
			if err != nil {
				t.Fatal(err)
			}
			sharedGate := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, shape.sd))
			sharedUp := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, shape.sd))
			sharedDown := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, h*inter, shape.sd))
			router := afmoeNativeMatrix(t, dev, afmoeNativeRandom(r, experts*h, shape.sd))
			biasHost := afmoeNativeRandom(r, experts, 0.01)
			if shape.skewed {
				// Match measured p128 route census (~93/128 active experts, 52-110 tokens on hottest expert).
				biasHost[0] = 0.36
				for e := 1; e < min(8, experts); e++ {
					biasHost[e] = 0.24 - 0.02*float32(e)
				}
				for e := min(93, experts); e < experts; e++ {
					biasHost[e] = -2.0
				}
			}
			bias := afmoeNativeUpload(t, dev, biasHost)
			x := afmoeNativeRandom(r, tokens*h, 1)
			routes := tokens * topK

			allocBufs := func() *afmoeMoETokenBuffers {
				alloc := func(n int) cudamem.Slice[float32] { return afmoeNativeUpload(t, dev, make([]float32, n)) }
				allocInt := func(n int) cudamem.Slice[int32] { return afmoeNativeUpload(t, dev, make([]int32, n)) }
				return &afmoeMoETokenBuffers{
					Input: afmoeNativeUpload(t, dev, x), Logits: alloc(tokens * experts), Weights: alloc(routes),
					SharedAct: alloc(tokens * inter), SharedOut: alloc(tokens * h),
					RoutedAct: alloc(routes * inter), RoutedOut: alloc(routes * h), Output: alloc(tokens * h),
					IDs: allocInt(routes), Pairs: allocInt(routes), Offsets: allocInt(experts + 1), Fault: allocInt(1),
				}
			}

			baseBuf := allocBufs()
			mmaBuf := allocBufs()

			// Warmup both baseline CUDA-core and opt-in Tensor-Core MMA prefill MoE
			m.prefillMMA = false
			if err := m.emitMoETokens(tables, router, bias, sharedGate, sharedUp, sharedDown, baseBuf, tokens, topK, true, 1e-20, 2.826, false, nil, emit); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)
			m.prefillMMA = true
			if err := m.emitMoETokens(tables, router, bias, sharedGate, sharedUp, sharedDown, mmaBuf, tokens, topK, true, 1e-20, 2.826, false, nil, emit); err != nil {
				t.Fatal(err)
			}
			afmoeNativeSync(t, dev)

			// Collect repeated paired ABBA trials (N=5) to guard against single-shot timing noise.
			const trials = 5
			cudaSamples := make([]time.Duration, trials)
			mmaSamples := make([]time.Duration, trials)
			runCUDA := func() time.Duration {
				m.prefillMMA = false
				t0 := time.Now()
				if err := m.emitMoETokens(tables, router, bias, sharedGate, sharedUp, sharedDown, baseBuf, tokens, topK, true, 1e-20, 2.826, false, nil, emit); err != nil {
					t.Fatal(err)
				}
				afmoeNativeSync(t, dev)
				dur := time.Since(t0)
				if err := afmoeCheckFaults(baseBuf.Fault, 0); err != nil {
					t.Fatal(err)
				}
				return dur
			}
			runMMA := func() time.Duration {
				m.prefillMMA = true
				t0 := time.Now()
				if err := m.emitMoETokens(tables, router, bias, sharedGate, sharedUp, sharedDown, mmaBuf, tokens, topK, true, 1e-20, 2.826, false, nil, emit); err != nil {
					t.Fatal(err)
				}
				afmoeNativeSync(t, dev)
				dur := time.Since(t0)
				if err := afmoeCheckFaults(mmaBuf.Fault, 0); err != nil {
					t.Fatal(err)
				}
				return dur
			}
			for trial := range trials {
				if trial%2 == 0 {
					cudaSamples[trial] = runCUDA()
					mmaSamples[trial] = runMMA()
				} else {
					mmaSamples[trial] = runMMA()
					cudaSamples[trial] = runCUDA()
				}
			}
			stats, err := summarizeAFMoERepeatedTimings(cudaSamples, mmaSamples)
			if err != nil {
				t.Fatal(err)
			}
			cudaCoreDur := stats.CUDAMedian
			mmaDur := stats.MMAMedian

			hostOffsets := afmoeNativeDownload(t, baseBuf.Offsets)
			afmoeNativeSameBits(t, "IDs", afmoeNativeDownload(t, mmaBuf.IDs), afmoeNativeDownload(t, baseBuf.IDs))
			afmoeNativeSameBits(t, "Offsets", afmoeNativeDownload(t, mmaBuf.Offsets), hostOffsets)
			afmoeNativeSameBits(t, "Pairs", afmoeNativeDownload(t, mmaBuf.Pairs), afmoeNativeDownload(t, baseBuf.Pairs))
			afmoeNativeSameBits(t, "SharedOut", afmoeNativeDownload(t, mmaBuf.SharedOut), afmoeNativeDownload(t, baseBuf.SharedOut))

			activeExperts, tile8Passes, tile32Passes, maxRoutes := 0, 0, 0, 0
			for e := range experts {
				cnt := int(hostOffsets[e+1] - hostOffsets[e])
				if cnt > 0 {
					activeExperts++
					tile8Passes += (cnt + 7) / 8
					tile32Passes += (cnt + 31) / 32
					if cnt > maxRoutes {
						maxRoutes = cnt
					}
				}
			}
			activeWeightBytes := float64(activeExperts) * 3.0 * float64(h) * float64(inter) * 2.0
			cudaBWGBs := (activeWeightBytes / 1e9) / cudaCoreDur.Seconds()
			mmaBWGBs := (activeWeightBytes / 1e9) / mmaDur.Seconds()

			gotOut := afmoeNativeDownload(t, mmaBuf.Output)
			wantOut := afmoeNativeDownload(t, baseBuf.Output)
			actDiff := afmoeMaxAbsDiff(t, "routed_act", afmoeNativeDownload(t, mmaBuf.RoutedAct), afmoeNativeDownload(t, baseBuf.RoutedAct), shape.tol)
			outDiff := afmoeMaxAbsDiff(t, "routed_out", afmoeNativeDownload(t, mmaBuf.RoutedOut), afmoeNativeDownload(t, baseBuf.RoutedOut), shape.tol)
			combDiff := afmoeMaxAbsDiff(t, "output", gotOut, wantOut, shape.tol)

			const vocab = 64
			postMLPNorm := make([]float32, h)
			finalNorm := make([]float32, h)
			for j := range h {
				postMLPNorm[j] = 1
				finalNorm[j] = 1
			}
			lmHead := afmoeNativeRandom(r, vocab*h, 1/math.Sqrt(float64(h)))
			boundary, err := evaluateAFMoEEnclosingBoundary(x, gotOut, wantOut, postMLPNorm, finalNorm, lmHead, tokens, h, vocab, float32(shape.tol))
			if err != nil {
				t.Fatal(err)
			}
			if !boundary.DeterministicIDsMatch {
				t.Fatalf("enclosing boundary token ID mismatch at token %d: got=%v want=%v (max_logit_diff=%g max_tie_margin=%g)",
					boundary.FirstMismatchToken, boundary.GotTokenIDs, boundary.WantTokenIDs, boundary.MaxLogitAbsDiff, boundary.MaxTieMargin)
			}
			dispatch := selectAFMoEMeasuredPrefillDispatch(cudaCoreDur, mmaDur, boundary, float32(shape.tol))
			repeatedDispatch := selectAFMoERepeatedPrefillDispatch(cudaSamples, mmaSamples, boundary, float32(shape.tol))
			t.Logf("A/B %s (tokens=%d h=%d inter=%d active_experts=%d/%d max_routes=%d tile8_passes=%d tile32_passes=%d): cuda_median=%v [min=%v mean=%v max=%v iqr=%v] (%.1f GB/s, %.1f%% of 239.6) mma_median=%v [min=%v mean=%v max=%v iqr=%v] (%.1f GB/s, %.1f%% of 239.6) median_speedup=%.2fx mean_speedup=%.2fx mma_wins=%d/%d | max_abs_diff routed_act=%g routed_out=%g output=%g hidden=%g logit=%g tie_margin=%g | single_dispatch=%v (%s) repeated_dispatch=%v (%s)",
				shape.name, tokens, h, inter, activeExperts, experts, maxRoutes, tile8Passes, tile32Passes,
				cudaCoreDur, stats.CUDAMin, stats.CUDAMean, stats.CUDAMax, stats.CUDAIQR, cudaBWGBs, 100*cudaBWGBs/239.6,
				mmaDur, stats.MMAMin, stats.MMAMean, stats.MMAMax, stats.MMAIQR, mmaBWGBs, 100*mmaBWGBs/239.6,
				stats.MedianSpeedup, stats.MeanSpeedup, stats.MMAWins, stats.Trials, actDiff, outDiff, combDiff,
				boundary.MaxHiddenAbsDiff, boundary.MaxLogitAbsDiff, boundary.MaxTieMargin,
				dispatch.UseMMA, dispatch.Reason, repeatedDispatch.UseMMA, repeatedDispatch.Reason)
		})
	}
}
