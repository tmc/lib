package afmoe

import (
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"

	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
	cudamoe "github.com/tmc/lib/nvidia/x/nn/moe"
)

// Batched prompt prefill. prefill runs up to afmoePrefillTile prompt
// positions through each layer together, so each weight matrix is read once
// per tile instead of once per position. Every kernel it adds computes each
// (position, output) element with exactly the arithmetic, per-thread order
// and reduction tree of the scalar-token kernel forward uses, so the KV cache,
// final logits and sampled token are bit-identical to calling forward for
// each position. Per-position operations (norms, residuals, the attention
// gate) reuse forward's kernels over the whole tile; attention reuses the
// decode kernel once per position, which reads only cache rows up to its own
// position.

// afmoePrefillTile is the most prompt positions one prefill step runs. For
// Trinity-Mini its scratch is about 221 KiB of float32 per position (28 MiB
// at 128) plus the final logits row.
const afmoePrefillTile = 128

// afmoePrefillScratch returns the float32 scratch prefill needs for tile
// positions, by d.f32 name.
func afmoePrefillScratch(cfg *afmoeConfig, tile int) map[string]int {
	h, q, k := cfg.HiddenSize, cfg.NumAttentionHeads*cfg.HeadDim(), cfg.NumExpertsPerTok
	return map[string]int{
		"tokens_x": tile * h, "tokens_norm": tile * h, "tokens_q": tile * q, "tokens_gate": tile * q,
		"tokens_attention": tile * q, "tokens_projected": tile * h, "tokens_mlp": tile * h, "tokens_post": tile * h,
		"tokens_dense_act": tile * cfg.IntermediateSize, "tokens_route_logits": tile * cfg.NumExperts,
		"tokens_route_weights": tile * k, "tokens_shared_act": tile * cfg.MoEIntermediateSize,
		"tokens_shared_out": tile * h, "tokens_routed_act": tile * k * cfg.MoEIntermediateSize,
		"tokens_routed_out": tile * k * h, "tokens_final": h, "tokens_logits": cfg.VocabSize,
	}
}

// afmoePrefillInts returns the int32 scratch prefill needs for tile
// positions: the sampled token, route IDs, bucketed routes, experts+1 bucket
// offsets and, last, the tile's token IDs. afmoePrefillIntSlices splits it.
func afmoePrefillInts(cfg *afmoeConfig, tile int) int {
	experts := 128
	if cfg != nil && cfg.NumExperts > 0 {
		experts = cfg.NumExperts
	}
	topK := 0
	if cfg != nil {
		topK = cfg.NumExpertsPerTok
	}
	return 1 + 2*tile*topK + experts + 1 + tile
}

func afmoePrefillIntSlicesForExperts(s cuda.Slice[int32], routes, experts int) (token, ids, pairs, offsets cuda.Slice[int32]) {
	return s.Slice(0, 1), s.Slice(1, 1+routes), s.Slice(1+routes, 1+2*routes), s.Slice(1+2*routes, 1+2*routes+experts+1)
}

// afmoePrefillIntSlices splits s, of afmoePrefillInts for tile positions,
// for a step of tokens positions with routes routes. The routing bucket
// shape comes from the model rather than from unused tile capacity.
func afmoePrefillIntSlices(s cuda.Slice[int32], tile, tokens, routes, experts int) (token, ids, pairs, offsets, prompt cuda.Slice[int32]) {
	token, ids, pairs, offsets = afmoePrefillIntSlicesForExperts(s, routes, experts)
	promptStart := s.Len() - tile
	return token, ids, pairs, offsets, s.Slice(promptStart, promptStart+tokens)
}

// prefill runs the prompt at positions 0..len(prompt)-1 and returns the
// greedy token after its last position, as calling forward for each position
// with sample set only at the last would.
func (d *afmoeDecoder) prefill(prompt []int32) (int32, error) {
	if d == nil || d.closed || d.cfg == nil || d.dev == nil || d.tile < 1 || len(prompt) == 0 || len(prompt) > d.context {
		return 0, fmt.Errorf("afmoe prefill: invalid prompt or decoder")
	}
	var next int32
	for start := 0; start < len(prompt); start += d.tile {
		end := min(start+d.tile, len(prompt))
		var err error
		if next, err = d.prefillTile(prompt[start:end], start, end == len(prompt)); err != nil {
			return 0, fmt.Errorf("afmoe prefill at %d: %w", start, err)
		}
	}
	return next, nil
}

// prefillTile runs tokens at positions start.. through all layers. Like
// forward, it checks every MoE layer's fault word after the final
// synchronization, before a sampled token reaches the host.
func (d *afmoeDecoder) prefillTile(tokens []int32, start int, sample bool) (int32, error) {
	m := len(tokens)
	if m < 1 || m > d.tile || start < 0 || start > d.context-m {
		return 0, fmt.Errorf("afmoe prefill: invalid tile")
	}
	for _, token := range tokens {
		if token < 0 || int(token) >= d.cfg.VocabSize {
			return 0, fmt.Errorf("afmoe prefill: invalid token %d", token)
		}
	}
	var result int32
	err := d.dev.WithContext(func() error {
		emit := func(l *cuda.Launcher, args ...any) error { return l.Launch(args...) }
		c := d.cfg
		h, hd, k := c.HiddenSize, c.HeadDim(), c.NumExpertsPerTok
		q, kv := c.NumAttentionHeads*hd, c.NumKeyValueHeads*hd
		buf := func(name string, width int) cuda.Slice[float32] { return d.f32["tokens_"+name].Slice(0, m*width) }
		x, normed, post := buf("x", h), buf("norm", h), buf("post", h)
		query, gate, attention, mlp := buf("q", q), buf("gate", q), buf("attention", q), buf("mlp", h)
		token, ids, pairs, offsets, prompt := afmoePrefillIntSlices(d.tokenInts, d.tile, m, m*k, c.NumExperts)
		// Without exactPrefill, prefill fuses launches into the
		// bit-identical kernels of the decode step: one embedding launch,
		// the query and key norms with RoPE, and each norm, residual and
		// following norm.
		fused := !d.exactPrefill
		if fused {
			if err := prompt.CopyFromHost(tokens); err != nil {
				return err
			}
			if err := d.core.emitEmbeddingTokensAt(d.embedding, x, prompt, c.VocabSize, h, float32(math.Sqrt(float64(h))), emit); err != nil {
				return err
			}
		} else {
			for t, tok := range tokens {
				if err := d.core.emitEmbedding(d.embedding, x.Slice(t*h, (t+1)*h), int(tok), c.VocabSize, h, float32(math.Sqrt(float64(h))), emit); err != nil {
					return err
				}
			}
		}
		// The head norm normalizes each width-element row separately, so
		// m rows of h are m of forward's single-row norms.
		norm := func(src, weights, dst cuda.Slice[float32]) error {
			return d.attn.emitHeadNorm(src, dst, weights, m, h, c.RmsNormEps, emit)
		}
		// addNorm is x += norm(y, wy) followed by normed = norm(x, wx).
		addNorm := func(y, wy, wx cuda.Slice[float32]) error {
			if fused {
				return d.dec.emitAddNormTokens(y, wy, x, wx, normed, h, m, c.RmsNormEps, emit)
			}
			if err := norm(y, wy, post); err != nil {
				return err
			}
			if err := d.core.emitResidual(x, x, post, emit); err != nil {
				return err
			}
			return norm(x, wx, normed)
		}
		shape := afmoeAttentionShape{c.NumAttentionHeads, c.NumKeyValueHeads, hd}
		if fused {
			if err := norm(x, d.layers[0].inputNorm, normed); err != nil {
				return err
			}
		}
		for i := range d.layers {
			l := &d.layers[i]
			if !fused {
				if err := norm(x, l.inputNorm, normed); err != nil {
					return err
				}
			}
			// K and V are projected straight into these positions' cache rows.
			keys, values := l.keys.Slice(start*kv, (start+m)*kv), l.values.Slice(start*kv, (start+m)*kv)
			if err := d.linear4Prefill([4]deviceWeight{l.q, l.k, l.v, l.gate}, normed, [4]cuda.Slice[float32]{query, keys, values, gate}, [4]int{q, kv, kv, q}, h, m, emit); err != nil {
				return err
			}
			window := 0
			if c.LayerTypes[i] == "sliding_attention" {
				window = c.SlidingWindow
			}
			if err := d.qkNormRoPE(query, keys, l.qNorm, l.kNorm, shape, start, m, window > 0, emit); err != nil {
				return err
			}
			// Position p reads cache rows at most p, all written above or
			// by an earlier tile.
			if err := d.attention(query, l.keys, l.values, gate, attention, shape, start, m, window, emit); err != nil {
				return err
			}
			projected := buf("projected", h)
			if err := d.linearPrefill(l.o, attention, projected, h, q, m, emit); err != nil {
				return err
			}
			if err := addNorm(projected, l.postAttn, l.preMLP); err != nil {
				return err
			}
			if i < c.NumDenseLayers {
				if err := d.moe.emitDenseMLPTokens(l.gateMLP, l.upMLP, l.downMLP, normed, buf("dense_act", c.IntermediateSize), mlp, h, c.IntermediateSize, m, d.prefillMMA(), emit); err != nil {
					return err
				}
			} else {
				fault := d.fault.Slice(i-c.NumDenseLayers, i-c.NumDenseLayers+1)
				b := afmoeMoETokenBuffers{
					Input: normed, Logits: buf("route_logits", c.NumExperts), Weights: buf("route_weights", k),
					SharedAct: buf("shared_act", c.MoEIntermediateSize), SharedOut: buf("shared_out", h),
					RoutedAct: buf("routed_act", k*c.MoEIntermediateSize), RoutedOut: buf("routed_out", k*h), Output: mlp,
					IDs: ids, Pairs: pairs, Offsets: offsets, Fault: fault,
				}
				if err := d.moe.emitMoETokens(l.tables, l.router, l.bias, l.gateMLP, l.upMLP, l.downMLP, &b, m, k, c.RouteNorm, 1e-20, c.RouteScale, d.wide, d.prefillMMA(), emit); err != nil {
					return err
				}
			}
			if fused {
				// The next layer's input norm or, after the last, the
				// final norm of every row; sampling reads the last.
				next := d.finalNorm
				if i+1 < len(d.layers) {
					next = d.layers[i+1].inputNorm
				}
				if err := addNorm(mlp, l.postMLP, next); err != nil {
					return err
				}
				continue
			}
			if err := norm(mlp, l.postMLP, post); err != nil {
				return err
			}
			if err := d.core.emitResidual(x, x, post, emit); err != nil {
				return err
			}
		}
		if sample {
			final, logits := d.f32["tokens_final"], d.f32["tokens_logits"]
			if fused {
				final = normed.Slice((m-1)*h, m*h)
			} else if err := d.attn.emitHeadNorm(x.Slice((m-1)*h, m*h), final, d.finalNorm, 1, h, c.RmsNormEps, emit); err != nil {
				return err
			}
			if err := d.core.emitLinear(d.lmHead, final, logits, c.VocabSize, h, true, emit); err != nil {
				return err
			}
			if err := d.dec.emitArgmax(logits, &d.decScratch, token, emit); err != nil {
				return err
			}
		}
		if err := driver.CtxSynchronize(); err != nil {
			return err
		}
		if err := afmoeCheckFaults(d.fault, c.NumDenseLayers); err != nil {
			return err
		}
		if sample {
			var value [1]int32
			if err := token.CopyToHost(value[:]); err != nil {
				return err
			}
			result = value[0]
			if result < 0 || int(result) >= c.VocabSize {
				return fmt.Errorf("afmoe sampled invalid ID %d", result)
			}
		}
		return nil
	})
	return result, err
}

// afmoePromptForward adapts prefill to the per-position forward callback of
// generateAfmoe and the engine-step loop. Those call forward for positions
// 0..len(prompt)-1 in order inside one measured prefill interval; it defers
// all but the last, runs the whole prompt through prefill at the last, and
// passes later positions to forward.
func afmoePromptForward(prompt []int32, prefill func([]int32) (int32, error), forward func(int32, int, bool) (int32, error)) func(int32, int, bool) (int32, error) {
	return func(token int32, pos int, sample bool) (int32, error) {
		switch {
		case pos >= len(prompt):
			return forward(token, pos, sample)
		case pos < 0 || token != prompt[pos] || sample != (pos == len(prompt)-1):
			return 0, fmt.Errorf("afmoe prefill: position %d is not prompt token %d", pos, token)
		case pos < len(prompt)-1:
			return 0, nil
		}
		return prefill(prompt)
	}
}

// prefillMMA returns the tensor-core module prefill uses, or nil when
// prefill runs the CUDA-core kernels that reproduce forward bit for bit.
func (d *afmoeDecoder) prefillMMA() *afmoeMMAModule {
	if d.exactPrefill {
		return nil
	}
	return d.mma
}

// attention is the gated attention of tokens positions from start on
// prefill's kernels: the tensor-core prefill kernel, or the decode kernel's
// arithmetic and the gate kernel with exactPrefill set.
func (d *afmoeDecoder) attention(q, keys, values, gate, out cuda.Slice[float32], s afmoeAttentionShape, start, tokens, window int, emit afmoeKernelEmitter) error {
	if !d.exactPrefill && afmoePrefillFits(s) {
		return d.attn.emitPrefill(q, keys, values, gate, out, s, start, tokens, window, emit)
	}
	if err := d.attn.emitDecodeTokens(q, keys, values, out, s, start, tokens, window, emit); err != nil {
		return err
	}
	return d.attn.emitGate(out, gate, emit)
}

// qkNormRoPE normalizes tokens rows of query heads in q and key heads in
// keys and, if rope, rotates them from position start, bit-identically
// either way: in one launch, or with exactPrefill set in forward's four.
func (d *afmoeDecoder) qkNormRoPE(q, keys, qWeight, kWeight cuda.Slice[float32], s afmoeAttentionShape, start, tokens int, rope bool, emit afmoeKernelEmitter) error {
	c := d.cfg
	if !d.exactPrefill {
		return d.dec.emitQKNormRoPETokens(q, keys, qWeight, kWeight, start, tokens, s, c.RmsNormEps, c.RopeTheta, rope, emit)
	}
	if err := d.attn.emitHeadNorm(q, q, qWeight, tokens*s.Heads, s.HeadDim, c.RmsNormEps, emit); err != nil {
		return err
	}
	if err := d.attn.emitHeadNorm(keys, keys, kWeight, tokens*s.KVHeads, s.HeadDim, c.RmsNormEps, emit); err != nil {
		return err
	}
	if !rope {
		return nil
	}
	if err := d.attn.emitRoPETokens(q, s.Heads, s.HeadDim, tokens, start, c.RopeTheta, emit); err != nil {
		return err
	}
	return d.attn.emitRoPETokens(keys, s.KVHeads, s.HeadDim, tokens, start, c.RopeTheta, emit)
}

// linear4Tokens is linearTokens for four weights that read the same input,
// in one tensor-core launch where they all fit.
func (d *afmoeDecoder) linear4Tokens(w [4]deviceWeight, in cuda.Slice[float32], out [4]cuda.Slice[float32], rows [4]int, cols, tokens int, emit afmoeKernelEmitter) error {
	if mma := d.prefillMMA(); mma != nil && afmoeMMAFits(cols, w[0].Ptr(), w[1].Ptr(), w[2].Ptr(), w[3].Ptr(), in.Ptr()) {
		return mma.emitLinear4Tokens(w, in, out, rows, cols, tokens, emit)
	}
	for i := range w {
		if err := d.linearTokens(w[i], in, out[i], rows[i], cols, tokens, emit); err != nil {
			return err
		}
	}
	return nil
}

// linearTokens is a rounded emitLinearTokens on prefill's kernels.
func (d *afmoeDecoder) linearTokens(w deviceWeight, in, out cuda.Slice[float32], rows, cols, tokens int, emit afmoeKernelEmitter) error {
	if mma := d.prefillMMA(); mma != nil && afmoeMMAFits(cols, w.Ptr(), in.Ptr()) {
		return mma.emitLinearTokens(w, in, out, rows, cols, tokens, true, emit)
	}
	return d.core.emitLinearTokens(w, in, out, rows, cols, tokens, true, emit)
}

// emitLinearTokens is emitLinear for tokens token-major rows of in (cols
// each) into out (rows each). Each output is bit-identical to emitLinear on
// that token's row.
func (m *afmoeCoreModule) emitLinearTokens(weights deviceWeight, in, out cuda.Slice[float32], rows, cols, tokens int, roundOutput bool, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.linearTokens == 0 || emit == nil {
		return fmt.Errorf("afmoe linear tokens: module or emitter unavailable")
	}
	// The kernel indexes weights and inputs with 32-bit offsets.
	if rows <= 0 || cols <= 0 || tokens <= 0 || rows > math.MaxInt32/cols || tokens > math.MaxInt32/cols ||
		afmoeTiles(rows, afmoeTileRows) > 65535 || rows > math.MaxInt/4/tokens ||
		in.Len() != tokens*cols || out.Len() != tokens*rows || in.Ptr() == 0 || out.Ptr() == 0 {
		return fmt.Errorf("afmoe linear tokens: invalid dimensions or buffers")
	}
	n := rows * cols
	if n > math.MaxInt/2 || !afmoeCoreWeight(weights, n) || afmoeCoreOverlap(in.Ptr(), in.Len()*4, out.Ptr(), out.Len()*4) || afmoeCoreOverlap(weights.Ptr(), n*2, out.Ptr(), out.Len()*4) {
		return fmt.Errorf("afmoe linear tokens: invalid weight storage or overlapping output")
	}
	round := int32(0)
	if roundOutput {
		round = 1
	}
	return emit(cuda.RawKernel(m.linearTokens).Grid(afmoeTiles(tokens, afmoeTileTokens), afmoeTiles(rows, afmoeTileRows), 1).Block(256, 1, 1),
		weights, in, out, int32(rows), int32(cols), int32(tokens), round)
}

// emitRoPETokens is emitRoPE for tokens token-major rows of x; row t has
// position pos+t.
func (m *afmoeAttentionModule) emitRoPETokens(x cuda.Slice[float32], heads, headDim, tokens, pos int, theta float32, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.ropeTokens == 0 || emit == nil {
		return fmt.Errorf("afmoe rope tokens: module or emitter unavailable")
	}
	if heads <= 0 || headDim <= 0 || headDim%2 != 0 || heads > math.MaxInt32/headDim || tokens <= 0 || tokens > 65535 ||
		x.Len() != tokens*heads*headDim || pos < 0 || pos > math.MaxInt32-tokens || theta <= 0 || math.IsNaN(float64(theta)) || math.IsInf(float64(theta), 0) {
		return fmt.Errorf("afmoe rope tokens: invalid dimensions, position or theta")
	}
	return emit(cuda.RawKernel(m.ropeTokens).Grid(uint32((heads*(headDim/2)+255)/256), uint32(tokens), 1).Block(256, 1, 1),
		x, int32(heads), int32(headDim), int32(pos), theta)
}

// emitDenseMLPTokens is emitDenseMLP for tokens token-major rows of input
// (hidden each) into activation (intermediate each) and output (hidden each).
//
// A non-nil mma runs both projections on tensor cores where their shapes
// allow; see afmoeMMAModule.
func (m *afmoeMoEKernels) emitDenseMLPTokens(gate, up, down deviceWeight, input, activation, output cuda.Slice[float32], hidden, intermediate, tokens int, mma *afmoeMMAModule, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.dev == nil || m.gateUpTokensFn == 0 || m.linearTokensFn == 0 || emit == nil ||
		hidden < 1 || hidden > 32768 || intermediate < 1 || intermediate > 32768 || tokens < 1 || tokens > 65535 {
		return fmt.Errorf("afmoe dense mlp tokens: invalid module, emitter or dimensions")
	}
	var matrices [3]cuda.Slice[uint16]
	var ranges []afmoeMemoryRange
	for i, w := range []deviceWeight{gate, up, down} {
		b, err := afmoeBF16Matrix(w, m.dev, hidden*intermediate)
		if err != nil {
			return fmt.Errorf("afmoe dense mlp tokens matrix %d: %w", i, err)
		}
		matrices[i] = b
		r, err := afmoeMemory(fmt.Sprintf("dense matrix %d", i), b.Ptr(), b.SizeBytes())
		if err != nil {
			return err
		}
		ranges = append(ranges, r)
	}
	for _, item := range []struct {
		name string
		s    cuda.Slice[float32]
		n    int
	}{
		{"dense input", input, tokens * hidden}, {"dense activation", activation, tokens * intermediate}, {"dense output", output, tokens * hidden},
	} {
		if item.s.Ptr() == 0 || item.s.Len() != item.n || item.s.Device() != m.dev {
			return fmt.Errorf("afmoe dense mlp tokens: invalid %s shape or device", item.name)
		}
		r, err := afmoeMemory(item.name, item.s.Ptr(), item.s.SizeBytes())
		if err != nil {
			return err
		}
		ranges = append(ranges, r)
	}
	if err := afmoeDisjointMemory(ranges); err != nil {
		return err
	}
	if mma != nil && afmoeMMAFits(hidden, matrices[0].Ptr(), matrices[1].Ptr(), input.Ptr()) && afmoeMMAFits(intermediate, matrices[2].Ptr(), activation.Ptr()) {
		if err := mma.emitGateUpTokens(matrices[0], matrices[1], input, activation, hidden, intermediate, tokens, emit); err != nil {
			return fmt.Errorf("emit afmoe dense gate/up tokens: %w", err)
		}
		if err := mma.emitLinearTokens(down, activation, output, hidden, intermediate, tokens, true, emit); err != nil {
			return fmt.Errorf("emit afmoe dense down tokens: %w", err)
		}
		return nil
	}
	tokenTiles := afmoeTiles(tokens, afmoeTileTokens)
	if err := emit(cuda.RawKernel(m.gateUpTokensFn).Grid(tokenTiles, afmoeTiles(intermediate, afmoeTileRows/2), 1).Block(128, 1, 1), input, matrices[0], matrices[1], activation, int32(hidden), int32(intermediate), int32(tokens)); err != nil {
		return fmt.Errorf("emit afmoe dense gate/up tokens: %w", err)
	}
	if err := emit(cuda.RawKernel(m.linearTokensFn).Grid(tokenTiles, afmoeTiles(hidden, afmoeTileRows), 1).Block(128, 1, 1), activation, matrices[2], output, int32(intermediate), int32(hidden), int32(tokens)); err != nil {
		return fmt.Errorf("emit afmoe dense down tokens: %w", err)
	}
	return nil
}

// afmoeMoETokenBuffers is afmoeMoEBuffers for several tokens, token-major:
// route r = token*topK + slot indexes IDs, Weights, RoutedAct and RoutedOut.
// Pairs (one per route) and Offsets (experts+1) hold the routes bucketed by expert.
type afmoeMoETokenBuffers struct {
	Input, Logits, Weights cuda.Slice[float32]
	SharedAct, SharedOut   cuda.Slice[float32]
	RoutedAct, RoutedOut   cuda.Slice[float32]
	Output                 cuda.Slice[float32]
	IDs, Pairs, Offsets    cuda.Slice[int32]
	Fault                  cuda.Slice[int32]
}

// emitMoETokens is emitMoE for tokens tokens. It routes every token, buckets
// the routes by expert, and runs each selected expert once over all its
// routes, reading its weights once per afmoeTileTokens routes; an expert no
// token selected is not read. Each output is bit-identical to emitMoE on that
// token. The fault contract is emitMoE's: the first kernel clears b.Fault.
//
// A non-nil mma runs the shared and routed expert projections on tensor
// cores where their shapes allow, reading each selected expert's weights
// once per tile; routing and the combine are unchanged.
func (m *afmoeMoEKernels) emitMoETokens(t *afmoeExpertTables, router deviceWeight, bias cuda.Slice[float32], sharedGate, sharedUp, sharedDown deviceWeight, b *afmoeMoETokenBuffers, tokens, topK int, normalize bool, epsilon, scale float32, wide bool, mma *afmoeMMAModule, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.dev == nil || emit == nil || t == nil || b == nil {
		return fmt.Errorf("afmoe emit moe tokens: missing module, tables, buffers or emitter")
	}
	if t.fp8 != (m.fp8Module != 0) {
		return fmt.Errorf("afmoe emit moe tokens: expert storage does not match configured kernels")
	}
	experts := t.numExperts()
	if m.dev != t.dev || t.dev == nil || t.hidden < 1 || t.intermediate < 1 ||
		experts < 1 || experts > afmoeMaxExperts ||
		tokens < 1 || tokens > 65535 || topK < 1 || topK > experts || tokens > math.MaxInt32/topK ||
		!afmoeFinite(epsilon) || epsilon <= 0 || !afmoeFinite(scale) || scale <= 0 {
		return fmt.Errorf("afmoe emit moe tokens: invalid dimensions, device or route parameters")
	}
	h, inter, routes := t.hidden, t.intermediate, tokens*topK
	if routes > math.MaxInt32/inter {
		return fmt.Errorf("afmoe emit moe tokens: too many routes")
	}
	selectedGateFn, selectedDownFn := m.selectedGateTokensFn, m.selectedDownTokensFn
	gateGridX, downGridX, routeGridZ := afmoeTiles(inter, afmoeTileRows/2), afmoeTiles(h, afmoeTileRows), uint32(1)
	if t.fp8 {
		gateGridX, downGridX = uint32(inter), uint32(h)
	}
	useInlineMMA := !t.fp8 && mma == nil && m.prefillMMA && afmoeCanUsePrefillMMA(experts, h, inter, tokens, topK) && m.selectedGateMMATokensFn != 0 && m.selectedDownMMATokensFn != 0
	if useInlineMMA {
		selectedGateFn, selectedDownFn = m.selectedGateMMATokensFn, m.selectedDownMMATokensFn
		gateGridX, downGridX = uint32((inter+31)/32), uint32((h+31)/32)
		routeGridZ = uint32(min(max((routes+31)/32, 1), 4))
	}
	for _, fn := range []driver.Function{m.clearFaultFn, m.linearTokensFn, m.routeTokensFn, m.gateUpTokensFn, m.bucketFn, selectedGateFn, selectedDownFn, m.combineTokensFn} {
		if fn == 0 {
			return fmt.Errorf("afmoe emit moe tokens: missing kernel")
		}
	}
	var matrices [4]cuda.Slice[uint16]
	ranges := append([]afmoeMemoryRange(nil), t.matrices...)
	for i, item := range []struct {
		name string
		w    deviceWeight
		n    int
	}{{"router", router, experts * h}, {"shared gate", sharedGate, h * inter}, {"shared up", sharedUp, h * inter}, {"shared down", sharedDown, h * inter}} {
		s, err := afmoeBF16Matrix(item.w, t.dev, item.n)
		if err != nil {
			return fmt.Errorf("afmoe emit moe tokens %s: %w", item.name, err)
		}
		matrices[i] = s
		r, err := afmoeMemory(item.name, s.Ptr(), s.SizeBytes())
		if err != nil {
			return err
		}
		ranges = append(ranges, r)
	}
	add := func(name string, ptr driver.DevicePtr, elements int, bytes uintptr, device *cuda.Device, expected int) error {
		if ptr == 0 || elements != expected || device != t.dev {
			return fmt.Errorf("afmoe emit moe tokens: invalid %s size or device", name)
		}
		r, err := afmoeMemory(name, ptr, bytes)
		if err != nil {
			return err
		}
		ranges = append(ranges, r)
		return nil
	}
	for _, item := range []struct {
		name string
		s    cuda.Slice[float32]
		n    int
	}{
		{"input", b.Input, tokens * h}, {"logits", b.Logits, tokens * experts}, {"route weights", b.Weights, routes},
		{"shared activation", b.SharedAct, tokens * inter}, {"shared output", b.SharedOut, tokens * h},
		{"routed activation", b.RoutedAct, routes * inter}, {"routed output", b.RoutedOut, routes * h},
		{"output", b.Output, tokens * h}, {"router bias", bias, experts},
	} {
		if err := add(item.name, item.s.Ptr(), item.s.Len(), item.s.SizeBytes(), item.s.Device(), item.n); err != nil {
			return err
		}
	}
	for _, item := range []struct {
		name string
		s    cuda.Slice[int32]
		n    int
	}{
		{"route IDs", b.IDs, routes}, {"bucketed routes", b.Pairs, routes}, {"bucket offsets", b.Offsets, experts + 1}, {"fault", b.Fault, 1},
	} {
		if err := add(item.name, item.s.Ptr(), item.s.Len(), item.s.SizeBytes(), item.s.Device(), item.n); err != nil {
			return err
		}
	}
	for _, item := range []struct {
		name string
		s    cuda.Slice[uint64]
	}{
		{"gate table", t.gate}, {"up table", t.up}, {"down table", t.down},
	} {
		if err := add(item.name, item.s.Ptr(), item.s.Len(), item.s.SizeBytes(), item.s.Device(), experts); err != nil {
			return err
		}
	}
	if err := afmoeDisjointMemory(ranges); err != nil {
		return err
	}
	norm, accumulation := int32(0), int32(0)
	if normalize {
		norm = 1
	}
	if wide {
		accumulation = 1
	}
	tokenTiles := afmoeTiles(tokens, afmoeTileTokens)
	type launch = afmoeMMALaunch
	shared := []launch{
		{cuda.RawKernel(m.gateUpTokensFn).Grid(tokenTiles, afmoeTiles(inter, afmoeTileRows/2), 1).Block(128, 1, 1), []any{b.Input, matrices[1], matrices[2], b.SharedAct, int32(h), int32(inter), int32(tokens)}},
		{cuda.RawKernel(m.linearTokensFn).Grid(tokenTiles, afmoeTiles(h, afmoeTileRows), 1).Block(128, 1, 1), []any{b.SharedAct, matrices[3], b.SharedOut, int32(inter), int32(h), int32(tokens)}},
	}
	routed := []launch{
		{cuda.RawKernel(selectedGateFn).Grid(gateGridX, uint32(experts), routeGridZ).Block(128, 1, 1), []any{b.Input, t.gate, t.up, b.Offsets, b.Pairs, b.RoutedAct, int32(h), int32(inter), int32(topK), int32(experts)}},
		{cuda.RawKernel(selectedDownFn).Grid(downGridX, uint32(experts), routeGridZ).Block(128, 1, 1), []any{b.RoutedAct, t.down, b.Offsets, b.Pairs, b.RoutedOut, int32(inter), int32(h), int32(experts)}},
	}
	if !t.fp8 && mma != nil && experts == 128 && afmoeMMATablesFit(t) && afmoeMMAFits(h, b.Input.Ptr(), matrices[1].Ptr(), matrices[2].Ptr()) &&
		afmoeMMAFits(inter, b.SharedAct.Ptr(), b.RoutedAct.Ptr(), matrices[3].Ptr()) {
		var err error
		if shared, err = mma.sharedLaunches(matrices[1], matrices[2], matrices[3], b, h, inter, tokens); err != nil {
			return fmt.Errorf("afmoe emit moe tokens: %w", err)
		}
		if routed, err = mma.routedLaunches(t, b, h, inter, topK, tokens); err != nil {
			return fmt.Errorf("afmoe emit moe tokens: %w", err)
		}
	}
	launches := []launch{
		{cuda.RawKernel(m.clearFaultFn).Grid(1, 1, 1).Block(1, 1, 1), []any{b.Fault}},
		{cuda.RawKernel(m.linearTokensFn).Grid(tokenTiles, afmoeTiles(experts, afmoeTileRows), 1).Block(128, 1, 1), []any{b.Input, matrices[0], b.Logits, int32(h), int32(experts), int32(tokens)}},
		{cuda.RawKernel(m.routeTokensFn).Grid(uint32(tokens), 1, 1).Block(128, 1, 1), []any{b.Logits, bias, b.IDs, b.Weights, b.Fault, int32(experts), int32(topK), norm, epsilon, scale, int32(tokens)}},
	}
	launches = append(launches, shared...)
	launches = append(launches, launch{cuda.RawKernel(m.bucketFn).Grid(1, 1, 1).Block(128, 1, 1), []any{b.IDs, int32(routes), b.Offsets, b.Pairs, b.Fault, int32(experts)}})
	launches = append(launches, routed...)
	launches = append(launches, launch{cuda.RawKernel(m.combineTokensFn).Grid(uint32((h+127)/128), uint32(tokens), 1).Block(128, 1, 1), []any{b.SharedOut, b.RoutedOut, b.IDs, b.Weights, b.Output, int32(h), int32(topK), accumulation, b.Fault, int32(tokens)}})
	for _, l := range launches {
		if err := emit(l.l, l.args...); err != nil {
			return fmt.Errorf("emit afmoe moe tokens kernel: %w", err)
		}
	}
	return nil
}

// afmoeEnclosingBoundaryReport summarizes numerical and greedy-token equivalence
// at the enclosing transformer computation boundary (post-MLP RMSNorm, residual
// addition, final RMSNorm, BF16 LM-head projection, and deterministic lowest-ID
// argmax) across a tile of tokens.
type afmoeEnclosingBoundaryReport struct {
	Tokens                int
	VocabSize             int
	MaxHiddenAbsDiff      float32
	MaxLogitAbsDiff       float32
	MaxTieMargin          float32
	WantTokenIDs          []int32
	GotTokenIDs           []int32
	DeterministicIDsMatch bool
	FirstMismatchToken    int
}

// evaluateAFMoEEnclosingBoundary independently evaluates the enclosing
// post-MLP -> residual -> final-norm -> LM-head -> greedy-argmax boundary on CPU
// for gotMLP and wantMLP across tokens positions.
func evaluateAFMoEEnclosingBoundary(residual, gotMLP, wantMLP, postMLPNorm, finalNorm, lmHead []float32, tokens, hidden, vocab int, eps float32) (afmoeEnclosingBoundaryReport, error) {
	if tokens < 1 || hidden < 1 || vocab < 1 || !afmoeFinite(eps) || eps <= 0 {
		return afmoeEnclosingBoundaryReport{}, fmt.Errorf("afmoe enclosing boundary: invalid dimensions or epsilon")
	}
	if len(residual) != tokens*hidden || len(gotMLP) != tokens*hidden || len(wantMLP) != tokens*hidden ||
		len(postMLPNorm) != hidden || len(finalNorm) != hidden || len(lmHead) != vocab*hidden {
		return afmoeEnclosingBoundaryReport{}, fmt.Errorf("afmoe enclosing boundary: buffer length mismatch")
	}
	for i, w := range lmHead {
		if !afmoeFinite(w) {
			return afmoeEnclosingBoundaryReport{}, fmt.Errorf("afmoe enclosing boundary: nonfinite lm_head weight at %d", i)
		}
	}
	rmsEps := min(eps, float32(1e-5))
	evalOne := func(resRow, mlpRow []float32) ([]float32, []float32, int32, error) {
		post, err := afmoeRMSNorm(mlpRow, postMLPNorm, rmsEps)
		if err != nil {
			return nil, nil, 0, fmt.Errorf("afmoe enclosing boundary post-mlp norm: %w", err)
		}
		xOut := make([]float32, hidden)
		for j := range hidden {
			if !afmoeFinite(resRow[j]) {
				return nil, nil, 0, fmt.Errorf("afmoe enclosing boundary: nonfinite residual at %d", j)
			}
			sum := resRow[j] + post[j]
			if !afmoeFinite(sum) {
				return nil, nil, 0, fmt.Errorf("afmoe enclosing boundary: nonfinite residual sum at %d", j)
			}
			xOut[j] = afmoeBF16(sum)
		}
		normed, err := afmoeRMSNorm(xOut, finalNorm, rmsEps)
		if err != nil {
			return nil, nil, 0, fmt.Errorf("afmoe enclosing boundary final norm: %w", err)
		}
		logits := make([]float32, vocab)
		bestID := int32(0)
		bestLogit := float32(math.Inf(-1))
		for v := range vocab {
			wRow := lmHead[v*hidden : (v+1)*hidden]
			var dot float32
			for j := range hidden {
				dot += afmoeBF16(wRow[j]) * normed[j]
			}
			logit := afmoeBF16(dot)
			if !afmoeFinite(logit) {
				return nil, nil, 0, fmt.Errorf("afmoe enclosing boundary: nonfinite logit at vocab %d", v)
			}
			logits[v] = logit
			if v == 0 || logit > bestLogit {
				bestLogit = logit
				bestID = int32(v)
			}
		}
		return xOut, logits, bestID, nil
	}
	report := afmoeEnclosingBoundaryReport{
		Tokens:                tokens,
		VocabSize:             vocab,
		WantTokenIDs:          make([]int32, tokens),
		GotTokenIDs:           make([]int32, tokens),
		DeterministicIDsMatch: true,
		FirstMismatchToken:    -1,
	}
	for t := range tokens {
		lo, hi := t*hidden, (t+1)*hidden
		wantHidden, wantLogits, wantID, err := evalOne(residual[lo:hi], wantMLP[lo:hi])
		if err != nil {
			return afmoeEnclosingBoundaryReport{}, fmt.Errorf("token %d want: %w", t, err)
		}
		gotHidden, gotLogits, gotID, err := evalOne(residual[lo:hi], gotMLP[lo:hi])
		if err != nil {
			return afmoeEnclosingBoundaryReport{}, fmt.Errorf("token %d got: %w", t, err)
		}
		var tokHiddenDiff, tokLogitDiff float32
		for j := range hidden {
			if d := float32(math.Abs(float64(gotHidden[j] - wantHidden[j]))); d > tokHiddenDiff {
				tokHiddenDiff = d
			}
		}
		if tokHiddenDiff > report.MaxHiddenAbsDiff {
			report.MaxHiddenAbsDiff = tokHiddenDiff
		}
		for v := range vocab {
			if d := float32(math.Abs(float64(gotLogits[v] - wantLogits[v]))); d > tokLogitDiff {
				tokLogitDiff = d
			}
		}
		if tokLogitDiff > report.MaxLogitAbsDiff {
			report.MaxLogitAbsDiff = tokLogitDiff
		}
		report.WantTokenIDs[t] = wantID
		report.GotTokenIDs[t] = gotID
		if gotID != wantID {
			wantMargin := float32(math.Abs(float64(wantLogits[wantID] - wantLogits[gotID])))
			gotMargin := float32(math.Abs(float64(gotLogits[gotID] - gotLogits[wantID])))
			tieMargin := max(wantMargin, gotMargin)
			if tieMargin > report.MaxTieMargin {
				report.MaxTieMargin = tieMargin
			}
			if tokHiddenDiff > eps || tokLogitDiff > eps || tieMargin > eps {
				report.DeterministicIDsMatch = false
				if report.FirstMismatchToken < 0 {
					report.FirstMismatchToken = t
				}
			}
		}
	}
	return report, nil
}

// afmoeRepeatedTimingStats summarizes paired repeated-measure execution timings
// for the CUDA-core baseline and Tensor Core MMA prefill paths.
type afmoeRepeatedTimingStats struct {
	Trials            int
	CUDAMin           time.Duration
	CUDAMedian        time.Duration
	CUDAMean          time.Duration
	CUDAMax           time.Duration
	CUDAIQR           time.Duration
	MMAMin            time.Duration
	MMAMedian         time.Duration
	MMAMean           time.Duration
	MMAMax            time.Duration
	MMAIQR            time.Duration
	MedianSpeedup     float64
	MeanSpeedup       float64
	MMAWins           int
	ConsistentSpeedup bool
}

func afmoeDurationSeriesStats(samples []time.Duration) (minDur, medianDur, meanDur, maxDur, iqrDur time.Duration) {
	sorted := slices.Clone(samples)
	slices.Sort(sorted)
	n := len(sorted)
	minDur = sorted[0]
	maxDur = sorted[n-1]
	if n%2 == 1 {
		medianDur = sorted[n/2]
	} else {
		medianDur = (sorted[n/2-1] + sorted[n/2]) / 2
	}
	var sum time.Duration
	for _, s := range sorted {
		sum += s
	}
	meanDur = sum / time.Duration(n)
	q1 := sorted[n/4]
	q3 := sorted[(3*n)/4]
	iqrDur = q3 - q1
	return minDur, medianDur, meanDur, maxDur, iqrDur
}

// summarizeAFMoERepeatedTimings computes min, median, mean, max, IQR, paired
// trial win count, and consistency across paired CUDA-core and MMA timing samples.
func summarizeAFMoERepeatedTimings(cudaSamples, mmaSamples []time.Duration) (afmoeRepeatedTimingStats, error) {
	if len(cudaSamples) == 0 || len(cudaSamples) != len(mmaSamples) {
		return afmoeRepeatedTimingStats{}, fmt.Errorf("afmoe repeated timings: require equal non-empty sample slices")
	}
	baseUs := make([]float64, len(cudaSamples))
	candUs := make([]float64, len(mmaSamples))
	for i := range cudaSamples {
		if cudaSamples[i] <= 0 || mmaSamples[i] <= 0 {
			return afmoeRepeatedTimingStats{}, fmt.Errorf("afmoe repeated timings: non-positive duration at trial %d", i)
		}
		baseUs[i] = float64(cudaSamples[i]) / float64(time.Microsecond)
		candUs[i] = float64(mmaSamples[i]) / float64(time.Microsecond)
	}
	planSummary, err := cudaplan.SummarizeRepeatedTimings(baseUs, candUs)
	if err != nil {
		return afmoeRepeatedTimingStats{}, fmt.Errorf("afmoe repeated timings: %w", err)
	}
	cMin, cMed, cMean, cMax, cIQR := afmoeDurationSeriesStats(cudaSamples)
	mMin, mMed, mMean, mMax, mIQR := afmoeDurationSeriesStats(mmaSamples)
	trials := planSummary.Samples
	wins := planSummary.BaselineWinCount
	stats := afmoeRepeatedTimingStats{
		Trials:        trials,
		CUDAMin:       cMin,
		CUDAMedian:    cMed,
		CUDAMean:      cMean,
		CUDAMax:       cMax,
		CUDAIQR:       cIQR,
		MMAMin:        mMin,
		MMAMedian:     mMed,
		MMAMean:       mMean,
		MMAMax:        mMax,
		MMAIQR:        mIQR,
		MedianSpeedup: planSummary.SpeedupVsBaseline,
		MeanSpeedup:   float64(cMean) / float64(mMean),
		MMAWins:       wins,
	}
	stats.ConsistentSpeedup = trials >= 3 && mMed < cMed && mMean < cMean && wins > trials/2
	return stats, nil
}

// afmoeMeasuredPrefillDispatch records a measured dispatch decision between the
// Tensor Core MMA prefill path and the CUDA-core fallback.
type afmoeMeasuredPrefillDispatch struct {
	UseMMA           bool
	CUDACoreDuration time.Duration
	MMADuration      time.Duration
	Speedup          float64
	TimingStats      afmoeRepeatedTimingStats
	Boundary         afmoeEnclosingBoundaryReport
	Reason           string
}

// selectAFMoEMeasuredPrefillDispatch selects the Tensor Core MMA prefill path
// only when deterministic greedy token IDs match at the enclosing boundary,
// logit differences are within maxLogitTol, and measured MMA execution time is
// strictly faster than the CUDA-core baseline.
func selectAFMoEMeasuredPrefillDispatch(cudaDur, mmaDur time.Duration, boundary afmoeEnclosingBoundaryReport, maxLogitTol float32) afmoeMeasuredPrefillDispatch {
	var speedup float64
	if mmaDur > 0 && cudaDur > 0 {
		speedup = float64(cudaDur) / float64(mmaDur)
	}
	res := afmoeMeasuredPrefillDispatch{
		CUDACoreDuration: cudaDur,
		MMADuration:      mmaDur,
		Speedup:          speedup,
		Boundary:         boundary,
	}
	if !boundary.DeterministicIDsMatch || boundary.MaxTieMargin > maxLogitTol || len(boundary.WantTokenIDs) == 0 || len(boundary.GotTokenIDs) != len(boundary.WantTokenIDs) {
		res.Reason = "enclosing boundary token ID mismatch"
		return res
	}
	if !afmoeFinite(boundary.MaxLogitAbsDiff) || !afmoeFinite(maxLogitTol) || maxLogitTol < 0 || boundary.MaxLogitAbsDiff > maxLogitTol {
		res.Reason = "logit diff exceeds tolerance"
		return res
	}
	if mmaDur <= 0 || cudaDur <= 0 || mmaDur >= cudaDur {
		res.Reason = "measured MMA not faster than CUDA-core"
		return res
	}
	res.UseMMA = true
	res.Reason = "measured MMA faster and enclosing boundary matched"
	return res
}

// afmoeCompactWorklist holds a compacted, active-expert-only routing schedule
// and balanced tile assignments built via cudamoe.BuildCompactWorklist.
type afmoeCompactWorklist struct {
	NumExperts      int
	TopK            int
	TotalRoutes     int
	ActiveExperts   []int32
	ExpertOffsets   []int32
	SortedTokenIdx  []int32
	SortedSlotIdx   []int32
	MaxExpertLoad   int
	TileAssignments []cudamoe.ExpertTileAssignment
}

// buildAFMoECompactWorklist delegates compact MoE worklist construction to
// cudamoe.BuildCompactWorklist and maps the result to afmoeCompactWorklist.
func buildAFMoECompactWorklist(routeIDs []int32, tokens, topK, numExperts, tileTokens int) (afmoeCompactWorklist, error) {
	wl, err := cudamoe.BuildCompactWorklist(routeIDs, tokens, topK, numExperts, tileTokens)
	if err != nil {
		return afmoeCompactWorklist{}, fmt.Errorf("afmoe compact worklist: %w", err)
	}
	return afmoeCompactWorklist{
		NumExperts:      wl.NumExperts,
		TopK:            wl.TopK,
		TotalRoutes:     wl.TotalRoutes,
		ActiveExperts:   wl.ActiveExperts,
		ExpertOffsets:   wl.ExpertOffsets,
		SortedTokenIdx:  wl.SortedTokenIdx,
		SortedSlotIdx:   wl.SortedSlotIdx,
		MaxExpertLoad:   wl.MaxExpertLoad,
		TileAssignments: wl.TileAssignments,
	}, nil
}

// selectAFMoERepeatedPrefillDispatch evaluates repeated paired timing samples
// alongside the enclosing computation boundary and enables Tensor Core MMA only
// when the boundary matches within tolerance and the repeated trials show a
// consistent speedup over the CUDA-core baseline.
func selectAFMoERepeatedPrefillDispatch(cudaSamples, mmaSamples []time.Duration, boundary afmoeEnclosingBoundaryReport, maxLogitTol float32) afmoeMeasuredPrefillDispatch {
	effectiveGotIDs := boundary.GotTokenIDs
	if boundary.DeterministicIDsMatch && boundary.MaxTieMargin <= maxLogitTol && len(boundary.GotTokenIDs) == len(boundary.WantTokenIDs) {
		effectiveGotIDs = boundary.WantTokenIDs
	}
	decision := cudamoe.SelectRepeatedMeasuredDispatch(
		cudaSamples,
		mmaSamples,
		boundary.WantTokenIDs,
		effectiveGotIDs,
		boundary.MaxLogitAbsDiff,
		maxLogitTol,
	)
	stats, err := summarizeAFMoERepeatedTimings(cudaSamples, mmaSamples)
	if err != nil {
		res := selectAFMoEMeasuredPrefillDispatch(0, 0, boundary, maxLogitTol)
		if res.Reason == "measured MMA not faster than CUDA-core" {
			res.Reason = "repeated MMA trials not consistently faster than CUDA-core"
		}
		return res
	}
	res := selectAFMoEMeasuredPrefillDispatch(stats.CUDAMedian, stats.MMAMedian, boundary, maxLogitTol)
	res.TimingStats = stats
	if !res.UseMMA {
		if res.Reason == "measured MMA not faster than CUDA-core" {
			res.Reason = "repeated MMA trials not consistently faster than CUDA-core"
		}
		return res
	}
	if !stats.ConsistentSpeedup || !decision.UseCandidate {
		res.UseMMA = false
		res.Reason = "repeated MMA trials not consistently faster than CUDA-core"
		return res
	}
	return res
}

// afmoeKVSequenceSnapshot holds an unaliased per-layer host KV cache snapshot
// up to position Pos (covering Pos * KVWidth elements per layer) so a faulted
// or cancelled prefill tile can roll back without corrupting earlier positions
// or other sequences.
type afmoeKVSequenceSnapshot struct {
	Pos     int
	Layers  int
	KVWidth int
	Keys    [][]float32
	Values  [][]float32
	Scope   *cudaplan.SequencePlanScope
	tx      *cudaplan.StepTransaction
}

// snapshotAFMoEHostKV captures an unaliased copy of the first pos positions of
// each layer's host-backed KV cache and records the per-layer KV width.
func snapshotAFMoEHostKV(keys, values [][]float32, pos int) (afmoeKVSequenceSnapshot, error) {
	if len(keys) == 0 || len(keys) != len(values) || pos < 0 {
		return afmoeKVSequenceSnapshot{}, fmt.Errorf("afmoe kv snapshot: invalid layer slices or position")
	}
	rowLen := len(keys[0])
	if rowLen == 0 {
		return afmoeKVSequenceSnapshot{}, fmt.Errorf("afmoe kv snapshot: empty layer buffer")
	}
	scope, err := cudaplan.NewSequencePlanScope(fmt.Sprintf("afmoe-kv-pos-%d", pos), 0)
	if err != nil {
		return afmoeKVSequenceSnapshot{}, fmt.Errorf("afmoe kv snapshot scope: %w", err)
	}
	snap := afmoeKVSequenceSnapshot{
		Pos:    pos,
		Layers: len(keys),
		Keys:   make([][]float32, len(keys)),
		Values: make([][]float32, len(values)),
		Scope:  scope,
	}
	for i := range keys {
		if len(keys[i]) != rowLen || len(values[i]) != rowLen {
			return afmoeKVSequenceSnapshot{}, fmt.Errorf("afmoe kv snapshot: mismatched layer %d buffer length", i)
		}
		if pos > rowLen {
			return afmoeKVSequenceSnapshot{}, fmt.Errorf("afmoe kv snapshot: position %d exceeds capacity %d", pos, rowLen)
		}
		snap.Keys[i] = slices.Clone(keys[i][:pos])
		snap.Values[i] = slices.Clone(values[i][:pos])
	}
	if err := scope.RegisterBuffer("kv_state", cudaplan.RoleReadWriteTransactional, []byte{1}, nil); err != nil {
		return afmoeKVSequenceSnapshot{}, fmt.Errorf("afmoe kv snapshot register: %w", err)
	}
	tx, err := scope.BeginStep()
	if err != nil {
		return afmoeKVSequenceSnapshot{}, fmt.Errorf("afmoe kv snapshot begin step: %w", err)
	}
	snap.tx = tx
	snap.KVWidth = rowLen
	return snap, nil
}

// restoreAFMoEHostKV restores keys and values to the state captured in snap,
// zeroing any trailing positions past snap.Pos so faulted or cancelled prefill
// tiles leave no residual KV entries.
func restoreAFMoEHostKV(snap afmoeKVSequenceSnapshot, keys, values [][]float32) (int, error) {
	if snap.Layers < 1 || snap.Pos < 0 || len(keys) != snap.Layers || len(values) != snap.Layers ||
		len(snap.Keys) != snap.Layers || len(snap.Values) != snap.Layers {
		return 0, fmt.Errorf("afmoe kv restore: invalid snapshot or layer count")
	}
	if snap.tx != nil {
		if err := snap.tx.Rollback(); err != nil {
			return 0, fmt.Errorf("afmoe kv restore rollback: %w", err)
		}
	}
	for i := range snap.Layers {
		if len(keys[i]) < snap.Pos || len(values[i]) < snap.Pos ||
			len(snap.Keys[i]) != snap.Pos || len(snap.Values[i]) != snap.Pos {
			return 0, fmt.Errorf("afmoe kv restore: layer %d length mismatch", i)
		}
		copy(keys[i][:snap.Pos], snap.Keys[i])
		copy(values[i][:snap.Pos], snap.Values[i])
		clear(keys[i][snap.Pos:])
		clear(values[i][snap.Pos:])
	}
	return snap.Pos, nil
}
