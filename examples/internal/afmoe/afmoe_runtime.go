package afmoe

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"os"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// afmoeDecoder borrows the original BF16 weights and owns its modules,
// pointer tables, scratch and captured decode CUDA graph. KV storage is
// float32 containing BF16-rounded values; prefill runs eagerly and decode
// replays a captured CUDA graph.
type afmoeDecoder struct {
	dev               *cuda.Device
	cfg               *afmoeConfig
	weights           *afmoeWeights
	core              *afmoeCoreModule
	attn              *afmoeAttentionModule
	moe               *afmoeMoEKernels
	decodeGraph       *graph.Graph
	decodeExec        *graph.Exec
	context           int
	wide              bool
	closed            bool
	embedding, lmHead deviceWeight
	finalNorm         cuda.Slice[float32]
	layers            []afmoeBoundLayer
	f32               map[string]cuda.Slice[float32]
	token             cuda.Slice[int32]
	routes            cuda.Slice[int32]
	fault             cuda.Slice[int32]
	// tile is the most prompt positions prefill runs at once. The f32
	// buffers prefixed "tokens_" and tokenInts hold its scratch.
	tile      int
	tokenInts cuda.Slice[int32]
	// mma holds prefill's tensor-core kernels. With exactPrefill set,
	// prefill runs the CUDA-core kernels instead, which reproduce forward
	// bit for bit.
	mma          *afmoeMMAModule
	exactPrefill bool

	// dec and decScratch hold the fused decode-step kernels and their
	// scratch. exactAttention selects the original single-block decode
	// attention kernel (LLAMA_AFMOE_DECODE_EXACT=1) over the split one,
	// whose sums run in a different order.
	dec            *afmoeDecodeModule
	decScratch     afmoeDecodeScratch
	exactAttention bool
}

type afmoeBoundLayer struct {
	q, k, v, gate, o                     deviceWeight
	inputNorm, postAttn, preMLP, postMLP cuda.Slice[float32]
	qNorm, kNorm                         cuda.Slice[float32]
	gateMLP, upMLP, downMLP              deviceWeight
	router                               deviceWeight
	bias                                 cuda.Slice[float32]
	tables                               *afmoeExpertTables
	keys, values                         cuda.Slice[float32]
}

func newAfmoeDecoder(dev *cuda.Device, cfg *afmoeConfig, weights *afmoeWeights, context int, wide bool) (res *afmoeDecoder, err error) {
	if dev == nil || cfg == nil || weights == nil || context < 1 || context > cfg.MaxSeqLen || context > 12032 {
		return nil, fmt.Errorf("afmoe decoder: invalid device, weights or context (baseline maximum 12032)")
	}
	if err := validateAfmoeDeviceWeights(dev, cfg, weights); err != nil {
		return nil, err
	}
	d := &afmoeDecoder{dev: dev, cfg: cfg, weights: weights, context: context, wide: wide,
		layers: make([]afmoeBoundLayer, cfg.NumHiddenLayers), f32: make(map[string]cuda.Slice[float32])}
	d.embedding = weights.Tensors["model.embed_tokens.weight"]
	d.lmHead = weights.Tensors["lm_head.weight"]
	d.finalNorm = weights.Tensors["model.norm.weight"].buf.(cuda.Slice[float32])
	defer func() {
		if err != nil {
			if cerr := d.Close(); cerr != nil {
				res = d
				err = errors.Join(err, cerr)
			}
		}
	}()
	if d.core, err = compileAfmoeCoreModule(dev); err != nil {
		return nil, err
	}
	if d.attn, err = compileAfmoeAttentionModule(dev); err != nil {
		return nil, err
	}
	if d.moe, err = compileAFMoEMoEKernels(dev); err != nil {
		return nil, err
	}
	if weights.fp8 {
		if err := d.moe.loadFP8Experts(dev); err != nil {
			return nil, err
		}
	}
	if d.mma, err = compileAFMoEMMAModule(dev); err != nil {
		return nil, err
	}
	if d.dec, err = compileAfmoeDecodeModule(dev); err != nil {
		return nil, err
	}
	d.exactAttention = os.Getenv("LLAMA_AFMOE_DECODE_EXACT") == "1"
	if d.decScratch, err = newAfmoeDecodeScratch(dev, d.attentionShape(), context); err != nil {
		return nil, fmt.Errorf("allocate afmoe decode scratch: %w", err)
	}
	h, q, kv := cfg.HiddenSize, cfg.NumAttentionHeads*cfg.HeadDim(), cfg.NumKeyValueHeads*cfg.HeadDim()
	scratch := map[string]int{
		"x": h, "norm": h, "q": q, "gate": q, "attention": q,
		"projected": h, "mlp": h, "post": h, "final": h, "logits": cfg.VocabSize,
		"dense_act": cfg.IntermediateSize, "route_logits": cfg.NumExperts, "route_weights": cfg.NumExpertsPerTok,
		"shared_act": cfg.MoEIntermediateSize, "shared_out": h,
		"routed_act": cfg.NumExpertsPerTok * cfg.MoEIntermediateSize, "routed_out": cfg.NumExpertsPerTok * h,
		"paged_k_new": afmoeMaxPagedBatch * kv, "paged_v_new": afmoeMaxPagedBatch * kv, "paged_logits": afmoeMaxPagedBatch * cfg.VocabSize,
	}
	d.tile = min(afmoePrefillTile, context)
	maps.Copy(scratch, afmoePrefillScratch(cfg, d.tile))
	for name, n := range scratch {
		if d.f32[name], err = cuda.Alloc[float32](dev, n); err != nil {
			return nil, fmt.Errorf("allocate afmoe %s: %w", name, err)
		}
	}
	// d.token holds [sampled_token, step_token, step_pos] so decode graph
	// nodes read token and position from device memory.
	if d.token, err = cuda.Alloc[int32](dev, 3); err != nil {
		return nil, err
	}
	if d.routes, err = cuda.Alloc[int32](dev, cfg.NumExpertsPerTok); err != nil {
		return nil, err
	}
	if d.tokenInts, err = cuda.Alloc[int32](dev, afmoePrefillInts(cfg, d.tile)); err != nil {
		return nil, err
	}
	// One fault word per MoE layer, so that no layer clears another's fault
	// before the end-of-token check.
	if d.fault, err = cuda.Alloc[int32](dev, cfg.NumHiddenLayers-cfg.NumDenseLayers); err != nil {
		return nil, err
	}
	vector := func(name string, n int) (cuda.Slice[float32], error) {
		w, ok := weights.Tensors[name]
		s, valid := w.buf.(cuda.Slice[float32])
		if !ok || !valid || s.Len() != n || s.Device() != dev {
			return cuda.Slice[float32]{}, fmt.Errorf("afmoe decoder: invalid vector %s", name)
		}
		return s, nil
	}
	matrix := func(name string, n int) (deviceWeight, error) {
		w, ok := weights.Tensors[name]
		if !ok {
			return deviceWeight{}, fmt.Errorf("afmoe decoder: missing matrix %s", name)
		}
		if _, err := afmoeBF16Matrix(w, dev, n); err != nil {
			return deviceWeight{}, fmt.Errorf("afmoe decoder: matrix %s: %w", name, err)
		}
		return w, nil
	}
	for i := range d.layers {
		l := &d.layers[i]
		pre := fmt.Sprintf("model.layers.%d.", i)
		for _, item := range []struct {
			name string
			n    int
			dst  *deviceWeight
		}{{"self_attn.q_proj.weight", q * h, &l.q}, {"self_attn.k_proj.weight", kv * h, &l.k}, {"self_attn.v_proj.weight", kv * h, &l.v}, {"self_attn.gate_proj.weight", q * h, &l.gate}, {"self_attn.o_proj.weight", h * q, &l.o}} {
			if *item.dst, err = matrix(pre+item.name, item.n); err != nil {
				return nil, err
			}
		}
		for _, item := range []struct {
			name string
			n    int
			dst  *cuda.Slice[float32]
		}{{"input_layernorm.weight", h, &l.inputNorm}, {"post_attention_layernorm.weight", h, &l.postAttn}, {"pre_mlp_layernorm.weight", h, &l.preMLP}, {"post_mlp_layernorm.weight", h, &l.postMLP}, {"self_attn.q_norm.weight", cfg.HeadDim(), &l.qNorm}, {"self_attn.k_norm.weight", cfg.HeadDim(), &l.kNorm}} {
			if *item.dst, err = vector(pre+item.name, item.n); err != nil {
				return nil, err
			}
		}
		prefix, inter := "mlp.", cfg.IntermediateSize
		if i >= cfg.NumDenseLayers {
			prefix, inter = "mlp.shared_experts.", cfg.MoEIntermediateSize
			if l.router, err = matrix(pre+"mlp.router.gate.weight", cfg.NumExperts*h); err != nil {
				return nil, err
			}
			if l.bias, err = vector(pre+"mlp.expert_bias", cfg.NumExperts); err != nil {
				return nil, err
			}
			gate, up, down := make([]deviceWeight, cfg.NumExperts), make([]deviceWeight, cfg.NumExperts), make([]deviceWeight, cfg.NumExperts)
			for expert := range cfg.NumExperts {
				ep := fmt.Sprintf("%smlp.experts.%d.", pre, expert)
				for _, item := range []struct {
					name string
					dst  *deviceWeight
				}{{"gate_proj.weight", &gate[expert]}, {"up_proj.weight", &up[expert]}, {"down_proj.weight", &down[expert]}} {
					*item.dst = weights.Tensors[ep+item.name]
				}
			}
			if l.tables, err = newAFMoEExpertTables(dev, gate, up, down, h, inter); err != nil {
				return nil, err
			}
		}
		for _, item := range []struct {
			name string
			n    int
			dst  *deviceWeight
		}{{"gate_proj.weight", inter * h, &l.gateMLP}, {"up_proj.weight", inter * h, &l.upMLP}, {"down_proj.weight", h * inter, &l.downMLP}} {
			if *item.dst, err = matrix(pre+prefix+item.name, item.n); err != nil {
				return nil, err
			}
		}
		if l.keys, err = cuda.Alloc[float32](dev, context*kv); err != nil {
			return nil, err
		}
		if l.values, err = cuda.Alloc[float32](dev, context*kv); err != nil {
			return nil, err
		}
	}
	if err = d.initDecodeGraph(); err != nil {
		return nil, err
	}
	return d, nil
}

func (d *afmoeDecoder) initDecodeGraph() error {
	g, err := graph.New(d.dev)
	d.decodeGraph = g
	if err != nil {
		return fmt.Errorf("afmoe decode graph: %w", err)
	}
	var prev []*graph.Node
	emit := func(l *cuda.Launcher, args ...any) error {
		node, err := g.AddLauncher(l, args, prev...)
		if err != nil {
			return err
		}
		prev = []*graph.Node{node}
		return nil
	}
	if err := d.emitDecodeStep(emit); err != nil {
		return fmt.Errorf("afmoe decode graph build: %w", err)
	}
	exec, err := g.Instantiate()
	d.decodeExec = exec
	if err != nil {
		return fmt.Errorf("afmoe decode graph instantiate: %w", err)
	}
	return nil
}

func (d *afmoeDecoder) attentionShape() afmoeAttentionShape {
	return afmoeAttentionShape{d.cfg.NumAttentionHeads, d.cfg.NumKeyValueHeads, d.cfg.HeadDim()}
}

// emitDecodeStep emits one decode step reading its token and position from
// d.token. Norms, residuals and projections are fused into launches that
// compute bit-identical values (see afmoe_decode.cu). Attention uses the
// split kernels unless d.exactAttention is set or the shape is unsupported.
func (d *afmoeDecoder) emitDecodeStep(emit afmoeKernelEmitter) error {
	if d == nil || d.closed || d.cfg == nil || d.core == nil || d.attn == nil || d.moe == nil || d.dec == nil || d.token.Len() < 3 || len(d.layers) == 0 {
		return fmt.Errorf("afmoe decode step: decoder unavailable")
	}
	c, x := d.cfg, d.f32["x"]
	h, q, kv := c.HiddenSize, c.NumAttentionHeads*c.HeadDim(), c.NumKeyValueHeads*c.HeadDim()
	shape := d.attentionShape()
	split := !d.exactAttention && afmoeSplitAttention(shape)
	outTok, stepTok, stepPos := d.token.Slice(0, 1), d.token.Slice(1, 2), d.token.Slice(2, 3)
	if err := d.dec.emitEmbedNormAt(d.embedding, x, d.f32["norm"], d.layers[0].inputNorm, stepTok, c.VocabSize, h, float32(math.Sqrt(float64(h))), c.RmsNormEps, emit); err != nil {
		return err
	}
	for i := range d.layers {
		l := &d.layers[i]
		if err := d.dec.emitQKVGAt(l.q, l.k, l.v, l.gate, d.f32["norm"], d.f32["q"], l.keys, l.values, d.f32["gate"], stepPos, d.context, q, kv, h, emit); err != nil {
			return err
		}
		window, sliding := 0, c.LayerTypes[i] == "sliding_attention"
		if sliding {
			window = c.SlidingWindow
		}
		if err := d.dec.emitQKNormRoPEAt(d.f32["q"], l.keys, l.qNorm, l.kNorm, stepPos, d.context, shape, c.RmsNormEps, c.RopeTheta, sliding, emit); err != nil {
			return err
		}
		if split {
			if err := d.dec.emitAttentionAt(d.f32["q"], l.keys, l.values, d.f32["attention"], d.f32["gate"], stepPos, d.context, shape, window, &d.decScratch, emit); err != nil {
				return err
			}
		} else {
			if err := d.attn.emitDecodeAt(d.f32["q"], l.keys, l.values, d.f32["attention"], stepPos, d.context, shape, window, emit); err != nil {
				return err
			}
			if err := d.attn.emitGate(d.f32["attention"], d.f32["gate"], emit); err != nil {
				return err
			}
		}
		if err := d.core.emitLinear(l.o, d.f32["attention"], d.f32["projected"], h, q, true, emit); err != nil {
			return err
		}
		if err := d.dec.emitAddNorm(d.f32["projected"], l.postAttn, x, l.preMLP, d.f32["norm"], c.RmsNormEps, emit); err != nil {
			return err
		}
		if i < c.NumDenseLayers {
			if err := d.moe.emitDenseMLP(l.gateMLP, l.upMLP, l.downMLP, d.f32["norm"], d.f32["dense_act"], d.f32["mlp"], h, c.IntermediateSize, emit); err != nil {
				return err
			}
		} else {
			fault := d.fault.Slice(i-c.NumDenseLayers, i-c.NumDenseLayers+1)
			b := afmoeMoEBuffers{Input: d.f32["norm"], Logits: d.f32["route_logits"], Weights: d.f32["route_weights"], SharedAct: d.f32["shared_act"], SharedOut: d.f32["shared_out"], RoutedAct: d.f32["routed_act"], RoutedOut: d.f32["routed_out"], Output: d.f32["mlp"], IDs: d.routes, Fault: fault}
			if err := d.moe.emitMoE(l.tables, l.router, l.bias, l.gateMLP, l.upMLP, l.downMLP, &b, c.NumExpertsPerTok, c.RouteNorm, 1e-20, c.RouteScale, d.wide, emit); err != nil {
				return err
			}
		}
		// The post-MLP norm and residual fuse with the next layer's input
		// norm or, after the last layer, the final norm.
		next, nextOut := d.finalNorm, d.f32["final"]
		if i+1 < len(d.layers) {
			next, nextOut = d.layers[i+1].inputNorm, d.f32["norm"]
		}
		if err := d.dec.emitAddNorm(d.f32["mlp"], l.postMLP, x, next, nextOut, c.RmsNormEps, emit); err != nil {
			return err
		}
	}
	if err := d.core.emitLinear(d.lmHead, d.f32["final"], d.f32["logits"], c.VocabSize, h, true, emit); err != nil {
		return err
	}
	return d.dec.emitArgmax(d.f32["logits"], &d.decScratch, outTok, emit)
}

func (d *afmoeDecoder) drain() error {
	return d.dev.WithContext(func() error { return driver.CtxSynchronize() })
}

func (d *afmoeDecoder) Close() error {
	if d == nil || d.closed || d.dev == nil {
		return nil
	}
	if err := d.drain(); err != nil {
		return errors.Join(errReleasesHeld, fmt.Errorf("afmoe drain before release: %w", err))
	}
	if d.decodeExec != nil {
		if err := d.decodeExec.Close(); err != nil {
			return errors.Join(errReleasesHeld, fmt.Errorf("afmoe destroy decode graph exec: %w", err))
		}
		d.decodeExec = nil
	}
	if d.decodeGraph != nil {
		if err := d.decodeGraph.Close(); err != nil {
			return errors.Join(errReleasesHeld, fmt.Errorf("afmoe destroy decode graph: %w", err))
		}
		d.decodeGraph = nil
	}
	var err error
	for i := range d.layers {
		l := &d.layers[i]
		err = errors.Join(err, l.tables.Close(), freeOwned(&l.keys), freeOwned(&l.values))
	}
	for name, s := range d.f32 {
		if e := freeOwned(&s); e != nil {
			err = errors.Join(err, e)
		} else {
			delete(d.f32, name)
		}
	}
	err = errors.Join(err, freeOwned(&d.token), freeOwned(&d.routes), freeOwned(&d.fault), freeOwned(&d.tokenInts), d.decScratch.Close(), d.core.Close(), d.attn.Close(), d.moe.Close(), d.mma.Close(), d.dec.Close())
	if err == nil {
		d.closed = true
	}
	return err
}

func (d *afmoeDecoder) forward(token int32, pos int, sample bool) (int32, error) {
	if d == nil || d.closed || d.cfg == nil || d.dev == nil || pos < 0 || pos >= d.context || token < 0 || int(token) >= d.cfg.VocabSize {
		return 0, fmt.Errorf("afmoe forward: invalid token or position")
	}
	var result int32
	err := d.dev.WithContext(func() error {
		emit := func(l *cuda.Launcher, args ...any) error { return l.Launch(args...) }
		c := d.cfg
		if sample {
			step := [2]int32{token, int32(pos)}
			if err := d.token.Slice(1, 3).CopyFromHost(step[:]); err != nil {
				return err
			}
			if d.decodeExec != nil {
				if err := d.decodeExec.Launch(nil); err != nil {
					return err
				}
			} else if err := d.emitDecodeStep(emit); err != nil {
				return err
			}
		} else {
			x := d.f32["x"]
			h, q, kv := c.HiddenSize, c.NumAttentionHeads*c.HeadDim(), c.NumKeyValueHeads*c.HeadDim()
			if err := d.core.emitEmbedding(d.embedding, x, int(token), c.VocabSize, h, float32(math.Sqrt(float64(h))), emit); err != nil {
				return err
			}
			norm := func(src, weights, dst cuda.Slice[float32], width int) error {
				return d.attn.emitHeadNorm(src, dst, weights, 1, width, c.RmsNormEps, emit)
			}
			for i := range d.layers {
				l := &d.layers[i]
				if err := norm(x, l.inputNorm, d.f32["norm"], h); err != nil {
					return err
				}
				// K and V are projected straight into this position's cache rows.
				key, value := l.keys.Slice(pos*kv, (pos+1)*kv), l.values.Slice(pos*kv, (pos+1)*kv)
				for _, item := range []struct {
					w    deviceWeight
					out  cuda.Slice[float32]
					rows int
				}{{l.q, d.f32["q"], q}, {l.k, key, kv}, {l.v, value, kv}, {l.gate, d.f32["gate"], q}} {
					if err := d.core.emitLinear(item.w, d.f32["norm"], item.out, item.rows, h, true, emit); err != nil {
						return err
					}
				}
				if err := d.attn.emitHeadNorm(d.f32["q"], d.f32["q"], l.qNorm, c.NumAttentionHeads, c.HeadDim(), c.RmsNormEps, emit); err != nil {
					return err
				}
				if err := d.attn.emitHeadNorm(key, key, l.kNorm, c.NumKeyValueHeads, c.HeadDim(), c.RmsNormEps, emit); err != nil {
					return err
				}
				window := 0
				if c.LayerTypes[i] == "sliding_attention" {
					window = c.SlidingWindow
					if err := d.attn.emitRoPE(d.f32["q"], c.NumAttentionHeads, c.HeadDim(), pos, c.RopeTheta, emit); err != nil {
						return err
					}
					if err := d.attn.emitRoPE(key, c.NumKeyValueHeads, c.HeadDim(), pos, c.RopeTheta, emit); err != nil {
						return err
					}
				}
				if err := d.attn.emitDecode(d.f32["q"], l.keys, l.values, d.f32["attention"], afmoeAttentionShape{c.NumAttentionHeads, c.NumKeyValueHeads, c.HeadDim()}, pos, window, emit); err != nil {
					return err
				}
				if err := d.attn.emitGate(d.f32["attention"], d.f32["gate"], emit); err != nil {
					return err
				}
				if err := d.core.emitLinear(l.o, d.f32["attention"], d.f32["projected"], h, q, true, emit); err != nil {
					return err
				}
				if err := norm(d.f32["projected"], l.postAttn, d.f32["post"], h); err != nil {
					return err
				}
				if err := d.core.emitResidual(x, x, d.f32["post"], emit); err != nil {
					return err
				}
				if err := norm(x, l.preMLP, d.f32["norm"], h); err != nil {
					return err
				}
				if i < c.NumDenseLayers {
					if err := d.moe.emitDenseMLP(l.gateMLP, l.upMLP, l.downMLP, d.f32["norm"], d.f32["dense_act"], d.f32["mlp"], h, c.IntermediateSize, emit); err != nil {
						return err
					}
				} else {
					// Faults are checked once per token, after the final
					// synchronization. Every bound index is range-checked on
					// device, so later layers stay memory-safe on faulted input.
					fault := d.fault.Slice(i-c.NumDenseLayers, i-c.NumDenseLayers+1)
					b := afmoeMoEBuffers{Input: d.f32["norm"], Logits: d.f32["route_logits"], Weights: d.f32["route_weights"], SharedAct: d.f32["shared_act"], SharedOut: d.f32["shared_out"], RoutedAct: d.f32["routed_act"], RoutedOut: d.f32["routed_out"], Output: d.f32["mlp"], IDs: d.routes, Fault: fault}
					if err := d.moe.emitMoE(l.tables, l.router, l.bias, l.gateMLP, l.upMLP, l.downMLP, &b, c.NumExpertsPerTok, c.RouteNorm, 1e-20, c.RouteScale, d.wide, emit); err != nil {
						return err
					}
				}
				if err := norm(d.f32["mlp"], l.postMLP, d.f32["post"], h); err != nil {
					return err
				}
				if err := d.core.emitResidual(x, x, d.f32["post"], emit); err != nil {
					return err
				}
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
			if err := d.token.Slice(0, 1).CopyToHost(value[:]); err != nil {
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

// validateAfmoeDeviceWeights checks all handles before compiling modules or
// allocating runtime scratch, including embedding, final norm and LM head.
func validateAfmoeDeviceWeights(dev *cuda.Device, cfg *afmoeConfig, weights *afmoeWeights) error {
	if dev == nil || cfg == nil || weights == nil {
		return fmt.Errorf("afmoe weights: missing device, config or weights")
	}
	specs := cfg.tensors()
	if len(weights.Tensors) != len(specs) {
		return fmt.Errorf("afmoe weights: tensor count %d, want %d", len(weights.Tensors), len(specs))
	}
	for _, spec := range specs {
		w, ok := weights.Tensors[spec.Name]
		if !ok {
			return fmt.Errorf("afmoe weights: missing %s", spec.Name)
		}
		n := 1
		for _, d := range spec.Shape {
			if d < 1 || n > math.MaxInt/d {
				return fmt.Errorf("afmoe weights: invalid shape for %s", spec.Name)
			}
			n *= d
		}
		if len(spec.Shape) == 1 {
			s, valid := w.buf.(cuda.Slice[float32])
			if !valid || w.dtype != weightF32 || s.Ptr() == 0 || s.Device() != dev || s.Len() != n {
				return fmt.Errorf("afmoe weights: invalid vector %s", spec.Name)
			}
		} else if weights.fp8 && routedExpert(spec.Name) {
			if _, err := fp8ExpertMatrix(w, dev, spec.Shape[0], spec.Shape[1]); err != nil {
				return fmt.Errorf("afmoe weights: %s: %w", spec.Name, err)
			}
		} else if _, err := afmoeBF16Matrix(w, dev, n); err != nil {
			return fmt.Errorf("afmoe weights: %s: %w", spec.Name, err)
		}
	}
	return nil
}

// reset physically clears KV after a complete same-workload warmup. Its drain
// and clears are outside measured prefill/decode intervals.
func (d *afmoeDecoder) reset() error {
	if d == nil || d.closed || d.dev == nil {
		return fmt.Errorf("afmoe reset: decoder unavailable")
	}
	if err := d.drain(); err != nil {
		return errors.Join(errReleasesHeld, err)
	}
	return d.dev.WithContext(func() error {
		for _, l := range d.layers {
			for _, s := range []cuda.Slice[float32]{l.keys, l.values} {
				if err := s.Ptr().MemsetD32(0, uint(s.Len())); err != nil {
					return err
				}
			}
		}
		return driver.CtxSynchronize()
	})
}

// afmoePagedBuckets lists the standard captured CUDA graph bucket sizes for
// batched paged decode.
var afmoePagedBuckets = []int{1, 2, 4, 8, 16, 32}

// emitBatchedPagedDecodeStep emits one full-model decode step across batch
// sequences (1 <= batch <= afmoeMaxPagedBatch) reading input tokens from
// d.decScratch.pagedTokensIn(batch), sequence lengths from
// d.decScratch.pagedSeqLens(batch), and physical page block indices from
// d.decScratch.pagedBlockTable(batch * blockTableStride), and writing greedy
// sampled next tokens to d.decScratch.pagedTokensOut(batch).
func (d *afmoeDecoder) emitBatchedPagedDecodeStep(batch, blockSize, blockTableStride int, emit afmoeKernelEmitter) error {
	if d == nil || d.closed || d.cfg == nil || d.core == nil || d.attn == nil || d.moe == nil || d.dec == nil || len(d.layers) == 0 {
		return fmt.Errorf("afmoe batched paged decode: decoder unavailable")
	}
	numBlocks := 0
	if blockSize > 0 {
		numBlocks = d.context / blockSize
	}
	if batch < 1 || batch > afmoeMaxPagedBatch || batch > d.tile || blockSize < 1 || numBlocks < 1 || blockTableStride < 1 {
		return fmt.Errorf("afmoe batched paged decode: invalid batch=%d tile=%d blockSize=%d context=%d stride=%d", batch, d.tile, blockSize, d.context, blockTableStride)
	}
	c := d.cfg
	h, hd, k := c.HiddenSize, c.HeadDim(), c.NumExpertsPerTok
	q, kv := c.NumAttentionHeads*hd, c.NumKeyValueHeads*hd
	shape := d.attentionShape()
	buf := func(name string, width int) cuda.Slice[float32] {
		return d.f32["tokens_"+name].Slice(0, batch*width)
	}
	x, normed := buf("x", h), buf("norm", h)
	query, gate, attention, mlp := buf("q", q), buf("gate", q), buf("attention", q), buf("mlp", h)
	kNew := d.f32["paged_k_new"].Slice(0, batch*kv)
	vNew := d.f32["paged_v_new"].Slice(0, batch*kv)
	logits := d.f32["paged_logits"].Slice(0, batch*c.VocabSize)
	tokensIn := d.decScratch.pagedTokensIn(batch)
	tokensOut := d.decScratch.pagedTokensOut(batch)
	seqLens := d.decScratch.pagedSeqLens(batch)
	blockTable := d.decScratch.pagedBlockTable(batch * blockTableStride)
	_, ids, pairs, offsets := afmoePrefillIntSlicesForExperts(d.tokenInts, batch*k, c.NumExperts)

	if err := d.core.emitEmbeddingTokensAt(d.embedding, x, tokensIn, c.VocabSize, h, float32(math.Sqrt(float64(h))), emit); err != nil {
		return err
	}
	if err := d.attn.emitHeadNorm(x, normed, d.layers[0].inputNorm, batch, h, c.RmsNormEps, emit); err != nil {
		return err
	}
	for i := range d.layers {
		l := &d.layers[i]
		if err := d.linear4Tokens([4]deviceWeight{l.q, l.k, l.v, l.gate}, normed, [4]cuda.Slice[float32]{query, kNew, vNew, gate}, [4]int{q, kv, kv, q}, h, batch, emit); err != nil {
			return err
		}
		window, sliding := 0, c.LayerTypes[i] == "sliding_attention"
		if sliding {
			window = c.SlidingWindow
		}
		if err := d.dec.emitPagedQKNormRoPEAppend(query, kNew, vNew, l.keys, l.values, l.qNorm, l.kNorm, blockTable, seqLens, batch, blockTableStride, blockSize, numBlocks, shape, c.RmsNormEps, c.RopeTheta, sliding, emit); err != nil {
			return err
		}
		if err := d.dec.emitPagedAttentionAt(query, l.keys, l.values, attention, gate, blockTable, seqLens, batch, blockTableStride, blockSize, numBlocks, shape, window, &d.decScratch, emit); err != nil {
			return err
		}
		projected := buf("projected", h)
		if err := d.linearTokens(l.o, attention, projected, h, q, batch, emit); err != nil {
			return err
		}
		if err := d.dec.emitAddNormTokens(projected, l.postAttn, x, l.preMLP, normed, h, batch, c.RmsNormEps, emit); err != nil {
			return err
		}
		if i < c.NumDenseLayers {
			if err := d.moe.emitDenseMLPTokens(l.gateMLP, l.upMLP, l.downMLP, normed, buf("dense_act", c.IntermediateSize), mlp, h, c.IntermediateSize, batch, d.prefillMMA(), emit); err != nil {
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
			if err := d.moe.emitMoETokens(l.tables, l.router, l.bias, l.gateMLP, l.upMLP, l.downMLP, &b, batch, k, c.RouteNorm, 1e-20, c.RouteScale, d.wide, d.prefillMMA(), emit); err != nil {
				return err
			}
		}
		next := d.finalNorm
		if i+1 < len(d.layers) {
			next = d.layers[i+1].inputNorm
		}
		if err := d.dec.emitAddNormTokens(mlp, l.postMLP, x, next, normed, h, batch, c.RmsNormEps, emit); err != nil {
			return err
		}
	}
	if err := d.linearTokens(d.lmHead, normed, logits, c.VocabSize, h, batch, emit); err != nil {
		return err
	}
	return d.dec.emitBatchedArgmax(logits, &d.decScratch, tokensOut, batch, c.VocabSize, emit)
}

func (d *afmoeDecoder) buildPagedDecodeGraph(batch, blockSize, blockTableStride int) (*graph.Graph, *graph.Exec, error) {
	if d == nil || d.closed || d.dev == nil {
		return nil, nil, fmt.Errorf("afmoe build paged decode graph: decoder unavailable")
	}
	g, err := graph.New(d.dev)
	if err != nil {
		return g, nil, fmt.Errorf("afmoe paged decode graph B=%d: %w", batch, err)
	}
	var prev []*graph.Node
	emit := func(l *cuda.Launcher, args ...any) error {
		node, err := g.AddLauncher(l, args, prev...)
		if err != nil {
			return err
		}
		prev = []*graph.Node{node}
		return nil
	}
	if err := d.emitBatchedPagedDecodeStep(batch, blockSize, blockTableStride, emit); err != nil {
		return g, nil, fmt.Errorf("afmoe paged decode graph build B=%d: %w", batch, err)
	}
	exec, err := g.Instantiate()
	if err != nil {
		return g, exec, fmt.Errorf("afmoe paged decode graph instantiate B=%d: %w", batch, err)
	}
	return g, exec, nil
}

// stepPagedDecode runs one batched paged decode step for batch sequences (via
// exec if non-nil, otherwise eagerly) and returns the greedy sampled tokens.
func (d *afmoeDecoder) stepPagedDecode(tokens, seqLens, blockTable []int32, batch, blockSize, blockTableStride int, exec *graph.Exec) ([]int32, error) {
	if d == nil || d.closed || d.cfg == nil || d.dev == nil {
		return nil, fmt.Errorf("afmoe paged decode step: decoder unavailable")
	}
	if batch < 1 || batch > afmoeMaxPagedBatch || len(tokens) != batch || len(seqLens) != batch || len(blockTable) != batch*blockTableStride {
		return nil, fmt.Errorf("afmoe paged decode step: invalid slice lengths for batch=%d stride=%d", batch, blockTableStride)
	}
	for i, tok := range tokens {
		if tok < 0 || int(tok) >= d.cfg.VocabSize {
			return nil, fmt.Errorf("afmoe paged decode step: invalid token[%d]=%d", i, tok)
		}
	}
	out := make([]int32, batch)
	err := d.dev.WithContext(func() error {
		if err := d.decScratch.pagedTokensIn(batch).CopyFromHost(tokens); err != nil {
			return err
		}
		if err := d.decScratch.pagedSeqLens(batch).CopyFromHost(seqLens); err != nil {
			return err
		}
		if err := d.decScratch.pagedBlockTable(batch * blockTableStride).CopyFromHost(blockTable); err != nil {
			return err
		}
		if exec != nil {
			if err := exec.Launch(nil); err != nil {
				return err
			}
		} else {
			emit := func(l *cuda.Launcher, args ...any) error { return l.Launch(args...) }
			if err := d.emitBatchedPagedDecodeStep(batch, blockSize, blockTableStride, emit); err != nil {
				return err
			}
		}
		if err := driver.CtxSynchronize(); err != nil {
			return err
		}
		if err := afmoeCheckFaults(d.fault, d.cfg.NumDenseLayers); err != nil {
			return err
		}
		if err := d.decScratch.pagedTokensOut(batch).CopyToHost(out); err != nil {
			return err
		}
		for i, v := range out {
			if v < 0 || int(v) >= d.cfg.VocabSize {
				return fmt.Errorf("afmoe paged decode sampled invalid ID %d at slot %d", v, i)
			}
		}
		return nil
	})
	return out, err
}

// afmoePagedBatchDecodeSession manages a *cudakv.PagedCache and optional
// per-bucket captured CUDA graphs for batched paged decode on an *afmoeDecoder.
type afmoePagedBatchDecodeSession struct {
	dec             *afmoeDecoder
	cache           *cudakv.PagedCache
	blockSize       int
	maxBlocksPerSeq int
	seqLengths      map[string]int
	seqIDMap        map[string]int64
	nextSeqID       int64
	graphs          map[int]*graph.Graph
	execs           map[int]*graph.Exec
}

func newAfmoePagedBatchDecodeSession(dec *afmoeDecoder, blockSize, maxBlocksPerSeq int, captureBuckets []int) (sess *afmoePagedBatchDecodeSession, err error) {
	if dec == nil || dec.closed || dec.dev == nil || dec.cfg == nil || blockSize < 1 || maxBlocksPerSeq < 1 {
		return nil, fmt.Errorf("afmoe paged session: invalid decoder, blockSize=%d or maxBlocksPerSeq=%d", blockSize, maxBlocksPerSeq)
	}
	numBlocks := dec.context / blockSize
	if numBlocks < 1 {
		return nil, fmt.Errorf("afmoe paged session: context %d smaller than blockSize %d", dec.context, blockSize)
	}
	cache, err := cudakv.NewTestPagedCache(1, dec.cfg.NumKeyValueHeads, dec.cfg.HeadDim(), blockSize, numBlocks)
	if err != nil {
		return nil, err
	}
	s := &afmoePagedBatchDecodeSession{
		dec:             dec,
		cache:           cache,
		blockSize:       blockSize,
		maxBlocksPerSeq: maxBlocksPerSeq,
		seqLengths:      make(map[string]int),
		seqIDMap:        make(map[string]int64),
		graphs:          make(map[int]*graph.Graph, len(captureBuckets)),
		execs:           make(map[int]*graph.Exec, len(captureBuckets)),
	}
	defer func() {
		if err != nil {
			if cerr := s.Close(); cerr != nil {
				sess = s
				err = errors.Join(err, cerr)
			}
		}
	}()
	for _, b := range captureBuckets {
		g, exec, gerr := dec.buildPagedDecodeGraph(b, blockSize, maxBlocksPerSeq)
		s.graphs[b] = g
		s.execs[b] = exec
		if gerr != nil {
			return nil, gerr
		}
	}
	return s, nil
}

func (s *afmoePagedBatchDecodeSession) seqHandle(id string) int64 {
	if h, ok := s.seqIDMap[id]; ok {
		return h
	}
	s.nextSeqID++
	s.seqIDMap[id] = s.nextSeqID
	return s.nextSeqID
}

func (s *afmoePagedBatchDecodeSession) Close() error {
	if s == nil {
		return nil
	}
	var err error
	if s.dec != nil && !s.dec.closed && s.dec.dev != nil {
		if err := s.dec.drain(); err != nil {
			return errors.Join(errReleasesHeld, err)
		}
	}
	for b, exec := range s.execs {
		if exec != nil {
			if derr := exec.Close(); derr != nil {
				err = errors.Join(err, derr)
			} else {
				delete(s.execs, b)
			}
		}
	}
	if err != nil {
		return err
	}
	for b, g := range s.graphs {
		if g != nil {
			if derr := g.Close(); derr != nil {
				err = errors.Join(err, derr)
			} else {
				delete(s.graphs, b)
			}
		}
	}
	if s.cache != nil {
		if cerr := s.cache.Close(); cerr != nil {
			err = errors.Join(err, cerr)
		} else {
			s.cache = nil
		}
	}
	return err
}

func (s *afmoePagedBatchDecodeSession) clearAllSequences() error {
	if s == nil || s.cache == nil {
		return fmt.Errorf("afmoe paged session: nil session")
	}
	for id, h := range s.seqIDMap {
		s.cache.FreeSequence(h)
		delete(s.seqIDMap, id)
		delete(s.seqLengths, id)
	}
	if s.dec != nil {
		return s.dec.reset()
	}
	return nil
}

func (s *afmoePagedBatchDecodeSession) exportTables(seqIDs []string, stride int) ([]int32, []int32, error) {
	if stride < s.maxBlocksPerSeq {
		return nil, nil, fmt.Errorf("afmoe paged session: stride %d < maxBlocksPerSeq %d", stride, s.maxBlocksPerSeq)
	}
	batch := len(seqIDs)
	bt := make([]int32, batch*stride)
	for i := range bt {
		bt[i] = -1
	}
	seqLens := make([]int32, batch)
	for b, id := range seqIDs {
		length, ok := s.seqLengths[id]
		if !ok {
			return nil, nil, fmt.Errorf("afmoe paged session: unknown sequence %q", id)
		}
		h, ok := s.seqIDMap[id]
		if !ok {
			return nil, nil, fmt.Errorf("afmoe paged session: missing handle for %q", id)
		}
		blocks := s.cache.BlockTable(h)
		if len(blocks) > s.maxBlocksPerSeq {
			return nil, nil, fmt.Errorf("afmoe paged session: sequence %q has %d blocks > max %d", id, len(blocks), s.maxBlocksPerSeq)
		}
		for j, blk := range blocks {
			bt[b*stride+j] = int32(blk)
		}
		seqLens[b] = int32(length)
	}
	return bt, seqLens, nil
}

// PrefillSequences resets the paged KV pool, populates physical pages in
// s.cache (*cudakv.PagedCache) across all layers for each sequence's prompt
// (allowing mixed prompt lengths), and returns the first greedy decoded token
// after each sequence's final prompt token.
func (s *afmoePagedBatchDecodeSession) PrefillSequences(seqIDs []string, prompts [][]int32) ([]int32, error) {
	return s.prefillSequences(seqIDs, prompts, true)
}

func (s *afmoePagedBatchDecodeSession) freeSequences(ids []string) {
	for _, id := range ids {
		if h, ok := s.seqIDMap[id]; ok {
			s.cache.FreeSequence(h)
			delete(s.seqIDMap, id)
			delete(s.seqLengths, id)
		}
	}
}

func (s *afmoePagedBatchDecodeSession) prefillSequences(seqIDs []string, prompts [][]int32, reset bool) (_ []int32, err error) {
	if s == nil || s.dec == nil || len(seqIDs) == 0 || len(seqIDs) != len(prompts) || len(seqIDs) > afmoeMaxPagedBatch {
		return nil, fmt.Errorf("afmoe paged prefill: invalid batch %d", len(seqIDs))
	}
	if reset {
		if err := s.clearAllSequences(); err != nil {
			return nil, err
		}
	} else {
		s.freeSequences(seqIDs)
	}
	defer func() {
		if err != nil {
			s.freeSequences(seqIDs)
		}
	}()
	batch := len(seqIDs)
	maxLen := 0
	for b, p := range prompts {
		if len(p) == 0 || len(p) > s.maxBlocksPerSeq*s.blockSize {
			return nil, fmt.Errorf("afmoe paged prefill: invalid prompt length %d for sequence %d", len(p), b)
		}
		h := s.seqHandle(seqIDs[b])
		if err := s.cache.AllocSequence(h, 0); err != nil {
			return nil, err
		}
		s.seqLengths[seqIDs[b]] = 0
		if len(p) > maxLen {
			maxLen = len(p)
		}
	}
	firstTokens := make([]int32, batch)
	for pos := 0; pos < maxLen; pos++ {
		var activeIDs []string
		var activeIdx []int
		var stepToks []int32
		for b, p := range prompts {
			if pos >= len(p) {
				continue
			}
			h := s.seqHandle(seqIDs[b])
			if err := s.cache.AppendToken(h); err != nil {
				return nil, err
			}
			s.seqLengths[seqIDs[b]] = pos + 1
			activeIDs = append(activeIDs, seqIDs[b])
			activeIdx = append(activeIdx, b)
			stepToks = append(stepToks, p[pos])
		}
		bt, seqLens, err := s.exportTables(activeIDs, s.maxBlocksPerSeq)
		if err != nil {
			return nil, err
		}
		sampled, err := s.dec.stepPagedDecode(stepToks, seqLens, bt, len(activeIDs), s.blockSize, s.maxBlocksPerSeq, s.execs[len(activeIDs)])
		if err != nil {
			return nil, err
		}
		for i, b := range activeIdx {
			if pos == len(prompts[b])-1 {
				firstTokens[b] = sampled[i]
			}
		}
	}
	return firstTokens, nil
}

// DecodeStep appends one token per sequence in s.cache (*cudakv.PagedCache)
// and executes one batched paged decode step across all layers, returning the
// greedy sampled next token for each sequence.
func (s *afmoePagedBatchDecodeSession) DecodeStep(seqIDs []string, tokens []int32, useGraph bool) ([]int32, error) {
	return s.DecodeStepWithStride(seqIDs, tokens, s.maxBlocksPerSeq, useGraph)
}

// DecodeStepWithStride appends one token per sequence in s.cache and runs the
// batched paged decode step using blockTableStride (allowing mutation tests to
// pass a deliberately wrong stride).
func (s *afmoePagedBatchDecodeSession) DecodeStepWithStride(seqIDs []string, tokens []int32, blockTableStride int, useGraph bool) ([]int32, error) {
	if s == nil || s.dec == nil || len(seqIDs) == 0 || len(seqIDs) != len(tokens) || len(seqIDs) > afmoeMaxPagedBatch {
		return nil, fmt.Errorf("afmoe paged decode: invalid batch %d", len(seqIDs))
	}
	for _, id := range seqIDs {
		h := s.seqHandle(id)
		if err := s.cache.AppendToken(h); err != nil {
			return nil, err
		}
		s.seqLengths[id]++
	}
	bt, seqLens, err := s.exportTables(seqIDs, s.maxBlocksPerSeq)
	if err != nil {
		return nil, err
	}
	if blockTableStride != s.maxBlocksPerSeq {
		needed := len(seqIDs) * blockTableStride
		if len(bt) < needed {
			padded := make([]int32, needed)
			for i := range padded {
				padded[i] = -1
			}
			copy(padded, bt)
			bt = padded
		} else {
			bt = bt[:needed]
		}
	}
	var exec *graph.Exec
	if useGraph && blockTableStride == s.maxBlocksPerSeq {
		exec = s.execs[len(seqIDs)]
	}
	return s.dec.stepPagedDecode(tokens, seqLens, bt, len(seqIDs), s.blockSize, blockTableStride, exec)
}
