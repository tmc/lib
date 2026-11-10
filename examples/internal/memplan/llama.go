package memplan

import (
	"errors"
	"fmt"
)

// A Model is the shape of a Llama checkpoint.
type Model struct {
	Hidden, Intermediate int
	Layers               int
	Heads, KVHeads       int
	HeadDim              int
	Vocab                int
	// TiedEmbeddings means the LM head is the embedding table.
	TiedEmbeddings bool
}

// A DType is how the engine holds the weights on the device.
type DType int

const (
	// BF16 weights are uploaded as bfloat16, one allocation per tensor.
	BF16 DType = iota
	// FP8 weights are an fp8 checkpoint streamed into the serving step's
	// layout: one allocation per matrix over every layer.
	FP8
)

// A KV is the layout of the engine's single-stream KV cache, which the
// engine allocates beside the serving step's own.
type KV int

const (
	// DenseKV is cudakv's float32 cache, two buffers per layer.
	DenseKV KV = iota
	// PagedKV is the float32 block pool of LLAMA_INFER_PAGED_KV=1.
	PagedKV
	// FP8KV is the E4M3 cache of LLAMA_INFER_FP8_KV=1.
	FP8KV
)

// Settings are the serving start's settings and the serving step's sizing
// constants, which examples/llama-infer supplies.
type Settings struct {
	Weights DType
	// QuantizeFP8 means the serving step quantizes BF16 weights to fp8
	// when it starts, keeping fp8 copies beside them.
	QuantizeFP8 bool

	// CopyProjections means the serving step copies the query-key-value
	// and gate-up weights into buffers of its own, as it does when they
	// are not adjacent in one allocation (TP shards); otherwise it reads
	// the engine's in place.
	CopyProjections bool

	EngineKV KV
	// MainKV means a dense engine allocates its single-stream KV cache,
	// which it does on the first single-stream pass and a serving start
	// never does. Paged and fp8 engines allocate theirs at creation.
	MainKV bool
	// PagedSequences is LLAMA_INFER_PAGED_KV_SEQS and PagedStepRows
	// cudaPrefillRows, for PagedKV.
	PagedSequences, PagedStepRows int

	// TensorParallel is 1, or 2 for serve.tensor_parallel=2, and Rank
	// the rank whose device the plan is for. Each rank holds a shard of
	// the model's heads and intermediate size; rank 0's device also holds
	// the engine's scratchpad and single-stream KV cache.
	TensorParallel, Rank int

	// Slots is the serving step's KV slots and MaxSeqLen each slot's
	// positions.
	Slots, MaxSeqLen int
	// Rows is the rows a step allocates for (serveStepAllocRows) and
	// OutputRows the rows that produce a token (serveOutputRows).
	Rows, OutputRows int
	// SplitBlocks is serveSplitBlocks and IOArrays ioOut, the int32
	// arrays of Rows elements in the step's IO buffer.
	SplitBlocks, IOArrays int
	// WorkspaceBytes is the cuBLASLt workspace (serveWorkspaceBytes).
	WorkspaceBytes uint64
	// SampleRowBytes is the size of cudasample.SampleRowParams and
	// SampleScratchWords cudasample.SampleScratchWords.
	SampleRowBytes, SampleScratchWords int
	// PrefixPoolBlocks and PrefixBlockTokens size the prefix pool
	// (servePrefixPoolBlocks, servePrefixBlockTokens).
	PrefixPoolBlocks, PrefixBlockTokens int

	// WarmGraphs is the number of CUDA graphs the warm set captures and
	// GraphBytes each one's device memory.
	WarmGraphs int
	GraphBytes uint64
	// GraphSource says where GraphBytes comes from: Derived until a
	// measurement calibrates it.
	GraphSource Source
	// LibraryBytes is the memory the cuBLASLt handle and the step's
	// modules take beyond the context, and LibrarySource where it comes
	// from.
	LibraryBytes  uint64
	LibrarySource Source

	// IKETRing and IKETBufferBytes size the IKET trace ring
	// (serve_iket.go:783), and IKETGEMMTicks its GEMM timestamps
	// (serve_iket.go:828). TraceRing and TraceBufferBytes size the
	// request trace's template and ring (serve_iket.go:3326-3328). The
	// buffer sizes are len(iket.NewBuffer(cfg)) for each one's config.
	IKETRing         int
	IKETBufferBytes  uint64
	IKETGEMMTicks    bool
	TraceRing        int
	TraceBufferBytes uint64
}

// Llama returns the components of a Llama serving start in
// examples/llama-infer: newCUDAEngine (engine_other.go) uploads the
// weights and allocates the scratchpad, then newServeStepWithSettings
// (serve_cuda.go) allocates the serving step. A tensor-parallel rank's
// weights and step are its shard's; the transient TP staging is counted
// as the step's copies.
// Lazily allocated buffers, the sampler and the prefix pool, are included,
// since the peak holds them.
func Llama(m Model, s Settings) ([]Component, error) {
	if err := m.check(); err != nil {
		return nil, err
	}
	if err := s.check(); err != nil {
		return nil, err
	}
	if err := m.checkShard(s); err != nil {
		return nil, err
	}
	full := m
	if s.TensorParallel == 2 {
		m.Heads, m.KVHeads, m.Intermediate = m.Heads/2, m.KVHeads/2, m.Intermediate/2
		s.CopyProjections = true
	}
	cs := []Component{m.weights(s)}
	if s.Rank == 0 {
		cs = append(cs, full.scratchpad())
		if c, ok := full.engineKV(s); ok {
			cs = append(cs, c)
		}
	}
	cs = append(cs, m.serveKV(s), m.activations(s))
	if c, ok := m.serveWeights(s); ok {
		cs = append(cs, c)
	}
	if s.TensorParallel == 2 {
		cs = append(cs, Component{Name: "tp partial", Source: Exact, Note: "serve_tp_cuda.go:453, untracked",
			Allocs: []Alloc{{"tp-partial", prod(s.Rows, m.Hidden, 4), 1}}})
	}
	if c, ok := m.tracing(s); ok {
		cs = append(cs, c)
	}
	cs = append(cs,
		Component{Name: "workspace", Source: Exact, Note: "serve_cuda.go:520",
			Allocs: []Alloc{{"serve-workspace", s.WorkspaceBytes, 1}}},
		Component{Name: "sampler", Source: Exact, Note: "serve_sample_cuda.go:56, allocated by the first sampled step",
			Allocs: []Alloc{
				{"serve-sample-params", prod(s.OutputRows, s.SampleRowBytes), 1},
				{"serve-sample-scratch", prod(s.OutputRows, s.SampleScratchWords, 4), 1},
			}},
		m.prefixPool(s),
		Component{Name: "graphs", Source: s.GraphSource, Note: fmt.Sprintf("%d warm graphs", s.WarmGraphs),
			Allocs: []Alloc{{"graph-exec", mulSat(uint64(s.WarmGraphs), s.GraphBytes), 1}}},
		Component{Name: "libraries", Source: s.LibrarySource, Note: "cuBLASLt handle and step modules",
			Allocs: []Alloc{{"libraries", s.LibraryBytes, 1}}},
	)
	return cs, nil
}

func (m Model) check() error {
	for _, f := range []struct {
		name string
		v    int
	}{
		{"hidden", m.Hidden}, {"intermediate", m.Intermediate}, {"layers", m.Layers},
		{"heads", m.Heads}, {"kv heads", m.KVHeads}, {"head dim", m.HeadDim}, {"vocab", m.Vocab},
	} {
		if f.v <= 0 {
			return fmt.Errorf("memplan: model %s %d, want positive", f.name, f.v)
		}
	}
	if m.Heads%m.KVHeads != 0 {
		return fmt.Errorf("memplan: %d heads not a multiple of %d kv heads", m.Heads, m.KVHeads)
	}
	return nil
}

func (s Settings) check() error {
	for _, f := range []struct {
		name string
		v    int
	}{
		{"slots", s.Slots}, {"max seq len", s.MaxSeqLen}, {"rows", s.Rows}, {"output rows", s.OutputRows},
		{"split blocks", s.SplitBlocks}, {"io arrays", s.IOArrays},
		{"sample row bytes", s.SampleRowBytes}, {"sample scratch words", s.SampleScratchWords},
		{"prefix block tokens", s.PrefixBlockTokens},
	} {
		if f.v <= 0 {
			return fmt.Errorf("memplan: settings %s %d, want positive", f.name, f.v)
		}
	}
	if s.PrefixPoolBlocks < 0 || s.WarmGraphs < 0 {
		return errors.New("memplan: negative prefix pool blocks or warm graphs")
	}
	if s.EngineKV == PagedKV && (s.PagedSequences <= 0 || s.PagedStepRows <= 0) {
		return fmt.Errorf("memplan: paged kv with %d sequences and %d step rows, want positive", s.PagedSequences, s.PagedStepRows)
	}
	if s.Weights == FP8 && s.QuantizeFP8 {
		return errors.New("memplan: fp8 weights are already quantized")
	}
	if s.IKETRing < 0 || s.TraceRing < 0 {
		return errors.New("memplan: negative trace ring")
	}
	switch s.TensorParallel {
	case 0, 1:
		if s.Rank != 0 {
			return fmt.Errorf("memplan: rank %d without tensor parallelism", s.Rank)
		}
	case 2:
		if s.Rank != 0 && s.Rank != 1 {
			return fmt.Errorf("memplan: rank %d, want 0 or 1", s.Rank)
		}
		if s.Weights == FP8 {
			return errors.New("memplan: tensor parallelism needs bf16 weights")
		}
	default:
		return fmt.Errorf("memplan: tensor parallel %d, want 1 or 2", s.TensorParallel)
	}
	return nil
}

func (m Model) checkShard(s Settings) error {
	if s.TensorParallel == 2 && (m.Heads%2 != 0 || m.KVHeads%2 != 0 || m.Intermediate%2 != 0) {
		return fmt.Errorf("memplan: %d heads, %d kv heads and intermediate %d do not shard in two", m.Heads, m.KVHeads, m.Intermediate)
	}
	return nil
}

func (m Model) qDim() int  { return m.Heads * m.HeadDim }
func (m Model) kvDim() int { return m.KVHeads * m.HeadDim }

// weights is the engine's upload: UploadRetainedModelToGPUAs
// (retained_upload_cuda.go:30) for BF16, one allocation per tensor, or
// cudaFP8Device.allocWeights and allocStage (fp8_stream_cuda.go:104, 122)
// for FP8.
func (m Model) weights(s Settings) Component {
	h, q, kv, in, v, L := m.Hidden, m.qDim(), m.kvDim(), m.Intermediate, m.Vocab, m.Layers
	if s.Weights == FP8 {
		qkvRows := q + 2*kv
		scales := 4 + L*(qkvRows+2*h+2*in) + v
		return Component{Name: "weights", Source: Exact, Note: "fp8_stream_cuda.go:104,122; fp8_stream.go:66,147",
			Allocs: []Alloc{
				{"fp8-qkv", prod(L, qkvRows, h), 1},
				{"fp8-o", prod(L, h, q), 1},
				{"fp8-gate-up", prod(L, 2*in, h), 1},
				{"fp8-down", prod(L, h, in), 1},
				{"fp8-lm-head", prod(v, h), 1},
				{"fp8-scales", prod(scales, 4), 1},
				{"embed-tokens", prod(v, h, 2), 1},
				{"norm", prod(h, 2), 1},
				{"input-norm", prod(h, 2), L},
				{"post-norm", prod(h, 2), L},
				// Transient: freed once the weights are loaded.
				{"fp8-staging", prod(max(q*h, kv*h, in*h), 2), 1},
			}}
	}
	allocs := []Alloc{
		{"embed_tokens", prod(v, h, 2), 1},
		{"norm", prod(h, 2), 1},
	}
	if !m.TiedEmbeddings {
		allocs = append(allocs, Alloc{"lm_head", prod(v, h, 2), 1})
	}
	allocs = append(allocs,
		Alloc{"input_norm", prod(h, 2), L},
		Alloc{"post_norm", prod(h, 2), L},
		Alloc{"wq", prod(q, h, 2), L},
		Alloc{"wk", prod(kv, h, 2), L},
		Alloc{"wv", prod(kv, h, 2), L},
		Alloc{"wo", prod(h, q, 2), L},
		Alloc{"wgate", prod(in, h, 2), L},
		Alloc{"wup", prod(in, h, 2), L},
		Alloc{"wdown", prod(h, in, 2), L},
	)
	return Component{Name: "weights", Source: Exact, Note: "retained_upload_cuda.go:30", Allocs: allocs}
}

// scratchpad is NewGPUScratchpad (gpu_model_cuda.go:106), float32 buffers
// for one token.
func (m Model) scratchpad() Component {
	h, q, kv, in := m.Hidden, m.qDim(), m.kvDim(), m.Intermediate
	return Component{Name: "engine scratchpad", Source: Exact, Note: "gpu_model_cuda.go:106",
		Allocs: []Alloc{
			{"x, normX, ffnOut", prod(h, 4), 3},
			{"q, attnOut", prod(q, 4), 2},
			{"k, v", prod(kv, 4), 2},
			{"gate, up, ffnAct", prod(in, 4), 3},
			{"logits", prod(m.Vocab, 4), 1},
			{"tokenIn, posIn, tokenOut", 4, 3},
		}}
}

// engineKV is the engine's single-stream cache (engine_other.go:724-749),
// which a dense engine allocates only once a single-stream pass runs
// (mainKV).
func (m Model) engineKV(s Settings) (Component, bool) {
	L, kv, n := m.Layers, m.kvDim(), s.MaxSeqLen
	switch s.EngineKV {
	case PagedKV:
		// newPagedKVRuntime (paged_kv_cuda.go:104) with
		// defaultPagedKVConfig(MaxSeqLen, seqs+1) (paged_kv.go:53) over
		// cudakv.NewPagedCacheTracked (cudakv/kv.go:354).
		const block = 16
		perSeq := (n + block - 1) / block
		seqs := max(s.PagedSequences, s.PagedStepRows)
		return Component{Name: "engine kv", Source: Exact, Note: "paged_kv_cuda.go:104,146-161; cudakv/kv.go:354",
			Allocs: []Alloc{
				{"paged-k, paged-v", prod(perSeq, s.PagedSequences+1, block, kv, 4), 2 * L},
				{"block-table", prod(seqs, perSeq, 4), 1},
				{"seq-index, positions", prod(seqs, n, 4), 2},
				{"seq-lens", prod(seqs, 4), 1},
				{"status", 4, 1},
				{"q-roped", prod(seqs, m.qDim(), 4), 1},
			}}, true
	case FP8KV:
		// newFP8KVRuntime's scratch (fp8_kv_cuda.go:181) and the main
		// cache, cudakv.NewFP8Tracked (cudakv/kv.go:207).
		return Component{Name: "engine kv", Source: Exact, Note: "fp8_kv_cuda.go:181,193; cudakv/kv.go:207",
			Allocs: []Alloc{
				{"fp8-k-scratch, fp8-v-scratch", prod(n, kv, 4), 2},
				{"fp8-k, fp8-v", prod(n, kv), 2 * L},
				{"fp8-k-scale, fp8-v-scale", prod(m.KVHeads, 4), 2 * L},
			}}, true
	}
	if !s.MainKV {
		return Component{}, false
	}
	// mainKV, cudakv.NewTracked (cudakv/kv.go:54).
	return Component{Name: "engine kv", Source: Exact, Note: "engine_other.go mainKV; cudakv/kv.go:54",
		Allocs: []Alloc{{"k, v", prod(n, kv, 4), 2 * L}}}, true
}

// serveKV is the serving step's bfloat16 slots (serve_cuda.go:509-510).
func (m Model) serveKV(s Settings) Component {
	return Component{Name: "serve kv", Source: Exact, Note: "serve_cuda.go:509-510",
		Allocs: []Alloc{{"serve-k-cache, serve-v-cache", prod(s.Slots, m.Layers, s.MaxSeqLen, m.kvDim(), 2), 2}}}
}

// activations is the serving step's per-row buffers (serve_cuda.go:508-519)
// and, for fp8, its quantized activations (serve_cuda.go:530-535 and
// fp8_stream_cuda.go:248-252).
func (m Model) activations(s Settings) Component {
	R, h, q, kv, in := s.Rows, m.Hidden, m.qDim(), m.kvDim(), m.Intermediate
	group := m.Heads / m.KVHeads
	allocs := []Alloc{
		{"serve-inv-freq", prod(m.HeadDim/2, 4), 1},
		{"serve-x", prod(R, h, 4), 1},
		{"serve-norm-x", prod(R, h, 2), 1},
		{"serve-qkv", prod(R, q+2*kv, 4), 1},
		{"serve-attn", prod(R, q, 2), 1},
		{"serve-gate-up", prod(R, 2*in, 4), 1},
		{"serve-act", prod(R, in, 2), 1},
		{"serve-logits", prod(s.OutputRows, m.Vocab, 4), 1},
		{"serve-attention-partial", prod(s.SplitBlocks, q/m.KVHeads+group+1, 4), 1},
		{"serve-io", prod(s.IOArrays+1, R, 4), 1},
	}
	if s.Weights == FP8 || s.QuantizeFP8 {
		allocs = append(allocs,
			Alloc{"serve-norm-x-fp8", prod(R, h), 1},
			Alloc{"serve-attn-fp8", prod(R, q), 1},
			Alloc{"serve-act-fp8", prod(R, in), 1},
			Alloc{"serve-x-scales, serve-out-scales", prod(R, 4), 2},
		)
	}
	return Component{Name: "serve activations", Source: Exact, Note: "serve_cuda.go:508-535", Allocs: allocs}
}

// serveWeights is the serving step's own weight copies: the fp8 copies a
// QuantizeFP8 step makes (serve_cuda.go:533-542), and, with
// CopyProjections, the concatenated bfloat16 query-key-value and gate-up
// projections (serve_cuda.go:544-545) or for QuantizeFP8 their one-layer
// staging. A step over FP8 weights adopts them and copies nothing.
func (m Model) serveWeights(s Settings) (Component, bool) {
	h, q, kv, in, L := m.Hidden, m.qDim(), m.kvDim(), m.Intermediate, m.Layers
	qkv := q + 2*kv
	switch {
	case s.Weights == FP8:
		return Component{}, false
	case s.QuantizeFP8:
		allocs := []Alloc{{"serve-w-scales", prod(4+L*(qkv+2*h+2*in)+m.Vocab, 4), 1}}
		if s.CopyProjections {
			allocs = append(allocs,
				Alloc{"serve-qkv-staging", prod(qkv, h, 2), 1},
				Alloc{"serve-gate-up-staging", prod(2*in, h, 2), 1})
		}
		allocs = append(allocs,
			Alloc{"serve-qkv-weights-fp8", prod(L, qkv, h), 1},
			Alloc{"serve-o-weights-fp8", prod(L, h, q), 1},
			Alloc{"serve-gate-up-weights-fp8", prod(L, 2*in, h), 1},
			Alloc{"serve-down-weights-fp8", prod(L, h, in), 1},
			Alloc{"serve-lm-head-weights-fp8", prod(m.Vocab, h), 1})
		return Component{Name: "serve weights", Source: Exact, Note: "serve_cuda.go:533-542", Allocs: allocs}, true
	case !s.CopyProjections:
		return Component{}, false
	}
	return Component{Name: "serve weights", Source: Exact, Note: "serve_cuda.go:544-545",
		Allocs: []Alloc{
			{"serve-qkv-weights", prod(L, qkv, h, 2), 1},
			{"serve-gate-up-weights", prod(L, 2*in, h, 2), 1},
		}}, true
}

// prefixPool is the prefix cache's block pool (serve_prefix_cache_cuda.go:
// 104-148), allocated by the first prefix-cached step.
func (m Model) prefixPool(s Settings) Component {
	perSeq := max(1, s.MaxSeqLen/s.PrefixBlockTokens)
	pairs := max(uint64(s.PrefixPoolBlocks), prod(s.Slots, perSeq))
	return Component{Name: "prefix pool", Source: Exact, Note: "serve_prefix_cache_cuda.go:109,146-148",
		Allocs: []Alloc{
			{"serve-k-prefix-pool, serve-v-prefix-pool", prod(s.PrefixPoolBlocks, m.Layers, s.PrefixBlockTokens, m.kvDim(), 2), 2},
			{"serve-prefix-pairs", mulSat(16, pairs), 1},
		}}
}

// tracing is the IKET ring and GEMM timestamps (serve_iket.go:783,828)
// and the request trace's template and ring (serve_iket.go:3326-3328),
// which the step allocates only with tracing on.
func (m Model) tracing(s Settings) (Component, bool) {
	var allocs []Alloc
	if s.IKETRing > 0 {
		allocs = append(allocs, Alloc{"serve-iket-buffer", s.IKETBufferBytes, s.IKETRing})
		if s.IKETGEMMTicks {
			allocs = append(allocs, Alloc{"serve-iket-gemm-ticks", prod(2*max(4*m.Layers+1, 64)+1, 8), 1})
		}
	}
	if s.TraceRing > 0 {
		allocs = append(allocs, Alloc{"serve-trace-template, serve-trace-buffer", s.TraceBufferBytes, s.TraceRing + 1})
	}
	if allocs == nil {
		return Component{}, false
	}
	return Component{Name: "tracing", Source: Exact, Note: "serve_iket.go:783,828,3326-3328", Allocs: allocs}, true
}

// prod returns the product of ns, saturating at math.MaxUint64.
func prod(ns ...int) uint64 {
	p := uint64(1)
	for _, n := range ns {
		p = mulSat(p, uint64(max(n, 0)))
	}
	return p
}
