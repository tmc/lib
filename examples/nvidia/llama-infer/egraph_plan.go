package main

import (
	"context"
	"errors"
	"fmt"
	"os/exec"

	"github.com/tmc/lib/examples/internal/llamaegraph"
	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/qualify"
)

// egraphPlans are the decode-step kernels the e-graph generator
// (nvidia/x/egraph/cudalower) builds for one token of a dense LLaMA model.
// Every layer shares the same plans; only the bound buffers change.
//
//	norm:   xn = cast_bf16(rmsnorm(x, norm))
//	attnIn: qkv = xn · w_qkvᵀ [+ b_qkv]
//	post:   h = cast_bf16(attn) · w_oᵀ + x
//	        res = swiglu(cast_bf16(rmsnorm(h, ffn_norm)) · w_guᵀ) · w_downᵀ + h
//	        xn = cast_bf16(rmsnorm(res, next_norm))
//	head:   logits = xn · lm_headᵀ
//
// Each layer's post normalizes its residual res for the next layer's
// attnIn, with next_norm the next layer's attention norm, or the final
// norm after the last layer; res is a temporary of post (postRes) that the
// decoder binds to the residual buffer. norm normalizes the embedding for
// the first layer.
//
// The embedding lookup and argmax are not expressed as terms; llama-infer's
// own kernels run them. Without attn, neither are RoPE, the KV-cache store
// and attention. With attn, the generator's direct emitters run them on a
// BF16 KV cache: [cudalower.QKNormRoPEKVAppend] rotates q and k and appends k
// and v, and [cudalower.SM120PagedAttention] attends, reading q in BF16.
// Those two kernels are emitted directly, not lowered from terms; the
// generator has no term for them.
//
// On targets without tcgen05 every decode kernel but norm is a skinny
// gemm: the casts of attn and of the SwiGLU product fold into the gemms
// that read them ([cudalower.SkinnyGEMM] X and GLU), and post's two RMSNorms
// run as the o_proj and down_proj gemms' tails ([cudalower.Plan.FuseTails]).
type egraphPlans struct {
	norm, attnIn, post, cross, head *cudalower.Plan
	postRes                         string

	attn bool
	rope cudalower.QKNormRoPEKVAppend
	sdpa cudalower.SM120PagedAttention

	pf *egraphPrefillPlans // with prefill
}

// egraphOptions selects the e-graph decoder's variants.
type egraphOptions struct {
	// Profile is the GPU the plans are built for. Its Target is the PTX
	// target the kernels are emitted for, and its shared memory limits
	// and SM count choose tile heights and attention splits.
	Profile cudadevicetable.Profile

	// TempBytes limits the shared generated-plan temporary arena; 0 is unlimited.
	TempBytes uint64

	Mega bool // run each decode plan as one persistent megakernel
	Attn bool // generate RoPE, the KV-cache store and attention

	CrossLayer    bool                  // fuse post[i] and attnIn[i+1] across inter-layer boundaries
	PTXASLoop     bool                  // refine decode plans with qualify.RefinePlanByPTXASLoop
	PTXASCompiler qualify.PTXASCompiler // optional compiler override for PTXASLoop
	PGOCacheDir   string                // directory for autotune.VerifiedPGOCache
	Autonomous    bool                  // attach AutonomousDecodeEngine for flight-control and PGO cache

	// PDL launches each generated kernel as the programmatic dependent of
	// the kernel before it. The caller sets it only for sm_90 and newer.
	PDL bool

	// IKET times every generated decode launch per CTA ([egraphIKET]),
	// with IKETDelay planted for a positive control. It needs Attn.
	IKET      bool
	IKETDelay egraphIKETDelay

	// L2GBps, with IKET, is the device's L2 read rate in GB/s, as
	// measured. With it, the cost model prices a decode step whose plan
	// kernels' bytes fit in the device's L2 at this rate, as a step run
	// after one that read the same bytes ([egraphIKET.replay]).
	L2GBps float64

	// PrefillRows, with Attn, prefills in chunks of this many rows: 0
	// prefills token by token, < 0 picks the cache length.
	PrefillRows int

	// PrefillMinRows reserves metadata for smaller logical chunks without
	// changing the kernel plans; 0 uses the planned row count.
	PrefillMinRows int

	// StageWeights stages selected narrow-prefill weight tiles in shared memory.
	StageWeights bool

	// AttnSplits divides decode attention's keys among this many CTAs per
	// KV head, with a combine kernel; 0 runs one CTA per KV head, and < 0
	// picks Profile's SMs / KV heads, so the CTAs cover the SMs once.
	AttnSplits int

	// SMs is the device's multiprocessor count, which the prefill skinny
	// mmas split K to fill and from which the decode skinny gemms choose
	// their rows per block; 0 means Profile's.
	SMs int
}

// ops returns the ops the generator emits and the ops llama-infer's kernels
// still run.
func (p *egraphPlans) ops() (generated, fallback []string) {
	generated = []string{"rmsnorm", "qkv_proj(+bias)", "o_proj+residual", "rmsnorm", "gate_up_proj", "swiglu", "down_proj+residual", "final_rmsnorm", "lm_head"}
	if p.cross != nil {
		generated = append(generated, "cross_layer_post_qkv")
	}
	if p.attn {
		a := "attention (generated, direct emitter, bf16 q)"
		if p.sdpa.Splits > 0 {
			a = fmt.Sprintf("attention (generated, direct emitter: split-KV, %d splits per KV head, + combine)", p.sdpa.Splits)
		}
		generated = append(generated, "rope+kv_store (generated, direct emitter)", a)
		return generated, []string{"embedding", "argmax"}
	}
	return generated, []string{"embedding", "rope", "kv_store", "attention", "argmax"}
}

// egraphPrefillPlans are the plans of a batched prefill over up to rows
// prompt tokens. With more than 16 rows the generator lowers every
// projection to an mma.sync [cudalower.TileGEMM]. A chunk of at most narrow
// rows runs narrowIn and narrowPost instead, whose projections are
// [cudalower.SkinnyMMA]s: with so few rows a projection costs what streaming
// its weights costs, and a skinny mma streams them as the decode GEMV
// does, where a 64-row tile gemm does not. The rotary kernel indexes
// the cache through the attention page table, so it writes each token's
// row without pointer offsets. Attention is one launch per chunk: with a
// head dim of 64 or 128, flash, a [cudalower.PrefillAttention] on tensor
// cores; otherwise attn, a [cudalower.MTPPagedAttention] whose CTAs each serve
// qtok consecutive rows of one KV head, attending the cache before its
// first row and, causally, its own rows. A narrow chunk's attention,
// narrowAttn, serves narrowQTok rows per CTA.
type egraphPrefillPlans struct {
	rows       int
	attnIn     *cudalower.Plan
	post       *cudalower.Plan
	narrow     int
	narrowIn   *cudalower.Plan
	narrowPost *cudalower.Plan
	rope       cudalower.QKNormRoPEKVAppend
	attn       cudalower.MTPPagedAttention
	flash      *cudalower.PrefillAttention // nil: attn serves wide chunks
	qtok       int
	narrowAttn cudalower.MTPPagedAttention
	narrowQTok int
	cacheSlots int // KV cache rows, MaxSeqLen padded for a last partial group
}

// prefillQTokens returns the most query rows per group the warp
// MTPPagedAttention kernel takes: G·qtok query vectors may not exceed 64,
// and its static shared memory (G·qtok query rows and 16-row K and V tiles
// of FP32, and a mask word per row) must fit in staticShared bytes.
func prefillQTokens(g, headDim, staticShared int) int {
	q := 64 / g
	for q > 1 && 4*headDim*(g*q+2*16)+8*q > staticShared {
		q--
	}
	return q
}

// buildEgraphPlans builds the decode plans and, with opt.PrefillRows != 0,
// the prefill plans, for opt.Profile.
func buildEgraphPlans(cfg *ModelConfig, qkvBias bool, opt egraphOptions) (*egraphPlans, error) {
	prof := opt.Profile
	if prof.Target == "" || prof.SMs.Value < 1 || prof.SharedPerBlock.Value < 1 || prof.SharedPerBlockOptin.Value < 1 {
		return nil, fmt.Errorf("e-graph plans need a target profile with SMs and shared memory limits, have %+v", prof)
	}
	attn, prefillRows := opt.Attn, opt.PrefillRows
	dims := egraphDims(cfg, qkvBias)
	sms := opt.SMs
	if sms == 0 {
		sms = int(prof.SMs.Value)
	}
	dec, err := llamaegraph.Decode(dims, llamaegraph.Options{Prefix: "llama", Rows: 1, Target: prof.Target, Attn: attn, SMs: sms})
	if err != nil {
		return nil, err
	}
	p := egraphPlans{norm: dec.Norm, attnIn: dec.AttnIn, post: dec.Post, head: dec.Head, postRes: dec.PostRes, attn: attn}
	if (opt.CrossLayer || opt.Autonomous) && cfg.NumHiddenLayers > 1 {
		p.cross, err = cudalower.FuseCrossLayerPlans(p.post, p.attnIn, cudalower.CrossLayerGlue{
			Name:               "llama_cross",
			LayerLPrefix:       "l0_",
			LayerNextPrefix:    "l1_",
			BridgeInput:        "xn",
			RetainBridgeOutput: true,
		})
		if err != nil {
			return nil, err
		}
	}
	if opt.PTXASLoop {
		compiler := opt.PTXASCompiler
		if compiler == nil {
			compiler = qualify.NVCCPTXASCompiler{}
		}
		loopCfg := qualify.PTXASLoopConfig{
			Arch:          prof.Target,
			Device:        prof.Product,
			DeviceSMs:     int(prof.SMs.Value),
			MaxIterations: 4,
			Gate: qualify.StaticGate{
				NoSpills:     true,
				MaxRegisters: qualify.HopperMaxRegistersPerTh,
				MinCTAsPerSM: 1,
			},
		}
		for _, pl := range []**cudalower.Plan{&p.attnIn, &p.post, &p.cross} {
			if *pl == nil {
				continue
			}
			res, err := qualify.RefinePlanByPTXASLoop(context.Background(), *pl, compiler, loopCfg)
			if err != nil {
				if opt.PTXASCompiler == nil && errors.Is(err, exec.ErrNotFound) {
					break
				}
				return nil, err
			}
			if res != nil && res.RefinedPlan != nil {
				*pl = res.RefinedPlan
			}
		}
	}
	if !attn {
		return &p, nil
	}

	hd := cfg.HeadDim()
	// The decoder offsets the cache pointers to the token's row, so the
	// rotary kernel always writes slot 0 of page 0.
	p.rope = llamaegraph.Rope(dims, "llama_rope_kv", 1, 1)
	splits := opt.AttnSplits
	if splits < 0 {
		splits = llamaegraph.AttnSplits(int(prof.SMs.Value), cfg.NumKeyValueHeads)
	}
	p.sdpa = llamaegraph.Attention(dims, "llama_sdpa", prof.Target, splits)
	if prefillRows == 0 {
		return &p, nil
	}
	// The tile gemms' M rows set the chunk: by default the whole cache,
	// so a prompt runs in one chunk and streams the weights once, in
	// multiples of the tallest tile, at the deepest pipeline, whose shared
	// memory fits the profile.
	if prefillRows <= 0 {
		prefillRows = cfg.MaxSeqLen
	}
	smem := int(prof.SharedPerBlockOptin.Value)
	pf := egraphPrefillPlans{qtok: prefillQTokens(cfg.NumAttentionHeads/cfg.NumKeyValueHeads, hd, int(prof.SharedPerBlock.Value))}
	fits := false
	for _, tile := range prefillTiles {
		pf.rows = (prefillRows + tile.bm - 1) / tile.bm * tile.bm
		pf.attnIn, pf.post, err = llamaegraph.Layer(dims, llamaegraph.LayerOptions{Prefix: "llama_pf", Rows: pf.rows, Attn: attn, AttnDType: cudalower.BF16, Target: prof.Target})
		if err != nil {
			return nil, err
		}
		fits = true
		for _, pl := range []*cudalower.Plan{pf.attnIn, pf.post} {
			for _, k := range pl.Kernels {
				if k.Tile != nil {
					k.Tile.BM, k.Tile.Stages = tile.bm, tile.stages
					if tile.swizzle {
						k.Tile.Swizzle128B = true
					}
					fits = fits && k.Tile.SharedBytes() <= smem
				}
			}
		}
		if fits {
			break
		}
	}
	if !fits {
		return nil, fmt.Errorf("no prefill tile fits %s's %d bytes of shared memory per block", prof.Product, smem)
	}
	if err := overridePrefillTiles(&pf, prefillRows, smem); err != nil {
		return nil, err
	}
	// A last group of fewer than qtok rows still covers qtok positions;
	// pad the cache so they exist.
	pf.cacheSlots = (cfg.MaxSeqLen + pf.qtok - 1 + llamaegraph.PageSize - 1) / llamaegraph.PageSize * llamaegraph.PageSize
	pf.rope = p.rope
	pf.rope.Name = "llama_pf_rope_kv"
	pf.rope.PageSize, pf.rope.MaxPages = llamaegraph.PageSize, pf.cacheSlots/llamaegraph.PageSize
	pf.attn = cudalower.MTPPagedAttention{
		Name:          "llama_pf_attn",
		NumHeads:      cfg.NumAttentionHeads,
		KVHeads:       cfg.NumKeyValueHeads,
		HeadDim:       hd,
		PageSize:      llamaegraph.PageSize,
		MaxPages:      pf.cacheSlots / llamaegraph.PageSize,
		QTokensPerSeq: pf.qtok,
	}
	if hd == 64 || hd == 128 {
		pf.flash = &cudalower.PrefillAttention{
			Name:     "llama_pf_flash",
			NumHeads: cfg.NumAttentionHeads,
			KVHeads:  cfg.NumKeyValueHeads,
			HeadDim:  hd,
			PageSize: llamaegraph.PageSize,
			MaxPages: pf.cacheSlots / llamaegraph.PageSize,
		}
	}
	if err := pf.planNarrow(cfg, qkvBias, sms, opt.StageWeights); err != nil {
		return nil, err
	}
	p.pf = &pf
	return &p, nil
}

// prefillTiles are the prefill tile heights, pipeline depths and shared
// memory layouts, in order of preference. Stages 3 is [cudalower.TileGEMM]'s
// default. On GB10, whose 99 KB of shared memory per block holds no padded
// 3-stage 128-row tile, the unpadded swizzled layout
// ([cudalower.TileGEMM.Swizzle128B]) holds one. A 128-row tile at 2 stages
// comes before a 64-row one at 3: it cuts Llama-3-8B prefill by a third
// (128 to 1980 tokens), reading the weights once per 128 rows instead of
// per 64, with twice the mma per ldmatrix.
var prefillTiles = []struct {
	bm, stages int
	swizzle    bool
}{
	{128, 3, false},
	{128, 3, true},
	{128, 2, false},
	{64, 3, false},
	{64, 2, false},
}

// egraphDims returns the dimensions of cfg the plans depend on.
func egraphDims(cfg *ModelConfig, qkvBias bool) llamaegraph.Dims {
	return llamaegraph.Dims{
		Hidden:       cfg.HiddenSize,
		Intermediate: cfg.IntermediateSize,
		Heads:        cfg.NumAttentionHeads,
		KVHeads:      cfg.NumKeyValueHeads,
		HeadDim:      cfg.HeadDim(),
		Vocab:        cfg.VocabSize,
		MaxSeqLen:    cfg.MaxSeqLen,
		Eps:          cfg.RmsNormEps,
		QKVBias:      qkvBias,
	}
}
