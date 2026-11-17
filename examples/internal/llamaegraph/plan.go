package llamaegraph

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// PageSize is the attention page size: page i of a sequence holds its
// positions [16i, 16i+16).
const PageSize = 16

// Dims are the dimensions of a dense Llama model that its plans depend on.
type Dims struct {
	Hidden       int // hidden size
	Intermediate int // MLP intermediate size
	Heads        int // query heads
	KVHeads      int // key and value heads
	HeadDim      int
	Vocab        int
	MaxSeqLen    int // positions the KV cache holds

	Eps     float32 // RMSNorm epsilon
	QKVBias bool    // the QKV projection adds a bias
}

func (d Dims) check() error {
	if d.Hidden < 1 || d.Intermediate < 1 || d.Heads < 1 || d.KVHeads < 1 || d.HeadDim < 1 || d.Vocab < 1 {
		return fmt.Errorf("llama dims %+v: sizes must be positive", d)
	}
	if d.Heads%d.KVHeads != 0 {
		return fmt.Errorf("llama dims: %d query heads do not group over %d KV heads", d.Heads, d.KVHeads)
	}
	return nil
}

// A Family is the form of the GEMM kernels a row count lowers to on a
// target without tcgen05. On a target with it, the generator lowers every
// GEMM to a [cudalower.UMMAGEMM] whatever the row count.
type Family int

const (
	// Skinny is [cudalower.SkinnyGEMM], instantiated for each row count up
	// to 16.
	Skinny Family = iota + 1
	// SkinnyMMA is [cudalower.SkinnyMMA], an mma.sync GEMM split along K
	// whose row count, up to 32, is a launch argument.
	SkinnyMMA
	// Tile is [cudalower.TileGEMM], an mma.sync tile GEMM whose row count
	// is a launch argument.
	Tile
)

// FamilyOf returns the family of the GEMMs over rows rows.
func FamilyOf(rows int) Family {
	switch {
	case rows <= 16:
		return Skinny
	case rows <= 32:
		return SkinnyMMA
	}
	return Tile
}

func (f Family) String() string {
	switch f {
	case Skinny:
		return "skinny"
	case SkinnyMMA:
		return "skinny-mma"
	case Tile:
		return "tile"
	}
	return fmt.Sprintf("Family(%d)", int(f))
}

// Options are the parameters of [Decode].
type Options struct {
	// Prefix names the plans: Prefix_norm, Prefix_attn_in, Prefix_post
	// and Prefix_head. Plans compiled into one module need distinct
	// prefixes unless their kernels are all [Skinny].
	Prefix string

	// Rows is the number of token rows per step; 0 means 1.
	Rows int

	// Target is the nvcc -arch value the kernels are lowered for, such
	// as "sm_121a"; "" means no particular GPU.
	Target string

	// Attn writes the QKV projection in BF16, for the generated rotary
	// and attention kernels ([Rope], [Attention]); otherwise in F32.
	Attn bool

	// SMs is the device's multiprocessor count, which [SkinnyMMA] GEMMs
	// split K to fill and from which skinny gemms choose their rows per
	// block (see [cudalower.SkinnyGEMM.RowsPerBlock]). It is required when
	// Rows makes the family SkinnyMMA.
	SMs int
}

// Plans are the plans of one decode step over Rows rows.
type Plans struct {
	Rows                     int
	Family                   Family
	Norm, AttnIn, Post, Head *cudalower.Plan

	// PostRes is the temporary of Post holding the layer's residual
	// output before the next layer's norm: the caller binds it to the
	// residual buffer.
	PostRes string
}

// Decode builds the plans of a decode step of d over opt.Rows rows. Post
// reads the attention output in F32 and writes the next layer's
// normalized input, so that attnIn reads xn rather than normalizing x.
func Decode(d Dims, opt Options) (*Plans, error) {
	if err := d.check(); err != nil {
		return nil, err
	}
	if opt.Prefix == "" {
		return nil, errors.New("llama decode plans: no prefix")
	}
	rows := opt.Rows
	if rows == 0 {
		rows = 1
	}
	if rows < 0 {
		return nil, fmt.Errorf("llama decode plans: %d rows", rows)
	}
	p := Plans{Rows: rows, Family: FamilyOf(rows)}
	var err error
	p.AttnIn, p.Post, err = Layer(d, LayerOptions{
		Prefix:    opt.Prefix,
		Rows:      rows,
		Attn:      opt.Attn,
		AttnDType: cudalower.F32,
		Target:    opt.Target,
		Chain:     true,
		SMs:       opt.SMs,
	})
	if err != nil {
		return nil, err
	}
	if p.Family == SkinnyMMA {
		if err := p.AttnIn.UseSkinnyMMA(opt.SMs); err != nil {
			return nil, fmt.Errorf("llama decode plans: %w", err)
		}
		if err := p.Post.UseSkinnyMMA(opt.SMs); err != nil {
			return nil, fmt.Errorf("llama decode plans: %w", err)
		}
	}
	if p.PostRes, err = normInput(p.Post); err != nil {
		return nil, err
	}

	h := d.Hidden
	b := cudalower.NewBuilder()
	x := b.Input("x", cudalower.F32, rows, h)
	norm := b.Cast(cudalower.BF16, b.RMSNorm(x, b.Input("norm", cudalower.F32, h), h, d.Eps))
	if p.Norm, err = Compile(opt.Prefix+"_norm", b, norm, cudalower.BF16, opt.Target); err != nil {
		return nil, err
	}
	b = cudalower.NewBuilder()
	logits := b.MatMul(b.Input("xn", cudalower.BF16, rows, h), b.Input("lm_head", cudalower.BF16, d.Vocab, h))
	if p.Head, err = Compile(opt.Prefix+"_head", b, logits, cudalower.F32, opt.Target); err != nil {
		return nil, err
	}
	if opt.SMs != 0 {
		if err := p.Head.UseSMs(opt.SMs); err != nil {
			return nil, fmt.Errorf("llama decode plans: %w", err)
		}
	}
	if p.Family == SkinnyMMA {
		if err := p.Head.UseSkinnyMMA(opt.SMs); err != nil {
			return nil, fmt.Errorf("llama decode plans: %w", err)
		}
	}
	return &p, nil
}

// LayerOptions are the parameters of [Layer].
type LayerOptions struct {
	Prefix string // names the plans Prefix_attn_in and Prefix_post
	Rows   int    // token rows

	// Attn writes the QKV projection in BF16, as the generated rotary
	// kernel reads it; otherwise in F32.
	Attn bool

	// AttnDType is the dtype in which post reads the attention output.
	AttnDType cudalower.DType

	// Target is the nvcc -arch value the GEMMs are lowered for; "" means
	// no particular GPU.
	Target string

	// Chain makes attnIn read the normalized input xn and post write the
	// next layer's xn, normalized by next_norm. Otherwise attnIn
	// normalizes x by attn_norm and post writes the residual.
	Chain bool

	// SMs is the device's multiprocessor count, from which skinny gemms
	// choose their rows per block; 0 leaves them one row per block.
	SMs int
}

// Layer builds a decoder layer's attnIn and post plans over opt.Rows rows.
// It leaves the GEMMs as the generator lowers them: [cudalower.SkinnyGEMM] up
// to 16 rows and [cudalower.TileGEMM] beyond.
func Layer(d Dims, opt LayerOptions) (attnIn, post *cudalower.Plan, err error) {
	h := d.Hidden
	m := opt.Rows
	qDim := d.Heads * d.HeadDim
	kvDim := d.KVHeads * d.HeadDim
	eps := d.Eps

	qkvOut := cudalower.F32
	if opt.Attn {
		// The rotary kernel reads the QKV projection and writes q and the
		// cache in one dtype, and the attention kernel reads a BF16 cache.
		qkvOut = cudalower.BF16
	}
	b := cudalower.NewBuilder()
	var norm egraph.Id
	if opt.Chain {
		norm = b.Input("xn", cudalower.BF16, m, h)
	} else {
		x := b.Input("x", cudalower.F32, m, h)
		norm = b.Cast(cudalower.BF16, b.RMSNorm(x, b.Input("attn_norm", cudalower.F32, h), h, eps))
	}
	qkv := b.MatMul(norm, b.Input("w_qkv", cudalower.BF16, qDim+2*kvDim, h))
	if d.QKVBias {
		qkv = b.Map(cudalower.MustLambda("(add $0 $1)"), qkv, b.Input("b_qkv", cudalower.F32, qDim+2*kvDim))
	}
	if attnIn, err = Compile(opt.Prefix+"_attn_in", b, qkv, qkvOut, opt.Target); err != nil {
		return nil, nil, err
	}

	b = cudalower.NewBuilder()
	ao := b.Input("attn", opt.AttnDType, m, qDim)
	if opt.AttnDType != cudalower.BF16 {
		ao = b.Cast(cudalower.BF16, ao)
	}
	x := b.Input("x", cudalower.F32, m, h)
	hid := b.Map(cudalower.MustLambda("(add $0 $1)"), b.MatMul(ao, b.Input("w_o", cudalower.BF16, h, qDim)), x)
	norm = b.Cast(cudalower.BF16, b.RMSNorm(hid, b.Input("ffn_norm", cudalower.F32, h), h, eps))
	act := b.SwiGLU(b.MatMul(norm, b.Input("w_gu", cudalower.BF16, 2*d.Intermediate, h)))
	out := b.Map(cudalower.MustLambda("(add $0 $1)"), b.MatMul(act, b.Input("w_down", cudalower.BF16, h, d.Intermediate)), hid)
	outDType := cudalower.F32
	if opt.Chain {
		out = b.Cast(cudalower.BF16, b.RMSNorm(out, b.Input("next_norm", cudalower.F32, h), h, eps))
		outDType = cudalower.BF16
	}
	if post, err = Compile(opt.Prefix+"_post", b, out, outDType, opt.Target); err != nil {
		return nil, nil, err
	}
	if opt.SMs != 0 {
		for _, p := range []*cudalower.Plan{attnIn, post} {
			if err := p.UseSMs(opt.SMs); err != nil {
				return nil, nil, err
			}
		}
	}
	return attnIn, post, nil
}

// Compile optimizes and lowers root for target, running single-CTA row
// kernels as the tails of the GEMMs before them ([cudalower.Plan.FuseTails]).
// The plan's Rewrites name the rules that shaped it
// ([cudalower.OptimizeRewrites]).
func Compile(name string, b *cudalower.Builder, root egraph.Id, out cudalower.DType, target string) (*cudalower.Plan, error) {
	e, rewrites, err := cudalower.OptimizeRewrites(b.G, root)
	if err != nil {
		return nil, fmt.Errorf("optimize %s: %w", name, err)
	}
	p, err := cudalower.CompileFor(e, name, out, target)
	if err != nil {
		return nil, err
	}
	p.Rewrites = rewrites
	p.FuseTails()
	return p, nil
}

// normInput returns the temporary that p's output RMSNorm reads: the row
// kernel writing p's output, or the GEMM whose tail it is, reads it.
func normInput(p *cudalower.Plan) (string, error) {
	for _, k := range p.Kernels {
		r := k.Row
		if k.GEMM != nil {
			r = k.GEMM.Tail
		}
		if r == nil || len(r.Outputs) != 1 || r.Outputs[0].Name != p.Output.Name {
			continue
		}
		for _, in := range r.Inputs {
			for _, t := range p.Temps {
				if in.Buffer == t.Name || in.Name == t.Name {
					return t.Name, nil
				}
			}
		}
	}
	return "", fmt.Errorf("%s: no row kernel normalizes a temporary into %s", p.Name, p.Output.Name)
}

// Rope returns the kernel that rotates q and k of a BF16 QKV projection of
// d and appends k and v to a BF16 cache of maxPages pages of pageSize rows.
func Rope(d Dims, name string, pageSize, maxPages int) cudalower.QKNormRoPEKVAppend {
	return cudalower.QKNormRoPEKVAppend{
		Name:     name,
		NumHeads: d.Heads,
		KVHeads:  d.KVHeads,
		HeadDim:  d.HeadDim,
		PageSize: pageSize,
		MaxPages: maxPages,
		DType:    cudalower.BF16,
	}
}

// Attention returns decode attention for target over a BF16 cache of
// d.MaxSeqLen positions in [PageSize]-row pages, reading q in BF16. With
// splits > 0 it divides each KV head's keys among splits CTAs and adds a
// combine kernel.
func Attention(d Dims, name, target string, splits int) cudalower.SM120PagedAttention {
	return cudalower.SM120PagedAttention{
		Name:       name,
		NumQHeads:  d.Heads,
		NumKVHeads: d.KVHeads,
		HeadDim:    d.HeadDim,
		PageSize:   PageSize,
		MaxPages:   (d.MaxSeqLen + PageSize - 1) / PageSize,
		SeqLen:     d.MaxSeqLen,
		Target:     target,
		KVFormat:   cudalower.WeightBF16,
		Splits:     splits,
		Q:          cudalower.BF16,
	}
}

// AttnSplits returns the decode attention splits per KV head that make
// kvHeads × splits CTAs cover sms multiprocessors once.
func AttnSplits(sms, kvHeads int) int {
	return max(1, sms/kvHeads)
}

// Signature returns a description of p's plans that changes when their
// kernels, kernel forms, row counts or buffer arguments change. It names
// each plan and its output, then one line per kernel.
func (p *Plans) Signature() string {
	var b strings.Builder
	fmt.Fprintf(&b, "rows %d %s\n", p.Rows, p.Family)
	for _, pl := range []*cudalower.Plan{p.Norm, p.AttnIn, p.Post, p.Head} {
		writeSignature(&b, pl)
	}
	fmt.Fprintf(&b, "residual %s\n", p.PostRes)
	return b.String()
}

func writeSignature(b *strings.Builder, p *cudalower.Plan) {
	fmt.Fprintf(b, "%s -> %s %s\n", p.Name, p.Output.Name, p.Output.DType)
	for _, k := range p.Kernels {
		var kind, name string
		n := k.M
		switch {
		case k.GEMM != nil:
			kind, name = "gemm", k.GEMM.Name
			if k.GEMM.Tail != nil {
				kind += "+tail"
			}
		case k.Tile != nil:
			kind, name = fmt.Sprintf("tile/%d", k.Tile.BM), k.Tile.Name
		case k.MMA != nil:
			kind, name = "mma", k.MMA.Name
		case k.UMMA != nil:
			kind, name = "umma", k.UMMA.Name
		case k.Quant != nil:
			kind, name = "quant", k.Quant.Name
		case k.Row != nil:
			kind, name, n = "row", k.Row.Name, k.Rows
		default:
			kind = "?"
		}
		fmt.Fprintf(b, "\t%s %s m=%d (%s)\n", kind, name, n, strings.Join(k.Args, " "))
	}
}
