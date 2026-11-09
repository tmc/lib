package stepplan

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph"
)

// Builder constructs canonical step-plan e-nodes inside an [egraph.EGraph].
type Builder struct {
	G *egraph.EGraph
}

// NewBuilder returns a [Builder] backed by a fresh [egraph.EGraph].
func NewBuilder() *Builder {
	return &Builder{G: egraph.New()}
}

// newBuilderWithGraph returns a [Builder] wrapping g, or a new graph if g is
// nil.
func newBuilderWithGraph(g *egraph.EGraph) *Builder {
	if g == nil {
		g = egraph.New()
	}
	return &Builder{G: g}
}

// Step inserts a leaf step node with M decode rows, P prompt rows, and context
// length ctx.
func (b *Builder) Step(decodeRows, promptRows, ctx int) egraph.Id {
	op := fmt.Sprintf("step:M=%d:P=%d:ctx=%d", decodeRows, promptRows, ctx)
	return b.G.Add(egraph.NewNode(op))
}

// StepWithWork inserts a step root wrapping work for M decode rows, P prompt
// rows, and context length ctx.
func (b *Builder) StepWithWork(decodeRows, promptRows, ctx int, work egraph.Id) egraph.Id {
	op := fmt.Sprintf("step:M=%d:P=%d:ctx=%d", decodeRows, promptRows, ctx)
	return b.G.Add(egraph.NewNode(op, work))
}

// Decode inserts a batched decode node over rows active sequences at context
// length ctx (occupying decode slots 0..rows-1).
func (b *Builder) Decode(rows, ctx int) egraph.Id {
	op := fmt.Sprintf("decode:M=%d:ctx=%d", rows, ctx)
	return b.G.Add(egraph.NewNode(op))
}

// DecodeSlot inserts a single-request decode node for request slot req at
// context position ctx (reading KV positions [0, ctx) and writing position ctx).
func (b *Builder) DecodeSlot(req, ctx int) egraph.Id {
	op := fmt.Sprintf("decode_slot:req=%d:ctx=%d", req, ctx)
	return b.G.Add(egraph.NewNode(op))
}

// Prefill inserts a prompt chunk node for request slot req covering positions
// [start, start+length).
func (b *Builder) Prefill(req, start, length int) egraph.Id {
	op := fmt.Sprintf("prefill:req=%d:start=%d:len=%d", req, start, length)
	return b.G.Add(egraph.NewNode(op))
}

// Mixed inserts a fused step node that batches decode and prefill work in one
// kernel launch sequence.
func (b *Builder) Mixed(decode, prefill egraph.Id) egraph.Id {
	return b.G.Add(egraph.NewNode("mixed", decode, prefill))
}

// LayerSlice inserts a layer-range node executing layers [lo, hi) over work.
func (b *Builder) LayerSlice(lo, hi int, work egraph.Id) egraph.Id {
	op := fmt.Sprintf("layer_slice:lo=%d:hi=%d", lo, hi)
	return b.G.Add(egraph.NewNode(op, work))
}

// Seq inserts a sequential composition node executing a then b.
func (b *Builder) Seq(a, bID egraph.Id) egraph.Id {
	return b.G.Add(egraph.NewNode("seq", a, bID))
}

// Part inserts a spatial SM partition specification node with sms SMs.
func (b *Builder) Part(sms int) egraph.Id {
	op := fmt.Sprintf("part:sms=%d", sms)
	return b.G.Add(egraph.NewNode(op))
}

// Par inserts a concurrent green-context spatial split node running workA on
// partA and workB on partB simultaneously on two streams.
func (b *Builder) Par(partA, workA, partB, workB egraph.Id) egraph.Id {
	return b.G.Add(egraph.NewNode("par", partA, workA, partB, workB))
}

// Place inserts a placement node binding work to placement group with tensor-,
// expert-, and data-parallel degrees tp, ep, and dp.
func (b *Builder) Place(group string, tp, ep, dp int, work egraph.Id) egraph.Id {
	op := fmt.Sprintf("place:group=%s:tp=%d:ep=%d:dp=%d", group, tp, ep, dp)
	return b.G.Add(egraph.NewNode(op, work))
}

// LayerBlock inserts a dense transformer layer block node over work.
func (b *Builder) LayerBlock(work egraph.Id) egraph.Id {
	return b.G.Add(egraph.NewNode("layer_block", work))
}

// MoELayer inserts a Mixture-of-Experts layer block node over work.
func (b *Builder) MoELayer(work egraph.Id) egraph.Id {
	return b.G.Add(egraph.NewNode("moe_layer", work))
}

// Shard inserts a sharding operator splitting work along axis ("tp", "ep", or
// "dp") into ways shards with epilogue fusion ("none", "red.add", "multimem").
func (b *Builder) Shard(axis string, ways int, fusion string, work egraph.Id) egraph.Id {
	op := fmt.Sprintf("shard:axis=%s:ways=%d:fusion=%s", axis, ways, fusion)
	return b.G.Add(egraph.NewNode(op, work))
}

// collectiveOpName formats an [egraph.CollectiveIntent] as a canonical
// step-plan e-node operator name.
func collectiveOpName(intent egraph.CollectiveIntent) string {
	inPlace := 0
	if intent.InPlace {
		inPlace = 1
	}
	return fmt.Sprintf("collective:op=%s:comm=%s:gen=%d:rank=%d:world=%d:dtype=%s:count=%d:inplace=%d:stream=%d:token=%d",
		intent.Operation, intent.Communicator, intent.Generation, intent.Rank, intent.WorldSize,
		intent.DType, intent.Count, inPlace, intent.Stream, intent.EffectToken)
}

// Collective inserts an explicit collective communication node wrapping work.
func (b *Builder) Collective(intent egraph.CollectiveIntent, work egraph.Id) egraph.Id {
	return b.G.Add(egraph.NewNode(collectiveOpName(intent), work))
}

// ShardAllReduce inserts a tensor-parallel sum all-reduce node over ways shards.
func (b *Builder) ShardAllReduce(ways int, work egraph.Id) egraph.Id {
	op := fmt.Sprintf("shard_allreduce:ways=%d", ways)
	return b.G.Add(egraph.NewNode(op, work))
}

// EPDispatch inserts an expert-parallel token dispatch all-to-all node over
// ways ranks.
func (b *Builder) EPDispatch(ways int, work egraph.Id) egraph.Id {
	op := fmt.Sprintf("ep_dispatch:ways=%d", ways)
	return b.G.Add(egraph.NewNode(op, work))
}

// EPCombine inserts an expert-parallel weighted combine all-to-all node over
// ways ranks.
func (b *Builder) EPCombine(ways int, work egraph.Id) egraph.Id {
	op := fmt.Sprintf("ep_combine:ways=%d", ways)
	return b.G.Add(egraph.NewNode(op, work))
}

// KVXfer inserts a cross-group KV-cache handoff node that executes prod, then
// copies KV positions [start, start+length) (bytes total) for request slot req
// from srcGroup to dstGroup.
func (b *Builder) KVXfer(prod egraph.Id, srcGroup, dstGroup string, req, start, length, bytes int) egraph.Id {
	op := fmt.Sprintf("kvxfer:src=%s:dst=%s:req=%d:start=%d:len=%d:bytes=%d",
		srcGroup, dstGroup, req, start, length, bytes)
	return b.G.Add(egraph.NewNode(op, prod))
}

// Serve inserts a high-level request-serving node that prefills promptLen
// tokens of request slot req and decodes at context position ctx.
func (b *Builder) Serve(req, promptLen, ctx int) egraph.Id {
	op := fmt.Sprintf("serve:req=%d:P=%d:ctx=%d", req, promptLen, ctx)
	return b.G.Add(egraph.NewNode(op))
}

// parsedOp holds the validated operator kind and parsed attributes of a
// step-plan e-node operator string.
type parsedOp struct {
	Kind       string
	M          int
	P          int
	Ctx        int
	Req        int
	Start      int
	Len        int
	Lo         int
	Hi         int
	SMs        int
	Group      string
	TP         int
	EP         int
	DP         int
	Axis       string
	Ways       int
	Fusion     string
	SrcGroup   string
	DstGroup   string
	Bytes      int
	Collective egraph.CollectiveIntent
}

// parseNodeOp parses and validates a step-plan e-node operator string. It
// enforces structural invariants on every attribute: non-negative row/context
// counts, strictly positive chunk lengths and byte counts, strictly increasing
// layer-slice bounds (lo < hi), positive SM and sharding counts, and valid
// sharding axes and fusion modes.
func parseNodeOp(op string) (parsedOp, error) {
	head, rest, hasColon := strings.Cut(op, ":")
	if !hasColon {
		switch head {
		case "mixed", "seq", "par", "layer_block", "moe_layer":
			return parsedOp{Kind: head}, nil
		default:
			return parsedOp{}, fmt.Errorf("stepplan: unknown operator %q: %w", op, ErrUnsupported)
		}
	}
	attrs, err := parseKVAttrs(rest)
	if err != nil {
		return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
	}
	p := parsedOp{Kind: head}
	switch head {
	case "step":
		p.M, err = reqIntAttr(attrs, "M")
		if err == nil {
			p.P, err = reqIntAttr(attrs, "P")
		}
		if err == nil {
			p.Ctx, err = reqIntAttr(attrs, "ctx")
		}
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.M < 0 || p.P < 0 || (p.M == 0 && p.P == 0) || p.Ctx < 0 {
			return parsedOp{}, fmt.Errorf("stepplan: invalid step counts in %q: %w", op, ErrUnsupported)
		}
	case "decode":
		p.M, err = reqIntAttr(attrs, "M")
		if err == nil {
			p.Ctx, err = reqIntAttr(attrs, "ctx")
		}
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.M <= 0 || p.Ctx < 0 {
			return parsedOp{}, fmt.Errorf("stepplan: invalid decode bounds in %q: %w", op, ErrUnsupported)
		}
	case "decode_slot":
		p.Req, err = reqIntAttr(attrs, "req")
		if err == nil {
			p.Ctx, err = reqIntAttr(attrs, "ctx")
		}
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.Req < 0 || p.Ctx < 0 {
			return parsedOp{}, fmt.Errorf("stepplan: invalid decode_slot bounds in %q: %w", op, ErrUnsupported)
		}
	case "prefill":
		p.Req, err = reqIntAttr(attrs, "req")
		if err == nil {
			p.Start, err = reqIntAttr(attrs, "start")
		}
		if err == nil {
			p.Len, err = reqIntAttr(attrs, "len")
		}
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.Req < 0 || p.Start < 0 || p.Len <= 0 {
			return parsedOp{}, fmt.Errorf("stepplan: invalid prefill bounds in %q: %w", op, ErrUnsupported)
		}
	case "layer_slice":
		p.Lo, err = reqIntAttr(attrs, "lo")
		if err == nil {
			p.Hi, err = reqIntAttr(attrs, "hi")
		}
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.Lo < 0 || p.Hi <= p.Lo {
			return parsedOp{}, fmt.Errorf("stepplan: invalid layer_slice range [%d,%d) in %q: %w", p.Lo, p.Hi, op, ErrUnsupported)
		}
	case "part":
		p.SMs, err = reqIntAttr(attrs, "sms")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.SMs <= 0 {
			return parsedOp{}, fmt.Errorf("stepplan: non-positive partition SMs in %q: %w", op, ErrUnsupported)
		}
	case "place":
		p.Group = attrs["group"]
		p.TP, err = reqIntAttr(attrs, "tp")
		if err == nil {
			p.EP, err = reqIntAttr(attrs, "ep")
		}
		if err == nil {
			p.DP, err = reqIntAttr(attrs, "dp")
		}
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.Group == "" || p.TP <= 0 || p.EP <= 0 || p.DP <= 0 {
			return parsedOp{}, fmt.Errorf("stepplan: invalid placement in %q: %w", op, ErrUnsupported)
		}
	case "shard":
		p.Axis = attrs["axis"]
		p.Fusion = attrs["fusion"]
		p.Ways, err = reqIntAttr(attrs, "ways")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		switch p.Axis {
		case "tp", "ep", "dp":
		default:
			return parsedOp{}, fmt.Errorf("stepplan: unsupported shard axis %q in %q: %w", p.Axis, op, ErrUnsupported)
		}
		switch p.Fusion {
		case "none", "red.add", "multimem":
		default:
			return parsedOp{}, fmt.Errorf("stepplan: unsupported shard fusion %q in %q: %w", p.Fusion, op, ErrUnsupported)
		}
		if p.Ways <= 0 {
			return parsedOp{}, fmt.Errorf("stepplan: non-positive shard ways %d in %q: %w", p.Ways, op, ErrUnsupported)
		}
	case "shard_allreduce", "ep_dispatch", "ep_combine":
		p.Ways, err = reqIntAttr(attrs, "ways")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.Ways <= 0 {
			return parsedOp{}, fmt.Errorf("stepplan: non-positive ways %d in %q: %w", p.Ways, op, ErrUnsupported)
		}
	case "kvxfer":
		p.SrcGroup = attrs["src"]
		p.DstGroup = attrs["dst"]
		p.Req, err = reqIntAttr(attrs, "req")
		if err == nil {
			p.Start, err = reqIntAttr(attrs, "start")
		}
		if err == nil {
			p.Len, err = reqIntAttr(attrs, "len")
		}
		if err == nil {
			p.Bytes, err = reqIntAttr(attrs, "bytes")
		}
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.SrcGroup == "" || p.DstGroup == "" || p.Req < 0 || p.Start < 0 || p.Len <= 0 || p.Bytes <= 0 {
			return parsedOp{}, fmt.Errorf("stepplan: invalid kvxfer attributes in %q: %w", op, ErrUnsupported)
		}
	case "serve":
		p.Req, err = reqIntAttr(attrs, "req")
		if err == nil {
			p.P, err = reqIntAttr(attrs, "P")
		}
		if err == nil {
			p.Ctx, err = reqIntAttr(attrs, "ctx")
		}
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		if p.Req < 0 || p.P <= 0 || p.Ctx < p.P {
			return parsedOp{}, fmt.Errorf("stepplan: invalid serve attributes in %q: %w", op, ErrUnsupported)
		}
	case "collective":
		gen, err := reqUint64Attr(attrs, "gen")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		rank, err := reqIntAttr(attrs, "rank")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		world, err := reqIntAttr(attrs, "world")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		count, err := reqUint64Attr(attrs, "count")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		inplace, err := reqIntAttr(attrs, "inplace")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		stream, err := reqUint64Attr(attrs, "stream")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		tok, err := reqUint64Attr(attrs, "token")
		if err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: parse %q: %w", op, err)
		}
		intent := egraph.CollectiveIntent{
			Communicator: attrs["comm"],
			Generation:   gen,
			Rank:         rank,
			WorldSize:    world,
			Operation:    attrs["op"],
			DType:        attrs["dtype"],
			Count:        count,
			InPlace:      inplace != 0,
			Stream:       stream,
			EffectToken:  tok,
		}
		if err := intent.Validate(); err != nil {
			return parsedOp{}, fmt.Errorf("stepplan: invalid collective in %q: %w", op, errors.Join(err, ErrUnsupported))
		}
		p.Collective = intent
	default:
		return parsedOp{}, fmt.Errorf("stepplan: unknown operator %q: %w", op, ErrUnsupported)
	}
	return p, nil
}

func parseKVAttrs(s string) (map[string]string, error) {
	if s == "" {
		return nil, fmt.Errorf("empty attribute list: %w", ErrUnsupported)
	}
	parts := strings.FieldsFunc(s, func(r rune) bool {
		return r == ':' || r == ','
	})
	if len(parts) == 0 {
		return nil, fmt.Errorf("empty attribute list: %w", ErrUnsupported)
	}
	out := make(map[string]string, len(parts))
	for _, part := range parts {
		k, v, ok := strings.Cut(part, "=")
		if !ok || k == "" || v == "" {
			return nil, fmt.Errorf("malformed attribute %q: %w", part, ErrUnsupported)
		}
		if _, dup := out[k]; dup {
			return nil, fmt.Errorf("duplicate attribute %q: %w", k, ErrUnsupported)
		}
		out[k] = v
	}
	return out, nil
}

func reqIntAttr(attrs map[string]string, key string) (int, error) {
	v, ok := attrs[key]
	if !ok {
		return 0, fmt.Errorf("missing attribute %q: %w", key, ErrUnsupported)
	}
	n, err := strconv.Atoi(v)
	if err != nil {
		return 0, fmt.Errorf("attribute %q=%q: %w", key, v, errors.Join(err, ErrUnsupported))
	}
	return n, nil
}

func reqUint64Attr(attrs map[string]string, key string) (uint64, error) {
	v, ok := attrs[key]
	if !ok {
		return 0, fmt.Errorf("missing attribute %q: %w", key, ErrUnsupported)
	}
	n, err := strconv.ParseUint(v, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("attribute %q=%q: %w", key, v, errors.Join(err, ErrUnsupported))
	}
	return n, nil
}
