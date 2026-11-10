package qualify

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// DecodeAttentionTolerance bounds a [DecodeAttentionReceipt]'s
// WorstHeadErr: the output is BF16 (relative error 2⁻⁹ per value) and
// accumulates in FP32.
const DecodeAttentionTolerance = 4e-3

// A DecodeAttentionReceipt is the host qualification of one
// [cudalower.DecodeAttention] launch: the split the cost model picked for
// the step, its modeled device time, and how far the emulated kernel run
// with that split is from a float64 reference.
type DecodeAttentionReceipt struct {
	Name      string
	Variant   cudalower.AttentionVariant
	Plan      cudalower.DecodePlan
	Signature string // Plan.Signature(Name), with the kernel's variant paths

	// WorstHeadErr is the largest relative L2 error of one (request,
	// query head) output row against [cudalower.DecodeAttention.Reference],
	// NaN if the kernel left any output unwritten.
	WorstHeadErr float64
}

// Passed reports whether the launch has a plan and its output is within
// [DecodeAttentionTolerance] of the reference.
func (r DecodeAttentionReceipt) Passed() bool {
	return r.Plan.Splits > 0 && r.Plan.PredictedNs > 0 && r.WorstHeadErr <= DecodeAttentionTolerance
}

// SpanAttributes returns the attributes a span of the launch carries, so
// its measured duration can be set against the model's: egraph.plan_name,
// egraph.plan_signature and egraph.predicted_ns, in the types llama-infer's
// egraph spans use.
func (r DecodeAttentionReceipt) SpanAttributes() map[string]any {
	return map[string]any{
		"egraph.plan_name":      r.Name,
		"egraph.plan_signature": r.Signature,
		"egraph.predicted_ns":   int64(math.Round(r.Plan.PredictedNs)),
	}
}

// QualifyDecodeAttention plans a decode step of a for a layer of variant av
// over requests of seqlens tokens on cfg's device, runs the kernel with the
// plan's split on
// [cudahostemu] over random BF16 inputs, and compares it with the float64
// reference. An error means a cannot serve av
// ([cudalower.DecodeAttention.CheckVariant]) or the plan or the emulation
// failed, not that the output was wrong; see [DecodeAttentionReceipt.Passed].
//
// It does not run [cudahostemu.CheckHazards]: the kernel reads shared
// memory through plain pointers, which the hazard checker does not see.
// The emulator's cp.async model, which lands a copy's data only at the
// issuing thread's wait, makes a missing barrier show in the output
// instead.
func QualifyDecodeAttention(ctx context.Context, a cudalower.DecodeAttention, av cudalower.AttentionVariant, seqlens []int32, cfg cudalower.CostConfig) (*DecodeAttentionReceipt, error) {
	if err := a.CheckVariant(av); err != nil {
		return nil, fmt.Errorf("qualify: %w", err)
	}
	src, err := a.Source()
	if err != nil {
		return nil, err
	}
	return qualifyDecodeAttention(ctx, a, av, src, seqlens, cfg)
}

// qualifyDecodeAttention is QualifyDecodeAttention on src, a's source
// (with [cudalower.Prelude] and launcher) or a mutant of it.
func qualifyDecodeAttention(ctx context.Context, a cudalower.DecodeAttention, av cudalower.AttentionVariant, src string, seqlens []int32, cfg cudalower.CostConfig) (*DecodeAttentionReceipt, error) {
	keys := make([]int32, len(seqlens))
	for i, n := range seqlens {
		keys[i] = n
		if av.Window > 0 {
			keys[i] = min(n, int32(av.Window))
		}
	}
	p, err := a.Plan(keys, cfg)
	if err != nil {
		return nil, fmt.Errorf("qualify decode attention: %w", err)
	}
	batch := len(seqlens)
	maxPages := 0
	for _, n := range seqlens {
		maxPages = max(maxPages, (int(n)+a.PageSize-1)/a.PageSize)
	}
	// Request b's page i is block i·batch+b, so requests interleave.
	table := make([]int32, batch*maxPages)
	for b := range batch {
		for i := range maxPages {
			table[b*maxPages+i] = int32(i*batch + b)
		}
	}
	r := rand.New(rand.NewPCG(71, uint64(batch)))
	rnd := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = cudadtype.BF16frombits(cudadtype.BF16bits(float32(r.NormFloat64())))
		}
		return v
	}
	q := rnd(batch * a.NumHeads * a.HeadDim)
	kv := batch * maxPages * a.PageSize * a.KVHeads * a.HeadDim
	k, v := rnd(kv), rnd(kv)
	var sinks []float32
	if av.Sinks {
		sinks = rnd(a.NumHeads)
	}
	want, err := a.Reference(q, k, v, table, maxPages, seqlens, av, sinks)
	if err != nil {
		return nil, fmt.Errorf("qualify decode attention: %w", err)
	}
	ws := cudahostemu.Poison(a.WorkspaceBytes(batch, p.Splits))
	clear(ws[:4*batch*a.KVHeads])

	variantArg := ""
	if a.Variants != 0 {
		variantArg = " " + av.CInit("sinks") + ","
	}
	dir, err := os.MkdirTemp("", "qualify-decode-attn-*")
	if err != nil {
		return nil, fmt.Errorf("qualify decode attention: %w", err)
	}
	defer os.RemoveAll(dir)
	res, err := cudahostemu.Run(ctx, dir, cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("%s_launch(%d, %d, q, k_cache, v_cache, block_table, %d, seqlens, %d,%s out, ws, nullptr)",
			a.Name, batch, p.Splits, maxPages, p.Chunk, variantArg),
		Buffers: []cudahostemu.Buffer{
			{Name: "q", CType: "uint16_t", Data: bf16Bytes(q)},
			{Name: "k_cache", CType: "uint16_t", Data: bf16Bytes(k)},
			{Name: "v_cache", CType: "uint16_t", Data: bf16Bytes(v)},
			{Name: "block_table", CType: "int32_t", Data: int32Bytes(table)},
			{Name: "seqlens", CType: "int32_t", Data: int32Bytes(seqlens)},
			{Name: "sinks", CType: "float", Data: f32Bytes(append(sinks, 0))},
			{Name: "out", CType: "uint16_t", Data: cudahostemu.Poison(2 * len(q))},
			{Name: "ws", CType: "unsigned char", Data: ws},
		},
	})
	if err != nil {
		return nil, fmt.Errorf("qualify decode attention %s: %w", a.Name, err)
	}
	if !bytes.Equal(res["ws"][:4*batch*a.KVHeads], make([]byte, 4*batch*a.KVHeads)) {
		return nil, fmt.Errorf("qualify decode attention %s: merge counters not zero after launch", a.Name)
	}
	out := res["out"]
	worst := 0.0
	for row := 0; row < len(want); row += a.HeadDim {
		var num, den float64
		for i := row; i < row+a.HeadDim; i++ {
			g := float64(cudadtype.BF16frombits(binary.LittleEndian.Uint16(out[2*i:])))
			num += (g - want[i]) * (g - want[i])
			den += want[i] * want[i]
		}
		e := math.Sqrt(num / den)
		if math.IsNaN(e) {
			worst = e
			break
		}
		worst = max(worst, e)
	}
	return &DecodeAttentionReceipt{
		Name:         a.Name,
		Variant:      av,
		Plan:         p,
		Signature:    p.Signature(a.Name),
		WorstHeadErr: worst,
	}, nil
}

func bf16Bytes(v []float32) []byte {
	b := make([]byte, 2*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint16(b[2*i:], cudadtype.BF16bits(f))
	}
	return b
}

func int32Bytes(v []int32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(x))
	}
	return b
}

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}
