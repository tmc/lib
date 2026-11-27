package lower

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	modelfacts "github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// PackedQGatePlan lowers the packed query and output-gate stage of full
// attention. Launches run in order; each launch binds its module parameters
// to buffer names in parameter order.
type PackedQGatePlan struct {
	Inputs      []Tensor
	Weights     []Weight
	Temporaries []Tensor
	Query       Tensor
	Gate        Tensor
	Launches    []PackedQGateLaunch
}

// PackedQGateLaunch describes a Tile IR module launch.
type PackedQGateLaunch struct {
	Module *tileir.Module
	Grid   [3]int
	Args   []string
}

// LowerPackedQGate lowers one physical full-attention layer with a packed
// BF16 Q projection and per-head query RMSNorm. Bind the packed weight in
// checkpoint order: each head's query rows are followed by its gate rows.
// The norm weight uses the Interleave in the returned weight binding.
//
// Supply the cosine and sine tables from [RoPETables] in token/head order.
// Query and Gate both have shape [tokens, heads, headDim] and dtype F32.
// Query uses interleaved rotary columns, matching keys rotated with the
// same convention. Gate contains raw logits in checkpoint order. Compute
// attention in the value column order, then multiply attention output by
// sigmoid(Gate) before the output projection.
func LowerPackedQGate(m *modelfacts.Model, layer, tokens int) (*PackedQGatePlan, error) {
	if m == nil {
		return nil, fmt.Errorf("packed query gate: nil model facts")
	}
	if err := m.Validate(); err != nil {
		return nil, fmt.Errorf("packed query gate: %w", err)
	}
	if layer < 0 || layer >= len(m.Layers) {
		return nil, fmt.Errorf("packed query gate: layer %d outside model", layer)
	}
	f := &m.Layers[layer]
	if f.GatedDeltaNet != nil || !f.Attention.PackedQGate || !f.Attention.OutputGate {
		return nil, fmt.Errorf("packed query gate: layer %d has no packed attention gate", layer)
	}
	if m.Weights != "bf16" || m.WeightFormat != nil || f.Q.Bias != "" || f.QKNorm == nil || f.RoPE == nil {
		return nil, fmt.Errorf("packed query gate: requires an unbiased BF16 packed projection, query RMSNorm and RoPE")
	}
	h, d := f.Heads, f.HeadDim
	if d < 2 || d > maxLanes || d&(d-1) != 0 || d%64 != 0 ||
		h > math.MaxInt32/(2*d) || tokens <= 0 || tokens > math.MaxInt32/h {
		return nil, fmt.Errorf("packed query gate: unsupported shape tokens=%d heads=%d headDim=%d", tokens, h, d)
	}
	rot := f.RoPE.RotaryDim
	if rot <= 0 || rot > d || rot%2 != 0 {
		return nil, fmt.Errorf("packed query gate: invalid rotary width %d", rot)
	}

	gainOrder := Interleave{}
	if !f.RoPE.Interleaved {
		gainOrder = Interleave{HeadDim: d, RotaryDim: rot}
	}
	rows := tokens * h
	input := Tensor{Name: "attn_norm", DType: BF16, Shape: []int{tokens, m.Hidden}}
	packed := Tensor{Name: "q_gate_packed", DType: F32, Shape: []int{tokens, h, 2 * d}}
	q := Tensor{Name: "q_extracted", DType: F32, Shape: []int{rows, d}}
	query := Tensor{Name: "q_rope", DType: F32, Shape: []int{tokens, h, d}}
	gate := Tensor{Name: "q_gate_logits", DType: F32, Shape: []int{tokens, h, d}}
	cos := Tensor{Name: "rope_cos_q", DType: F32, Shape: []int{rows, d}}
	sin := Tensor{Name: "rope_sin_q", DType: F32, Shape: []int{rows, d}}
	weight := Weight{Name: f.Q.Weight, Leaf: "q_gate_weight", DType: BF16, Shape: []int{2 * h * d, m.Hidden}}
	gain := Weight{Name: f.QKNorm.Q.Weight, Leaf: "q_norm_weight", DType: BF16, Shape: []int{d}, Interleave: gainOrder}

	proj := PlanKernel{M: tokens, Args: []string{input.Name, weight.Leaf, packed.Name}}
	if tokens <= 16 {
		proj.GEMM = &SkinnyGEMM{Name: "q_gate_projection", MaxM: tokens, N: 2 * h * d, K: m.Hidden, Weight: WeightBF16, Out: F32}
	} else {
		proj.Tile = &TileGEMM{Name: "q_gate_projection", N: 2 * h * d, K: m.Hidden, Weight: WeightBF16, Out: F32}
	}
	project, err := LowerTileIR(proj)
	if err != nil {
		return nil, err
	}
	grid, err := proj.TileIRGrid()
	if err != nil {
		return nil, err
	}
	extract, err := lowerPackedQGateExtract(d, gainOrder)
	if err != nil {
		return nil, err
	}

	if f.QKNorm.Q.DType != "" && f.QKNorm.Q.DType != "bf16" {
		return nil, fmt.Errorf("packed query gate: requires BF16 query norm weights")
	}
	eps := float32(f.QKNorm.Q.Eps)
	offset := float32(f.QKNorm.Q.Offset)
	if eps <= 0 || math.IsInf(float64(eps), 0) || math.IsInf(float64(offset), 0) || math.IsNaN(float64(offset)) {
		return nil, fmt.Errorf("packed query gate: invalid F32 query RMSNorm")
	}
	body := fmt.Sprintf("(mul (mul $0 (rsqrt (add (div $1 %d) %s))) (add $2 %s))",
		d, strconv.FormatFloat(float64(eps), 'g', -1, 32), strconv.FormatFloat(float64(offset), 'g', -1, 32))
	norm, err := ParseLambda(body)
	if err != nil {
		return nil, fmt.Errorf("packed query gate: query RMSNorm: %w", err)
	}
	rotate, err := LowerTileIR(PlanKernel{Rows: rows, Row: &RowKernel{
		Name: "q_gate_norm_rope", D: d,
		Inputs: []RowTensor{
			{Name: q.Name, DType: F32, Kind: RowData},
			{Name: gain.Leaf, DType: BF16, Kind: ColVector},
			{Name: cos.Name, DType: F32, Kind: RowData},
			{Name: sin.Name, DType: F32, Kind: RowData},
		},
		Outputs: []RowTensor{{Name: query.Name, DType: F32, Kind: RowData, Value: "rotated"}},
		Values: []RowValue{
			{Name: "norm_sum", Args: []string{q.Name}, Reduce: "sum", Body: MustLambda("(mul $0 $0)")},
			{Name: "normed", Args: []string{q.Name, "norm_sum", gain.Leaf}, Body: norm},
			{Name: "rotated", Args: []string{"normed", "rope_cos_q", "~normed", "sgn", "rope_sin_q"},
				Body: MustLambda("(add (mul $0 $1) (mul (mul $2 $3) $4))")},
		},
	}})
	if err != nil {
		return nil, err
	}
	rotateArgs := make([]string, 0, len(rotate.Functions[0].Params))
	for _, p := range rotate.Functions[0].Params {
		rotateArgs = append(rotateArgs, strings.TrimPrefix(p.Name, "%"))
	}
	return &PackedQGatePlan{
		Inputs: []Tensor{input, cos, sin}, Weights: []Weight{weight, gain}, Temporaries: []Tensor{packed, q},
		Query: query, Gate: gate,
		Launches: []PackedQGateLaunch{
			{Module: project, Grid: grid, Args: proj.Args},
			{Module: extract, Grid: [3]int{rows, 1, 1}, Args: []string{packed.Name, q.Name, gate.Name}},
			{Module: rotate, Grid: [3]int{rows, 1, 1}, Args: rotateArgs},
		},
	}, nil
}

func lowerPackedQGateExtract(d int, interleave Interleave) (*tileir.Module, error) {
	var b tilebuild.Builder
	lanes := []int64{int64(d)}
	wide := tileir.NewTile(lanes, tileir.Int64)
	constant := func(name string, v int) string { return b.ConstI64(name, int64(v), lanes) }
	row, _, _ := b.BlockID()
	row = b.ExtendU64(b.Reshape(row, tileir.NewTile([]int64{1}, tileir.Int32)), []int64{1})
	row = b.Broadcast(row, wide)
	col := b.Iota(int64(d))
	cols := constant("head_dim", d)
	offset := b.BinaryI("muli", row, cols, wide)
	start := b.BinaryI("addi", offset, offset, wide)
	dest := b.BinaryI("addi", offset, col, wide)
	qCol := col
	if rotary := interleave.RotaryDim; rotary != 0 {
		two := constant("two", 2)
		parity := b.RemI(col, two, false, wide)
		half := b.BinaryI("muli", parity, constant("rotary_half", rotary/2), wide)
		swizzle := b.BinaryI("addi", b.DivI(col, two, false, wide), half, wide)
		qCol = b.Select(b.CmpI("less_than", col, constant("rotary_dim", rotary), false, lanes), swizzle, col, wide)
	}
	qIdx := b.BinaryI("addi", start, qCol, wide)
	gIdx := b.BinaryI("addi", b.BinaryI("addi", start, cols, wide), col, wide)
	query, tok := b.Load(b.OffsetPtr("%packed", qIdx, lanes), b.MakeToken(), lanes)
	gate, tok := b.Load(b.OffsetPtr("%packed", gIdx, lanes), tok, lanes)
	tok = b.Store(b.OffsetPtr("%query", dest, lanes), query, tok)
	b.Store(b.OffsetPtr("%gate", dest, lanes), gate, tok)
	b.Return()

	f32ptr := ptrOf(tileir.Float32)
	mod := &tileir.Module{Name: "q_gate_extract_module", Functions: []*tileir.Function{{
		Name: "q_gate_extract", Entry: true,
		Params: []*tileir.Param{
			tilebuild.Param("%packed", f32ptr), tilebuild.Param("%query", f32ptr), tilebuild.Param("%gate", f32ptr),
		},
		Operations: b.Ops(),
	}}}
	return mod, mod.CheckOpTable()
}
