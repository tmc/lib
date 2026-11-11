package cudalower

import (
	"fmt"
	"reflect"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph"
)

// OpRawRouteG1 denotes the explicit original raw-route GEMM1 operation. Its
// output is BF16[M*8,4096], defined ONLY at p=token*8+slot for local experts.
// Nonlocal rows are unspecified. It is not a dense sorted-row Tile operation.
// Ordinary Compile/Eval/row fusion deliberately do not accept this operator.
const OpRawRouteG1 = "moe8_raw_route_g1_cfg6"

// RawRouteG1 is the finite original-G1 source-enrolled IR payload. Producer describes
// original input/output buffer contracts, not authenticated live device data.
// The output Inter is a write binding, not an input Tensor child.
type RawRouteG1 struct {
	Kernel   MMACfg6
	Producer MMACfg6RawProducer
}

func cloneCfg6Producer(p MMACfg6RawProducer) MMACfg6RawProducer {
	p.Hidden.Shape = slices.Clone(p.Hidden.Shape)
	p.RawTopKIDs.Shape = slices.Clone(p.RawTopKIDs.Shape)
	p.Packed.Shape = slices.Clone(p.Packed.Shape)
	p.GlobalScales.Shape = slices.Clone(p.GlobalScales.Shape)
	p.Inter.Shape = slices.Clone(p.Inter.Shape)
	return p
}

func rawCfg6Inputs(p MMACfg6RawProducer) []Tensor {
	return []Tensor{p.Hidden, p.RawTopKIDs, p.Packed, p.GlobalScales}
}

// RawRouteMMACfg6 adds an explicit source-level raw operation to the existing
// e-graph. This opt-in lowering point supports the finite original-G1 G1 recipes;
// it does not reinterpret grouped offsets/rows or promote a default schedule.
func (b *Builder) RawRouteMMACfg6(k MMACfg6, p MMACfg6RawProducer) (egraph.Id, error) {
	if b == nil || b.G == nil {
		return 0, fmt.Errorf("raw cfg6 IR: builder graph required")
	}
	if _, err := k.Plan(p); err != nil {
		return 0, fmt.Errorf("raw cfg6 IR: %w", err)
	}
	p = cloneCfg6Producer(p)
	var children []egraph.Id
	for _, t := range rawCfg6Inputs(p) {
		id, err := b.G.AddChecked(egraph.ENode{Op: "t:" + t.Name, Data: t})
		if err != nil {
			return 0, fmt.Errorf("raw cfg6 IR input: %w", err)
		}
		children = append(children, id)
	}
	return b.G.AddChecked(egraph.ENode{Op: OpRawRouteG1, Data: RawRouteG1{Kernel: k, Producer: p}, Children: children})
}

// RawMMACfg6Lowering retains a validated extracted raw operation. Its private
// payload prevents later caller slice edits from rewriting the source binding.
// Source emission is not native admission or a measured extraction cost.
type RawMMACfg6Lowering struct {
	term   RawRouteG1
	class  egraph.Id
	origin string
}

// RawMMACfg6Info is source provenance for this single lowering point.
type RawMMACfg6Info struct {
	Class                                   egraph.Id
	Origin, ABI, PrimitiveSourceSHA256      string
	Measurement, Selection, DefinedRows     string
	ConfigureEntry, LaunchEntry, BoundEntry string
	Packing, OriginContractSHA256           string
	GlobalScaleMultiplier                   int
	Tokens, LocalStart                      int
	Inputs                                  []Tensor
	Output                                  Tensor
	Arguments                               []string
}

// Info returns a detached source/ABI description, not a performance result.
func (l *RawMMACfg6Lowering) Info() (RawMMACfg6Info, error) {
	if l == nil {
		return RawMMACfg6Info{}, fmt.Errorf("raw cfg6 IR: lowering required")
	}
	p := cloneCfg6Producer(l.term.Producer)
	plan, err := l.term.Kernel.Plan(p)
	if err != nil {
		return RawMMACfg6Info{}, err
	}
	selection := "EXPLICIT_CFG6_G1_ONLY_NO_DEFAULT_PROMOTION"
	if l.term.Kernel.Schedule == MMACfg12HandSchedule() {
		selection = "EXPLICIT_M32_CFG12_G1_ONLY_G2_CFG23_NOT_SUPPLIED"
	} else if cfg, m, g2 := smallG1Case(l.term.Kernel.Schedule); m != 0 {
		selection = fmt.Sprintf("EXPLICIT_M%d_CFG%d_G1_ONLY_G2_CFG%d_NOT_SUPPLIED", m, cfg, g2)
	}
	return RawMMACfg6Info{Class: l.class, Origin: l.origin, ABI: plan.ABI,
		PrimitiveSourceSHA256: plan.SourceSHA256, Measurement: "UNMEASURED",
		ConfigureEntry: l.term.Kernel.Name + "_configure", LaunchEntry: l.term.Kernel.Name + "_launch", BoundEntry: l.term.Kernel.Name + "_raw_ir_run",
		Packing: p.Packing, OriginContractSHA256: p.OriginContractSHA256, GlobalScaleMultiplier: p.GlobalScaleMultiplier,
		Selection:   selection,
		DefinedRows: "p=token*8+slot for raw_topk_ids[p] in [local_start,local_start+32); nonlocal unspecified",
		Tokens:      p.Tokens, LocalStart: p.LocalStart, Inputs: rawCfg6Inputs(p), Output: p.Inter,
		Arguments: slices.Clone(plan.Arguments)}, nil
}

// LowerRawMMACfg6 lowers an extracted explicit raw op to the accepted source
// primitive. Only original Tensor leaves are supported at this boundary.
// Shape/name/tag contracts do not authenticate their live contents or origin.
func LowerRawMMACfg6(e *egraph.Expr) (*RawMMACfg6Lowering, error) {
	if e == nil || e.Op != OpRawRouteG1 || len(e.Children) != 4 {
		return nil, fmt.Errorf("raw cfg6 IR: explicit four-input raw operation required")
	}
	t, ok := e.Data.(RawRouteG1)
	if !ok {
		return nil, fmt.Errorf("raw cfg6 IR: typed source contract required")
	}
	if _, err := t.Kernel.Plan(t.Producer); err != nil {
		return nil, fmt.Errorf("raw cfg6 IR: %w", err)
	}
	for i, want := range rawCfg6Inputs(t.Producer) {
		child := e.Children[i]
		if child == nil || child.Op != "t:"+want.Name || len(child.Children) != 0 || !reflect.DeepEqual(child.Data, want) {
			return nil, fmt.Errorf("raw cfg6 IR: original leaf %d differs; sorted/computed route input unsupported", i)
		}
	}
	t.Producer = cloneCfg6Producer(t.Producer)
	return &RawMMACfg6Lowering{term: t, class: e.Class, origin: e.Origin}, nil
}

// ExtractRawMMACfg6 uses the existing extractor with AST-size ordering only.
// It rejects mixed/ambiguous e-classes rather than ranking another algorithm
// by an invented time/counter penalty. No new global rewrite or cost is added.
func ExtractRawMMACfg6(g *egraph.EGraph, root egraph.Id) (*RawMMACfg6Lowering, error) {
	class := g.Class(root)
	if class == nil || len(class.Nodes) != 1 || class.Nodes[0].Op != OpRawRouteG1 {
		return nil, fmt.Errorf("raw cfg6 IR: one explicit raw root required")
	}
	for _, id := range class.Nodes[0].Children {
		child := g.Class(id)
		if child == nil || len(child.Nodes) != 1 || len(child.Nodes[0].Children) != 0 {
			return nil, fmt.Errorf("raw cfg6 IR: ambiguous/computed input class unsupported")
		}
	}
	e, _, err := egraph.ExtractBest(g, root, egraph.AstSizeCost{})
	if err != nil {
		return nil, fmt.Errorf("raw cfg6 IR extract: %w", err)
	}
	return LowerRawMMACfg6(e)
}

// Geometry validates DECLARED fresh actual-SM/fit inputs only. It does not
// query occupancy, transfer data, configure a kernel or launch a GPU.
func (l *RawMMACfg6Lowering) Geometry(actualSMs, freshFitPer int) (MMACfg6Geometry, error) {
	if l == nil {
		return MMACfg6Geometry{}, fmt.Errorf("raw cfg6 IR: lowering required")
	}
	return l.term.Kernel.Geometry(l.term.Producer.Tokens, actualSMs, freshFitPer)
}

// Source emits the unchanged accepted primitive plus a source-bound raw call
// adapter. Configure stays a separate outside-capture operation. All original
// M/local_start, SM/fit/byte and stream arguments are forwarded, not invented.
// The native owner must join configure facts to this actual module/function.
func (l *RawMMACfg6Lowering) Source() (string, error) {
	if l == nil {
		return "", fmt.Errorf("raw cfg6 IR: lowering required")
	}
	if _, err := l.Info(); err != nil {
		return "", err
	}
	k, p := l.term.Kernel, l.term.Producer
	source, err := k.Source()
	if err != nil {
		return "", err
	}
	var out strings.Builder
	out.WriteString(source)
	// Fixed formal names keep caller buffer labels out of C++ identifiers.
	fmt.Fprintf(&out, `
// Explicit raw-route IR binding; nonlocal inter rows remain unspecified.
extern "C" cudaError_t %s_raw_ir_run(const uint8_t* packed_SRC16_4608,
    const float* global_scales_times256, const __nv_bfloat16* X,
    const int* raw_topk_ids, int original_M, int local_start, __nv_bfloat16* inter,
    int actual_sms, int fresh_fit_per, size_t configured_bytes, cudaStream_t stream) {
  if (original_M != %d || local_start != %d) return cudaErrorInvalidValue;
  return %s_launch(packed_SRC16_4608, global_scales_times256, X, raw_topk_ids,
                   original_M, local_start, inter, actual_sms, fresh_fit_per, configured_bytes, stream);
}
`, k.Name, p.Tokens, p.LocalStart, k.Name)
	return out.String(), nil
}
