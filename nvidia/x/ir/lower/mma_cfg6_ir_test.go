package lower_test

import (
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

func rawIRInputs() cudalower.MMACfg6RawProducer {
	return cudalower.MMACfg6RawProducer{ABI: cudalower.MMACfg6RawABI,
		OriginContractSHA256: "0ff942dc4e3b1e234d34e9b4c9e21bdcf17767784c38aadc57839d28a2d616e9",
		Packing:              cudalower.MMACfg6PackingTag, GlobalScaleMultiplier: 256, Tokens: 128,
		Hidden:       cudalower.Tensor{Name: "x", DType: cudalower.BF16, Shape: []int{128, 4096}},
		RawTopKIDs:   cudalower.Tensor{Name: "raw_ids", DType: cudalower.I32, Shape: []int{128, 8}},
		Packed:       cudalower.Tensor{Name: "w13_src16", DType: cudalower.U8, Shape: []int{32, 256, 16, 4608}},
		GlobalScales: cudalower.Tensor{Name: "gs_times256", DType: cudalower.F32, Shape: []int{32}},
		Inter:        cudalower.Tensor{Name: "inter_pairs", DType: cudalower.BF16, Shape: []int{1024, 4096}}}
}

func rawIRKernel() cudalower.MMACfg6 {
	return cudalower.MMACfg6{Name: "cfg6_raw_g1", Schedule: cudalower.MMACfg6HandSchedule(), FastScales: true}
}

func rawIRGraph(t *testing.T) (*cudalower.Builder, egraph.Id) {
	t.Helper()
	b := cudalower.NewBuilder()
	id, err := b.RawRouteMMACfg6(rawIRKernel(), rawIRInputs())
	if err != nil {
		t.Fatal(err)
	}
	return b, id
}

func TestRawRouteMMACfg6ExtractLowerSource(t *testing.T) {
	b, root := rawIRGraph(t)
	lower, err := cudalower.ExtractRawMMACfg6(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	info, err := lower.Info()
	if err != nil {
		t.Fatal(err)
	}
	if info.Class != b.G.Find(root) || info.Origin != "input" || info.Tokens != 128 || info.LocalStart != 0 || info.Measurement != "UNMEASURED" || !reflect.DeepEqual(info.Output, rawIRInputs().Inter) || len(info.Inputs) != 4 {
		t.Fatalf("lost original producer: %+v", info)
	}
	if info.PrimitiveSourceSHA256 != "69b112198dd50e3204d6857f290c7e7d2ce1f3966a5cddc066c00a76f2dcd1a1" {
		t.Fatalf("accepted primitive changed: %s", info.PrimitiveSourceSHA256)
	}
	source, err := lower.Source()
	if err != nil {
		t.Fatal(err)
	}
	primitive, _ := rawIRKernel().Source()
	if !strings.HasPrefix(source, primitive) || !strings.Contains(source, "original_M != 128 || local_start != 0") || !strings.Contains(source, "original_M, local_start, inter, actual_sms, fresh_fit_per, configured_bytes, stream") {
		t.Fatal("source primitive/scalar binding changed")
	}
	if !strings.Contains(info.DefinedRows, "nonlocal unspecified") || !strings.Contains(source, "nonlocal inter rows remain unspecified") {
		t.Fatal("partial output was silently made dense")
	}
	if _, err := cudalower.Compile(mustExtractRaw(t, b.G, root), "ordinary", cudalower.BF16); err == nil {
		t.Fatal("ordinary compiler silently accepted raw partial output")
	}
}

func mustExtractRaw(t *testing.T, g *egraph.EGraph, root egraph.Id) *egraph.Expr {
	t.Helper()
	e, _, err := egraph.ExtractBest(g, root, egraph.AstSizeCost{})
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func TestRawRouteMMACfg6OriginalShapeAndScalarLimits(t *testing.T) {
	for _, m := range []int{65, 128, 256, 8192} {
		t.Run(fmt.Sprint(m), func(t *testing.T) {
			p := rawIRInputs()
			p.Tokens, p.Hidden.Shape[0], p.RawTopKIDs.Shape[0], p.Inter.Shape[0] = m, m, m, m*8
			b := cudalower.NewBuilder()
			root, err := b.RawRouteMMACfg6(rawIRKernel(), p)
			if err != nil {
				t.Fatal(err)
			}
			l, err := cudalower.ExtractRawMMACfg6(b.G, root)
			if err != nil {
				t.Fatal(err)
			}
			geometry, err := l.Geometry(132, 1) // DECLARED CPU inputs, not observed occupancy.
			if err != nil || geometry.Tokens != m || geometry.Block != [3]int{160, 1, 1} || geometry.DynamicSharedBytes != 69632+m*16 {
				t.Fatalf("original M lost: %+v %v", geometry, err)
			}
			if _, err := l.Geometry(0, 1); err == nil {
				t.Fatal("missing actual SM fact accepted")
			}
		})
	}
}

func TestRawRouteMMACfg6RejectForeignContractsBeforeEnrollment(t *testing.T) {
	for _, kind := range []string{"sorted", "source", "packing", "scale", "local", "M64", "M8193", "ids_flat", "ids_dtype", "inter_sorted", "alias", "G2", "P2"} {
		t.Run(kind, func(t *testing.T) {
			p, k := rawIRInputs(), rawIRKernel()
			switch kind {
			case "sorted":
				p.ABI = "expert-sorted-rows"
			case "source":
				p.OriginContractSHA256 = strings.Repeat("0", 64)
			case "packing":
				p.Packing = cudalower.MMACfg6RawABI
			case "scale":
				p.GlobalScaleMultiplier = 1
			case "local":
				p.LocalStart = 32
			case "M64":
				p.Tokens = 64
			case "M8193":
				p.Tokens = 8193
			case "ids_flat":
				p.RawTopKIDs.Shape = []int{1024}
			case "ids_dtype":
				p.RawTopKIDs.DType = cudalower.F32
			case "inter_sorted":
				p.Inter.Shape[0] = 128
			case "alias":
				p.Inter.Name = p.Hidden.Name
			case "G2":
				k.Schedule.GEMM = 2
			case "P2":
				k.Schedule.ProducerWarps = 2
			}
			b := cudalower.NewBuilder()
			if _, err := b.RawRouteMMACfg6(k, p); err == nil {
				t.Fatal("foreign producer/schedule accepted")
			}
			classes, nodes := b.G.Size()
			if classes != 0 || nodes != 0 {
				t.Fatal("invalid contract partially enrolled")
			}
		})
	}
}

func TestRawRouteMMACfg6ReservedNamesUseAcceptedDependency(t *testing.T) {
	for _, name := range []string{"original_M", "local_start", "actual_sms", "fresh_fit_per", "configured_bytes", "stream"} {
		for _, role := range []string{"x", "ids", "packed", "scales", "inter"} {
			t.Run(role+"/"+name, func(t *testing.T) {
				p := rawIRInputs()
				switch role {
				case "x":
					p.Hidden.Name = name
				case "ids":
					p.RawTopKIDs.Name = name
				case "packed":
					p.Packed.Name = name
				case "scales":
					p.GlobalScales.Name = name
				case "inter":
					p.Inter.Name = name
				}
				if _, err := cudalower.NewBuilder().RawRouteMMACfg6(rawIRKernel(), p); err == nil {
					t.Fatal("accepted dependency's reserved namespace check bypassed")
				}
			})
		}
	}
}

func TestRawRouteMMACfg6DetachedPayloadAndInfo(t *testing.T) {
	p := rawIRInputs()
	b := cudalower.NewBuilder()
	id, err := b.RawRouteMMACfg6(rawIRKernel(), p)
	if err != nil {
		t.Fatal(err)
	}
	p.Hidden.Shape[0] = 1
	l, err := cudalower.ExtractRawMMACfg6(b.G, id)
	if err != nil {
		t.Fatal(err)
	}
	info, _ := l.Info()
	info.Inputs[0].Shape[0], info.Output.Shape[0], info.Arguments[0] = 1, 1, "wrong"
	fresh, _ := l.Info()
	if fresh.Inputs[0].Shape[0] != 128 || fresh.Output.Shape[0] != 1024 || fresh.Arguments[0] != "w13_src16" {
		t.Fatal("caller rewrote lowering")
	}
}

func TestRawRouteMMACfg6MalformedAndAmbiguousExprsReject(t *testing.T) {
	for _, kind := range []string{"nil", "ordinary", "payload", "arity", "sorted_child", "wrong_leaf", "computed_child"} {
		t.Run(kind, func(t *testing.T) {
			b, id := rawIRGraph(t)
			e := mustExtractRaw(t, b.G, id)
			switch kind {
			case "nil":
				e = nil
			case "ordinary":
				e.Op = cudalower.OpGroupedGEMMGLU
			case "payload":
				e.Data = nil
			case "arity":
				e.Children = e.Children[:3]
			case "sorted_child":
				e.Children[1].Op = cudalower.OpAlignRows
			case "wrong_leaf":
				e.Children[1].Data = e.Children[0].Data
			case "computed_child":
				e.Children[1].Children = []*egraph.Expr{{Op: "hidden"}}
			}
			if _, err := cudalower.LowerRawMMACfg6(e); err == nil {
				t.Fatal("malformed source operation accepted")
			}
		})
	}
	b, id := rawIRGraph(t)
	other := b.Input("other", cudalower.BF16, 1024, 4096)
	b.G.Union(id, other)
	b.G.Rebuild()
	if _, err := cudalower.ExtractRawMMACfg6(b.G, id); err == nil {
		t.Fatal("mixed root e-class ranked as raw")
	}
	b, id = rawIRGraph(t)
	root := b.G.Class(id)
	alias := b.Input("alias", cudalower.I32, 128, 8)
	b.G.Union(root.Nodes[0].Children[1], alias)
	b.G.Rebuild()
	if _, err := cudalower.ExtractRawMMACfg6(b.G, id); err == nil {
		t.Fatal("ambiguous route input accepted")
	}
}

func exampleRawLowering() *cudalower.RawMMACfg6Lowering {
	b := cudalower.NewBuilder()
	id, err := b.RawRouteMMACfg6(rawIRKernel(), rawIRInputs())
	if err != nil {
		panic(err)
	}
	l, err := cudalower.ExtractRawMMACfg6(b.G, id)
	if err != nil {
		panic(err)
	}
	return l
}

func ExampleRawRouteG1() { fmt.Println(cudalower.OpRawRouteG1) /* Output: moe8_raw_route_g1_cfg6 */ }
func ExampleBuilder_RawRouteMMACfg6() {
	b := cudalower.NewBuilder()
	_, err := b.RawRouteMMACfg6(rawIRKernel(), rawIRInputs())
	fmt.Println(err)
	// Output: <nil>
}
func ExampleExtractRawMMACfg6() {
	info, _ := exampleRawLowering().Info()
	fmt.Println(info.Tokens, info.Output.Shape, info.Measurement)
	// Output: 128 [1024 4096] UNMEASURED
}
func ExampleLowerRawMMACfg6() {
	b := cudalower.NewBuilder()
	id, _ := b.RawRouteMMACfg6(rawIRKernel(), rawIRInputs())
	e, _, _ := egraph.ExtractBest(b.G, id, egraph.AstSizeCost{})
	l, _ := cudalower.LowerRawMMACfg6(e)
	info, _ := l.Info()
	fmt.Println(info.ABI)
	// Output: moe8-v16-cfg6-G1-raw-topk-pairs-v1
}
func ExampleRawMMACfg6Lowering_Info() {
	info, _ := exampleRawLowering().Info()
	fmt.Println(info.LocalStart, len(info.Inputs))
	// Output: 0 4
}
func ExampleRawMMACfg6Lowering_Geometry() {
	g, _ := exampleRawLowering().Geometry(132, 1)
	fmt.Println(g.Block, g.DynamicSharedBytes)
	// Output: [160 1 1] 71680
}
func ExampleRawMMACfg6Lowering_Source() {
	source, _ := exampleRawLowering().Source()
	fmt.Println(strings.Contains(source, "original_M != 128"))
	// Output: true
}
func ExampleRawMMACfg6Info() {
	info, _ := exampleRawLowering().Info()
	fmt.Println(info.Measurement)
	// Output: UNMEASURED
}

func TestRawRouteMMACfg6NilAndZeroReject(t *testing.T) {
	var b *cudalower.Builder
	if _, err := b.RawRouteMMACfg6(rawIRKernel(), rawIRInputs()); err == nil {
		t.Fatal("nil builder accepted")
	}
	if _, err := (&cudalower.Builder{}).RawRouteMMACfg6(rawIRKernel(), rawIRInputs()); err == nil {
		t.Fatal("missing graph accepted")
	}
	if _, err := cudalower.ExtractRawMMACfg6(nil, 0); err == nil {
		t.Fatal("nil graph accepted")
	}
	var l *cudalower.RawMMACfg6Lowering
	if _, err := l.Info(); err == nil {
		t.Fatal("nil Info accepted")
	}
	if _, err := l.Source(); err == nil {
		t.Fatal("nil Source accepted")
	}
	if _, err := l.Geometry(132, 1); err == nil {
		t.Fatal("nil Geometry accepted")
	}
	if _, err := new(cudalower.RawMMACfg6Lowering).Source(); err == nil {
		t.Fatal("zero lowering accepted")
	}
}

func ExampleOpRawRouteG1() {
	fmt.Println(cudalower.OpRawRouteG1)
	// Output: moe8_raw_route_g1_cfg6
}
func ExampleRawMMACfg6Lowering() {
	l := exampleRawLowering()
	info, err := l.Info()
	fmt.Println(info.Tokens, info.Measurement, err)
	// Output: 128 UNMEASURED <nil>
}

func TestRawRouteMMACfg6AllTensorContractsBeforeEnrollment(t *testing.T) {
	for role := 0; role < 5; role++ {
		for _, kind := range []string{"dtype", "shape", "namespace", "stream_alias"} {
			t.Run(fmt.Sprintf("role%d/%s", role, kind), func(t *testing.T) {
				p := rawIRInputs()
				fields := []*cudalower.Tensor{&p.Hidden, &p.RawTopKIDs, &p.Packed, &p.GlobalScales, &p.Inter}
				target := fields[role]
				switch kind {
				case "dtype":
					if target.DType == cudalower.F32 {
						target.DType = cudalower.BF16
					} else {
						target.DType = cudalower.F32
					}
				case "shape":
					target.Shape[0]++
				case "namespace":
					target.Name = "foreign::buffer"
				case "stream_alias":
					target.Name = "stream"
				}
				b := cudalower.NewBuilder()
				if _, err := b.RawRouteMMACfg6(rawIRKernel(), p); err == nil {
					t.Fatal("invalid tensor contract enrolled")
				}
				classes, nodes := b.G.Size()
				if classes != 0 || nodes != 0 {
					t.Fatal("invalid contract partially enrolled")
				}
			})
		}
	}
	b, id := rawIRGraph(t)
	l, err := cudalower.ExtractRawMMACfg6(b.G, id)
	if err != nil {
		t.Fatal(err)
	}
	for _, facts := range [][2]int{{0, 1}, {132, 0}, {-1, 1}, {1, -1}, {2147483647, 2}} {
		if _, err := l.Geometry(facts[0], facts[1]); err == nil {
			t.Fatalf("invalid declared runtime facts accepted: %v", facts)
		}
	}
	k := rawIRKernel()
	k.Name = "foreign::kernel"
	if _, err := cudalower.NewBuilder().RawRouteMMACfg6(k, rawIRInputs()); err == nil {
		t.Fatal("invalid kernel namespace accepted")
	}
}
