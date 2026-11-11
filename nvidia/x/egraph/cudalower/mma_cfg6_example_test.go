package cudalower

import (
	"fmt"
	"strings"
)

func exampleCfg6() MMACfg6 {
	return MMACfg6{Name: "example_cfg6", Schedule: MMACfg6HandSchedule()}
}

func ExampleMMACfg6() {
	g := exampleCfg6()
	fmt.Println(g.Schedule.GEMM, g.Schedule.Units, g.Schedule.ProducerWarps)
	// Output: 1 4 1
}

func ExampleMMACfg6HandSchedule() {
	s := MMACfg6HandSchedule()
	fmt.Println(s.NTN, s.Units, s.KPartitions, s.Stages, s.ProducerWarps)
	// Output: 4 4 1 2 1
}

func ExampleMMACfg6_Source() {
	source, err := exampleCfg6().Source()
	fmt.Println("SOURCE ONLY", err == nil, strings.Contains(source, "cfg.blockDim = dim3(160)"))
	// Output: SOURCE ONLY true true
}

func ExampleMMACfg6_CUDA() {
	source, err := exampleCfg6().CUDA()
	fmt.Println("NOT COMPILED", err == nil, strings.Contains(source, "by_tiles<NTN>(nn, kloop)"))
	// Output: NOT COMPILED true true
}

func ExampleMMACfg6_Launcher() {
	source, err := exampleCfg6().Launcher()
	fmt.Println("NOT EXECUTED", err == nil, strings.Contains(source, "cudaOccupancyMaxActiveBlocksPerMultiprocessor"))
	// Output: NOT EXECUTED true true
}

func ExampleMMACfg6_SourceIdentity() {
	id, err := exampleCfg6().SourceIdentity()
	fmt.Println("UNMEASURED", len(id), err)
	// Output: UNMEASURED 64 <nil>
}

func ExampleMMACfg6_Geometry() {
	// These scalar facts are DECLARED CPU examples, not device observations.
	g, err := exampleCfg6().Geometry(128, 132, 1)
	fmt.Println("DECLARED", g.Grid, g.Block, g.DynamicSharedBytes, err)
	// Output: DECLARED [132 1 1] [160 1 1] 71680 <nil>
}

func ExampleMMACfg6_SharedBytes() {
	n, err := exampleCfg6().SharedBytes(256)
	fmt.Println("DYNAMIC BYTES ONLY", n, err)
	// Output: DYNAMIC BYTES ONLY 73728 <nil>
}

func ExampleMMACfg6_RejectTileBinding() {
	err := exampleCfg6().RejectTileBinding(TileGEMM{Grouped: true, Gather: true})
	fmt.Println("UNSUPPORTED SORTED ABI", err != nil)
	// Output: UNSUPPORTED SORTED ABI true
}

func ExampleRepackNVFP4MMACfg6() {
	// Packing component only: allocate one 32-row, 256-K gate/up unit.
	packed := make([]uint8, 32*256/2)
	scales := make([]uint8, 32*256/16)
	stream, err := RepackNVFP4MMACfg6(packed, scales, 32, 256)
	fmt.Println("COMPONENT ONLY", len(stream.Data), err)
	// Output: COMPONENT ONLY 4608 <nil>
}

func ExampleMMACfg6Packed_Validate() {
	p := make([]uint8, 32*256/2)
	s := make([]uint8, 32*256/16)
	for i := range s {
		s[i] = 0x38
	}
	w, err := RepackNVFP4MMACfg6(p, s, 32, 256)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println("LAYOUT CHECK NOT NATIVE", w.Validate(true))
	// Output: LAYOUT CHECK NOT NATIVE <nil>
}

func ExampleMMACfg6_Plan() {
	// Tensor descriptions allocate no large buffers and authenticate no data.
	p := MMACfg6RawProducer{ABI: MMACfg6RawABI, OriginContractSHA256: "0ff942dc4e3b1e234d34e9b4c9e21bdcf17767784c38aadc57839d28a2d616e9", Packing: MMACfg6PackingTag, GlobalScaleMultiplier: 256, Tokens: 128,
		Hidden: Tensor{Name: "x", DType: BF16, Shape: []int{128, 4096}}, RawTopKIDs: Tensor{Name: "ids", DType: I32, Shape: []int{128, 8}}, Packed: Tensor{Name: "w13", DType: U8, Shape: []int{32, 256, 16, 4608}}, GlobalScales: Tensor{Name: "gs256", DType: F32, Shape: []int{32}}, Inter: Tensor{Name: "inter", DType: BF16, Shape: []int{1024, 4096}}}
	plan, err := exampleCfg6().Plan(p)
	fmt.Println(plan.Measurement, plan.CoreIRStatus, err)
	// Output: UNMEASURED HOLD_NO_RAW_ROUTE_PRODUCER_REGISTERED <nil>
}

func ExampleMMACfg6RawABI() {
	fmt.Println(MMACfg6HandSchedule().ABI == MMACfg6RawABI)
	// Output: true
}

func ExampleMMACfg6PackingTag() {
	fmt.Println(MMACfg6PackingTag)
	// Output: NVFP4-SRC16-unit32-K256-stage4608-GLU-v1
}

func ExampleMMACfg6Schedule() {
	fmt.Println(exampleCfg6().Schedule == MMACfg6HandSchedule())
	// Output: true
}

func ExampleMMACfg6Geometry() {
	g, err := exampleCfg6().Geometry(128, 132, 1)
	fmt.Println("DECLARED", g.Tokens, g.SMs, g.FitPer, err)
	// Output: DECLARED 128 132 1 <nil>
}

func ExampleMMACfg6Packed() {
	w := MMACfg6Packed{Layout: "foreign", N: 32, K: 256, Data: make([]uint8, 4608)}
	fmt.Println(w.Validate(false) != nil)
	// Output: true
}

func ExampleMMACfg6RawProducer() {
	// A descriptor is not a registered or authenticated live producer.
	p := MMACfg6RawProducer{ABI: MMACfg6RawABI, Tokens: 128}
	fmt.Println(p.ABI == MMACfg6RawABI, p.Tokens)
	// Output: true 128
}

func ExampleMMACfg6Plan() {
	// A zero plan contains no selected launch or measured cost.
	p := MMACfg6Plan{}
	fmt.Println(len(p.Arguments), p.SourceSHA256 == "")
	// Output: 0 true
}
