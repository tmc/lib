package iket_test

import (
	"bytes"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func Example() {
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1000, SM: 0, Block: 0, Warp: 0, ID: 1},
			{Start: 1000, End: 1800, SM: 0, Block: 0, Warp: 0, ID: 2},
		},
	}
	var buf bytes.Buffer
	err := iket.WriteSpanTrace(&buf, tr, "gemm_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "tma_arrive",
		2: "mma_main",
	})
	if err != nil {
		panic(err)
	}
	it, err := iket.ParseTrace(&buf)
	if err != nil {
		panic(err)
	}
	fmt.Printf("kernel=%s ranges=%d markers=%d strings=%v\n",
		it.Launches[0].KernelName, len(it.Launches[0].Ranges), len(it.Launches[0].Markers), it.StringTable)
	// Output:
	// kernel=gemm_kernel ranges=1 markers=1 strings=[tma_arrive mma_main]
}

func ExampleNewDAG() {
	dag, err := iket.NewDAG("warp_specialized_gemm")
	if err != nil {
		panic(err)
	}
	if err := dag.AddEdge("dma_load", "mma_compute", "smem_pipe", "mbarrier"); err != nil {
		panic(err)
	}
	fmt.Printf("dag=%s regions=%v edges=%d\n", dag.Name, dag.Regions, len(dag.Edges))
	// Output:
	// dag=warp_specialized_gemm regions=[dma_load mma_compute] edges=1
}

func ExampleDAG_OTLPEdges() {
	dag, err := iket.NewDAG("rmsnorm")
	if err != nil {
		panic(err)
	}
	if err := dag.AddEdge("rmsnorm.load_sum_sq", "rmsnorm.block_reduce", "", ""); err != nil {
		panic(err)
	}
	opts := &iket.OTLPOptions{Edges: dag.OTLPEdges(iket.ScopeBlock)}
	fmt.Printf("%+v\n", opts.Edges)
	// Output:
	// [{FromStage:rmsnorm.load_sum_sq ToStage:rmsnorm.block_reduce Scope:block}]
}

func ExampleTrace_SummarizeRegions() {
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1000, Block: 0, Warp: 0, ID: 1},
			{Start: 1000, End: 1400, Block: 0, Warp: 0, ID: 2},
			{Start: 1500, End: 2100, Block: 0, Warp: 0, ID: 2},
		},
	}
	it, err := iket.FromSpanTrace(tr, "gemm_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "tma_arrive",
		2: "mma_main",
	})
	if err != nil {
		panic(err)
	}
	summaries, err := it.SummarizeRegions()
	if err != nil {
		panic(err)
	}
	for _, s := range summaries {
		fmt.Printf("%s: ranges=%d markers=%d min=%d max=%d total=%d\n",
			s.Name, s.Ranges, s.Markers, s.MinDurNs, s.MaxDurNs, s.TotalDurNs)
	}
	// Output:
	// mma_main: ranges=2 markers=0 min=400 max=600 total=1000
	// tma_arrive: ranges=0 markers=1 min=0 max=0 total=0
}

func ExampleDAG_CheckTrace() {
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1300, Block: 0, Warp: 0, ID: 1},
			{Start: 1350, End: 1800, Block: 0, Warp: 0, ID: 2},
		},
	}
	it, err := iket.FromSpanTrace(tr, "gemm_kernel", [3]int{1, 1, 1}, [3]int{32, 1, 1}, map[uint16]string{
		1: "dma_load",
		2: "mma_compute",
	})
	if err != nil {
		panic(err)
	}
	dag, err := iket.NewDAG("warp_specialized_gemm")
	if err != nil {
		panic(err)
	}
	if err := dag.AddEdge("dma_load", "mma_compute", "smem_pipe", "mbarrier"); err != nil {
		panic(err)
	}
	edges, violations, err := dag.CheckTrace(it)
	if err != nil {
		panic(err)
	}
	fmt.Printf("edge=%s->%s count=%d min_gap=%d violations=%d\n",
		edges[0].Source, edges[0].Target, edges[0].Count, edges[0].MinGapNs, len(violations))
	// Output:
	// edge=dma_load->mma_compute count=1 min_gap=50 violations=0
}

func ExampleFormatPTXMetadataSection() {
	section, err := iket.FormatPTXMetadataSection(iket.TraceMarkDomain, map[int]string{
		1: "rmsnorm",
		2: "qkv_gemm",
	})
	if err != nil {
		panic(err)
	}
	fmt.Print(section)
	fmt.Printf("trace.mark.b32 1, %%r1, %s;\n", iket.PTXMetadataLabel(1))
	// Output:
	// .metadata_section {
	// 	.metadata_domain 1
	// 	.metadata 1 { "rmsnorm", .b32 1, .metadata_label "iket_stage_1" }
	// 	.metadata 2 { "qkv_gemm", .b32 2, .metadata_label "iket_stage_2" }
	// }
	// trace.mark.b32 1, %r1, iket_stage_1;
}

func ExampleParsePTXMetadataSection() {
	ptx := `.version 9.5
.target sm_107f
.address_size 64
.metadata_section {
	.metadata_domain 1
	.metadata 1 { "rmsnorm", .b32 1, .metadata_label "iket_stage_1" }
	.metadata 2 { "qkv_gemm", .b32 2, .metadata_label "iket_stage_2" }
}
`
	stages, err := iket.ParsePTXMetadataSection([]byte(ptx))
	if err != nil {
		panic(err)
	}
	fmt.Println(stages[1], stages[2])
	// Output:
	// rmsnorm qkv_gemm
}

func ExampleInsertPTXMetadataSection() {
	// ptx is nvcc output for a kernel that calls iket_hw_trace_mark_b32.
	ptx := `.version 9.5
.target sm_107f
.address_size 64

.visible .entry k()
{
	.reg .b32 %r<2>;
	trace.mark.b32 1, %r1, iket_stage_1;
	ret;
}
`
	stages := map[int]string{1: "rmsnorm", 2: "qkv_gemm"}
	out, err := iket.InsertPTXMetadataSection([]byte(ptx), stages)
	if err != nil {
		panic(err)
	}
	fmt.Print(string(out[:strings.Index(string(out), ".visible")]))
	// Output:
	// .version 9.5
	// .target sm_107f
	// .address_size 64
	//
	// .metadata_section {
	// 	.metadata_domain 1
	// 	.metadata 1 { "rmsnorm", .b32 1, .metadata_label "iket_stage_1" }
	// }
}

func ExampleDAG_CriticalPath() {
	dag, err := iket.NewDAG("gemm_diamond")
	if err != nil {
		panic(err)
	}
	_ = dag.AddEdge("prologue", "tma_load", "", "")
	_ = dag.AddEdge("prologue", "scale_load", "", "")
	_ = dag.AddEdge("tma_load", "epilogue", "", "")
	_ = dag.AddEdge("scale_load", "epilogue", "", "")

	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1100, Block: 0, Warp: 0, ID: 1},
			{Start: 1100, End: 1600, Block: 0, Warp: 0, ID: 2},
			{Start: 1100, End: 1250, Block: 0, Warp: 1, ID: 3},
			{Start: 1600, End: 1800, Block: 0, Warp: 1, ID: 4},
		},
	}
	it, err := iket.FromSpanTrace(tr, "gemm_kernel", [3]int{1, 1, 1}, [3]int{64, 1, 1}, map[uint16]string{
		1: "prologue",
		2: "tma_load",
		3: "scale_load",
		4: "epilogue",
	})
	if err != nil {
		panic(err)
	}
	rep, err := dag.CriticalPath(it)
	if err != nil {
		panic(err)
	}
	fmt.Printf("makespan=%d bottleneck=%s chain=%v scale_slack=%d\n",
		rep.MakespanNs, rep.BottleneckRegion, rep.CriticalChain, rep.Nodes[2].SlackNs)
	// Output:
	// makespan=800 bottleneck=tma_load chain=[prologue tma_load epilogue] scale_slack=350
}
