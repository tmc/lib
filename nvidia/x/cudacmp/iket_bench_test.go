package cudacmp_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacmp"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

func BenchmarkCompareIKET(b *testing.B) {
	names := map[uint16]string{
		1: "load_gmem",
		2: "mma_main",
		3: "epilogue",
	}
	const numBlocks = 8
	const iters = 8
	baseEvents := make([]cudaprofile.Event, 0, numBlocks*iters*3)
	candEvents := make([]cudaprofile.Event, 0, numBlocks*iters*3)
	for blk := uint32(0); blk < numBlocks; blk++ {
		baseTs := uint64(1000 + blk*100)
		candTs := uint64(1000 + blk*100)
		for k := 0; k < iters; k++ {
			baseEvents = append(baseEvents,
				cudaprofile.Event{Start: baseTs, End: baseTs + 400, SM: blk % 4, Block: blk, Warp: 0, ID: 1},
				cudaprofile.Event{Start: baseTs + 420, End: baseTs + 1220, SM: blk % 4, Block: blk, Warp: 0, ID: 2},
				cudaprofile.Event{Start: baseTs + 1250, End: baseTs + 1550, SM: blk % 4, Block: blk, Warp: 0, ID: 3},
			)
			baseTs += 1600

			candEvents = append(candEvents,
				cudaprofile.Event{Start: candTs, End: candTs + 300, SM: blk % 4, Block: blk, Warp: 0, ID: 1},
				cudaprofile.Event{Start: candTs + 320, End: candTs + 920, SM: blk % 4, Block: blk, Warp: 0, ID: 2},
				cudaprofile.Event{Start: candTs + 950, End: candTs + 1150, SM: blk % 4, Block: blk, Warp: 0, ID: 3},
			)
			candTs += 1200
		}
	}

	baseTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 4, Capacity: len(baseEvents)},
		Events: baseEvents,
	}
	candTr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 4, Capacity: len(candEvents)},
		Events: candEvents,
	}
	baseIKET, err := iket.FromSpanTrace(baseTr, "sm100_gemm", [3]int{numBlocks, 1, 1}, [3]int{128, 1, 1}, names)
	if err != nil {
		b.Fatal(err)
	}
	candIKET, err := iket.FromSpanTrace(candTr, "sm100_gemm", [3]int{numBlocks, 1, 1}, [3]int{128, 1, 1}, names)
	if err != nil {
		b.Fatal(err)
	}

	dag, err := iket.NewDAG("gemm_pipeline")
	if err != nil {
		b.Fatal(err)
	}
	if err := dag.AddEdge("load_gmem", "mma_main", "smem_a", "mbarrier"); err != nil {
		b.Fatal(err)
	}
	if err := dag.AddEdge("mma_main", "epilogue", "tmem_d", "tcgen05_fence"); err != nil {
		b.Fatal(err)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := cudacmp.CompareIKET(baseIKET, candIKET, dag); err != nil {
			b.Fatal(err)
		}
	}
}
