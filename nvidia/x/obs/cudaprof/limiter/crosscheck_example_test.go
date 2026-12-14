package limiter_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

func ExampleCrossCheck() {
	rep, err := limiter.CrossCheck(limiter.CrossCheckInput{
		Kernel:     "copy_float4",
		AlgBytes:   128 << 20,
		DurationNs: 600_000,
		PeakTFLOPS: 88.46,
		Metrics: map[string]float64{
			"lts__t_sectors_srcunit_tex_lookup_miss.sum": (128 << 20) / 32,
		},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("source=%s upper_bound=%v ratio=%.2f pass=%v\n",
		rep.ByteSource, rep.ByteUpperBound, rep.BytesRatio, rep.Pass())
	// Output:
	// source=l2_miss_proxy upper_bound=true ratio=1.00 pass=true
}
