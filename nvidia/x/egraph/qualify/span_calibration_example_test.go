package qualify_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph/qualify"
)

func ExampleHoldOutSpanCalibration() {
	// The GEMM runs at twice its predicted time in every bucket.
	var samples []qualify.SpanSample
	for _, b := range []int{1, 4, 16, 64} {
		pred := 1000 * float64(b)
		samples = append(samples,
			qualify.SpanSample{Op: "skinny_gemm", Bucket: b, PredictedNs: pred, MeasuredNs: 2 * pred},
			qualify.SpanSample{Op: "row_kernel", Bucket: b, PredictedNs: pred / 4, MeasuredNs: pred / 4})
	}
	r, err := qualify.HoldOutSpanCalibration(samples, func(b int) bool { return b == 64 })
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("fit on %v, held out %v\n", r.TrainBuckets, r.TestBuckets)
	fmt.Printf("gemm factor %.2f, held-out error %.3f -> %.3f\n", r.Fit.Factor["skinny_gemm"], r.Before, r.After)
	// Output:
	// fit on [1 4 16], held out [64]
	// gemm factor 2.00, held-out error 0.347 -> 0.000
}
