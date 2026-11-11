package qualify_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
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

func ExampleReselectWithSpans() {
	b := cudalower.NewBuilder()
	x := b.Input("x", cudalower.F32, 4, 256)
	w1 := b.Input("w1", cudalower.BF16, 256, 256)
	b1 := b.Input("b1", cudalower.F32, 256)
	w2 := b.Input("w2", cudalower.BF16, 256, 256)
	norm := b.RMSNorm(x, b.Input("rms_w", cudalower.F32, 256), 256, 1e-5)
	act := b.Map(cudalower.MustLambda("(max (add $0 $1) 0)"), b.MatMul(b.Cast(cudalower.BF16, norm), w1), b1)
	root := b.Map(cudalower.MustLambda("(add $0 $1)"), b.MatMul(b.Cast(cudalower.BF16, act), w2), x)

	// Measured: row kernels at 0.8x and GEMMs at 1.25x their predicted time.
	var spans []qualify.SpanSample
	for _, bucket := range []int{1, 4, 16, 64} {
		spans = append(spans,
			qualify.SpanSample{Op: "row_kernel", Bucket: bucket, PredictedNs: 2000, MeasuredNs: 1600},
			qualify.SpanSample{Op: "skinny_gemm", Bucket: bucket, PredictedNs: 2040, MeasuredNs: 2550})
	}
	cal := qualify.NewCalibratedCostModel(nil)
	cal.SetCostConfig(cudalower.CostConfig{Device: "NVIDIA H200"})
	r, err := qualify.ReselectWithSpans(b.G, root, 8, cal, spans, qualify.SpanReselectOptions{
		Held:    func(bucket int) bool { return bucket == 64 },
		MinGain: 0.25,
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("held-out error %.3f -> %.3f, applied %v, plan changed %v\n", r.HoldOut.Before, r.HoldOut.After, r.Applied, r.Changed)
	// Output:
	// held-out error 0.223 -> 0.000, applied true, plan changed true
}
