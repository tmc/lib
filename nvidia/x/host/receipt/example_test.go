package receipt_test

import (
	"bytes"
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func Example() {
	baseBytes := []byte("synthetic-baseline-cubin")
	candBytes := []byte("synthetic-candidate-cubin")
	toolDigest := receipt.DigestBytes([]byte("cudabin-v0"))

	corr := &receipt.Correctness{
		Workload:  "vector_add_f32",
		Reference: "ieee754_float32_sum",
		Input: receipt.InputSpec{
			Generator: "modular_linear_f32_v1",
			Seed:      1,
			N:         67108864,
			DType:     "f32",
		},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBitExact},
		Verdict:   receipt.Pass,
	}
	tim := &receipt.Timing{
		N:                  67108864,
		Warmup:             20,
		Rounds:             200,
		Seed:               1,
		OrderRandomization: receipt.OrderInterleavedPCG64,
		BootstrapResamples: receipt.DefaultBootstrapResamples,
		BaselineMedianUs:   3400.0,
		CandidateMedianUs:  3268.0,
		MedianSpeedup:      1.0404,
		CI95:               [2]float64{1.0394, 1.0412},
		Threshold:          1.02,
		DeviceName:         "NVIDIA GB10",
		DriverVersion:      "580.173.02",
		PersistenceReset:   true,
		PostParity:         &receipt.PostParity{Checked: 25, Passed: 25},
		Verdict:            receipt.Pass,
	}
	r := &receipt.Receipt{
		Format:    receipt.FormatVersion,
		CreatedAt: "2026-11-18T00:00:00Z",
		Verdict:   receipt.Pass,
		Scope:     receipt.ScopeIsolatedKernel,
		Baseline: receipt.KernelArtifact{
			SHA256:     receipt.DigestBytes(baseBytes),
			SourceHint: "tutorial.cubin.hex",
			Kernel:     "add_kernel",
			Launch: receipt.LaunchContract{
				Grid:  receipt.CeilDiv1DGrid(1024),
				Block: [3]uint32{128, 1, 1},
			},
		},
		Candidate: receipt.KernelArtifact{
			SHA256:     receipt.DigestBytes(candBytes),
			SourceHint: "b128_w4_a16.cubin.hex",
			Kernel:     "add_kernel",
			Launch: receipt.LaunchContract{
				Grid:  receipt.CeilDiv1DGrid(128),
				Block: [3]uint32{128, 1, 1},
			},
		},
		Checks: []receipt.Check{
			{
				Name:             receipt.CheckStaticContract,
				DefinitionDigest: receipt.StaticContractGateDigest(),
				Tool:             "cudabin",
				ToolSHA256:       toolDigest,
				Verdict:          receipt.Pass,
			},
			{
				Name:             receipt.CheckDeviceParity,
				DefinitionDigest: receipt.DeviceParityGateDigest(*corr),
				Tool:             "cudabin",
				ToolSHA256:       toolDigest,
				Verdict:          receipt.Pass,
			},
			{
				Name:             receipt.CheckPairedTiming,
				DefinitionDigest: receipt.PairedTimingGateDigest(*tim),
				Tool:             "cudabin",
				ToolSHA256:       toolDigest,
				Verdict:          receipt.Pass,
			},
		},
		Correctness: corr,
		Timing:      tim,
	}

	data, err := r.MarshalIndent()
	if err != nil {
		panic(err)
	}
	parsed, err := receipt.Parse(data)
	if err != nil {
		panic(err)
	}
	fmt.Println(parsed.Format, parsed.Verdict, parsed.StatusNote())
	// Output:
	// kernelreceipt/v0 PASS faster in isolation (warm L2, 1 run; between-run spread not measured), not verified end to end
}

func ExampleReceipt_StatusNote() {
	r := &receipt.Receipt{Verdict: receipt.Pass, Timing: &receipt.Timing{L2: receipt.L2Flushed}}
	fmt.Println(r.StatusNote())
	// Output:
	// faster in isolation (flushed L2, 1 run; between-run spread not measured), not verified end to end
}

func ExampleGridRule_GridDims() {
	dims, err := receipt.CeilDiv1DGrid(128).GridDims(1000)
	if err != nil {
		panic(err)
	}
	fmt.Println(dims)
	// Output:
	// [8 1 1]
}

func ExampleDecideQuality() {
	// 20 items with no change: the interval is [0, 0], but 20 items cannot
	// show a drop of at most 1%.
	fmt.Println(receipt.DecideQuality(receipt.MetricExactMatch, 20, 300, [2]float64{0, 0}, 0.01))
	fmt.Println(receipt.DecideQuality(receipt.MetricExactMatch, 1000, 300, [2]float64{-0.004, 0.003}, 0.01))
	fmt.Println(receipt.DecideQuality(receipt.MetricExactMatch, 1000, 300, [2]float64{-0.03, -0.02}, 0.01))
	fmt.Println(receipt.DecideQuality(receipt.MetricExactMatch, 1000, 300, [2]float64{-0.02, 0}, 0.01))
	// Output:
	// WITHHELD
	// PASS
	// FAIL
	// WITHHELD
}

func ExampleSummarizePairedQuality() {
	base := make([]float64, 400)
	cand := make([]float64, 400)
	for i := range base {
		base[i] = float64(i % 2)
		cand[i] = base[i]
		if i%10 == 1 {
			cand[i] = 0 // the candidate loses one answer in ten that the baseline got
		}
	}
	q := &receipt.Quality{
		Metric:             receipt.MetricExactMatch,
		MinN:               300,
		Seed:               1,
		BootstrapResamples: receipt.DefaultBootstrapResamples,
		MaxDrop:            0.01,
	}
	items := make([]string, len(base))
	for i := range items {
		items[i] = fmt.Sprintf("q%03d", i)
	}
	if err := receipt.SummarizePairedQuality(items, base, cand, q); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("n=%d mean_delta=%.3f verdict=%s\n", q.N, q.MeanDelta, q.Verdict)
	fmt.Printf("worst item %s, %d items worse by more than max_drop\n", q.Worst[0].Item, q.Tail.Over)
	// Output:
	// n=400 mean_delta=-0.100 verdict=FAIL
	// worst item q001, 40 items worse by more than max_drop
}

// A lossy candidate, such as FP8 weights, is judged by scoring the same
// evaluation items with the baseline and the candidate and comparing the
// two score files.
func ExampleScoreFiles_RunQuality() {
	var base, cand bytes.Buffer
	for i := range 400 {
		b := 1 // the baseline answers three items in four
		if i%4 == 0 {
			b = 0
		}
		c := b
		if i == 1 {
			c = 0 // the candidate loses one answer the baseline got
		}
		fmt.Fprintf(&base, "{\"item\":\"q%03d\",\"score\":%d}\n", i, b)
		fmt.Fprintf(&cand, "{\"item\":\"q%03d\",\"score\":%d}\n", i, c)
	}
	files := receipt.ScoreFiles{Base: base.Bytes(), Cand: cand.Bytes()}
	q := &receipt.Quality{
		Metric:             receipt.MetricExactMatch,
		MinN:               150,
		Seed:               1,
		BootstrapResamples: receipt.DefaultBootstrapResamples,
		BaseScoresSHA256:   receipt.DigestBytes(files.Base),
		CandScoresSHA256:   receipt.DigestBytes(files.Cand),
		MaxDrop:            0.02, // accept losing up to 2 points of accuracy
	}
	for _, floor := range []float64{0, 0.8} {
		q.MinBaseMean = floor // the accuracy the baseline itself must reach
		got, err := files.RunQuality(context.Background(), &receipt.Receipt{Quality: q})
		if err != nil {
			fmt.Println(err)
			return
		}
		fmt.Printf("floor %.1f: ci95 [%.4f, %.4f], %s", floor, got.CI95[0], got.CI95[1], got.Verdict)
		if got.Detail != "" {
			fmt.Printf(" (%s)", got.Detail)
		}
		fmt.Println()
	}
	// Output:
	// floor 0.0: ci95 [-0.0075, 0.0000], PASS
	// floor 0.8: ci95 [-0.0075, 0.0000], WITHHELD (reference below floor)
}
