package expguard_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/expguard"
)

func Example() {
	short := expguard.EvaluateRepeatability(0, 3, 0.10, 0.95)
	qualified := expguard.EvaluateRepeatability(0, 29, 0.10, 0.95)
	fmt.Printf("0/3:  verdict=%s upper=%.4f needed=%d exit=%d\n",
		short.Verdict, short.UpperBound, short.RunsNeeded, short.ExitCode)
	fmt.Printf("0/29: verdict=%s upper=%.4f needed=%d exit=%d\n",
		qualified.Verdict, qualified.UpperBound, qualified.RunsNeeded, qualified.ExitCode)
	// Output:
	// 0/3:  verdict=INSUFFICIENT_N upper=0.6316 needed=29 exit=4
	// 0/29: verdict=PROVEN_BOUND upper=0.0981 needed=29 exit=0
}

func ExampleEvaluateABBA() {
	const (
		binSHA    = "1111111111111111111111111111111111111111111111111111111111111111"
		promptSHA = "2222222222222222222222222222222222222222222222222222222222222222"
		capSHA    = "3333333333333333333333333333333333333333333333333333333333333333"
	)
	receipt := expguard.VerifyFloat64Parity([]float64{1.0, 2.0}, []float64{1.0, 2.0}, 128, 128, binSHA, promptSHA, capSHA)
	mkRun := func(arm string, msPerTok float64) expguard.RunSummary {
		r := expguard.RunSummary{
			Arm:              arm,
			Status:           "ok",
			Tick0Primed:      true,
			TickCount:        4,
			GPUUUID:          "GPU-00000000-0000-0000-0000-000000000001",
			MinMemAvailKiB:   32 * 1024 * 1024,
			SMClockMedianMHz: 2100,
			Metrics:          map[string]float64{"ms_per_token": msPerTok},
		}
		if arm == "B" {
			r.BinarySHA256 = binSHA
			r.PromptSHA256 = promptSHA
			r.CaptureSHA256 = capSHA
			r.ParityReceipt = receipt
		}
		return r
	}
	rep := expguard.EvaluateABBA(expguard.ABBAInput{
		Config: expguard.ABBAConfig{BaseArm: "A", CandArm: "B"},
		Quartets: []expguard.ABBAQuartet{{
			Index: 1,
			Runs: [4]expguard.RunSummary{
				mkRun("A", 10.0),
				mkRun("B", 8.0),
				mkRun("B", 8.0),
				mkRun("A", 10.0),
			},
		}},
	})
	m := rep.Metrics["ms_per_token"]
	fmt.Printf("verdict=%s exit=%d pairs=%d ratio=%.2f dir=%s\n",
		rep.Verdict, rep.ExitCode, m.NPairs, m.PairedRatios.Median, m.Direction)
	// Output:
	// verdict=PASS exit=0 pairs=2 ratio=0.80 dir=cand_faster
}

func ExampleEvaluateRepeatability() {
	b := expguard.EvaluateRepeatability(0, 11, 0.25, 0.95)
	p := expguard.FisherExactP(0, 10, 11, 34)
	fmt.Printf("verdict=%s upper=%.4f fisher_p=%.4f\n", b.Verdict, b.UpperBound, p)
	// Output:
	// verdict=PROVEN_BOUND upper=0.2384 fisher_p=0.0457
}
