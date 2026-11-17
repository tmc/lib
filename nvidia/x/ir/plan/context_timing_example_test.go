package plan_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

func ExampleWithBoundContext() {
	before := cudaplan.CurrentContextBindStats()
	var activeDuringCall int64

	err := cudaplan.WithBoundContext(nil, func(dev *cuda.Device) error {
		activeDuringCall = cudaplan.CurrentContextBindStats().ActiveBound - before.ActiveBound
		return nil
	})
	if err != nil {
		log.Fatal(err)
	}

	after := cudaplan.CurrentContextBindStats()
	fmt.Printf("active=%d binds=%d unbinds=%d balanced=%v\n",
		activeDuringCall,
		after.BindCount-before.BindCount,
		after.UnbindCount-before.UnbindCount,
		after.ActiveBound == before.ActiveBound,
	)
	// Output:
	// active=1 binds=1 unbinds=1 balanced=true
}

func ExampleSummarizeRepeatedTimings() {
	baselineUs := []float64{62.0, 64.0, 63.0, 61.5, 63.5}
	candidateUs := []float64{38.0, 39.0, 38.5, 37.5, 39.5}

	summary, err := cudaplan.SummarizeRepeatedTimings(baselineUs, candidateUs)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("samples=%d median=%.1fus baseline=%.1fus wins=%d speedup=%.2fx significant=%v\n",
		summary.Samples,
		summary.MedianUs,
		summary.BaselineMedianUs,
		summary.BaselineWinCount,
		summary.SpeedupVsBaseline,
		summary.StatisticallySignificant,
	)
	// Output:
	// samples=5 median=38.5us baseline=63.0us wins=5 speedup=1.64x significant=true
}
