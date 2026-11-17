package cudaprof_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func ExampleHistoryTrial() {

	_, err := cudaprof.HistoryTrial(cudaprof.HistoryRecord{}, timing.Receipt{Complete: true}, cudaprof.Correctness{Verdict: cudaprof.Unknown}, cudaprof.HistoryTrialQualification{})
	fmt.Println(err != nil)
	// Output: true
}
