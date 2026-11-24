package traysup_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/traysup"
)

func ExampleParseTier() {
	t, err := traysup.ParseTier("kernel")
	if err != nil {
		panic(err)
	}
	fmt.Println(t, t.Allows(traysup.TierObserve), t.Allows(traysup.TierCode))
	// Output:
	// kernel true false
}

func ExampleCheckLoadedLibCUDAFromReader() {
	maps := "7f000000-7f100000 r-xp 00000000 08:01 123 /opt/cuda-compat/13.4/libcuda.so.1\n"
	prov, err := traysup.CheckLoadedLibCUDAFromReader(
		strings.NewReader(maps),
		traysup.CUDACompat134,
		"/opt/cuda-compat/13.4",
	)
	fmt.Println(err == nil, prov.Verified, prov.Requested)
	// Output:
	// true true 13.4
}

func ExampleProbeCellEvent_EvaluateComparability() {
	ev := traysup.ProbeCellEvent{
		RunID:             "run1",
		TestStep:          traysup.FormatTestStep(42, 32, 1),
		StartGenerationID: 42,
		EndGenerationID:   42,
		ParityOK:          true,
		Denominator:       100.0,
		Warm:              true,
		SampleCount:       64,
	}
	ev.EvaluateComparability()
	fmt.Println(ev.EventID, ev.RunKind, ev.Eligible)
	// Output:
	// run1/g000042-c32-r01 devloop true
}
