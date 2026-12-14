// Copyright 2026 The Authors. All rights reserved.

package harness_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/swepretrain/harness"
)

func Example() {
	gp := harness.GoStepProfile{
		WallMS:     11322.20,
		LMHeadCEMS: 4765.89,
		AttnBwdMS:  3385.88,
		AttnFwdMS:  1076.38,
		ProjGEMMMS: 1142.40,
		ElemMS:     873.94,
		OptMS:      61.45,
		EmbedMS:    7.88,
	}
	doc, resMS, err := harness.BuildRoofline8Phase("GB10 Step-2", gp, harness.DefaultPyStepBuckets(), 44.80)
	if err != nil {
		panic(err)
	}
	fmt.Printf("phases=%d wall=%.2fms residual=%.2fms\n", len(doc.Phases), doc.WallMS, resMS)
	// Output:
	// phases=7 wall=11322.20ms residual=8.38ms
}

func ExampleEvaluateABBA() {
	aMS := []float64{12310, 12350, 12280, 12330, 12300, 12340, 12290, 12360, 12320, 12315}
	bMS := []float64{11850, 11880, 11840, 11870, 11860, 11890, 11830, 11875, 11865, 11855}
	var samples []harness.ABBASample
	for i, v := range aMS {
		samples = append(samples, harness.ABBASample{Arm: "A_py", SampleIdx: i, StepMS: v, TokS: 524288000 / v})
	}
	for i, v := range bMS {
		samples = append(samples, harness.ABBASample{Arm: "B_go", SampleIdx: i, StepMS: v, TokS: 524288000 / v})
	}
	rep, err := harness.EvaluateABBA(samples, harness.DefaultABBAGateConfig())
	if err != nil {
		panic(err)
	}
	fmt.Printf("verdict=%s speedup=%.2f%% U=%.0f\n", rep.Verdict, rep.MedianSpeedupPct, rep.MannWhitneyU)
	// Output:
	// verdict=RETAINED speedup=3.69% U=0
}
