// Copyright 2026 The Authors. All rights reserved.

package obsmodel_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

func ExampleEvaluatePhase() {
	c, err := obsmodel.LookupDeviceCeiling("NVIDIA GB10", obsmodel.DeviceResident)
	if err != nil {
		panic(err)
	}
	m := obsmodel.NewModelWithCeiling(c)
	ps, err := obsmodel.EvaluatePhase(m, obsmodel.PhaseSpec{
		Name:       "lm_head+ce",
		Precision:  obsmodel.BF16Tensor,
		FLOPs:      206.571e12,
		MinBytes:   7.90e9,
		AlgBytes:   814.82e9,
		MeasuredMs: 5144.0,
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%s limiter=%s inflation=%.1fx\n", ps.Name, ps.Limiter, ps.TrafficInflation)
	// Output:
	// lm_head+ce limiter=compute inflation=103.1x
}
