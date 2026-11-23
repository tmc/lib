package attn_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/attn"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

func ExampleResidualRMSNormRef() {
	shape := attn.ResidualRMSNormShape{Rows: 1, Hidden: 2, Eps: 1e-5}
	x := []float32{1, 2}
	residual := []float32{2, 2}
	weight := []float32{1, 0.5}

	out, updatedResidual, err := attn.ResidualRMSNormRef(x, residual, weight, shape)
	if err != nil {
		panic(err)
	}
	fmt.Printf("residual=[%.1f %.1f] out=[%.4f %.4f]\n",
		updatedResidual[0], updatedResidual[1], out[0], out[1])
	// Output:
	// residual=[3.0 4.0] out=[0.8485 0.5657]
}

func ExampleResidualRMSNormTraffic() {
	shape := attn.ResidualRMSNormShape{Rows: 1024, Hidden: 4096, Eps: 1e-5}
	tm, err := attn.ResidualRMSNormTraffic(shape, true)
	if err != nil {
		panic(err)
	}
	rf, err := tm.Roofline("sm_121a", obsmodel.DeviceResident)
	if err != nil {
		panic(err)
	}
	fmt.Printf("unfused=%d fused=%d saved=%.1f%% ceiling=%.1fGB/s axis=%s\n",
		tm.UnfusedBytes, tm.FusedBytes, tm.TrafficReductionPct, rf.PeakMemoryGBps, rf.FusedLimitingAxis)
	// Output:
	// unfused=75513856 fused=58736640 saved=22.2% ceiling=239.6GB/s axis=memory
}
