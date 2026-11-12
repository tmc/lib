// Package stockform holds the arithmetic of the tree's stock cost models
// as [kernelrank.Predictor] values, so a corpus can be scored against
// them. Each is the form of a model with its default constants applied to
// a kernel candidate's totals: bytes, FLOPs and launches, with no memory
// level, geometry or compiled resource. None is a call into the model it
// is named for; those price plan nodes, not kernel launches.
package stockform

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/egraph/stepplan"
)

// Totals returns what the stock forms read from a candidate.
func Totals(c kernelrank.Candidate) (bytes, flops, launches float64) {
	for _, l := range c.Launches {
		launches += float64(l.Count)
	}
	return float64(c.Work.ReadBytes + c.Work.WriteBytes), c.Work.TensorFLOPs + c.Work.ScalarFLOPs, launches
}

// Stepplan is the form of stepplan.LocalCostModel with its default
// constants: launches at KernelLaunchUs, bytes over HBMGBps, FLOPs over
// TensorCoreTFLOPS. The constants are records of no device, so it prices
// every device the same.
func Stepplan(_ kernelrank.Decision, c kernelrank.Candidate) (float64, error) {
	cm := stepplan.DefaultLocalCostModel(stepplan.ModelDims{})
	bytes, flops, launches := Totals(c)
	return launches*cm.KernelLaunchUs*1e3 + bytes/cm.HBMGBps + flops/(cm.TensorCoreTFLOPS*1e3), nil
}

// Cudalower is the form of cudalower.Plan.EstimateNs for the decision's
// device: max(bytes/bandwidth, FLOPs/tensor peak) plus 2000 ns per launch,
// with the ceiling cudaroofline holds for the product. It declines a
// device with no measured ceiling. It prices all FLOPs at the BF16 tensor
// peak whatever their precision, as the model does.
func Cudalower(d kernelrank.Decision, c kernelrank.Candidate) (float64, error) {
	ceil, err := cudaroofline.LookupDeviceCeiling(d.Device.Product, cudaroofline.DeviceResident)
	if err != nil {
		return 0, fmt.Errorf("%w: %v", kernelrank.ErrUnknown, err)
	}
	peak, _, err := cudaroofline.NewModelWithCeiling(ceil).PeakTFLOPSFor(cudaroofline.BF16Tensor)
	if err != nil {
		return 0, fmt.Errorf("%w: %v", kernelrank.ErrUnknown, err)
	}
	bytes, flops, launches := Totals(c)
	return max(bytes/ceil.PeakMemoryGBps, flops/(peak*1e3)) + 2000*launches, nil
}

// FewerBytes scores a candidate by the bytes it moves. It is a baseline,
// not a time.
func FewerBytes(_ kernelrank.Decision, c kernelrank.Candidate) (float64, error) {
	bytes, _, _ := Totals(c)
	return bytes, nil
}

// FewerLaunches scores a candidate by its launch count. It is a baseline,
// not a time.
func FewerLaunches(_ kernelrank.Decision, c kernelrank.Candidate) (float64, error) {
	_, _, launches := Totals(c)
	return launches, nil
}
