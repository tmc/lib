// Package stockform holds the arithmetic of the tree's stock cost models
// as [Predictor] values, so a corpus can be scored against
// them. Each is the form of a model with its default constants applied to
// a kernel candidate's totals: bytes, FLOPs and launches, with no memory
// level, geometry or compiled resource. None is a call into the model it
// is named for; those price plan nodes, not kernel launches.
package rank

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// Totals returns what the stock forms read from a candidate.
func Totals(c Candidate) (bytes, flops, launches float64) {
	for _, l := range c.Launches {
		launches += float64(l.Count)
	}
	return float64(c.Work.ReadBytes + c.Work.WriteBytes), c.Work.TensorFLOPs + c.Work.ScalarFLOPs, launches
}

// Stepplan is the form of plan.LocalCostModel with the constants of
// plan.DefaultLocalCostModel: launches at its 3 µs KernelLaunchUs, bytes
// over GB200's memory bandwidth from devicetable, FLOPs over GB200's dense
// BF16 peak of 2500 TFLOPS. Those are one GB200's figures, so it prices
// every device as a GB200. (The plan package imports this one, so the
// constants are restated here rather than read from it.)
func Stepplan(_ Decision, c Candidate) (float64, error) {
	const (
		kernelLaunchUs   = 3.0
		tensorCoreTFLOPS = 2500.0
	)
	p, err := devicetable.LookupProfile("GB200")
	if err != nil {
		return 0, fmt.Errorf("%w: %v", ErrUnknown, err)
	}
	if !p.MemoryGBps.Known() {
		return 0, fmt.Errorf("%w: GB200 memory bandwidth unknown", ErrUnknown)
	}
	bytes, flops, launches := Totals(c)
	return launches*kernelLaunchUs*1e3 + bytes/float64(p.MemoryGBps.Value) + flops/(tensorCoreTFLOPS*1e3), nil
}

// Cudalower is the form of cudalower.Plan.EstimateNs for the decision's
// device: max(bytes/bandwidth, FLOPs/tensor peak) plus 2000 ns per launch,
// with the ceiling cudaroofline holds for the product. It declines a
// device with no measured ceiling. It prices all FLOPs at the BF16 tensor
// peak whatever their precision, as the model does.
func Cudalower(d Decision, c Candidate) (float64, error) {
	ceil, err := diag.LookupDeviceCeiling(d.Device.Product, diag.DeviceResident)
	if err != nil {
		return 0, fmt.Errorf("%w: %v", ErrUnknown, err)
	}
	peak, _, err := diag.NewModelWithCeiling(ceil).PeakTFLOPSFor(diag.BF16Tensor)
	if err != nil {
		return 0, fmt.Errorf("%w: %v", ErrUnknown, err)
	}
	bytes, flops, launches := Totals(c)
	return max(bytes/ceil.PeakMemoryGBps, flops/(peak*1e3)) + 2000*launches, nil
}

// FewerBytes scores a candidate by the bytes it moves. It is a baseline,
// not a time.
func FewerBytes(_ Decision, c Candidate) (float64, error) {
	bytes, _, _ := Totals(c)
	return bytes, nil
}

// FewerLaunches scores a candidate by its launch count. It is a baseline,
// not a time.
func FewerLaunches(_ Decision, c Candidate) (float64, error) {
	_, _, launches := Totals(c)
	return launches, nil
}
