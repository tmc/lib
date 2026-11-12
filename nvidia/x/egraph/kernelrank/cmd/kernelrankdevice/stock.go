package main

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/egraph/stepplan"
)

// totals are what the stock forms read: bytes, FLOPs and launches, with
// no memory level, geometry or compiled resource.
func totals(c kernelrank.Candidate) (bytes, flops, launches float64) {
	for _, l := range c.Launches {
		launches += float64(l.Count)
	}
	return float64(c.Work.ReadBytes + c.Work.WriteBytes), c.Work.TensorFLOPs + c.Work.ScalarFLOPs, launches
}

// stepplanForm is the arithmetic of stepplan.LocalCostModel with its
// default constants, whatever the device: launches at KernelLaunchUs,
// bytes over HBMGBps, FLOPs over TensorCoreTFLOPS. The model itself
// prices step-plan nodes, not kernel launches.
func stepplanForm(_ kernelrank.Decision, c kernelrank.Candidate) (float64, error) {
	cm := stepplan.DefaultLocalCostModel(stepplan.ModelDims{})
	bytes, flops, launches := totals(c)
	return launches*cm.KernelLaunchUs*1e3 + bytes/cm.HBMGBps + flops/(cm.TensorCoreTFLOPS*1e3), nil
}

// cudalowerForm is the arithmetic of cudalower.Plan.EstimateNs for the
// decision's device: max(bytes/bandwidth, FLOPs/tensor peak) plus 2000 ns
// per launch, with the ceiling cudaroofline holds for the product. It
// declines a product without one.
func cudalowerForm(d kernelrank.Decision, c kernelrank.Candidate) (float64, error) {
	ceiling, err := cudaroofline.LookupDeviceCeiling(d.Device.Product, cudaroofline.DeviceResident)
	if err != nil {
		return 0, fmt.Errorf("%w: %v", kernelrank.ErrUnknown, err)
	}
	peak, _, err := cudaroofline.NewModelWithCeiling(ceiling).PeakTFLOPSFor(cudaroofline.BF16Tensor)
	if err != nil {
		return 0, fmt.Errorf("%w: %v", kernelrank.ErrUnknown, err)
	}
	bytes, flops, launches := totals(c)
	return max(bytes/ceiling.PeakMemoryGBps, flops/(peak*1e3)) + 2000*launches, nil
}

// A model is a stock cost model as the report scores it.
type model struct {
	name string
	rank kernelrank.Ranker

	// predict returns the model's time for one candidate. It is nil for
	// the structural model, which computes a time and exposes only the
	// ratio of two of them.
	predict func(kernelrank.Decision, kernelrank.Candidate) (float64, error)
}

// stockModels returns the models every corpus is scored with. The
// structural model is calibrated on the fit candidates of ds for the
// first decision's device.
func stockModels(ds []kernelrank.Decision) []model {
	product := ""
	if len(ds) > 0 {
		product = ds[0].Device.Product
	}
	return []model{
		{"stepplan form", byTime(stepplanForm), stepplanForm},
		{"cudalower form", byTime(cudalowerForm), cudalowerForm},
		{"structural model", kernelrank.Calibrate(product, ds, true).Rank, nil},
	}
}

// byTime returns a ranker that picks the smaller predicted time and
// calls identical times equal. A candidate predict declines makes the
// pair illegal or unknown.
func byTime(predict func(kernelrank.Decision, kernelrank.Candidate) (float64, error)) kernelrank.Ranker {
	return func(d kernelrank.Decision, a, b kernelrank.Candidate) kernelrank.Verdict {
		ta, err := predict(d, a)
		tb, errb := predict(d, b)
		if err == nil {
			err = errb
		}
		switch {
		case errors.Is(err, kernelrank.ErrIllegal):
			return kernelrank.Verdict{Call: kernelrank.Illegal, Reason: err.Error()}
		case err != nil:
			return kernelrank.Verdict{Call: kernelrank.Unknown, Reason: err.Error()}
		}
		v := kernelrank.Verdict{Call: kernelrank.Equal}
		if tb > 0 {
			v.Ratio = ta / tb
		}
		switch {
		case ta < tb:
			v.Call = kernelrank.PickFirst
		case tb < ta:
			v.Call = kernelrank.PickSecond
		}
		return v
	}
}
