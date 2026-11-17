package lower

import (
	"errors"
	"fmt"

	cudaroofline "github.com/tmc/lib/nvidia/x/obs/diag"
)

// A CostConstant is a number the cost model uses that no device table
// supplies: a default, or a factor by which a schedule feature scales a
// peak rate. Each carries the basis it stands on and a note saying where
// it came from.
type CostConstant struct {
	Name  string
	Value float64
	Basis cudaroofline.Provenance
	Note  string
}

// Validate reports whether c is labeled: a name, a positive value, a
// known basis and a note.
func (c CostConstant) Validate() error {
	if c.Name == "" {
		return errors.New("cost constant has no name")
	}
	if c.Value <= 0 {
		return fmt.Errorf("cost constant %s: value %g is not positive", c.Name, c.Value)
	}
	if c.Basis != cudaroofline.Measured && c.Basis != cudaroofline.Unverified {
		return fmt.Errorf("cost constant %s: basis %q is neither measured nor unverified", c.Name, c.Basis)
	}
	if c.Note == "" {
		return fmt.Errorf("cost constant %s: no note says where it came from", c.Name)
	}
	return nil
}

// assumed is the note of a constant carried from the cost model's first
// version, with no measurement or fit behind it.
const assumed = "assumed: carried from the cost model's first version; no measurement or fit in this repository"

// The cost model's constants. A schedule factor multiplies the memory
// bandwidth or the tensor peak of a kernel using that schedule feature.
var (
	launchNsDefault = CostConstant{"launch_ns", 2000, cudaroofline.Unverified, assumed + "; CostConfig.LaunchNs overrides it"}

	gemmPrefetchBW    = CostConstant{"gemm.prefetch.bandwidth", 1.15, cudaroofline.Unverified, assumed}
	gemmFP4BW         = CostConstant{"gemm.blackwell_fp4.bandwidth", 1.05, cudaroofline.Unverified, assumed}
	tileNoWGMMATensor = CostConstant{"tile.no_wgmma.tensor", 0.65, cudaroofline.Unverified, assumed}
	tileSwizzleBW     = CostConstant{"tile.swizzle.bandwidth", 1.10, cudaroofline.Unverified, assumed}
	tileGroupMBW      = CostConstant{"tile.group_m.bandwidth", 1.10, cudaroofline.Unverified, assumed}
	rowClusterBW      = CostConstant{"row.cluster.bandwidth", 1.25, cudaroofline.Unverified, assumed}
	attnWGMMATensor   = CostConstant{"attention.wgmma.tensor", 1.50, cudaroofline.Unverified, assumed}
	attnSwizzleBW     = CostConstant{"attention.swizzle.bandwidth", 1.10, cudaroofline.Unverified, assumed}
	attnTableAheadBW  = CostConstant{"attention.table_ahead.bandwidth", 1.05, cudaroofline.Unverified, assumed}
)

// CostConstants returns every constant the cost model uses.
func CostConstants() []CostConstant {
	return []CostConstant{
		launchNsDefault,
		gemmPrefetchBW, gemmFP4BW,
		tileNoWGMMATensor, tileSwizzleBW, tileGroupMBW,
		rowClusterBW,
		attnWGMMATensor, attnSwizzleBW, attnTableAheadBW,
	}
}
