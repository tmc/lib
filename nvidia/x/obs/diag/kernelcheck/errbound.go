package kernelcheck

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

// BoundOutputs pairs a kernel's FP32 outputs, one slice per output of b's
// graph in order, with b's references and bounds, for an [OutputCheck]
// with a [receipt.ToleranceBound] tolerance. It returns the outputs, named
// "out0", "out1", ..., and that tolerance.
func BoundOutputs(b *errbound.Bounds, got ...[]float32) ([]Output, receipt.Tolerance, error) {
	if len(got) != len(b.Ref) {
		return nil, receipt.Tolerance{}, fmt.Errorf("bound outputs: got %d outputs, want %d", len(got), len(b.Ref))
	}
	p := b.Precision
	var formats [5]string
	for i, f := range []errbound.Format{p.Input, p.Operand, p.Compute, p.Accumulate, p.Output} {
		d, ok := dtypes[f.Name]
		if !ok {
			return nil, receipt.Tolerance{}, fmt.Errorf("bound outputs: format %q has no dtype name", f.Name)
		}
		formats[i] = d
	}
	outs := make([]Output, len(got))
	for i, g := range got {
		outs[i] = Output{Name: fmt.Sprintf("out%d", i), Got: g, Ref: b.Ref[i], Bound: b.Err[i]}
	}
	return outs, receipt.Tolerance{Mode: receipt.ToleranceBound, Bound: &receipt.BoundRef{
		Source:    "errbound",
		Algorithm: errbound.Algorithm,
		Precision: receipt.BoundPrecision{
			Name: p.Name, Input: formats[0], Operand: formats[1], Compute: formats[2],
			Accumulate: formats[3], Output: formats[4], MathUnits: p.MathUnits, FTZ: p.FTZ,
		},
		RefSHA256:    b.RefSHA256(),
		ErrSHA256:    b.ErrSHA256(),
		MaxLooseness: b.MaxLooseness,
	}}, nil
}

// dtypes maps errbound format names to receipt dtype names.
var dtypes = map[string]string{
	errbound.Binary64.Name:      "f64",
	errbound.Binary32.Name:      "f32",
	errbound.TensorFloat32.Name: "tf32",
	errbound.BFloat16.Name:      "bf16",
	errbound.Binary16.Name:      "f16",
	errbound.E4M3.Name:          "f8e4m3",
	errbound.E5M2.Name:          "f8e5m2",
}
