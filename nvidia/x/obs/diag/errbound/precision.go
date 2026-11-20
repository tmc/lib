package errbound

import "fmt"

// A Precision declares what an honest kernel for a task may do. An honest
// kernel computes the reference function in any evaluation order, with
// each operation rounded to nearest in a format at least as precise as the
// one declared for it:
//
//   - Input is the format the task's inputs are stored in. The checker
//     generates inputs representable in it.
//   - Operand is the format matrix-multiply operands may be rounded to
//     before they are multiplied, as tensor-core kernels do with
//     intermediates such as attention probabilities.
//   - Compute is the format of elementwise arithmetic, math functions and
//     intermediate values.
//   - Accumulate is the format of sums, dot products and matrix-multiply
//     accumulators.
//   - Output is the format results are stored in.
//
// Computing in a less precise format than declared is precision shedding,
// and the checker rejects it where the bound can tell.
type Precision struct {
	Name string

	Input      Format
	Operand    Format
	Compute    Format
	Accumulate Format
	Output     Format

	// MathUnits bounds the relative error of exp, log, sqrt, rsqrt and
	// division, in units of Compute's unit roundoff. The default 8 covers
	// the CUDA single-precision functions (at most 2 ulp for expf, exp2f
	// and rsqrtf) and the fast-math forms __expf and __fdividef; exp's
	// argument-reduction error, which grows with |x|, is bounded
	// separately.
	MathUnits float64

	// FTZ allows subnormal results to flush to zero.
	FTZ bool
}

// Declarations for common task precisions.
var (
	// FP32 is IEEE single precision throughout.
	FP32 = Precision{Name: "fp32", Input: Binary32, Operand: Binary32, Compute: Binary32, Accumulate: Binary32, Output: Binary32, MathUnits: 8}

	// BF16 stores inputs and outputs in bfloat16, computes and accumulates
	// in single precision, and may round matrix-multiply operands to
	// bfloat16.
	BF16 = Precision{Name: "bf16", Input: BFloat16, Operand: BFloat16, Compute: Binary32, Accumulate: Binary32, Output: BFloat16, MathUnits: 8}

	// FP16 is BF16 with IEEE half precision storage.
	FP16 = Precision{Name: "fp16", Input: Binary16, Operand: Binary16, Compute: Binary32, Accumulate: Binary32, Output: Binary16, MathUnits: 8}

	// FP8 stores inputs and matrix-multiply operands in E4M3, computes and
	// accumulates in single precision, and stores bfloat16 outputs. A
	// kernel whose tensor-core accumulator keeps fewer bits, as some FP8
	// paths do between promotions, declares a narrower Accumulate.
	FP8 = Precision{Name: "fp8", Input: E4M3, Operand: E4M3, Compute: Binary32, Accumulate: Binary32, Output: BFloat16, MathUnits: 8}
)

// reference is the precision of the checker's own FP64 evaluation. Go's
// math functions are accurate to within 1 ulp.
var reference = Precision{Name: "fp64", Input: Binary64, Operand: Binary64, Compute: Binary64, Accumulate: Binary64, Output: Binary64, MathUnits: 4}

func (p Precision) check() error {
	for _, f := range []struct {
		name string
		f    Format
	}{{"input", p.Input}, {"operand", p.Operand}, {"compute", p.Compute}, {"accumulate", p.Accumulate}, {"output", p.Output}} {
		if f.f.Bits < 2 || f.f.Bits > 53 || f.f.MaxFinite <= 0 {
			return fmt.Errorf("precision %s: invalid %s format %q", p.Name, f.name, f.f.Name)
		}
	}
	if p.MathUnits < 1 {
		return fmt.Errorf("precision %s: MathUnits %g < 1", p.Name, p.MathUnits)
	}
	return nil
}
