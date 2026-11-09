package hoppertileir

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/tileir"
)

// Agreement tolerances. An element agrees with the float64 reference r when
// it is within agreeAbs + agreeRel*|r| of it.
const (
	agreeAbs = 1e-6
	agreeRel = 1e-5
)

// A Report is the result of checking a row kernel's CUDA C++ and its Tile IR
// module against a float64 reference of the kernel's description.
type Report struct {
	KernelName string

	// TileIRModule is the module that was checked, with comments stripped,
	// and Bytecode is its encoding. The interpreter ran on that bytecode,
	// decoded.
	TileIRModule *tileir.Module
	Bytecode     []byte

	// Each output, rows by D, concatenated in the order the kernel
	// declares them.
	Reference    []float64 // float64 reference
	CUDAOutput   []float32 // CUDA C++ under cudahostemu
	TileIROutput []float32 // Tile IR under the interpreter

	Elements         int     // elements compared; never 0 in a passing report
	CUDAMaxAbsDiff   float64 // max |CUDA - reference|
	TileIRMaxAbsDiff float64 // max |Tile IR - reference|
	MaxAbsDiff       float64 // max |CUDA - Tile IR|

	// ToleranceUsed is the largest |output - reference| / (agreeAbs +
	// agreeRel*|reference|) over every element of both outputs: at most
	// 1 in a passing report, and above 1 at any element that disagrees.
	ToleranceUsed float64
}

// Verify lowers k with [Lower] and checks the module with [VerifyModule].
func Verify(ctx context.Context, k cudalower.PlanKernel) (*Report, error) {
	mod, err := Lower(k)
	if err != nil {
		return nil, err
	}
	return VerifyModule(ctx, k, mod)
}

// VerifyModule checks mod, a Tile IR lowering of k, on k.Rows rows of
// random inputs. The oracle is a float64 evaluation of k's description,
// which sees neither the CUDA source nor mod. Both cudalower's CUDA C++ for k
// (under cudahostemu) and mod (comments stripped, encoded, decoded and
// interpreted) must agree with it to within agreeAbs + agreeRel*|ref| at
// every element. Only row kernels can be checked.
//
// Passing shows that our encoder's bytecode, read back by our decoder,
// computes the kernel. It does not show that tileiras accepts the bytecode
// or that a GPU running it agrees.
func VerifyModule(ctx context.Context, k cudalower.PlanKernel, mod *tileir.Module) (*Report, error) {
	if k.Row == nil {
		return nil, refuseKind(k)
	}
	M := k.Rows
	if M <= 0 {
		return nil, fmt.Errorf("hoppertileir: %d rows", M)
	}
	rk := *k.Row
	if err := checkRow(rk); err != nil {
		return nil, err
	}
	stripped, err := stripComments(mod)
	if err != nil {
		return nil, err
	}
	bc, err := stripped.EncodeBytecode()
	if err != nil {
		return nil, fmt.Errorf("hoppertileir: encode %s: %w", rk.Name, err)
	}

	rng := rand.New(rand.NewPCG(42, 43))
	inputs := make(map[string][]float32)
	for _, in := range rk.Inputs {
		buf := in.BufferName()
		if _, ok := inputs[buf]; ok {
			continue
		}
		n := M * rk.D
		switch in.Kind {
		case cudalower.ColVector:
			n = rk.D
		case cudalower.RowScalar:
			n = M
		case cudalower.Scalar:
			n = 1
		}
		n += in.Offset
		b := make([]float32, n)
		for i := range b {
			b[i] = rng.Float32()*2 - 1
		}
		inputs[buf] = b
	}

	refs, err := referenceRow(rk, inputs, M)
	if err != nil {
		return nil, err
	}
	cudas, err := runRowKernelHostEmu(ctx, rk, inputs, M)
	if err != nil {
		return nil, fmt.Errorf("hoppertileir: cudahostemu %s: %w", rk.Name, err)
	}
	bufs := make(map[string][]float32, len(inputs)+len(rk.Outputs))
	for name, b := range inputs {
		bufs[name] = b
	}
	for _, o := range rk.Outputs {
		out := make([]float32, M*rk.D)
		for i := range out {
			out[i] = float32(math.NaN())
		}
		bufs[o.Name] = out
	}
	if err := evalModule(stripped, [3]int{M, 1, 1}, bufs); err != nil {
		return nil, fmt.Errorf("hoppertileir: interpret %s: %w", rk.Name, err)
	}
	// Every output is compared, concatenated in declaration order.
	var ref []float64
	var cuda, tile []float32
	for _, o := range rk.Outputs {
		ref = append(ref, refs[o.Name]...)
		cuda = append(cuda, cudas[o.Name]...)
		tile = append(tile, bufs[o.Name]...)
	}
	rep := &Report{
		KernelName:   rk.Name,
		TileIRModule: stripped,
		Bytecode:     bc,
		Reference:    ref,
		CUDAOutput:   cuda,
		TileIROutput: tile,
	}
	cudaDiff, cudaErr := compareToReference(ref, cuda)
	tileDiff, tileErr := compareToReference(ref, tile)
	rep.CUDAMaxAbsDiff, rep.TileIRMaxAbsDiff = cudaDiff, tileDiff
	rep.ToleranceUsed = max(toleranceUsed(ref, cuda), toleranceUsed(ref, tile))
	for i := range min(len(cuda), len(tile)) {
		rep.MaxAbsDiff = math.Max(rep.MaxAbsDiff, math.Abs(float64(cuda[i])-float64(tile[i])))
	}
	if cudaErr != nil || tileErr != nil {
		return rep, fmt.Errorf("hoppertileir: %s disagrees with its float64 reference: %w", rk.Name,
			errors.Join(wrapNonNil("cuda", cudaErr), wrapNonNil("tile ir", tileErr)))
	}
	rep.Elements = len(ref)
	return rep, nil
}

// toleranceUsed returns the largest |got-ref| / (agreeAbs + agreeRel*|ref|),
// or +Inf if the lengths differ or any element is NaN.
func toleranceUsed(ref []float64, got []float32) float64 {
	if len(got) != len(ref) {
		return math.Inf(1)
	}
	var used float64
	for i, r := range ref {
		d := math.Abs(float64(got[i]) - r)
		if math.IsNaN(d) {
			return math.Inf(1)
		}
		used = math.Max(used, d/(agreeAbs+agreeRel*math.Abs(r)))
	}
	return used
}

func wrapNonNil(what string, err error) error {
	if err == nil {
		return nil
	}
	return fmt.Errorf("%s: %w", what, err)
}

// compareToReference returns the largest |got-ref| and an error if any
// element is outside agreeAbs + agreeRel*|ref|, if the lengths differ, or if
// ref is zero everywhere, which would let a broken output pass.
func compareToReference(ref []float64, got []float32) (float64, error) {
	if len(got) != len(ref) {
		return math.Inf(1), fmt.Errorf("%d elements, want %d", len(got), len(ref))
	}
	var maxDiff float64
	var bad []error
	nonzero := false
	for i, r := range ref {
		nonzero = nonzero || r != 0
		d := math.Abs(float64(got[i]) - r)
		if math.IsNaN(d) {
			d = math.Inf(1)
		}
		maxDiff = math.Max(maxDiff, d)
		if d > agreeAbs+agreeRel*math.Abs(r) && len(bad) < 3 {
			bad = append(bad, fmt.Errorf("element %d is %g, reference %g", i, got[i], r))
		}
	}
	if !nonzero {
		bad = append(bad, errors.New("reference is zero everywhere"))
	}
	if len(bad) > 0 {
		return maxDiff, fmt.Errorf("max |diff| %g over %d elements (tolerance %g + %g|ref|): %w", maxDiff, len(ref), agreeAbs, agreeRel, errors.Join(bad...))
	}
	return maxDiff, nil
}
