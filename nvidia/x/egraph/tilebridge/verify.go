package tilebridge

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/tmc/lib/nvidia/x/tileir"
)

// GEMMToTileIR refuses every GEMM. The lowering it replaced emitted one
// 16x16x16 mmaf whatever N and K were, indexed its output so that tiles
// overlapped, and kept N, K and the epilogue only in comments.
func GEMMToTileIR(g *GEMM) (*tileir.Module, error) {
	if g == nil {
		return nil, errors.New("tilebridge: nil GEMM")
	}
	return nil, unsupported(g.Name, "GEMM", "no Tile IR lowering expresses N, K and the output index in operations")
}

// Agreement tolerances. An element agrees with the float64 reference r when
// it is within agreeAbs + agreeRel*|r| of it.
const (
	agreeAbs = 1e-6
	agreeRel = 1e-5
)

// DualTargetReport is the result of checking a row kernel's CUDA C++ and its
// Tile IR module against a float64 reference of the kernel's description.
type DualTargetReport struct {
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
}

// VerifyDualTargetAgreement lowers step with [StepToTileIR] and checks the
// module with [VerifyModule].
func VerifyDualTargetAgreement(ctx context.Context, step Step, M, N, K int, eps float32) (*DualTargetReport, error) {
	mod, err := StepToTileIR(step)
	if err != nil {
		return nil, err
	}
	return VerifyModule(ctx, step, mod, M)
}

// VerifyModule checks mod, a Tile IR lowering of step, on M rows of random
// inputs. The oracle is a float64 evaluation of step's description, which
// sees neither the CUDA source nor mod. Both the CUDA C++ (under
// cudahostemu) and mod (comments stripped, encoded, decoded and
// interpreted) must agree with it to within agreeAbs + agreeRel*|ref| at
// every element. Only row kernels can be checked.
func VerifyModule(ctx context.Context, step Step, mod *tileir.Module, M int) (*DualTargetReport, error) {
	if step.GEMM != nil {
		return nil, unsupported(step.GEMM.Name, "GEMM", "no Tile IR lowering to check")
	}
	if step.Row == nil {
		return nil, errors.New("tilebridge: nil step")
	}
	if M <= 0 {
		return nil, fmt.Errorf("tilebridge: %d rows", M)
	}
	rk := *step.Row
	stripped, err := stripComments(mod)
	if err != nil {
		return nil, err
	}
	bc, err := stripped.EncodeBytecode()
	if err != nil {
		return nil, fmt.Errorf("tilebridge: encode %s: %w", rk.Name, err)
	}

	rng := rand.New(rand.NewPCG(42, 43))
	inputs := make(map[string][]float32)
	for _, in := range rk.Inputs {
		buf := in.buffer()
		if _, ok := inputs[buf]; ok {
			continue
		}
		n := M * rk.D
		switch in.Kind {
		case ColVector:
			n = rk.D
		case RowScalar:
			n = M
		case Scalar:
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
	cudas, err := runRowKernelHostEmu(ctx, rk, inputs, M, rk.D)
	if err != nil {
		return nil, fmt.Errorf("tilebridge: cudahostemu %s: %w", rk.Name, err)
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
		return nil, fmt.Errorf("tilebridge: interpret %s: %w", rk.Name, err)
	}
	// Every output is compared, concatenated in declaration order.
	var ref []float64
	var cuda, tile []float32
	for _, o := range rk.Outputs {
		ref = append(ref, refs[o.Name]...)
		cuda = append(cuda, cudas[o.Name]...)
		tile = append(tile, bufs[o.Name]...)
	}
	rep := &DualTargetReport{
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
	for i := range min(len(cuda), len(tile)) {
		rep.MaxAbsDiff = math.Max(rep.MaxAbsDiff, math.Abs(float64(cuda[i])-float64(tile[i])))
	}
	if cudaErr != nil || tileErr != nil {
		return rep, fmt.Errorf("tilebridge: %s disagrees with its float64 reference: %w", rk.Name,
			errors.Join(wrapNonNil("cuda", cudaErr), wrapNonNil("tile ir", tileErr)))
	}
	rep.Elements = len(ref)
	return rep, nil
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
