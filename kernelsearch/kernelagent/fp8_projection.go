package kernelagent

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	_ "github.com/tmc/lib/nvidia/x/nn/quant" // Registers quant/scaled_fp8_gemv.
)

const fp8GEMVSpec = "quant/scaled_fp8_gemv"
const fp8GEMVCandidate = "ScaledFP8GEMVBitScale"

// FP8GEMVVariant binds a compiled variant to its actual CUDA symbol.
type FP8GEMVVariant struct {
	Symbol string
	GraphKernel
}

// ScaledFP8GEMV owns the incumbent and one candidate for the registered
// row-scaled FP8 projection. An owner explicitly prepares it under gpu-lock,
// captures the incumbent launcher, and supplies the exclusive graph boundary
// and independent held-out logits to Tune. No other graph or default path is
// changed. The zero value is unusable.
type ScaledFP8GEMV struct {
	device   *cuda.Device
	rows     uint32
	block    uint32
	variants [2]FP8GEMVVariant
	modules  [2]*cuda.Module
}

// PrepareScaledFP8GEMV compiles the registered ScaledFP8GEMV and one
// fixed arithmetic edit into CUBINs under the inherited device lease. On a
// setup error an owner is returned only when closing a module failed, so the
// caller can retry Close. The owner takes care of module lifetime and leaves
// graph, buffers and stream under the caller's ownership.
func PrepareScaledFP8GEMV(dev *cuda.Device, rows, columns uint32) (*ScaledFP8GEMV, error) {
	if dev == nil || !validFP8GEMVShape(rows, columns) {
		return nil, fmt.Errorf("kernelagent: invalid FP8 projection device or shape")
	}
	if !nativeLease() {
		return nil, timing.ErrHardwareLockRequired
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, err
	}
	target := nvrtc.NativeTarget(major, minor)
	symbol, block, incumbent, candidate, err := fp8GEMVSources(target)
	if err != nil {
		return nil, err
	}
	binding := &ScaledFP8GEMV{device: dev, rows: rows, block: block}
	abi := sha256.Sum256([]byte(fmt.Sprintf(
		"%s/%s:f32*[columns]:ro,u8*[rows*columns]:ro,f32*[rows]:ro,f32*[rows]:wo,i32:columns,i32:rows;grid=%d,block=%d,columns=%d,shared=0",
		fp8GEMVSpec, target, rows, block, columns,
	)))
	names := [2]string{symbol, fp8GEMVCandidate}
	for i, source := range [2]string{incumbent, candidate} {
		if err := binding.load(i, names[i], source, target, abi); err != nil {
			if cleanup := binding.Close(); cleanup != nil {
				return binding, errors.Join(err, cleanup)
			}
			return nil, err
		}
	}
	return binding, nil
}

func validFP8GEMVShape(rows, columns uint32) bool {
	return rows > 0 && columns > 0 && uint64(rows)*uint64(columns) <= math.MaxInt32
}

func fp8GEMVSources(target string) (symbol string, block uint32, incumbent, candidate string, err error) {
	_, _, suffix, parseErr := kernel.ParseArch(target)
	if parseErr != nil || !strings.HasPrefix(target, "sm_") || (suffix != "" && suffix != "a" && suffix != "f") {
		return "", 0, "", "", fmt.Errorf("kernelagent: invalid physical FP8 projection target %q", target)
	}
	spec, ok := kernel.LookupSpec(fp8GEMVSpec)
	if !ok || !spec.SupportsTarget(nil, target) || spec.Geometry == nil || spec.Source == nil {
		return "", 0, "", "", fmt.Errorf("kernelagent: registered FP8 projection unavailable for %s", target)
	}
	symbol, err = spec.EntryName(nil)
	if err != nil {
		return "", 0, "", "", err
	}
	g, err := spec.Geometry(nil)
	if err != nil {
		return "", 0, "", "", err
	}
	// This FP8 reduction uses whole warps and shared storage for at most
	// 32 per-warp partials. Restrict the edit to the verified spec geometry.
	if symbol != "ScaledFP8GEMV" || g.Block != ([3]uint32{128, 1, 1}) {
		return "", 0, "", "", fmt.Errorf("kernelagent: registered FP8 projection ABI changed")
	}
	incumbent, err = spec.Source(nil)
	if err != nil {
		return "", 0, "", "", err
	}
	const exponent = "powf(2.0f, (float)(exp - 7))"
	entry := "void " + symbol + "("
	if strings.Count(incumbent, exponent) != 1 || strings.Count(incumbent, entry) != 1 {
		return "", 0, "", "", fmt.Errorf("kernelagent: registered FP8 projection source changed")
	}
	// For exp 1..15, exp-7 is an exactly representable normal FP32 power
	// of two with biased exponent exp+120. The existing subnormal branch
	// and projection reduction remain byte-identical.
	candidate = strings.Replace(incumbent, exponent, "__uint_as_float((unsigned)(exp + 120) << 23)", 1)
	candidate = strings.Replace(candidate, entry, "void "+fp8GEMVCandidate+"(", 1)
	return symbol, g.Block[0], incumbent, candidate, nil
}

func (g *ScaledFP8GEMV) load(i int, symbol, source, target string, abi [32]byte) error {
	if !nativeLease() {
		return timing.ErrHardwareLockRequired
	}
	compiled, err := nvrtc.Compile(source, nvrtc.WithName(symbol+".cu"), nvrtc.WithPhysicalArchTarget(target),
		nvrtc.WithNoCache(), nvrtc.WithOutput(nvrtc.OutputCUBIN))
	if err != nil {
		return err
	}
	image := compiled.CUBIN()
	mod, err := cuda.LoadModule(g.device, image)
	g.modules[i] = mod
	if err != nil {
		return err
	}
	fn, err := mod.Function(symbol)
	if err != nil {
		return err
	}
	g.variants[i] = FP8GEMVVariant{Symbol: symbol, GraphKernel: GraphKernel{
		Function: fn.Raw(), Module: fmt.Sprintf("sha256:%x", sha256.Sum256(image)), ABI: abi,
	}}
	return nil
}

// Variants returns the incumbent first and the candidate second. The symbols
// are distinct so a native activity record can identify the executing arm.
func (g *ScaledFP8GEMV) Variants() (FP8GEMVVariant, FP8GEMVVariant) {
	return g.variants[0], g.variants[1]
}

// Launcher binds an owned variant to the registered projection geometry.
// Arguments are x, FP8 weights, per-row scales, output, input width and
// output width, in that order. The caller retains storage until completion.
func (g *ScaledFP8GEMV) Launcher(v FP8GEMVVariant, stream *cuda.Stream) (*cuda.Launcher, error) {
	if g == nil || stream == nil || stream.Device() != g.device || !g.owns(v) {
		return nil, fmt.Errorf("kernelagent: unowned FP8 projection variant or stream")
	}
	return cuda.RawKernel(v.Function).Grid(g.rows, 1, 1).Block(g.block, 1, 1).On(stream), nil
}

func (g *ScaledFP8GEMV) owns(v FP8GEMVVariant) bool {
	return v.Function != 0 && ((v == g.variants[0] && g.modules[0] != nil) ||
		(v == g.variants[1] && g.modules[1] != nil))
}

// Tune tries the one registered source edit. The profile names the incumbent
// symbol. Verify must report the executing native symbol and exact CUBIN
// digest, so an incumbent replay cannot masquerade as candidate evidence.
func (g *ScaledFP8GEMV) Tune(ctx context.Context, exec *graph.Exec, node *graph.Node, trial GraphTrial) (GraphDecision, error) {
	if g == nil || !g.owns(g.variants[0]) || !g.owns(g.variants[1]) ||
		trial.Family != g.variants[0].Symbol || trial.Verify == nil {
		return GraphDecision{}, fmt.Errorf("kernelagent: invalid FP8 projection trial")
	}
	verify := trial.Verify
	trial.Verify = func(ctx context.Context) (*logprob.Record, error) {
		record, err := verify(ctx)
		if err != nil {
			return nil, err
		}
		return bindFP8GEMVCanary(record, g.variants[0], g.variants[1])
	}
	return TuneGraphNode(ctx, exec, node, g.variants[0].GraphKernel, g.variants[1].GraphKernel, trial)
}

func bindFP8GEMVCanary(record *logprob.Record, incumbent, candidate FP8GEMVVariant) (*logprob.Record, error) {
	if record == nil {
		return nil, fmt.Errorf("kernelagent: missing FP8 projection canary")
	}
	bound := *record
	bound.Kernels = make(logprob.Kernels, len(record.Kernels))
	for phase, kernels := range record.Kernels {
		witnesses := make([]logprob.Kernel, 0, len(kernels))
		for _, k := range kernels {
			switch k.Name {
			case incumbent.Symbol:
				return nil, fmt.Errorf("kernelagent: FP8 canary executed the incumbent")
			case candidate.Symbol:
				if k.ModuleSHA256 != candidate.Module {
					return nil, fmt.Errorf("kernelagent: FP8 canary executed an unidentified module")
				}
				k.Name = incumbent.Symbol
			}
			witnesses = append(witnesses, k)
		}
		bound.Kernels[phase] = witnesses
	}
	return &bound, nil
}

// Close releases both variant modules. The caller must first close every
// graph and executable that could still reference either variant.
func (g *ScaledFP8GEMV) Close() error {
	if g == nil {
		return nil
	}
	var err error
	for i, module := range g.modules {
		if module != nil {
			if closeErr := module.Close(); closeErr != nil {
				err = errors.Join(err, closeErr)
			} else {
				g.modules[i] = nil
			}
		}
	}
	return err
}
