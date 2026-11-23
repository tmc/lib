package pdl

import (
	_ "embed"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
)

//go:embed kernels.cu
var embeddedCU string

// Reproduction of the ds4_quant_q8_1 bug: primary kernel ds4_rms emits
// griddepcontrol.launch_dependents, while dependent ds4_quant_q8_1 reads
// global input without griddepcontrol.wait or cudaGridDependencySynchronize.
const ds4Kernels = `
extern "C" __global__ void ds4_rms(const float *x, float *out, int n) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) out[i] = x[i];
	asm volatile("griddepcontrol.launch_dependents;" :::);
}

extern "C" __global__ void ds4_quant_q8_1(const float *in, signed char *q, int n) {
	// Missing griddepcontrol.wait; before reading in!
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) q[i] = (signed char)in[i];
}

extern "C" __global__ void ds4_quant_q8_1_fixed(const float *in, signed char *q, int n) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) q[i] = (signed char)in[i];
}

extern "C" __global__ void ds4_quant_q8_1_sync_builtin(const float *in, signed char *q, int n) {
	cudaGridDependencySynchronize();
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) q[i] = (signed char)in[i];
}
`

const unclobberedWaitKernel = // want `kernel unclobbered_wait uses inline asm griddepcontrol.wait without a memory clobber`
`
extern "C" __global__ void unclobbered_wait(const float *in, float *out) {
	asm volatile("griddepcontrol.wait;");
	out[0] = in[0];
}
`

const badPTXKernel = // want `PTX kernel ptx_store_before_wait executes st.global before griddepcontrol.wait`
`
.visible .entry ptx_store_before_wait(.param .u64 p) {
	.reg .b64 %rd1;
	.reg .f32 %f1;
	ld.param.u64 %rd1, [p];
	st.global.f32 [%rd1], %f1;
	griddepcontrol.wait;
	ret;
}
`

type ds4Funcs struct {
	RMS        driver.Function `cuda:"ds4_rms"`
	QuantBad   driver.Function `cuda:"ds4_quant_q8_1"`
	QuantFixed driver.Function `cuda:"ds4_quant_q8_1_fixed"`
	QuantSync  driver.Function `cuda:"ds4_quant_q8_1_sync_builtin"`
	EmbBad     driver.Function `cuda:"embedded_no_wait"`
	EmbGood    driver.Function `cuda:"embedded_with_wait"`
}

func ds4BugRepro(k ds4Funcs, in, out cuda.Slice[float32], s *cuda.Stream) error {
	// Primary kernel with launch_dependents: clean even with PDL attr.
	if err := cuda.RawKernel(k.RMS).Grid(1, 1, 1).Block(256, 1, 1).
		WithProgrammaticStreamSerialization(true).On(s).Launch(in, out); err != nil {
		return err
	}
	// Dependent kernel without wait: must be reported!
	if err := cuda.RawKernel(k.QuantBad).Grid(1, 1, 1).Block(256, 1, 1). // want `kernel ds4_quant_q8_1 is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
										WithProgrammaticStreamSerialization(true).On(s).Launch(out, in); err != nil {
		return err
	}
	// Dependent kernel with griddepcontrol.wait: clean.
	if err := cuda.RawKernel(k.QuantFixed).Grid(1, 1, 1).Block(256, 1, 1).
		WithProgrammaticStreamSerialization(true).On(s).Launch(out, in); err != nil {
		return err
	}
	// Dependent kernel with cudaGridDependencySynchronize: clean.
	if err := cuda.RawKernel(k.QuantSync).Grid(1, 1, 1).Block(256, 1, 1).
		WithProgrammaticStreamSerialization(true).On(s).Launch(out, in); err != nil {
		return err
	}
	// Non-PDL launch (false) without wait: clean.
	if err := cuda.RawKernel(k.QuantBad).Grid(1, 1, 1).Block(256, 1, 1).
		WithProgrammaticStreamSerialization(false).On(s).Launch(out, in); err != nil {
		return err
	}
	// Non-PDL launch (omitted) without wait: clean.
	return cuda.RawKernel(k.QuantBad).Grid(1, 1, 1).Block(256, 1, 1).On(s).Launch(out, in)
}

func embeddedLaunch(k ds4Funcs, in, out cuda.Slice[float32]) error {
	if err := cuda.RawKernel(k.EmbBad).WithAttrs(cuda.ProgrammaticStreamSerializationAttr(true)).Launch(in, out); err != nil { // want `kernel embedded_no_wait is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		return err
	}
	return cuda.RawKernel(k.EmbGood).WithAttrs(cuda.ProgrammaticStreamSerializationAttr(true)).Launch(in, out)
}

func driverLaunchEx(mod driver.Module, s driver.Stream, params []unsafe.Pointer) error {
	fn, err := mod.Function("ds4_quant_q8_1")
	if err != nil {
		return err
	}
	var attr driver.LaunchAttribute
	attr.Id = driver.LaunchAttributeProgrammaticStreamSerialization
	*attr.Value.ProgrammaticStreamSerializationAllowed() = 1
	attrs := []driver.LaunchAttribute{attr}
	return fn.LaunchKernelEx(&driver.LaunchConfig{ // want `kernel ds4_quant_q8_1 is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		GridDim:  driver.Dims(1, 1, 1),
		BlockDim: driver.Dims(256, 1, 1),
		HStream:  s,
		Attrs:    attrs,
	}, params)
}

func cudaKernelMethod(mod *cuda.Module, in, out cuda.Slice[float32]) error {
	k, err := mod.Function("ds4_quant_q8_1")
	if err != nil {
		return err
	}
	return k.WithProgrammaticStreamSerialization(true).Launch(in, out) // want `kernel ds4_quant_q8_1 is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
}

func localLauncherVar(k ds4Funcs, in, out cuda.Slice[float32], s *cuda.Stream) error {
	l := cuda.RawKernel(k.QuantBad).Grid(1, 1, 1).Block(256, 1, 1).On(s)
	l = l.WithProgrammaticStreamSerialization(true) // want `kernel ds4_quant_q8_1 is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
	return l.Launch(in, out)
}

func capturedPDLClosure(mod driver.Module, s *cuda.Stream, in, out cuda.Slice[float32]) error {
	fn, err := mod.Function("ds4_quant_q8_1")
	if err != nil {
		return err
	}
	_, err = graph.Capture(s, func() {
		_ = cuda.RawKernel(fn).Grid(1, 1, 1).Block(256, 1, 1).WithProgrammaticStreamSerialization(true).On(s).Launch(in, out) // want `kernel ds4_quant_q8_1 is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
	})
	return err
}

func graphProgrammaticEdge(g *graph.Graph, k ds4Funcs, in, out cuda.Slice[float32]) error {
	prod, _ := g.AddLauncher(cuda.RawKernel(k.RMS).Grid(1, 1, 1).Block(256, 1, 1), []any{in, out})
	badCons, _ := g.AddLauncher(cuda.RawKernel(k.QuantBad).Grid(1, 1, 1).Block(256, 1, 1), []any{out, in})
	goodCons, _ := g.AddLauncher(cuda.RawKernel(k.QuantFixed).Grid(1, 1, 1).Block(256, 1, 1), []any{out, in})
	if err := g.AddProgrammaticDependency(prod, badCons); err != nil { // want `kernel ds4_quant_q8_1 is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		return err
	}
	if err := g.AddDependencies([]*graph.Node{prod}, []*graph.Node{badCons}, graph.ProgrammaticEdgeData()); err != nil { // want `kernel ds4_quant_q8_1 is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		return err
	}
	return g.AddProgrammaticDependency(prod, goodCons)
}

func graphProgrammaticChain(g *graph.Graph, k ds4Funcs, in, out cuda.Slice[float32]) error {
	a, _ := g.AddLauncher(cuda.RawKernel(k.RMS), []any{in, out})
	b, _ := g.AddLauncher(cuda.RawKernel(k.RMS), []any{out, in})
	c, _ := g.AddLauncher(cuda.RawKernel(k.QuantFixed), []any{in, out})
	if err := g.AddProgrammaticDependency(a, b); err != nil { // want `kernel ds4_rms is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		return err
	}
	if err := g.AddDependencies([]*graph.Node{a}, []*graph.Node{b}, graph.ProgrammaticEdgeData()); err != nil { // want `kernel ds4_rms is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		return err
	}
	return g.AddProgrammaticDependency(b, c)
}

func mixedGraphEdges(g *graph.Graph, k ds4Funcs) {
	a, _ := g.AddLauncher(cuda.RawKernel(k.RMS), nil)
	ordinary, _ := g.AddLauncher(cuda.RawKernel(k.QuantBad), nil)
	dependent, _ := g.AddLauncher(cuda.RawKernel(k.RMS), nil)
	_ = g.AddDependencies( // want `kernel ds4_rms is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		[]*graph.Node{a, a},
		[]*graph.Node{ordinary, dependent},
		driver.GraphEdgeData{}, graph.ProgrammaticEdgeData(),
	)
}

func mixedSpreadGraphEdges(g *graph.Graph, k ds4Funcs) {
	a, _ := g.AddLauncher(cuda.RawKernel(k.RMS), nil)
	ordinary, _ := g.AddLauncher(cuda.RawKernel(k.QuantBad), nil)
	dependent, _ := g.AddLauncher(cuda.RawKernel(k.RMS), nil)
	_ = g.AddDependencies( // want `kernel ds4_rms is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		[]*graph.Node{a, a},
		[]*graph.Node{dependent, ordinary},
		[]driver.GraphEdgeData{graph.ProgrammaticEdgeData(), {}}...,
	)
}

func unresolvedOrdinaryDestination(g *graph.Graph, k ds4Funcs, ordinary *graph.Node) {
	a, _ := g.AddLauncher(cuda.RawKernel(k.RMS), nil)
	b, _ := g.AddLauncher(cuda.RawKernel(k.QuantBad), nil)
	_ = g.AddDependencies( // want `kernel ds4_quant_q8_1 is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		[]*graph.Node{a, a},
		[]*graph.Node{ordinary, b},
		driver.GraphEdgeData{}, graph.ProgrammaticEdgeData(),
	)
}

type ownerKernelDesc struct {
	Name                string
	HasWait             bool
	HasLaunchDependents bool
}

func ownerDeclarations() []ownerKernelDesc {
	return []ownerKernelDesc{
		{
			Name:    "ds4_quant_q8_1",
			HasWait: true, // want `owner declaration for kernel ds4_quant_q8_1 sets HasWait=true but kernel lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		},
		{
			Name:                "ds4_quant_q8_1",
			HasLaunchDependents: true, // want `owner declaration for kernel ds4_quant_q8_1 sets HasLaunchDependents=true but kernel lacks griddepcontrol.launch_dependents or cudaTriggerProgrammaticLaunchCompletion`
		},
		{
			Name:                "ds4_rms",
			HasLaunchDependents: true,
		},
		{
			Name:    "ds4_quant_q8_1_fixed",
			HasWait: true,
		},
	}
}

const sameBad = `extern "C" __global__ void same() {}`
const sameGood = `extern "C" __global__ void same() { cudaGridDependencySynchronize(); }`

func resolvedNVRTC(dev *cuda.Device, unknown driver.Module) {
	a, _ := nvrtc.Compile(sameBad)
	b, _ := nvrtc.Compile(sameGood)
	ma, _ := a.Load(dev)
	mb, _ := b.Load(dev)
	fa, _ := ma.Function("same")
	fb, _ := mb.Function("same")
	fu, _ := unknown.Function("same")
	run := func() {
		_ = cuda.RawKernel(fa).WithProgrammaticStreamSerialization(true).Launch() // want `kernel same is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize`
		_ = cuda.RawKernel(fb).WithProgrammaticStreamSerialization(true).Launch()
		_ = cuda.RawKernel(fu).WithProgrammaticStreamSerialization(true).Launch()
	}
	run()
}
