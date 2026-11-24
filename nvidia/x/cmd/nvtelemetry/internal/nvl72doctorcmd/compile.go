package nvl72doctorcmd

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/fabric/nvl72"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	isaptx "github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

// A kernel is one emitted translation unit the compile checks build, and
// one row of the rack kernel list.
//
// emit returns its source for arch and the dynamic shared memory one block
// uses, or ok false if the kernel is not meant for arch. A kernel with a
// nil emit has no device build: device says why, and it appears in the
// list only so the list is complete.
type kernel struct {
	name     string
	source   string // where the source is, relative to the repository root
	launched bool   // the first rack run launches it
	ptx      bool   // emit returns PTX, not CUDA C++
	// waits declares the wait census of a PTX kernel, which the CUDA
	// source scan cannot read. It is empty for CUDA C++ kernels.
	waits  string
	device string
	// minToolkit is the oldest toolkit that can build the kernel, or the
	// zero Version if the build is not known to need a newer one than the
	// profile's.
	minToolkit cudatool.Version
	emit       func(arch string) (src string, shared int, ok bool, err error)
}

func blackwellDatacenter(arch string) bool {
	return strings.HasPrefix(arch, "sm_100") || strings.HasPrefix(arch, "sm_103")
}

func consumerBlackwell(arch string) bool { return strings.HasPrefix(arch, "sm_12") }

// tile emits g for arch. On a 99 KiB part it drops to two stages, as the
// llama-infer plans do, when three do not fit.
func tile(g cudalower.TileGEMM, want func(string) bool) func(string) (string, int, bool, error) {
	return func(arch string) (string, int, bool, error) {
		if want != nil && !want(arch) {
			return "", 0, false, nil
		}
		if limit := sharedPerBlock[strings.TrimSuffix(arch, "a")]; limit > 0 && g.SharedBytes() > limit {
			g.Stages = 2
		}
		src, err := g.Source()
		return src, g.SharedBytes(), true, err
	}
}

func source(f func() (string, error), want func(string) bool) func(string) (string, int, bool, error) {
	return func(arch string) (string, int, bool, error) {
		if want != nil && !want(arch) {
			return "", 0, false, nil
		}
		src, err := f()
		return src, 0, true, err
	}
}

// fabricSizes are the message sizes, in bytes, of the fabric kernels in
// the rack kernel list. cudafabric bakes the size into the kernel.
var fabricSizes = []int{16, 256, 4096, 32768}

// fabricToolkit is the toolkit that builds cudafabric's PTX, which is
// emitted as PTX ISA 9.5 (fabric_emit.go) and which the repository ties
// to isaptx.PTXISAToolkit.
var fabricToolkit = cudatool.V(13, 5)

// fabricWaits is the declared wait census of a cudafabric kernel.
const fabricWaits = "unbounded: the leader spins on mbarrier.try_wait for the fabric completion with no deadline (cudafabric emit.go, label WAIT)"

// kernels returns the rack kernel list and compile suite: lane 56's fabric
// put, get, red and pullred kernels at each of fabricSizes, the e-graph
// tile GEMMs the llama-infer plans emit (BF16 and grouped NVFP4 MoE), the
// sm_12x FP4 mma.sync path, the sm_100a/sm_103a tcgen05 block-scaled GEMM,
// the NVL72 multimem collectives at 72 ranks, and the descriptor fan-out
// and drill kernel, which has no device build.
func kernels() []kernel {
	bf16 := cudalower.TileGEMM{Name: "doctor_tile_bf16", N: 2304, K: 8192, Weight: cudalower.WeightBF16, Out: cudalower.BF16}
	moe := cudalower.TileGEMM{Name: "doctor_moe_w13_nvfp4", N: 8192, K: 4096, Weight: cudalower.WeightNVFP4, Out: cudalower.BF16,
		Grouped: true, Gather: true, GLU: true, Epilogue: cudalower.MustLambda("(mul (silu $0) $1)")}
	fp4 := cudalower.TileGEMM{Name: "doctor_tile_fp4_mma", N: 2304, K: 8192, Weight: cudalower.WeightNVFP4, Out: cudalower.BF16, BlackwellFP4: true}
	ar := nvl72.AllReduceResidualRMSNorm{Name: "doctor_allreduce_rmsnorm", Cols: 8192, Ranks: 72, DType: cuda.BF16}
	combine := nvl72.NVLinkMoECombine{Name: "doctor_moe_combine", Cols: 8192, TopK: 8, Ranks: 72, DType: cuda.BF16}
	var ks []kernel
	for _, op := range []nvl72.Operation{nvl72.Put, nvl72.Get, nvl72.Reduce, nvl72.PullReduce} {
		for _, n := range fabricSizes {
			ks = append(ks, kernel{
				name:       fmt.Sprintf("fabric_%s_%d", op, n),
				source:     "nvidia/x/fabric/nvl72/fabric_emit.go",
				launched:   true,
				ptx:        true,
				waits:      fabricWaits,
				minToolkit: fabricToolkit,
				emit:       fabric(op, n),
			})
		}
	}
	return append(ks,
		kernel{name: "rack_fanout", source: "nvidia/x/fabric/nvl72/fanout.cu", launched: true,
			device: "host emulation only: the kernel uses cudahostemu's eg_emu_rank and eg_emu_nvlink_barrier, and tray memory shared between emulated GPUs; no device build exists"},
		kernel{name: "tile_bf16", source: "nvidia/x/egraph/cudalower/tile.go", emit: tile(bf16, nil)},
		kernel{name: "moe_w13_nvfp4", source: "nvidia/x/egraph/cudalower/tile.go", emit: tile(moe, nil)},
		kernel{name: "tile_fp4_mma", source: "nvidia/x/egraph/cudalower/tile.go", emit: tile(fp4, consumerBlackwell)},
		kernel{name: "tcgen05_scale_vec_4x", source: "nvidia/x/tile/tcgen05/gb300.go", emit: source(tcgen05.TCGen05ScaleVec4XGEMM{}.CUDAFile, blackwellDatacenter)},
		kernel{name: "allreduce_rmsnorm_72", source: "nvidia/x/fabric/nvl72/collective.go", emit: source(ar.Source, nil)},
		kernel{name: "moe_combine_72", source: "nvidia/x/fabric/nvl72/collective.go", emit: source(combine.Source, nil)},
	)
}

// fabric emits cudafabric's kernel for op at n bytes, for the targets
// cudafabric emits.
func fabric(op nvl72.Operation, n int) func(string) (string, int, bool, error) {
	return func(arch string) (string, int, bool, error) {
		switch arch {
		case "sm_100a", "sm_103a", "sm_121a":
		default:
			return "", 0, false, nil
		}
		src, err := nvl72.FabricPlan{Operation: op, Bytes: n, Target: arch}.EmitPTX()
		return src, 0, true, err
	}
}

// compileSuite compiles every kernel meant for each arch with nvcc and
// reads ptxas's resource report. It needs a toolkit, not a GPU.
func compileSuite(ctx context.Context, nvcc string, archs []string, timeout time.Duration) []Compile {
	var cs []Compile
	dir, err := os.MkdirTemp("", "nvl72doctor")
	if err != nil {
		return []Compile{{Kernel: "suite", Error: err.Error()}}
	}
	defer os.RemoveAll(dir)
	for _, arch := range archs {
		for _, k := range kernels() {
			c, _, ok := compileKernel(ctx, nvcc, dir, k, arch, timeout)
			if ok {
				cs = append(cs, c)
			}
		}
	}
	return cs
}

// A build is what compiling one kernel left behind: the cubin and the
// compiler's output.
type build struct {
	cubin []byte
	log   []byte
}

// compileKernel compiles k for arch in dir. It returns ok false if k has
// no device build or is not meant for arch.
func compileKernel(ctx context.Context, nvcc, dir string, k kernel, arch string, timeout time.Duration) (Compile, build, bool) {
	if k.emit == nil {
		return Compile{}, build{}, false
	}
	src, shared, ok, err := k.emit(arch)
	if !ok {
		return Compile{}, build{}, false
	}
	c := Compile{Kernel: k.name, Arch: arch, DynamicShared: shared}
	if k.minToolkit.Valid() && err == nil {
		if v, ok := nvccVersion(ctx, nvcc); ok && v.Compare(k.minToolkit) < 0 {
			c.NotRun = fmt.Sprintf("requires toolkit %s, found %s", k.minToolkit, v)
			return c, build{}, true
		}
	}
	start := time.Now()
	var b build
	if err != nil {
		c.Error = fmt.Sprintf("emit: %v", err)
	} else if b, err = compileOne(ctx, nvcc, dir, k, src, &c, timeout); err != nil {
		c.Error = err.Error()
	}
	c.Seconds = time.Since(start).Seconds()
	return c, b, true
}

// nvccVersion returns the toolkit version nvcc reports.
func nvccVersion(ctx context.Context, nvcc string) (cudatool.Version, bool) {
	res, err := cudatool.Run(ctx, nvcc, "", nil, "--version")
	if err != nil {
		return cudatool.Version{}, false
	}
	return cudatool.ParseVersion(res.Stdout)
}

// compileOne compiles src in dir. It names files relative to dir, the
// compiler's working directory, so no build-host path reaches the cubin
// or the log.
func compileOne(ctx context.Context, nvcc, dir string, k kernel, src string, c *Compile, timeout time.Duration) (build, error) {
	in, out := k.name+".cu", k.name+".cubin"
	if k.ptx {
		in = k.name + ".ptx"
	}
	if err := os.WriteFile(filepath.Join(dir, in), []byte(src), 0o644); err != nil {
		return build{}, err
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	res, err := cudatool.Run(ctx, nvcc, dir, nil, "-std=c++17", "-O3", "-cubin", "-arch="+c.Arch, "-Xptxas", "-v", "-o", out, in)
	log := append(res.Stdout, res.Stderr...)
	if err != nil {
		if res.ExitCode > 0 {
			return build{log: log}, fmt.Errorf("nvcc exit %d: %s", res.ExitCode, errorLines(log, 3))
		}
		return build{log: log}, fmt.Errorf("nvcc: %w", err)
	}
	rep, err := isaptx.ParsePTXASInfo(bytes.NewReader(log))
	if err != nil {
		return build{log: log}, fmt.Errorf("ptxas report: %w", err)
	}
	for _, f := range rep.Functions() {
		c.SpillBytes += f.SpillStores + f.SpillLoads
		if !f.Entry {
			continue
		}
		c.Entries++
		c.MaxRegisters = max(c.MaxRegisters, f.Registers)
		c.StaticShared = max(c.StaticShared, f.SharedMem)
	}
	cubin, err := os.ReadFile(filepath.Join(dir, out))
	if err != nil {
		return build{log: log}, err
	}
	return build{cubin: cubin, log: log}, nil
}

// errorLines returns the first n lines of compiler output that report an
// error, and how many more there were.
func errorLines(b []byte, n int) string {
	var lines []string
	for line := range strings.Lines(string(b)) {
		if strings.Contains(line, "error") {
			lines = append(lines, strings.TrimSpace(line))
		}
	}
	if len(lines) > n {
		return fmt.Sprintf("%s (and %d more)", strings.Join(lines[:n], "; "), len(lines)-n)
	}
	return strings.Join(lines, "; ")
}
