package kernelbudget

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudafuse"
	"github.com/tmc/lib/nvidia/x/cudair"
)

// MaterializedPlan.Execute and ExecuteEager compile a plan's sum, scan and
// Filter steps from boundary_source.go and filter_source.go, through
// nativeExecutionOps (execution.go): nvrtcx.Compile with
// nvrtcx.WithArch(device) and --fmad=false, no headers and nvrtcx's default
// program name, launched with the block MaterializedPlan.ExecutionKernels
// reports and no dynamic shared memory. ExecutionKernels returns the
// kernels Execute compiles, and cudafuse's TestExecutionKernelsAreExecuted
// holds it to the sources and launches of the execution path.
//
// The graphs are the caller's. The units take one of each emitter branch:
// a sum with a loop and an empty sum without one, a scan (an empty scan
// launches nothing), and a Filter's count and scatter kernels, each over a
// fused pointwise expression of two inputs; the Filter selects half of its
// 4096 elements, with a predicate of a third input.

var cudafusePackage = &goPackage{dir: "nvidia/x/cudafuse", goos: "linux"}

// cudafuseProgram is the program name nvrtcx.Compile gives when the caller
// names none, as nativeExecutionOps does not.
const cudafuseProgram = "jit_program.cu"

const cudafuseLauncher = "nvidia/x/cudafuse/execution.go nativeExecutionOps"

// cudafuseExpr returns the fused pointwise expression (a+b)*a of two
// inputs of n elements.
func cudafuseExpr(n int) *cudafuse.LazyArray {
	ctx := cudafuse.NewLazyContext()
	a := cudafuse.NewLazyArray(ctx, []int{n}, cudair.Float32)
	b := cudafuse.NewLazyArray(ctx, []int{n}, cudair.Float32)
	return a.Add(b).Mul(a)
}

// cudafuseExecUnit returns the unit compiling kernel entry of the plan
// build returns, as Execute compiles it when the plan's Filter, if any,
// selects selected elements.
func cudafuseExecUnit(name string, build func() (*cudafuse.MaterializedPlan, error), selected int, entry string) unit {
	k, err := func() (cudafuse.ExecutionKernel, error) {
		p, err := build()
		if err != nil {
			return cudafuse.ExecutionKernel{}, err
		}
		ks, err := p.ExecutionKernels(false, selected)
		if err != nil {
			return cudafuse.ExecutionKernel{}, err
		}
		for _, k := range ks {
			if k.Name == entry {
				return k, nil
			}
		}
		return cudafuse.ExecutionKernel{}, fmt.Errorf("plan compiles no kernel %s", entry)
	}()
	return unit{
		name:  "cudafuse/" + name,
		archs: allArchs,
		source: func() (string, error) {
			if err != nil {
				return "", fmt.Errorf("cudafuse execution kernel: %w", err)
			}
			return k.Source, nil
		},
		nvrtc: &nvrtcProgram{
			name:    cudafuseProgram,
			headers: func() (map[string]string, error) { return nil, nil },
			options: shippedOptions(cudafusePackage, "execution.go", "nativeExecutionOps", cudafuseProgram),
		},
		kernels: []kernel{{entry: entry, block: k.Block, launcher: cudafuseLauncher}},
	}
}

func cudafuseUnits() []unit {
	sum := func(n int) func() (*cudafuse.MaterializedPlan, error) {
		return func() (*cudafuse.MaterializedPlan, error) {
			return cudafuseExpr(n).Sum()
		}
	}
	scan := func() (*cudafuse.MaterializedPlan, error) {
		return cudafuseExpr(4096).Scan("sum")
	}
	filter := func() (*cudafuse.MaterializedPlan, error) {
		ctx := cudafuse.NewLazyContext()
		a := cudafuse.NewLazyArray(ctx, []int{4096}, cudair.Float32)
		b := cudafuse.NewLazyArray(ctx, []int{4096}, cudair.Float32)
		p := cudafuse.NewLazyArray(ctx, []int{4096}, cudair.Float32)
		return a.Add(b).Mul(a).Filter(p).Materialize()
	}
	return []unit{
		cudafuseExecUnit("exec-sum", sum(4096), 0, "lazy_execution_0"),
		cudafuseExecUnit("exec-sum-empty", sum(0), 0, "lazy_execution_0"),
		cudafuseExecUnit("exec-scan", scan, 0, "lazy_execution_0"),
		cudafuseExecUnit("exec-filter-count", filter, 2048, "lazy_filter_count_0"),
		cudafuseExecUnit("exec-filter-scatter", filter, 2048, "lazy_filter_scatter_0"),
	}
}
