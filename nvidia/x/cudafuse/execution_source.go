package cudafuse

import "fmt"

// executionBlock is the threads per block of every kernel Execute launches.
// Execute requests no dynamic shared memory.
const executionBlock = 256

// executionGrid returns the blocks Execute launches for n elements.
func executionGrid(n int) int { return (n + executionBlock - 1) / executionBlock }

// An ExecutionKernel is a kernel that Execute compiles and how it launches
// it: N is the element count it passes as the kernel's n argument, and Grid
// and Block are the blocks and threads per block, in x. Execute requests no
// dynamic shared memory.
type ExecutionKernel struct {
	FusedKernel
	N, Grid, Block int
}

// ExecutionKernels returns the kernels that Execute, or ExecuteEager if
// eager is true, compiles for p, in launch order, without a device. Execute
// compiles each with NVRTC for the device's compute capability and
// --fmad=false.
//
// A Filter's scatter kernel, and the kernels after it, depend on how many
// elements the Filter selects, which Execute counts on the device; selected
// stands in for that count. It is ignored when the Filter's input is empty.
func (p *MaterializedPlan) ExecutionKernels(eager bool, selected int) ([]ExecutionKernel, error) {
	plan, err := snapshotExecution(p, eager)
	if err != nil {
		return nil, err
	}
	if err := resolveEmptyFilter(plan); err != nil {
		return nil, err
	}
	var ks []ExecutionKernel
	add := func(f FusedKernel, n int) {
		ks = append(ks, ExecutionKernel{FusedKernel: f, N: n, Grid: executionGrid(n), Block: executionBlock})
	}
	for i, step := range plan.steps {
		if step.filter {
			n := executionCount(step.expression)
			sel := 0
			if n > 0 {
				if selected < 0 || selected > n {
					return nil, fmt.Errorf("cudafuse: Filter selects %d of %d elements", selected, n)
				}
				f, err := step.filterCountKernel(i)
				if err != nil {
					return nil, err
				}
				add(f, n)
				sel = selected
			}
			if err := resolveFilterShapes(plan, sel); err != nil {
				return nil, err
			}
			if sel > 0 {
				add(step.filterScatterKernel(i, sel), n)
			}
			continue
		}
		if step.count == 0 {
			continue
		}
		f, err := step.kernel(i)
		if err != nil {
			return nil, err
		}
		add(f, step.count)
	}
	return ks, nil
}

// kernel returns the source of step index of a plan, which is not a Filter.
func (s executionStep) kernel(index int) (FusedKernel, error) {
	return s.source(fmt.Sprintf("lazy_execution_%d", index))
}

// filterCountKernel returns the source of the count kernel of Filter step
// index of a plan.
func (s executionStep) filterCountKernel(index int) (FusedKernel, error) {
	return compileFilterCount(s.inputs, s.expression, s.predicate, s.outputs[0], fmt.Sprintf("lazy_filter_count_%d", index))
}

// filterScatterKernel returns the source of the scatter kernel of Filter
// step index of a plan, when it selects selected elements.
func (s executionStep) filterScatterKernel(index, selected int) FusedKernel {
	return compileFilterScatter(s.outputs[0], executionCount(s.expression), selected, fmt.Sprintf("lazy_filter_scatter_%d", index))
}
