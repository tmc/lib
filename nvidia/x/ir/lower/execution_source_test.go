package lower

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
)

// recordLaunches wraps ops to record each kernel compiled and the element
// count it is launched with, as an ExecutionKernel.
func recordLaunches(ops executionOps, got *[]ExecutionKernel) executionOps {
	compile := ops.compile
	ops.compile = func(f FusedKernel) (*executionKernel, error) {
		k, err := compile(f)
		if k != nil && k.launch != nil {
			launch := k.launch
			k.launch = func(ptrs []driver.DevicePtr, n int) error {
				*got = append(*got, ExecutionKernel{FusedKernel: f, N: n, Grid: executionGrid(n), Block: executionBlock})
				return launch(ptrs, n)
			}
		}
		return k, err
	}
	return ops
}

// bindProbe binds the values of each input to host-simulated storage of a
// new probe.
func bindProbe(data map[*LazyNode][]float32) (*filterProbe, map[string]executionInput) {
	probe := &filterProbe{storage: make(map[driver.DevicePtr][]float32)}
	dev := new(cuda.Device)
	bindings := make(map[string]executionInput)
	for node, values := range data {
		ptr := driver.DevicePtr(node.ID * 8192)
		probe.storage[ptr] = slices.Clone(values)
		bindings[node.Name()] = executionInput{description: executionBindingDescription{shape: slices.Clone(node.Shape), dtype: node.DType, length: len(values), ptr: uint64(ptr), bytes: uint64(len(values)) * 4, device: dev}, borrow: func(*cuda.Device) (driver.DevicePtr, func(), error) {
			return ptr, func() {}, nil
		}}
	}
	return probe, bindings
}

// TestExecutionKernelsAreExecuted checks that ExecutionKernels returns
// exactly the kernels the execution path compiles and launches, source
// byte for byte and launch, for graphs covering every step kind:
// pointwise, sum, empty sum, scan, and a Filter with each consumer and
// selection, eager and fused.
func TestExecutionKernelsAreExecuted(t *testing.T) {
	filterHostOnly(t)
	// A build returns the plan, the probe and bindings to run it on,
	// and how many elements its Filter, if any, selects.
	type build func(t *testing.T, eager bool) (*MaterializedPlan, *executionPlan, *filterProbe, map[string]executionInput, int)
	ramp := func(n int, scale float32) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(i+1) * scale
		}
		return v
	}
	reduce := func(n int, scan bool) build {
		return func(t *testing.T, eager bool) (*MaterializedPlan, *executionPlan, *filterProbe, map[string]executionInput, int) {
			ctx := NewLazyContext()
			a := NewLazyArray(ctx, []int{n}, cudair.Float32)
			b := NewLazyArray(ctx, []int{n}, cudair.Float32)
			x := a.Add(b).Mul(a).Map("neg")
			var p *MaterializedPlan
			var err error
			if scan {
				p, err = x.Scan("sum")
			} else {
				p, err = x.Sum()
			}
			if err != nil {
				t.Fatal(err)
			}
			plan, err := snapshotExecution(p, eager)
			if err != nil {
				t.Fatal(err)
			}
			probe, bindings := bindProbe(map[*LazyNode][]float32{a.Node: ramp(n, 0.25), b.Node: ramp(n, 0.125)})
			return p, plan, probe, bindings, 0
		}
	}
	filter := func(consumer, mode string) build {
		return func(t *testing.T, eager bool) (*MaterializedPlan, *executionPlan, *filterProbe, map[string]executionInput, int) {
			predicate := make([]float32, 129)
			selected := 0
			for i := range predicate {
				if mode == "all" || mode == "alternating" && i%2 == 0 {
					predicate[i] = 1
					selected++
				}
			}
			p, plan, probe, bindings, _ := prepareFilter(t, predicate, consumer, eager)
			return p, plan, probe, bindings, selected
		}
	}
	builds := map[string]build{
		"sum":       reduce(1003, false),
		"sum-empty": reduce(0, false),
		"scan":      reduce(1003, true),
	}
	for _, consumer := range []string{"filter", "pointwise", "scan", "sum"} {
		for _, mode := range []string{"none", "alternating", "all"} {
			builds["filter-"+consumer+"-"+mode] = filter(consumer, mode)
		}
	}
	for _, name := range slices.Sorted(func(yield func(string) bool) {
		for k := range builds {
			if !yield(k) {
				return
			}
		}
	}) {
		for _, eager := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/eager=%v", name, eager), func(t *testing.T) {
				p, plan, probe, bindings, selected := builds[name](t, eager)
				want, err := p.ExecutionKernels(eager, selected)
				if err != nil {
					t.Fatal(err)
				}
				var dev *cuda.Device
				for _, b := range bindings {
					dev = b.description.device
				}
				var got []ExecutionKernel
				e, err := executePlanInputs(context.Background(), plan, dev, bindings, recordLaunches(probe.ops(), &got))
				if e != nil {
					defer e.Close()
				}
				if err != nil {
					t.Fatal(err)
				}
				if len(got) == 0 {
					t.Fatal("no kernel launched")
				}
				if len(got) != len(want) {
					t.Fatalf("executed %d kernels, ExecutionKernels returns %d", len(got), len(want))
				}
				for i := range got {
					if !reflect.DeepEqual(got[i], want[i]) {
						t.Errorf("kernel %d: executed %s n=%d, ExecutionKernels returns %s n=%d (sources equal: %v)",
							i, got[i].Name, got[i].N, want[i].Name, want[i].N, got[i].Source == want[i].Source)
					}
				}
			})
		}
	}
}

func TestExecutionKernelsRefusesSelection(t *testing.T) {
	p, _, _, _, _ := prepareFilter(t, []float32{1, 0, 1}, "filter", false)
	for _, selected := range []int{-1, 4} {
		if _, err := p.ExecutionKernels(false, selected); err == nil {
			t.Errorf("ExecutionKernels(false, %d) of 3 elements: no error", selected)
		}
	}
}
