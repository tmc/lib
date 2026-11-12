package cudahotswap

import (
	"context"
	"errors"
	"fmt"
	"io"
)

// A compile unit of two files is registered as one module. Each step acquires
// one generation, and a push replaces both entries together or neither. The
// loader here is a host stand-in; NVRTCLoader compiles and loads on a device.
func ExampleModule() {
	ctx := context.Background()
	s, err := NewService(new(moduleTestLoader))
	if err != nil {
		fmt.Println(err)
		return
	}
	s.acquire = func(context.Context, string) (io.Closer, error) { return new(serviceCloser), nil }
	defer s.Close(ctx)
	unit := func(shared string) ModuleSource {
		return ModuleSource{
			Files:   []ModuleFile{{Name: "shared.cuh", Code: shared}, {Name: "kernels.cu", Code: "kernel scale u32\nkernel axpy u32 u32"}},
			Entries: []string{"scale", "axpy"},
		}
	}
	m, err := RegisterModule(ctx, s, "unit", unit("tag 1"), "original")
	if err != nil {
		fmt.Println(err)
		return
	}
	scale, _ := m.Handle("scale") // Bound once, valid in every generation.
	axpy, _ := m.Handle("axpy")
	step := func() {
		step, err := m.Begin()
		if err != nil {
			fmt.Println(err)
			return
		}
		defer step.End(ctx)
		fmt.Printf("generation %d: images %d and %d\n", step.State().Generation, step.Function(scale)>>16, step.Function(axpy)>>16)
	}
	m.SetCheck(ModuleCheck{Step: func(_ context.Context, candidate *Step) error {
		if candidate.Function(scale)>>16 == 13 {
			return errors.New("candidate step differs")
		}
		return nil
	}}, "step check")

	step()
	result, err := m.Push(ctx, unit("tag 2"), "edit")
	fmt.Println(result.Published, err)
	step()
	for _, shared := range []string{"tag 3\n#error", "tag 13"} {
		result, err = m.Push(ctx, unit(shared), "bad edit")
		fmt.Println(result.Published, result.Report.Outcome, result.Selected.Generation)
	}
	step()
	state, err := m.Revert(ctx, "revert")
	fmt.Println(state.Generation, state.Version, err)
	step()
	// Output:
	// generation 1: images 1 and 1
	// true <nil>
	// generation 2: images 2 and 2
	// false compile_error 2
	// false wrong_answer 2
	// generation 2: images 2 and 2
	// 3 1 <nil>
	// generation 3: images 1 and 1
}
