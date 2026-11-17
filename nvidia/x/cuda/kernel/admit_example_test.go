package kernel_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleRegistry() {
	var r kernel.Registry
	// A check every kernel must pass, wherever it is admitted.
	r.Register(kernel.Func{Name: "image", Fn: func(s kernel.Subject) error {
		if s.Point == kernel.Load && len(s.Image) == 0 {
			return &kernel.Refusal{Kernel: s.Kernel, Kind: "image", Param: -1, Reason: "empty module image"}
		}
		return nil
	}})
	// A check particular to one binding.
	args := kernel.Func{Name: "args", Fn: func(s kernel.Subject) error {
		if len(s.Args) != 2 {
			return &kernel.Refusal{Kernel: s.Kernel, Kind: "args", Param: -1, Reason: fmt.Sprintf("%d arguments, want 2", len(s.Args))}
		}
		return nil
	}}
	fmt.Println(r.Admit(kernel.Subject{Point: kernel.Load, Kernel: "copy"}))
	fmt.Println(r.Admit(kernel.Subject{Point: kernel.Bind, Kernel: "copy", Args: []any{1}}, args))
	fmt.Println(r.Admit(kernel.Subject{Point: kernel.Bind, Kernel: "copy", Args: []any{1, 2}}, args))
	// Output:
	// copy: empty module image
	// copy: 1 arguments, want 2
	// <nil>
}
