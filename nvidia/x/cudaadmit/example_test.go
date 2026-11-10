package cudaadmit_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaadmit"
)

func Example() {
	var r cudaadmit.Registry
	// A check every kernel must pass, wherever it is admitted.
	r.Register(cudaadmit.Func{Name: "image", Fn: func(s cudaadmit.Subject) error {
		if s.Point == cudaadmit.Load && len(s.Image) == 0 {
			return &cudaadmit.Refusal{Kernel: s.Kernel, Kind: "image", Param: -1, Reason: "empty module image"}
		}
		return nil
	}})
	// A check particular to one binding.
	args := cudaadmit.Func{Name: "args", Fn: func(s cudaadmit.Subject) error {
		if len(s.Args) != 2 {
			return &cudaadmit.Refusal{Kernel: s.Kernel, Kind: "args", Param: -1, Reason: fmt.Sprintf("%d arguments, want 2", len(s.Args))}
		}
		return nil
	}}
	fmt.Println(r.Admit(cudaadmit.Subject{Point: cudaadmit.Load, Kernel: "copy"}))
	fmt.Println(r.Admit(cudaadmit.Subject{Point: cudaadmit.Bind, Kernel: "copy", Args: []any{1}}, args))
	fmt.Println(r.Admit(cudaadmit.Subject{Point: cudaadmit.Bind, Kernel: "copy", Args: []any{1, 2}}, args))
	// Output:
	// copy: empty module image
	// copy: 1 arguments, want 2
	// <nil>
}
