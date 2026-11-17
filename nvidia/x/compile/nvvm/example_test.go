package nvvm_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvvm"
)

func ExampleCompile() {
	// Input validation does not require the native library.
	_, err := nvvm.Compile(nil)
	fmt.Println(err)
	// Output: nvvmx: no inputs
}

func ExampleCompileWithOptions() {
	// Options are validated before native library calls.
	_, err := nvvm.CompileWithOptions(nil, nvvm.WithArch("compute_80"), nvvm.WithOpt(3))
	fmt.Println(err)
	// Output: nvvmx: no inputs
}

func ExampleInput() {
	input := nvvm.Input{Name: "libdevice", Data: []byte{1, 2, 3}, Lazy: true}
	fmt.Println(input.Name, input.Lazy)
	// Output: libdevice true
}

func ExampleResult_Close() {
	var result nvvm.Result
	fmt.Println(result.Close())
	// Output: <nil>
}

func ExampleInferAddressSpaces() {
	ir := `
@smem = internal addrspace(3) global [16 x float] undef, align 4

define void @example() {
entry:
  %slot = alloca ptr, align 8
  store ptr addrspace(3) @smem, ptr %slot, align 8
  ret void
}
`
	_, report, err := nvvm.InferAddressSpaces([]byte(ir))
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	info := report.Slots["@example/%slot"]
	fmt.Printf("%s: state=%s effective=addrspace(%d)\n", info.Name, info.State, info.Effective)
	// Output: %slot: state=shared effective=addrspace(3)
}
