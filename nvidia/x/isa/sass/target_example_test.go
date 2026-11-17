package sass_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleDisassembly_Target() {
	d, err := sass.ParseString(".target sm_121\nFunction : kernel\n/*0000*/ EXIT;\n")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(d.Target)
	// Output: sm_121
}
