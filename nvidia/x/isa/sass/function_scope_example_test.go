package sass_test

import (
	"encoding/hex"
	"fmt"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func ExampleCubinImage_FunctionIndex() {
	raw, err := os.ReadFile("testdata/asyncbuf.sm121a.cubin.hex")
	if err != nil {
		panic(err)
	}
	cubin, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		panic(err)
	}
	im, err := sass.OpenCubin(cubin)
	if err != nil {
		panic(err)
	}
	// The index selects one kernel for nvdisasm (Options.Functions).
	for _, k := range []string{"double_buffer", "triple_buffer"} {
		i, err := im.FunctionIndex(k)
		fmt.Println(k, i, err)
	}
	_, err = im.FunctionIndex("missing")
	fmt.Println(err)
	// Output:
	// double_buffer 37 <nil>
	// triple_buffer 35 <nil>
	// function missing: no function symbol for .text.missing
}
