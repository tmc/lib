package ptxlib_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/swepretrain/ptxlib"
)

func Example() {
	src := ptxlib.Compose(ptxlib.FastMath(), ptxlib.StMatrix())
	flags := ptxlib.FastMathPreset("sm_121a").WithMaxRegs(128).Flags()
	fmt.Println(strings.Contains(src, "fast_sigmoid_bf16x2"))
	fmt.Println(strings.Contains(src, "stmatrix_m8n8_x4_trans"))
	fmt.Println(flags[0], flags[1], flags[len(flags)-1])
	// Output:
	// true
	// true
	// --gpu-architecture=sm_121a --use_fast_math --maxrregcount=128
}

func ExampleFastMathPreset() {
	p := ptxlib.FastMathPreset("sm_121a")
	fmt.Println(strings.Join(p.Flags(), " "))
	// Output:
	// --gpu-architecture=sm_121a --use_fast_math --ftz=true --prec-div=false --prec-sqrt=false --fmad=true
}

func ExampleIEEEExactPreset() {
	p := ptxlib.IEEEExactPreset("sm_121a")
	fmt.Println(strings.Join(p.Flags(), " "))
	// Output:
	// --gpu-architecture=sm_121a --ftz=false --prec-div=true --prec-sqrt=true --fmad=false
}
