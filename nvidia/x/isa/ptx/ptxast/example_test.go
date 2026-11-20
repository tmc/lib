package ptxast_test

import (
	"fmt"
	"log"
	"os"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

const scale = `.version 9.0
.target sm_90
.address_size 64
.visible .entry scale(.param .u64 p)
{
	.reg .b64 %rd<3>;
	.reg .f32 %f<3>;
	ld.param.u64 %rd1, [p];
	cvta.to.global.u64 %rd2, %rd1;
	ld.global.f32 %f1, [%rd2+4];
	mul.rn.f32 %f2, %f1, 0f40000000;
	st.global.f32 [%rd2+4], %f2;
	ret;
}
`

// This example parses a kernel, turns its multiply into an add, and
// prints the result.
func Example() {
	m, err := ptxast.ParseString(scale)
	if err != nil {
		log.Fatal(err)
	}
	for _, in := range ptxast.Instrs(m.Func("scale").Body) {
		if in.Mnemonic == "mul" {
			in.Mnemonic = "add"
		}
	}
	ptxast.Print(os.Stdout, m)
	// Output:
	// .version 9.0
	// .target sm_90
	// .address_size 64
	//
	// .visible .entry scale(
	// 	.param .u64 p
	// )
	// {
	// 	.reg .b64 %rd<3>;
	// 	.reg .f32 %f<3>;
	// 	ld.param.u64 %rd1, [p];
	// 	cvta.to.global.u64 %rd2, %rd1;
	// 	ld.global.f32 %f1, [%rd2+4];
	// 	add.rn.f32 %f2, %f1, 0f40000000;
	// 	st.global.f32 [%rd2+4], %f2;
	// 	ret;
	// }
}

// This example lists the operands of an instruction by kind.
func ExampleInstr() {
	m, err := ptxast.ParseString(scale)
	if err != nil {
		log.Fatal(err)
	}
	in := ptxast.Instrs(m.Func("scale").Body)[2]
	fmt.Println(in.Opcode())
	for _, x := range in.Args {
		switch x := x.(type) {
		case *ptxast.Reg:
			fmt.Println("register", x.Name)
		case *ptxast.Addr:
			fmt.Println("address", ptxast.FormatOperand(x.Base), "offset", x.Offset)
		}
	}
	// Output:
	// ld.global.f32
	// register %f1
	// address %rd2 offset 4
}
