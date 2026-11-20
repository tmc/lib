package ptxpass_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

const kernel = `.version 8.8
.target sm_121a
.address_size 64
.visible .entry k(.param .u64 out)
{
	.reg .b32 %r<4>;
	.reg .b64 %rd<3>;
	ld.param.u64 %rd1, [out];
	cvta.to.global.u64 %rd2, %rd1;
	mov.u32 %r1, %tid.x;
	mul.lo.s32 %r2, %r1, 3;
	add.s32 %r3, %r2, 1;
	st.global.u32 [%rd2], %r1;
	ret;
}
`

// This example deletes the two instructions whose results are never
// stored, then instruments the kernel with a timing probe.
func Example() {
	m, err := ptxast.ParseString(kernel)
	if err != nil {
		log.Fatal(err)
	}
	changed, err := ptxpass.Run(m, ptxpass.DeadRegs{}, ptxpass.TimingProbe{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("changed:", changed)
	fmt.Print(m)
	// Output:
	// changed: [deadregs timingprobe]
	// .version 8.8
	// .target sm_121a
	// .address_size 64
	// .visible .global .align 8 .u64 __ptxprobe_k[2];
	//
	// .visible .entry k(
	// 	.param .u64 out
	// )
	// {
	// 	.reg .b64 %ptxprobe<3>;
	// 	mov.u64 %ptxprobe0, %globaltimer;
	// 	.reg .b32 %r<4>;
	// 	.reg .b64 %rd<3>;
	// 	ld.param.u64 %rd1, [out];
	// 	cvta.to.global.u64 %rd2, %rd1;
	// 	mov.u32 %r1, %tid.x;
	// 	st.global.u32 [%rd2], %r1;
	// 	mov.u64 %ptxprobe1, %globaltimer;
	// 	sub.u64 %ptxprobe2, %ptxprobe1, %ptxprobe0;
	// 	red.global.add.u64 [__ptxprobe_k], %ptxprobe2;
	// 	red.global.add.u64 [__ptxprobe_k+8], 1;
	// 	ret;
	// }
}

// This example finds the registers live on entry to each basic block.
func ExampleNewLiveness() {
	m, err := ptxast.ParseString(kernel)
	if err != nil {
		log.Fatal(err)
	}
	g := ptxpass.NewCFG(m.Func("k"))
	lv := ptxpass.NewLiveness(g)
	for _, b := range g.Blocks {
		fmt.Println(len(b.Instrs), "instructions, live in:", len(lv.In[b.Index]))
	}
	// Output:
	// 7 instructions, live in: 0
}
