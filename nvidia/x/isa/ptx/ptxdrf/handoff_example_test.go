package ptxdrf_test

import (
	"fmt"
	"log"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxdrf"
)

func ExampleCheckTileHandoff() {
	const producer = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry prod(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.f32 %f1, 0f3F800000;
	st.global.f32 [%rd1], %f1;
	bar.sync 0;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_done;
	atom.release.gpu.global.add.u32 %r2, [%rd2], 1;
L_done:
	ret;
}
`
	const consumer = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry cons(.param .u64 data, .param .u64 sem)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .f32 %f<2>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd1, [data];
	ld.param.u64 %rd2, [sem];
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra L_after;
L_spin:
	ld.acquire.gpu.global.u32 %r2, [%rd2];
	setp.lt.u32 %p2, %r2, 1;
	@%p2 bra L_spin;
L_after:
	bar.sync 0;
	ld.global.f32 %f1, [%rd1];
	ret;
}
`
	opt := ptxdrf.HandoffOptions{
		MultiThreadProducer: true,
		MultiThreadConsumer: true,
	}
	for _, p := range []string{
		producer,
		strings.Replace(producer, "atom.release.gpu.global.add.u32", "atom.relaxed.gpu.global.add.u32", 1),
	} {
		rep, err := ptxdrf.CheckTileHandoff([]byte(p), []byte(consumer), opt)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(rep.Verdict)
		for _, f := range rep.Findings {
			fmt.Println(f.Side, f.Kind)
		}
	}
	// Output:
	// proved
	// race
	// producer missing-release
}
