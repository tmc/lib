package layout_test

import (
	"fmt"
	"log"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleCheckSync() {
	// Thread 0 hands thread 32 two values through bar, waiting each time
	// for thread 32 to take the last one through ack.
	const src = `
.version 8.8
.target sm_90a
.address_size 64
.visible .entry handoff()
.reqntid 64, 1, 1
{
	.reg .pred %p<4>;
	.reg .b32 %r<4>;
	.shared .align 8 .b64 bar;
	.shared .align 8 .b64 ack;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_init_done;
	mbarrier.init.shared::cta.b64 [bar], 1;
	mbarrier.init.shared::cta.b64 [ack], 1;
$L_init_done:
	bar.sync 0;
	setp.eq.u32 %p1, %r1, 32;
	@%p1 bra $L_consumer;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_done;
	mbarrier.arrive.shared::cta.b64 _, [bar];
$L_a0:
	mbarrier.try_wait.parity.shared::cta.b64 %p2, [ack], 0;
	@!%p2 bra $L_a0;
	mbarrier.arrive.shared::cta.b64 _, [bar];
	bra.uni $L_done;
$L_consumer:
$L_w0:
	mbarrier.try_wait.parity.shared::cta.b64 %p2, [bar], 0;
	@!%p2 bra $L_w0;
	mbarrier.arrive.shared::cta.b64 _, [ack];
$L_w1:
	mbarrier.try_wait.parity.shared::cta.b64 %p2, [bar], 1;
	@!%p2 bra $L_w1;
$L_done:
	ret;
}
`
	// In the mutant thread 0 waits for parity 1 of ack, a phase thread 32
	// never completes, so the reference schedule deadlocks.
	for _, s := range []string{src, strings.Replace(src, "[ack], 0;", "[ack], 1;", 1)} {
		m, err := ptx.ParseString(s)
		if err != nil {
			log.Fatal(err)
		}
		r, err := layout.CheckSync(m.Kernels[0], layout.SyncLaunch{})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Println(r.Verdict)
		if r.Witness != nil {
			fmt.Println(r.Witness.Check, r.Witness.Lines)
		}
	}
	// Output:
	// accepted
	// rejected
	// simulate [25 35]
}
