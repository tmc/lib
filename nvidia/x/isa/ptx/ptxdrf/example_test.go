package ptxdrf_test

import (
	"fmt"
	"log"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxdrf"
)

func ExampleCheck() {
	// Thread 0 writes a word that thread 32 reads after a barrier.
	const src = `
.version 8.0
.target sm_90
.address_size 64
.visible .entry handoff()
.reqntid 64, 1, 1
{
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.shared .align 4 .b32 word;
	mov.u32 %r1, %tid.x;
	setp.ne.u32 %p1, %r1, 0;
	@%p1 bra $L_skip;
	st.shared.u32 [word], 7;
$L_skip:
	bar.sync 0;
	setp.ne.u32 %p1, %r1, 32;
	@%p1 bra $L_done;
	ld.shared.u32 %r2, [word];
$L_done:
	ret;
}
`
	for _, s := range []string{src, strings.Replace(src, "bar.sync 0;", "", 1)} {
		rs, err := ptxdrf.Check([]byte(s), ptxdrf.Options{})
		if err != nil {
			log.Fatal(err)
		}
		r := rs[0]
		fmt.Println(r.Verdict, r.Pairs)
		for _, x := range r.Races {
			fmt.Println(x.First.Line, x.First.Thread, x.Second.Line, x.Second.Thread, x.Address)
		}
	}
	// Output:
	// proved 1
	// race 1
	// 14 0 19 32 1*&word + 0
}
