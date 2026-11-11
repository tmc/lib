package cudaptx_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaptx"
)

func ExampleStopRuns() {
	// A tile loop: 100 trips of a counted inner loop, then a volatile
	// read of the flag, which is the stop point.
	src := `.version 9.5
.target sm_121a
.address_size 64
.visible .entry tile(.param .u64 tile_param_0)
{
	.reg .pred %p<3>;
	.reg .b32 %r<4>;
	.reg .b64 %rd<3>;
	ld.param.u64 %rd1, [tile_param_0];
	cvta.to.global.u64 %rd2, %rd1;
TILE:
	mov.b32 %r1, 0;
WORK:
	add.s32 %r1, %r1, 1;
	setp.ne.s32 %p1, %r1, 100;
	@%p1 bra WORK;
	ld.volatile.global.u32 %r2, [%rd2];
	setp.eq.s32 %p2, %r2, 0;
	@%p2 bra TILE;
	ret;
}`
	m, err := cudaptx.ParseString(src)
	if err != nil {
		fmt.Println(err)
		return
	}
	k := m.Kernel("tile")
	rb, err := cudaptx.StopRuns(k, func(i int) bool {
		return strings.HasPrefix(k.Instructions[i].Opcode, "ld.volatile")
	})
	// The longest run is from the entry: ld.param, cvta and mov, 100
	// trips of add, setp and bra, then the flag read.
	fmt.Println(len(rb.Stops), rb.MaxRun, err)
	// Output:
	// 1 304 <nil>
}
