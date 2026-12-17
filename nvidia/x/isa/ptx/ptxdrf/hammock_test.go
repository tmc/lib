package ptxdrf

import (
	"fmt"
	"testing"
)

// TestHammockNote checks that a branch whose outcome is unknown per
// thread names the first instruction of its region the checker cannot
// skip, the same on every run.
func TestHammockNote(t *testing.T) {
	src := orderingHead + `
	ld.global.u32 %r3, [%rd5];
	setp.eq.u32 %p3, %r3, 0;
	@%p3 bra $L_else;
	ld.shared.u32 %r4, [x];
	bra $L_end;
$L_else:
	bar.sync 0;
$L_end:
	ret;
}
`
	const want = "[{22 branch outcome unknown per thread, and its region has a memory access that may be shared at line 23}]"
	for range 50 {
		rs, err := Check([]byte(src), Options{})
		if err != nil {
			t.Fatal(err)
		}
		if got := fmt.Sprint(rs[0].Unknown); got != want {
			t.Fatalf("unknown %s, want %s", got, want)
		}
	}
}
