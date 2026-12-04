package ptxhazard_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
)

func ExampleCheckPTX() {
	src := []byte(`.version 8.0
.target sm_90
.address_size 64
.entry cluster_sync() {
    barrier.cluster.arrive;
    ret;
}
`)
	findings, err := ptxhazard.CheckPTX(src)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, f := range findings {
		fmt.Printf("%s:%d: %s: %s\n", f.Function, f.Line, f.Severity, f.Rule)
	}
	// Output:
	// cluster_sync:5: error: cluster-barrier
}

func ExampleCheckRanges() {
	src := []byte(`.version 8.3
.target sm_90
.address_size 64
.visible .entry pack(.param .u64 sf, .param .u32 mn, .param .u32 sf_k) {
	.reg .pred %p<2>;
	.reg .b32 %r<4>;
	.reg .b64 %rd<4>;
	ld.param.u64 %rd0, [sf];
	ld.param.u32 %r0, [mn];
	ld.param.u32 %r1, [sf_k];
	mov.u32 %r2, %tid.x;
	setp.ge.u32 %p0, %r2, %r1;
	@%p0 bra done;
	mul.lo.s32 %r3, %r2, %r0;
	cvt.u64.u32 %rd1, %r3;
	add.s64 %rd2, %rd0, %rd1;
	ld.global.u32 %r3, [%rd2];
done:
	ret;
}
`)
	// The host bounds mn*sf_k, so row < sf_k keeps row*mn in range.
	c := ptxhazard.DefaultContract()
	c.Products = []ptxhazard.Product{{Terms: []string{"p1", "p2"}, Max: 1<<32 - 1}}
	for _, k := range []*ptxhazard.Contract{nil, c} {
		sites, err := ptxhazard.CheckRanges(src, k)
		if err != nil {
			fmt.Println(err)
			return
		}
		for _, s := range sites {
			fmt.Printf("%d: %v: safe iff %s\n", s.Line, s.Verdict, s.Pre)
		}
	}
	// Output:
	// 14: overflow-witness: safe iff ntid.x*p1 <= 4294967295
	// 14: proved-safe: safe iff p1*p2 <= 4294967295
}
