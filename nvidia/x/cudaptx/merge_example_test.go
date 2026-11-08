package cudaptx_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cudaptx"
)

func ExampleMergeModules() {
	primaryPTX := `.version 8.0
.target sm_90
.address_size 64

.extern .global .align 4 .b8 I_VideoBuffer[];
.extern .func (.param .b32 retval) gpu_doom_tick(.param .u32 frame);

.visible .entry megakernel(.param .u32 step) {
	.reg .b32 %r<3>;
	ld.param.u32 %r1, [step];
	{
		.param .b32 p0;
		st.param.u32 [p0+0], %r1;
		.param .b32 ret0;
		call.uni (ret0), gpu_doom_tick, (p0);
		ld.param.b32 %r2, [ret0+0];
	}
	ret;
}`

	libraryPTX := `.version 8.5
.target sm_90
.address_size 64

.visible .global .align 4 .b8 I_VideoBuffer[64000];

.visible .func (.param .b32 retval) gpu_doom_tick(.param .u32 frame) {
	.reg .b32 %r<3>;
	ld.param.u32 %r1, [frame];
	add.s32 %r2, %r1, 1;
	st.param.b32 [retval+0], %r2;
	ret;
}`

	merged, err := cudaptx.MergeModules(primaryPTX, libraryPTX, cudaptx.MergeOptions{
		DropExternGlobals: []string{"I_VideoBuffer"},
	})
	if err != nil {
		log.Fatalf("merge PTX: %v", err)
	}

	mod, err := cudaptx.ParseString(merged)
	if err != nil {
		log.Fatalf("parse merged PTX: %v", err)
	}

	fmt.Printf("Version: %s, Target: %s\n", mod.Version, mod.Target)
	for _, k := range mod.Kernels {
		fmt.Printf("%s: entry=%t body=%t\n", k.Name, k.Entry, k.Body)
	}

	// Output:
	// Version: 8.5, Target: sm_90
	// gpu_doom_tick: entry=false body=true
	// megakernel: entry=true body=true
}
