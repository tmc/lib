package cudaptx_test

import (
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cudaptx"
)

func ExampleSpecializeRegBudget() {
	ptx := `.version 8.5
.target sm_90a
.address_size 64

.visible .func gpu_doom_worker_always(.param .u32 tid) {
	.reg .b32 %r<2>;
	ld.param.u32 %r1, [tid];
	ret;
}

.visible .entry go_partitioned_vm(.param .u64 params_ptr) {
	.reg .b32 %r<4>;
	ret;
}`

	specialized, rep, err := cudaptx.SpecializeRegBudget(ptx, cudaptx.RegBudgetConfig{
		EntryMaxRegs:      map[string]int{"go_partitioned_vm": 64},
		ColdNoInlineFuncs: []string{"gpu_doom_worker_always"},
		DynamicSetMaxNReg: true,
	})
	if err != nil {
		log.Fatalf("specialize reg budget: %v", err)
	}

	mod, err := cudaptx.ParseString(specialized)
	if err != nil {
		log.Fatalf("parse specialized PTX: %v", err)
	}

	incPTX, err := cudaptx.EmitSetMaxNRegPTX("inc", 64)
	if err != nil {
		log.Fatalf("emit setmaxnreg: %v", err)
	}

	fmt.Printf("modified=%v isolated=%v maxnreg=%d\n",
		rep.ModifiedEntries, rep.IsolatedColdFuncs, mod.Kernel("go_partitioned_vm").Tuning.MaxNReg)
	fmt.Println(incPTX)

	// Output:
	// modified=[go_partitioned_vm] isolated=[gpu_doom_worker_always] maxnreg=64
	// setmaxnreg.inc.sync.aligned.u32 64;
}
