package sasslint_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
)

func Example() {
	ptxas := `
ptxas info : Compiling entry function 'fa2_fwd' for 'sm_121a'
ptxas info : Used 129 registers, 49152 bytes smem
`
	sass := `
//--------------------- .text.fa2_fwd --------------------------
	HMMA.16816.F32.BF16 R4, R8, R12, R4 ;
	EXIT ;
`
	reports := sasslint.LintText("sm_121a", ptxas, sass, sasslint.WithBlockThreads(256))
	for _, r := range reports {
		for _, f := range r.Findings {
			fmt.Printf("%s [%s] %s\n", r.Kernel, f.Severity, f.Rule)
		}
	}
	// Output:
	// fa2_fwd [error] occupancy_reg_cliff
}

func ExampleLint() {
	stats := &sasslint.SASSStats{
		Kernel:       "swiglu_fwd",
		Instructions: 42,
		CallRelNoinc: 1,
	}
	rep := sasslint.Lint(sasslint.Input{
		Arch: "sm_121a",
		SASS: stats,
	})
	fmt.Printf("pass=%v rule=%s\n", rep.Pass(), rep.Findings[0].Rule)
	// Output:
	// pass=false rule=hot_call_slowpath
}
