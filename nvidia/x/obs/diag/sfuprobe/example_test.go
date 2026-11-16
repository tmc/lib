package sfuprobe_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/sfuprobe"
)

func Example() {
	loop := ".L_x_0:\n" +
		"        /*0060*/                   MUFU.EX2 R2, R2 ;\n" +
		"        /*0070*/                   MUFU.EX2 R3, R3 ;\n" +
		"        /*0080*/                   IADD3 R4, R4, 0x1, RZ ;\n" +
		"        /*0090*/                   ISETP.NE.AND P0, PT, R4, 0x100, PT ;\n" +
		"        /*00a0*/                @P0 BRA `(.L_x_0) ;\n"
	op, _ := sfuprobe.Lookup("ex2")
	mix := sfuprobe.CountOps(loop)
	n, err := sfuprobe.Check(op, mix, 2)
	fmt.Println(n, err)
	fmt.Println(sfuprobe.FormatMix(mix))
	// Output:
	// 2 <nil>
	// MUFU.EX2=2 BRA=1 IADD3=1 ISETP.NE.AND=1
}

func ExampleRatio() {
	results := []sfuprobe.Result{
		{Op: "fma", PerSMCycle: 128},
		{Op: "ex2", PerSMCycle: 16},
	}
	r, err := sfuprobe.Ratio(results, "ex2", "fma")
	fmt.Println(r, err)
	// Output:
	// 0.125 <nil>
}
