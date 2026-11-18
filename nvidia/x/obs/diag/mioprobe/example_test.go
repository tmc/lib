package mioprobe_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/mioprobe"
)

func ExampleCensus() {
	listing := `
        /*0080*/                   NOP ;
.L_x_0:
        /*0090*/                   S2UR UR5, SR_CLOCKLO ;
        /*00a0*/                   UIADD3 UR9, UPT, UPT, UR9, -0x1, URZ ;
        /*00b0*/                   UISETP.NE.U32.AND UP0, UPT, UR9, URZ, UPT ;
        /*00c0*/                   UIADD3 UR4, UPT, UPT, UR5, UR4, URZ ;
        /*00d0*/                   BRA.U UP0, ` + "`(.L_x_0)" + ` ;
        /*00e0*/                   EXIT ;
.L_x_1:
        /*00f0*/                   BRA ` + "`(.L_x_1)" + `;
`
	loops, err := mioprobe.Census(listing)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, l := range loops {
		fmt.Println(len(l.Body), l.Reads[0].Mnemonic, l.Reads[0].Reg, l.Ops["UIADD3"])
	}
	// Output:
	// 5 S2UR SR_CLOCKLO 2
}
