package cudapmreg_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudapmreg"
)

func Example() {
	cubin, err := cudapmreg.Cubin()
	if err != nil {
		fmt.Println(err)
		return
	}
	_, text, err := cudapmreg.Text(cubin)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(cudapmreg.CheckOrder(text))
	// Output: <nil>
}

func ExampleSnapPM() {
	fmt.Printf("SR_PM0=%#x SR_SNAP_PM0=%#x SR_SNAP_PM7=%#x\n", cudapmreg.PM(0), cudapmreg.SnapPM(0), cudapmreg.SnapPM(7))
	// Output: SR_PM0=0x64 SR_SNAP_PM0=0x74 SR_SNAP_PM7=0x82
}

func ExampleDecode() {
	out := make([]uint64, cudapmreg.Sets*cudapmreg.Values)
	out[cudapmreg.Values+8] = 1000 // set 1 clock
	r, err := cudapmreg.Decode(out)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(len(r), r[0][1].Clock-r[0][0].Clock)
	// Output: 1 1000
}
