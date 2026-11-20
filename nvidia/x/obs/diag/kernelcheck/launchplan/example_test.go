package launchplan_test

import (
	"encoding/hex"
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck/launchplan"
)

// A launch's parameters are literal bytes and pointer slots that name a
// buffer; Image lays them out for a replay's buffer addresses.
func ExampleParams_Image() {
	p := launchplan.Params{SizeBytes: 12, Fields: []launchplan.Field{
		{Offset: 0, Kind: launchplan.KindPtr, Buffer: "x", BufferOffset: 16},
		{Offset: 8, Kind: launchplan.KindBytes, Hex: "00040000"},
	}}
	img, err := p.Image(func(buffer string, off int64) (uint64, error) {
		return 0x7f0000000000 + uint64(off), nil
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(hex.EncodeToString(img))
	// Output:
	// 10000000007f000000040000
}
