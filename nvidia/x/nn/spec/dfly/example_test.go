package dfly_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/spec/dfly"
)

func ExamplePairedTargetContract_Validate() {
	c := dfly.CanonicalV41PairedTargetContract()
	if err := c.Validate(); err != nil {
		fmt.Println("invalid:", err)
		return
	}
	fmt.Println(c.PairingLabel())
	// Output:
	// deepseek-v4.1-flash
}
func ExampleParseConfig() {
	_, err := dfly.ParseConfig([]byte(`{"unrecognized":true}`))
	fmt.Println(err)
	// Output:
	// dfly: read training config: json: unknown field "unrecognized"
}
