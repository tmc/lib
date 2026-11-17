package ncclx_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
)

func ExampleNCCLTransport() {
	membership, _ := ncclx.NewMembership([]ncclx.Rank{{ID: 0}})
	// Supply borrowed NCCL handles and CUDA streams before native execution.
	var transport ncclx.NCCLTransport
	fmt.Println(transport.Available(membership))
	fmt.Println(transport.Close())
	// Output:
	// false
	// <nil>
}
