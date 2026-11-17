package ncclx_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/ir/graph"
)

// Example demonstrates constructing a rank membership and its clique,
// resolving a transport, creating a communicator, and configuring an operation descriptor.
func Example_collective() {
	ranks := []ncclx.Rank{
		{ID: 0, HostID: "node-0", DeviceID: 0},
		{ID: 1, HostID: "node-0", DeviceID: 1},
	}

	membership, err := ncclx.NewMembership(ranks)
	if err != nil {
		fmt.Printf("membership error: %v\n", err)
		return
	}

	// This explicit control-plane transport checks metadata without moving data.
	resolver := ncclx.NewResolver(ncclx.NewDeterministicTestTransport(2))
	transport, err := resolver.Resolve(membership, ncclx.TopologyAny)
	if err != nil {
		fmt.Printf("resolve error: %v\n", err)
		return
	}

	clique, err := ncclx.NewClique(membership)
	if err != nil {
		fmt.Printf("clique error: %v\n", err)
		return
	}
	comm, err := ncclx.NewCommunicator(ncclx.CommunicatorConfig{
		Rank:       0,
		Clique:     clique,
		Generation: 1,
		Transport:  transport,
	})
	if err != nil {
		fmt.Printf("communicator error: %v\n", err)
		return
	}
	defer comm.Close()

	op := ncclx.OperationDescriptor{
		Kind:      ncclx.KindAllReduce,
		DataType:  graph.Float32,
		Count:     1024,
		Reduction: ncclx.ReductionSum,
	}

	fmt.Printf("Rank: %d, WorldSize: %d, Transport: %s, Op: %s\n",
		comm.Rank(), comm.Membership().WorldSize(), comm.Transport().Type(), op.Kind)

	// Output:
	// Rank: 0, WorldSize: 2, Transport: controlplanetest, Op: AllReduce
}

func ExampleNewMembership() {
	membership, err := ncclx.NewMembership([]ncclx.Rank{
		{ID: 0, HostID: "hostA", DeviceID: 0},
		{ID: 1, HostID: "hostA", DeviceID: 1},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("world size: %d, same host: %v\n", membership.WorldSize(), membership.SameHost())
	// Output:
	// world size: 2, same host: true
}
