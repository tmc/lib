package ncclx_test

import (
	"context"
	"errors"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"testing"
)

func transportMembership(t *testing.T) ncclx.Membership {
	t.Helper()
	m, err := ncclx.NewMembership([]ncclx.Rank{
		{ID: 0, HostID: "a"}, {ID: 1, HostID: "b"},
	})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func transportClique(t *testing.T) *ncclx.Clique {
	t.Helper()
	return testClique(t, transportMembership(t))
}

func transportPlan(t *testing.T, tr ncclx.Transport) *ncclx.Plan {
	t.Helper()
	comm, err := ncclx.NewCommunicator(ncclx.CommunicatorConfig{
		Rank: 0, Clique: transportClique(t), Generation: 1, Transport: tr,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { comm.Close() })
	plan, err := ncclx.NewPlan(comm, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { plan.Close() })
	op := ncclx.OperationDescriptor{
		Kind: ncclx.KindAllReduce, DataType: graph.Float32,
		Count: 4, Reduction: ncclx.ReductionSum,
	}
	// These opaque addresses must never be dereferenced by a host control test.
	if err := plan.AddCollectiveStep("sum", op, 0x1000, 0x2000); err != nil {
		t.Fatal(err)
	}
	return plan
}

func TestTCPSocketTransportUnavailable(t *testing.T) {
	for _, addr := range []string{"", "127.0.0.1:1"} {
		t.Run(addr, func(t *testing.T) {
			tr := &ncclx.TCPSocketTransport{HubAddr: addr}
			if tr.Available(transportMembership(t)) {
				t.Fatal("unimplemented TCP transport reports available")
			}
			plan := transportPlan(t, tr)
			if err := plan.ExecuteSteps(context.Background()); !errors.Is(err, ncclx.ErrExecutionUnavailable) {
				t.Fatalf("TCP plan: got %v, want ErrExecutionUnavailable", err)
			}
		})
	}
}

func TestTCPSocketDirectExecutionRefuses(t *testing.T) {
	tr := &ncclx.TCPSocketTransport{}
	comm, err := ncclx.NewCommunicator(ncclx.CommunicatorConfig{
		Rank: 0, Clique: transportClique(t), Generation: 1, Transport: tr,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer comm.Close()
	op := ncclx.OperationDescriptor{Kind: ncclx.KindAllReduce, DataType: graph.Float32, Count: 4, Reduction: ncclx.ReductionSum}
	if err := tr.Execute(context.Background(), comm, op, 0x1000, 0x2000); !errors.Is(err, ncclx.ErrExecutionUnavailable) {
		t.Fatalf("direct TCP execution: got %v, want ErrExecutionUnavailable", err)
	}
}

func TestDefaultResolverRefusesUnavailableTransport(t *testing.T) {
	tr, err := ncclx.NewResolver().Resolve(transportMembership(t), ncclx.TopologyAny)
	if tr != nil || !errors.Is(err, ncclx.ErrExecutionUnavailable) {
		t.Fatalf("default resolver: transport %v, error %v", tr, err)
	}
}

func TestResolverSkipsSocketForControlTransport(t *testing.T) {
	control := ncclx.NewDeterministicTestTransport(2)
	t.Cleanup(func() { control.Close() })
	resolver := ncclx.NewResolver(&ncclx.TCPSocketTransport{}, control)
	tr, err := resolver.Resolve(transportMembership(t), ncclx.TopologyAny)
	if err != nil || tr != control {
		t.Fatalf("injected control transport: got %v, error %v", tr, err)
	}
	// Success establishes metadata execution only, not a numeric collective.
	if err := transportPlan(t, tr).ExecuteSteps(context.Background()); err != nil {
		t.Fatal(err)
	}
}
