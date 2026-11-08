package cudacollective_test

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cudacollective"
	"github.com/tmc/lib/nvidia/x/cudair"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

func makeGINMembership(t *testing.T, world int, crossHost bool) cudacollective.Membership {
	t.Helper()
	ranks := make([]cudacollective.Rank, world)
	for i := range world {
		host := "node-0"
		if crossHost {
			host = fmt.Sprintf("node-%d", i)
		}
		ranks[i] = cudacollective.Rank{ID: i, HostID: host, DeviceID: i}
	}
	m, err := cudacollective.NewMembership(ranks)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestPlanGINCollective(t *testing.T) {
	for _, world := range []int{1, 4, 8} {
		for _, kind := range []cudacollective.Kind{
			cudacollective.KindAllGather,
			cudacollective.KindBroadcast,
			cudacollective.KindAllReduce,
			cudacollective.KindReduceScatter,
		} {
			t.Run(fmt.Sprintf("world=%d/kind=%s", world, kind), func(t *testing.T) {
				m := makeGINMembership(t, world, true)
				op := cudacollective.OperationDescriptor{
					Kind:     kind,
					DataType: cudair.Float32,
					Count:    256,
					Topology: cudacollective.TopologyRDMA,
				}
				if kind == cudacollective.KindAllReduce || kind == cudacollective.KindReduceScatter {
					op.Reduction = cudacollective.ReductionSum
				}
				const contexts = 2
				plan, err := cudacollective.PlanGINCollective(m, op, contexts)
				if err != nil {
					t.Fatalf("PlanGINCollective: %v", err)
				}
				if plan.WorldSize != world {
					t.Fatalf("WorldSize = %d, want %d", plan.WorldSize, world)
				}
				const wantChunk = 256 * 4
				if plan.ChunkBytes != wantChunk {
					t.Fatalf("ChunkBytes = %d, want %d", plan.ChunkBytes, wantChunk)
				}
				wantWindow := uint(wantChunk * world)
				if kind == cudacollective.KindBroadcast {
					wantWindow = wantChunk
				}
				if plan.WindowBytes != wantWindow {
					t.Fatalf("WindowBytes = %d, want %d", plan.WindowBytes, wantWindow)
				}
				if !plan.Requirements.GinForceEnable ||
					plan.Requirements.GinContexts != contexts ||
					plan.Requirements.GinSignals != 2 ||
					plan.Requirements.GinCounters != 2 ||
					plan.Requirements.WorldGinBarriers != 1 {
					t.Fatalf("unexpected Requirements: %+v", plan.Requirements)
				}
				if len(plan.StepsByRank) != world {
					t.Fatalf("len(StepsByRank) = %d, want %d", len(plan.StepsByRank), world)
				}
				wantSteps := world - 1
				if world == 1 {
					wantSteps = 1
				}
				for r, steps := range plan.StepsByRank {
					if len(steps) != wantSteps {
						t.Fatalf("rank %d: len(steps) = %d, want %d", r, len(steps), wantSteps)
					}
					for s, step := range steps {
						wantTarget := (r + 1) % world
						if world == 1 {
							wantTarget = 0
						}
						if step.Step != s || step.SourceRank != r || step.TargetRank != wantTarget {
							t.Fatalf("rank %d step %d: got %+v", r, s, step)
						}
						if step.Bytes != wantChunk {
							t.Fatalf("rank %d step %d: Bytes = %d, want %d", r, s, step.Bytes, wantChunk)
						}
						if step.ContextIdx != int32(s%contexts) {
							t.Fatalf("rank %d step %d: ContextIdx = %d, want %d", r, s, step.ContextIdx, s%contexts)
						}
						if step.WaitCount != uint64(s+1) {
							t.Fatalf("rank %d step %d: WaitCount = %d, want %d", r, s, step.WaitCount, s+1)
						}
					}
				}
			})
		}
	}
}

func TestPlanGINCollectiveMultimemAndErrors(t *testing.T) {
	m := makeGINMembership(t, 4, false)
	op := cudacollective.OperationDescriptor{
		Kind:      cudacollective.KindAllReduce,
		DataType:  cudair.BFloat16,
		Count:     128,
		Reduction: cudacollective.ReductionSum,
		Topology:  cudacollective.TopologyNVSwitchMulticast,
	}
	plan, err := cudacollective.PlanGINCollective(m, op, 4)
	if err != nil {
		t.Fatal(err)
	}
	if !plan.Requirements.Multimem {
		t.Fatal("expected Multimem=true for TopologyNVSwitchMulticast")
	}

	// Invalid membership
	if _, err := cudacollective.PlanGINCollective(cudacollective.Membership{}, op, 1); !errors.Is(err, cudacollective.ErrInvalidWorldSize) {
		t.Fatalf("empty membership: got %v, want ErrInvalidWorldSize", err)
	}
	// Invalid count
	badCount := op
	badCount.Count = 0
	if _, err := cudacollective.PlanGINCollective(m, badCount, 1); !errors.Is(err, cudacollective.ErrCountMismatch) {
		t.Fatalf("zero count: got %v, want ErrCountMismatch", err)
	}
	// Invalid contexts
	if _, err := cudacollective.PlanGINCollective(m, op, 0); err == nil {
		t.Fatal("zero contexts: expected error, got nil")
	}
	// Unsupported kind
	badKind := op
	badKind.Kind = cudacollective.KindP2P
	badKind.Reduction = 0
	if _, err := cudacollective.PlanGINCollective(m, badKind, 1); !errors.Is(err, cudacollective.ErrExecutionUnavailable) {
		t.Fatalf("unsupported kind: got %v, want ErrExecutionUnavailable", err)
	}
}

func TestGINTransportAvailabilityAndResolution(t *testing.T) {
	m := makeGINMembership(t, 2, true)

	empty := &cudacollective.GINTransport{}
	if empty.Type() != cudacollective.TransportTypeGIN || empty.Type().String() != "ncclgin" {
		t.Fatalf("Type = %v (%q), want ncclgin", empty.Type(), empty.Type().String())
	}
	if empty.Available(m) {
		t.Fatal("empty GINTransport reported Available=true")
	}

	// Populate tables with HostRmaSupport and 1 window per rank.
	tables := []*nccldev.WindowTable{
		{
			Props:   nccl.CommProperties{Rank: 0, NRanks: 2, HostRmaSupport: true},
			Windows: []nccldev.Window{{Size: 8192}},
		},
		{
			Props:   nccl.CommProperties{Rank: 1, NRanks: 2, GinType: nccl.GinTypeGdaki},
			Windows: []nccldev.Window{{Size: 8192}},
		},
	}
	ginTr := &cudacollective.GINTransport{Tables: tables, Contexts: 2}
	if !ginTr.Available(m) {
		t.Fatal("configured GINTransport reported Available=false")
	}

	resolver := cudacollective.NewResolver(
		&cudacollective.NVLSHMTransport{},
		&cudacollective.MoonEPTransport{},
		ginTr,
		&cudacollective.NCCLTransport{},
	)
	for _, topo := range []cudacollective.TopologyRequirement{
		cudacollective.TopologyRDMA,
		cudacollective.TopologyNVLink,
		cudacollective.TopologyAny,
	} {
		got, err := resolver.Resolve(m, topo)
		if err != nil || got != ginTr {
			t.Fatalf("Resolve(%v): got (%v, %v), want ginTr", topo, got, err)
		}
	}
}

func TestGINTransportExecuteFailClosed(t *testing.T) {
	m := makeGINMembership(t, 2, true)
	q := testClique(t, m)

	tables := []*nccldev.WindowTable{
		{
			Props:   nccl.CommProperties{Rank: 0, NRanks: 2, HostRmaSupport: true},
			Windows: []nccldev.Window{{Size: 8192}},
		},
		{
			Props:   nccl.CommProperties{Rank: 1, NRanks: 2, HostRmaSupport: true},
			Windows: []nccldev.Window{{Size: 8192}},
		},
	}
	ginTr := &cudacollective.GINTransport{Tables: tables, Contexts: 2}
	comm, err := cudacollective.NewCommunicator(cudacollective.CommunicatorConfig{
		Rank:       0,
		Clique:     q,
		Generation: 1,
		Transport:  ginTr,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer comm.Close()

	op := cudacollective.OperationDescriptor{
		Kind:     cudacollective.KindAllGather,
		DataType: cudair.Float32,
		Count:    256,
		Topology: cudacollective.TopologyRDMA,
	}

	// Nil context
	if err := ginTr.Execute(nil, comm, op, 0x1000, 0x2000); err == nil {
		t.Fatal("nil context: expected error")
	}
	// Nil buffers
	if err := ginTr.Execute(context.Background(), comm, op, 0, 0x2000); !errors.Is(err, cudacollective.ErrNilBuffer) {
		t.Fatalf("nil sendBuf: got %v, want ErrNilBuffer", err)
	}
	if err := ginTr.Execute(context.Background(), comm, op, 0x1000, 0); !errors.Is(err, cudacollective.ErrNilBuffer) {
		t.Fatalf("nil recvBuf: got %v, want ErrNilBuffer", err)
	}
	// Zero count
	zeroOp := op
	zeroOp.Count = 0
	if err := ginTr.Execute(context.Background(), comm, zeroOp, 0x1000, 0x2000); !errors.Is(err, cudacollective.ErrCountMismatch) {
		t.Fatalf("zero count: got %v, want ErrCountMismatch", err)
	}
	// Unregistered window handle fails closed with ErrExecutionUnavailable
	if err := ginTr.Execute(context.Background(), comm, op, 0x1000, 0x2000); !errors.Is(err, cudacollective.ErrExecutionUnavailable) {
		t.Fatalf("unregistered window handle: got %v, want ErrExecutionUnavailable", err)
	}
	// Undersized window fails with ErrBufferLengthMismatch
	tooBigOp := op
	tooBigOp.Count = 4096
	if err := ginTr.Execute(context.Background(), comm, tooBigOp, 0x1000, 0x2000); !errors.Is(err, cudacollective.ErrBufferLengthMismatch) {
		t.Fatalf("undersized window: got %v, want ErrBufferLengthMismatch", err)
	}
	// Closed transport refuses execution
	if err := ginTr.Close(); err != nil {
		t.Fatal(err)
	}
	if ginTr.Available(m) {
		t.Fatal("closed GINTransport reported Available=true")
	}
	if err := ginTr.Execute(context.Background(), comm, op, 0x1000, 0x2000); !errors.Is(err, cudacollective.ErrCommunicatorClosed) {
		t.Fatalf("closed transport execute: got %v, want ErrCommunicatorClosed", err)
	}
}

func ExamplePlanGINCollective() {
	m, err := cudacollective.NewMembership([]cudacollective.Rank{
		{ID: 0, HostID: "node-0", DeviceID: 0},
		{ID: 1, HostID: "node-1", DeviceID: 0},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	op := cudacollective.OperationDescriptor{
		Kind:     cudacollective.KindAllGather,
		DataType: cudair.Float32,
		Count:    1024,
		Topology: cudacollective.TopologyRDMA,
	}
	plan, err := cudacollective.PlanGINCollective(m, op, 2)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	step0 := plan.StepsByRank[0][0]
	fmt.Printf("world=%d chunk=%d window=%d target=%d wait=%d\n",
		plan.WorldSize, plan.ChunkBytes, plan.WindowBytes, step0.TargetRank, step0.WaitCount)
	// Output:
	// world=2 chunk=4096 window=8192 target=1 wait=1
}
