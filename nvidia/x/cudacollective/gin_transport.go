package cudacollective

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/cudair"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

// A GINStep describes one rank-to-peer one-sided PutSignal + WaitSignal step
// in a device- or host-initiated GIN collective schedule.
type GINStep struct {
	Step       int
	SourceRank int
	TargetRank int
	WindowSlot int
	ByteOffset uint
	Bytes      uint
	SignalIdx  int32
	ContextIdx int32
	WaitCount  uint64
}

// A GINPlan is a validated schedule of one-sided GIN RMA steps and the
// [nccldev.Requirements] needed to provision a [nccldev.DevCommSession] for it.
type GINPlan struct {
	Op           OperationDescriptor
	WorldSize    int
	ChunkBytes   uint
	WindowBytes  uint
	Requirements nccldev.Requirements
	StepsByRank  [][]GINStep
}

// PlanGINCollective constructs a deterministic one-sided GIN ring schedule and
// device communicator requirements for op across membership m using contexts
// concurrent GIN contexts.
func PlanGINCollective(m Membership, op OperationDescriptor, contexts int) (*GINPlan, error) {
	world := m.WorldSize()
	if world <= 0 {
		return nil, ErrInvalidWorldSize
	}
	if err := op.Validate(world); err != nil {
		return nil, err
	}
	if contexts < 1 {
		return nil, errors.New("cudacollective: gin contexts must be positive")
	}
	switch op.Kind {
	case KindAllGather, KindBroadcast, KindAllReduce, KindReduceScatter:
	default:
		return nil, fmt.Errorf("%w: unsupported GIN collective kind %s", ErrExecutionUnavailable, op.Kind)
	}
	elemSize, ok := dataTypeSizeBytes(op.DataType)
	if !ok {
		return nil, fmt.Errorf("%w: unsupported data type %v", ErrExecutionUnavailable, op.DataType)
	}
	chunkBytes := uint(op.Count) * uint(elemSize)
	windowBytes := chunkBytes * uint(world)
	if op.Kind == KindBroadcast {
		windowBytes = chunkBytes
	}

	stepsByRank := make([][]GINStep, world)
	if world == 1 {
		stepsByRank[0] = []GINStep{{
			Step:       0,
			SourceRank: 0,
			TargetRank: 0,
			WindowSlot: op.PipelineSlot,
			ByteOffset: 0,
			Bytes:      chunkBytes,
			SignalIdx:  0,
			ContextIdx: 0,
			WaitCount:  1,
		}}
	} else {
		numSteps := world - 1
		for r := range world {
			steps := make([]GINStep, numSteps)
			target := (r + 1) % world
			for s := range numSteps {
				var offset uint
				if op.Kind != KindBroadcast {
					chunkIdx := (r - s + world) % world
					offset = uint(chunkIdx) * chunkBytes
				}
				steps[s] = GINStep{
					Step:       s,
					SourceRank: r,
					TargetRank: target,
					WindowSlot: op.PipelineSlot,
					ByteOffset: offset,
					Bytes:      chunkBytes,
					SignalIdx:  0,
					ContextIdx: int32(s % contexts),
					WaitCount:  uint64(s + 1),
				}
			}
			stepsByRank[r] = steps
		}
	}

	return &GINPlan{
		Op:          op,
		WorldSize:   world,
		ChunkBytes:  chunkBytes,
		WindowBytes: windowBytes,
		Requirements: nccldev.Requirements{
			Multimem:         op.Topology == TopologyNVSwitchMulticast,
			GinForceEnable:   true,
			GinContexts:      contexts,
			GinSignals:       2,
			GinCounters:      2,
			WorldGinBarriers: 1,
		},
		StepsByRank: stepsByRank,
	}, nil
}

// GINTransport executes collectives via NCCL 2.31 one-sided RMA
// ([nccldev.WindowTable.PutSignal] and [nccldev.WindowTable.WaitSignal]).
type GINTransport struct {
	Tables   []*nccldev.WindowTable
	Streams  []driver.Stream
	Contexts int

	mu     sync.Mutex
	closed bool
}

// Type returns [TransportTypeGIN].
func (t *GINTransport) Type() TransportType { return TransportTypeGIN }

// Available reports whether every rank in m has an open [nccldev.WindowTable]
// with at least one registered window and GIN or host RMA support.
func (t *GINTransport) Available(m Membership) bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return false
	}
	world := m.WorldSize()
	if world <= 0 || len(t.Tables) != world {
		return false
	}
	if len(t.Streams) != 0 && len(t.Streams) != world {
		return false
	}
	for _, tab := range t.Tables {
		if tab == nil || len(tab.Windows) == 0 {
			return false
		}
		if !tab.Props.HostRmaSupport && !nccldev.GinCapabilityFromProperties(tab.Props).Supported() {
			return false
		}
	}
	return true
}

// Execute runs the planned one-sided PutSignal and WaitSignal steps for comm's rank.
func (t *GINTransport) Execute(ctx context.Context, comm *Communicator, op OperationDescriptor, sendBuf, recvBuf driver.DevicePtr) error {
	if ctx == nil {
		return errors.New("cudacollective: nil context")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if comm == nil {
		return ErrCommunicatorClosed
	}
	if err := comm.CheckAlive(); err != nil {
		return err
	}
	if sendBuf == 0 || recvBuf == 0 {
		return ErrNilBuffer
	}
	if op.Count <= 0 {
		return ErrCountMismatch
	}
	if t == nil {
		return ErrExecutionUnavailable
	}
	t.mu.Lock()
	closed := t.closed
	t.mu.Unlock()
	if closed {
		return ErrCommunicatorClosed
	}
	m := comm.Membership()
	if !t.Available(m) {
		return fmt.Errorf("%w: nccl gin window tables unavailable", ErrExecutionUnavailable)
	}
	contexts := t.Contexts
	if contexts <= 0 {
		contexts = 1
	}
	plan, err := PlanGINCollective(m, op, contexts)
	if err != nil {
		return err
	}
	dt, err := ginDataType(op.DataType)
	if err != nil {
		return err
	}
	rank := comm.Rank()
	if rank < 0 || rank >= len(t.Tables) {
		return ErrInvalidRank
	}
	tab := t.Tables[rank]
	var stream driver.Stream
	if rank < len(t.Streams) {
		stream = t.Streams[rank]
	}

	upstreamPeer := int32((rank - 1 + plan.WorldSize) % plan.WorldSize)
	for _, step := range plan.StepsByRank[rank] {
		if err := ctx.Err(); err != nil {
			return err
		}
		if step.WindowSlot < 0 || step.WindowSlot >= len(tab.Windows) {
			return fmt.Errorf("%w: window slot %d out of range [0, %d)", ErrExecutionUnavailable, step.WindowSlot, len(tab.Windows))
		}
		win := tab.Windows[step.WindowSlot]
		if win.Size < plan.WindowBytes {
			return fmt.Errorf("%w: window size %d smaller than required %d", ErrBufferLengthMismatch, win.Size, plan.WindowBytes)
		}
		if win.Handle == 0 {
			return fmt.Errorf("%w: unregistered nccl window handle on rank %d", ErrExecutionUnavailable, rank)
		}
		if err := tab.PutSignal(step.WindowSlot, sendBuf, uint(op.Count), dt, int32(step.TargetRank), step.ByteOffset, step.SignalIdx, step.ContextIdx, stream); err != nil {
			return fmt.Errorf("%w: %w", ErrExecutionUnavailable, err)
		}
		waitDesc := []nccl.WaitSignalDesc{{
			OpCnt:  int32(step.WaitCount),
			Peer:   upstreamPeer,
			SigIdx: step.SignalIdx,
			Ctx:    step.ContextIdx,
		}}
		if err := tab.WaitSignal(waitDesc, stream); err != nil {
			return fmt.Errorf("%w: %w", ErrExecutionUnavailable, err)
		}
	}
	return nil
}

// Close marks the transport closed so subsequent admissions fail closed.
func (t *GINTransport) Close() error {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.closed = true
	return nil
}

func ginDataType(dt cudair.DataType) (nccl.DataType, error) {
	switch dt {
	case cudair.Float32:
		return nccl.Float32, nil
	case cudair.Float16:
		return nccl.Float16, nil
	case cudair.BFloat16:
		return nccl.Bfloat16, nil
	case cudair.Int32:
		return nccl.Int32, nil
	case cudair.Int64:
		return nccl.Int64, nil
	case cudair.Uint8:
		return nccl.Uint8, nil
	case cudair.Int8:
		return nccl.Int8, nil
	default:
		return 0, fmt.Errorf("%w: unsupported data type %v", ErrExecutionUnavailable, dt)
	}
}
