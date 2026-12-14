package weightxfer

import (
	"context"
	"fmt"
	"io"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/vmmarena"
	"github.com/tmc/lib/nvidia/x/cuda/weightipc"
)

// ReadHandle represents one in-flight batched one-sided READ.
// Every non-nil ReadHandle returned by [Engine.PostRead] must have Release
// called exactly once on every exit path, including errors and cancellation.
type ReadHandle interface {
	Poll() (done bool, err error)
	Release() error
}

// Registration represents a local memory registration returned by
// [Engine.Register]. The runner calls Unregister once for each non-nil
// registration, including a partial registration returned with an error.
type Registration interface {
	Unregister() error
}

// Engine is the minimal one-sided RMA backend contract.
// Concrete adapters may wrap x/fabric/nvlshm, x/fabric/ncclx (GIN),
// nvidia/nvshmem, or a future nvidia/nixl binding.
type Engine interface {
	Register(regions []vmmarena.Range, memType weightipc.MemType, device int) (Registration, error)
	PostRead(ctx context.Context, remotePeer string, ranges []weightipc.TransferRange) (ReadHandle, error)
}

// DeviceSyncer is optionally implemented by an [Engine] whose one-sided
// RDMA writes bypass CUDA streams and require a device synchronization
// before transferred weights are visible to GPU kernels.
type DeviceSyncer interface {
	SyncDevice(device int) error
}

// PeerDisconnector is optionally implemented by an [Engine] that maintains
// remote peer connections which must be disconnected before local memory
// registrations are unregistered during [Runner.Close].
type PeerDisconnector interface {
	DisconnectPeers() error
}

// RangeReader opens a reader over the local destination bytes of r for
// [weightipc.PositionChecksum] verification after transfer completion and
// device synchronization.
type RangeReader func(r weightipc.TransferRange) (io.ReadCloser, error)

// ChecksumMismatchError reports a [weightipc.PositionChecksum] mismatch
// detected after a weight transfer completed.
type ChecksumMismatchError struct {
	TensorName string
	Expected   uint32
	Got        uint32
}

func (e *ChecksumMismatchError) Error() string {
	if e == nil {
		return "weightxfer: checksum mismatch"
	}
	return fmt.Sprintf("weightxfer: checksum mismatch for %q: expected 0x%08x, got 0x%08x",
		e.TensorName, e.Expected, e.Got)
}

// DefaultEngine returns a hardware [Engine] for backend ("nvlshm",
// "ncclx-gin", or "nvshmem").
//
// Because no hardware fabric adapter has been measured on a target GPU yet,
// known backends return an error wrapping [cuda.ErrHardwarePending]; running
// TestWeightXferNative under LIB_NVIDIA_NATIVE_WEIGHTXFER=1 and GPU_LOCK_HELD
// is the instrument that establishes hardware qualification. Unknown backends
// return an error wrapping [cuda.ErrUnsupported].
func DefaultEngine(backend string) (Engine, error) {
	switch backend {
	case "nvlshm", "ncclx-gin", "nvshmem":
		return nil, fmt.Errorf("weightxfer: backend %q not yet hardware-qualified: %w", backend, cuda.ErrHardwarePending)
	default:
		return nil, fmt.Errorf("weightxfer: unknown backend %q: %w", backend, cuda.ErrUnsupported)
	}
}
