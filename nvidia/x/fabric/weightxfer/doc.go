// Package weightxfer coordinates batched one-sided GPU weight transfers over
// a minimal RMA Engine contract with strict handle-release discipline,
// post-RDMA device synchronization, region coalescing with rollback retry, and
// non-latching data-plane health tracking.
//
// A [Runner] accepts validated [weightipc.TransferPlan] groups and executes
// batched one-sided READs via [Runner.Transfer] or explicit [Runner.Post] and
// [Runner.Await] calls. Every [ReadHandle] returned by [Engine.PostRead] is
// released on all exit paths, including polling errors, partial batch post
// failures, and context cancellation.
//
// Because GPUDirect RDMA writes bypass CUDA streams, an [Engine] may implement
// [DeviceSyncer] so [Runner.Await] synchronizes the destination device once
// after all batches complete and before returning success or verifying
// [weightipc.PositionChecksum] digests. Data-plane health is non-latching: a
// transient failure marks [Runner.Healthy] false, an empty batch does not
// clear it, and a subsequent successful non-empty Await or Transfer restores
// health after all verification and cleanup.
//
// Concrete hardware fabric backends ("nvlshm", "ncclx-gin", "nvshmem") are not
// yet measured on target GPUs; [DefaultEngine] returns an error wrapping
// [cuda.ErrHardwarePending] for known backends and [cuda.ErrUnsupported] for
// unknown backends. Native hardware verification is gated behind
// LIB_NVIDIA_NATIVE_WEIGHTXFER=1 and GPU_LOCK_HELD.
//
// Basic usage:
//
//	runner, err := weightxfer.NewRunner(engine, 0)
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer runner.Close()
//
//	res, err := runner.Transfer(ctx, "donor-0", plan, weightxfer.TransferOptions{})
//	if err != nil {
//		log.Fatal(err)
//	}
//	_ = res
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package weightxfer
