// Package kernelcheck checks compiled NVIDIA CUBIN artifacts against their
// static ELF/SASS launch contracts, IEEE-754 float32 numerical parity, and
// CUDA-event interleaved paired timing, producing and verifying
// kernelreceipt/v0 receipts.
//
// Static inspection ([CheckStatic], [CheckStaticFiles]) runs on any host OS and
// architecture without a GPU, reading .nv.info parameter layouts, verifying
// 16-byte instruction encodings against .text.<kernel>, deriving the 6-clause
// SASS effect contract, checking EIATTR_REQNTID block shapes and pointer
// alignment offsets, and checking bounded SASS equivalence.
//
// Live device execution ([CheckDeviceParity], [MeasurePaired], [BuildReceipt],
// [VerifierRunner]) requires an inherited host gpu-lock lease
// ([github.com/tmc/lib/nvidia/x/cuda/lock.Inherited]) and emits
// [github.com/tmc/lib/nvidia/x/host/receipt.Receipt] values timed exclusively
// with CUDA stream events.
package kernelcheck
