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
//
// [BuildReceipt], [CheckProbes], [MeasureRuns] and [VerifierRunner] start
// child processes: they re-execute the running program with
// KERNELCHECK_CHILD=1, so each shape probe and each timing run gets its own
// CUDA context. A program that calls them must call [RunChild] first, in
// main or, for a test binary, in TestMain:
//
//	func TestMain(m *testing.M) {
//		kernelcheck.RunChild()
//		os.Exit(m.Run())
//	}
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package kernelcheck
