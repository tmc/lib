// Package kernelbudget holds the compile-time resource budgets of the CUDA
// kernels the tree builds. It has no API; its tests are the gate.
//
// The inventory in the tests names every translation unit the tree compiles
// at run time, through NVRTC or a code emitter, with the targets it ships on,
// and each kernel's launch: threads per block and the dynamic shared memory
// the launcher requests. Where Go code launches the kernel, the request is
// read from that code, the launch call or literal, rather than from an
// emitter or a generated launcher. testdata/census.jsonl records what nvcc,
// ptxas and nvdisasm from the pinned CUDA 13.5 image report for each unit
// and target, and which entry functions of its PTX refer to an .extern
// .shared array, directly or through a function they call.
// A unit the tree compiles with NVRTC is compiled as the tree compiles it,
// through nvrtcx.Compile with the image's libnvrtc and the options the shipped
// code passes, read from that code; ptxas -v then assembles its PTX, and
// the census records the NVRTC release, which must be the toolkit's.
// testdata/census_gen.sh rerecords it; nothing is launched, so no GPU is
// needed. A unit nvcc cannot compile in that image's VM is recorded on a
// host with the same toolkit by testdata/native_gen.sh, and its records
// name that host and toolkit.
//
// TestKernelBudgets replays the census through
// [github.com/tmc/lib/nvidia/x/cudacompilecheck.Check]: no function may
// spill or use a stack frame unless the inventory records the exception and
// why, every entry function needs an inventory row, and each launcher's
// request must equal the dynamic shared memory the kernel declares and fit
// the target. An entry function that uses dynamic shared memory must have
// a non-zero request, and one that does not must have none.
// TestKernelSites scans the whole repository and fails by file when a
// kernel is declared that no unit covers, no reason skips and no gap
// lists. A skip names its kind: not a kernel, test-only, not built by any
// non-test code path, user-supplied or host-only. A gap is a shipped kernel
// with no unit yet; the count of them in each area is fixed in the test,
// which logs shipped, covered and gap kernels by area. The scan reads Go,
// CUDA and C++ files only: the .patch and .py files under
// examples/ds4-min/oracle are reference code for comparison, not shipped.
//
// Run the tests with -count=1. The go command's test cache does not see
// files outside the nvidia module, so a cached pass can miss a kernel added
// under examples/.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package kernelbudget
