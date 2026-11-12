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
//
// The census also records each function's text bytes: the size of its
// .text section in the cubin, the definition icacheprobe measures with.
// A unit may set the most text bytes of any of its entry functions.
// Whole-function text is not judged against a device's knee: an
// instruction cache fills with the distinct text the SMs sharing it
// execute, which can be less or more than one kernel's, so a function
// over the knee is a candidate to look at, not a refusal. Run the tests
// with -text-report to log the entry functions over 64 KiB.
//
// testdata/stages.json holds stage rows: the text bytes each part of a
// kernel executes per step on one target, with the block range it runs
// on, the variant it belongs to when only one of several bodies runs in a
// step (the serve megakernel's row count m), and its source. The derived
// rows are x/cmd/stagetext's, cut at the lines testdata/stagecuts.json
// names; after census_gen.sh records a cut kernel's new source, rerun
//
//	sh x/kernelbudget/testdata/stages_gen.sh	# from nvidia/
//
// A row is derived, an upper bound from line info that counts untaken
// branches, or measured; a function with any measured row is judged by
// those alone. A cooperative unit, whose every block runs every stage, takes
// rows without block ranges. testdata/smtopology.json stands in for the
// device topology record the smtopology probe writes, holding the fields
// the budget reads with the record's names: for each measured device,
// the sets of SMs that share one instruction cache at the capacity
// level, the SM each block of the first wave lands on, and the knee,
// read in text bytes (the GB10's is 129,664 clean, 131,840 penalized).
// The record names the architecture the driver reports, such as sm_121;
// a table maps it to the compile targets that run there. The test checks
// the rows against the census and the inventory. -text-report lists the
// per-step bodies whose text in one SM group is over the knee; that is
// not yet a gate, since the time it costs these kernels has not been
// measured.
//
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
