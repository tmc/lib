// Command cudavet reports CUDA hazards that a Go compiler cannot see.
//
// Checks:
//
//	cargalign          kernel parameter layouts that disagree with cudakernel.Schema
//	cubinalign         a launch pointer offset that a kernel's SASS cannot load aligned
//	unpinned           Go memory handed to asynchronous DMA without a runtime.Pinner
//	leak               handles created and never released
//
//	contextthread      a context made current without runtime.LockOSThread
//	unlockdestroy      a context released on a different thread from the one it is current on
//	graphshare         a graph used concurrently from two goroutines
//	contextmismatch    device memory used under a context other than its own
//
//	devicederef        a device address turned into a Go pointer
//	devptruintptr      a DevicePtr passed as uintptr to a binding that types device memory
//	memallocptr        a Go pointer type stored in device memory
//	useafterdestroy    a handle used after it is released
//	closecopy          a handle released through one copy and used through another
//	sizeunits          a legacy BufferSize in elements allocated as bytes
//	sizetrunc          a size_t result narrowed without a bounds check
//	uintptrlive        the address of Go memory stored as a uintptr and not kept alive
//
//	asynchost          a host buffer written or freed while an async copy uses it
//	readbeforesync     a host buffer read before its async copy has finished
//	launcherr          a launch whose first synchronizing call discards its error
//	streammismatch     device memory written on one stream and used on another
//	querydone          a Query result discarded, or a wait loop that spins on failure
//	cufileshort        a cuFile Read or Write whose byte count is discarded (advisory)
//	capturesync        a synchronizing call while a stream is being captured
//	profilerexit       a deferred ProfilerStop skipped by os.Exit or log.Fatal
//
//	errcompare         a binding error compared with == instead of errors.Is
//	uncheckedsync      a discarded error of a Synchronize or release
//	settererr          a discarded error of a setter, which keeps the old value
//	devinfo            a cuSOLVER devInfo buffer never checked
//	zeroversion        a version used after its error was discarded
//	legacycupti        a CUPTI function that always fails since CUDA 13.0
//
//	modecount          cuTENSOR modes that disagree with the descriptor's extents
//	firstelem          &s[0] of a slice that may be empty, or with a mismatched count
//	scalartype         alpha and beta of a different type from the compute type
//	pointermode        a device Scalar in host pointer mode, or a host Scalar in device mode
//	halfbits           a float converted to uint16 and passed to Float16BitsScalar as bits
//	rawenum            an integer literal where a named constant exists
//	fftdirection       a cuFFT direction written as -1 or 1
//	stringnul          a string argument with a NUL byte
//	jitlog             a whole JIT log buffer converted to a string
//	linkoptions        LinkCreate option buffers that die before LinkComplete
//
//	arch               a GPU architecture fixed in compile options
//	gridtrunc          a grid size that rounds down
//	blocklimit         a constant block or shared memory size over the hardware limit
//
//	groupbalance       an nccl.GroupStart not closed on every path
//	collectivediverge  a collective called on only some ranks
//
// Usage:
//
//	cudavet [flags] package...
//	cudavet cubin [flags] file.cubin
//
// The package checks take the flags of golang.org/x/tools/go/analysis/multichecker,
// so a single check runs as, for example,
//
//	cudavet -cargalign ./...
//
// The cubin subcommand checks a compiled .cubin, .cubin.hex, or .fatbin image
// directly against launch parameter sizes, register/shared-memory budgets,
// block shape, and pointer byte offsets without Go source files.
//
// cargalign computes no offsets of its own. Every offset it reports comes
// from [cudakernel.NewSchema], so that kernel parameter alignment has one
// definition and not two.
package main

import (
	"os"

	"golang.org/x/tools/go/analysis"
	"golang.org/x/tools/go/analysis/multichecker"
)

var analyzers = []*analysis.Analyzer{
	cargalignAnalyzer,
	cubinABIAnalyzer,
	cubinAlignAnalyzer,
	unpinnedAnalyzer,
	leakAnalyzer,

	contextThreadAnalyzer,
	unlockDestroyAnalyzer,
	graphShareAnalyzer,
	contextMismatchAnalyzer,

	deviceDerefAnalyzer,
	devptrUintptrAnalyzer,
	memallocPtrAnalyzer,
	useAfterDestroyAnalyzer,
	closeCopyAnalyzer,
	sizeUnitsAnalyzer,
	sizeTruncAnalyzer,
	uintptrLiveAnalyzer,

	asyncHostAnalyzer,
	readBeforeSyncAnalyzer,
	launchErrAnalyzer,
	streamMismatchAnalyzer,
	queryDoneAnalyzer,
	cufileShortAnalyzer,
	captureSyncAnalyzer,
	profilerExitAnalyzer,

	errCompareAnalyzer,
	uncheckedSyncAnalyzer,
	setterErrAnalyzer,
	devInfoAnalyzer,
	zeroVersionAnalyzer,
	legacyCuptiAnalyzer,

	modeCountAnalyzer,
	firstElemAnalyzer,
	scalarTypeAnalyzer,
	pointerModeAnalyzer,
	halfBitsAnalyzer,
	rawEnumAnalyzer,
	fftDirectionAnalyzer,
	stringNULAnalyzer,
	jitLogAnalyzer,
	linkOptionsAnalyzer,

	archAnalyzer,
	gridTruncAnalyzer,
	blockLimitAnalyzer,

	groupBalanceAnalyzer,
	collectiveDivergeAnalyzer,
}

func main() {
	if len(os.Args) > 1 && os.Args[1] == "cubin" {
		os.Exit(runCubinVet(os.Args[2:], os.Stdout, os.Stderr))
	}
	multichecker.Main(analyzers...)
}
