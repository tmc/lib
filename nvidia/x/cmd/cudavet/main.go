// Command cudavet reports CUDA hazards that a Go compiler cannot see.
//
// Checks:
//
//	nvrtcoutput        cubin output requested from a virtual architecture
//	clusterdim         constant launch cluster dimensions against annotated PTX
//	graphctx           primary-context graph nodes used with a green stream
//	inflight           a graph executable update while a launch may be pending
//	cuptifinalize      deferred CUPTI activity finalization bypassed by process exit
//	eventtiming        elapsed time read from events created without timing
//	graphexecupdate    discarded graph executable update results
//	launchargs         check launch arguments against resolved kernel layouts
//	launchsmem         constant launch shared memory against recorded kernel declarations
//	kernellink         functions linked to recorded kernel census entries
//
//	legacywrite        legacy-stream writes used by a non-blocking launch before synchronization
//
//	cargalign          kernel parameter layouts that disagree with cudakernel.Schema
//	cubinabi           a //cuda:cubin directive's launch facts that disagree with .nv.info
//	cubinalign         a launch pointer offset that a kernel's SASS cannot load aligned
//	cubinkernel        a kernel-side defect in a cubin a //cuda:cubin directive names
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
//	gridzero           a grid sized by a ceiling division of an extent never tested for zero
//	gridyz             a computed grid Y or Z dimension never bounded by 65535
//	blocklimit         a constant block or shared memory size over the hardware limit
//	pdl                a PDL-enabled launch whose kernel lacks griddepcontrol.wait or has PDL ordering hazards
//
//	groupbalance       an nccl.GroupStart not closed on every path
//	collectivediverge  a collective called on only some ranks
//
// Usage:
//
//	cudavet [-checks list] [flags] package...
//	cudavet cubin [-checks list] [flags] file.cubin
//	cudavet gate [-json] [flags] [-ptx] file.ptx
//	cudavet oracle [-format=text|json] [-self-check] [-ref=REF -cand=CAND]
//
// The package checks take the flags of golang.org/x/tools/go/analysis/multichecker,
// including -json and -fix. -checks names the checks to run, comma-separated:
//
//	cudavet -checks cargalign,leak ./...
//
// The cubin subcommand checks a compiled .cubin, .cubin.hex, or .fatbin image
// without Go source files: launch parameter sizes, register and
// shared-memory budgets, block shape, pointer byte offsets, the target, the
// hardware limits, and the kernel's SASS (asynchronous copies read before
// they complete, registers past EIATTR_REGCOUNT, shared memory accesses
// out of bounds, barriers some threads skip), and, with -base, bounded
// SASS equivalence with another compilation. Each finding has a position
// (file:kernel+0xPC), a check name, a severity and a message; -json writes
// them as the "findings" array. A finding is an error only when the check
// proves the defect. One it cannot decide is reported as unknown and does
// not fail the run. Run "cudavet cubin -h" for the list of checks.
//
// cubinkernel runs the cubin checks that need no launch facts (headroom,
// resources, asyncwait, smembounds, barrier) on each cubin a //cuda:cubin
// directive names, so "cudavet ./..." reaches them too; -checks with those
// names selects them.
//
// cargalign computes no offsets of its own. Every offset it reports comes
// from [cudakernel.NewSchema], so that kernel parameter alignment has one
// definition and not two.
package main

import (
	"fmt"
	"os"
	"slices"
	"strings"

	"golang.org/x/tools/go/analysis"
	"golang.org/x/tools/go/analysis/multichecker"
)

var analyzers = []*analysis.Analyzer{
	legacyWriteAnalyzer,
	kernelLinkAnalyzer,
	launchSmemAnalyzer,
	launchArgsAnalyzer,
	eventTimingAnalyzer,
	graphExecUpdateAnalyzer,
	cuptiFinalizeAnalyzer,
	inflightAnalyzer,
	graphCtxAnalyzer,
	clusterDimAnalyzer,
	nvrtcOutputAnalyzer,

	cargalignAnalyzer,
	cubinABIAnalyzer,
	cubinAlignAnalyzer,
	cubinKernelAnalyzer,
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
	gridZeroAnalyzer,
	gridYZAnalyzer,
	blockLimitAnalyzer,
	pdlAnalyzer,

	groupBalanceAnalyzer,
	collectiveDivergeAnalyzer,
}

func main() {
	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "cubin":
			os.Exit(runCubinVet(os.Args[2:], os.Stdout, os.Stderr))
		case "cu":
			os.Exit(runCuVet(os.Args[2:], os.Stdout, os.Stderr))
		case "gate":
			os.Exit(runGateVet(os.Args[2:], os.Stdout, os.Stderr))
		case "oracle", "reduction-oracle":
			os.Exit(runReductionOracle(os.Args[2:], os.Stdout, os.Stderr))
		case "candidate-gate":
			os.Exit(runGate(os.Args[2:], os.Stdout, os.Stderr))
		case "evaluate", "hillclimb":
			os.Exit(runEvaluate(os.Args[2:], os.Stdout, os.Stderr))
		case "litmus":
			os.Exit(runLitmus(os.Args[2:], os.Stdout, os.Stderr))
		case "sanitize":
			os.Exit(runSanitize(os.Args[2:], os.Stdout, os.Stderr))
		}
	}
	as, args, err := selectChecks(analyzers, os.Args[1:])
	if err != nil {
		fmt.Fprintf(os.Stderr, "cudavet: %v\n", err)
		os.Exit(2)
	}
	os.Args = append(os.Args[:1], args...)
	multichecker.Main(as...)
}

// selectChecks removes a -checks flag from args and returns the analyzers
// it names. A cubin check name in the list selects cubinkernel and adds
// -cubinkernel.checks to the arguments, so that it runs only the named
// cubin checks. Without -checks, every analyzer runs.
func selectChecks(all []*analysis.Analyzer, args []string) ([]*analysis.Analyzer, []string, error) {
	var list string
	found := false
	var rest []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			rest = append(rest, args[i:]...)
			break
		}
		name, val, hasVal := strings.Cut(strings.TrimLeft(a, "-"), "=")
		if !strings.HasPrefix(a, "-") || name != "checks" {
			rest = append(rest, a)
			continue
		}
		if !hasVal {
			if i+1 == len(args) {
				return nil, nil, fmt.Errorf("-checks needs a value")
			}
			i++
			val = args[i]
		}
		list, found = val, true
	}
	if !found {
		return all, rest, nil
	}
	var known []string
	for _, a := range all {
		known = append(known, a.Name)
	}
	known = append(known, kernelSide...)
	set, err := parseChecks(list, known)
	if err != nil {
		return nil, nil, fmt.Errorf("-checks: %v", err)
	}
	if set == nil {
		return all, rest, nil
	}
	var out []*analysis.Analyzer
	for _, a := range all {
		if set[a.Name] {
			out = append(out, a)
		}
	}
	var kc []string
	for _, name := range kernelSide {
		if set[name] {
			kc = append(kc, name)
		}
	}
	if kc != nil {
		// Flags come before the packages.
		rest = append([]string{"-cubinkernel.checks=" + strings.Join(kc, ",")}, rest...)
		if !slices.Contains(out, cubinKernelAnalyzer) {
			out = append(out, cubinKernelAnalyzer)
		}
	}
	return out, rest, nil
}
