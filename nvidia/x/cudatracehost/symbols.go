package cudatracehost

import "slices"

// driverArguments and runtimeArguments give the number of 8-byte ABI
// argument slots of each supported symbol, from its C prototype in the CUDA
// Driver and Runtime API manuals. Every argument is a pointer, a handle or an
// integer of at most 64 bits, so each occupies one slot on both SysV and
// AAPCS64; decoders truncate 32-bit slots themselves because the upper bits
// of a 32-bit register argument are unspecified on both ABIs.
var driverArguments = map[string]int{
	"cuCtxCreate_v2":       3,
	"cuCtxDestroy_v2":      1,
	"cuCtxGetCurrent":      1,
	"cuCtxSetCurrent":      1,
	"cuCtxSynchronize":     0,
	"cuEventQuery":         1, // (CUevent)
	"cuEventRecord":        2, // (CUevent, CUstream)
	"cuEventSynchronize":   1, // (CUevent)
	"cuGraphLaunch":        2, // (CUgraphExec, CUstream)
	"cuLaunchKernel":       11,
	"cuLaunchKernelEx":     4, // (const CUlaunchConfig*, CUfunction, void**, void**)
	"cuMemAllocAsync":      3,
	"cuMemAlloc_v2":        2,
	"cuMemFreeAsync":       2,
	"cuMemFree_v2":         1,
	"cuMemcpyDtoDAsync_v2": 4,
	"cuMemcpyDtoD_v2":      3,
	"cuMemcpyDtoHAsync_v2": 4,
	"cuMemcpyDtoH_v2":      3,
	"cuMemcpyHtoDAsync_v2": 4,
	"cuMemcpyHtoD_v2":      3,
	"cuStreamCreate":       2,
	"cuStreamDestroy_v2":   1,
	"cuStreamQuery":        1, // (CUstream)
	"cuStreamSynchronize":  1,
	"cuStreamWaitEvent":    3, // (CUstream, CUevent, unsigned int)
}

var runtimeArguments = map[string]int{
	"cudaDeviceSynchronize": 0,
	"cudaEventRecord":       2, // (cudaEvent_t, cudaStream_t)
	"cudaEventSynchronize":  1, // (cudaEvent_t)
	"cudaFree":              1,
	"cudaFreeAsync":         2,
	"cudaGraphLaunch":       2, // (cudaGraphExec_t, cudaStream_t)
	"cudaLaunchKernel":      8,
	"cudaMalloc":            2,
	"cudaMallocAsync":       3,
	"cudaMemcpy":            4,
	"cudaMemcpyAsync":       5,
	"cudaStreamCreate":      1,
	"cudaStreamDestroy":     1,
	"cudaStreamSynchronize": 1,
}

// Arguments reports the number of ABI argument slots collected for symbol and
// its API layer, "driver" or "runtime". It reports ok false for a symbol the
// collector does not support.
func Arguments(symbol string) (slots int, layer string, ok bool) {
	if n, ok := driverArguments[symbol]; ok {
		return n, "driver", true
	}
	if n, ok := runtimeArguments[symbol]; ok {
		return n, "runtime", true
	}
	return 0, "", false
}

// defaultDriverSymbols are the Driver API calls on the serving step paths in
// examples/llama-infer and examples/nvidia/llama-infer: eager launches through
// cudalaunch (cuLaunchKernel, or cuLaunchKernelEx with launch attributes),
// CUDA graph replay (cuGraphLaunch), the per-step pinned input and output
// copies, stream and context synchronization, and the step-log event records.
// Synchronous copies, allocation and polling queries stay selectable but are
// left out to preserve the per-thread probe budget; see [ThreadBudget].
var defaultDriverSymbols = []string{
	"cuLaunchKernel",
	"cuLaunchKernelEx",
	"cuGraphLaunch",
	"cuMemcpyHtoDAsync_v2",
	"cuMemcpyDtoHAsync_v2",
	"cuStreamSynchronize",
	"cuCtxSynchronize",
	"cuEventRecord",
}

// defaultRuntimeSymbols mirror defaultDriverSymbols for Runtime API targets.
var defaultRuntimeSymbols = []string{
	"cudaLaunchKernel",
	"cudaGraphLaunch",
	"cudaMemcpyAsync",
	"cudaStreamSynchronize",
	"cudaDeviceSynchronize",
	"cudaEventRecord",
}

// DefaultSymbols returns the default probe symbols for layer, "driver" or
// "runtime", or nil for another layer. Both sets include graph launch, so a
// step replayed from a CUDA graph shows its submission.
func DefaultSymbols(layer string) []string {
	return SymbolSet(layer, "serving")
}

// symbolSets are the named probe sets, smallest last. Each keeps graph launch
// and the synchronizations a step waits in, so a smaller set still shows
// where a step submits and waits.
var symbolSets = map[string]map[string][]string{
	"driver": {
		"serving":     defaultDriverSymbols,
		"launch-sync": {"cuLaunchKernel", "cuLaunchKernelEx", "cuGraphLaunch", "cuStreamSynchronize", "cuCtxSynchronize"},
		"graph-sync":  {"cuGraphLaunch", "cuStreamSynchronize", "cuCtxSynchronize"},
	},
	"runtime": {
		"serving":     defaultRuntimeSymbols,
		"launch-sync": {"cudaLaunchKernel", "cudaGraphLaunch", "cudaStreamSynchronize", "cudaDeviceSynchronize"},
		"graph-sync":  {"cudaGraphLaunch", "cudaStreamSynchronize", "cudaDeviceSynchronize"},
	},
}

// SymbolSet returns the named probe set for layer, or nil if there is none.
// The sets are "serving" (the default), "launch-sync" (kernel and graph
// launch with synchronization) and "graph-sync" (graph launch and
// synchronization only). A smaller set fits more threads; see [ThreadBudget].
func SymbolSet(layer, name string) []string {
	return slices.Clone(symbolSets[layer][name])
}

// maxAttachments is the BPF group's lifetime attachment bound.
const maxAttachments = 256

// ThreadBudget returns the largest thread snapshot the BPF backend can attach
// when probing symbols functions. Each function needs an entry and a return
// probe on every thread, and a group holds at most 256 attachments. Open
// refuses a larger snapshot before attaching; select threads with
// Config.Threads or Config.SelectWindow, or probe a smaller [SymbolSet].
func ThreadBudget(symbols int) int {
	if symbols < 1 {
		return 0
	}
	return maxAttachments / (2 * symbols)
}
