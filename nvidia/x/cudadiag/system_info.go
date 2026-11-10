package cudadiag

import (
	"context"

	"github.com/tmc/lib/nvidia/x/internal/systeminfo"
)

// ErrIncompleteSystemInfo is returned when required hardware, clock, power, or
// CUDA library provenance fields are missing from a SystemInfo record.
var ErrIncompleteSystemInfo = systeminfo.ErrIncompleteSystemInfo

// ContentionCPUThresholdPct is the single-process CPU utilization threshold
// (>= 50%) that flags host CPU contention on unified-memory architectures
// (such as GB10 and GH200) where host CPU bandwidth contends with GPU memory.
const ContentionCPUThresholdPct = systeminfo.ContentionCPUThresholdPct

// SystemInfo is the single canonical hardware, library, clock/power, and host
// contention record embedded in cudaprof captures, servebench results,
// cudaflightrecorder bundles, and cuptiactivity relational table exports.
type SystemInfo = systeminfo.SystemInfo

// SystemInfoOptions configures live SystemInfo collection.
type SystemInfoOptions = systeminfo.Options

// IsUnifiedMemoryGPU reports whether the given GPU model name or SM architecture
// represents a coherent unified-memory SoC (such as NVIDIA GB10, GB200, or GH200)
// where host CPU memory traffic shares package/memory bandwidth with the GPU.
func IsUnifiedMemoryGPU(gpuName, smArch string) bool {
	return systeminfo.IsUnifiedMemoryGPU(gpuName, smArch)
}

// CaptureSystemInfo queries live host and GPU state to construct a populated
// SystemInfo record.
func CaptureSystemInfo(ctx context.Context, opts SystemInfoOptions) (*SystemInfo, error) {
	return systeminfo.CaptureSystemInfo(ctx, opts)
}

// StartCaptureSystemInfo records the start-of-run SystemInfo snapshot (device
// identity, driver/library versions, start clocks/power, and start host load).
func StartCaptureSystemInfo(ctx context.Context, opts SystemInfoOptions) (*SystemInfo, error) {
	return systeminfo.StartCaptureSystemInfo(ctx, opts)
}

// FinishCaptureSystemInfo updates the end-of-run clocks, power, throttle
// bitmask, host load average, and host CPU contention fields on an existing
// SystemInfo record.
func FinishCaptureSystemInfo(ctx context.Context, info *SystemInfo, opts SystemInfoOptions) {
	systeminfo.FinishCaptureSystemInfo(ctx, info, opts)
}

// ProbeProcessCUDALibs scans /proc/<pid>/maps for the given PIDs and returns a
// map of loaded CUDA/NVIDIA shared library base names (such as "libcublasLt.so",
// "libnvrtc.so", "libcudart.so", "libcuda.so") to their resolved version strings.
func ProbeProcessCUDALibs(pids ...int) map[string]string {
	return systeminfo.ProbeProcessCUDALibs(pids...)
}

// ParseProcMapsCUDALibs extracts loaded CUDA/NVIDIA shared library versions from
// the text of a Linux /proc/<pid>/maps file.
func ParseProcMapsCUDALibs(mapsContent string, resolveSymlink func(string) string) map[string]string {
	return systeminfo.ParseProcMapsCUDALibs(mapsContent, resolveSymlink)
}

// SharedObjectVersion splits a versioned shared object filename such as
// "libcublasLt.so.13.1.0.3" into ("libcublasLt.so", "13.1.0.3").
func SharedObjectVersion(filename string) (base, version string) {
	return systeminfo.SharedObjectVersion(filename)
}

// MajorMinor returns the major.minor prefix of a dotted version string.
func MajorMinor(v string) string {
	return systeminfo.MajorMinor(v)
}

// ProbeNVCCVersion runs nvcc --version and returns the compiler version string.
func ProbeNVCCVersion(ctx context.Context) string {
	return systeminfo.ProbeNVCCVersion(ctx)
}

// ParseNVCCVersionOutput extracts the version string from `nvcc --version` output.
func ParseNVCCVersionOutput(output string) string {
	return systeminfo.ParseNVCCVersionOutput(output)
}

// ReadLoadAvg reads the 1-, 5-, and 15-minute host CPU load averages.
func ReadLoadAvg() ([3]float64, error) {
	return systeminfo.ReadLoadAvg()
}

// SampleHostCPU inspects running host processes via ps and returns the top
// non-engine CPU processes ("<comm>(pid=<pid>):<pct>%") and whether any
// non-engine process uses >= 50% CPU on a unified-memory GPU.
func SampleHostCPU(ctx context.Context, engineName string, unifiedMem bool) (topProcs []string, contended bool) {
	return systeminfo.SampleHostCPU(ctx, engineName, unifiedMem)
}

// EvaluateHostCPUOutput parses `ps -eo pid,pcpu,comm` output, returning top
// non-engine processes (>= 10% CPU, up to 5) and whether host CPU contention
// (>= 50% CPU by a non-engine process on a unified-memory architecture) occurred.
func EvaluateHostCPUOutput(psOutput, engineName string, selfPID int, unifiedMem bool) (topProcs []string, contended bool) {
	return systeminfo.EvaluateHostCPUOutput(psOutput, engineName, selfPID, unifiedMem)
}

// MergeTopCPUProcs merges two slices of "<comm>(pid=<pid>):<pct>%" strings,
// keeping the highest observed CPU percentage per process.
func MergeTopCPUProcs(existing, latest []string) []string {
	return systeminfo.MergeTopCPUProcs(existing, latest)
}

// ResolveGitState returns the VCS commit hash and dirty flag from embedded Go
// build info or by querying git in repoDir.
func ResolveGitState(repoDir string) (commit string, dirty bool) {
	return systeminfo.ResolveGitState(repoDir)
}
