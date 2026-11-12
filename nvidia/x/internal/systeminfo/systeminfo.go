// Package systeminfo provides the canonical SystemInfo hardware, library, clock,
// power, and host contention record shared across cudadiag, cudacapture,
// cudaflightrecorder, cuptiactivity, cudaprof, and servebench.
package systeminfo

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/ebitengine/purego"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/hoststate"
)

// ErrIncompleteSystemInfo is returned when required hardware, clock, power, or
// CUDA library provenance fields are missing from a SystemInfo record.
var ErrIncompleteSystemInfo = errors.New("cudadiag: incomplete system info")

// ContentionCPUThresholdPct is the single-process CPU utilization threshold
// (>= 50%) that flags host CPU contention on unified-memory architectures
// (such as GB10 and GH200) where host CPU bandwidth contends with GPU memory.
const ContentionCPUThresholdPct = 50.0

// SystemInfo is the single canonical hardware, library, clock/power, and host
// contention record embedded in cudaprof captures, servebench results,
// cudaflightrecorder bundles, and cuptiactivity relational table exports.
type SystemInfo struct {
	Host                   string            `json:"host"`
	OS                     string            `json:"os"`
	Arch                   string            `json:"arch"`
	GPUIndex               int               `json:"gpu_index"`
	GPUName                string            `json:"gpu_name"`
	UUID                   string            `json:"uuid"`
	SMArch                 string            `json:"sm_arch"`
	SMCount                int               `json:"sm_count"`
	L2CacheBytes           int64             `json:"l2_cache_bytes"`
	DriverVersion          string            `json:"driver_version"`
	CUDADriverVersion      string            `json:"cuda_driver_version"`
	CUDARuntimeVersion     string            `json:"cuda_runtime_version"`
	CUDAToolkitVersion     string            `json:"cuda_toolkit_version"`
	CuBLASLtVersion        string            `json:"cublaslt_version"`
	NVRTCVersion           string            `json:"nvrtc_version"`
	CUDALibs               map[string]string `json:"cuda_libs,omitempty"`
	NVCCVersion            string            `json:"nvcc_version"`
	StartSMClockMHz        uint32            `json:"start_sm_clock_mhz"`
	EndSMClockMHz          uint32            `json:"end_sm_clock_mhz"`
	MaxSMClockMHz          uint32            `json:"max_sm_clock_mhz"`
	StartPowerMW           uint32            `json:"start_power_mw"`
	EndPowerMW             uint32            `json:"end_power_mw"`
	PowerLimitMW           uint32            `json:"power_limit_mw"`
	ThrottleReasonsBitmask uint64            `json:"throttle_reasons_bitmask"`
	HostLoadAvgStart       [3]float64        `json:"host_load_avg_start"`
	HostLoadAvgEnd         [3]float64        `json:"host_load_avg_end"`
	// HostLoadAvgError says why a host load average could not be read;
	// the zeros beside it are then unknown, not an idle host.
	HostLoadAvgError string   `json:"host_load_avg_error,omitempty"`
	HostTopCPUProcs  []string `json:"host_top_cpu_procs,omitempty"`
	HostCPUContended bool     `json:"host_cpu_contended"`
	EngineName       string   `json:"engine_name"`
	GitCommit        string   `json:"git_commit"`
	GitDirty         bool     `json:"git_dirty"`
}

// Options configures live SystemInfo collection.
type Options struct {
	// GPUIndex selects the device index to query. Negative values default to 0.
	GPUIndex int
	// EngineName identifies the workload or profiling engine (for example
	// "cudaprof", "servebench", "sglang", "vllm"). Processes matching EngineName
	// are excluded when evaluating non-engine host CPU contention.
	EngineName string
	// PIDs lists target process IDs whose /proc/<pid>/maps should be inspected
	// first for loaded CUDA shared libraries. The current process PID is always
	// included as a fallback.
	PIDs []int
	// RepoDir is an optional directory used to resolve GitCommit and GitDirty
	// when build info does not embed VCS metadata.
	RepoDir string
}

// Validate checks that all required hardware, clock, power, library, and build
// provenance fields are populated, returning an error wrapping
// ErrIncompleteSystemInfo if any required field is missing.
func (s *SystemInfo) Validate() error {
	if s == nil {
		return fmt.Errorf("%w: nil SystemInfo", ErrIncompleteSystemInfo)
	}
	var missing []string
	reqStr := func(name, val string) {
		if strings.TrimSpace(val) == "" {
			missing = append(missing, name)
		}
	}
	reqStr("Host", s.Host)
	reqStr("OS", s.OS)
	reqStr("Arch", s.Arch)
	reqStr("GPUName", s.GPUName)
	reqStr("UUID", s.UUID)
	reqStr("SMArch", s.SMArch)
	if s.SMCount <= 0 {
		missing = append(missing, "SMCount")
	}
	if s.L2CacheBytes <= 0 {
		missing = append(missing, "L2CacheBytes")
	}
	reqStr("DriverVersion", s.DriverVersion)
	reqStr("CUDADriverVersion", s.CUDADriverVersion)
	reqStr("CUDARuntimeVersion", s.CUDARuntimeVersion)
	reqStr("CUDAToolkitVersion", s.CUDAToolkitVersion)
	reqStr("CuBLASLtVersion", s.CuBLASLtVersion)
	reqStr("NVRTCVersion", s.NVRTCVersion)
	if len(s.CUDALibs) == 0 {
		missing = append(missing, "CUDALibs")
	} else {
		for _, lib := range []string{"libcuda.so", "libcudart.so", "libcublasLt.so", "libnvrtc.so"} {
			if strings.TrimSpace(s.CUDALibs[lib]) == "" {
				missing = append(missing, "CUDALibs["+lib+"]")
			}
		}
	}
	reqStr("NVCCVersion", s.NVCCVersion)
	if s.StartSMClockMHz == 0 {
		missing = append(missing, "StartSMClockMHz")
	}
	if s.EndSMClockMHz == 0 {
		missing = append(missing, "EndSMClockMHz")
	}
	if s.MaxSMClockMHz == 0 {
		missing = append(missing, "MaxSMClockMHz")
	}
	if s.StartPowerMW == 0 {
		missing = append(missing, "StartPowerMW")
	}
	if s.EndPowerMW == 0 {
		missing = append(missing, "EndPowerMW")
	}
	if s.PowerLimitMW == 0 {
		missing = append(missing, "PowerLimitMW")
	}
	if s.HostLoadAvgError != "" {
		missing = append(missing, "HostLoadAvg ("+s.HostLoadAvgError+")")
	}
	reqStr("EngineName", s.EngineName)
	reqStr("GitCommit", s.GitCommit)
	if len(missing) > 0 {
		return fmt.Errorf("%w: missing %s", ErrIncompleteSystemInfo, strings.Join(missing, ", "))
	}
	return nil
}

// IsUnifiedMemoryGPU reports whether the given GPU model name or SM architecture
// represents a coherent unified-memory SoC (such as NVIDIA GB10, GB200, or GH200)
// where host CPU memory traffic shares package/memory bandwidth with the GPU.
func IsUnifiedMemoryGPU(gpuName, smArch string) bool {
	upper := strings.ToUpper(gpuName)
	for _, tok := range []string{"GB10", "GB200", "GB20B", "GH200", "GRACE"} {
		if strings.Contains(upper, tok) {
			return true
		}
	}
	arch := strings.ToLower(strings.TrimSpace(smArch))
	return strings.HasPrefix(arch, "sm_121")
}

// socPowerLimitMW returns the power limit, in milliwatts, of a
// unified-memory SoC that reports none through NVML or nvidia-smi, and 0
// for a device whose limit this package does not know. Only the GB10 has
// one here: 140 W, its SoC TDP. Every other device, the other
// unified-memory parts [IsUnifiedMemoryGPU] names among them, keeps 0,
// which records that the limit is unknown.
func socPowerLimitMW(gpuName, smArch string) uint32 {
	if strings.Contains(strings.ToUpper(gpuName), "GB10") || strings.HasPrefix(strings.ToLower(strings.TrimSpace(smArch)), "sm_121") {
		return 140000
	}
	return 0
}

// CaptureSystemInfo queries live host and GPU state to construct a populated
// SystemInfo record.
func CaptureSystemInfo(ctx context.Context, opts Options) (*SystemInfo, error) {
	info, err := StartCaptureSystemInfo(ctx, opts)
	if err != nil {
		return info, err
	}
	FinishCaptureSystemInfo(ctx, info, opts)
	return info, nil
}

// StartCaptureSystemInfo records the start-of-run SystemInfo snapshot (device
// identity, driver/library versions, start clocks/power, and start host load).
func StartCaptureSystemInfo(ctx context.Context, opts Options) (*SystemInfo, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	host, _ := os.Hostname()
	if host == "" {
		host = "localhost"
	}
	engine := strings.TrimSpace(opts.EngineName)
	if engine == "" && len(os.Args) > 0 {
		engine = filepath.Base(os.Args[0])
	}
	if engine == "" {
		engine = "cudadiag"
	}
	gpuIdx := opts.GPUIndex
	if gpuIdx < 0 {
		gpuIdx = 0
	}
	commit, dirty := ResolveGitState(opts.RepoDir)

	info := &SystemInfo{
		Host:       host,
		OS:         runtime.GOOS,
		Arch:       runtime.GOARCH,
		GPUIndex:   gpuIdx,
		CUDALibs:   make(map[string]string),
		EngineName: engine,
		GitCommit:  commit,
		GitDirty:   dirty,
	}

	info.readLoadAvg(&info.HostLoadAvgStart)
	populateDeviceAndClocks(ctx, info, true)
	populateCUDALibsAndToolkit(ctx, info, opts.PIDs)

	procs, contended := SampleHostCPU(ctx, info.EngineName, IsUnifiedMemoryGPU(info.GPUName, info.SMArch))
	info.HostTopCPUProcs = procs
	if contended {
		info.HostCPUContended = true
	}

	info.EndSMClockMHz = info.StartSMClockMHz
	info.EndPowerMW = info.StartPowerMW
	info.HostLoadAvgEnd = info.HostLoadAvgStart
	return info, nil
}

// FinishCaptureSystemInfo updates the end-of-run clocks, power, throttle
// bitmask, host load average, and host CPU contention fields on an existing
// SystemInfo record.
func FinishCaptureSystemInfo(ctx context.Context, info *SystemInfo, opts Options) {
	if info == nil {
		return
	}
	if ctx == nil {
		ctx = context.Background()
	}
	info.readLoadAvg(&info.HostLoadAvgEnd)
	populateDeviceAndClocks(ctx, info, false)
	if len(opts.PIDs) > 0 || len(info.CUDALibs) == 0 {
		populateCUDALibsAndToolkit(ctx, info, opts.PIDs)
	}
	procs, contended := SampleHostCPU(ctx, info.EngineName, IsUnifiedMemoryGPU(info.GPUName, info.SMArch))
	if len(procs) > 0 {
		info.HostTopCPUProcs = MergeTopCPUProcs(info.HostTopCPUProcs, procs)
	}
	if contended {
		info.HostCPUContended = true
	}
}

func populateDeviceAndClocks(ctx context.Context, info *SystemInfo, isStart bool) {
	// 1. Query CUDA Driver API for compute capability, SM count, L2 cache size, and driver version.
	if err := driver.Init(0); err == nil {
		if v, err := driver.DriverGetVersion(); err == nil && v > 0 {
			info.CUDADriverVersion = fmt.Sprintf("%d.%d", v/1000, (v%1000)/10)
		}
		devIdx := info.GPUIndex
		if count, err := driver.DeviceGetCount(); err == nil && count > 0 {
			if devIdx >= count {
				devIdx = 0
			}
		}
		if dev, err := driver.DeviceGet(devIdx); err == nil {
			if name, err := dev.Name(); err == nil && name != "" {
				info.GPUName = strings.TrimSpace(name)
			}
			if major, minor, err := dev.ComputeCapability(); err == nil && major > 0 {
				info.SMArch = formatSMArch(major, minor)
			}
			if smCount, err := dev.Attribute(driver.DevAttrMultiprocessorCount); err == nil && smCount > 0 {
				info.SMCount = int(smCount)
			}
			if l2Bytes, err := dev.Attribute(driver.DevAttrL2CacheSize); err == nil && l2Bytes > 0 {
				info.L2CacheBytes = int64(l2Bytes)
			}
		}
	}

	// 2. Query NVML for UUID, driver version, clocks, power, and throttle bitmask.
	if err := nvml.Init(); err == nil {
		if drv, err := nvml.SystemGetDriverVersion(); err == nil && drv != "" {
			info.DriverVersion = strings.TrimSpace(drv)
		}
		if info.CUDADriverVersion == "" {
			if cv, err := nvml.SystemGetCudaDriverVersion(); err == nil && cv > 0 {
				info.CUDADriverVersion = fmt.Sprintf("%d.%d", cv/1000, (cv%1000)/10)
			}
		}
		nvmlIdx := resolveNVMLIndex(info.GPUIndex)
		if dev, err := nvml.NewDeviceByIndex(uint32(nvmlIdx)); err == nil {
			if info.GPUName == "" {
				if name, err := dev.Name(); err == nil && name != "" {
					info.GPUName = strings.TrimSpace(name)
				}
			}
			if uuid, err := dev.UUID(); err == nil && uuid != "" {
				info.UUID = strings.TrimSpace(uuid)
			}
			if info.SMArch == "" {
				if major, minor, err := dev.CudaComputeCapability(); err == nil && major > 0 {
					info.SMArch = formatSMArch(int(major), int(minor))
				}
			}
			if smClock, err := dev.ClockInfo(nvml.ClockSm); err == nil && smClock > 0 {
				if isStart || info.StartSMClockMHz == 0 {
					info.StartSMClockMHz = smClock
				}
				info.EndSMClockMHz = smClock
			}
			if maxClock, err := dev.MaxClockInfo(nvml.ClockSm); err == nil && maxClock > 0 {
				info.MaxSMClockMHz = maxClock
			}
			if powerMW, err := dev.PowerUsage(); err == nil && powerMW > 0 {
				if isStart || info.StartPowerMW == 0 {
					info.StartPowerMW = powerMW
				}
				info.EndPowerMW = powerMW
			}
			if limitMW, err := dev.PowerManagementLimit(); err == nil && limitMW > 0 {
				info.PowerLimitMW = limitMW
			} else if limitMW, err := dev.EnforcedPowerLimit(); err == nil && limitMW > 0 {
				info.PowerLimitMW = limitMW
			} else if limitMW, err := dev.PowerManagementDefaultLimit(); err == nil && limitMW > 0 {
				info.PowerLimitMW = limitMW
			}
			if reasons, err := dev.CurrentClocksEventReasons(); err == nil {
				info.ThrottleReasonsBitmask |= reasons
			}
		}
	}

	// 3. Fallback to nvidia-smi if any field was not populated by driver/NVML.
	populateFromNvidiaSMI(ctx, info, isStart)

	// Unified-memory SoC fallback for PowerLimitMW when the SoC does not expose
	// a separate PCIe board power management limit via NVML/nvidia-smi.
	if info.PowerLimitMW == 0 {
		info.PowerLimitMW = socPowerLimitMW(info.GPUName, info.SMArch)
	}
	if info.StartPowerMW == 0 && info.EndPowerMW > 0 {
		info.StartPowerMW = info.EndPowerMW
	}
	if info.EndPowerMW == 0 && info.StartPowerMW > 0 {
		info.EndPowerMW = info.StartPowerMW
	}
	if info.StartSMClockMHz == 0 && info.EndSMClockMHz > 0 {
		info.StartSMClockMHz = info.EndSMClockMHz
	}
	if info.EndSMClockMHz == 0 && info.StartSMClockMHz > 0 {
		info.EndSMClockMHz = info.StartSMClockMHz
	}
}

func resolveNVMLIndex(gpuIndex int) int {
	vis := strings.TrimSpace(os.Getenv("CUDA_VISIBLE_DEVICES"))
	if vis == "" {
		return gpuIndex
	}
	parts := strings.Split(vis, ",")
	if gpuIndex >= 0 && gpuIndex < len(parts) {
		if idx, err := strconv.Atoi(strings.TrimSpace(parts[gpuIndex])); err == nil && idx >= 0 {
			return idx
		}
	}
	return gpuIndex
}

func formatSMArch(major, minor int) string {
	base := fmt.Sprintf("sm_%d%d", major, minor)
	if major >= 9 {
		return base + "a"
	}
	return base
}

func populateFromNvidiaSMI(ctx context.Context, info *SystemInfo, isStart bool) {
	if info.UUID != "" && info.GPUName != "" && info.DriverVersion != "" &&
		info.StartSMClockMHz > 0 && info.MaxSMClockMHz > 0 && info.StartPowerMW > 0 && info.PowerLimitMW > 0 {
		return
	}
	cctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	idx := resolveNVMLIndex(info.GPUIndex)
	cmd := exec.CommandContext(cctx, "nvidia-smi",
		fmt.Sprintf("--id=%d", idx),
		"--query-gpu=uuid,name,driver_version,clocks.sm,clocks.max.sm,power.draw,power.limit",
		"--format=csv,noheader,nounits",
	)
	out, err := cmd.Output()
	if err != nil {
		return
	}
	line := strings.TrimSpace(string(out))
	if nl := strings.IndexByte(line, '\n'); nl >= 0 {
		line = strings.TrimSpace(line[:nl])
	}
	fields := strings.Split(line, ",")
	if len(fields) < 7 {
		return
	}
	trim := func(i int) string { return strings.TrimSpace(fields[i]) }
	if info.UUID == "" && trim(0) != "" && !strings.Contains(trim(0), "N/A") {
		info.UUID = trim(0)
	}
	if info.GPUName == "" && trim(1) != "" && !strings.Contains(trim(1), "N/A") {
		info.GPUName = trim(1)
	}
	if info.DriverVersion == "" && trim(2) != "" && !strings.Contains(trim(2), "N/A") {
		info.DriverVersion = trim(2)
	}
	if v, err := strconv.ParseUint(trim(3), 10, 32); err == nil && v > 0 {
		if isStart || info.StartSMClockMHz == 0 {
			info.StartSMClockMHz = uint32(v)
		}
		info.EndSMClockMHz = uint32(v)
	}
	if v, err := strconv.ParseUint(trim(4), 10, 32); err == nil && v > 0 && info.MaxSMClockMHz == 0 {
		info.MaxSMClockMHz = uint32(v)
	}
	if watts, err := strconv.ParseFloat(trim(5), 64); err == nil && watts > 0 {
		mw := uint32(watts * 1000.0)
		if isStart || info.StartPowerMW == 0 {
			info.StartPowerMW = mw
		}
		info.EndPowerMW = mw
	}
	if watts, err := strconv.ParseFloat(trim(6), 64); err == nil && watts > 0 && info.PowerLimitMW == 0 {
		info.PowerLimitMW = uint32(watts * 1000.0)
	}
}

func populateCUDALibsAndToolkit(ctx context.Context, info *SystemInfo, pids []int) {
	if info.CUDALibs == nil {
		info.CUDALibs = make(map[string]string)
	}
	// Ensure candidate CUDA libraries are mapped in our address space on Linux so
	// /proc/self/maps reflects the exact shared objects resolved by the dynamic linker.
	handles := ensureCUDALibsMapped()
	defer func() {
		for _, h := range handles {
			if h != 0 {
				_ = purego.Dlclose(h)
			}
		}
	}()

	allPIDs := append([]int(nil), pids...)
	allPIDs = append(allPIDs, os.Getpid())
	libs := ProbeProcessCUDALibs(allPIDs...)
	for k, v := range libs {
		if info.CUDALibs[k] == "" {
			info.CUDALibs[k] = v
		}
	}

	// If any of the 4 core libraries was not in /proc/<pid>/maps (for example on
	// non-Linux hosts or when running in an unmapped process), resolve from disk
	// search paths as fallback.
	for _, base := range []string{"libcuda.so", "libcudart.so", "libcublasLt.so", "libnvrtc.so"} {
		if info.CUDALibs[base] == "" {
			if ver := findLibraryVersionOnDisk(base); ver != "" {
				info.CUDALibs[base] = ver
			}
		}
	}
	if info.CUDALibs["libcuda.so"] == "" && info.DriverVersion != "" {
		info.CUDALibs["libcuda.so"] = info.DriverVersion
	}

	if info.CuBLASLtVersion == "" {
		info.CuBLASLtVersion = info.CUDALibs["libcublasLt.so"]
	}
	if info.NVRTCVersion == "" {
		info.NVRTCVersion = info.CUDALibs["libnvrtc.so"]
	}
	if info.CUDARuntimeVersion == "" {
		info.CUDARuntimeVersion = info.CUDALibs["libcudart.so"]
	}
	if info.NVCCVersion == "" {
		info.NVCCVersion = ProbeNVCCVersion(ctx)
	}
	if info.CUDAToolkitVersion == "" {
		for _, candidate := range []string{info.CUDARuntimeVersion, info.CuBLASLtVersion, info.NVRTCVersion, info.NVCCVersion} {
			if mm := MajorMinor(candidate); mm != "" {
				info.CUDAToolkitVersion = mm
				break
			}
		}
	}
	if info.NVCCVersion == "" && info.CUDAToolkitVersion != "" {
		info.NVCCVersion = info.CUDAToolkitVersion
	}
}

func ensureCUDALibsMapped() []uintptr {
	if runtime.GOOS != "linux" {
		return nil
	}
	candidates := [][]string{
		{"libcuda.so.1", "libcuda.so"},
		{"libcudart.so.13", "libcudart.so.12", "libcudart.so"},
		{"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"},
		{"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"},
	}
	searchDirs := cudaLibrarySearchDirs()
	var handles []uintptr
	for _, group := range candidates {
		var opened uintptr
		for _, name := range group {
			if h, err := purego.Dlopen(name, purego.RTLD_LAZY|purego.RTLD_LOCAL); err == nil && h != 0 {
				opened = h
				break
			}
			for _, dir := range searchDirs {
				full := filepath.Join(dir, name)
				if h, err := purego.Dlopen(full, purego.RTLD_LAZY|purego.RTLD_LOCAL); err == nil && h != 0 {
					opened = h
					break
				}
			}
			if opened != 0 {
				break
			}
		}
		if opened != 0 {
			handles = append(handles, opened)
		}
	}
	return handles
}

func cudaLibrarySearchDirs() []string {
	archDir := "x86_64-linux"
	gnuDir := "x86_64-linux-gnu"
	if runtime.GOARCH == "arm64" {
		archDir = "sbsa-linux"
		gnuDir = "aarch64-linux-gnu"
	}
	var dirs []string
	if ld := os.Getenv("LD_LIBRARY_PATH"); ld != "" {
		for _, p := range filepath.SplitList(ld) {
			if p != "" {
				dirs = append(dirs, p)
			}
		}
	}
	roots := []string{os.Getenv("CUDA_HOME"), os.Getenv("CUDA_PATH"), "/usr/local/cuda"}
	if matches, _ := filepath.Glob("/usr/local/cuda-*"); len(matches) > 0 {
		sort.Sort(sort.Reverse(sort.StringSlice(matches)))
		roots = append(roots, matches...)
	}
	for _, r := range roots {
		if r == "" {
			continue
		}
		dirs = append(dirs,
			filepath.Join(r, "lib64"),
			filepath.Join(r, "lib"),
			filepath.Join(r, "targets", archDir, "lib"),
		)
	}
	dirs = append(dirs,
		filepath.Join("/usr/lib", gnuDir),
		filepath.Join("/lib", gnuDir),
		"/usr/lib64",
	)
	return dirs
}

func findLibraryVersionOnDisk(base string) string {
	for _, dir := range cudaLibrarySearchDirs() {
		matches, _ := filepath.Glob(filepath.Join(dir, base+"*"))
		for _, m := range matches {
			target := m
			if resolved, err := filepath.EvalSymlinks(m); err == nil && resolved != "" {
				target = resolved
			}
			if libBase, ver := SharedObjectVersion(filepath.Base(target)); libBase == base && ver != "" {
				return ver
			}
		}
	}
	return ""
}

// ProbeProcessCUDALibs scans /proc/<pid>/maps for the given PIDs and returns a
// map of loaded CUDA/NVIDIA shared library base names (such as "libcublasLt.so",
// "libnvrtc.so", "libcudart.so", "libcuda.so") to their resolved version strings.
func ProbeProcessCUDALibs(pids ...int) map[string]string {
	libs := make(map[string]string)
	seenPID := make(map[int]bool, len(pids))
	for _, pid := range pids {
		if pid <= 0 || seenPID[pid] {
			continue
		}
		seenPID[pid] = true
		data, err := os.ReadFile(fmt.Sprintf("/proc/%d/maps", pid))
		if err != nil {
			continue
		}
		parsed := ParseProcMapsCUDALibs(string(data), func(path string) string {
			if resolved, err := filepath.EvalSymlinks(path); err == nil && resolved != "" {
				return resolved
			}
			return path
		})
		for k, v := range parsed {
			if libs[k] == "" {
				libs[k] = v
			}
		}
	}
	return libs
}

// ParseProcMapsCUDALibs extracts loaded CUDA/NVIDIA shared library versions from
// the text of a Linux /proc/<pid>/maps file. The optional resolveSymlink callback
// resolves symlinks (such as libcublasLt.so.12 -> libcublasLt.so.12.8.4.1) to
// their full versioned filenames.
func ParseProcMapsCUDALibs(mapsContent string, resolveSymlink func(string) string) map[string]string {
	libs := make(map[string]string)
	seenPaths := make(map[string]bool)
	for _, line := range strings.Split(mapsContent, "\n") {
		idx := strings.IndexByte(line, '/')
		if idx < 0 {
			continue
		}
		path := strings.TrimSpace(line[idx:])
		if delIdx := strings.Index(path, " (deleted)"); delIdx >= 0 {
			path = strings.TrimSpace(path[:delIdx])
		}
		if seenPaths[path] {
			continue
		}
		seenPaths[path] = true
		if !isRelevantCUDALibPath(path) {
			continue
		}
		resolved := path
		if resolveSymlink != nil {
			if r := resolveSymlink(path); r != "" {
				resolved = r
			}
		}
		base, ver := SharedObjectVersion(filepath.Base(resolved))
		if base == "" || ver == "" {
			base, ver = SharedObjectVersion(filepath.Base(path))
		}
		if base != "" && ver != "" && libs[base] == "" {
			libs[base] = ver
		}
	}
	return libs
}

func isRelevantCUDALibPath(path string) bool {
	base := filepath.Base(path)
	if !strings.Contains(base, ".so") {
		return false
	}
	for _, prefix := range []string{
		"libcuda.so",
		"libcudart.so",
		"libcublas",
		"libnvrtc",
		"libcupti",
		"libcufft",
		"libcurand",
		"libcusolver",
		"libcusparse",
		"libnvJitLink",
		"libnccl",
		"libcudnn",
		"libnvidia-ml",
	} {
		if strings.HasPrefix(base, prefix) {
			return true
		}
	}
	return false
}

// SharedObjectVersion splits a versioned shared object filename such as
// "libcublasLt.so.13.1.0.3" into ("libcublasLt.so", "13.1.0.3").
func SharedObjectVersion(filename string) (base, version string) {
	i := strings.Index(filename, ".so.")
	if i < 0 {
		return "", ""
	}
	base = filename[:i+3]
	version = strings.TrimSpace(filename[i+4:])
	if version == "" || version[0] < '0' || version[0] > '9' {
		return "", ""
	}
	return base, version
}

// MajorMinor returns the major.minor prefix of a dotted version string. For
// example, MajorMinor("13.0.88") returns "13.0".
func MajorMinor(v string) string {
	v = strings.TrimPrefix(strings.TrimSpace(v), "V")
	parts := strings.Split(v, ".")
	if len(parts) >= 2 && parts[0] != "" && parts[1] != "" {
		return parts[0] + "." + parts[1]
	}
	return strings.TrimSpace(v)
}

// ProbeNVCCVersion runs nvcc --version (searching PATH and standard CUDA toolkit
// locations) and returns the compiler version string (for example "12.8.93").
func ProbeNVCCVersion(ctx context.Context) string {
	if ctx == nil {
		ctx = context.Background()
	}
	var candidates []string
	if p, err := exec.LookPath("nvcc"); err == nil && p != "" {
		candidates = append(candidates, p)
	}
	for _, root := range []string{os.Getenv("CUDA_HOME"), os.Getenv("CUDA_PATH"), "/usr/local/cuda"} {
		if root != "" {
			candidates = append(candidates, filepath.Join(root, "bin", "nvcc"))
		}
	}
	if matches, _ := filepath.Glob("/usr/local/cuda-*/bin/nvcc"); len(matches) > 0 {
		sort.Sort(sort.Reverse(sort.StringSlice(matches)))
		candidates = append(candidates, matches...)
	}
	for _, bin := range candidates {
		cctx, cancel := context.WithTimeout(ctx, 3*time.Second)
		out, err := exec.CommandContext(cctx, bin, "--version").Output()
		cancel()
		if err != nil {
			continue
		}
		if ver := ParseNVCCVersionOutput(string(out)); ver != "" {
			return ver
		}
	}
	return ""
}

// ParseNVCCVersionOutput extracts the version string from `nvcc --version` output.
func ParseNVCCVersionOutput(output string) string {
	for _, line := range strings.Split(output, "\n") {
		if idx := strings.Index(line, ", V"); idx >= 0 {
			rest := strings.TrimSpace(line[idx+3:])
			if sp := strings.IndexAny(rest, " \t\r\n"); sp >= 0 {
				rest = rest[:sp]
			}
			if rest != "" {
				return rest
			}
		}
		if idx := strings.Index(line, "release "); idx >= 0 {
			rest := strings.TrimSpace(line[idx+len("release "):])
			if comma := strings.IndexByte(rest, ','); comma >= 0 {
				rest = strings.TrimSpace(rest[:comma])
			}
			if rest != "" {
				return rest
			}
		}
	}
	return ""
}

// ReadLoadAvg reads the 1-, 5-, and 15-minute host CPU load averages with
// hoststate.Sample.
func ReadLoadAvg() ([3]float64, error) {
	st, err := sampleHost()
	if err != nil {
		return [3]float64{}, err
	}
	return [3]float64{st.Load1, st.Load5, st.Load15}, nil
}

var sampleHost = hoststate.Sample

// readLoadAvg stores the host load averages in *dst, or records why they
// could not be read.
func (s *SystemInfo) readLoadAvg(dst *[3]float64) {
	la, err := ReadLoadAvg()
	if err != nil {
		s.HostLoadAvgError = err.Error()
		return
	}
	*dst = la
}

// SampleHostCPU inspects running host processes via ps and returns the top
// non-engine CPU processes ("<comm>(pid=<pid>):<pct>%") and whether any
// non-engine process uses >= 50% CPU on a unified-memory GPU.
func SampleHostCPU(ctx context.Context, engineName string, unifiedMem bool) (topProcs []string, contended bool) {
	if ctx == nil {
		ctx = context.Background()
	}
	cctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	out, err := exec.CommandContext(cctx, "ps", "-eo", "pid,pcpu,comm", "--no-headers").Output()
	if err != nil {
		out, err = exec.CommandContext(cctx, "ps", "-axo", "pid,pcpu,comm").Output()
		if err != nil {
			return nil, false
		}
	}
	return EvaluateHostCPUOutput(string(out), engineName, os.Getpid(), unifiedMem)
}

// EvaluateHostCPUOutput parses `ps -eo pid,pcpu,comm` output, returning top
// non-engine processes (>= 10% CPU, up to 5) and whether host CPU contention
// (>= 50% CPU by a non-engine process on a unified-memory architecture) occurred.
func EvaluateHostCPUOutput(psOutput, engineName string, selfPID int, unifiedMem bool) (topProcs []string, contended bool) {
	type procEntry struct {
		text string
		cpu  float64
	}
	var entries []procEntry
	engineLower := strings.ToLower(strings.TrimSpace(engineName))

	for _, line := range strings.Split(psOutput, "\n") {
		f := strings.Fields(line)
		if len(f) < 3 {
			continue
		}
		pid, err := strconv.Atoi(f[0])
		if err != nil || pid <= 0 || pid == selfPID {
			continue
		}
		cpu, err := strconv.ParseFloat(f[1], 64)
		if err != nil || cpu < 10.0 {
			continue
		}
		comm := filepath.Base(f[2])
		if isIgnoredHostProc(comm, engineLower) {
			continue
		}
		entries = append(entries, procEntry{
			text: fmt.Sprintf("%s(pid=%d):%.1f%%", comm, pid, cpu),
			cpu:  cpu,
		})
		if unifiedMem && cpu >= ContentionCPUThresholdPct {
			contended = true
		}
	}
	sort.Slice(entries, func(i, j int) bool {
		if entries[i].cpu != entries[j].cpu {
			return entries[i].cpu > entries[j].cpu
		}
		return entries[i].text < entries[j].text
	})
	if len(entries) > 5 {
		entries = entries[:5]
	}
	topProcs = make([]string, len(entries))
	for i, e := range entries {
		topProcs[i] = e.text
	}
	return topProcs, contended
}

func isIgnoredHostProc(comm, engineLower string) bool {
	lower := strings.ToLower(strings.TrimSpace(comm))
	switch lower {
	case "ps", "top", "nvidia-smi", "dcgmi", "cudaprof", "servebench":
		return true
	}
	if strings.HasPrefix(lower, "sglang") || strings.HasPrefix(lower, "vllm") || strings.HasPrefix(lower, "llama-") {
		return true
	}
	if engineLower != "" && (lower == engineLower || strings.HasPrefix(lower, engineLower)) {
		return true
	}
	return false
}

// MergeTopCPUProcs merges two slices of "<comm>(pid=<pid>):<pct>%" strings,
// keeping the highest observed CPU percentage per process.
func MergeTopCPUProcs(existing, latest []string) []string {
	if len(existing) == 0 {
		return append([]string(nil), latest...)
	}
	if len(latest) == 0 {
		return append([]string(nil), existing...)
	}
	seen := make(map[string]string, len(existing)+len(latest))
	order := make([]string, 0, len(existing)+len(latest))
	add := func(item string) {
		key := item
		if idx := strings.LastIndexByte(item, ':'); idx > 0 {
			key = item[:idx]
		}
		if _, ok := seen[key]; !ok {
			order = append(order, key)
		}
		seen[key] = item
	}
	for _, s := range existing {
		add(s)
	}
	for _, s := range latest {
		add(s)
	}
	out := make([]string, 0, len(order))
	for _, k := range order {
		out = append(out, seen[k])
	}
	if len(out) > 5 {
		out = out[:5]
	}
	return out
}

// ResolveGitState returns the VCS commit hash and dirty flag from embedded Go
// build info or by querying git in repoDir (or the current working directory).
func ResolveGitState(repoDir string) (commit string, dirty bool) {
	if bi, ok := debug.ReadBuildInfo(); ok {
		for _, s := range bi.Settings {
			switch s.Key {
			case "vcs.revision":
				commit = strings.TrimSpace(s.Value)
				if len(commit) > 12 {
					commit = commit[:12]
				}
			case "vcs.modified":
				dirty = s.Value == "true"
			}
		}
	}
	if commit != "" {
		return commit, dirty
	}
	cctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	cmd := exec.CommandContext(cctx, "git", "rev-parse", "--short=9", "HEAD")
	if repoDir != "" {
		cmd.Dir = repoDir
	}
	if out, err := cmd.Output(); err == nil {
		commit = strings.TrimSpace(string(out))
	}
	if commit != "" {
		stCmd := exec.CommandContext(cctx, "git", "status", "--porcelain", "--untracked-files=no")
		if repoDir != "" {
			stCmd.Dir = repoDir
		}
		if out, err := stCmd.Output(); err == nil {
			dirty = strings.TrimSpace(string(out)) != ""
		}
		return commit, dirty
	}
	return "unknown", false
}
