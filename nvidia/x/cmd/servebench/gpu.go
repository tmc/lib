package main

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// hostCPUThresholdPct is the single-process %CPU threshold above which a
// non-engine host process on a unified-memory GPU (such as NVIDIA GB10,
// where Grace CPU and Blackwell GPU share LPDDR5X memory controllers)
// marks the sample contended.
//
// Calibrated empirically on NVIDIA GB10 (Llama-3.2-1B decode, Arm 2 graphs,
// N=10 interleaved ABBA blocks):
//   - 0 Grace CPU STREAM cores (A/A quiet): 12.988 vs 13.024 ms (0.986x [0.965..1.003])
//   - 1 Grace CPU STREAM core (100% CPU, 18.4 GB/s): 13.000 -> 14.211 ms (+9.40%, 10/10, p=0.00195)
//   - 2 Grace CPU STREAM cores (200% CPU, 35.5 GB/s): 13.063 -> 15.550 ms (+19.06%, 10/10, p=0.00195)
//   - 4 Grace CPU STREAM cores (400% CPU, 63.6 GB/s): 13.162 -> 19.286 ms (+45.20%, 10/10, p=0.00195)
//   - 8 Grace CPU STREAM cores (800% CPU, 95.5 GB/s): 13.192 -> 27.365 ms (+106.24%, 10/10, p=0.00195)
//
// Normal idle host daemons stay at <= 12% CPU; 50% CPU (0.5 core) catches any
// active single-core memory or build consumer before it shifts GPU step latency
// past the A/A noise floor.
const hostCPUThresholdPct = 50.0

// smi runs nvidia-smi and, on unified-memory GPUs, samples host CPU activity.
type smi struct {
	path    string
	unified bool
}

func (s smi) query(args ...string) ([][]string, error) {
	out, err := exec.Command(s.path, args...).Output()
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			return nil, fmt.Errorf("%s: %v: %s", s.path, err, bytes.TrimSpace(ee.Stderr))
		}
		return nil, fmt.Errorf("%s: %v", s.path, err)
	}
	var rows [][]string
	for line := range strings.Lines(string(out)) {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		f := strings.Split(line, ",")
		for i := range f {
			f[i] = strings.TrimSpace(f[i])
		}
		rows = append(rows, f)
	}
	return rows, nil
}

// gpu describes GPU index i. Failures are recorded in GPU.Error.
func (s smi) gpu(i int) *GPU {
	g := &GPU{Index: i}
	rows, err := s.query("-i", strconv.Itoa(i),
		"--query-gpu=uuid,name,driver_version,memory.total,clocks.sm,clocks.max.sm,clocks.mem,power.limit,pstate",
		"--format=csv,noheader,nounits")
	if err == nil && (len(rows) != 1 || len(rows[0]) != 9) {
		err = fmt.Errorf("nvidia-smi: unexpected output %q", rows)
	}
	if err != nil {
		g.Error = err.Error()
		return g
	}
	f := rows[0]
	g.UUID, g.Name, g.Driver, g.MemoryMiB = f[0], f[1], f[2], f[3]
	g.ClockSMMHz, g.MaxSMMHz, g.ClockMemMHz, g.PowerLimitW, g.PState = f[4], f[5], f[6], f[7], f[8]
	return g
}

// sample lists the compute processes on all GPUs.
func (s smi) sample(when string, engine []int) GPUSample {
	sm := GPUSample{Time: time.Now().UTC(), When: when, Apps: []GPUApp{}}
	rows, err := s.query("--query-compute-apps=pid,process_name,gpu_uuid,used_memory", "--format=csv,noheader,nounits")
	if err != nil {
		sm.Error = err.Error()
		return sm
	}
	for _, f := range rows {
		if len(f) != 4 {
			sm.Error = fmt.Sprintf("nvidia-smi: unexpected row %q", f)
			continue
		}
		pid, err := strconv.Atoi(f[0])
		if err != nil {
			sm.Error = fmt.Sprintf("nvidia-smi: bad pid %q", f[0])
			continue
		}
		sm.Apps = append(sm.Apps, GPUApp{PID: pid, Name: f[1], GPUUUID: f[2], MemMiB: f[3], Engine: descends(pid, engine)})
	}
	if s.unified {
		sm.LoadAvg = s.readLoadAvg()
		sm.HostApps = s.sampleHost(engine)
	}
	return sm
}

func (s smi) readLoadAvg() string {
	for _, p := range []string{filepath.Join(filepath.Dir(s.path), "loadavg"), "/proc/loadavg"} {
		if data, err := os.ReadFile(p); err == nil {
			if f := strings.Fields(string(data)); len(f) >= 3 {
				return strings.Join(f[:3], " ")
			}
		}
	}
	return ""
}

// sampleHost returns host CPU processes at or above hostCPUThresholdPct (%CPU).
func (s smi) sampleHost(engine []int) []GPUApp {
	var out []byte
	hostFile := filepath.Join(filepath.Dir(s.path), "apps-host")
	if data, err := os.ReadFile(hostFile); err == nil {
		out = data
	} else if filepath.Base(s.path) == "nvidia-smi" {
		data, err := exec.Command("ps", "-eo", "pid=,pcpu=,comm=").Output()
		if err != nil {
			return nil
		}
		out = data
	} else {
		return nil
	}
	self := os.Getpid()
	var apps []GPUApp
	for line := range strings.Lines(string(out)) {
		f := strings.Fields(strings.TrimSpace(line))
		if len(f) < 3 {
			continue
		}
		pid, err1 := strconv.Atoi(strings.TrimSuffix(f[0], ","))
		pcpu, err2 := strconv.ParseFloat(strings.TrimSuffix(f[1], ","), 64)
		comm := strings.TrimSuffix(f[2], ",")
		if err1 != nil || err2 != nil || pid == self || comm == "ps" {
			continue
		}
		if pcpu < hostCPUThresholdPct {
			continue
		}
		apps = append(apps, GPUApp{
			PID:     pid,
			Name:    comm,
			GPUUUID: "host-cpu",
			MemMiB:  fmt.Sprintf("%.0f%%cpu", pcpu),
			Engine:  descends(pid, engine),
		})
	}
	return apps
}

// probeCUDALibs inspects the loaded shared libraries in /proc/<pid>/maps for
// the engine's processes (falling back to ldconfig and standard CUDA library
// paths when /proc maps are unavailable) and returns the resolved CUDA toolkit,
// cuBLASLt version, NVRTC version, and per-library resolved file paths.
func (s smi) probeCUDALibs(pids []int) (toolkit, cublasltVer, nvrtcVer string, libs map[string]string) {
	want := []string{"libcublasLt.so", "libnvrtc.so", "libcuda.so", "libcudart.so"}
	found := map[string]string{}
	scanMaps := func(data []byte) {
		for line := range strings.Lines(string(data)) {
			f := strings.Fields(line)
			if len(f) < 6 || !strings.HasPrefix(f[5], "/") {
				continue
			}
			p := f[5]
			if resolved, err := filepath.EvalSymlinks(p); err == nil {
				p = resolved
			}
			base := filepath.Base(p)
			for _, prefix := range want {
				if found[prefix] == "" && (base == prefix || strings.HasPrefix(base, prefix+".")) {
					found[prefix] = p
				}
			}
		}
	}
	if data, err := os.ReadFile(filepath.Join(filepath.Dir(s.path), "cuda-maps")); err == nil {
		scanMaps(data)
	} else if filepath.Base(s.path) == "nvidia-smi" {
		for _, pid := range allEnginePIDs(pids) {
			if data, err := os.ReadFile(fmt.Sprintf("/proc/%d/maps", pid)); err == nil {
				scanMaps(data)
			}
		}
		for _, envPair := range [][2]string{
			{"libcublasLt.so", os.Getenv("CUBLASLT_LIB_PATH")},
			{"libnvrtc.so", os.Getenv("NVRTC_LIB_PATH")},
		} {
			if found[envPair[0]] == "" && envPair[1] != "" {
				p := envPair[1]
				if resolved, err := filepath.EvalSymlinks(p); err == nil {
					p = resolved
				}
				found[envPair[0]] = p
			}
		}
		if len(found) < len(want) {
			var dirs []string
			for d := range strings.SplitSeq(os.Getenv("LD_LIBRARY_PATH"), string(os.PathListSeparator)) {
				if d != "" {
					dirs = append(dirs, d)
				}
			}
			dirs = append(dirs,
				"/usr/local/cuda/targets/sbsa-linux/lib",
				"/usr/local/cuda/targets/x86_64-linux/lib",
				"/usr/local/cuda/lib64",
				"/usr/lib/aarch64-linux-gnu",
				"/usr/lib/x86_64-linux-gnu",
			)
			for _, prefix := range want {
				if found[prefix] != "" {
					continue
				}
				for _, d := range dirs {
					matches, _ := filepath.Glob(filepath.Join(d, prefix+"*"))
					for _, m := range matches {
						if resolved, err := filepath.EvalSymlinks(m); err == nil {
							found[prefix] = resolved
							break
						}
					}
					if found[prefix] != "" {
						break
					}
				}
			}
		}
	}
	cublasltVer = soVersion(found["libcublasLt.so"], "libcublasLt.so.")
	nvrtcVer = soVersion(found["libnvrtc.so"], "libnvrtc.so.")
	if rtVer := soVersion(found["libcudart.so"], "libcudart.so."); rtVer != "" {
		toolkit = majorMinor(rtVer)
	} else if nvrtcVer != "" {
		toolkit = majorMinor(nvrtcVer)
	}
	if len(found) == 0 {
		found = nil
	}
	return toolkit, cublasltVer, nvrtcVer, found
}

func allEnginePIDs(roots []int) []int {
	if len(roots) == 0 {
		return nil
	}
	out := append([]int(nil), roots...)
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return out
	}
	for _, e := range entries {
		pid, err := strconv.Atoi(e.Name())
		if err != nil {
			continue
		}
		if descends(pid, roots) {
			out = append(out, pid)
		}
	}
	return out
}

func soVersion(path, prefix string) string {
	if path == "" {
		return ""
	}
	base := filepath.Base(path)
	if _, ver, ok := strings.Cut(base, prefix); ok {
		return ver
	}
	return ""
}

func majorMinor(ver string) string {
	parts := strings.Split(ver, ".")
	if len(parts) >= 2 {
		return parts[0] + "." + parts[1]
	}
	return ver
}

// descends reports whether pid is one of roots or a descendant of one,
// following parent links in /proc.
func descends(pid int, roots []int) bool {
	for range 64 {
		for _, r := range roots {
			if pid == r {
				return true
			}
		}
		pp, ok := ppid(pid)
		if !ok || pp <= 1 {
			return false
		}
		pid = pp
	}
	return false
}

func ppid(pid int) (int, bool) {
	data, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return 0, false
	}
	// The command name is parenthesized and may contain spaces.
	i := bytes.LastIndexByte(data, ')')
	if i < 0 {
		return 0, false
	}
	f := strings.Fields(string(data[i+1:]))
	if len(f) < 2 {
		return 0, false
	}
	p, err := strconv.Atoi(f[1])
	return p, err == nil
}

// contention sets r.Contended, r.ContendedBy and r.Unattributed from the
// samples: any process on the measured GPU that is not the engine counts,
// and on unified-memory GPUs any non-engine host CPU process at or above
// hostCPUThresholdPct counts too. A sample that failed counts as well,
// since it cannot show the GPU was free.
func (r *Record) contention() {
	r.Contended, r.ContendedBy, r.Unattributed = false, nil, false
	seen := map[int]bool{}
	for _, s := range r.GPUSamples {
		if s.Error != "" {
			r.Contended = true
		}
		for _, a := range s.Apps {
			known := r.GPU != nil && r.GPU.UUID != ""
			if a.Engine || known && a.GPUUUID != r.GPU.UUID {
				continue
			}
			if len(r.Engine.PIDs) == 0 {
				r.Unattributed = true
			}
			r.Contended = true
			if !seen[a.PID] {
				seen[a.PID] = true
				r.ContendedBy = append(r.ContendedBy, a)
			}
		}
		if r.GPU.unified() {
			for _, a := range s.HostApps {
				if a.Engine {
					continue
				}
				if len(r.Engine.PIDs) == 0 {
					r.Unattributed = true
				}
				r.Contended = true
				if !seen[a.PID] {
					seen[a.PID] = true
					r.ContendedBy = append(r.ContendedBy, a)
				}
			}
		}
	}
	if tl := r.ContentionTimeline; tl != nil {
		if tl.Error != "" {
			r.Contended = true
		}
		var gpuUUID string
		if r.GPU != nil {
			gpuUUID = r.GPU.UUID
		}
		for _, iv := range tl.GPUIntervals {
			if len(r.Engine.PIDs) == 0 {
				r.Unattributed = true
			}
			r.Contended = true
			if !seen[iv.PID] {
				seen[iv.PID] = true
				r.ContendedBy = append(r.ContendedBy, GPUApp{
					PID:     iv.PID,
					Name:    iv.Command,
					GPUUUID: gpuUUID,
				})
			}
		}
		for _, iv := range tl.CPUIntervals {
			r.Contended = true
			if !seen[iv.PID] {
				seen[iv.PID] = true
				r.ContendedBy = append(r.ContendedBy, GPUApp{
					PID:  iv.PID,
					Name: iv.Command,
				})
			}
		}
	}
}
