package servebenchcmd

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ErrBlindContentionSampler reports that a contention timeline collected zero
// samples over a run lasting at least one second, or was nil when validated.
var ErrBlindContentionSampler = errors.New("servebench: blind contention timeline sampler")

// A ContentionInterval records a time span [StartMs, EndMs] (in milliseconds
// since the start of the run) during which a foreign process held an open
// /dev/nvidia* or /dev/nvidiactl file descriptor on the measured GPU.
type ContentionInterval struct {
	StartMs     int64    `json:"start_ms"`
	EndMs       int64    `json:"end_ms"`
	PID         int      `json:"pid"`
	Command     string   `json:"command"`
	DeviceFiles []string `json:"device_files,omitempty"`
}

// A CPUContentionInterval records a time span [StartMs, EndMs] during which a
// non-engine host process exceeded the active CPU core ceiling (measured from
// /proc/[pid]/stat utime+stime deltas) or /proc/loadavg ceiling on a
// unified-memory GPU (such as sm_121 Grace Blackwell GB10).
type CPUContentionInterval struct {
	StartMs  int64   `json:"start_ms"`
	EndMs    int64   `json:"end_ms"`
	PID      int     `json:"pid"`
	Command  string  `json:"command"`
	CPUCores float64 `json:"cpu_cores"`
	LoadAvg1 float64 `json:"loadavg_1,omitempty"`
}

// A ContentionTimeline summarizes zero-GPU-lock /proc contention sampling
// across a run without spawning nvidia-smi inside measured windows.
type ContentionTimeline struct {
	Samples         int                     `json:"samples"`
	IntervalMs      int64                   `json:"interval_ms"`
	DurationMs      int64                   `json:"duration_ms"`
	UnifiedMemory   bool                    `json:"unified_memory,omitempty"`
	MaxLoadAvg1     float64                 `json:"max_loadavg_1,omitempty"`
	GPUIntervals    []ContentionInterval    `json:"gpu_intervals,omitempty"`
	CPUIntervals    []CPUContentionInterval `json:"cpu_intervals,omitempty"`
	LoadedLibraries []string                `json:"loaded_libraries,omitempty"`
	Error           string                  `json:"error,omitempty"`
}

// Validate checks that the contention timeline is not blind over a > 1 s run
// and that all recorded intervals are well-formed.
func (t *ContentionTimeline) Validate() error {
	if t == nil {
		return ErrBlindContentionSampler
	}
	if t.Samples <= 0 && t.DurationMs >= 1000 {
		return fmt.Errorf("%w: 0 samples collected over %d ms run", ErrBlindContentionSampler, t.DurationMs)
	}
	for i, iv := range t.GPUIntervals {
		if iv.PID <= 0 || iv.EndMs < iv.StartMs || iv.Command == "" {
			return fmt.Errorf("servebench: invalid GPU contention interval %d: %+v", i, iv)
		}
	}
	for i, iv := range t.CPUIntervals {
		if iv.PID <= 0 || iv.EndMs < iv.StartMs || iv.Command == "" {
			return fmt.Errorf("servebench: invalid CPU contention interval %d: %+v", i, iv)
		}
	}
	return nil
}

// ContentionTimelineConfig configures a zero-perturbation /proc contention scanner.
type ContentionTimelineConfig struct {
	ProcRoot           string
	GPUIndex           int
	EnginePIDs         []int
	SelfPID            int
	Interval           time.Duration
	UnifiedMemory      bool
	MaxForeignCPUCores float64
	MaxLoadAvg1        float64
	ClockTicksPerSec   float64
}

type procCPUSnapshot struct {
	ticks uint64
	at    time.Time
}

// ContentionTimelineScanner periodically scans /proc/*/fd for foreign processes
// holding /dev/nvidia* descriptors and (on unified-memory systems) /proc/*/stat
// and /proc/loadavg for host-CPU bursts without acquiring NVML/driver locks.
type ContentionTimelineScanner struct {
	mu      sync.Mutex
	cfg     ContentionTimelineConfig
	start   time.Time
	lastAt  time.Time
	samples int

	gpuByPID    map[int]*ContentionInterval
	gpuOrder    []int
	cpuByPID    map[int]*CPUContentionInterval
	cpuOrder    []int
	prevCPU     map[int]procCPUSnapshot
	maxLoadAvg1 float64
	loadedLibs  map[string]bool
	firstErr    error

	stopCh  chan struct{}
	stopped bool
	wg      sync.WaitGroup
}

// NewContentionTimelineScanner creates a scanner with the given configuration.
func NewContentionTimelineScanner(cfg ContentionTimelineConfig) *ContentionTimelineScanner {
	if cfg.ProcRoot == "" {
		cfg.ProcRoot = "/proc"
	}
	if cfg.SelfPID == 0 {
		cfg.SelfPID = os.Getpid()
	}
	if cfg.Interval <= 0 {
		cfg.Interval = 25 * time.Millisecond
	}
	if cfg.MaxForeignCPUCores <= 0 {
		cfg.MaxForeignCPUCores = 1.5
	}
	if cfg.ClockTicksPerSec <= 0 {
		cfg.ClockTicksPerSec = 100.0
	}
	now := time.Now()
	return &ContentionTimelineScanner{
		cfg:        cfg,
		start:      now,
		lastAt:     now,
		gpuByPID:   make(map[int]*ContentionInterval),
		cpuByPID:   make(map[int]*CPUContentionInterval),
		prevCPU:    make(map[int]procCPUSnapshot),
		loadedLibs: make(map[string]bool),
	}
}

// Start launches the background /proc polling loop.
func (s *ContentionTimelineScanner) Start() {
	s.mu.Lock()
	if s.stopCh != nil {
		s.mu.Unlock()
		return
	}
	now := time.Now()
	s.start = now
	s.lastAt = now
	stopCh := make(chan struct{})
	s.stopCh = stopCh
	interval := s.cfg.Interval
	s.mu.Unlock()

	s.SampleOnce(now)

	s.wg.Add(1)
	go func() {
		defer s.wg.Done()
		ticker := time.NewTicker(interval)
		defer ticker.Stop()
		for {
			select {
			case <-stopCh:
				return
			case t := <-ticker.C:
				s.SampleOnce(t)
			}
		}
	}()
}

// Stop halts background polling and returns the finalized [ContentionTimeline].
func (s *ContentionTimelineScanner) Stop() *ContentionTimeline {
	s.mu.Lock()
	stopCh := s.stopCh
	alreadyStopped := s.stopped
	s.stopped = true
	s.mu.Unlock()

	if stopCh != nil && !alreadyStopped {
		close(stopCh)
		s.wg.Wait()
	}
	return s.Timeline(time.Now())
}

// SampleOnce performs a single synchronous scan of ProcRoot at timestamp now.
func (s *ContentionTimelineScanner) SampleOnce(now time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.samples == 0 && now.Before(s.start) {
		s.start = now
	}
	if now.After(s.lastAt) {
		s.lastAt = now
	}
	elapsedMs := max(int64(0), now.Sub(s.start).Milliseconds())
	stepMs := max(int64(1), s.cfg.Interval.Milliseconds())

	entries, err := os.ReadDir(s.cfg.ProcRoot)
	if err != nil {
		if s.firstErr == nil {
			s.firstErr = err
		}
		return
	}
	s.samples++

	var load1 float64
	if s.cfg.UnifiedMemory {
		if l, ok := readProcLoadAvg1(s.cfg.ProcRoot); ok {
			load1 = l
			if l > s.maxLoadAvg1 {
				s.maxLoadAvg1 = l
			}
		}
	}

	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		pid, err := strconv.Atoi(entry.Name())
		if err != nil || pid <= 0 || pid == s.cfg.SelfPID || descendsInProc(s.cfg.ProcRoot, pid, []int{s.cfg.SelfPID}) {
			continue
		}
		if descendsInProc(s.cfg.ProcRoot, pid, s.cfg.EnginePIDs) {
			for _, lib := range readProcCUDALibs(s.cfg.ProcRoot, pid) {
				s.loadedLibs[lib] = true
			}
			continue
		}

		// 1. Check /proc/<pid>/fd for open /dev/nvidia* descriptors on the measured GPU.
		devFiles := scanProcNvidiaFDs(s.cfg.ProcRoot, pid, s.cfg.GPUIndex)
		if len(devFiles) > 0 {
			comm := readProcComm(s.cfg.ProcRoot, pid)
			if iv, ok := s.gpuByPID[pid]; ok {
				iv.EndMs = max(iv.EndMs, elapsedMs+stepMs)
				for _, df := range devFiles {
					if !slices.Contains(iv.DeviceFiles, df) {
						iv.DeviceFiles = append(iv.DeviceFiles, df)
					}
				}
			} else {
				s.gpuByPID[pid] = &ContentionInterval{
					StartMs:     elapsedMs,
					EndMs:       elapsedMs + stepMs,
					PID:         pid,
					Command:     comm,
					DeviceFiles: devFiles,
				}
				s.gpuOrder = append(s.gpuOrder, pid)
			}
		}

		// 2. On unified memory (GB10 sm_121), check non-engine host-CPU active cores.
		if s.cfg.UnifiedMemory {
			comm, ticks, ok := readProcStatTicks(s.cfg.ProcRoot, pid)
			if !ok {
				continue
			}
			prev, seen := s.prevCPU[pid]
			s.prevCPU[pid] = procCPUSnapshot{ticks: ticks, at: now}
			if !seen {
				continue
			}
			dt := now.Sub(prev.at).Seconds()
			if dt <= 0 || ticks < prev.ticks {
				continue
			}
			deltaTicks := ticks - prev.ticks
			cores := (float64(deltaTicks) / s.cfg.ClockTicksPerSec) / dt
			loadTriggered := s.cfg.MaxLoadAvg1 > 0 && load1 >= s.cfg.MaxLoadAvg1 && cores >= 0.5
			if cores >= s.cfg.MaxForeignCPUCores || loadTriggered {
				prevMs := max(int64(0), prev.at.Sub(s.start).Milliseconds())
				endMs := max(prevMs+1, elapsedMs)
				if iv, ok := s.cpuByPID[pid]; ok {
					iv.EndMs = max(iv.EndMs, endMs)
					if cores > iv.CPUCores {
						iv.CPUCores = cores
					}
					if load1 > iv.LoadAvg1 {
						iv.LoadAvg1 = load1
					}
				} else {
					if comm == "" {
						comm = readProcComm(s.cfg.ProcRoot, pid)
					}
					s.cpuByPID[pid] = &CPUContentionInterval{
						StartMs:  prevMs,
						EndMs:    endMs,
						PID:      pid,
						Command:  comm,
						CPUCores: cores,
						LoadAvg1: load1,
					}
					s.cpuOrder = append(s.cpuOrder, pid)
				}
			}
		}
	}
}

// Timeline returns a snapshot of the collected [ContentionTimeline] up to endTime.
func (s *ContentionTimelineScanner) Timeline(endTime time.Time) *ContentionTimeline {
	s.mu.Lock()
	defer s.mu.Unlock()

	if endTime.Before(s.lastAt) {
		endTime = s.lastAt
	}
	durMs := max(int64(0), endTime.Sub(s.start).Milliseconds())

	for _, pid := range s.cfg.EnginePIDs {
		for _, lib := range readProcCUDALibs(s.cfg.ProcRoot, pid) {
			s.loadedLibs[lib] = true
		}
	}

	gpuIntervals := make([]ContentionInterval, 0, len(s.gpuOrder))
	for _, pid := range s.gpuOrder {
		iv := *s.gpuByPID[pid]
		iv.DeviceFiles = slices.Clone(iv.DeviceFiles)
		slices.Sort(iv.DeviceFiles)
		gpuIntervals = append(gpuIntervals, iv)
	}

	cpuIntervals := make([]CPUContentionInterval, 0, len(s.cpuOrder))
	for _, pid := range s.cpuOrder {
		cpuIntervals = append(cpuIntervals, *s.cpuByPID[pid])
	}

	var libs []string
	for lib := range s.loadedLibs {
		libs = append(libs, lib)
	}
	slices.Sort(libs)

	out := &ContentionTimeline{
		Samples:         s.samples,
		IntervalMs:      s.cfg.Interval.Milliseconds(),
		DurationMs:      durMs,
		UnifiedMemory:   s.cfg.UnifiedMemory,
		MaxLoadAvg1:     s.maxLoadAvg1,
		GPUIntervals:    gpuIntervals,
		CPUIntervals:    cpuIntervals,
		LoadedLibraries: libs,
	}
	if s.firstErr != nil {
		out.Error = s.firstErr.Error()
	}
	return out
}

func scanProcNvidiaFDs(procRoot string, pid, gpuIndex int) []string {
	fdDir := filepath.Join(procRoot, strconv.Itoa(pid), "fd")
	fds, err := os.ReadDir(fdDir)
	if err != nil {
		return nil
	}
	targetDev := ""
	if gpuIndex >= 0 {
		targetDev = fmt.Sprintf("/dev/nvidia%d", gpuIndex)
	}
	var matchedTarget bool
	var matchedOtherGPU bool
	var ctlFiles []string
	var devFiles []string

	for _, fd := range fds {
		link, err := os.Readlink(filepath.Join(fdDir, fd.Name()))
		if err != nil {
			continue
		}
		// Strip " (deleted)" suffix if present.
		link, _, _ = strings.Cut(link, " ")
		if !strings.HasPrefix(link, "/dev/nvidia") {
			continue
		}
		if link == "/dev/nvidiactl" || link == "/dev/nvidia-uvm" || link == "/dev/nvidia-uvm-tools" {
			if !slices.Contains(ctlFiles, link) {
				ctlFiles = append(ctlFiles, link)
			}
			continue
		}
		rest := strings.TrimPrefix(link, "/dev/nvidia")
		if rest == "" || rest[0] < '0' || rest[0] > '9' {
			continue
		}
		if _, err := strconv.Atoi(rest); err != nil {
			continue
		}
		if targetDev == "" || link == targetDev {
			matchedTarget = true
			if !slices.Contains(devFiles, link) {
				devFiles = append(devFiles, link)
			}
		} else {
			matchedOtherGPU = true
		}
	}

	if matchedTarget {
		for _, cf := range ctlFiles {
			if !slices.Contains(devFiles, cf) {
				devFiles = append(devFiles, cf)
			}
		}
		slices.Sort(devFiles)
		return devFiles
	}
	if !matchedOtherGPU && len(ctlFiles) > 0 {
		slices.Sort(ctlFiles)
		return ctlFiles
	}
	return nil
}

func descendsInProc(procRoot string, pid int, roots []int) bool {
	for range 64 {
		if slices.Contains(roots, pid) {
			return true
		}
		pp, ok := ppidInProc(procRoot, pid)
		if !ok || pp <= 1 {
			return false
		}
		pid = pp
	}
	return false
}

func ppidInProc(procRoot string, pid int) (int, bool) {
	data, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(pid), "stat"))
	if err != nil {
		return 0, false
	}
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

func readProcComm(procRoot string, pid int) string {
	if data, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(pid), "comm")); err == nil {
		if s := strings.TrimSpace(string(data)); s != "" {
			return s
		}
	}
	if comm, _, ok := readProcStatTicks(procRoot, pid); ok && comm != "" {
		return comm
	}
	return fmt.Sprintf("pid-%d", pid)
}

func readProcStatTicks(procRoot string, pid int) (string, uint64, bool) {
	data, err := os.ReadFile(filepath.Join(procRoot, strconv.Itoa(pid), "stat"))
	if err != nil {
		return "", 0, false
	}
	openIdx := bytes.IndexByte(data, '(')
	closeIdx := bytes.LastIndexByte(data, ')')
	if openIdx < 0 || closeIdx <= openIdx {
		return "", 0, false
	}
	comm := string(data[openIdx+1 : closeIdx])
	fields := strings.Fields(string(data[closeIdx+1:]))
	// After "(comm)", fields[0] is state (field 3), fields[11] is utime (field 14), fields[12] is stime (field 15).
	if len(fields) < 13 {
		return comm, 0, false
	}
	utime, err1 := strconv.ParseUint(fields[11], 10, 64)
	stime, err2 := strconv.ParseUint(fields[12], 10, 64)
	if err1 != nil || err2 != nil {
		return comm, 0, false
	}
	return comm, utime + stime, true
}

func readProcLoadAvg1(procRoot string) (float64, bool) {
	data, err := os.ReadFile(filepath.Join(procRoot, "loadavg"))
	if err != nil {
		return 0, false
	}
	fields := strings.Fields(string(data))
	if len(fields) == 0 {
		return 0, false
	}
	v, err := strconv.ParseFloat(fields[0], 64)
	return v, err == nil
}

func readProcCUDALibs(procRoot string, pid int) []string {
	if pid <= 0 {
		return nil
	}
	f, err := os.Open(filepath.Join(procRoot, strconv.Itoa(pid), "maps"))
	if err != nil {
		return nil
	}
	defer f.Close()

	seen := make(map[string]bool)
	var libs []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 6 {
			continue
		}
		path := fields[len(fields)-1]
		if !strings.HasPrefix(path, "/") {
			continue
		}
		base := filepath.Base(path)
		if isCUDASharedLibName(base) && !seen[path] {
			seen[path] = true
			libs = append(libs, path)
		}
	}
	slices.Sort(libs)
	return libs
}

func isCUDASharedLibName(base string) bool {
	prefixes := []string{
		"libcuda.so",
		"libcudart.so",
		"libcublas.so",
		"libcublasLt.so",
		"libnvrtc.so",
		"libcupti.so",
		"libcurand.so",
		"libcusolver.so",
		"libcusparse.so",
		"libcudnn.so",
		"libnccl.so",
		"libnvidia-ml.so",
	}
	for _, p := range prefixes {
		if base == p || strings.HasPrefix(base, p+".") {
			return true
		}
	}
	return false
}

func isUnifiedMemoryGPU(g *GPU) bool {
	if g == nil {
		return false
	}
	up := strings.ToUpper(g.Name)
	return strings.Contains(up, "GB10") || strings.Contains(up, "GRACE") || strings.Contains(up, "SM_121")
}
