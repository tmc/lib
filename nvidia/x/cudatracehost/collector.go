package cudatracehost

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"

	"github.com/tmc/lib/ebpfhost"
	"github.com/tmc/lib/nvidia/x/cudaprobe"
)

// Config identifies a running target and exact CUDA library version. Library
// must be the target's mapped image, not an unrelated host library. Layer is
// either runtime or driver; combining layers would double count nested APIs.
type Config struct {
	PID                                int
	Library, Version, Layer, TraceRoot string
	Symbols                            []string
	Scheduler                          bool
	MaxPending                         int
}

// Collector owns probe lifetime and bounded host-call correlation. It exposes
// raw scheduler events without claiming an exact request/goroutine join.
type Collector struct {
	trace   *ebpfhost.Collector
	calls   *Correlator
	process cudaprobe.Process
	pid     int
}

// Result preserves raw transport even when a line cannot be decoded. Scheduler
// is an observed host scheduling line, not GPU evidence.
type Result struct {
	Raw       string
	Capture   *cudaprobe.Capture
	Scheduler bool
}

// Open resolves and attaches entry/return probes. Permission, missing symbols,
// unsupported signatures and tracefs failures return errors without fallback.
func Open(cfg Config) (*Collector, error) {
	if runtime.GOOS != "linux" || runtime.GOARCH != "amd64" {
		return nil, fmt.Errorf("cudatracehost: linux/amd64 required")
	}
	if !filepath.IsAbs(cfg.Library) {
		return nil, fmt.Errorf("cudatracehost: library path must be absolute")
	}
	if cfg.PID <= 0 || cfg.Library == "" || cfg.Version == "" || (cfg.Layer != "runtime" && cfg.Layer != "driver") {
		return nil, fmt.Errorf("cudatracehost: missing target/library/layer identity")
	}
	generation, err := ebpfhost.ProcessStartTime(cfg.PID)
	if err != nil {
		return nil, err
	}
	// Resolve the target mount namespace path and verify that the file is mapped.
	maps, err := os.ReadFile(fmt.Sprintf("/proc/%d/maps", cfg.PID))
	if err != nil {
		return nil, err
	}
	mapped := false
	var mappedInode uint64
	for _, line := range strings.Split(string(maps), "\n") {
		fields := strings.Fields(line)
		if len(fields) >= 6 && fields[5] == cfg.Library {
			mapped = true
			mappedInode, err = strconv.ParseUint(fields[4], 10, 64)
			if err != nil {
				return nil, err
			}
			break
		}
	}
	if !mapped {
		return nil, fmt.Errorf("cudatracehost: library is not mapped by target")
	}
	path := fmt.Sprintf("/proc/%d/root%s", cfg.PID, cfg.Library)
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok || stat.Ino != mappedInode {
		return nil, fmt.Errorf("cudatracehost: mapped library inode changed")
	}
	if cfg.MaxPending == 0 {
		cfg.MaxPending = 4096
	}
	var targets []Target
	var probes []ebpfhost.Probe
	for i, symbol := range cfg.Symbols {
		n, layer, ok := signature(symbol)
		if !ok || layer != cfg.Layer {
			return nil, fmt.Errorf("cudatracehost: unsupported %s symbol %s", cfg.Layer, symbol)
		}
		image, err := ebpfhost.ResolveImage(path, symbol)
		if err != nil {
			return nil, err
		}
		name := fmt.Sprintf("cuda%d", i)
		id := cudaprobe.Identity{Process: cudaprobe.Process{PID: uint32(cfg.PID), Generation: generation}, Provenance: "linux_tracefs_uprobe", Library: cfg.Library, BuildID: image.BuildID, Version: cfg.Version, Symbol: symbol, ABI: "linux-amd64-sysv-v1"}
		targets = append(targets, Target{Name: name, Identity: id, Arguments: n})
		var fetch []string
		regs := []string{"%di", "%si", "%dx", "%cx", "%r8", "%r9"}
		for j := 0; j < n; j++ {
			arg := fmt.Sprintf("+%d(%%sp)", 8+(j-6)*8)
			if j < 6 {
				arg = regs[j]
			}
			fetch = append(fetch, fmt.Sprintf("a%d=%s:u64", j, arg))
		}
		probes = append(probes, ebpfhost.Probe{Path: path, Offset: image.Offset, Name: name + "_in", FetchArgs: strings.Join(fetch, " ")}, ebpfhost.Probe{Path: path, Offset: image.Offset, Name: name + "_out", Return: true, FetchArgs: "ret=$retval:u64"})
	}
	calls, err := NewCorrelator(targets, cfg.MaxPending)
	if err != nil {
		return nil, err
	}
	trace, err := ebpfhost.Open(ebpfhost.Config{PID: cfg.PID, TraceRoot: cfg.TraceRoot, Probes: probes, Scheduler: cfg.Scheduler})
	if err != nil {
		return nil, err
	}
	after, err := ebpfhost.ProcessStartTime(cfg.PID)
	if err != nil || after != generation {
		trace.Close()
		return nil, fmt.Errorf("cudatracehost: process generation changed during attachment")
	}
	return &Collector{trace: trace, calls: calls, process: cudaprobe.Process{PID: uint32(cfg.PID), Generation: generation}, pid: cfg.PID}, nil
}

func signature(s string) (int, string, bool) {
	driver := map[string]int{"cuLaunchKernel": 11, "cuMemAlloc_v2": 2, "cuMemFree_v2": 1, "cuMemcpyHtoD_v2": 3, "cuMemcpyDtoH_v2": 3, "cuMemcpyDtoD_v2": 3, "cuMemcpyHtoDAsync_v2": 4, "cuMemcpyDtoHAsync_v2": 4, "cuMemcpyDtoDAsync_v2": 4, "cuCtxSynchronize": 0, "cuStreamSynchronize": 1, "cuGraphLaunch": 2}
	if n, ok := driver[s]; ok {
		return n, "driver", true
	}
	rt := map[string]int{"cudaLaunchKernel": 8, "cudaMalloc": 2, "cudaFree": 1, "cudaMemcpy": 4, "cudaMemcpyAsync": 5, "cudaDeviceSynchronize": 0, "cudaStreamSynchronize": 1, "cudaGraphLaunch": 2}
	n, ok := rt[s]
	return n, "runtime", ok
}

// Next returns the next raw event and optional completed call. Unknown transport
// or return pairing marks the capture incomplete and returns the original line.
func (c *Collector) Next(ctx context.Context) (Result, error) {
	generation, err := ebpfhost.ProcessStartTime(c.pid)
	if err != nil || generation != c.process.Generation {
		c.calls.Gap()
		return Result{}, fmt.Errorf("cudatracehost: target process lifetime ended or changed")
	}
	r, err := c.trace.Read(ctx)
	if err != nil {
		c.calls.Gap()
		return Result{}, err
	}
	result := Result{Raw: r.Line}
	generation, err = ebpfhost.ProcessStartTime(c.pid)
	if err != nil || generation != c.process.Generation {
		c.calls.Gap()
		return result, fmt.Errorf("cudatracehost: target process lifetime changed during read")
	}
	if strings.Contains(r.Line, ": sched_switch:") || strings.Contains(r.Line, ": sched_wakeup:") || strings.Contains(r.Line, ": sched_wakeup_new:") {
		result.Scheduler = true
		return result, nil
	}
	o, err := Parse(r.Line)
	if err != nil {
		c.calls.Gap()
		return result, err
	}
	if _, memberErr := os.Stat(fmt.Sprintf("/proc/%d/task/%d", c.pid, o.TID)); memberErr != nil {
		c.calls.Gap()
		return result, fmt.Errorf("cudatracehost: thread membership unavailable: %w", memberErr)
	}
	result.Capture, err = c.calls.Observe(o)
	return result, err
}

// Close detaches owned probes. Missing return and pre-attachment history remain
// incomplete; Close never converts cancellation into successful completion.
func (c *Collector) Close() error { c.calls.Gap(); return c.trace.Close() }
