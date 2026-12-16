package expguard

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

// NVMLProvider polls a single GPU in-process via purego [nvidia/nvml] with zero
// subprocesses.
type NVMLProvider struct {
	mu        sync.Mutex
	dev       nvml.Device
	procBuf   []nvml.ProcessInfo
	closeOnce sync.Once
	closeErr  error
}

// NewNVMLProvider initializes NVML and opens gpuIndex for persistent in-process
// telemetry polling.
func NewNVMLProvider(gpuIndex uint32) (*NVMLProvider, error) {
	if err := nvml.Init(); err != nil {
		return nil, fmt.Errorf("nvml init: %w", err)
	}
	dev, err := nvml.NewDeviceByIndex(gpuIndex)
	if err != nil {
		_ = nvml.Shutdown()
		return nil, fmt.Errorf("nvml device %d: %w", gpuIndex, err)
	}
	return &NVMLProvider{
		dev:     dev,
		procBuf: make([]nvml.ProcessInfo, 64),
	}, nil
}

// SampleGPU reads UUID, SM/application/default clocks, power-policy violation
// nanoseconds, throttle event bitmask, and active compute processes in-process.
func (p *NVMLProvider) SampleGPU(ctx context.Context) (GPUSample, error) {
	if err := ctx.Err(); err != nil {
		return GPUSample{}, err
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	uuid, err := p.dev.UUID()
	if err != nil {
		return GPUSample{}, fmt.Errorf("nvml uuid: %w", err)
	}
	uuid = strings.TrimSpace(uuid)
	if uuid == "" {
		return GPUSample{}, errors.New("nvml returned empty gpu uuid")
	}

	smClock, err := p.dev.ClockInfo(nvml.ClockSm)
	if err != nil {
		return GPUSample{}, fmt.Errorf("nvml sm clock: %w", err)
	}

	appClock, err := p.dev.ApplicationsClock(nvml.ClockSm)
	if err != nil && !nvml.IsUnsupported(err) {
		return GPUSample{}, fmt.Errorf("nvml applications clock: %w", err)
	}
	defClock, err := p.dev.DefaultApplicationsClock(nvml.ClockSm)
	if err != nil && !nvml.IsUnsupported(err) {
		return GPUSample{}, fmt.Errorf("nvml default applications clock: %w", err)
	}

	var vt nvml.ViolationTime
	powerStatus := diff.StatusMeasured
	if err := p.dev.ViolationStatus(nvml.PerfPolicyPower, &vt); err != nil {
		if nvml.IsUnsupported(err) {
			powerStatus = diff.StatusUnsupported
		} else {
			return GPUSample{}, fmt.Errorf("nvml power violation status: %w", err)
		}
	}

	reasons, err := p.dev.CurrentClocksEventReasons()
	if err != nil && !nvml.IsUnsupported(err) {
		return GPUSample{}, fmt.Errorf("nvml clock event reasons: %w", err)
	}

	var procs []GPUProcessSample
	for attempt := range 4 {
		n, procErr := p.dev.ComputeRunningProcessesInto(p.procBuf)
		if errors.Is(procErr, nvml.ErrInsufficientSize) && len(p.procBuf) < 4096 && attempt < 3 {
			p.procBuf = make([]nvml.ProcessInfo, len(p.procBuf)*2)
			continue
		}
		if procErr != nil {
			if nvml.IsUnsupported(procErr) {
				break
			}
			return GPUSample{}, fmt.Errorf("nvml compute running processes: %w", procErr)
		}
		procs = make([]GPUProcessSample, 0, n)
		for _, info := range p.procBuf[:n] {
			var usedMiB uint64
			if info.UsedGpuMemory != math.MaxUint64 {
				usedMiB = info.UsedGpuMemory / (1024 * 1024)
			}
			procs = append(procs, GPUProcessSample{
				PID:     int(info.Pid),
				UsedMiB: usedMiB,
			})
		}
		break
	}

	return GPUSample{
		GPUUUID:          uuid,
		SMClockMHz:       smClock,
		AppClockMHz:      appClock,
		DefaultClockMHz:  defClock,
		SwPowerCapNS:     vt.ViolationTime,
		SwPowerCapStatus: powerStatus,
		ThrottleBits:     reasons,
		ComputeProcesses: procs,
		SampledAt:        time.Now(),
	}, nil
}

// Close shuts down the NVML handle opened by [NewNVMLProvider].
func (p *NVMLProvider) Close() error {
	p.closeOnce.Do(func() {
		p.closeErr = nvml.Shutdown()
	})
	return p.closeErr
}

// CLIGPUProvider queries GPU telemetry through an external CLI binary (such as
// nvidia-smi or a custom CSV wrapper) using a timeout >= [DefaultStalenessWindow].
type CLIGPUProvider struct {
	gpuIndex uint32
	bin      string
	timeout  time.Duration
}

// NewCLIGPUProvider constructs a CLI-backed GPU provider with a minimum 1.2s
// command timeout.
func NewCLIGPUProvider(gpuIndex uint32, bin string, timeout time.Duration) *CLIGPUProvider {
	if strings.TrimSpace(bin) == "" {
		bin = "nvidia-smi"
	}
	if timeout < DefaultStalenessWindow {
		timeout = DefaultStalenessWindow
	}
	return &CLIGPUProvider{
		gpuIndex: gpuIndex,
		bin:      bin,
		timeout:  timeout,
	}
}

// SampleGPU queries device clocks and active compute apps via the configured
// CLI binary.
func (p *CLIGPUProvider) SampleGPU(ctx context.Context) (GPUSample, error) {
	qctx, cancel := context.WithTimeout(ctx, p.timeout)
	defer cancel()

	idxArg := strconv.FormatUint(uint64(p.gpuIndex), 10)
	gpuOut, err := exec.CommandContext(
		qctx, p.bin,
		"-i", idxArg,
		"--query-gpu=uuid,clocks.current.sm,clocks.applications.sm,clocks.default_applications.sm,clocks_event_reasons.sw_power_cap",
		"--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		return GPUSample{}, fmt.Errorf("cli gpu query: %w", err)
	}
	appsOut, err := exec.CommandContext(
		qctx, p.bin,
		"-i", idxArg,
		"--query-compute-apps=pid,used_gpu_memory",
		"--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		return GPUSample{}, fmt.Errorf("cli compute-apps query: %w", err)
	}
	sample, err := ParseCLIGPUSample(string(gpuOut), string(appsOut))
	if err != nil {
		return GPUSample{}, err
	}
	sample.SampledAt = time.Now()
	return sample, nil
}

// Close is a no-op for CLI providers.
func (p *CLIGPUProvider) Close() error { return nil }

// ParseCLIGPUSample parses CSV output from nvidia-smi device and compute-app
// queries, rejecting empty UUIDs, malformed clocks, or negative PIDs.
func ParseCLIGPUSample(gpuCSV, appsCSV string) (GPUSample, error) {
	var firstLine string
	for line := range strings.SplitSeq(gpuCSV, "\n") {
		if trimmed := strings.TrimSpace(line); trimmed != "" {
			firstLine = trimmed
			break
		}
	}
	if firstLine == "" {
		return GPUSample{}, errors.New("cli gpu query returned empty output")
	}
	parts := strings.Split(firstLine, ",")
	if len(parts) < 2 {
		return GPUSample{}, fmt.Errorf("cli gpu query malformed row %q", firstLine)
	}
	uuid := strings.TrimSpace(parts[0])
	if uuid == "" {
		return GPUSample{}, errors.New("cli gpu query returned empty uuid")
	}
	smClock, err := parseOptionalUint32(parts[1], true)
	if err != nil {
		return GPUSample{}, fmt.Errorf("cli sm clock: %w", err)
	}
	var appClock, defClock uint32
	if len(parts) > 2 {
		appClock, err = parseOptionalUint32(parts[2], false)
		if err != nil {
			return GPUSample{}, fmt.Errorf("cli app clock: %w", err)
		}
	}
	if len(parts) > 3 {
		defClock, err = parseOptionalUint32(parts[3], false)
		if err != nil {
			return GPUSample{}, fmt.Errorf("cli default clock: %w", err)
		}
	}
	var swPowerNS uint64
	var throttleBits uint64
	powerStatus := diff.StatusUnmeasured
	if len(parts) > 4 {
		v := strings.ToLower(strings.TrimSpace(parts[4]))
		switch v {
		case "active", "true", "1":
			swPowerNS = 1
			throttleBits = 1
			powerStatus = diff.StatusMeasured
		case "not active", "inactive", "false", "0":
			powerStatus = diff.StatusMeasured
		case "[not supported]", "n/a", "":
			powerStatus = diff.StatusUnsupported
		default:
			n, parseErr := strconv.ParseUint(v, 10, 64)
			if parseErr != nil {
				return GPUSample{}, fmt.Errorf("cli sw_power_cap %q: %w", parts[4], parseErr)
			}
			swPowerNS = n
			powerStatus = diff.StatusMeasured
		}
	}

	var procs []GPUProcessSample
	for line := range strings.SplitSeq(appsCSV, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(strings.ToLower(line), "no running") {
			continue
		}
		fields := strings.Split(line, ",")
		if len(fields) < 1 {
			continue
		}
		pid, err := strconv.Atoi(strings.TrimSpace(fields[0]))
		if err != nil || pid <= 0 {
			return GPUSample{}, fmt.Errorf("cli compute app pid %q: invalid pid", fields[0])
		}
		var usedMiB uint64
		if len(fields) > 1 {
			memText := strings.TrimSpace(fields[1])
			if memText != "" && !strings.EqualFold(memText, "n/a") && !strings.EqualFold(memText, "[not supported]") {
				usedMiB, err = strconv.ParseUint(memText, 10, 64)
				if err != nil {
					return GPUSample{}, fmt.Errorf("cli compute app memory %q: %w", fields[1], err)
				}
			}
		}
		procs = append(procs, GPUProcessSample{PID: pid, UsedMiB: usedMiB})
	}

	return GPUSample{
		GPUUUID:          uuid,
		SMClockMHz:       smClock,
		AppClockMHz:      appClock,
		DefaultClockMHz:  defClock,
		SwPowerCapNS:     swPowerNS,
		SwPowerCapStatus: powerStatus,
		ThrottleBits:     throttleBits,
		ComputeProcesses: procs,
	}, nil
}

func parseOptionalUint32(raw string, required bool) (uint32, error) {
	s := strings.TrimSpace(raw)
	if !required && (s == "" || strings.EqualFold(s, "n/a") || strings.EqualFold(s, "[not supported]")) {
		return 0, nil
	}
	v, err := strconv.ParseUint(s, 10, 32)
	if err != nil {
		return 0, err
	}
	return uint32(v), nil
}

// buildOwnedPIDSet returns the set of PIDs that belong to selfPID (plus its
// ancestors), childPID (plus all its descendants), or explicit allowedPIDs.
func buildOwnedPIDSet(procs []HostProcess, selfPID, childPID int, allowedPIDs []int) map[int]bool {
	owned := make(map[int]bool, len(allowedPIDs)+8)
	for _, p := range allowedPIDs {
		if p > 0 {
			owned[p] = true
		}
	}
	ppidOf := make(map[int]int, len(procs))
	for _, p := range procs {
		if p.PID > 0 {
			ppidOf[p.PID] = p.PPID
		}
	}
	// Mark selfPID and its ancestor chain.
	for cur, steps := selfPID, 0; cur > 0 && steps < 64; steps++ {
		owned[cur] = true
		next := ppidOf[cur]
		if next <= 1 || owned[next] {
			if next == 1 {
				// Never mark PID 1 (init) as owned, otherwise every daemon would inherit ownership.
				break
			}
			break
		}
		cur = next
	}
	if childPID > 0 {
		owned[childPID] = true
	}
	// Mark descendants of selfPID or childPID (excluding ancestors above selfPID's root).
	roots := make(map[int]bool, 2+len(allowedPIDs))
	if selfPID > 0 {
		roots[selfPID] = true
	}
	if childPID > 0 {
		roots[childPID] = true
	}
	for _, p := range allowedPIDs {
		if p > 0 {
			roots[p] = true
		}
	}
	for _, proc := range procs {
		for cur, steps := proc.PID, 0; cur > 1 && steps < 64; steps++ {
			if roots[cur] {
				owned[proc.PID] = true
				break
			}
			cur = ppidOf[cur]
		}
	}
	return owned
}

func foreignComputePIDs(compute []GPUProcessSample, owned map[int]bool) []int {
	var foreign []int
	for _, app := range compute {
		if app.PID <= 0 || owned[app.PID] {
			continue
		}
		if !slices.Contains(foreign, app.PID) {
			foreign = append(foreign, app.PID)
		}
	}
	slices.Sort(foreign)
	return foreign
}

func formatAppsPIDMiB(apps []GPUProcessSample) string {
	if len(apps) == 0 {
		return "none"
	}
	var buf bytes.Buffer
	for i, a := range apps {
		if i > 0 {
			buf.WriteByte(',')
		}
		buf.WriteString(strconv.Itoa(a.PID))
		buf.WriteByte(':')
		buf.WriteString(strconv.FormatUint(a.UsedMiB, 10))
	}
	return buf.String()
}
