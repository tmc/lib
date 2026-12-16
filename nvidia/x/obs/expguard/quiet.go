package expguard

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

// DefaultResidentBlocklist names resident inference or conversion jobs whose
// presence blocks experiment admission.
var DefaultResidentBlocklist = []string{
	"sglang",
	"inkling",
	"vllm.entrypoints",
	"dsv41convert",
}

// AdmissionError reports a pre-launch admission or quiet-gate failure before
// any output directory is created.
type AdmissionError struct {
	Code   int
	Hold   HoldReason
	Reason string
}

func (e *AdmissionError) Error() string {
	if e == nil {
		return ""
	}
	if e.Hold != "" {
		return fmt.Sprintf("admission refused (%s): %s", e.Hold, e.Reason)
	}
	return fmt.Sprintf("admission refused: %s", e.Reason)
}

// ExitCode returns the process exit status for e (default [ExitBusy] = 42).
func (e *AdmissionError) ExitCode() int {
	if e == nil || e.Code == 0 {
		return ExitBusy
	}
	return e.Code
}

// AdmissionConfig controls pre-mkdir lock, disk, memory, file-integrity, and
// quiet-host contention checks.
type AdmissionConfig struct {
	OutDir             string
	RequireFreshOutDir bool
	RequireGPULock     bool
	MinAvailGiB        float64
	MinFreeDiskBytes   uint64

	ModelPath            string
	MinModelBytes        int64
	PrefixPath           string
	ExpectedPrefixSHA256 string
	ExpectedFileSHA256   map[string]string

	ResidentBlocklist []string
	DisableBlocklist  bool
	WaitDuration      time.Duration
	PollInterval      time.Duration

	SelfPID     int
	AllowedPIDs []int
	Host        HostProvider
	GPU         GPUProvider
	Getenv      func(string) string
}

// AdmissionReport records the measured pre-launch admission state.
type AdmissionReport struct {
	Admitted         bool     `json:"admitted"`
	GPULockHeld      bool     `json:"gpu_lock_held"`
	MemAvailStatus   string   `json:"mem_avail_status"`
	MemAvailGiB      float64  `json:"mem_avail_gib,omitempty"`
	FreeDiskBytes    uint64   `json:"free_disk_bytes,omitempty"`
	GPUUUID          string   `json:"gpu_uuid,omitempty"`
	BlockedProcesses []string `json:"blocked_processes,omitempty"`
	ForeignGPUPIDs   []int    `json:"foreign_gpu_pids,omitempty"`
	Polls            int      `json:"polls"`
	Reason           string   `json:"reason,omitempty"`
}

// CheckAdmission validates lock discipline, artifact hashes, free disk space,
// host MemAvailable, resident process blocklists, and GPU compute contention
// without creating cfg.OutDir. Transient memory or contention failures are
// polled cleanly up to cfg.WaitDuration without killing resident jobs.
func CheckAdmission(ctx context.Context, cfg AdmissionConfig) (*AdmissionReport, error) {
	getenv := cfg.Getenv
	if getenv == nil {
		getenv = os.Getenv
	}
	host := cfg.Host
	if host == nil {
		host = NewProcHostProvider("")
	}
	selfPID := cfg.SelfPID
	if selfPID <= 0 {
		selfPID = os.Getpid()
	}
	blocklist := cfg.ResidentBlocklist
	if blocklist == nil && !cfg.DisableBlocklist {
		blocklist = DefaultResidentBlocklist
	}
	pollInterval := cfg.PollInterval
	if pollInterval <= 0 {
		pollInterval = DefaultTickInterval
	}

	rep := &AdmissionReport{
		GPULockHeld: getenv("GPU_LOCK_HELD") == "1",
	}

	if cfg.RequireGPULock && !rep.GPULockHeld {
		rep.Reason = "GPU_LOCK_HELD=1 is required"
		return rep, &AdmissionError{Code: ExitBusy, Hold: HoldForeignApp, Reason: rep.Reason}
	}
	if cfg.RequireFreshOutDir && strings.TrimSpace(cfg.OutDir) != "" {
		if _, err := os.Stat(cfg.OutDir); err == nil {
			rep.Reason = fmt.Sprintf("output directory %s already exists", cfg.OutDir)
			return rep, &AdmissionError{Code: ExitBusy, Hold: HoldIncomplete, Reason: rep.Reason}
		}
	}
	if err := checkAdmissionFiles(cfg); err != nil {
		rep.Reason = err.Error()
		return rep, &AdmissionError{Code: ExitBusy, Hold: HoldIncomplete, Reason: rep.Reason}
	}
	if cfg.MinFreeDiskBytes > 0 {
		freeBytes, err := host.FreeDiskBytes(cfg.OutDir)
		if err != nil {
			rep.Reason = fmt.Sprintf("check free disk space: %v", err)
			return rep, &AdmissionError{Code: ExitBusy, Hold: HoldIncomplete, Reason: rep.Reason}
		}
		rep.FreeDiskBytes = freeBytes
		if freeBytes < cfg.MinFreeDiskBytes {
			rep.Reason = fmt.Sprintf("free disk %d bytes < required %d bytes", freeBytes, cfg.MinFreeDiskBytes)
			return rep, &AdmissionError{Code: ExitBusy, Hold: HoldIncomplete, Reason: rep.Reason}
		}
	}

	var deadline time.Time
	if cfg.WaitDuration > 0 {
		deadline = time.Now().Add(cfg.WaitDuration)
	}

	for {
		rep.Polls++
		rep.BlockedProcesses = nil
		rep.ForeignGPUPIDs = nil
		rep.Reason = ""

		hold, reason, retryable := pollAdmissionOnce(ctx, cfg, host, selfPID, blocklist, rep)
		if reason == "" {
			rep.Admitted = true
			return rep, nil
		}
		rep.Reason = reason
		if !retryable || cfg.WaitDuration <= 0 || !time.Now().Before(deadline) {
			return rep, &AdmissionError{Code: ExitBusy, Hold: hold, Reason: reason}
		}
		wait := min(pollInterval, time.Until(deadline))
		timer := time.NewTimer(max(wait, time.Millisecond))
		select {
		case <-ctx.Done():
			timer.Stop()
			rep.Reason = fmt.Sprintf("context cancelled while waiting for quiet host: %s", reason)
			return rep, &AdmissionError{Code: ExitBusy, Hold: hold, Reason: rep.Reason}
		case <-timer.C:
		}
	}
}

func checkAdmissionFiles(cfg AdmissionConfig) error {
	if cfg.ModelPath != "" {
		fi, err := os.Stat(cfg.ModelPath)
		if err != nil {
			return fmt.Errorf("stat model %s: %w", cfg.ModelPath, err)
		}
		if !fi.Mode().IsRegular() {
			return fmt.Errorf("model %s is not a regular file", cfg.ModelPath)
		}
		if cfg.MinModelBytes > 0 && fi.Size() < cfg.MinModelBytes {
			return fmt.Errorf("model %s size %d < required %d bytes", cfg.ModelPath, fi.Size(), cfg.MinModelBytes)
		}
	}
	if cfg.PrefixPath != "" {
		fi, err := os.Stat(cfg.PrefixPath)
		if err != nil {
			return fmt.Errorf("stat prefix %s: %w", cfg.PrefixPath, err)
		}
		if !fi.Mode().IsRegular() || fi.Size() == 0 {
			return fmt.Errorf("prefix %s must be a non-empty regular file", cfg.PrefixPath)
		}
		if want := strings.TrimSpace(cfg.ExpectedPrefixSHA256); want != "" {
			got, err := parity.SHA256File(cfg.PrefixPath)
			if err != nil {
				return fmt.Errorf("hash prefix %s: %w", cfg.PrefixPath, err)
			}
			if got != want {
				return fmt.Errorf("prefix %s sha256=%s != expected %s", cfg.PrefixPath, got, want)
			}
		}
	}
	if len(cfg.ExpectedFileSHA256) > 0 {
		paths := make([]string, 0, len(cfg.ExpectedFileSHA256))
		for p := range cfg.ExpectedFileSHA256 {
			paths = append(paths, p)
		}
		slices.Sort(paths)
		for _, p := range paths {
			want := strings.TrimSpace(cfg.ExpectedFileSHA256[p])
			got, err := parity.SHA256File(p)
			if err != nil {
				return fmt.Errorf("hash manifest file %s: %w", p, err)
			}
			if got != want {
				return fmt.Errorf("manifest file %s sha256=%s != expected %s", p, got, want)
			}
		}
	}
	return nil
}

func pollAdmissionOnce(ctx context.Context, cfg AdmissionConfig, host HostProvider, selfPID int, blocklist []string, rep *AdmissionReport) (HoldReason, string, bool) {
	hs, err := host.SampleHost(0)
	if err != nil {
		return HoldMemFloor, fmt.Sprintf("sample host memory: %v", err), false
	}
	rep.MemAvailStatus = string(hs.MemAvailStatus)
	if hs.MemAvailStatus == diff.StatusMeasured {
		rep.MemAvailGiB = float64(hs.MemAvailKiB) / kibPerGiB
	}
	if cfg.MinAvailGiB > 0 {
		if hs.MemAvailStatus != diff.StatusMeasured {
			return HoldMemFloor, fmt.Sprintf("MemAvailable is %s (required >= %.2f GiB)", hs.MemAvailStatus, cfg.MinAvailGiB), false
		}
		if rep.MemAvailGiB < cfg.MinAvailGiB {
			return HoldMemFloor, fmt.Sprintf("MemAvailable %.2f GiB < required %.2f GiB", rep.MemAvailGiB, cfg.MinAvailGiB), true
		}
	}

	procs, err := host.ScanProcesses()
	if err != nil {
		return HoldForeignApp, fmt.Sprintf("scan host processes: %v", err), false
	}
	owned := buildOwnedPIDSet(procs, selfPID, 0, cfg.AllowedPIDs)

	if len(blocklist) > 0 {
		for _, proc := range procs {
			if owned[proc.PID] || proc.Cmdline == "" {
				continue
			}
			for _, pat := range blocklist {
				if pat != "" && strings.Contains(proc.Cmdline, pat) {
					rep.BlockedProcesses = append(rep.BlockedProcesses, fmt.Sprintf("pid=%d match=%s cmd=%s", proc.PID, pat, proc.Cmdline))
					break
				}
			}
		}
		if len(rep.BlockedProcesses) > 0 {
			return HoldForeignApp, fmt.Sprintf("resident blocked process active: %s", strings.Join(rep.BlockedProcesses, "; ")), true
		}
	}

	if cfg.GPU != nil {
		gs, err := cfg.GPU.SampleGPU(ctx)
		if err != nil {
			return HoldTelemetryGap, fmt.Sprintf("sample gpu: %v", err), false
		}
		if strings.TrimSpace(gs.GPUUUID) == "" {
			return HoldGPUUUID, "gpu sample returned empty uuid", false
		}
		rep.GPUUUID = gs.GPUUUID
		foreign := foreignComputePIDs(gs.ComputeProcesses, owned)
		if len(foreign) > 0 {
			rep.ForeignGPUPIDs = foreign
			return HoldForeignApp, fmt.Sprintf("foreign gpu compute processes active: %v", foreign), true
		}
	}

	return "", "", false
}
