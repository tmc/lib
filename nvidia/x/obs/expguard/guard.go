package expguard

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

const guardTSVHeader = "unix_ns\tpid\tmem_avail_kib\trss_kib\trss_file_kib\tmaj_flt\tgpu_uuid\tsm_clock_mhz\tapp_clock_mhz\tdefault_clock_mhz\tsw_power_cap_ns\tthrottle_bits\tapps_pid_mib\tsample_age_ms\tnvrtc_path\n"

// GuardConfig configures one guarded child-process execution.
type GuardConfig struct {
	Arm     string
	Command []string
	Env     []string
	Dir     string
	OutDir  string

	FloorGiB        float64
	DisableMemFloor bool
	Admission       *AdmissionConfig

	MaxDuration     time.Duration
	SessionDeadline time.Time

	TickInterval    time.Duration
	GPUPollInterval time.Duration
	StalenessWindow time.Duration

	Host        HostProvider
	GPU         GPUProvider
	SelfPID     int
	AllowedPIDs []int
	Stdout      io.Writer
	Stderr      io.Writer
	Now         func() time.Time
}

// RunSummary captures all telemetry, memory, exit-status, and gate facts from
// one guarded run (or one offline ABBA run record).
type RunSummary struct {
	Arm               string              `json:"arm,omitempty"`
	Command           []string            `json:"command,omitempty"`
	Status            string              `json:"status"`
	GuardExitCode     int                 `json:"guard_exit_code"`
	ChildExitCode     int                 `json:"child_exit_code"`
	KilledByFloor     bool                `json:"killed_by_floor,omitempty"`
	TimedOut          bool                `json:"timed_out,omitempty"`
	ProcessWallMS     float64             `json:"process_wall_ms"`
	GPUUUID           string              `json:"gpu_uuid,omitempty"`
	ConsistentGPUUUID bool                `json:"consistent_gpu_uuid"`
	Tick0Primed       bool                `json:"tick0_primed"`
	TickCount         int                 `json:"tick_count"`
	InteriorGaps      int                 `json:"interior_gaps"`
	ErrorCount        int                 `json:"error_count"`
	ForeignAppCount   int                 `json:"foreign_app_count"`
	ForeignPIDs       []int               `json:"foreign_pids,omitempty"`
	MinMemAvailKiB    uint64              `json:"min_mem_avail_kib,omitempty"`
	FloorKiB          uint64              `json:"floor_kib,omitempty"`
	SwPowerCapStartNS uint64              `json:"sw_power_cap_start_ns"`
	SwPowerCapEndNS   uint64              `json:"sw_power_cap_end_ns"`
	SwPowerCapDeltaNS int64               `json:"sw_power_cap_delta_ns"`
	SwPowerCapStatus  diff.Status         `json:"sw_power_cap_status,omitempty"`
	SMClockMedianMHz  float64             `json:"sm_clock_median_mhz,omitempty"`
	SMClockMinMHz     uint32              `json:"sm_clock_min_mhz,omitempty"`
	SMClockMaxMHz     uint32              `json:"sm_clock_max_mhz,omitempty"`
	PhaseSMClockMHz   map[string]float64  `json:"phase_sm_clock_mhz,omitempty"`
	ThrottleBits      uint64              `json:"throttle_bits,omitempty"`
	LoadedNVRTCPath   string              `json:"loaded_nvrtc_path,omitempty"`
	HoldReasons       []HoldReason        `json:"hold_reasons,omitempty"`
	Ticks             []TickRecord        `json:"ticks,omitempty"`
	Memory            diff.MemoryInput    `json:"memory"`
	Telemetry         diff.TelemetryInput `json:"telemetry"`

	// Optional benchmark metrics and parity bindings for ABBA / Snapshot bridging.
	Metrics       map[string]float64 `json:"metrics,omitempty"`
	Phases        []diff.PhaseInput  `json:"phases,omitempty"`
	Ops           []diff.OpInput     `json:"ops,omitempty"`
	BinarySHA256  string             `json:"binary_sha256,omitempty"`
	PromptSHA256  string             `json:"prompt_sha256,omitempty"`
	CaptureSHA256 string             `json:"capture_sha256,omitempty"`
	ParityReceipt *parity.Receipt    `json:"parity_receipt,omitempty"`
}

type stampedGPUSample struct {
	sample    GPUSample
	sampledAt time.Time
	err       error
}

// RunGuarded executes cfg.Command inside an isolated process group after
// running pre-mkdir admission checks and synchronous tick-0 host+GPU priming.
// It enforces MemAvailable >= FloorGiB on every tick, flags GPU telemetry samples
// older than StalenessWindow (>=1.2s) as interior gaps, and reaps the full
// child process group on floor breach or timeout.
func RunGuarded(ctx context.Context, cfg GuardConfig) (*RunSummary, error) {
	if len(cfg.Command) == 0 || strings.TrimSpace(cfg.Command[0]) == "" {
		return nil, errors.New("expguard: empty command")
	}

	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	host := cfg.Host
	if host == nil {
		host = NewProcHostProvider("")
	}
	selfPID := cfg.SelfPID
	if selfPID <= 0 {
		selfPID = os.Getpid()
	}
	tickInterval := cfg.TickInterval
	if tickInterval <= 0 {
		tickInterval = DefaultTickInterval
	}
	gpuPollInterval := cfg.GPUPollInterval
	if gpuPollInterval <= 0 {
		gpuPollInterval = DefaultGPUPollInterval
	}
	stalenessWindow := cfg.StalenessWindow
	if stalenessWindow < DefaultStalenessWindow {
		stalenessWindow = DefaultStalenessWindow
	}

	var floorKiB uint64
	if !cfg.DisableMemFloor {
		floorGiB := cfg.FloorGiB
		if floorGiB <= 0 {
			floorGiB = DefaultABBAFloorGiB
		}
		floorKiB = uint64(math.Round(floorGiB * kibPerGiB))
	}

	sum := &RunSummary{
		Arm:      cfg.Arm,
		Command:  slices.Clone(cfg.Command),
		FloorKiB: floorKiB,
	}

	// 1. Pre-mkdir admission check.
	if cfg.Admission != nil {
		adm := *cfg.Admission
		if adm.OutDir == "" {
			adm.OutDir = cfg.OutDir
		}
		if adm.Host == nil {
			adm.Host = host
		}
		if adm.GPU == nil {
			adm.GPU = cfg.GPU
		}
		if adm.SelfPID <= 0 {
			adm.SelfPID = selfPID
		}
		if len(adm.AllowedPIDs) == 0 {
			adm.AllowedPIDs = cfg.AllowedPIDs
		}
		if _, err := CheckAdmission(ctx, adm); err != nil {
			sum.Status = "admission_busy"
			sum.GuardExitCode = ExitBusy
			var admErr *AdmissionError
			if errors.As(err, &admErr) && admErr.Hold != "" {
				addHold(&sum.HoldReasons, admErr.Hold)
			}
			return sum, err
		}
	}

	// 2. Remaining-session deadline check before child launch.
	startWall := nowFn()
	effectiveTimeout, expired := computeEffectiveTimeout(startWall, cfg.MaxDuration, cfg.SessionDeadline)
	if expired {
		sum.Status = "timeout"
		sum.TimedOut = true
		sum.GuardExitCode = ExitTimeout
		addHold(&sum.HoldReasons, HoldIncomplete)
		return sum, nil
	}

	// 3. Synchronous tick-0 priming before mkdir and cmd.Start() -> zero MISSING tick-0 rows.
	host0, host0Err := host.SampleHost(0)
	if host0Err != nil {
		sum.Status = "hold"
		sum.GuardExitCode = ExitBlocked
		sum.ErrorCount++
		addHold(&sum.HoldReasons, HoldMemFloor)
		return sum, nil
	}
	if floorKiB > 0 && host0.MemAvailStatus == diff.StatusMeasured && host0.MemAvailKiB < floorKiB {
		sum.Status = "guard_killed"
		sum.KilledByFloor = true
		sum.GuardExitCode = ExitMemFloorKilled
		sum.MinMemAvailKiB = host0.MemAvailKiB
		addHold(&sum.HoldReasons, HoldMemFloor)
		return sum, nil
	}

	var gpuSnap atomic.Pointer[stampedGPUSample]
	if cfg.GPU != nil {
		gs0, gpu0Err := cfg.GPU.SampleGPU(ctx)
		primedAt := nowFn()
		if !gs0.SampledAt.IsZero() && cfg.Now == nil {
			primedAt = gs0.SampledAt
		}
		if gpu0Err != nil {
			sum.Status = "hold"
			sum.GuardExitCode = ExitBlocked
			sum.ErrorCount++
			sum.InteriorGaps++
			addHold(&sum.HoldReasons, HoldTelemetryGap)
			return sum, nil
		}
		gs0.GPUUUID = strings.TrimSpace(gs0.GPUUUID)
		if gs0.GPUUUID == "" {
			sum.Status = "hold"
			sum.GuardExitCode = ExitBlocked
			sum.ErrorCount++
			sum.InteriorGaps++
			addHold(&sum.HoldReasons, HoldGPUUUID)
			addHold(&sum.HoldReasons, HoldTelemetryGap)
			return sum, nil
		}
		procs0, _ := host.ScanProcesses()
		owned0 := buildOwnedPIDSet(procs0, selfPID, 0, cfg.AllowedPIDs)
		if foreign0 := foreignComputePIDs(gs0.ComputeProcesses, owned0); len(foreign0) > 0 {
			sum.Status = "hold"
			sum.GuardExitCode = ExitBlocked
			sum.ForeignAppCount = len(foreign0)
			sum.ForeignPIDs = foreign0
			addHold(&sum.HoldReasons, HoldForeignApp)
			return sum, nil
		}
		sum.GPUUUID = gs0.GPUUUID
		sum.ConsistentGPUUUID = true
		sum.SwPowerCapStatus = gs0.SwPowerCapStatus
		gpuSnap.Store(&stampedGPUSample{sample: gs0, sampledAt: primedAt})
	}

	// 4. Create OutDir only after admission and tick-0 priming succeed.
	var tsvFile, logFile *os.File
	var tsvBuf *bufio.Writer
	if strings.TrimSpace(cfg.OutDir) != "" {
		if err := os.MkdirAll(cfg.OutDir, 0o755); err != nil {
			return nil, fmt.Errorf("mkdir %s: %w", cfg.OutDir, err)
		}
		var err error
		tsvFile, err = os.Create(filepath.Join(cfg.OutDir, "guard.tsv"))
		if err != nil {
			return nil, fmt.Errorf("create guard.tsv: %w", err)
		}
		defer tsvFile.Close()
		tsvBuf = bufio.NewWriter(tsvFile)
		if _, err := tsvBuf.WriteString(guardTSVHeader); err != nil {
			return nil, fmt.Errorf("write guard.tsv header: %w", err)
		}
		logFile, err = os.Create(filepath.Join(cfg.OutDir, "run.log"))
		if err != nil {
			return nil, fmt.Errorf("create run.log: %w", err)
		}
		defer logFile.Close()
	}

	// 5. Launch child in its own process group with isolated environment.
	cmd := exec.Command(cfg.Command[0], cfg.Command[1:]...)
	cmd.Dir = cfg.Dir
	if cfg.Env != nil {
		cmd.Env = slices.Clone(cfg.Env)
	} else {
		cmd.Env = os.Environ()
	}
	setProcessGroup(cmd)

	var outWriters, errWriters []io.Writer
	if logFile != nil {
		outWriters = append(outWriters, logFile)
		errWriters = append(errWriters, logFile)
	}
	if cfg.Stdout != nil {
		outWriters = append(outWriters, cfg.Stdout)
	}
	if cfg.Stderr != nil {
		errWriters = append(errWriters, cfg.Stderr)
	}
	var sinkBuf bytes.Buffer
	if len(outWriters) == 0 {
		cmd.Stdout = &sinkBuf
	} else {
		cmd.Stdout = io.MultiWriter(outWriters...)
	}
	if len(errWriters) == 0 {
		cmd.Stderr = &sinkBuf
	} else {
		cmd.Stderr = io.MultiWriter(errWriters...)
	}

	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start %s: %w", cfg.Command[0], err)
	}
	childPID := cmd.Process.Pid

	var termOnce sync.Once
	terminateGroup := func() {
		termOnce.Do(func() {
			_ = killProcessGroup(childPID)
		})
	}

	waitCh := make(chan error, 1)
	go func() {
		waitCh <- cmd.Wait()
	}()

	// Stop background GPU poller cleanly on exit.
	pollCtx, cancelPoll := context.WithCancel(ctx)
	var pollWG sync.WaitGroup
	if cfg.GPU != nil {
		pollWG.Add(1)
		go func() {
			defer pollWG.Done()
			t := time.NewTicker(gpuPollInterval)
			defer t.Stop()
			for {
				select {
				case <-pollCtx.Done():
					return
				case <-t.C:
					gs, err := cfg.GPU.SampleGPU(pollCtx)
					if pollCtx.Err() != nil {
						return
					}
					ts := nowFn()
					if err == nil && !gs.SampledAt.IsZero() && cfg.Now == nil {
						ts = gs.SampledAt
					}
					gpuSnap.Store(&stampedGPUSample{sample: gs, sampledAt: ts, err: err})
				}
			}
		}()
	}

	// Metrics accumulators across ticks.
	var (
		hasMem, hasRSSFile, hasFlt bool
		minMemKiB                  uint64
		rssFile0, rssFile1         uint64
		flt0, flt1                 int64
		hasPower                   bool
		power0, power1             uint64
		smClocks                   []uint32
	)

	recordTick := func(isTick0 bool) (breachedFloor bool) {
		tickTime := nowFn()
		hs, hsErr := host.SampleHost(childPID)
		if isTick0 && hs.MemAvailStatus != diff.StatusMeasured && host0.MemAvailStatus == diff.StatusMeasured {
			hs.MemAvailStatus = host0.MemAvailStatus
			hs.MemAvailKiB = host0.MemAvailKiB
		}
		if hsErr != nil {
			sum.ErrorCount++
		}
		if hs.MemAvailStatus == diff.StatusMeasured {
			if !hasMem || hs.MemAvailKiB < minMemKiB {
				minMemKiB = hs.MemAvailKiB
				hasMem = true
			}
		}
		if hs.RSSFileStatus == diff.StatusMeasured {
			if !hasRSSFile {
				rssFile0, hasRSSFile = hs.RSSFileKiB, true
			}
			rssFile1 = hs.RSSFileKiB
		}
		if hs.MajFltStatus == diff.StatusMeasured {
			if !hasFlt {
				flt0, hasFlt = hs.MajFlt, true
			}
			flt1 = hs.MajFlt
		}
		if hs.NVRTCPath != "" && sum.LoadedNVRTCPath == "" {
			sum.LoadedNVRTCPath = hs.NVRTCPath
		}

		rec := TickRecord{
			UnixNS:      tickTime.UnixNano(),
			PID:         childPID,
			MemAvailKiB: hs.MemAvailKiB,
			RSSKiB:      hs.RSSKiB,
			RSSFileKiB:  hs.RSSFileKiB,
			MajFlt:      hs.MajFlt,
			AppsPIDMiB:  "none",
			NVRTCPath:   hs.NVRTCPath,
		}

		if cfg.GPU != nil {
			snap := gpuSnap.Load()
			if snap == nil || snap.err != nil {
				sum.ErrorCount++
				sum.InteriorGaps++
				addHold(&sum.HoldReasons, HoldTelemetryGap)
				rec.GPUUUID = "ERROR"
				rec.SampleAgeMS = -1
			} else {
				age := max(tickTime.Sub(snap.sampledAt), 0)
				rec.SampleAgeMS = age.Milliseconds()
				gs := snap.sample
				uuid := strings.TrimSpace(gs.GPUUUID)
				rec.GPUUUID = uuid
				rec.SMClockMHz = gs.SMClockMHz
				rec.AppClockMHz = gs.AppClockMHz
				rec.DefaultClockMHz = gs.DefaultClockMHz
				rec.SwPowerCapNS = gs.SwPowerCapNS
				rec.ThrottleBits = gs.ThrottleBits
				rec.AppsPIDMiB = formatAppsPIDMiB(gs.ComputeProcesses)
				sum.ThrottleBits |= gs.ThrottleBits

				if uuid == "" {
					sum.ErrorCount++
					sum.InteriorGaps++
					addHold(&sum.HoldReasons, HoldGPUUUID)
					addHold(&sum.HoldReasons, HoldTelemetryGap)
				} else if sum.GPUUUID == "" {
					sum.GPUUUID = uuid
					sum.ConsistentGPUUUID = true
				} else if uuid != sum.GPUUUID {
					sum.ConsistentGPUUUID = false
					addHold(&sum.HoldReasons, HoldGPUUUID)
				}

				if age > stalenessWindow {
					sum.InteriorGaps++
					addHold(&sum.HoldReasons, HoldTelemetryGap)
				}

				if gs.SMClockMHz > 0 {
					smClocks = append(smClocks, gs.SMClockMHz)
					if len(smClocks) == 1 || gs.SMClockMHz < sum.SMClockMinMHz {
						sum.SMClockMinMHz = gs.SMClockMHz
					}
					if len(smClocks) == 1 || gs.SMClockMHz > sum.SMClockMaxMHz {
						sum.SMClockMaxMHz = gs.SMClockMHz
					}
				}
				if gs.SwPowerCapStatus != diff.StatusUnsupported {
					if !hasPower {
						power0, hasPower = gs.SwPowerCapNS, true
					}
					power1 = gs.SwPowerCapNS
				}

				if len(gs.ComputeProcesses) > 0 {
					procs, _ := host.ScanProcesses()
					owned := buildOwnedPIDSet(procs, selfPID, childPID, cfg.AllowedPIDs)
					for _, fp := range foreignComputePIDs(gs.ComputeProcesses, owned) {
						sum.ForeignAppCount++
						if !slices.Contains(sum.ForeignPIDs, fp) {
							sum.ForeignPIDs = append(sum.ForeignPIDs, fp)
						}
						addHold(&sum.HoldReasons, HoldForeignApp)
					}
					slices.Sort(sum.ForeignPIDs)
				}
			}
		}

		if isTick0 {
			sum.Tick0Primed = cfg.GPU == nil || (rec.GPUUUID != "" && rec.GPUUUID != "ERROR")
		}
		sum.Ticks = append(sum.Ticks, rec)
		sum.TickCount = len(sum.Ticks)
		if tsvBuf != nil {
			_, _ = fmt.Fprintf(tsvBuf, "%d\t%d\t%d\t%d\t%d\t%d\t%s\t%d\t%d\t%d\t%d\t%d\t%s\t%d\t%s\n",
				rec.UnixNS, rec.PID, rec.MemAvailKiB, rec.RSSKiB, rec.RSSFileKiB, rec.MajFlt,
				rec.GPUUUID, rec.SMClockMHz, rec.AppClockMHz, rec.DefaultClockMHz,
				rec.SwPowerCapNS, rec.ThrottleBits, rec.AppsPIDMiB, rec.SampleAgeMS, rec.NVRTCPath)
		}

		if floorKiB > 0 && hs.MemAvailStatus == diff.StatusMeasured && hs.MemAvailKiB < floorKiB {
			addHold(&sum.HoldReasons, HoldMemFloor)
			return true
		}
		return false
	}

	// Record synchronous tick-0 immediately after child launch.
	floorBreached := recordTick(true)
	if floorBreached {
		sum.KilledByFloor = true
		terminateGroup()
	}

	var timeoutCh <-chan time.Time
	var timeoutTimer *time.Timer
	if effectiveTimeout > 0 {
		timeoutTimer = time.NewTimer(effectiveTimeout)
		defer timeoutTimer.Stop()
		timeoutCh = timeoutTimer.C
	}

	ticker := time.NewTicker(tickInterval)
	defer ticker.Stop()

	var waitErr error
	childDone := false
	for !childDone {
		select {
		case waitErr = <-waitCh:
			childDone = true
		case <-timeoutCh:
			sum.TimedOut = true
			addHold(&sum.HoldReasons, HoldIncomplete)
			terminateGroup()
			waitErr = <-waitCh
			childDone = true
		case <-ctx.Done():
			sum.TimedOut = true
			addHold(&sum.HoldReasons, HoldIncomplete)
			terminateGroup()
			waitErr = <-waitCh
			childDone = true
		case <-ticker.C:
			if recordTick(false) {
				sum.KilledByFloor = true
				terminateGroup()
				waitErr = <-waitCh
				childDone = true
			}
		}
	}

	// Ensure no surviving grandchildren remain in the child's process group.
	terminateGroup()
	cancelPoll()
	pollWG.Wait()

	endWall := nowFn()
	sum.ProcessWallMS = max(float64(endWall.Sub(startWall).Nanoseconds())/1e6, 0)
	sum.ChildExitCode = exitStatusFromWait(waitErr)

	if hasMem {
		sum.MinMemAvailKiB = minMemKiB
	}
	if hasPower {
		sum.SwPowerCapStartNS = power0
		sum.SwPowerCapEndNS = power1
		if power1 >= power0 {
			sum.SwPowerCapDeltaNS = int64(power1 - power0)
		} else {
			sum.SwPowerCapDeltaNS = -int64(power0 - power1)
		}
		if sum.SwPowerCapDeltaNS != 0 {
			addHold(&sum.HoldReasons, HoldPowerCap)
		}
	}
	if len(smClocks) > 0 {
		vals := make([]float64, len(smClocks))
		for i, v := range smClocks {
			vals[i] = float64(v)
		}
		slices.Sort(vals)
		sum.SMClockMedianMHz = medianSorted(vals)
	}

	sum.Memory = buildDiffMemoryInput(host0, hasMem, minMemKiB, hasRSSFile, rssFile0, rssFile1, hasFlt, flt0, flt1)
	sum.Telemetry = buildDiffTelemetryInput(cfg.GPU != nil, sum)

	switch {
	case sum.KilledByFloor:
		sum.Status = "guard_killed"
		sum.GuardExitCode = ExitMemFloorKilled
	case sum.TimedOut:
		sum.Status = "timeout"
		sum.GuardExitCode = ExitTimeout
	case sum.ChildExitCode != 0:
		sum.Status = "child_failed"
		addHold(&sum.HoldReasons, HoldIncomplete)
		sum.GuardExitCode = sum.ChildExitCode
	case len(sum.HoldReasons) > 0:
		sum.Status = "hold"
		sum.GuardExitCode = ExitBlocked
	default:
		sum.Status = "ok"
		sum.GuardExitCode = ExitOK
	}

	if tsvBuf != nil {
		_ = tsvBuf.Flush()
	}
	if tsvFile != nil {
		_ = tsvFile.Sync()
	}
	if logFile != nil {
		_ = logFile.Sync()
	}
	if strings.TrimSpace(cfg.OutDir) != "" {
		if data, err := json.MarshalIndent(sum, "", "  "); err == nil {
			_ = os.WriteFile(filepath.Join(cfg.OutDir, "run-summary.json"), append(data, '\n'), 0o644)
		}
	}
	return sum, nil
}

func computeEffectiveTimeout(now time.Time, maxDur time.Duration, sessionDeadline time.Time) (time.Duration, bool) {
	var have bool
	var eff time.Duration
	if maxDur > 0 {
		eff, have = maxDur, true
	}
	if !sessionDeadline.IsZero() {
		rem := sessionDeadline.Sub(now)
		if rem <= 0 {
			return 0, true
		}
		if !have || rem < eff {
			eff, have = rem, true
		}
	}
	return eff, false
}

func exitStatusFromWait(err error) int {
	if err == nil {
		return 0
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		if code := exitErr.ExitCode(); code >= 0 {
			return code
		}
		return ExitMemFloorKilled
	}
	return ExitError
}

func buildDiffMemoryInput(host0 HostSample, hasMem bool, minMemKiB uint64, hasRSS bool, rss0, rss1 uint64, hasFlt bool, flt0, flt1 int64) diff.MemoryInput {
	if host0.MemAvailStatus == diff.StatusUnsupported {
		return diff.MemoryInput{
			MinMemAvailStatus: diff.StatusUnsupported,
			RssFileStatus:     diff.StatusUnsupported,
			MajFltStatus:      diff.StatusUnsupported,
			TopAllocsStatus:   diff.StatusUnmeasured,
			HowToMeasure:      "run on Linux with /proc/meminfo and /proc/<pid>/{status,stat}",
		}
	}
	out := diff.MemoryInput{
		MinMemAvailStatus: diff.StatusUnmeasured,
		RssFileStatus:     diff.StatusUnmeasured,
		MajFltStatus:      diff.StatusUnmeasured,
		TopAllocsStatus:   diff.StatusUnmeasured,
	}
	if hasMem {
		out.MinMemAvailStatus = diff.StatusMeasured
		out.MinMemAvailGiB = float64(minMemKiB) / kibPerGiB
	}
	if hasRSS {
		out.RssFileStatus = diff.StatusMeasured
		out.RssFileDeltaGiB = (float64(rss1) - float64(rss0)) / kibPerGiB
	}
	if hasFlt {
		out.MajFltStatus = diff.StatusMeasured
		out.MajFlt = flt1 - flt0
	}
	if !hasMem || !hasRSS || !hasFlt {
		out.HowToMeasure = "ensure /proc/meminfo and /proc/<pid>/{status,stat} are readable"
	}
	return out
}

func buildDiffTelemetryInput(hasGPU bool, sum *RunSummary) diff.TelemetryInput {
	if !hasGPU {
		return diff.TelemetryInput{
			Status:       diff.StatusUnmeasured,
			HowToMeasure: "configure expguard GPUProvider (pure-Go NVMLProvider)",
		}
	}
	var smPtr *float64
	if sum.SMClockMedianMHz > 0 {
		v := sum.SMClockMedianMHz
		smPtr = &v
	}
	return diff.TelemetryInput{
		Status:            diff.StatusMeasured,
		InteriorGaps:      sum.InteriorGaps,
		SwPowerCapDeltaNS: sum.SwPowerCapDeltaNS,
		SMClockMHz:        smPtr,
		ClockTolerancePct: DefaultMaxClockDriftFrac * 100.0,
		CotenantDetected:  sum.ForeignAppCount > 0,
	}
}
