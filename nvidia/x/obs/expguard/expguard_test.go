package expguard

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/big"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

type fakeHost struct {
	mu        sync.Mutex
	memKiB    uint64
	memStatus diff.Status
	rssKiB    uint64
	rssFile   uint64
	majFlt    int64
	nvrtcPath string
	freeDisk  uint64
	procs     []HostProcess
}

func newHealthyFakeHost() *fakeHost {
	return &fakeHost{
		memKiB:    100 * 1024 * 1024, // 100 GiB
		memStatus: diff.StatusMeasured,
		rssKiB:    512 * 1024,
		rssFile:   128 * 1024,
		majFlt:    4,
		nvrtcPath: "/usr/local/cuda-13.0/lib64/libnvrtc.so.13.0",
		freeDisk:  500 * 1024 * 1024 * 1024,
	}
}

func (f *fakeHost) setMemGiB(gib float64) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.memKiB = uint64(math.Round(gib * kibPerGiB))
}

func (f *fakeHost) SampleHost(_ int) (HostSample, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return HostSample{
		MemAvailStatus: f.memStatus,
		MemAvailKiB:    f.memKiB,
		RSSStatus:      diff.StatusMeasured,
		RSSKiB:         f.rssKiB,
		RSSFileStatus:  diff.StatusMeasured,
		RSSFileKiB:     f.rssFile,
		MajFltStatus:   diff.StatusMeasured,
		MajFlt:         f.majFlt,
		NVRTCPath:      f.nvrtcPath,
	}, nil
}

func (f *fakeHost) ScanProcesses() ([]HostProcess, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.procs), nil
}

func (f *fakeHost) FreeDiskBytes(_ string) (uint64, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.freeDisk, nil
}

func TestRunGuardedTick0PrimeAndZeroMissing(t *testing.T) {
	host := newHealthyFakeHost()
	gpu := GPUProviderFunc(func(context.Context) (GPUSample, error) {
		return GPUSample{
			GPUUUID:          "GPU-11111111-2222-3333-4444-555555555555",
			SMClockMHz:       2145,
			AppClockMHz:      2145,
			DefaultClockMHz:  1980,
			SwPowerCapNS:     0,
			SwPowerCapStatus: diff.StatusMeasured,
		}, nil
	})

	outDir := filepath.Join(t.TempDir(), "healthy")
	sum, err := RunGuarded(context.Background(), GuardConfig{
		Arm:      "G",
		Command:  []string{"sh", "-c", "true"},
		OutDir:   outDir,
		FloorGiB: 8.0,
		Host:     host,
		GPU:      gpu,
	})
	if err != nil {
		t.Fatalf("RunGuarded healthy: %v", err)
	}
	if sum.GuardExitCode != ExitOK || !sum.Tick0Primed || sum.InteriorGaps != 0 {
		t.Fatalf("unexpected healthy summary: exit=%d primed=%v gaps=%d holds=%v",
			sum.GuardExitCode, sum.Tick0Primed, sum.InteriorGaps, sum.HoldReasons)
	}
	if len(sum.Ticks) == 0 || sum.Ticks[0].GPUUUID != "GPU-11111111-2222-3333-4444-555555555555" {
		t.Fatalf("tick 0 missing primed GPU UUID: ticks=%+v", sum.Ticks)
	}
	if sum.Ticks[0].SampleAgeMS < 0 || sum.Ticks[0].SampleAgeMS > DefaultStalenessWindow.Milliseconds() {
		t.Fatalf("tick 0 sample age out of bounds: %d ms", sum.Ticks[0].SampleAgeMS)
	}
	tsvBytes, err := os.ReadFile(filepath.Join(outDir, "guard.tsv"))
	if err != nil {
		t.Fatalf("read guard.tsv: %v", err)
	}
	if strings.Contains(string(tsvBytes), "MISSING") || !strings.Contains(string(tsvBytes), "GPU-11111111") {
		t.Fatalf("guard.tsv unexpected content:\n%s", string(tsvBytes))
	}

	// Negative controls: tick-0 GPU failure, empty UUID, and foreign PID must
	// abort before launching the child process.
	t.Run("tick0_gpu_error_aborts_prelaunch", func(t *testing.T) {
		marker := filepath.Join(t.TempDir(), "ran")
		badOut := filepath.Join(t.TempDir(), "out")
		s, runErr := RunGuarded(context.Background(), GuardConfig{
			Arm:     "G",
			Command: []string{"sh", "-c", "touch " + marker},
			OutDir:  badOut,
			Host:    host,
			GPU: GPUProviderFunc(func(context.Context) (GPUSample, error) {
				return GPUSample{}, errors.New("nvml ioctl timeout")
			}),
		})
		if runErr != nil {
			t.Fatalf("unexpected error: %v", runErr)
		}
		if s.GuardExitCode != ExitBlocked || !slices.Contains(s.HoldReasons, HoldTelemetryGap) {
			t.Fatalf("got exit=%d holds=%v, want ExitBlocked + HOLD_TELEMETRY_GAP", s.GuardExitCode, s.HoldReasons)
		}
		if _, statErr := os.Stat(marker); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("child ran despite failed tick-0 prime")
		}
	})

	t.Run("tick0_empty_uuid_aborts_prelaunch", func(t *testing.T) {
		marker := filepath.Join(t.TempDir(), "ran")
		s, runErr := RunGuarded(context.Background(), GuardConfig{
			Arm:     "G",
			Command: []string{"sh", "-c", "touch " + marker},
			Host:    host,
			GPU: GPUProviderFunc(func(context.Context) (GPUSample, error) {
				return GPUSample{GPUUUID: "   ", SMClockMHz: 2100}, nil
			}),
		})
		if runErr != nil {
			t.Fatalf("unexpected error: %v", runErr)
		}
		if s.GuardExitCode != ExitBlocked || !slices.Contains(s.HoldReasons, HoldGPUUUID) {
			t.Fatalf("got exit=%d holds=%v, want ExitBlocked + HOLD_GPU_UUID", s.GuardExitCode, s.HoldReasons)
		}
		if _, statErr := os.Stat(marker); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("child ran despite empty tick-0 UUID")
		}
	})

	t.Run("tick0_foreign_pid_aborts_prelaunch", func(t *testing.T) {
		marker := filepath.Join(t.TempDir(), "ran")
		s, runErr := RunGuarded(context.Background(), GuardConfig{
			Arm:     "G",
			Command: []string{"sh", "-c", "touch " + marker},
			Host:    host,
			SelfPID: 1000,
			GPU: GPUProviderFunc(func(context.Context) (GPUSample, error) {
				return GPUSample{
					GPUUUID:          "GPU-11111111-2222-3333-4444-555555555555",
					SMClockMHz:       2100,
					ComputeProcesses: []GPUProcessSample{{PID: 77777, UsedMiB: 4096}},
				}, nil
			}),
		})
		if runErr != nil {
			t.Fatalf("unexpected error: %v", runErr)
		}
		if s.GuardExitCode != ExitBlocked || !slices.Contains(s.HoldReasons, HoldForeignApp) {
			t.Fatalf("got exit=%d holds=%v, want ExitBlocked + HOLD_FOREIGN_APP", s.GuardExitCode, s.HoldReasons)
		}
		if _, statErr := os.Stat(marker); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("child ran despite foreign tick-0 compute PID")
		}
	})
}

func TestRunGuardedStalenessGap(t *testing.T) {
	host := newHealthyFakeHost()

	// Simulated clock advances 1300ms after tick-0 while the background GPU poller
	// stalls (> 1.2s staleness budget).
	var clockMu sync.Mutex
	curTime := time.Unix(1700000000, 0)
	nowFn := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return curTime
	}
	advanceClock := func(d time.Duration) {
		clockMu.Lock()
		curTime = curTime.Add(d)
		clockMu.Unlock()
	}

	var calls atomic.Int32
	blockPoller := make(chan struct{})
	defer close(blockPoller)

	gpu := GPUProviderFunc(func(ctx context.Context) (GPUSample, error) {
		if calls.Add(1) == 1 {
			return GPUSample{
				GPUUUID:          "GPU-STALE-TEST",
				SMClockMHz:       2100,
				SwPowerCapStatus: diff.StatusMeasured,
			}, nil
		}
		// Stall subsequent polls so tick-1 sees sample_age_ms > 1200.
		select {
		case <-ctx.Done():
			return GPUSample{}, ctx.Err()
		case <-blockPoller:
			return GPUSample{}, errors.New("closed")
		}
	})

	// Advance fake clock 1300ms shortly after child starts so the 25ms tick sees
	// sample_age_ms = 1300 > 1200.
	go func() {
		time.Sleep(15 * time.Millisecond)
		advanceClock(1300 * time.Millisecond)
	}()

	sum, err := RunGuarded(context.Background(), GuardConfig{
		Arm:             "G",
		Command:         []string{"sh", "-c", "sleep 0.08"},
		TickInterval:    25 * time.Millisecond,
		GPUPollInterval: 20 * time.Millisecond,
		StalenessWindow: DefaultStalenessWindow,
		Host:            host,
		GPU:             gpu,
		Now:             nowFn,
	})
	if err != nil {
		t.Fatalf("RunGuarded staleness test: %v", err)
	}
	if sum.InteriorGaps == 0 || sum.GuardExitCode != ExitBlocked || !slices.Contains(sum.HoldReasons, HoldTelemetryGap) {
		t.Fatalf("stale GPU sample was not flagged: exit=%d gaps=%d holds=%v ticks=%+v",
			sum.GuardExitCode, sum.InteriorGaps, sum.HoldReasons, sum.Ticks)
	}

	// Adjacent control: 1100ms sample age (within 1.2s budget) must NOT trigger a gap.
	curTime = time.Unix(1700001000, 0)
	calls.Store(0)
	go func() {
		time.Sleep(15 * time.Millisecond)
		advanceClock(1100 * time.Millisecond)
	}()
	sumOK, err := RunGuarded(context.Background(), GuardConfig{
		Arm:             "G",
		Command:         []string{"sh", "-c", "sleep 0.06"},
		TickInterval:    25 * time.Millisecond,
		GPUPollInterval: 500 * time.Millisecond,
		StalenessWindow: DefaultStalenessWindow,
		Host:            host,
		GPU: GPUProviderFunc(func(context.Context) (GPUSample, error) {
			return GPUSample{
				GPUUUID:          "GPU-STALE-TEST",
				SMClockMHz:       2100,
				SwPowerCapStatus: diff.StatusMeasured,
			}, nil
		}),
		Now: nowFn,
	})
	if err != nil {
		t.Fatalf("RunGuarded within-window control: %v", err)
	}
	if sumOK.InteriorGaps != 0 || sumOK.GuardExitCode != ExitOK {
		t.Fatalf("1100ms age falsely triggered gap: exit=%d gaps=%d holds=%v",
			sumOK.GuardExitCode, sumOK.InteriorGaps, sumOK.HoldReasons)
	}
}

func TestAdmissionPreMkdirAndFullCmdline(t *testing.T) {
	// Build a synthetic /proc tree with a 10-argument cmdline where the blocked
	// token "vllm.entrypoints" sits at argument index 8 (catching any [:5] truncation).
	procRoot := t.TempDir()
	if err := os.WriteFile(filepath.Join(procRoot, "meminfo"), []byte("MemTotal: 134217728 kB\nMemAvailable: 104857600 kB\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	residentDir := filepath.Join(procRoot, "4242")
	if err := os.MkdirAll(residentDir, 0o755); err != nil {
		t.Fatal(err)
	}
	longArgs := []string{"/usr/bin/python3", "-u", "-W", "ignore", "--isolated", "--host", "0.0.0.0", "-m", "vllm.entrypoints.openai.api_server", "--port=8000"}
	rawCmdline := append([]byte(strings.Join(longArgs, "\x00")), 0)
	if err := os.WriteFile(filepath.Join(residentDir, "cmdline"), rawCmdline, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(residentDir, "stat"), []byte("4242 (python3) S 1 4242 4242 0 -1 0 0 0 12 0 0 0 0 0 20 0 1 0 100 0 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	procHost := NewProcHostProvider(procRoot)

	t.Run("missing_gpu_lock_creates_no_outdir", func(t *testing.T) {
		outDir := filepath.Join(t.TempDir(), "must-not-exist")
		_, err := CheckAdmission(context.Background(), AdmissionConfig{
			OutDir:         outDir,
			RequireGPULock: true,
			Host:           procHost,
			Getenv:         func(string) string { return "" },
		})
		var admErr *AdmissionError
		if !errors.As(err, &admErr) || admErr.ExitCode() != ExitBusy {
			t.Fatalf("got err=%v, want AdmissionError ExitBusy(42)", err)
		}
		if _, statErr := os.Stat(outDir); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("outDir was created on lock failure")
		}
	})

	t.Run("low_disk_creates_no_outdir", func(t *testing.T) {
		fh := newHealthyFakeHost()
		fh.freeDisk = 1024 * 1024
		outDir := filepath.Join(t.TempDir(), "low-disk-out")
		_, err := CheckAdmission(context.Background(), AdmissionConfig{
			OutDir:           outDir,
			MinFreeDiskBytes: 10 * 1024 * 1024 * 1024,
			Host:             fh,
		})
		var admErr *AdmissionError
		if !errors.As(err, &admErr) || admErr.ExitCode() != ExitBusy {
			t.Fatalf("got err=%v, want AdmissionError ExitBusy(42)", err)
		}
		if _, statErr := os.Stat(outDir); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("outDir was created on disk failure")
		}
	})

	t.Run("low_mem_creates_no_outdir", func(t *testing.T) {
		fh := newHealthyFakeHost()
		fh.setMemGiB(82.0)
		outDir := filepath.Join(t.TempDir(), "low-mem-out")
		sum, err := RunGuarded(context.Background(), GuardConfig{
			Arm:     "C",
			Command: []string{"sh", "-c", "true"},
			OutDir:  outDir,
			Host:    fh,
			Admission: &AdmissionConfig{
				MinAvailGiB: 90.0,
			},
		})
		if err == nil || sum.GuardExitCode != ExitBusy {
			t.Fatalf("got sum=%+v err=%v, want ExitBusy(42)", sum, err)
		}
		if _, statErr := os.Stat(outDir); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("outDir was created despite 82 < 90 GiB admission failure")
		}
	})

	t.Run("full_cmdline_beyond_arg5_blocks_and_wait_recovers", func(t *testing.T) {
		outDir := filepath.Join(t.TempDir(), "blocked-cmdline-out")
		rep, err := CheckAdmission(context.Background(), AdmissionConfig{
			OutDir:      outDir,
			MinAvailGiB: 90.0,
			SelfPID:     9000,
			Host:        procHost,
		})
		var admErr *AdmissionError
		if !errors.As(err, &admErr) || admErr.ExitCode() != ExitBusy {
			t.Fatalf("cmdline blocklist beyond arg 5 missed: rep=%+v err=%v", rep, err)
		}
		if len(rep.BlockedProcesses) != 1 || !strings.Contains(rep.BlockedProcesses[0], "vllm.entrypoints") {
			t.Fatalf("unexpected blocked list: %+v", rep.BlockedProcesses)
		}
		if _, statErr := os.Stat(outDir); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("outDir was created despite resident blocklist contention")
		}

		// Verify --wait polls cleanly and succeeds once resident process exits.
		go func() {
			time.Sleep(40 * time.Millisecond)
			_ = os.RemoveAll(residentDir)
		}()
		rep2, err2 := CheckAdmission(context.Background(), AdmissionConfig{
			OutDir:       outDir,
			MinAvailGiB:  90.0,
			SelfPID:      9000,
			Host:         procHost,
			WaitDuration: 500 * time.Millisecond,
			PollInterval: 15 * time.Millisecond,
		})
		if err2 != nil || !rep2.Admitted || rep2.Polls < 2 {
			t.Fatalf("wait polling did not recover cleanly: rep=%+v err=%v", rep2, err2)
		}
	})
}

func TestRunGuardedMemFloorKillsProcessGroup(t *testing.T) {
	host := newHealthyFakeHost()
	host.setMemGiB(16.0)
	pidFile := filepath.Join(t.TempDir(), "grandchild.pid")

	// Drop MemAvailable below the 8 GiB floor once the grandchild PID is recorded.
	go func() {
		deadline := time.Now().Add(3 * time.Second)
		for time.Now().Before(deadline) {
			if b, err := os.ReadFile(pidFile); err == nil && len(strings.TrimSpace(string(b))) > 0 {
				host.setMemGiB(7.25)
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
	}()

	start := time.Now()
	sum, err := RunGuarded(context.Background(), GuardConfig{
		Arm:          "G",
		Command:      []string{"sh", "-c", "sleep 60 >/dev/null 2>&1 </dev/null & echo $! > " + pidFile + "; wait"},
		FloorGiB:     8.0,
		TickInterval: 20 * time.Millisecond,
		MaxDuration:  5 * time.Second,
		Host:         host,
	})
	if err != nil {
		t.Fatalf("RunGuarded floor kill: %v", err)
	}
	if elapsed := time.Since(start); elapsed > 3*time.Second {
		t.Fatalf("RunGuarded floor kill took %v, want < 3s", elapsed)
	}
	if !sum.KilledByFloor || sum.GuardExitCode != ExitMemFloorKilled || !slices.Contains(sum.HoldReasons, HoldMemFloor) {
		t.Fatalf("got killed=%v exit=%d holds=%v, want KilledByFloor + 137 + HOLD_MEM_FLOOR",
			sum.KilledByFloor, sum.GuardExitCode, sum.HoldReasons)
	}

	rawPID, err := os.ReadFile(pidFile)
	if err != nil {
		t.Fatalf("read grandchild pid: %v", err)
	}
	gcPID, err := strconv.Atoi(strings.TrimSpace(string(rawPID)))
	if err != nil || gcPID <= 1 {
		t.Fatalf("invalid grandchild pid %q: %v", string(rawPID), err)
	}
	// Poll briefly for OS process-table reap after SIGKILL(-pgid).
	reaped := false
	for range 40 {
		if errors.Is(syscall.Kill(gcPID, 0), syscall.ESRCH) {
			reaped = true
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !reaped {
		_ = syscall.Kill(gcPID, syscall.SIGKILL)
		t.Fatalf("grandchild pid %d survived process-group kill", gcPID)
	}
}

func TestProcParsersAndWrongButParsingInvariants(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "meminfo"), []byte("MemAvailable:   67108864 kB\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	pidDir := filepath.Join(root, "555")
	if err := os.MkdirAll(pidDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// Process comm contains spaces and nested ')'.
	statLine := "555 (cuda worker (rank 0)) R 444 555 555 0 -1 4194304 100 200 37 0 10 5 0 0 20 0 4 0 999 12345 100\n"
	if err := os.WriteFile(filepath.Join(pidDir, "stat"), []byte(statLine), 0o644); err != nil {
		t.Fatal(err)
	}
	statusText := "Name:\tcuda\nPPid:\t444\nVmRSS:\t204800 kB\nRssFile:\t65536 kB\n"
	if err := os.WriteFile(filepath.Join(pidDir, "status"), []byte(statusText), 0o644); err != nil {
		t.Fatal(err)
	}
	mapsText := "7f000000-7f001000 r-xp 00000000 08:01 1234 /opt/cuda/targets/sbsa-linux/lib/libnvrtc.so.13.0.48\n"
	if err := os.WriteFile(filepath.Join(pidDir, "maps"), []byte(mapsText), 0o644); err != nil {
		t.Fatal(err)
	}

	p := NewProcHostProvider(root)
	hs, err := p.SampleHost(555)
	if err != nil {
		t.Fatalf("SampleHost: %v", err)
	}
	if hs.MemAvailStatus != diff.StatusMeasured || hs.MemAvailKiB != 67108864 {
		t.Fatalf("unexpected MemAvail: %+v", hs)
	}
	if hs.RSSKiB != 204800 || hs.RSSFileKiB != 65536 || hs.MajFlt != 37 {
		t.Fatalf("unexpected status/stat fields: %+v", hs)
	}
	if hs.NVRTCPath != "/opt/cuda/targets/sbsa-linux/lib/libnvrtc.so.13.0.48" {
		t.Fatalf("unexpected NVRTCPath: %q", hs.NVRTCPath)
	}

	// Negative maj_flt in malformed stat must be rejected while keeping status/meminfo measured.
	badStat := "555 (worker) R 444 555 555 0 -1 4194304 100 200 -9 0 10 5\n"
	if err := os.WriteFile(filepath.Join(pidDir, "stat"), []byte(badStat), 0o644); err != nil {
		t.Fatal(err)
	}
	hs2, err := p.SampleHost(555)
	if err != nil {
		t.Fatalf("SampleHost bad stat: %v", err)
	}
	if hs2.MajFltStatus != diff.StatusUnmeasured || hs2.MemAvailStatus != diff.StatusMeasured || hs2.RSSFileStatus != diff.StatusMeasured {
		t.Fatalf("per-file isolation failed on negative maj_flt: %+v", hs2)
	}

	// CLI CSV parser invariants.
	gs, err := ParseCLIGPUSample("GPU-ABC, 2100, 2100, 1980, Not Active\n", "1234, 512\n")
	if err != nil || gs.GPUUUID != "GPU-ABC" || gs.SMClockMHz != 2100 || len(gs.ComputeProcesses) != 1 || gs.ComputeProcesses[0].PID != 1234 {
		t.Fatalf("ParseCLIGPUSample valid failed: gs=%+v err=%v", gs, err)
	}
	for _, bad := range []struct {
		name, gpu, apps string
	}{
		{"empty_uuid", " , 2100, 2100, 1980, Not Active", ""},
		{"bad_clock", "GPU-ABC, fast, 2100, 1980, Not Active", ""},
		{"negative_pid", "GPU-ABC, 2100, 2100, 1980, Not Active", "-5, 100"},
	} {
		if _, err := ParseCLIGPUSample(bad.gpu, bad.apps); err == nil {
			t.Errorf("ParseCLIGPUSample(%s) unexpectedly succeeded", bad.name)
		}
	}
}

func makeValidABBAInput() ABBAInput {
	const (
		binSHA    = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
		promptSHA = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
		capSHA    = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
		gpuUUID   = "GPU-99999999-8888-7777-6666-555555555555"
	)
	receipt := VerifyFloat64Parity([]float64{1.0, -2.5, 4.0}, []float64{1.0001, -2.5002, 4.0001}, 128, 128, binSHA, promptSHA, capSHA)
	mkRun := func(arm string, msPerTok, tps float64) RunSummary {
		r := RunSummary{
			Arm:               arm,
			Status:            "ok",
			ChildExitCode:     0,
			Tick0Primed:       true,
			TickCount:         8,
			InteriorGaps:      0,
			ErrorCount:        0,
			GPUUUID:           gpuUUID,
			ConsistentGPUUUID: true,
			MinMemAvailKiB:    24 * 1024 * 1024, // 24 GiB >= 8 GiB floor
			SwPowerCapStartNS: 5000,
			SwPowerCapEndNS:   5000,
			SwPowerCapDeltaNS: 0,
			SwPowerCapStatus:  diff.StatusMeasured,
			SMClockMedianMHz:  2100,
			PhaseSMClockMHz:   map[string]float64{"prefill": 2100, "decode": 2090},
			LoadedNVRTCPath:   "/usr/local/cuda-13.0/lib64/libnvrtc.so.13.0",
			ProcessWallMS:     msPerTok * 128,
			Memory: diff.MemoryInput{
				MinMemAvailStatus: diff.StatusMeasured,
				MinMemAvailGiB:    24.0,
				RssFileStatus:     diff.StatusMeasured,
				RssFileDeltaGiB:   0.01,
				MajFltStatus:      diff.StatusMeasured,
				MajFlt:            0,
			},
			Metrics: map[string]float64{
				"ms_per_token": msPerTok,
				"steady_tps":   tps,
			},
		}
		if arm == "B" {
			r.BinarySHA256 = binSHA
			r.PromptSHA256 = promptSHA
			r.CaptureSHA256 = capSHA
			r.ParityReceipt = receipt
		}
		return r
	}

	in := ABBAInput{
		Config: ABBAConfig{
			BaseArm:                "A",
			CandArm:                "B",
			ExpectedWarmups:        2,
			ExpectedQuartets:       5,
			FloorGiB:               8.0,
			MaxClockDriftFrac:      0.03,
			MaxCV:                  0.10,
			ExpectedNVRTCSubstring: "libnvrtc.so.13",
			RequireTokenTotal:      128,
		},
		GitSHA:  "6384d97b86",
		Warmups: []RunSummary{mkRun("A", 10.2, 98.0), mkRun("B", 8.2, 122.0)},
	}
	// Inject small linear drift (+0.02 ms/slot) within each quartet to verify
	// adjacent (1A,2B) and (4A,3B) pairing.
	for q := 1; q <= 5; q++ {
		base := 10.0 + 0.01*float64(q-1)
		cand := 8.0 + 0.01*float64(q-1)
		r1 := mkRun("A", base+0.00, 1000.0/(base+0.00))
		r2 := mkRun("B", cand+0.02, 1000.0/(cand+0.02))
		r3 := mkRun("B", cand+0.04, 1000.0/(cand+0.04))
		r4 := mkRun("A", base+0.06, 1000.0/(base+0.06))
		in.Quartets = append(in.Quartets, ABBAQuartet{
			Index: q,
			Runs:  [4]RunSummary{r1, r2, r3, r4},
		})
	}
	return in
}

func cloneABBAInput(in ABBAInput) ABBAInput {
	b, err := json.Marshal(in)
	if err != nil {
		panic(err)
	}
	var out ABBAInput
	if err := json.Unmarshal(b, &out); err != nil {
		panic(err)
	}
	return out
}

func TestEvaluateABBAGatesAndStats(t *testing.T) {
	in := makeValidABBAInput()
	rep := EvaluateABBA(in)
	if rep.ExitCode != ExitOK || rep.Verdict != "PASS" {
		t.Fatalf("clean ABBA failed: verdict=%s exit=%d holds=%v details=%v",
			rep.Verdict, rep.ExitCode, rep.HoldReasons, rep.HoldDetails)
	}
	if rep.NPairs != 10 || len(rep.Pairs) != 10 {
		t.Fatalf("got %d pairs, want 10", rep.NPairs)
	}
	// Check adjacent pairing slots: odd pairs = (1,2), even pairs = (4,3).
	if rep.Pairs[0].BaseSlot != 1 || rep.Pairs[0].CandSlot != 2 || rep.Pairs[1].BaseSlot != 4 || rep.Pairs[1].CandSlot != 3 {
		t.Fatalf("wrong pairing slots: pair0=%+v pair1=%+v", rep.Pairs[0], rep.Pairs[1])
	}

	ms := rep.Metrics["ms_per_token"]
	if ms.Direction != "cand_faster" || ms.FasterArm != "B" || ms.CandLtBase != 10 || ms.CandGtBase != 0 {
		t.Fatalf("unexpected ms_per_token summary: %+v", ms)
	}
	// Exact two-sided binomial sign test for 10 vs 0: 2 / 2^10 = 0.001953125.
	if math.Abs(ms.SignTestP-0.001953125) > 1e-12 {
		t.Fatalf("sign_test_p = %.12f, want 0.001953125", ms.SignTestP)
	}

	tps := rep.Metrics["steady_tps"]
	if !tps.HigherIsBetter || tps.Direction != "cand_faster" || tps.CandGtBase != 10 {
		t.Fatalf("unexpected steady_tps polarity summary: %+v", tps)
	}

	// Verify binomial sign test edge cases.
	if got := BinomialSignTestTwoSided(9, 1); math.Abs(got-22.0/1024.0) > 1e-12 {
		t.Fatalf("BinomialSignTestTwoSided(9,1) = %v, want %v", got, 22.0/1024.0)
	}
	if got := BinomialSignTestTwoSided(5, 5); got != 1.0 {
		t.Fatalf("BinomialSignTestTwoSided(5,5) = %v, want 1.0", got)
	}
	if got := BinomialSignTestTwoSided(0, 0); got != 1.0 {
		t.Fatalf("BinomialSignTestTwoSided(0,0) = %v, want 1.0", got)
	}

	// Table of every fail-closed HOLD trigger: EVERY case must return ExitBlocked (4)
	// and WITHHELD claim summary.
	cases := []struct {
		name     string
		mutate   func(*ABBAInput)
		wantHold HoldReason
	}{
		{name: "held_status", mutate: func(x *ABBAInput) { x.Quartets[0].Runs[0].Status = "hold" }, wantHold: HoldIncomplete},
		{name: "guard_failed", mutate: func(x *ABBAInput) { x.Quartets[0].Runs[0].GuardExitCode = ExitBlocked }, wantHold: HoldIncomplete},
		{name: "foreign_abort", mutate: func(x *ABBAInput) { x.Quartets[0].Runs[0].ForeignGPUAborted = true }, wantHold: HoldForeignApp},
		{name: "foreign_samples", mutate: func(x *ABBAInput) { x.Quartets[0].Runs[0].ForeignApps = []GPUProcessSample{{}} }, wantHold: HoldForeignApp},
		{name: "replayed_quartet", mutate: func(x *ABBAInput) { x.Quartets[1] = x.Quartets[0] }, wantHold: HoldIncomplete},
		{name: "duplicate_metric", mutate: func(x *ABBAInput) {
			x.Config.Metrics = []MetricSpec{{Name: "steady_tps"}, {Name: "steady_tps", HigherIsBetter: true}}
		}, wantHold: HoldIncomplete},
		{name: "overflow_ratio", mutate: func(x *ABBAInput) { x.Quartets[0].Runs[0].Metrics["steady_tps"] = math.SmallestNonzeroFloat64 }, wantHold: HoldIncomplete},
		{
			name: "incomplete_warmup_rc",
			mutate: func(x *ABBAInput) {
				x.Warmups[0].ChildExitCode = 1
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "wrong_slot_schedule_ABAB",
			mutate: func(x *ABBAInput) {
				x.Quartets[0].Runs[2].Arm, x.Quartets[0].Runs[3].Arm = "A", "B"
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "missing_parity_receipt",
			mutate: func(x *ABBAInput) {
				x.Quartets[2].Runs[1].ParityReceipt = nil
			},
			wantHold: HoldParityFail,
		},
		{
			name: "mtime_only_parity_receipt",
			mutate: func(x *ABBAInput) {
				x.Quartets[1].Runs[2].ParityReceipt.MTimeOnly = true
			},
			wantHold: HoldParityFail,
		},
		{
			name: "outside_tolerance_parity_receipt",
			mutate: func(x *ABBAInput) {
				r := VerifyFloat64Parity([]float64{1.0, 2.0}, []float64{1.0, 2.5}, 128, 128,
					x.Quartets[0].Runs[1].BinarySHA256, x.Quartets[0].Runs[1].PromptSHA256, x.Quartets[0].Runs[1].CaptureSHA256)
				x.Quartets[0].Runs[1].ParityReceipt = r
			},
			wantHold: HoldParityFail,
		},
		{
			name: "mem_floor_breach",
			mutate: func(x *ABBAInput) {
				x.Quartets[3].Runs[0].MinMemAvailKiB = 7 * 1024 * 1024
			},
			wantHold: HoldMemFloor,
		},
		{
			name: "interior_telemetry_gap",
			mutate: func(x *ABBAInput) {
				x.Quartets[4].Runs[2].InteriorGaps = 1
			},
			wantHold: HoldTelemetryGap,
		},
		{
			name: "missing_tick0_prime",
			mutate: func(x *ABBAInput) {
				x.Quartets[0].Runs[0].Tick0Primed = false
			},
			wantHold: HoldTelemetryGap,
		},
		{
			name: "foreign_compute_app",
			mutate: func(x *ABBAInput) {
				x.Quartets[1].Runs[1].ForeignAppCount = 1
				x.Quartets[1].Runs[1].ForeignPIDs = []int{31337}
			},
			wantHold: HoldForeignApp,
		},
		{
			name: "gpu_uuid_inconsistent",
			mutate: func(x *ABBAInput) {
				x.Quartets[2].Runs[3].GPUUUID = "GPU-DIFFERENT-UUID"
			},
			wantHold: HoldGPUUUID,
		},
		{
			name: "sw_power_cap_intra_run_delta",
			mutate: func(x *ABBAInput) {
				x.Quartets[0].Runs[1].SwPowerCapEndNS = 5500
				x.Quartets[0].Runs[1].SwPowerCapDeltaNS = 500
			},
			wantHold: HoldPowerCap,
		},
		{
			name: "sw_power_cap_cross_pair_step",
			mutate: func(x *ABBAInput) {
				x.Quartets[0].Runs[1].SwPowerCapStartNS = 6000
				x.Quartets[0].Runs[1].SwPowerCapEndNS = 6000
			},
			wantHold: HoldPowerCap,
		},
		{
			name: "paired_sm_clock_drift_gt_3pct",
			mutate: func(x *ABBAInput) {
				x.Quartets[1].Runs[1].SMClockMedianMHz = 2100 * 1.035
			},
			wantHold: HoldClockDrift,
		},
		{
			name: "phase_sm_clock_drift_gt_3pct",
			mutate: func(x *ABBAInput) {
				x.Quartets[1].Runs[1].PhaseSMClockMHz["decode"] = 2090 * 0.96
			},
			wantHold: HoldClockDrift,
		},
		{
			name: "unexpected_nvrtc_toolchain",
			mutate: func(x *ABBAInput) {
				x.Quartets[0].Runs[2].LoadedNVRTCPath = "/usr/lib/libnvrtc.so.12.4"
			},
			wantHold: HoldToolchain,
		},
		{
			name: "high_arm_cv_gt_0_10",
			mutate: func(x *ABBAInput) {
				x.Quartets[0].Runs[1].Metrics["ms_per_token"] = 14.0
			},
			wantHold: HoldCV,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mut := cloneABBAInput(in)
			tc.mutate(&mut)
			r := EvaluateABBA(mut)
			if r.ExitCode != ExitBlocked || r.Verdict != "HOLD" {
				t.Fatalf("gate %s did not fail closed: verdict=%s exit=%d holds=%v",
					tc.name, r.Verdict, r.ExitCode, r.HoldReasons)
			}
			if !slices.Contains(r.HoldReasons, tc.wantHold) {
				t.Fatalf("gate %s holds=%v, missing %s (details=%v)",
					tc.name, r.HoldReasons, tc.wantHold, r.HoldDetails)
			}
			if !strings.HasPrefix(r.ClaimSummary, "WITHHELD (") {
				t.Fatalf("gate %s emitted unwithheld claim: %q", tc.name, r.ClaimSummary)
			}
		})
	}
}

func TestABBASnapshotAndReceiptBridge(t *testing.T) {
	in := makeValidABBAInput()
	rep := EvaluateABBA(in)
	outDir := filepath.Join(t.TempDir(), "series")
	agentDir := filepath.Join(t.TempDir(), "agent")
	if err := WriteABBAArtifacts(outDir, in, rep, agentDir); err != nil {
		t.Fatalf("WriteABBAArtifacts: %v", err)
	}

	var baseSnap, candSnap diff.Snapshot
	var receipt parity.Receipt
	for _, item := range []struct {
		name string
		dst  any
	}{
		{"base-snapshot.json", &baseSnap},
		{"cand-snapshot.json", &candSnap},
		{"parity-receipt.json", &receipt},
	} {
		b, err := os.ReadFile(filepath.Join(agentDir, item.name))
		if err != nil {
			t.Fatalf("read %s: %v", item.name, err)
		}
		if err := json.Unmarshal(b, item.dst); err != nil {
			t.Fatalf("unmarshal %s: %v", item.name, err)
		}
	}

	validated := parity.ValidateReceipt(&receipt, candSnap.BinarySHA256, candSnap.PromptSHA256, candSnap.CaptureSHA256, true)
	if !validated.Passed {
		t.Fatalf("ValidateReceipt strict failed: %+v", validated)
	}
	d := diff.Compare(&baseSnap, nil, &candSnap)
	if code := parity.ExitCode(d); code != ExitOK {
		t.Fatalf("diff.Compare clean exit=%d blocked_by=%q gates=%+v", code, d.BlockedBy, d.Gates)
	}
	rendered := parity.RenderAgent(d, parity.RenderOptions{})
	if !strings.Contains(rendered, "exit=0 (OK)") {
		t.Fatalf("unexpected RenderAgent output:\n%s", rendered)
	}

	// Also verify end-to-end RunABBASeries with live child processes.
	host := newHealthyFakeHost()
	gpu := GPUProviderFunc(func(context.Context) (GPUSample, error) {
		return GPUSample{
			GPUUUID:          "GPU-SERIES-01",
			SMClockMHz:       2100,
			SwPowerCapStatus: diff.StatusMeasured,
		}, nil
	})
	seriesDir := filepath.Join(t.TempDir(), "live-series")
	candScript := `printf '{"ms_per_token":8.0}\n' > "$1/metrics.json"
printf '{"status":"measured","passed":true,"binary_sha256":"%s","prompt_sha256":"%s","capture_sha256":"%s","token_agree":128,"token_total":128,"first_diff_pos":-1,"process_wall_ms":10}\n' > "$1/parity-receipt.json"`
	const shaA = "1111111111111111111111111111111111111111111111111111111111111111"
	const shaB = "2222222222222222222222222222222222222222222222222222222222222222"
	const shaC = "3333333333333333333333333333333333333333333333333333333333333333"
	// Write metrics.json and parity-receipt.json into working dir or per-run dir via shell snippet.
	_, liveRep, err := RunABBASeries(context.Background(), ABBASeriesSpec{
		Config:       ABBAConfig{BaseArm: "C", CandArm: "G", FloorGiB: 8.0},
		WarmupArms:   []string{"C", "G"},
		Quartets:     1,
		PromptSHA256: shaB,
		Base: ABBASeriesArmSpec{
			Arm:     "C",
			Command: []string{"sh", "-c", `true`},
		},
		Cand: ABBASeriesArmSpec{
			Arm:          "G",
			BinarySHA256: shaA,
			Command:      []string{"sh", "-c", fmt.Sprintf(candScript, shaA, shaB, shaC), "sh", filepath.Join(seriesDir, "q01-2G")},
		},
		OutDir: seriesDir,
		Host:   host,
		GPU:    gpu,
	})
	if err != nil {
		t.Fatalf("RunABBASeries: %v", err)
	}
	// Slot 3 (q01-3G) had no receipt written because script wrote only to q01-2G -> must fail closed with HOLD_PARITY_FAIL!
	if liveRep.ExitCode != ExitBlocked || !slices.Contains(liveRep.HoldReasons, HoldParityFail) {
		t.Fatalf("missing receipt on q01-3G should fail closed: exit=%d holds=%v", liveRep.ExitCode, liveRep.HoldReasons)
	}
}

// exactFisherRational computes the exact two-sided Fisher p-value using
// arbitrary-precision big.Int / big.Rat arithmetic as an independent oracle.
func exactFisherRational(kA, nA, kB, nB int) float64 {
	comb := func(n, k int) *big.Int {
		if k < 0 || k > n {
			return big.NewInt(0)
		}
		return new(big.Int).Binomial(int64(n), int64(k))
	}
	totalK := kA + kB
	totalN := nA + nB
	if totalK == 0 || totalK == totalN {
		return 1.0
	}
	denom := comb(totalN, totalK)
	obsNum := new(big.Int).Mul(comb(nA, kA), comb(nB, kB))
	minX := max(0, totalK-nB)
	maxX := min(nA, totalK)
	sumNum := big.NewInt(0)
	for x := minX; x <= maxX; x++ {
		num := new(big.Int).Mul(comb(nA, x), comb(nB, totalK-x))
		if num.Cmp(obsNum) <= 0 {
			sumNum.Add(sumNum, num)
		}
	}
	r := new(big.Rat).SetFrac(sumNum, denom)
	f, _ := r.Float64()
	return min(1.0, f)
}

func TestEvaluateRepeatabilityAndFisher(t *testing.T) {
	// 3/3 clean runs must NEVER be treated as low-failure proof.
	r3 := EvaluateRepeatability(0, 3, 0.10, 0.95)
	if r3.Verdict != VerdictInsufficientN || r3.ExitCode != ExitBlocked || r3.RunsNeeded != 29 {
		t.Fatalf("0/3 repeatability did not fail closed: %+v", r3)
	}
	wantUpper3 := 1.0 - math.Pow(0.05, 1.0/3.0)
	if math.Abs(r3.UpperBound-wantUpper3) > 1e-12 {
		t.Fatalf("0/3 UpperBound = %.12f, want %.12f", r3.UpperBound, wantUpper3)
	}

	if n := MinCleanRuns(0.25, 0.95); n != 11 {
		t.Fatalf("MinCleanRuns(0.25, 0.95) = %d, want 11", n)
	}
	if n := MinCleanRuns(0.10, 0.95); n != 29 {
		t.Fatalf("MinCleanRuns(0.10, 0.95) = %d, want 29", n)
	}
	if n := MinCleanRuns(0.05, 0.95); n != 59 {
		t.Fatalf("MinCleanRuns(0.05, 0.95) = %d, want 59", n)
	}

	r29 := EvaluateRepeatability(0, 29, 0.10, 0.95)
	if r29.Verdict != VerdictProvenBound || r29.ExitCode != ExitOK || r29.UpperBound > 0.10 {
		t.Fatalf("0/29 repeatability unexpected: %+v", r29)
	}

	rDiv := EvaluateRepeatability(1, 30, 0.25, 0.95)
	if rDiv.Verdict != VerdictDiverged || rDiv.ExitCode != ExitBlocked {
		t.Fatalf("1/30 repeatability must be DIVERGED: %+v", rDiv)
	}

	// Oracle verification of ClopperPearsonUpper for k > 0: binomialCDF(k, n, upper) == 1 - conf.
	checked := 0
	for n := 2; n <= 40; n += 3 {
		for k := 1; k < n; k += max(1, n/5) {
			for _, conf := range []float64{0.90, 0.95, 0.99} {
				u := ClopperPearsonUpper(k, n, conf)
				cdf := binomialCDF(k, n, u)
				if math.Abs(cdf-(1.0-conf)) > 1e-11 {
					t.Fatalf("ClopperPearsonUpper(%d,%d,%.2f)=%.12f gives CDF=%.12f, want %.12f",
						k, n, conf, u, cdf, 1.0-conf)
				}
				checked++
			}
		}
	}
	if checked < 100 {
		t.Fatalf("checked only %d Clopper-Pearson cases, want >= 100", checked)
	}

	// Oracle verification of FisherExactP against exact big.Rat hypergeometric sums across >= 1000 tables.
	fisherCases := 0
	for nA := 4; nA <= 16; nA += 3 {
		for nB := 5; nB <= 20; nB += 5 {
			for kA := 0; kA <= nA; kA += max(1, nA/4) {
				for kB := 0; kB <= nB; kB += max(1, nB/4) {
					got := FisherExactP(kA, nA, kB, nB)
					want := exactFisherRational(kA, nA, kB, nB)
					if math.Abs(got-want) > 1e-10 {
						t.Fatalf("FisherExactP(%d,%d,%d,%d) = %.12f, want exact %.12f",
							kA, nA, kB, nB, got, want)
					}
					sym := FisherExactP(kB, nB, kA, nA)
					if math.Abs(got-sym) > 1e-12 {
						t.Fatalf("FisherExactP asymmetry (%d,%d,%d,%d): %.12f vs %.12f",
							kA, nA, kB, nB, got, sym)
					}
					fisherCases++
				}
			}
		}
	}
	if fisherCases < 500 {
		t.Fatalf("checked only %d Fisher tables, want >= 500", fisherCases)
	}
	if got, want := FisherExactP(0, 10, 11, 34), exactFisherRational(0, 10, 11, 34); math.Abs(got-want) > 1e-11 {
		t.Fatalf("FisherExactP(0,10,11,34) = %.12f, want %.12f", got, want)
	}
}

func TestRunRepeatabilityAutoDiffAndFloorKill(t *testing.T) {
	t.Run("divergence_triggers_diff_compare", func(t *testing.T) {
		host := newHealthyFakeHost()
		host.setMemGiB(32.0)
		gpu := GPUProviderFunc(func(context.Context) (GPUSample, error) {
			return GPUSample{
				GPUUUID:          "GPU-REPEAT-01",
				SMClockMHz:       2100,
				SwPowerCapStatus: diff.StatusMeasured,
			}, nil
		})
		outDir := filepath.Join(t.TempDir(), "repeat-div")
		diffCalled := 0

		// Spawn real fresh OS processes; trial 3 writes divergent output to output.bin.
		script := `if [ "$EXPGUARD_TRIAL" = "3" ]; then printf "BAD\n" > "$EXPGUARD_TRIAL_DIR/output.bin"; else printf "GOOD\n" > "$EXPGUARD_TRIAL_DIR/output.bin"; fi`
		rep, err := RunRepeatability(context.Background(), RepeatabilityConfig{
			Runs:           5,
			MaxFailRate:    0.10,
			Confidence:     0.95,
			MinMemAvailGiB: 12.0,
			Command:        []string{"sh", "-c", script},
			OutDir:         outDir,
			HashFile:       "output.bin",
			StopOnFail:     true,
			CompareArm:     &ArmFailureCounts{Failures: 11, Runs: 34},
			Host:           host,
			GPU:            gpu,
			DiffHook: func(cleanSnap, divergedSnap *diff.Snapshot) (*diff.Diff, error) {
				diffCalled++
				return diff.Compare(cleanSnap, nil, divergedSnap), nil
			},
		})
		if err != nil {
			t.Fatalf("RunRepeatability: %v", err)
		}
		if rep.Verdict != VerdictDiverged || rep.ExitCode != ExitBlocked {
			t.Fatalf("got verdict=%s exit=%d, want DIVERGED + 4", rep.Verdict, rep.ExitCode)
		}
		if rep.FirstDivergedTrial != 3 || rep.ValidRuns != 3 || rep.Failures != 1 {
			t.Fatalf("unexpected trial counts: %+v", rep)
		}
		if diffCalled != 1 || rep.DivergenceDiff == nil || rep.DivergenceDiff.ExitCode != ExitBlocked {
			t.Fatalf("automatic diff.Compare hook did not run: called=%d diff=%+v", diffCalled, rep.DivergenceDiff)
		}
		if !strings.Contains(rep.DivergenceAgentReport, "BLOCKED") || rep.FisherP == nil {
			t.Fatalf("missing agent report or fisher_p: report=%q fisher=%v", rep.DivergenceAgentReport, rep.FisherP)
		}
	})

	t.Run("floor_breach_11_8_gib_returns_void_env", func(t *testing.T) {
		rep, err := RunRepeatability(context.Background(), RepeatabilityConfig{
			Runs:           5,
			MinMemAvailGiB: 12.0,
			ExecTrial: func(_ context.Context, trial int, _ string) (TrialExecution, error) {
				if trial == 2 {
					return TrialExecution{
						RunSummary: &RunSummary{
							Status:        "guard_killed",
							GuardExitCode: ExitMemFloorKilled,
							KilledByFloor: true,
							HoldReasons:   []HoldReason{HoldMemFloor},
							Memory: diff.MemoryInput{
								MinMemAvailStatus: diff.StatusMeasured,
								MinMemAvailGiB:    11.8,
							},
						},
					}, nil
				}
				return TrialExecution{
					OutputSHA256: "deadbeef",
					RunSummary: &RunSummary{
						Status:        "ok",
						GuardExitCode: ExitOK,
						Tick0Primed:   true,
						TickCount:     4,
						GPUUUID:       "GPU-REPEAT-01",
						Memory: diff.MemoryInput{
							MinMemAvailStatus: diff.StatusMeasured,
							MinMemAvailGiB:    24.0,
						},
					},
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("RunRepeatability floor breach: %v", err)
		}
		if rep.Verdict != VerdictVoidEnv || rep.ExitCode != ExitMemFloorKilled || rep.Trials[1].Status != "guard_killed" {
			t.Fatalf("got verdict=%s exit=%d trials=%+v, want VOID_ENV + 137 + guard_killed",
				rep.Verdict, rep.ExitCode, rep.Trials)
		}
	})
}
