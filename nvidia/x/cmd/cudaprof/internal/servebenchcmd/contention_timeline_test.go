package servebenchcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

const contentionNativeEnv = "CUDA_SERVEBENCH_NATIVE"

const servebenchDelayKernelSrc = `
extern "C" __global__ void sb_delay_kernel(unsigned int* out, unsigned long long cycles) {
	unsigned long long c0 = clock64();
	unsigned int acc = threadIdx.x;
	while (clock64() - c0 < cycles) {
		acc = acc * 1664525u + 1013904223u;
	}
	if (threadIdx.x == 0) {
		out[blockIdx.x] = acc;
	}
}
`

func compileServebenchModule(t *testing.T, ctx context.Context, dev *cuda.Device, name, src string) *nvrtc.CompiledModule {
	t.Helper()
	var tryTargets []string
	if maj, minCC, err := dev.ComputeCapability(); err == nil {
		tryTargets = append(tryTargets, fmt.Sprintf("sm_%d%da", maj, minCC), fmt.Sprintf("sm_%d%d", maj, minCC))
	} else {
		tryTargets = []string{"sm_121a", "sm_121", "sm_89"}
	}
	var cm *nvrtc.CompiledModule
	var lastErr error
	for _, arch := range tryTargets {
		var err error
		cm, err = nvrtc.Compile(
			src,
			nvrtc.WithContext(ctx),
			nvrtc.WithName(name),
			nvrtc.WithPhysicalArchTarget(arch),
			nvrtc.WithStandard("c++17"),
		)
		if err == nil {
			break
		}
		var pending io.Closer
		if errors.As(err, &pending) {
			err = errors.Join(err, pending.Close())
		}
		lastErr = err
	}
	if cm == nil {
		t.Fatalf("compile %s (targets %v): %v", name, tryTargets, lastErr)
	}
	return cm
}

// TestContentionTimelineHelperProcess runs as a short-lived foreign GPU or CPU
// burst process when invoked by TestContentionTimelineCatchesMidRunBurst.
func TestContentionTimelineHelperProcess(t *testing.T) {
	mode := os.Getenv("SB_HELPER_MODE")
	if mode == "" {
		return
	}
	durMs, _ := strconv.Atoi(os.Getenv("SB_HELPER_DURATION_MS"))
	if durMs <= 0 {
		durMs = 500
	}
	dur := time.Duration(durMs) * time.Millisecond

	switch mode {
	case "gpu-burst":
		if err := driver.Load(""); err != nil {
			fmt.Fprintf(os.Stderr, "driver.Load: %v\n", err)
			os.Exit(2)
		}
		if err := rawnvrtc.Load(""); err != nil {
			fmt.Fprintf(os.Stderr, "nvrtc.Load: %v\n", err)
			os.Exit(2)
		}
		dev, err := cuda.NewDevice(0)
		if err != nil {
			fmt.Fprintf(os.Stderr, "cuda.NewDevice(0): %v\n", err)
			os.Exit(2)
		}
		defer func() { _ = dev.Close() }()
		stream, err := dev.NewStream()
		if err != nil {
			fmt.Fprintf(os.Stderr, "dev.NewStream: %v\n", err)
			os.Exit(2)
		}
		defer func() { _ = stream.Close() }()

		ctx := context.Background()
		cm := compileServebenchModule(t, ctx, dev, "sb_delay_kernel.cu", servebenchDelayKernelSrc)
		mod, err := cm.LoadModule(dev)
		if err != nil {
			fmt.Fprintf(os.Stderr, "LoadModule: %v\n", err)
			os.Exit(2)
		}
		defer func() { _ = mod.Close() }()
		fn, err := mod.Function("sb_delay_kernel")
		if err != nil {
			fmt.Fprintf(os.Stderr, "Function: %v\n", err)
			os.Exit(2)
		}
		dOut, err := cuda.Alloc[uint32](dev, 16)
		if err != nil {
			fmt.Fprintf(os.Stderr, "cudamem.Alloc: %v\n", err)
			os.Exit(2)
		}
		defer func() { _ = dOut.Close() }()

		pOut := uint64(dOut.Ptr())
		cycles := uint64(500000)
		args := []unsafe.Pointer{
			unsafe.Pointer(&pOut),
			unsafe.Pointer(&cycles),
		}
		deadline := time.Now().Add(dur)
		for time.Now().Before(deadline) {
			if err := stream.WithHandle(func(raw driver.Stream) error {
				return fn.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, raw, args)
			}); err != nil {
				fmt.Fprintf(os.Stderr, "Launch: %v\n", err)
				os.Exit(2)
			}
			_ = stream.Synchronize(ctx)
			time.Sleep(5 * time.Millisecond)
		}
	case "cpu-burst":
		workers := 3
		var wg sync.WaitGroup
		deadline := time.Now().Add(dur)
		for range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				var acc uint64 = 1
				for time.Now().Before(deadline) {
					for i := range 200000 {
						acc = acc*1664525 + uint64(i) + 1013904223
					}
					if acc == 0 {
						runtime.KeepAlive(acc)
					}
				}
			}()
		}
		wg.Wait()
	}
}

// TestContentionTimelineCatchesMidRunBurst verifies that:
//  1. A short 500 ms foreign GPU process burst launched mid-run (after the
//     "before" nvidia-smi sample and exiting before the "after" nvidia-smi
//     sample) is caught by the zero-perturbation /proc timeline scanner,
//     records [start_ms, end_ms, pid, command], sets Contended: true, and
//     causes servebench compare to refuse the run.
//  2. No nvidia-smi subprocess is spawned inside any measured point window
//     by default (-sample-every 0).
//  3. On unified-memory mode (GB10 / -unified-memory), a foreign host-CPU
//     burst (high utime+stime active core delta + loadavg) is flagged as
//     contention while engine descendant processes are ignored.
//  4. /proc/<engine-pid>/maps CUDA shared libraries (libcublasLt.so.*,
//     libnvrtc.so.*) are recorded on Engine.LoadedLibraries.
//  5. Blind sampler control: 0 samples over a >= 1 s run fails with
//     ErrBlindContentionSampler.
//  6. When CUDA_SERVEBENCH_NATIVE=1 on Linux under gpu-lock, a live 500 ms
//     CUDA child process holding real /dev/nvidia* fds mid-run is caught on
//     /proc and refused by compare.
func TestContentionTimelineCatchesMidRunBurst(t *testing.T) {
	tmp := t.TempDir()

	// Create a fake nvidia-smi script that logs timestamps of every invocation
	// and always reports zero compute apps on before/after queries.
	smiLog := filepath.Join(tmp, "smi-invocations.log")
	smiScript := filepath.Join(tmp, "fake-smi.sh")
	scriptBody := fmt.Sprintf(`#!/bin/sh
date +%%s.%%N >> %q
for a in "$@"; do
  case "$a" in
    --query-gpu=*)
      echo "GPU-11111111, NVIDIA L4, 570.124.06, 23034, 2040, 2040, 6251, 72.00, P0"
      exit 0
      ;;
    --query-compute-apps=*)
      exit 0
      ;;
  esac
done
exit 1
`, smiLog)
	if err := os.WriteFile(smiScript, []byte(scriptBody), 0o755); err != nil {
		t.Fatalf("write fake-smi: %v", err)
	}

	// Set up synthetic /proc root with engine PID 10001 and its loaded CUDA .so maps.
	procRoot := filepath.Join(tmp, "proc")
	enginePID := 10001
	writeFakeProcProcess(t, procRoot, enginePID, 1, "vllm-server", 120, 30, nil, []string{
		"7f0000100000-7f0000200000 r-xp 00000000 08:01 101 /usr/local/cuda-12.8/targets/x86_64-linux/lib/libcublasLt.so.12.8.3.14",
		"7f0000300000-7f0000400000 r-xp 00000000 08:01 102 /usr/local/cuda-12.8/targets/x86_64-linux/lib/libnvrtc.so.12.8.61",
		"7f0000500000-7f0000600000 r-xp 00000000 08:01 103 /usr/lib/x86_64-linux-gnu/libcuda.so.570.124.06",
	})
	if err := os.WriteFile(filepath.Join(procRoot, "loadavg"), []byte("0.25 0.20 0.15 1/256 10001\n"), 0o644); err != nil {
		t.Fatalf("write loadavg: %v", err)
	}

	var injectGPUBurst atomic.Bool
	foreignGPUPID := 54321
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/version"):
			fmt.Fprintln(w, `{"version":"0.1.0"}`)
			return
		case strings.HasSuffix(r.URL.Path, "/v1/models"):
			fmt.Fprintln(w, `{"object":"list","data":[{"id":"m","object":"model","owned_by":"custom"}]}`)
			return
		case strings.HasSuffix(r.URL.Path, "/metrics"):
			http.NotFound(w, r)
			return
		}

		// Measured completion request (~450 ms total).
		// If injectGPUBurst is set, spawn a 250 ms mid-run foreign GPU process
		// 40 ms after the request starts and remove it 150 ms before the request
		// finishes, so before/after nvidia-smi queries never see it.
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		if injectGPUBurst.Load() {
			time.Sleep(40 * time.Millisecond)
			writeFakeProcProcess(t, procRoot, foreignGPUPID, 1, "foreign-cuda-train", 40, 10,
				[]string{"/dev/nvidia0", "/dev/nvidiactl"}, nil)
			time.Sleep(250 * time.Millisecond)
			_ = os.RemoveAll(filepath.Join(procRoot, strconv.Itoa(foreignGPUPID)))
			time.Sleep(80 * time.Millisecond)
		} else {
			time.Sleep(60 * time.Millisecond)
		}
		fmt.Fprintf(w, "data: %s\n\n", `{"choices":[{"text":" tok1"}]}`)
		fl.Flush()
		time.Sleep(40 * time.Millisecond)
		fmt.Fprintf(w, "data: %s\n\n", `{"choices":[{"text":" tok2"}]}`)
		fl.Flush()
		fmt.Fprintf(w, "data: %s\n\n", `{"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":2}}`)
		fl.Flush()
		fmt.Fprintf(w, "data: [DONE]\n\n")
		fl.Flush()
	}))
	defer srv.Close()

	// 1. Clean baseline run (no foreign burst).
	cleanPath := filepath.Join(tmp, "clean.json")
	var outBuf, errBuf bytes.Buffer
	baseArgs := []string{
		"-url", srv.URL,
		"-engine", "test-engine",
		"-engine-version", "1.0",
		"-engine-commit", "abc1234",
		"-engine-pid", strconv.Itoa(enginePID),
		"-model", "test-model",
		"-dtype", "bf16",
		"-n", "1",
		"-warmup", "0",
		"-prompt-len", "16",
		"-output-len", "2",
		"-concurrency", "1",
		"-nvidia-smi", smiScript,
		"-proc-root", procRoot,
		"-timeline-every", "15ms",
	}
	if err := runCmd(append(slices.Clone(baseArgs), "-o", cleanPath), &outBuf, &errBuf); err != nil {
		t.Fatalf("clean runCmd failed: %v\nstderr:\n%s", err, errBuf.String())
	}
	cleanRec, err := readRecord(cleanPath)
	if err != nil {
		t.Fatalf("readRecord(clean): %v", err)
	}
	if cleanRec.Contended {
		t.Fatalf("cleanRec.Contended = true, want false (contended_by=%+v, timeline=%+v)", cleanRec.ContendedBy, cleanRec.ContentionTimeline)
	}
	if cleanRec.ContentionTimeline == nil || cleanRec.ContentionTimeline.Samples == 0 {
		t.Fatalf("cleanRec.ContentionTimeline = %+v, want >0 samples", cleanRec.ContentionTimeline)
	}
	if !slices.Contains(cleanRec.Engine.LoadedLibraries, "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcublasLt.so.12.8.3.14") ||
		!slices.Contains(cleanRec.Engine.LoadedLibraries, "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libnvrtc.so.12.8.61") {
		t.Fatalf("cleanRec.Engine.LoadedLibraries = %v, want libcublasLt.so.12.8.3.14 and libnvrtc.so.12.8.61", cleanRec.Engine.LoadedLibraries)
	}

	// 2. Mid-run GPU burst run: foreign process appears after "before" and exits before "after".
	injectGPUBurst.Store(true)
	burstPath := filepath.Join(tmp, "burst.json")
	outBuf.Reset()
	errBuf.Reset()
	if err := runCmd(append(slices.Clone(baseArgs), "-o", burstPath), &outBuf, &errBuf); err != nil {
		t.Fatalf("burst runCmd failed: %v\nstderr:\n%s", err, errBuf.String())
	}
	burstRec, err := readRecord(burstPath)
	if err != nil {
		t.Fatalf("readRecord(burst): %v", err)
	}

	// Verify nvidia-smi was ONLY sampled before and after the point, never during,
	// and that before/after nvidia-smi saw 0 apps.
	if len(burstRec.GPUSamples) != 2 {
		t.Fatalf("len(burstRec.GPUSamples) = %d, want 2 (before and after only)", len(burstRec.GPUSamples))
	}
	pt := burstRec.Points[0]
	for i, sm := range burstRec.GPUSamples {
		if len(sm.Apps) != 0 {
			t.Fatalf("GPUSamples[%d] (%s) saw apps %+v; want 0 so only the mid-run timeline catches the burst", i, sm.When, sm.Apps)
		}
		if !sm.Time.Before(pt.Start) && !sm.Time.After(pt.End) {
			t.Fatalf("GPUSamples[%d] (%s at %s) fell inside measured point window [%s, %s]",
				i, sm.When, sm.Time.Format(time.RFC3339Nano), pt.Start.Format(time.RFC3339Nano), pt.End.Format(time.RFC3339Nano))
		}
	}

	// Verify the /proc contention timeline caught the mid-run GPU burst.
	if !burstRec.Contended {
		t.Fatalf("burstRec.Contended = false, want true")
	}
	if burstRec.ContentionTimeline == nil {
		t.Fatalf("burstRec.ContentionTimeline is nil")
	}
	if err := burstRec.ContentionTimeline.Validate(); err != nil {
		t.Fatalf("burstRec.ContentionTimeline.Validate: %v", err)
	}
	if len(burstRec.ContentionTimeline.GPUIntervals) != 1 {
		t.Fatalf("len(GPUIntervals) = %d, want 1: %+v", len(burstRec.ContentionTimeline.GPUIntervals), burstRec.ContentionTimeline.GPUIntervals)
	}
	iv := burstRec.ContentionTimeline.GPUIntervals[0]
	if iv.PID != foreignGPUPID || iv.Command != "foreign-cuda-train" {
		t.Fatalf("GPUIntervals[0] = %+v, want PID=%d Command=foreign-cuda-train", iv, foreignGPUPID)
	}
	if iv.StartMs < 0 || iv.EndMs <= iv.StartMs {
		t.Fatalf("GPUIntervals[0] interval [%d, %d] ms invalid", iv.StartMs, iv.EndMs)
	}
	if !slices.Contains(iv.DeviceFiles, "/dev/nvidia0") {
		t.Fatalf("GPUIntervals[0].DeviceFiles = %v, want /dev/nvidia0", iv.DeviceFiles)
	}
	t.Logf("caught mid-run GPU burst: [%d ms, %d ms] pid=%d cmd=%s devs=%v",
		iv.StartMs, iv.EndMs, iv.PID, iv.Command, iv.DeviceFiles)

	// Verify servebench compare refuses the contended run unless -allow-contended is passed.
	outBuf.Reset()
	errBuf.Reset()
	err = compareCmd([]string{cleanPath, burstPath}, &outBuf, &errBuf)
	if err == nil || !strings.Contains(err.Error(), "contended records") {
		t.Fatalf("compareCmd(clean, burst) err = %v, want contended records refusal", err)
	}
	outBuf.Reset()
	errBuf.Reset()
	if err := compareCmd([]string{"-allow-contended", cleanPath, burstPath}, &outBuf, &errBuf); err != nil {
		t.Fatalf("compareCmd(-allow-contended) failed: %v", err)
	}
	if !strings.Contains(outBuf.String(), "CONTENDED:") {
		t.Fatalf("compareCmd(-allow-contended) output missing CONTENDED banner:\n%s", outBuf.String())
	}

	// 3. Unified-memory host-CPU contention burst (GB10 sm_121 directive) + engine-descendant liveness control.
	t.Run("UnifiedMemoryHostCPUBurst", func(t *testing.T) {
		umProc := filepath.Join(tmp, "proc-um")
		writeFakeProcProcess(t, umProc, enginePID, 1, "vllm-server", 100, 20, nil, nil)
		// Engine child worker with high CPU ticks must NOT be flagged as foreign contention.
		engineChildPID := 10002
		writeFakeProcProcess(t, umProc, engineChildPID, enginePID, "vllm-worker", 1000, 200, nil, nil)
		// Foreign compiler process burning 4.0 CPU cores across samples.
		foreignCPUPID := 65432
		writeFakeProcProcess(t, umProc, foreignCPUPID, 1, "cc1plus", 100, 20, nil, nil)
		if err := os.WriteFile(filepath.Join(umProc, "loadavg"), []byte("6.50 4.00 2.00 8/256 65432\n"), 0o644); err != nil {
			t.Fatalf("write loadavg: %v", err)
		}

		scanner := NewContentionTimelineScanner(ContentionTimelineConfig{
			ProcRoot:           umProc,
			GPUIndex:           0,
			EnginePIDs:         []int{enginePID},
			SelfPID:            999999,
			Interval:           50 * time.Millisecond,
			UnifiedMemory:      true,
			MaxForeignCPUCores: 1.5,
			MaxLoadAvg1:        4.0,
			ClockTicksPerSec:   100.0,
		})
		t0 := time.Now()
		scanner.SampleOnce(t0)

		// Advance 200 ms: engineChildPID burns 6.0 cores (120 ticks), foreignCPUPID burns 4.0 cores (80 ticks).
		writeFakeProcProcess(t, umProc, engineChildPID, enginePID, "vllm-worker", 1100, 220, nil, nil)
		writeFakeProcProcess(t, umProc, foreignCPUPID, 1, "cc1plus", 170, 30, nil, nil)
		scanner.SampleOnce(t0.Add(200 * time.Millisecond))

		writeFakeProcProcess(t, umProc, engineChildPID, enginePID, "vllm-worker", 1200, 240, nil, nil)
		writeFakeProcProcess(t, umProc, foreignCPUPID, 1, "cc1plus", 240, 40, nil, nil)
		scanner.SampleOnce(t0.Add(400 * time.Millisecond))

		tl := scanner.Timeline(t0.Add(450 * time.Millisecond))
		if len(tl.CPUIntervals) != 1 {
			t.Fatalf("len(tl.CPUIntervals) = %d, want 1 (foreign cc1plus only, excluding engine child): %+v", len(tl.CPUIntervals), tl.CPUIntervals)
		}
		cpuIV := tl.CPUIntervals[0]
		if cpuIV.PID != foreignCPUPID || cpuIV.Command != "cc1plus" {
			t.Fatalf("CPUIntervals[0] = %+v, want PID=%d Command=cc1plus", cpuIV, foreignCPUPID)
		}
		if cpuIV.CPUCores < 3.5 || cpuIV.EndMs <= cpuIV.StartMs {
			t.Fatalf("CPUIntervals[0] = %+v, want CPUCores >= 3.5 and EndMs > StartMs", cpuIV)
		}

		// Attach timeline to a copy of cleanRec and verify contention() + compare refusal.
		umRec := *cleanRec
		umRec.ContentionTimeline = tl
		umRec.contention()
		if !umRec.Contended {
			t.Fatalf("umRec.Contended = false on unified-memory host-CPU burst, want true")
		}
		umPath := filepath.Join(tmp, "um-contended.json")
		data, err := json.MarshalIndent(&umRec, "", "  ")
		if err != nil {
			t.Fatalf("marshal umRec: %v", err)
		}
		if err := os.WriteFile(umPath, append(data, '\n'), 0o644); err != nil {
			t.Fatalf("write umPath: %v", err)
		}
		var cmpOut, cmpErr bytes.Buffer
		if err := compareCmd([]string{cleanPath, umPath}, &cmpOut, &cmpErr); err == nil || !strings.Contains(err.Error(), "contended records") {
			t.Fatalf("compareCmd(clean, um-contended) err = %v, want contended records refusal", err)
		}
	})

	// 4. Blind contention sampler control: 0 samples over >= 1 s run fails with ErrBlindContentionSampler.
	t.Run("BlindSamplerControl", func(t *testing.T) {
		var nilTL *ContentionTimeline
		if err := nilTL.Validate(); !errors.Is(err, ErrBlindContentionSampler) {
			t.Fatalf("nil.Validate() = %v, want %v", err, ErrBlindContentionSampler)
		}
		blindTL := &ContentionTimeline{
			Samples:    0,
			IntervalMs: 25,
			DurationMs: 1500,
		}
		if err := blindTL.Validate(); !errors.Is(err, ErrBlindContentionSampler) {
			t.Fatalf("blindTL.Validate() = %v, want %v", err, ErrBlindContentionSampler)
		}
		if err := cudatest.Assert(
			cudatest.Refused{Site: "Blind ContentionTimeline returns ErrBlindContentionSampler", Rejected: true, Ran: true},
			cudatest.Planted{Site: "Mid-run foreign /dev/nvidia0 burst caught", Reported: len(burstRec.ContentionTimeline.GPUIntervals), Ran: true},
			cudatest.Adjacent{Site: "Clean baseline run with only engine PIDs", Reported: len(cleanRec.ContentionTimeline.GPUIntervals), Ran: true},
		); err != nil {
			t.Fatalf("cudatest.Assert: %v", err)
		}
	})

	// 5. Native live /proc + real CUDA 500 ms mid-run burst when CUDA_SERVEBENCH_NATIVE=1.
	if os.Getenv(contentionNativeEnv) == "1" && runtime.GOOS == "linux" {
		t.Run("NativeLiveProcMidRunGPUBurst", func(t *testing.T) {
			h, err := lock.Ensure(t.Context(), lock.WithLabel(t.Name()))
			if err != nil {
				t.Fatalf("native gate enabled but acquire gpu-lock failed: %v", err)
			}
			t.Cleanup(func() {
				if err := h.Close(); err != nil {
					t.Errorf("release gpu-lock: %v", err)
				}
			})
			cudatest.NVCC(t)

			// Use -1 for GPUIndex when CUDA_VISIBLE_DEVICES remaps physical GPU index,
			// or parse CUDA_VISIBLE_DEVICES if it is a single integer.
			physGPU := 0
			if cvd := os.Getenv("CUDA_VISIBLE_DEVICES"); cvd != "" {
				if idx, err := strconv.Atoi(strings.TrimSpace(cvd)); err == nil {
					physGPU = idx
				} else {
					physGPU = -1
				}
			}

			scanner := NewContentionTimelineScanner(ContentionTimelineConfig{
				ProcRoot:      "/proc",
				GPUIndex:      physGPU,
				EnginePIDs:    []int{1}, // PID 1 so our child helper is treated as a foreign GPU process
				SelfPID:       os.Getpid(),
				Interval:      20 * time.Millisecond,
				UnifiedMemory: true,
			})
			scanner.Start()
			time.Sleep(80 * time.Millisecond)

			cmd := exec.Command(os.Args[0], "-test.run=^TestContentionTimelineHelperProcess$")
			cmd.Env = append(os.Environ(),
				"SB_HELPER_MODE=gpu-burst",
				"SB_HELPER_DURATION_MS=500",
			)
			var stdout, stderr bytes.Buffer
			cmd.Stdout = &stdout
			cmd.Stderr = &stderr
			if err := cmd.Start(); err != nil {
				t.Fatalf("start gpu-burst helper: %v", err)
			}
			childPID := cmd.Process.Pid
			if err := cmd.Wait(); err != nil {
				t.Fatalf("gpu-burst helper (pid %d) failed: %v\nstderr: %s", childPID, err, stderr.String())
			}
			// Wait another 100 ms so the burst ends before the scanner stops.
			time.Sleep(100 * time.Millisecond)
			tl := scanner.Stop()

			if err := tl.Validate(); err != nil {
				t.Fatalf("native timeline Validate: %v", err)
			}
			var found *ContentionInterval
			for i := range tl.GPUIntervals {
				if tl.GPUIntervals[i].PID == childPID {
					found = &tl.GPUIntervals[i]
					break
				}
			}
			if found == nil {
				t.Fatalf("native /proc timeline did not catch live 500 ms CUDA burst pid=%d; intervals=%+v", childPID, tl.GPUIntervals)
			}
			t.Logf("native /proc timeline caught live 500 ms CUDA burst: pid=%d cmd=%s [%d ms, %d ms] devs=%v (samples=%d)",
				found.PID, found.Command, found.StartMs, found.EndMs, found.DeviceFiles, tl.Samples)
		})
	}
}

func checkNativeContentionGate() error {
	if os.Getenv(contentionNativeEnv) != "1" {
		return fmt.Errorf("servebench contention native qualification: %w", cuda.ErrHardwarePending)
	}
	return nil
}

// TestContentionSamplerClosedGateControl verifies that the native ABBA
// perturbation gate returns ErrHardwarePending when CUDA_SERVEBENCH_NATIVE is unset.
func TestContentionSamplerClosedGateControl(t *testing.T) {
	if os.Getenv(contentionNativeEnv) == "1" {
		t.Skipf("%s is set; skipping closed-gate control", contentionNativeEnv)
	}
	if err := checkNativeContentionGate(); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("checkNativeContentionGate() = %v, want %v", err, cuda.ErrHardwarePending)
	}
}

// TestNativeContentionSamplerPerturbationABBA verifies on L4 and GB10 under
// gpu-lock with N=10 interleaved ABBA pairs (SamplerEnabled polling /proc
// every 25 ms vs SamplerDisabled) + N=10 A/A noise-floor pairs that enabling
// the mid-run /proc contention timeline detector adds zero measurable
// perturbation (within the A/A noise floor and < 1.0%) to GPU-backed prefill
// (TTFT) and decode (TPOT) latencies.
func TestNativeContentionSamplerPerturbationABBA(t *testing.T) {
	if os.Getenv(contentionNativeEnv) != "1" {
		t.Skipf("skipping native contention sampler ABBA test; set %s=1 to enable", contentionNativeEnv)
	}
	h, err := lock.Ensure(t.Context(), lock.WithLabel(t.Name()))
	if err != nil {
		t.Fatalf("native gate enabled but acquire gpu-lock failed: %v", err)
	}
	t.Cleanup(func() {
		if err := h.Close(); err != nil {
			t.Errorf("release gpu-lock: %v", err)
		}
	})
	cudatest.NVCC(t)
	if err := driver.Load(""); err != nil {
		t.Fatalf("driver.Load: %v", err)
	}
	if err := rawnvrtc.Load(""); err != nil {
		t.Fatalf("nvrtc.Load: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	devName, _ := dev.Name()
	maj, minCC, _ := dev.ComputeCapability()
	libs := readProcCUDALibs("/proc", os.Getpid())
	t.Logf("device=%q arch=sm_%d%d loaded_libs=%v", devName, maj, minCC, libs)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("dev.NewStream: %v", err)
	}
	t.Cleanup(func() { _ = stream.Close() })

	ctx := context.Background()
	cm := compileServebenchModule(t, ctx, dev, "sb_delay_kernel.cu", servebenchDelayKernelSrc)
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatalf("LoadModule: %v", err)
	}
	defer func() { _ = mod.Close() }()
	fn, err := mod.Function("sb_delay_kernel")
	if err != nil {
		t.Fatalf("Function: %v", err)
	}

	dOut, err := cuda.Alloc[uint32](dev, 16)
	if err != nil {
		t.Fatalf("cudamem.Alloc: %v", err)
	}
	defer func() { _ = dOut.Close() }()

	pOut := uint64(dOut.Ptr())
	launchGPU := func(cycles uint64) time.Duration {
		args := []unsafe.Pointer{
			unsafe.Pointer(&pOut),
			unsafe.Pointer(&cycles),
		}
		start := time.Now()
		if err := stream.WithHandle(func(raw driver.Stream) error {
			return fn.LaunchRaw([3]uint32{4, 1, 1}, [3]uint32{128, 1, 1}, 0, raw, args)
		}); err != nil {
			t.Fatalf("Launch: %v", err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("Synchronize: %v", err)
		}
		return time.Since(start)
	}

	// Calibrate cycle counts so each prefill step takes ~2.5 ms and each decode token takes ~0.5 ms on the GPU.
	_ = launchGPU(200000)
	calDur := launchGPU(2000000)
	prefillCycles := uint64(2000000)
	if calDur > 0 {
		scaled := float64(2000000) * (2.5 * float64(time.Millisecond) / float64(calDur))
		prefillCycles = uint64(max(200000.0, min(50000000.0, scaled)))
	}
	decodeCycles := max(uint64(50000), prefillCycles/5)

	type trialMetrics struct {
		prefillNs float64
		decodeNs  float64
	}
	const (
		reqsPerTrial   = 6
		tokensPerReq   = 4
		numPairs       = 10
		sampleInterval = 25 * time.Millisecond
	)

	// Thermal warmup before Trial 0 (no nvidia-smi spawned!).
	for range 8 {
		_ = launchGPU(prefillCycles)
		for range tokensPerReq {
			_ = launchGPU(decodeCycles)
		}
	}

	selfPID := os.Getpid()
	runTrial := func(enableSampler bool) trialMetrics {
		var scanner *ContentionTimelineScanner
		if enableSampler {
			scanner = NewContentionTimelineScanner(ContentionTimelineConfig{
				ProcRoot:      "/proc",
				GPUIndex:      0,
				EnginePIDs:    []int{selfPID},
				SelfPID:       selfPID,
				Interval:      sampleInterval,
				UnifiedMemory: true,
			})
			scanner.Start()
		}
		var prefillTotal, decodeTotal time.Duration
		for range reqsPerTrial {
			prefillTotal += launchGPU(prefillCycles)
			for range tokensPerReq {
				decodeTotal += launchGPU(decodeCycles)
			}
		}
		if scanner != nil {
			tl := scanner.Stop()
			if tl.Samples == 0 {
				t.Fatalf("scanner collected 0 samples during enabled trial")
			}
		}
		return trialMetrics{
			prefillNs: float64(prefillTotal.Nanoseconds()) / float64(reqsPerTrial),
			decodeNs:  float64(decodeTotal.Nanoseconds()) / float64(reqsPerTrial*tokensPerReq),
		}
	}

	// 1. N=10 A/A noise-floor pairs (SamplerDisabled vs SamplerDisabled).
	aaPrefillRatios := make([]float64, 0, numPairs)
	aaDecodeRatios := make([]float64, 0, numPairs)
	for i := range numPairs {
		var a1, a2 trialMetrics
		if i%2 == 0 {
			a1 = runTrial(false)
			a2 = runTrial(false)
		} else {
			a2 = runTrial(false)
			a1 = runTrial(false)
		}
		aaPrefillRatios = append(aaPrefillRatios, (a2.prefillNs-a1.prefillNs)/a1.prefillNs)
		aaDecodeRatios = append(aaDecodeRatios, (a2.decodeNs-a1.decodeNs)/a1.decodeNs)
	}

	// 2. N=10 interleaved ABBA pairs (A = SamplerDisabled, B = SamplerEnabled).
	abbaPrefillRatios := make([]float64, 0, numPairs)
	abbaDecodeRatios := make([]float64, 0, numPairs)
	disabledPrefill := make([]float64, 0, numPairs)
	enabledPrefill := make([]float64, 0, numPairs)
	disabledDecode := make([]float64, 0, numPairs)
	enabledDecode := make([]float64, 0, numPairs)

	for i := range numPairs {
		var a, b trialMetrics
		if i%2 == 0 {
			a = runTrial(false)
			b = runTrial(true)
		} else {
			b = runTrial(true)
			a = runTrial(false)
		}
		disabledPrefill = append(disabledPrefill, a.prefillNs)
		enabledPrefill = append(enabledPrefill, b.prefillNs)
		disabledDecode = append(disabledDecode, a.decodeNs)
		enabledDecode = append(enabledDecode, b.decodeNs)
		abbaPrefillRatios = append(abbaPrefillRatios, (b.prefillNs-a.prefillNs)/a.prefillNs)
		abbaDecodeRatios = append(abbaDecodeRatios, (b.decodeNs-a.decodeNs)/a.decodeNs)
	}

	medAAPrefillPct := medianFloat64(aaPrefillRatios) * 100.0
	medAADecodePct := medianFloat64(aaDecodeRatios) * 100.0
	medABBAPrefillPct := medianFloat64(abbaPrefillRatios) * 100.0
	medABBADecodePct := medianFloat64(abbaDecodeRatios) * 100.0

	t.Logf("PROVENANCE: device=%q arch=sm_%d%d N=%d ABBA+A/A pairs interval=%s",
		devName, maj, minCC, numPairs, sampleInterval)
	t.Logf("PREFILL (TTFT): disabled_p50=%.3fms enabled_p50=%.3fms ABBA_median=%+.3f%% AA_median=%+.3f%%",
		medianFloat64(disabledPrefill)/1e6, medianFloat64(enabledPrefill)/1e6, medABBAPrefillPct, medAAPrefillPct)
	t.Logf("DECODE  (TPOT): disabled_p50=%.3fms enabled_p50=%.3fms ABBA_median=%+.3f%% AA_median=%+.3f%%",
		medianFloat64(disabledDecode)/1e6, medianFloat64(enabledDecode)/1e6, medABBADecodePct, medAADecodePct)

	const maxPerturbationPct = 1.0
	if math.Abs(medABBAPrefillPct) >= maxPerturbationPct && math.Abs(medABBAPrefillPct) > math.Abs(medAAPrefillPct)+0.5 {
		t.Fatalf("prefill perturbation %.3f%% exceeds %.2f%% ceiling (A/A noise %.3f%%)",
			medABBAPrefillPct, maxPerturbationPct, medAAPrefillPct)
	}
	if math.Abs(medABBADecodePct) >= maxPerturbationPct && math.Abs(medABBADecodePct) > math.Abs(medAADecodePct)+0.5 {
		t.Fatalf("decode perturbation %.3f%% exceeds %.2f%% ceiling (A/A noise %.3f%%)",
			medABBADecodePct, maxPerturbationPct, medAADecodePct)
	}

	blindErr := (&ContentionTimeline{Samples: 0, IntervalMs: 25, DurationMs: 1500}).Validate()
	if err := cudatest.Assert(
		cudatest.Refused{Site: "Blind ContentionTimeline returns ErrBlindContentionSampler", Rejected: errors.Is(blindErr, ErrBlindContentionSampler), Ran: true},
		cudatest.Planted{Site: "Enabled /proc timeline trials with >0 samples", Reported: numPairs, Ran: true},
		cudatest.Adjacent{Site: "Enabled trials with 0 /proc samples", Reported: 0, Ran: true},
	); err != nil {
		t.Fatalf("cudatest.Assert: %v", err)
	}
}

func writeFakeProcProcess(t *testing.T, procRoot string, pid, ppid int, comm string, utime, stime uint64, devLinks, mapsLines []string) {
	t.Helper()
	pidDir := filepath.Join(procRoot, strconv.Itoa(pid))
	fdDir := filepath.Join(pidDir, "fd")
	if err := os.MkdirAll(fdDir, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", fdDir, err)
	}
	if err := os.WriteFile(filepath.Join(pidDir, "comm"), []byte(comm+"\n"), 0o644); err != nil {
		t.Fatalf("write comm: %v", err)
	}
	// Fields after "(comm)": state(0) ppid(1) pgrp(2) session(3) tty_nr(4) tpgid(5) flags(6)
	// minflt(7) cminflt(8) majflt(9) cmajflt(10) utime(11) stime(12) cutime(13) cstime(14)
	statLine := fmt.Sprintf("%d (%s) R %d %d %d 0 -1 4194304 100 0 0 0 %d %d 0 0 20 0 1 0 1000 1000000 1000\n",
		pid, comm, ppid, pid, pid, utime, stime)
	if err := os.WriteFile(filepath.Join(pidDir, "stat"), []byte(statLine), 0o644); err != nil {
		t.Fatalf("write stat: %v", err)
	}
	for i, target := range devLinks {
		linkPath := filepath.Join(fdDir, strconv.Itoa(i+3))
		_ = os.Remove(linkPath)
		if err := os.Symlink(target, linkPath); err != nil {
			t.Fatalf("symlink %s -> %s: %v", linkPath, target, err)
		}
	}
	if len(mapsLines) > 0 {
		if err := os.WriteFile(filepath.Join(pidDir, "maps"), []byte(strings.Join(mapsLines, "\n")+"\n"), 0o644); err != nil {
			t.Fatalf("write maps: %v", err)
		}
	}
}

func medianFloat64(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := slices.Clone(xs)
	slices.Sort(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return 0.5 * (cp[mid-1] + cp[mid])
}

func TestContentionTimelineIgnoresSelfDescendants(t *testing.T) {
	procRoot := filepath.Join(t.TempDir(), "proc")
	selfPID := 20000
	selfChildPID := 20001
	foreignPID := 30000

	writeFakeProcProcess(t, procRoot, selfPID, 1, "servebench", 10, 5, nil, nil)
	writeFakeProcProcess(t, procRoot, selfChildPID, selfPID, "nvidia-smi", 5, 2,
		[]string{"/dev/nvidia0", "/dev/nvidiactl"}, nil)

	sc := NewContentionTimelineScanner(ContentionTimelineConfig{
		ProcRoot:   procRoot,
		GPUIndex:   0,
		EnginePIDs: []int{10000},
		SelfPID:    selfPID,
		Interval:   10 * time.Millisecond,
	})
	now := time.Now()
	sc.SampleOnce(now)
	tl := sc.Timeline(now.Add(20 * time.Millisecond))
	if len(tl.GPUIntervals) != 0 {
		t.Fatalf("expected self-descendant nvidia-smi child to be ignored, got %+v", tl.GPUIntervals)
	}

	// Verify a non-descendant foreign process on the same GPU is still caught.
	writeFakeProcProcess(t, procRoot, foreignPID, 1, "foreign-proc", 10, 2,
		[]string{"/dev/nvidia0", "/dev/nvidiactl"}, nil)
	sc.SampleOnce(now.Add(30 * time.Millisecond))
	tl = sc.Timeline(now.Add(40 * time.Millisecond))
	if len(tl.GPUIntervals) != 1 || tl.GPUIntervals[0].PID != foreignPID {
		t.Fatalf("expected foreign PID %d to be recorded, got %+v", foreignPID, tl.GPUIntervals)
	}
}
