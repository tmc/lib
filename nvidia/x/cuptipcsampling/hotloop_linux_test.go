//go:build linux

package cuptipcsampling_test

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"runtime"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cuptipcsampling"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// hotLoopEnv gates the hot-loop positive control.
const hotLoopEnv = "CUPTI_PC_HOTLOOP_TEST"

const (
	hotLoopKernel = "pc_hot_loop"
	hotLoopGrid   = 48
	hotLoopBlock  = 128
	hotLoopIters  = 1 << 23
	hotLoopPeriod = 20
)

// hotLoopSource is one kernel that spends its whole run in one loop of
// dependent FMAs, so every warp is in that loop whenever it is sampled.
const hotLoopSource = `
extern "C" __global__ void pc_hot_loop(const float *__restrict__ in,
                                       float *__restrict__ out, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = in[i];
  for (int k = 0; k < iters; ++k) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      x = __fmaf_rn(x, 1.0000001f, 1e-7f);
    }
  }
  out[i] = x;
}
`

// A hotLoopArm is one sampled launch of the hot loop.
type hotLoopArm struct {
	Iters  int32   `json:"iters"`
	Period uint32  `json:"period"`
	Secs   float64 `json:"seconds"`

	Total   uint64 `json:"total_samples"`
	Dropped uint64 `json:"dropped_samples"`
	NonUser uint64 `json:"non_user_samples"`
	Full    uint64 `json:"hardware_buffer_full"`

	PCRecords   int    `json:"pc_records"`
	DistinctPCs int    `json:"distinct_pcs"`
	Named       uint64 `json:"samples_in_hot_loop"` // samples on PCs named hotLoopKernel
	Other       uint64 `json:"samples_elsewhere"`   // samples on PCs with any other name
	BadOffset   int    `json:"pcs_outside_function"`
	MaxOffset   uint64 `json:"max_pc_offset"`

	// ImpliedHz is the clock rate at which every warp sampled once per
	// period would give Named samples in Secs.
	ImpliedHz float64 `json:"implied_hz"`
}

// hotLoopReport is the run state and results of one hot-loop control.
type hotLoopReport struct {
	CUPTIVersion  uint32            `json:"cupti_version"`
	DriverVersion int               `json:"driver_version"`
	NVRTCVersion  string            `json:"nvrtc_version"`
	Libraries     map[string]string `json:"libraries"`
	Arch          string            `json:"arch"`
	Load          string            `json:"load"`
	FunctionBytes uint64            `json:"function_bytes"` // 0 when unknown
	Warps         int               `json:"warps"`
	Arms          []hotLoopArm      `json:"arms"`
}

// TestNativeHotLoopUserPCs is the positive control for a CUPTI and driver
// pairing: a kernel that does nothing but one loop must come back as user
// samples on PCs inside that kernel, in an amount that follows the sampling
// period and the run time.
//
// It samples three launches: the base, twice the iterations, and twice the
// period. Samples are taken per warp once per period, so the second must
// hold about twice the base's samples and the third about half. A capture
// that reports samples but no user PCs fails here, whatever its totals.
func TestNativeHotLoopUserPCs(t *testing.T) { testHotLoopUserPCs(t, nvrtcx.OutputCUBIN) }

// TestNativeHotLoopUserPCsPTX is [TestNativeHotLoopUserPCs] with the module
// loaded as PTX, so the code CUPTI must attribute samples to is the code the
// driver's JIT produced, not an image the test handed over. Run it in its
// own process: it loads a module, and the package documentation says why
// that must precede the first sampling configuration.
func TestNativeHotLoopUserPCsPTX(t *testing.T) { testHotLoopUserPCs(t, nvrtcx.OutputPTX) }

func testHotLoopUserPCs(t *testing.T, load nvrtcx.OutputKind) {
	if os.Getenv(hotLoopEnv) != "1" {
		t.Skipf("%s=1 required: needs an NVIDIA GPU with CUPTI PC sampling and NVRTC", hotLoopEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock: %v", hotLoopEnv, err)
	}
	report, err := runHotLoop(load)
	if data, jerr := json.Marshal(report); jerr == nil {
		t.Logf("hot loop report: %s", data)
	}
	if err != nil {
		t.Fatal(err)
	}
	for i, a := range report.Arms {
		if a.Dropped != 0 || a.Full != 0 {
			t.Errorf("arm %d: dropped %d samples, hardware buffer full %d; the counts below are not a rate", i, a.Dropped, a.Full)
		}
		if a.Named == 0 || a.PCRecords == 0 {
			t.Errorf("arm %d: no user PCs in %s: total=%d non-user=%d dropped=%d pc records=%d", i, hotLoopKernel, a.Total, a.NonUser, a.Dropped, a.PCRecords)
			continue
		}
		if user := a.Named + a.Other; a.Other*100 > user {
			t.Errorf("arm %d: %d of %d user samples are outside %s", i, a.Other, user, hotLoopKernel)
		}
		if a.BadOffset != 0 {
			t.Errorf("arm %d: %d PCs lie outside the %d-byte function (max offset %#x)", i, a.BadOffset, report.FunctionBytes, a.MaxOffset)
		}
		if a.NonUser*10 > a.Total {
			t.Errorf("arm %d: %d of %d samples are non-user, with nothing but %s running", i, a.NonUser, a.Total, hotLoopKernel)
		}
		// A GPU core clock is of order 1 GHz. This bound is two decades
		// wide: it catches a count that is not a per-warp, per-period
		// sample, not a few percent of error.
		if a.ImpliedHz < 1e8 || a.ImpliedHz > 1e10 {
			t.Errorf("arm %d: %d samples in %.3fs over %d warps at 2^%d cycles implies a %.3g Hz clock", i, a.Named, a.Secs, report.Warps, a.Period, a.ImpliedHz)
		}
	}
	if t.Failed() || len(report.Arms) != 3 {
		return
	}
	base, long, sparse := report.Arms[0], report.Arms[1], report.Arms[2]
	if r := float64(long.Named) / float64(base.Named); r < 1.7 || r > 2.3 {
		t.Errorf("doubling iterations scaled samples by %.3f (%d to %d), want about 2", r, base.Named, long.Named)
	}
	if r := float64(sparse.Named) / float64(base.Named); r < 0.42 || r > 0.58 {
		t.Errorf("doubling the period scaled samples by %.3f (%d to %d), want about 0.5", r, base.Named, sparse.Named)
	}
}

func runHotLoop(load nvrtcx.OutputKind) (*hotLoopReport, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	report := &hotLoopReport{Load: map[nvrtcx.OutputKind]string{nvrtcx.OutputCUBIN: "cubin", nvrtcx.OutputPTX: "ptx"}[load], Warps: hotLoopGrid * hotLoopBlock / 32}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return report, fmt.Errorf("open device: %w", err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return report, err
	}
	report.Arch = fmt.Sprintf("sm_%d%d", major, minor)
	cuCtx, err := dev.PrimaryContext()
	if err != nil {
		return report, fmt.Errorf("retain primary context: %w", err)
	}
	defer cuCtx.Release()
	ctxHandle := driver.Context(cuCtx.Raw())

	if report.DriverVersion, err = driver.DriverGetVersion(); err != nil {
		return report, err
	}
	if report.CUPTIVersion, err = cupti.GetVersion(); err != nil {
		return report, err
	}
	compiled, err := nvrtcx.Compile(hotLoopSource,
		nvrtcx.WithName("hotloop.cu"),
		nvrtcx.WithFlag("--gpu-architecture="+report.Arch),
		nvrtcx.WithNoCache())
	if err != nil {
		return report, fmt.Errorf("compile: %w", err)
	}
	if nmajor, nminor, err := nvrtc.Version(); err == nil {
		report.NVRTCVersion = fmt.Sprintf("%d.%d", nmajor, nminor)
	}
	// Only a CUBIN load runs the image whose symbol table is in hand; the
	// driver's JIT may lay PTX out differently, so its size stays unknown.
	if load == nvrtcx.OutputCUBIN {
		if report.FunctionBytes, err = cubinFunctionSize(compiled.CUBIN(), hotLoopKernel); err != nil {
			return report, err
		}
	}
	// Every module is loaded before sampling is first configured on the
	// context; see the package documentation.
	mod, _, err := compiled.LoadOwnedOutput(dev, load)
	if err != nil {
		return report, fmt.Errorf("load module: %w", err)
	}
	defer mod.Close()
	fn, err := mod.Function(hotLoopKernel)
	if err != nil {
		return report, err
	}
	stream, err := dev.NewStream()
	if err != nil {
		return report, err
	}
	threads := hotLoopGrid * hotLoopBlock
	in, err := cudamem.Alloc[float32](dev, threads)
	if err != nil {
		return report, err
	}
	defer in.Free()
	out, err := cudamem.Alloc[float32](dev, threads)
	if err != nil {
		return report, err
	}
	defer out.Free()
	launch := func(iters int32) error {
		if err := cudalaunch.OwnedKernel(fn).Grid(hotLoopGrid, 1, 1).Block(hotLoopBlock, 1, 1).On(stream).Launch(in, out, iters); err != nil {
			return err
		}
		return stream.Synchronize(context.Background())
	}
	// One unsampled launch, so no sampled arm pays for first-launch setup.
	if err := launch(1); err != nil {
		return report, fmt.Errorf("warm launch: %w", err)
	}

	inv, err := readInventory(ctxHandle)
	// CUPTI opens libnvperf_host on first use, so the mapped files are read
	// only after a CUPTI call that needs it.
	report.Libraries = mappedLibraries("libcuda.so", "libcupti.so", "libnvperf_host.so", "libnvrtc.so")
	if err != nil {
		return report, fmt.Errorf("query stall reasons: %w", err)
	}
	for _, arm := range []hotLoopArm{
		{Iters: hotLoopIters, Period: hotLoopPeriod},
		{Iters: 2 * hotLoopIters, Period: hotLoopPeriod},
		{Iters: hotLoopIters, Period: hotLoopPeriod + 1},
	} {
		err := sampleHotLoop(ctxHandle, inv, &arm, report, launch)
		report.Arms = append(report.Arms, arm)
		if err != nil {
			return report, fmt.Errorf("arm iters=%d period=%d: %w", arm.Iters, arm.Period, err)
		}
	}
	return report, nil
}

func sampleHotLoop(ctx driver.Context, inv cuptipcsampling.ReasonInventory, arm *hotLoopArm, report *hotLoopReport, launch func(int32) error) error {
	config := cuptipcsampling.Config{
		Period: arm.Period, WorkerSleepMS: 10,
		MaxReasons:   len(inv.Reasons),
		ScratchBytes: 8 << 20, HardwareBytes: 8 << 20, MaxNativeBytes: 64 << 20,
		PCsPerBuffer: 512, MaxOutputBytes: 8 << 20, MaxReads: 1 << 12,
		MaxNames: 4096, MaxNameBytes: 256, MaxTotalNameBytes: 4096 * 256,
	}
	for _, r := range inv.Reasons {
		config.ReasonIDs = append(config.ReasonIDs, r.Index)
	}
	session, err := cuptipcsampling.Start(ctx, config)
	if err != nil {
		if session != nil {
			err = errors.Join(err, session.Close())
		}
		return fmt.Errorf("start pc sampling: %w", err)
	}
	distinct := map[uint64]bool{}
	collect := func(b cuptipcsampling.Batch) {
		arm.Total += b.TotalSamples
		arm.Dropped += b.DroppedSamples
		arm.NonUser += b.NonUserSamples
		arm.Full += uint64(b.HardwareBufferFull)
		for _, pc := range b.PCs {
			arm.PCRecords++
			var n uint64
			for _, r := range pc.Reasons {
				// Each reason is reported twice, once as the warps stalled
				// for it and once as the subset that also did not issue.
				if name := inv.Lookup(r.Index); name != "" && !strings.HasSuffix(name, "_not_issued") {
					n += uint64(r.Samples)
				}
			}
			if pc.Name != hotLoopKernel {
				arm.Other += n
				continue
			}
			arm.Named += n
			distinct[pc.Offset] = true
			arm.MaxOffset = max(arm.MaxOffset, pc.Offset)
			if (report.FunctionBytes != 0 && pc.Offset >= report.FunctionBytes) || pc.Offset%4 != 0 {
				arm.BadOffset++
			}
		}
	}
	start := time.Now()
	workErr := launch(arm.Iters)
	arm.Secs = time.Since(start).Seconds()
	for workErr == nil {
		var b cuptipcsampling.Batch
		if b, workErr = session.Read(); workErr != nil {
			break
		}
		if b.Valid {
			collect(b)
		}
		if b.RemainingPCs == 0 {
			break
		}
	}
	closeErr := session.Close()
	if final, ok := session.Final(); ok && final.Valid {
		collect(final)
	}
	arm.DistinctPCs = len(distinct)
	if arm.Secs > 0 {
		arm.ImpliedHz = float64(arm.Named) * float64(uint64(1)<<arm.Period) / (float64(report.Warps) * arm.Secs)
	}
	return errors.Join(workErr, closeErr)
}

// cubinFunctionSize returns the size in bytes of a function symbol in a cubin.
func cubinFunctionSize(cubin []byte, name string) (uint64, error) {
	f, err := elf.NewFile(bytes.NewReader(cubin))
	if err != nil {
		return 0, fmt.Errorf("parse cubin: %w", err)
	}
	syms, err := f.Symbols()
	if err != nil {
		return 0, fmt.Errorf("read cubin symbols: %w", err)
	}
	for _, s := range syms {
		if s.Name == name && elf.ST_TYPE(s.Info) == elf.STT_FUNC && s.Size > 0 {
			return s.Size, nil
		}
	}
	return 0, fmt.Errorf("cubin has no function symbol %s", name)
}

// mappedLibraries returns, for each library name prefix, the files this
// process has mapped whose base name starts with it.
func mappedLibraries(prefixes ...string) map[string]string {
	maps, err := os.ReadFile("/proc/self/maps")
	if err != nil {
		return nil
	}
	found := map[string]map[string]bool{}
	for _, line := range strings.Split(string(maps), "\n") {
		i := strings.IndexByte(line, '/')
		if i < 0 {
			continue
		}
		path := line[i:]
		base := path[strings.LastIndexByte(path, '/')+1:]
		for _, p := range prefixes {
			if strings.HasPrefix(base, p) {
				if found[p] == nil {
					found[p] = map[string]bool{}
				}
				found[p][path] = true
			}
		}
	}
	out := map[string]string{}
	for p, set := range found {
		paths := make([]string, 0, len(set))
		for path := range set {
			paths = append(paths, path)
		}
		sort.Strings(paths)
		out[p] = strings.Join(paths, " ")
	}
	return out
}

// TestNativeOtherContextIsUnsampled records what sampling one context says
// about work in another: nothing. It samples the primary context while the
// hot loop runs in a second context of the same process. On a GB10 with
// CUPTI 13.4 and 13.5 the phase counts no samples at all, user or non-user,
// and reports no error, so an empty capture is what sampling the wrong
// context looks like.
func TestNativeOtherContextIsUnsampled(t *testing.T) {
	if os.Getenv(hotLoopEnv) != "1" {
		t.Skipf("%s=1 required: needs an NVIDIA GPU with CUPTI PC sampling and NVRTC", hotLoopEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("%s=1 requires an inherited gpu-lock: %v", hotLoopEnv, err)
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	cuCtx, err := dev.PrimaryContext()
	if err != nil {
		t.Fatal(err)
	}
	defer cuCtx.Release()
	ctxHandle := driver.Context(cuCtx.Raw())
	compiled, err := nvrtcx.Compile(hotLoopSource,
		nvrtcx.WithName("hotloop.cu"),
		nvrtcx.WithFlag(fmt.Sprintf("--gpu-architecture=sm_%d%d", major, minor)),
		nvrtcx.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	inv, err := readInventory(ctxHandle)
	if err != nil {
		t.Fatal(err)
	}
	config := cuptipcsampling.Config{
		Period: hotLoopPeriod, WorkerSleepMS: 10,
		MaxReasons:   len(inv.Reasons),
		ScratchBytes: 8 << 20, HardwareBytes: 8 << 20, MaxNativeBytes: 64 << 20,
		PCsPerBuffer: 512, MaxOutputBytes: 8 << 20, MaxReads: 1 << 12,
		MaxNames: 4096, MaxNameBytes: 256, MaxTotalNameBytes: 4096 * 256,
	}
	for _, r := range inv.Reasons {
		config.ReasonIDs = append(config.ReasonIDs, r.Index)
	}
	var secs float64
	report, err := cuptipcsampling.CapturePhase(context.Background(), ctxHandle,
		cuptipcsampling.PhaseConfig{Config: config, Limits: cuptipcsampling.PhaseLimits{MaxBatches: 64, DrainTimeout: 10 * time.Second}},
		func() error { return nil },
		func(context.Context) (err error) {
			runtime.LockOSThread()
			defer runtime.UnlockOSThread()
			// The new context is pushed onto this thread; Close destroys it
			// with its module and memory, and pops it.
			second, err := driver.CtxCreateV4(nil, 0, dev.Raw())
			if err != nil {
				return fmt.Errorf("create second context: %w", err)
			}
			defer func() { err = errors.Join(err, second.Close()) }()
			mod, err := driver.ModuleLoadData(compiled.CUBIN())
			if err != nil {
				return fmt.Errorf("load module in second context: %w", err)
			}
			fn, err := mod.Function(hotLoopKernel)
			if err != nil {
				return err
			}
			threads := hotLoopGrid * hotLoopBlock
			in, err := driver.MemAlloc[float32](threads)
			if err != nil {
				return err
			}
			out, err := driver.MemAlloc[float32](threads)
			if err != nil {
				return err
			}
			start := time.Now()
			if err := cudalaunch.Kernel(fn).Grid(hotLoopGrid, 1, 1).Block(hotLoopBlock, 1, 1).Launch(in, out, int32(2*hotLoopIters)); err != nil {
				return err
			}
			err = driver.CtxSynchronize()
			secs = time.Since(start).Seconds()
			return err
		})
	t.Logf("phase: hot loop ran %.3fs in a second context; total=%d non-user=%d dropped=%d pc records=%d batches=%d cupti=%d libraries=%v err=%v",
		secs, report.TotalSamples, report.NonUserSamples, report.DroppedSamples, report.PCRecords, report.BatchesDrained,
		report.Info.CUPTIVersion, mappedLibraries("libcuda.so", "libcupti.so", "libnvperf_host.so"), err)
	if secs == 0 {
		t.Fatalf("the hot loop did not run: %v", err)
	}
	if report.PCRecords != 0 {
		t.Fatalf("%d PC records attributed to a context that ran nothing", report.PCRecords)
	}
	if err != nil {
		// Samples with no PC records must not come back as a capture.
		if report.TotalSamples != 0 && errors.Is(err, cuptipcsampling.ErrNoUserPCs) {
			return
		}
		t.Fatal(err)
	}
	if report.TotalSamples != 0 {
		t.Fatalf("CapturePhase returned %d samples with no PC records and no error", report.TotalSamples)
	}
}
