package graph_test

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvjitlink"
	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/graph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// deviceLaunchSource holds the kernels of the device graph launch probe.
// Every stamp is %globaltimer, in nanoseconds, read by thread 0.
//
// NVRTC may or may not declare the device runtime; DL_DECLARED says it
// does. DL_CDP adds classic dynamic-parallelism launches (<<<>>> from
// device code), which need the compiler's declarations.
const deviceLaunchSource = `
#ifdef DL_DECLARED
#define DL_EXEC(h) ((cudaGraphExec_t)(h))
#define DL_STREAM(s) ((cudaStream_t)(s))
#else
extern "C" __device__ int cudaGraphLaunch(void* exec, void* stream);
#define DL_EXEC(h) ((void*)(h))
#define DL_STREAM(s) ((void*)(s))
#endif
#define DL_TAIL 0x0100000000000000ull
#define DL_FIRE_AND_FORGET 0x0200000000000000ull
#define DL_TIMEOUT 200000000ull
#define DL_ERR_TIMEOUT 9999u

__device__ __forceinline__ unsigned long long dl_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// dl_child is the launched work: it stamps its arrival in rec[1 + i],
// where i = rec[0]++ is its arrival order.
extern "C" __global__ void dl_child(unsigned long long* rec, unsigned cap) {
  if (threadIdx.x == 0) {
    unsigned long long t = dl_now();
    unsigned long long i = atomicAdd(rec, 1ull);
    if (i < cap) rec[1 + i] = t;
  }
}

// dl_chain is dl_child that tail-launches its own graph until n have run.
extern "C" __global__ void dl_chain(unsigned long long* rec, unsigned n, unsigned long long* err) {
  if (threadIdx.x == 0) {
    unsigned long long t = dl_now();
    unsigned long long i = atomicAdd(rec, 1ull);
    if (i < n) rec[1 + i] = t;
    if (i + 1 < n) {
      unsigned long long self;
      asm volatile("mov.u64 %0, %%current_graph_exec;" : "=l"(self));
      int e = cudaGraphLaunch(DL_EXEC(self), DL_STREAM(DL_TAIL));
      if (e) atomicCAS(err, 0ull, (unsigned long long)e);
    }
  }
}

// dl_wait spins until rec[0] reaches want or the deadline passes.
__device__ unsigned dl_wait(const unsigned long long* rec, unsigned long long want) {
  const unsigned long long deadline = dl_now() + DL_TIMEOUT;
  while (*(volatile const unsigned long long*)rec < want) {
    if (dl_now() > deadline) return DL_ERR_TIMEOUT;
  }
  return 0;
}

// dl_launcher makes n device launches in mode, launch i of graph
// execs[i % k]. calls[3i] and calls[3i+1] are stamps before the first
// attempt and after the last, calls[3i+2] the return code, and calls[3n]
// the stamp at exit. With serialize, it waits for each child's arrival
// before the next launch. With retry, a failed launch is attempted again
// until it succeeds or times out, and tries[i] counts the failures.
extern "C" __global__ void dl_launcher(const unsigned long long* execs, unsigned k, unsigned long long mode,
    unsigned n, unsigned long long* calls, const unsigned long long* rec, unsigned serialize,
    unsigned retry, unsigned long long* tries) {
  if (threadIdx.x == 0) {
    for (unsigned i = 0; i < n; i++) {
      const unsigned long long exec = execs[i % k];
      const unsigned long long t0 = dl_now();
      calls[3*i] = t0;
      int e = cudaGraphLaunch(DL_EXEC(exec), DL_STREAM(mode));
      while (e && retry) {
        tries[i]++;
        if (dl_now() - t0 > DL_TIMEOUT) break;
        e = cudaGraphLaunch(DL_EXEC(exec), DL_STREAM(mode));
      }
      calls[3*i+1] = dl_now();
      unsigned code = (unsigned)e;
      if (serialize && !code) code = dl_wait(rec, i + 1);
      calls[3*i+2] = code;
      if (code) break;
    }
    calls[3*n] = dl_now();
  }
}

#ifdef DL_CDP
// dl_cdp_launcher is dl_launcher with a classic device-side kernel launch
// of dl_child in place of the graph launch.
extern "C" __global__ void dl_cdp_launcher(unsigned n, unsigned long long* calls,
    unsigned long long* rec, unsigned cap, unsigned serialize) {
  if (threadIdx.x == 0) {
    for (unsigned i = 0; i < n; i++) {
      calls[3*i] = dl_now();
#ifdef cudaStreamFireAndForget
      dl_child<<<1, 32, 0, cudaStreamFireAndForget>>>(rec, cap);
#else
      dl_child<<<1, 32>>>(rec, cap);
#endif
      unsigned code = (unsigned)cudaGetLastError();
      calls[3*i+1] = dl_now();
      if (serialize && !code) code = dl_wait(rec, i + 1);
      calls[3*i+2] = code;
      if (code) break;
    }
    calls[3*n] = dl_now();
  }
}
#endif

// dl_tick reads %globaltimer n times back to back. out[0] is the
// smallest nonzero step, out[1] the number of steps, out[2] the span.
extern "C" __global__ void dl_tick(unsigned long long* out, unsigned n) {
  if (threadIdx.x == 0) {
    unsigned long long first = dl_now(), prev = first, step = ~0ull, steps = 0;
    for (unsigned i = 0; i < n; i++) {
      unsigned long long t = dl_now();
      if (t != prev) { if (t - prev < step) step = t - prev; steps++; prev = t; }
    }
    out[0] = step; out[1] = steps; out[2] = prev - first;
  }
}
`

// queueSource is the queue baseline: two co-resident CTAs, block 0 a
// producer and block 1 a resident worker, hand n tasks back and forth.
// pub[i] stamps the producer just before it publishes task i, start[i]
// the worker once its CTA has passed the barrier after claiming it, and
// claim[i] the queue slot it claimed.
//
// mq_spin is the smallest faithful equivalent of schedule_worker's
// handoff (cudasrc/schedule_worker.cu): publish by __threadfence and
// atomicAdd on a completion word; thread 0 waits by spinning on
// ld.acquire.gpu, claims a slot by atomicAdd on a queue head, and the
// CTA meets at __syncthreads. mq_ready uses ready.cuh's signal and wait,
// which back off with __nanosleep up to about 1 µs.
const queueSource = `
#include "ready.cuh"
#define MQ_TIMEOUT 200000000ull
#define MQ_ERR_TIMEOUT 9999u

__device__ __forceinline__ unsigned long long mq_now() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ unsigned mq_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// mq_wait spins on word until it reaches want, the deadline passes, or
// the other CTA aborts.
__device__ bool mq_wait(const unsigned* word, unsigned want, unsigned* abort_code) {
  const unsigned long long deadline = mq_now() + MQ_TIMEOUT;
  while (mq_acquire(word) < want) {
    if (*(volatile unsigned*)abort_code) return false;
    if (mq_now() > deadline) { atomicCAS(abort_code, 0u, MQ_ERR_TIMEOUT); return false; }
  }
  return true;
}

extern "C" __global__ void mq_spin(unsigned* completed, unsigned* head, unsigned* abort_code, unsigned n,
    unsigned long long* pub, unsigned long long* start, unsigned* claim) {
  __shared__ unsigned got, stop;
  for (unsigned i = 0; i < n; i++) {
    if (threadIdx.x == 0) {
      if (blockIdx.x == 0) {
        pub[i] = mq_now();
        __threadfence();
        atomicAdd(completed, 1u);
        stop = !mq_wait(completed + 1, i + 1, abort_code);
      } else {
        stop = !mq_wait(completed, i + 1, abort_code);
        if (!stop) got = atomicAdd(head, 1u);
      }
    }
    __syncthreads();
    if (stop) return;
    if (blockIdx.x == 1 && threadIdx.x == 0) {
      start[i] = mq_now();
      claim[i] = got;
      __threadfence();
      atomicAdd(completed + 1, 1u);
    }
    __syncthreads();
  }
}

extern "C" __global__ void mq_ready(unsigned long long* counters, unsigned epoch, unsigned n,
    unsigned long long* pub, unsigned long long* start, unsigned* claim) {
  for (unsigned i = 0; i < n; i++) {
    if (threadIdx.x == 0) {
      if (blockIdx.x == 0) {
        pub[i] = mq_now();
        ready::signal(counters, 0, epoch, 1);
        ready::wait(counters, 1, i + 1, epoch);
      } else {
        ready::wait(counters, 0, i + 1, epoch);
      }
    }
    __syncthreads();
    if (blockIdx.x == 1 && threadIdx.x == 0) {
      start[i] = mq_now();
      claim[i] = i;
      ready::signal(counters, 1, epoch, 1);
    }
    __syncthreads();
  }
}
`

// dlLab holds the probe's device state.
type dlLab struct {
	t      *testing.T
	dev    *cuda.Device
	stream *cuda.Stream
	cdp    bool

	child, chain, launcher, cdpLauncher, tick *cuda.Kernel
	spin, ready                               *cuda.Kernel

	childExec *graph.Exec // dl_child alone, instantiated for device launch
	hostExec  *graph.Exec // dl_child alone, instantiated for host launch only
	recS      cuda.Slice[uint64]
	tries     cuda.Slice[uint64] // failed attempts per launch, under retry
	pool      []*graph.Exec      // dlBatchN instances of the child graph, for device launch
	epoch     uint32
}

// Sizes of each arm, per pass.
const (
	dlRecCap     = 4096
	dlFFLatN     = 32  // serialized fire-and-forget launches per parent
	dlFFLatReps  = 20  // parents per pass
	dlBatchN     = 64  // unserialized launches per parent
	dlBatchReps  = 10  // parents per pass
	dlTailReps   = 100 // single tail launches per pass
	dlChainN     = 1000
	dlChainReps  = 3
	dlHostN      = 1000
	dlHostReps   = 5
	dlQueueN     = 1000
	dlQueueReps  = 3
	dlQueueBlock = 128
)

// TestDeviceGraphLaunchGB10 measures device-side graph launch against a
// host graph launch and the megakernel's queue handoff. It skips unless
// CUDA_DEVICE_LAUNCH_NATIVE=1 and fails without an inherited GPU lock.
// See testdata/devicelaunch-gb10.md for the timer contract and results.
//
// Each arm runs twice per process, in the order dlABBA gives; the two
// passes are the null comparison. DL_RAW_DIR, when set, receives one TSV
// of raw samples per process.
func TestDeviceGraphLaunchGB10(t *testing.T) {
	if os.Getenv("CUDA_DEVICE_LAUNCH_NATIVE") != "1" {
		t.Skip("set CUDA_DEVICE_LAUNCH_NATIVE=1 to launch graphs from device code")
	}
	cudatest.RequireInheritedLock(t)
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	lab := newDLLab(t)

	type arm struct {
		name string
		run  func() map[string][]float64
	}
	arms := []arm{
		{"host", lab.armHost},
		{"ff-latency", lab.armFFLatency},
		{"ff-relaunch", lab.armFFRelaunch},
		{"ff-batch", func() map[string][]float64 { return lab.armBatch(dlFireAndForget) }},
		{"tail-latency", lab.armTailLatency},
		{"tail-batch", func() map[string][]float64 { return lab.armBatch(dlTail) }},
		{"tail-chain", lab.armChain},
		{"queue-spin", func() map[string][]float64 { return lab.armQueue(false) }},
		{"queue-ready", func() map[string][]float64 { return lab.armQueue(true) }},
	}
	if lab.cdp {
		arms = append(arms,
			arm{"cdp-latency", lab.armCDPLatency},
			arm{"cdp-batch", lab.armCDPBatch})
	}
	names := make([]string, len(arms))
	byName := map[string]arm{}
	for i, a := range arms {
		names[i] = a.name
		byName[a.name] = a
	}

	var raw strings.Builder
	raw.WriteString("pid\tpass\tarm\tmetric\tvalue_ns\n")
	pid := os.Getpid()
	medians := map[string][2]float64{} // arm/metric -> pass medians
	order := dlABBA(names)
	for k, name := range order {
		pass := 0
		if k >= len(names) {
			pass = 1
		}
		got := byName[name].run()
		for _, metric := range slices.Sorted(maps.Keys(got)) {
			xs := got[metric]
			s := dlSummarize(xs)
			t.Logf("DL\tpid=%d\tpass=%d\t%s\t%s\t%v", pid, pass, name, metric, s)
			key := name + "/" + metric
			m := medians[key]
			m[pass] = s.Median
			medians[key] = m
			for _, x := range xs {
				fmt.Fprintf(&raw, "%d\t%d\t%s\t%s\t%.0f\n", pid, pass, name, metric, x)
			}
		}
	}
	for _, key := range slices.Sorted(maps.Keys(medians)) {
		m := medians[key]
		if err := dlNullDrift(m[0], m[1], dlNullBand, 128); err != nil {
			t.Logf("DL-NULL\tpid=%d\t%s\tDRIFT %v", pid, key, err)
		} else {
			t.Logf("DL-NULL\tpid=%d\t%s\tok forward=%.0f reverse=%.0f", pid, key, m[0], m[1])
		}
	}
	lab.negativeControl()
	if dir := os.Getenv("DL_RAW_DIR"); dir != "" {
		path := filepath.Join(dir, fmt.Sprintf("devicelaunch-%d.tsv", pid))
		if err := os.WriteFile(path, []byte(raw.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		t.Logf("raw samples: %s", path)
	}
}

const (
	dlTail          = uint64(0x0100000000000000)
	dlFireAndForget = uint64(0x0200000000000000)
)

func newDLLab(t *testing.T) *dlLab {
	dev := cudatest.Require(t, cudatest.MinCompute(9, 0))
	lab := &dlLab{t: t, dev: dev}
	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.WithContext(stream.Close) })
	lab.stream = stream

	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	rmaj, rmin, _ := rawnvrtc.Version()
	jmaj, jmin, _ := nvjitlink.Version()
	drv, _ := driver.DriverGetVersion()
	devrt := cudadevrtPath(t)
	t.Logf("DL-ENV\tsm_%d%d\tdriver=%d\tnvrtc=%d.%d\tnvjitlink=%d.%d\tcudadevrt=%s", major, minor, drv, rmaj, rmin, jmaj, jmin, devrt)

	mod := lab.loadDeviceLaunch(major, minor, devrt)
	for name, k := range map[string]**cuda.Kernel{
		"dl_child": &lab.child, "dl_chain": &lab.chain, "dl_launcher": &lab.launcher, "dl_tick": &lab.tick,
	} {
		if *k, err = mod.Function(name); err != nil {
			t.Fatal(err)
		}
	}
	if lab.cdp {
		if lab.cdpLauncher, err = mod.Function("dl_cdp_launcher"); err != nil {
			t.Fatal(err)
		}
	}

	q, err := nvrtc.Compile(queueSource, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache(), nvrtc.WithHeader("ready.cuh", mega.ReadyHeader))
	if err != nil {
		t.Fatal(err)
	}
	qmod, err := q.LoadModule(dev)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { qmod.Close() })
	if lab.spin, err = qmod.Function("mq_spin"); err != nil {
		t.Fatal(err)
	}
	if lab.ready, err = qmod.Function("mq_ready"); err != nil {
		t.Fatal(err)
	}

	lab.timerContract()
	lab.recS = lab.alloc(1 + dlRecCap)
	lab.tries = lab.alloc(dlBatchN)
	lab.childExec = lab.childGraph(true)
	for range dlBatchN {
		lab.pool = append(lab.pool, lab.childGraph(true))
	}
	lab.hostExec = lab.childGraph(false)
	lab.positiveControl()
	return lab
}

// cudadevrtPath finds libcudadevrt.a: $CUDADEVRT, else under $CUDA_HOME
// or /usr/local/cuda.
func cudadevrtPath(t *testing.T) string {
	if p := os.Getenv("CUDADEVRT"); p != "" {
		return p
	}
	var roots []string
	if h := os.Getenv("CUDA_HOME"); h != "" {
		roots = append(roots, h)
	}
	roots = append(roots, "/usr/local/cuda")
	for _, root := range roots {
		for _, sub := range []string{"lib64", "targets/sbsa-linux/lib", "targets/x86_64-linux/lib"} {
			p := filepath.Join(root, sub, "libcudadevrt.a")
			if _, err := os.Stat(p); err == nil {
				return p
			}
		}
	}
	t.Fatal("libcudadevrt.a not found; set CUDADEVRT")
	return ""
}

// loadDeviceLaunch compiles deviceLaunchSource as relocatable PTX, links
// it with cudadevrt through nvJitLink, and loads the result. It tries the
// classic-CDP variant first and drops it if it does not build.
func (lab *dlLab) loadDeviceLaunch(major, minor int, devrt string) *cuda.Module {
	t := lab.t
	var ptx string
	var errs []error
	for _, defines := range [][]string{{"DL_CDP", "DL_DECLARED"}, {"DL_CDP"}, {"DL_DECLARED"}, nil} {
		c, err := nvrtc.Compile(deviceLaunchSource,
			nvrtc.WithArch(major, minor), nvrtc.WithOutput(nvrtc.OutputPTX),
			nvrtc.WithRelocatableDeviceCode(true), nvrtc.WithNoCache(), nvrtc.WithDefines(defines...))
		if err != nil {
			errs = append(errs, fmt.Errorf("defines %v: %w", defines, err))
			continue
		}
		ptx = c.PTX()
		lab.cdp = slices.Contains(defines, "DL_CDP")
		t.Logf("DL-ENV\tcompiled with defines %v", defines)
		break
	}
	if ptx == "" {
		t.Fatal(errors.Join(errs...))
	}
	for _, err := range errs {
		t.Logf("DL-ENV\tcompile variant rejected: %.300s", err)
	}

	h, err := nvjitlink.Create(fmt.Sprintf("-arch=sm_%d%d", major, minor))
	if err != nil {
		t.Fatal(err)
	}
	defer h.Destroy()
	code := []byte(ptx)
	if err := h.AddData(nvjitlink.InputPtx, unsafe.Pointer(&code[0]), uint(len(code)), "devicelaunch.ptx"); err != nil {
		t.Fatal(err)
	}
	if err := h.AddFile(nvjitlink.InputLibrary, devrt); err != nil {
		t.Fatal(err)
	}
	if err := h.Complete(); err != nil {
		log, _ := h.ErrorLog()
		t.Fatalf("link: %v\n%s", err, log)
	}
	cubin, err := h.LinkedCubin()
	if err != nil {
		t.Fatal(err)
	}
	var raw driver.Module
	if err := lab.dev.WithContext(func() error {
		var err error
		raw, err = driver.ModuleLoadData(cubin)
		return err
	}); err != nil {
		t.Fatal(err)
	}
	mod, err := cuda.OwnModule(lab.dev, raw)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { mod.Close() })
	return mod
}

// timerContract measures the %globaltimer step.
func (lab *dlLab) timerContract() {
	out := lab.alloc(3)
	lab.launch(lab.tick, 1, 32, out.Ptr(), uint32(1<<16))
	lab.sync()
	got := lab.read(out)
	lab.t.Logf("DL-TIMER\t%%globaltimer smallest step %d ns, %d steps over %d ns in 65536 reads", got[0], got[1], got[2])
}

func (lab *dlLab) alloc(n int) cuda.Slice[uint64] {
	s, err := cuda.Alloc[uint64](lab.dev, n)
	if err != nil {
		lab.t.Fatal(err)
	}
	lab.t.Cleanup(func() { lab.dev.WithContext(s.Close) })
	lab.zero(s)
	return s
}

func (lab *dlLab) zero(s cuda.Slice[uint64]) {
	if err := s.CopyFromHost(make([]uint64, s.Len())); err != nil {
		lab.t.Fatal(err)
	}
}

func (lab *dlLab) read(s cuda.Slice[uint64]) []uint64 {
	out := make([]uint64, s.Len())
	if err := s.CopyToHost(out); err != nil {
		lab.t.Fatal(err)
	}
	return out
}

func (lab *dlLab) sync() {
	if err := lab.stream.Synchronize(context.Background()); err != nil {
		lab.t.Fatal(err)
	}
}

func (lab *dlLab) launch(k *cuda.Kernel, grid, block uint32, args ...any) {
	lab.t.Helper()
	packed, err := cuda.PackArgs(args...)
	if err != nil {
		lab.t.Fatal(err)
	}
	err = lab.stream.WithHandle(func(s driver.Stream) error {
		return k.LaunchRaw([3]uint32{grid, 1, 1}, [3]uint32{block, 1, 1}, 0, s, packed)
	})
	if err != nil {
		lab.t.Fatal(err)
	}
}

// capture returns a graph of the kernel launch fn makes.
func (lab *dlLab) capture(fn func()) *graph.Graph {
	g, err := graph.CaptureWithMode(lab.stream, driver.StreamCaptureModeThreadLocal, fn)
	if err != nil {
		lab.t.Fatal(err)
	}
	lab.t.Cleanup(func() { g.Close() })
	return g
}

func (lab *dlLab) instantiate(g *graph.Graph, device bool) *graph.Exec {
	e, err := g.InstantiateWithOptions(graph.InstantiateOptions{DeviceLaunch: device})
	if e != nil {
		lab.t.Cleanup(func() { e.Close() })
	}
	if err != nil {
		lab.t.Fatal(err)
	}
	if device {
		err := lab.stream.WithHandle(func(s driver.Stream) error {
			return lab.dev.WithContext(func() error { return graph.ExecHandle(e).Upload(s) })
		})
		if err != nil {
			lab.t.Fatalf("upload: %v", err)
		}
		lab.sync()
	}
	return e
}

// rec returns the record every child writes.
func (lab *dlLab) rec() cuda.Slice[uint64] { return lab.recS }

// childGraph returns an executable graph of one dl_child launch.
func (lab *dlLab) childGraph(device bool) *graph.Exec {
	rec := lab.rec()
	g := lab.capture(func() { lab.launch(lab.child, 1, 32, rec.Ptr(), uint32(dlRecCap)) })
	return lab.instantiate(g, device)
}

// parent returns an executable host-launched graph of one dl_launcher
// launch that makes n device launches of execs, in turn, in mode.
func (lab *dlLab) parent(execs []*graph.Exec, mode uint64, n int, calls cuda.Slice[uint64], serialize, retry bool) *graph.Exec {
	b2u := func(b bool) uint32 {
		if b {
			return 1
		}
		return 0
	}
	table := lab.alloc(len(execs))
	handles := make([]uint64, len(execs))
	for i, e := range execs {
		handles[i] = uint64(graph.ExecHandle(e))
	}
	if err := table.CopyFromHost(handles); err != nil {
		lab.t.Fatal(err)
	}
	rec := lab.rec()
	g := lab.capture(func() {
		lab.launch(lab.launcher, 1, 32, table.Ptr(), uint32(len(execs)), mode, uint32(n), calls.Ptr(), rec.Ptr(),
			b2u(serialize), b2u(retry), lab.tries.Ptr())
	})
	return lab.instantiate(g, false)
}

func (lab *dlLab) run(e *graph.Exec) {
	if err := e.Launch(lab.stream); err != nil {
		lab.t.Fatal(err)
	}
	lab.sync()
}

// negativeControl launches, from device code, a graph instantiated
// without device launch. The launch must fail and no child may run, so
// the record checks can tell a launch that ran from one that did not.
// It runs after every arm, in case the failure poisons the context.
func (lab *dlLab) negativeControl() {
	t := lab.t
	rec := lab.rec()
	calls := lab.alloc(3*1 + 1)
	lab.zero(rec)
	lab.run(lab.parent([]*graph.Exec{lab.hostExec}, dlFireAndForget, 1, calls, false, false))
	c := lab.read(calls)
	r := lab.read(rec)
	callErr := dlCheckCalls(c, 1)
	recErr := dlCheckRecord(r, 1, c[0])
	t.Logf("DL-CONTROL\tnegative: device launch of a host-only graph: calls %v; record %v", callErr, recErr)
	if callErr == nil || recErr == nil {
		t.Fatalf("negative control passed a check: launch error %v, record error %v", callErr, recErr)
	}
}

// positiveControl launches the device-launch child graph once,
// fire-and-forget, and requires its sentinel stamp.
func (lab *dlLab) positiveControl() {
	t := lab.t
	rec := lab.rec()
	calls := lab.alloc(3*1 + 1)
	lab.run(lab.parent([]*graph.Exec{lab.childExec}, dlFireAndForget, 1, calls, true, false))
	c := lab.read(calls)
	r := lab.read(rec)
	if err := errors.Join(dlCheckCalls(c, 1), dlCheckRecord(r, 1, c[0])); err != nil {
		t.Fatalf("positive control: %v", err)
	}
	t.Logf("DL-CONTROL\tpositive: fire-and-forget child ran, sentinel stamp %d >= launch %d", r[1], c[0])
}

// armHost launches the device-launch child graph from the host,
// dlHostN times back to back. Metrics: host wall clock per launch,
// event span per launch, and the gap between consecutive child starts.
func (lab *dlLab) armHost() map[string][]float64 {
	t := lab.t
	rec := lab.rec()
	out := map[string][]float64{}
	start, err := lab.dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer start.Close()
	end, err := lab.dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	defer end.Close()
	for range dlHostReps {
		lab.zero(rec)
		lab.sync()
		if err := start.Record(lab.stream); err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		for range dlHostN {
			if err := lab.childExec.Launch(lab.stream); err != nil {
				t.Fatal(err)
			}
		}
		if err := end.Record(lab.stream); err != nil {
			t.Fatal(err)
		}
		lab.sync()
		wall := time.Since(t0)
		span, err := end.ElapsedSince(start)
		if err != nil {
			t.Fatal(err)
		}
		r := lab.read(rec)
		if err := dlCheckRecord(r, dlHostN, 1); err != nil {
			t.Fatalf("host: %v", err)
		}
		out["wall_per_launch"] = append(out["wall_per_launch"], float64(wall.Nanoseconds())/dlHostN)
		out["event_span_per_launch"] = append(out["event_span_per_launch"], float64(span.Nanoseconds())/dlHostN)
		out["child_gap"] = append(out["child_gap"], gaps(r[1:1+dlHostN])...)
	}
	return out
}

// gaps returns the differences between consecutive sorted stamps.
func gaps(stamps []uint64) []float64 {
	s := slices.Clone(stamps)
	slices.Sort(s)
	var out []float64
	for i := 1; i < len(s); i++ {
		out = append(out, float64(s[i]-s[i-1]))
	}
	return out
}

// armFFLatency launches the child fire-and-forget, dlFFLatN times per
// parent, each launch of a different instance from the pool, waiting for
// each child before the next launch. Metrics: the
// launching thread's stamp before the call to the child's first stamp,
// and the call's own duration.
func (lab *dlLab) armFFLatency() map[string][]float64 {
	t := lab.t
	rec := lab.rec()
	calls := lab.alloc(3*dlFFLatN + 1)
	p := lab.parent(lab.pool[:dlFFLatN], dlFireAndForget, dlFFLatN, calls, true, false)
	out := map[string][]float64{}
	for range dlFFLatReps {
		lab.zero(rec)
		lab.zero(calls)
		lab.run(p)
		c, r := lab.read(calls), lab.read(rec)
		if err := errors.Join(dlCheckCalls(c, dlFFLatN), dlCheckRecord(r, dlFFLatN, c[0])); err != nil {
			t.Fatalf("ff-latency: %v", err)
		}
		for i := range dlFFLatN {
			out["call_to_child"] = append(out["call_to_child"], float64(r[1+i]-c[3*i]))
			out["call"] = append(out["call"], float64(c[3*i+1]-c[3*i]))
		}
	}
	return out
}

// armFFRelaunch is armFFLatency with one graph instead of a pool: each
// launch is of the graph the previous launch started. A launch that
// fails is retried. Metrics: the first attempt to the child's stamp, and
// the failed attempts per launch.
func (lab *dlLab) armFFRelaunch() map[string][]float64 {
	t := lab.t
	rec := lab.rec()
	calls := lab.alloc(3*dlFFLatN + 1)
	p := lab.parent([]*graph.Exec{lab.childExec}, dlFireAndForget, dlFFLatN, calls, true, true)
	out := map[string][]float64{}
	for range dlFFLatReps {
		lab.zero(rec)
		lab.zero(calls)
		lab.zero(lab.tries)
		lab.run(p)
		c, r, tr := lab.read(calls), lab.read(rec), lab.read(lab.tries)
		if err := errors.Join(dlCheckCalls(c, dlFFLatN), dlCheckRecord(r, dlFFLatN, c[0])); err != nil {
			t.Fatalf("ff-relaunch: %v (failed attempts %v)", err, tr[:dlFFLatN])
		}
		for i := range dlFFLatN {
			out["call_to_child"] = append(out["call_to_child"], float64(r[1+i]-c[3*i]))
			out["failed_attempts"] = append(out["failed_attempts"], float64(tr[i]))
		}
	}
	return out
}

// armBatch launches the child dlBatchN times per parent without waiting,
// in mode, each launch of a different instance from the pool. Metrics: the call's duration, the gap between consecutive
// child starts, and the first call to the last child start divided by
// dlBatchN. For tail launches, also the parent's exit to the first
// child start.
func (lab *dlLab) armBatch(mode uint64) map[string][]float64 {
	t := lab.t
	rec := lab.rec()
	calls := lab.alloc(3*dlBatchN + 1)
	p := lab.parent(lab.pool[:dlBatchN], mode, dlBatchN, calls, false, false)
	out := map[string][]float64{}
	for range dlBatchReps {
		lab.zero(rec)
		lab.zero(calls)
		lab.run(p)
		c, r := lab.read(calls), lab.read(rec)
		if err := errors.Join(dlCheckCalls(c, dlBatchN), dlCheckRecord(r, dlBatchN, c[0])); err != nil {
			t.Fatalf("batch mode %#x: %v", mode, err)
		}
		starts := slices.Clone(r[1 : 1+dlBatchN])
		slices.Sort(starts)
		for i := range dlBatchN {
			out["call"] = append(out["call"], float64(c[3*i+1]-c[3*i]))
		}
		out["child_gap"] = append(out["child_gap"], gaps(starts)...)
		out["span_per_launch"] = append(out["span_per_launch"], float64(starts[dlBatchN-1]-c[0])/dlBatchN)
		if mode == dlTail {
			out["exit_to_first_child"] = append(out["exit_to_first_child"], float64(starts[0])-float64(c[3*dlBatchN]))
		}
	}
	return out
}

// armTailLatency tail-launches the child once per parent. Metrics: the
// stamp before the call to the child's first stamp, and the parent's
// exit stamp to the child's, since a tail launch starts only after its
// parent completes.
func (lab *dlLab) armTailLatency() map[string][]float64 {
	t := lab.t
	rec := lab.rec()
	calls := lab.alloc(3*1 + 1)
	p := lab.parent([]*graph.Exec{lab.childExec}, dlTail, 1, calls, false, false)
	out := map[string][]float64{}
	for range dlTailReps {
		lab.zero(rec)
		lab.zero(calls)
		lab.run(p)
		c, r := lab.read(calls), lab.read(rec)
		if err := errors.Join(dlCheckCalls(c, 1), dlCheckRecord(r, 1, c[3])); err != nil {
			t.Fatalf("tail-latency: %v", err)
		}
		out["call_to_child"] = append(out["call_to_child"], float64(r[1]-c[0]))
		out["exit_to_child"] = append(out["exit_to_child"], float64(r[1]-c[3]))
		out["call"] = append(out["call"], float64(c[1]-c[0]))
	}
	return out
}

// armChain runs a graph whose kernel tail-launches its own graph until
// dlChainN have run: a device-driven phase loop. Metric: the gap between
// consecutive phase starts.
func (lab *dlLab) armChain() map[string][]float64 {
	t := lab.t
	rec := lab.rec()
	errw := lab.alloc(1)
	g := lab.capture(func() { lab.launch(lab.chain, 1, 32, rec.Ptr(), uint32(dlChainN), errw.Ptr()) })
	e := lab.instantiate(g, true)
	out := map[string][]float64{}
	for range dlChainReps {
		lab.zero(rec)
		lab.zero(errw)
		lab.run(e)
		r, ew := lab.read(rec), lab.read(errw)
		if ew[0] != 0 {
			t.Fatalf("tail-chain: device launch returned %d", ew[0])
		}
		if err := dlCheckRecord(r, dlChainN, 1); err != nil {
			t.Fatalf("tail-chain: %v", err)
		}
		out["child_gap"] = append(out["child_gap"], gaps(r[1:1+dlChainN])...)
	}
	return out
}

func (lab *dlLab) armCDPLatency() map[string][]float64 {
	return lab.armCDP(dlFFLatN, dlFFLatReps, true)
}

func (lab *dlLab) armCDPBatch() map[string][]float64 {
	return lab.armCDP(dlBatchN, dlBatchReps, false)
}

// armCDP launches dl_child with a classic device-side launch, n per
// parent kernel, with the metrics of armFFLatency or armBatch.
func (lab *dlLab) armCDP(n, reps int, serialize bool) map[string][]float64 {
	t := lab.t
	rec := lab.rec()
	calls := lab.alloc(3*n + 1)
	ser := uint32(0)
	if serialize {
		ser = 1
	}
	out := map[string][]float64{}
	for range reps {
		lab.zero(rec)
		lab.zero(calls)
		lab.launch(lab.cdpLauncher, 1, 32, uint32(n), calls.Ptr(), rec.Ptr(), uint32(dlRecCap), ser)
		lab.sync()
		c, r := lab.read(calls), lab.read(rec)
		if err := errors.Join(dlCheckCalls(c, n), dlCheckRecord(r, n, c[0])); err != nil {
			t.Fatalf("cdp: %v", err)
		}
		starts := slices.Clone(r[1 : 1+n])
		slices.Sort(starts)
		for i := range n {
			out["call"] = append(out["call"], float64(c[3*i+1]-c[3*i]))
			if serialize {
				out["call_to_child"] = append(out["call_to_child"], float64(r[1+i]-c[3*i]))
			}
		}
		if !serialize {
			out["child_gap"] = append(out["child_gap"], gaps(starts)...)
			out["span_per_launch"] = append(out["span_per_launch"], float64(starts[n-1]-c[0])/float64(n))
		}
	}
	return out
}

// armQueue runs the queue baseline. Metric: the producer's stamp before
// publishing a task to the worker CTA's stamp after its barrier.
func (lab *dlLab) armQueue(useReady bool) map[string][]float64 {
	t := lab.t
	pub := lab.alloc(dlQueueN)
	start := lab.alloc(dlQueueN)
	claimS, err := cuda.Alloc[uint32](lab.dev, dlQueueN)
	if err != nil {
		t.Fatal(err)
	}
	defer lab.dev.WithContext(claimS.Close)
	words, err := cuda.Alloc[uint32](lab.dev, 4) // completed[2], head, abort
	if err != nil {
		t.Fatal(err)
	}
	defer lab.dev.WithContext(words.Close)
	counters := lab.alloc(2) // ready.cuh: zeroed once, epochs advance
	out := map[string][]float64{}
	for range dlQueueReps {
		lab.zero(pub)
		lab.zero(start)
		if err := words.CopyFromHost(make([]uint32, 4)); err != nil {
			t.Fatal(err)
		}
		if err := claimS.CopyFromHost(make([]uint32, dlQueueN)); err != nil {
			t.Fatal(err)
		}
		if useReady {
			lab.epoch++
			lab.launch(lab.ready, 2, dlQueueBlock, counters.Ptr(), lab.epoch, uint32(dlQueueN), pub.Ptr(), start.Ptr(), claimS.Ptr())
		} else {
			w := words.Ptr()
			lab.launch(lab.spin, 2, dlQueueBlock, w, w+8, w+12, uint32(dlQueueN), pub.Ptr(), start.Ptr(), claimS.Ptr())
		}
		lab.sync()
		w := make([]uint32, 4)
		if err := words.CopyToHost(w); err != nil {
			t.Fatal(err)
		}
		if w[3] != 0 {
			t.Fatalf("queue: abort code %d", w[3])
		}
		claims := make([]uint32, dlQueueN)
		if err := claimS.CopyToHost(claims); err != nil {
			t.Fatal(err)
		}
		p, s := lab.read(pub), lab.read(start)
		for i := range dlQueueN {
			if claims[i] != uint32(i) || s[i] == 0 || s[i] < p[i] {
				t.Fatalf("queue: task %d claimed slot %d, published %d, started %d", i, claims[i], p[i], s[i])
			}
			out["publish_to_start"] = append(out["publish_to_start"], float64(s[i]-p[i]))
		}
	}
	return out
}
