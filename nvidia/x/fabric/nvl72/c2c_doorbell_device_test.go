package nvl72

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"runtime"
	"runtime/debug"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"golang.org/x/sys/unix"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/host/timing"
)

var c2cOut = flag.String("c2c.out", "", "file to write one JSON line per TestC2CDoorbellDevice variant to; created or truncated")

// c2cDoorbellVariant is one row of the [C2CDoorbellKernel] measurement
// table: a kernel, the memory the GPU and CPU share, and whether the
// worker thread is pinned.
type c2cDoorbellVariant struct {
	Name   string
	Kernel C2CDoorbellKernel
	Memory string // "mapped" (cuMemHostAlloc DEVICEMAP) or "pageable" (mmap, reached through ATS)
	Pin    bool
}

// c2cDoorbellVariants returns the rows of the C2CDoorbellKernel table that
// the kernel's knobs reach, each running rounds rounds.
func c2cDoorbellVariants(rounds int) []c2cDoorbellVariant {
	k := func(rows, cols int, split bool, sleep uint32) C2CDoorbellKernel {
		return C2CDoorbellKernel{Name: "c2c_doorbell", Rounds: rounds, Rows: rows, Cols: cols, TimeoutNs: 1_000_000_000,
			SplitCompletion: split, PollSleepNs: sleep}
	}
	return []c2cDoorbellVariant{
		{"mapped", k(16, 64, false, 0), "mapped", false},
		{"pageable", k(16, 64, false, 0), "pageable", false},
		{"pinned", k(16, 64, false, 0), "mapped", true},
		{"nanosleep", k(16, 64, false, 100), "mapped", true},
		{"split", k(16, 64, true, 0), "mapped", true},
		{"empty", k(1, 1, false, 0), "mapped", true},
		{"empty_split", k(1, 1, true, 0), "mapped", true},
		{"empty_split_pageable", k(1, 1, true, 0), "pageable", true},
	}
}

// c2cDoorbellRecord is one line of the -c2c.out file.
type c2cDoorbellRecord struct {
	Test, Variant, Device           string
	ComputeCapability               string
	Rows, Cols                      int
	SplitCompletion                 bool
	PollSleepNs                     uint32
	Memory                          string
	Rounds                          int
	WorkerPinned                    bool
	WorkerCPU                       int // the CPU asked for; -1 if none
	WorkerPin                       string
	GCDisabled                      bool
	Quantiles                       timing.Method
	DeviceRoundTripNs               latencySummary // %globaltimer, kernel: before the doorbell's release store to after the completion's acquire
	HostCycleNs                     latencySummary // worker, monotonic clock: doorbell r seen to doorbell r+1 seen
	HostServiceNs                   latencySummary // worker: doorbell seen to completion released
	HostTurnaroundNs                latencySummary // worker: completion released to the next doorbell seen
	Link                            c2cLinkEvidence
	DeviceSamples, HostCycleSamples []int64 // the samples, in round order
}

// latencySummary is the [timing.NearestRank] summary of a sample of
// durations in nanoseconds: every field is an observed value.
type latencySummary struct {
	N                          int
	Min, P10, Median, P90, P99 int64
	Max                        int64
}

// summarizeLatency summarizes ns, which it does not modify.
func summarizeLatency(ns []int64) latencySummary {
	s := slices.Clone(ns)
	slices.Sort(s)
	q := func(p float64) int64 { return timing.Rank(s, p) }
	return latencySummary{N: len(s), Min: q(0), P10: q(0.10), Median: q(0.50), P90: q(0.90), P99: q(0.99), Max: q(1)}
}

func (s latencySummary) String() string {
	return fmt.Sprintf("n=%d median %d ns, p10 %d, p90 %d, p99 %d (min %d, max %d)", s.N, s.Median, s.P10, s.P90, s.P99, s.Min, s.Max)
}

// c2cDoorbellInputs returns x [rounds][cols] and w [rows][cols]. Every
// value is a small multiple of 1/8, so every product and sum is exact in
// float32, no w is zero, and consecutive rounds' inputs differ, so a
// worker that reads the wrong round's input, or a kernel that reads an
// output before it is written, produces a wrong sum.
func c2cDoorbellInputs(rounds, rows, cols int) (x, w []float32) {
	x = make([]float32, rounds*cols)
	w = make([]float32, rows*cols)
	for i := range x {
		x[i] = float32((i*7)%13) - 6
	}
	for i := range w {
		w[i] = float32((i*5)%11+1) * 0.125
	}
	return x, w
}

// verifyC2CDoorbellRounds checks every round's output y [rounds][rows],
// written by the worker, against a host reference W x, and the kernel's
// sum ysum [rounds] of each round's y, read after its acquire, against the
// reference sum.
func verifyC2CDoorbellRounds(w, x, y, ysum []float32, rounds, rows, cols int) error {
	if len(w) != rows*cols || len(x) != rounds*cols || len(y) != rounds*rows || len(ysum) != rounds {
		return fmt.Errorf("verify: buffer lengths %d, %d, %d, %d do not match %d rounds of %dx%d", len(w), len(x), len(y), len(ysum), rounds, rows, cols)
	}
	for r := range rounds {
		var sum float64
		for i := range rows {
			var want float64
			for j := range cols {
				want += float64(w[i*cols+j]) * float64(x[r*cols+j])
			}
			if got := float64(y[r*rows+i]); !(math.Abs(got-want) <= 1e-4*(1+math.Abs(want))) {
				return fmt.Errorf("round %d row %d: worker wrote %v, want %v", r, i, got, want)
			}
			sum += want
		}
		if got := float64(ysum[r]); !(math.Abs(got-sum) <= 1e-3*(1+math.Abs(sum))) {
			return fmt.Errorf("round %d: kernel read sum %v after the handoff, want %v", r, got, sum)
		}
	}
	return nil
}

// c2cDoorbellDeviceSource returns k's kernel without the host worker and
// its host-only includes, for NVRTC, which compiles device code only. The
// Go worker [c2cWorker] serves the doorbell instead.
func c2cDoorbellDeviceSource(k C2CDoorbellKernel) (string, error) {
	src, err := k.Source()
	if err != nil {
		return "", err
	}
	const hostIncludes = "#include <chrono>\n#include <thread>\n"
	const worker = "\n// eg_c2c_worker serves"
	i := strings.Index(src, worker)
	if i < 0 {
		return "", fmt.Errorf("c2c doorbell source: no %q to cut the host worker at", strings.TrimSpace(worker))
	}
	src = src[:i]
	if !strings.Contains(src, hostIncludes) {
		return "", fmt.Errorf("c2c doorbell source: no host includes %q to remove", hostIncludes)
	}
	return strings.Replace(src, hostIncludes, "", 1), nil
}

// A c2cSpan is memory the host addresses at host and the GPU at dev.
type c2cSpan struct {
	host unsafe.Pointer
	dev  uint64
	n    uintptr
}

// at returns the host address of the n bytes at device address addr, or
// false if they are not all within s.
func (s c2cSpan) at(addr uint64, n uintptr) (unsafe.Pointer, bool) {
	if addr < s.dev || addr-s.dev > uint64(s.n) || uint64(s.n)-(addr-s.dev) < uint64(n) {
		return nil, false
	}
	return unsafe.Add(s.host, addr-s.dev), true
}

// c2cWorker is the CPU side of the [C2CDoorbellKernel] protocol, in Go: it
// does what eg_c2c_worker does, and records when it saw each doorbell and
// released each completion.
type c2cWorker struct {
	Slot       []uint64 // at least C2CSplitSlotBytes/8 words
	Done       int      // word index of CompletionSeq in Slot
	W          []float32
	Rows, Cols int
	X, Y       c2cSpan
	Timeout    time.Duration // per round

	Arrive, Release []int64 // per round, ns on the monotonic clock from the start of Run
}

// Run serves rounds doorbells. It returns an error, without releasing the
// round, if a doorbell does not come within Timeout or carries a wrong
// descriptor.
func (k *c2cWorker) Run(rounds int) error {
	k.Arrive, k.Release = make([]int64, rounds), make([]int64, rounds)
	in := make([]float32, k.Cols)
	start := time.Now()
	for r := range rounds {
		seq := uint64(r) + 1
		wait := time.Now()
		for spin := 0; atomic.LoadUint64(&k.Slot[C2CSlotSeqNo/8]) != seq; spin++ {
			if spin%256 == 255 && time.Since(wait) > k.Timeout {
				return fmt.Errorf("round %d: no doorbell in %v (seq %d)", r, k.Timeout, atomic.LoadUint64(&k.Slot[C2CSlotSeqNo/8]))
			}
		}
		k.Arrive[r] = int64(time.Since(start))
		kt := k.Slot[C2CSlotTaskKind/8]
		if kind, tokens := uint32(kt), uint32(kt>>32); kind != uint32(TaskColdMoESingleToken) || tokens != 1 {
			return fmt.Errorf("round %d: descriptor kind %d tokens %d, want %d and 1", r, kind, tokens, TaskColdMoESingleToken)
		}
		xp, ok := k.X.at(k.Slot[C2CSlotInputAddr/8], uintptr(4*k.Cols))
		if !ok {
			return fmt.Errorf("round %d: input address %#x outside x", r, k.Slot[C2CSlotInputAddr/8])
		}
		yp, ok := k.Y.at(k.Slot[C2CSlotOutputAddr/8], uintptr(4*k.Rows))
		if !ok {
			return fmt.Errorf("round %d: output address %#x outside y", r, k.Slot[C2CSlotOutputAddr/8])
		}
		copy(in, unsafe.Slice((*float32)(xp), k.Cols))
		out := unsafe.Slice((*float32)(yp), k.Rows)
		for i := range out {
			var acc float32
			for j, v := range in {
				acc += k.W[i*k.Cols+j] * v
			}
			out[i] = acc
		}
		atomic.StoreUint64(&k.Slot[k.Done], seq)
		k.Release[r] = int64(time.Since(start))
	}
	return nil
}

// hostSamples returns the worker's per-round cycle, service and
// turnaround times.
func (k *c2cWorker) hostSamples() (cycle, service, turnaround []int64) {
	for r := range k.Arrive {
		service = append(service, k.Release[r]-k.Arrive[r])
		if r+1 < len(k.Arrive) {
			cycle = append(cycle, k.Arrive[r+1]-k.Arrive[r])
			turnaround = append(turnaround, k.Arrive[r+1]-k.Release[r])
		}
	}
	return cycle, service, turnaround
}

// c2cAlloc returns n bytes, rounded up to a page, of memory both the GPU
// and the CPU address: cuMemHostAlloc DEVICEMAP memory for "mapped" and an
// anonymous mmap for "pageable". The memory is freed at the end of t.
func c2cAlloc(t *testing.T, dev *cuda.Device, memory string, n uintptr) c2cSpan {
	t.Helper()
	n = (n + 4095) &^ 4095
	switch memory {
	case "mapped":
		var raw uintptr
		var d driver.DevicePtr
		err := dev.WithContext(func() error {
			if err := driver.MemHostAlloc(&raw, uint(n), driver.MemhostallocDevicemap); err != nil {
				return fmt.Errorf("cuMemHostAlloc %d bytes: %w", n, err)
			}
			var err error
			if d, err = driver.MemHostGetDevicePointer(raw, 0); err != nil {
				return fmt.Errorf("cuMemHostGetDevicePointer: %w", err)
			}
			return nil
		})
		if raw != 0 {
			t.Cleanup(func() {
				if err := dev.WithContext(func() error { return driver.MemFreeHost(raw) }); err != nil {
					t.Errorf("cuMemFreeHost: %v", err)
				}
			})
		}
		if err != nil {
			t.Fatal(err)
		}
		s := c2cSpan{host: *(*unsafe.Pointer)(unsafe.Pointer(&raw)), dev: uint64(d), n: n}
		clear(unsafe.Slice((*byte)(s.host), n))
		return s
	case "pageable":
		b, err := unix.Mmap(-1, 0, int(n), unix.PROT_READ|unix.PROT_WRITE, unix.MAP_ANON|unix.MAP_PRIVATE)
		if err != nil {
			t.Fatalf("mmap %d bytes: %v", n, err)
		}
		t.Cleanup(func() {
			if err := unix.Munmap(b); err != nil {
				t.Errorf("munmap: %v", err)
			}
		})
		p := unsafe.Pointer(&b[0])
		return c2cSpan{host: p, dev: uint64(uintptr(p)), n: n}
	}
	t.Fatalf("unknown memory %q", memory)
	return c2cSpan{}
}

// TestC2CDoorbellDevice runs [C2CDoorbellKernel], compiled with NVRTC, on
// the GPU against [c2cWorker] on a host thread, for each variant of
// c2cDoorbellVariants, and records the round trip: on the device from the
// kernel's %globaltimer stamps, and on the host from the worker's
// monotonic clock. It fails if the kernel or worker times out, a
// descriptor is wrong, or any round's output or the kernel's sum of it
// differs from the host reference. It skips unless readC2CLink shows the
// GPU is NVLink-C2C-attached. With -c2c.out it writes one
// c2cDoorbellRecord per variant as a JSON line.
//
// The worker is Go, not the emitted eg_c2c_worker C++: its round trip
// includes Go's atomics and loop, and it runs with the garbage collector
// off but is still subject to the runtime's preemption signals.
func TestC2CDoorbellDevice(t *testing.T) {
	admission, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	defer cancel()
	dev, owner := cudatest.RequireOwned(admission, t, cudatest.MinCompute(7, 0))

	link := readC2CLink(dev).evidence()
	t.Logf("link: %v", link)
	if !link.C2C {
		t.Skipf("GPU is not NVLink-C2C-attached: %s", strings.Join(link.Evidence, "; "))
	}
	name, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	pageable, err := dev.Attribute(driver.DevAttrPageableMemoryAccess)
	if err != nil {
		t.Fatal(err)
	}
	stream, err := dev.NewStreamWithFlags(driver.StreamNonBlocking)
	owner.DeferStream(stream)
	if err != nil {
		t.Fatal(err)
	}

	var enc *json.Encoder
	if *c2cOut != "" {
		f, err := os.Create(*c2cOut)
		if err != nil {
			t.Fatal(err)
		}
		defer func() {
			if err := f.Close(); err != nil {
				t.Error(err)
			}
		}()
		enc = json.NewEncoder(f)
	}

	cpu := c2cWorkerCPU(t)
	for _, v := range c2cDoorbellVariants(1000) {
		t.Run(v.Name, func(t *testing.T) {
			if v.Memory == "pageable" && pageable != 1 {
				t.Skipf("DevAttrPageableMemoryAccess=%d: the GPU cannot reach pageable memory", pageable)
			}
			rec := runC2CDoorbellDevice(t, dev, owner, stream, v, cpu)
			rec.Test, rec.Device, rec.ComputeCapability, rec.Link = t.Name(), name, fmt.Sprintf("%d.%d", major, minor), link
			t.Logf("%s on %s: %s memory, %dx%d task, split %v, poll sleep %d ns, worker %s",
				v.Name, name, v.Memory, rec.Rows, rec.Cols, rec.SplitCompletion, rec.PollSleepNs, rec.WorkerPin)
			t.Logf("device round trip (%%globaltimer): %v", rec.DeviceRoundTripNs)
			t.Logf("host cycle (monotonic): %v", rec.HostCycleNs)
			t.Logf("host service: %v; host turnaround: %v", rec.HostServiceNs, rec.HostTurnaroundNs)
			if enc != nil {
				if err := enc.Encode(rec); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}

// runC2CDoorbellDevice runs one variant and verifies it.
func runC2CDoorbellDevice(t *testing.T, dev *cuda.Device, owner *cudatest.DeviceOwner, stream *cuda.Stream, v c2cDoorbellVariant, cpu int) c2cDoorbellRecord {
	k := v.Kernel
	rounds, rows, cols := k.Rounds, k.Rows, k.Cols
	src, err := c2cDoorbellDeviceSource(k)
	if err != nil {
		t.Fatal(err)
	}
	cm, err := nvrtc.Compile(src, nvrtc.WithName("c2c_doorbell.cu"), nvrtc.WithDeviceArch(dev),
		nvrtc.WithNameExpressions(k.Name), nvrtc.WithNoCache())
	if err != nil {
		t.Fatalf("nvrtc: %v", err)
	}
	lowered, ok := cm.LoweredName(k.Name)
	if !ok {
		t.Fatalf("nvrtc: no lowered name for %s", k.Name)
	}
	mod, jit, err := cm.LoadOwnedOutput(dev, nvrtc.OutputCUBIN)
	if err != nil {
		t.Fatalf("load cubin: %v\n%s", err, jit.Error)
	}
	owner.Defer(mod.Close)
	kernel, err := mod.Function(lowered)
	if err != nil {
		t.Fatal(err)
	}

	slot := c2cAlloc(t, dev, v.Memory, C2CSplitSlotBytes)
	xs := c2cAlloc(t, dev, v.Memory, uintptr(4*rounds*cols))
	ys := c2cAlloc(t, dev, v.Memory, uintptr(4*rounds*rows))
	lats := c2cAlloc(t, dev, v.Memory, uintptr(8*rounds))
	sums := c2cAlloc(t, dev, v.Memory, uintptr(4*rounds))
	sts := c2cAlloc(t, dev, v.Memory, 4)

	x, w := c2cDoorbellInputs(rounds, rows, cols)
	copy(unsafe.Slice((*float32)(xs.host), rounds*cols), x)
	y := unsafe.Slice((*float32)(ys.host), rounds*rows)
	ysum := unsafe.Slice((*float32)(sums.host), rounds)
	lat := unsafe.Slice((*uint64)(lats.host), rounds)
	status := (*uint32)(sts.host)
	for i := range y {
		y[i] = float32(math.NaN())
	}
	for i := range ysum {
		ysum[i] = float32(math.NaN())
	}
	*status = 0xffffffff

	done := C2CSlotCompletionSeq / 8
	if k.SplitCompletion {
		done = C2CSplitCompletionOffset / 8
	}
	wk := &c2cWorker{
		Slot: unsafe.Slice((*uint64)(slot.host), C2CSplitSlotBytes/8), Done: done,
		W: w, Rows: rows, Cols: cols, X: xs, Y: ys, Timeout: 5 * time.Second,
	}
	rec := c2cDoorbellRecord{
		Variant: v.Name, Rows: rows, Cols: cols, SplitCompletion: k.SplitCompletion, PollSleepNs: k.PollSleepNs,
		Memory: v.Memory, Rounds: rounds, WorkerCPU: -1, GCDisabled: true, Quantiles: timing.NearestRank,
	}
	if v.Pin {
		rec.WorkerCPU = cpu
	}

	type result struct {
		err    error
		pinned bool
		note   string
	}
	ready, finished := make(chan struct{}), make(chan result, 1)
	defer debug.SetGCPercent(debug.SetGCPercent(-1))
	go func() {
		// Never unlocked: a pinned thread exits with this goroutine.
		runtime.LockOSThread()
		var res result
		if v.Pin {
			res.pinned, res.note = pinC2CWorkerThread(cpu)
		} else {
			res.note = "runtime.LockOSThread only: variant does not pin"
		}
		close(ready)
		res.err = wk.Run(rounds)
		finished <- res
	}()
	<-ready

	sd, xd, yd, ld, sumd, std := slot.dev, xs.dev, ys.dev, lats.dev, sums.dev, sts.dev
	launchErr := kernel.Launch([3]uint32{1, 1, 1}, [3]uint32{32, 1, 1}, 0, stream.Raw(), []unsafe.Pointer{
		unsafe.Pointer(&sd), unsafe.Pointer(&xd), unsafe.Pointer(&yd),
		unsafe.Pointer(&ld), unsafe.Pointer(&sumd), unsafe.Pointer(&std),
	})
	var syncErr error
	if launchErr == nil {
		// Not t.Context: an abandoned wait would free memory the kernel
		// still uses. The kernel's own timeout bounds this wait.
		syncErr = stream.Synchronize(context.Background())
	}
	res := <-finished
	rec.WorkerPinned, rec.WorkerPin = res.pinned, res.note
	switch {
	case launchErr != nil:
		t.Fatalf("launch: %v (worker: %v)", launchErr, res.err)
	case syncErr != nil:
		t.Fatalf("synchronize: %v (worker: %v)", syncErr, res.err)
	case *status != 0:
		t.Fatalf("kernel status %d, want 0 (1: timed out waiting for the worker); worker: %v", *status, res.err)
	case res.err != nil:
		t.Fatalf("worker: %v", res.err)
	case v.Pin && !res.pinned:
		t.Logf("worker not pinned: %s", res.note)
	}

	var final C2CDoorbellSlot
	if err := final.UnmarshalBinary(unsafe.Slice((*byte)(slot.host), C2CDoorbellSlotBytes)); err != nil {
		t.Fatal(err)
	}
	if final.SeqNo != uint64(rounds) || wk.Slot[done] != uint64(rounds) {
		t.Fatalf("final slot seq %d completion %d, want %d", final.SeqNo, wk.Slot[done], rounds)
	}
	if err := verifyC2CDoorbellRounds(w, x, y, ysum, rounds, rows, cols); err != nil {
		t.Fatal(err)
	}
	devNs := make([]int64, rounds)
	for r, d := range lat {
		if d == 0 || d > k.TimeoutNs {
			t.Fatalf("round %d: device round trip %d ns, want in (0, %d]", r, d, k.TimeoutNs)
		}
		devNs[r] = int64(d)
	}
	cycle, service, turnaround := wk.hostSamples()
	rec.DeviceRoundTripNs = summarizeLatency(devNs)
	rec.HostCycleNs = summarizeLatency(cycle)
	rec.HostServiceNs = summarizeLatency(service)
	rec.HostTurnaroundNs = summarizeLatency(turnaround)
	rec.DeviceSamples, rec.HostCycleSamples = devNs, cycle
	return rec
}
