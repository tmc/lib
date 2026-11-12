package cudamega

import (
	"context"
	"fmt"
	"os"
	"slices"
	"strconv"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// pauseRecWords is the number of 64-bit words bg_pause_latency records
// per pause.
const pauseRecWords = 11

// bgPauseKernel runs the role in every CTA but, when controller is set,
// CTA 0, whose thread 0 pauses and resumes the others pauses times. Before
// each pause it lets them run for 100 µs and a varying offset, so that
// pauses land at varying points of a block. For each pause it records, at
// rec[1+11k:]:
//
//	0 pause latency: %globaltimer from the raise to the last ack, ns
//	1 resume latency, ns
//	2 progress after the last pause ack
//	3 progress 50 µs later
//	4 pause wait result
//	5 resume wait result
//	6 progress at the raise
//	7 %globaltimer at the raise
//	8 progress at the start of the run window
//	9 %globaltimer at the start of the run window
//	10 a control: the time of a second wait for the pause's acks, all
//	   already written, which is what the wait itself costs
//
// rec[0] is the wait for every CTA to start, and the last three words
// are the leave wait and %globaltimer at the controller's start and end.
const bgPauseKernel = `
// bg_ld_acquire is the controller's own acquire load, so that a mutant of
// cudamega_load_acquire_yield changes the role and not the instrument.
__device__ __forceinline__ unsigned int bg_ld_acquire(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

extern "C" __global__ void bg_pause_latency(unsigned int* words, unsigned int* acks, unsigned long long* rec,
                                            unsigned int pauses, unsigned int iters, unsigned long long max_pause_ns,
                                            unsigned int controller) {
    __shared__ unsigned int stop;
    unsigned int* const progress = words + 0;
    unsigned int* const yield = words + 1;
    unsigned int* const abort = words + 2;
    if (controller != 0u && blockIdx.x == 0u) {
        if (threadIdx.x != 0u) return;
        constexpr unsigned long long SPINS = 1ull << 24;
        const unsigned int n = gridDim.x - 1u;
        const unsigned long long start = cudamega_now_ns();
        rec[0] = cudamega_wait_acks(acks + 1, n, 0u, abort, SPINS);
        unsigned long long* l = rec + 1;
        for (unsigned int k = 0u; k < pauses && rec[0] == 0u; ++k, l += 11) {
            l[9] = cudamega_now_ns();
            l[8] = bg_ld_acquire(progress);
            const unsigned long long run = l[9] + 100000ull + (k * 7919ull) % 30000ull;
            while (cudamega_now_ns() < run) __nanosleep(256);
            l[6] = bg_ld_acquire(progress);
            const unsigned long long t0 = cudamega_now_ns();
            unsigned int w = cudamega_pause(yield);
            l[4] = cudamega_wait_acks(acks + 1, n, w, abort, SPINS);
            const unsigned long long t1 = cudamega_now_ns();
            cudamega_wait_acks(acks + 1, n, w, abort, SPINS);
            l[10] = cudamega_now_ns() - t1;
            l[2] = bg_ld_acquire(progress);
            const unsigned long long hold = t1 + 50000ull;
            while (cudamega_now_ns() < hold) __nanosleep(256);
            l[3] = bg_ld_acquire(progress);
            const unsigned long long t2 = cudamega_now_ns();
            w = cudamega_resume(yield);
            l[5] = cudamega_wait_acks(acks + 1, n, w, abort, SPINS);
            const unsigned long long t3 = cudamega_now_ns();
            l[0] = t1 - t0;
            l[1] = t3 - t2;
            l[7] = t0;
            if (l[4] != 0u || l[5] != 0u) {
                atomicExch(abort, 9u);
                break;
            }
        }
        cudamega_raise_yield(yield);
        rec[1 + 11u * pauses] = cudamega_wait_acks(acks + 1, n, CUDAMEGA_YIELD_LEAVE, abort, SPINS);
        rec[2 + 11u * pauses] = start;
        rec[3 + 11u * pauses] = cudamega_now_ns();
        return;
    }
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudamega_background_role(cudamega_bg_pad, progress, yield, nullptr, abort, acks + blockIdx.x, 1ull << 40, iters,
                             max_pause_ns, acc, &stop);
    if (threadIdx.x == 0u) atomicAdd(words + 3, (unsigned int)acc[0]);
}
`

// TestNativeBackgroundPauseLatency measures, on a device, how long the
// background role takes to acknowledge a pause: one CTA of 128 threads
// per SM, CTA 0 a controller that pauses the others 64 times and times
// each pause on %globaltimer from the raise to the last ack. It then
// repeats the pauses from the host, which writes the yield word with a
// stream memory write and reads the acks from mapped host memory on the
// host clock, an independent check on the device clock.
//
// It fails if the 95th percentile pause takes longer than the block time
// measured in the same run plus 5 µs, if any block runs while the role is
// paused, if no block runs between a resume and the next pause, if the
// 95th percentile resume takes longer than 10 µs, if the device clock's
// span of the run is not between 0.5 and 1.01 of the host's, or if the
// host's median pause latency is below the device's by more than 3 µs.
//
// CUDAMEGA_BG_ITERS sets the block (default 1024). CUDAMEGA_EPOCH_MUTANT
// names one of epochMutants to apply; the test then fails if it finds
// nothing wrong.
func TestNativeBackgroundPauseLatency(t *testing.T) {
	requireNative(t)
	if err := driver.Load(""); err != nil {
		t.Fatalf("load cuda driver: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("load nvrtc: %v", err)
	}
	iters := uint32(1024)
	if s := os.Getenv("CUDAMEGA_BG_ITERS"); s != "" {
		n, err := strconv.ParseUint(s, 10, 32)
		if err != nil || n == 0 || n > 1<<19 {
			t.Fatalf("CUDAMEGA_BG_ITERS=%q: want 1 to %d", s, 1<<19)
		}
		iters = uint32(n)
	}
	src, mutant := backgroundSource, os.Getenv("CUDAMEGA_EPOCH_MUTANT")
	if mutant != "" {
		i := slices.IndexFunc(epochMutants, func(m epochMutant) bool { return m.name == mutant })
		if i < 0 {
			t.Fatalf("CUDAMEGA_EPOCH_MUTANT=%q names no mutant", mutant)
		}
		m := epochMutants[i]
		src = mutateBackground(t, m.name, m.old, m.new)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	stream, err := dev.NewStreamWithFlags(driver.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	yieldStream, err := dev.NewStreamWithFlags(driver.StreamNonBlocking)
	if err != nil {
		t.Fatal(err)
	}
	defer yieldStream.Close()
	sms, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	target := fmt.Sprintf("sm_%d%d", major, minor)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	cm, err := compilePartitionedKernel(ctx, backgroundPadSource()+src+bgPauseKernel, target)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		t.Fatal(err)
	}
	defer mod.Close()
	kernel, err := mod.Function("bg_pause_latency")
	if err != nil {
		t.Fatal(err)
	}

	const pauses = 64
	dWords, err := cudamem.Alloc[uint32](dev, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer dWords.Free()
	dAcks, err := cudamem.Alloc[uint32](dev, sms)
	if err != nil {
		t.Fatal(err)
	}
	defer dAcks.Free()
	dRec, err := cudamem.Alloc[uint64](dev, 4+pauseRecWords*pauses)
	if err != nil {
		t.Fatal(err)
	}
	defer dRec.Free()
	hAcks, err := cudamem.AllocMapped[uint32](dev, sms)
	if err != nil {
		t.Fatal(err)
	}
	defer hAcks.Free()

	// notStarted is an ack value no CTA writes before its first block
	// boundary, and without the leave bit, which would count as an ack.
	const notStarted = 0x80000000
	launch := func(acks driver.DevicePtr, controller uint32) error {
		pWords, pRec := dWords.Ptr(), dRec.Ptr()
		n, maxPause := uint32(pauses), uint64(time.Second)
		args := []unsafe.Pointer{
			unsafe.Pointer(&pWords), unsafe.Pointer(&acks), unsafe.Pointer(&pRec),
			unsafe.Pointer(&n), unsafe.Pointer(&iters), unsafe.Pointer(&maxPause), unsafe.Pointer(&controller),
		}
		return stream.WithHandle(func(s driver.Stream) error {
			return kernel.Launch([3]uint32{uint32(sms), 1, 1}, [3]uint32{128, 1, 1}, 0, s, args)
		})
	}
	var bad []string
	fail := func(format string, args ...any) { bad = append(bad, fmt.Sprintf(format, args...)) }

	// Device controller.
	if err := dWords.CopyFromHost(make([]uint32, 4)); err != nil {
		t.Fatal(err)
	}
	acks := slices.Repeat([]uint32{notStarted}, sms)
	if err := dAcks.CopyFromHost(acks); err != nil {
		t.Fatal(err)
	}
	if err := dRec.CopyFromHost(make([]uint64, 4+pauseRecWords*pauses)); err != nil {
		t.Fatal(err)
	}
	// A first launch loads the module's code, which the host span of the
	// timed launch must not include.
	if err := launch(dAcks.Ptr(), 1); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	if err := dWords.CopyFromHost(make([]uint32, 4)); err != nil {
		t.Fatal(err)
	}
	if err := dAcks.CopyFromHost(acks); err != nil {
		t.Fatal(err)
	}
	// NVML's SM clock between launches is not the clock a launch runs at
	// (GB10 read 273 MHz idle and timed the same as at 2411 MHz), so read
	// it while the timed launch runs.
	smClock := nativeSMClock(t)
	done := make(chan struct{})
	clocks := make(chan []uint32)
	go func() {
		var cs []uint32
		for {
			select {
			case <-done:
				clocks <- cs
				return
			default:
			}
			if c, err := smClock(); err == nil {
				cs = append(cs, c)
			}
			time.Sleep(500 * time.Microsecond)
		}
	}()
	hostStart := time.Now()
	if err := launch(dAcks.Ptr(), 1); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	hostSpan := time.Since(hostStart)
	close(done)
	if cs := <-clocks; len(cs) > 0 {
		t.Logf("SM clock during the timed launch: %d to %d MHz (%d reads)", slices.Min(cs), slices.Max(cs), len(cs))
	}
	rec := make([]uint64, 4+pauseRecWords*pauses)
	if err := dRec.CopyToHost(rec); err != nil {
		t.Fatal(err)
	}
	words := make([]uint32, 4)
	if err := dWords.CopyToHost(words); err != nil {
		t.Fatal(err)
	}
	if err := dAcks.CopyToHost(acks); err != nil {
		t.Fatal(err)
	}
	if rec[0] != 0 {
		t.Fatalf("not every CTA started: wait result %#x, acks %v", rec[0], acks)
	}
	bg := uint64(sms - 1)
	var pauseLat, resumeLat, scans, blockTimes []time.Duration
	for k := range pauses {
		l := rec[1+pauseRecWords*k : 1+pauseRecWords*(k+1)]
		if l[4] != 0 || l[5] != 0 {
			fail("pause %d: wait results %#x, %#x", k, l[4], l[5])
			break
		}
		if l[2] != l[3] {
			fail("pause %d: progress %d after the last ack, %d 50 µs later: a block ran while paused", k, l[2], l[3])
		}
		pauseLat = append(pauseLat, time.Duration(l[0]))
		resumeLat = append(resumeLat, time.Duration(l[1]))
		scans = append(scans, time.Duration(l[10]))
		if l[6] <= l[8] {
			fail("pause %d: progress %d at the start of the run window and %d at the raise: no block ran", k, l[8], l[6])
			continue
		}
		blockTimes = append(blockTimes, time.Duration((l[7]-l[9])*bg/(l[6]-l[8])))
	}
	if len(pauseLat) == 0 || len(blockTimes) == 0 {
		if mutant != "" {
			t.Logf("mutant %q caught: %v", mutant, bad)
			return
		}
		t.Fatalf("no pause completed: %v", bad)
	}
	tail := rec[1+pauseRecWords*pauses:]
	if tail[0] != 0 {
		fail("leave: wait result %#x, acks %v", tail[0], acks)
	}
	for i, a := range acks[1:] {
		if a&YieldLeave == 0 {
			fail("leave: CTA %d ack %#x has no leave bit", i+1, a)
		}
	}
	deviceSpan := time.Duration(tail[2] - tail[1])
	// The host span adds launch and synchronization, which varied by 4 ms
	// between runs on GB10, so only the upper bound is tight.
	if r := float64(deviceSpan) / float64(hostSpan); r < 0.5 || r > 1.01 {
		fail("device clock span %v is %.3f of the host's %v, want 0.5 to 1.01", deviceSpan, r, hostSpan)
	}
	// The gates hold the 95th percentile, not every pause. On GB10, 20
	// runs at a stable SM clock had 6 of 1280 pauses over the block time
	// plus 5 µs, at most 2 in a run and up to 50.6 µs, beside blocks that
	// themselves stretched to 35 µs: stalls outside the protocol. Every
	// run's 95th percentile pause was at most 15.3 µs, 3 µs inside the gate.
	block := medianDuration(blockTimes)
	if p := quantileDuration(pauseLat, 0.95); p > block+5*time.Microsecond {
		fail("95th percentile pause %v, over the block time %v plus 5 µs", p, block)
	}
	if p := quantileDuration(resumeLat, 0.95); p > 10*time.Microsecond {
		fail("95th percentile resume %v, over 10 µs", p)
	}
	t.Logf("%s, %d SMs, %d iters: block %v (median of %d run windows, range %v to %v); progress %d",
		target, sms, iters, block, len(blockTimes), slices.Min(blockTimes), slices.Max(blockTimes), words[0])
	t.Logf("device pause latency: %s", durationQuantiles(pauseLat))
	t.Logf("device resume latency: %s", durationQuantiles(resumeLat))
	t.Logf("device wait for written acks: %s", durationQuantiles(scans))
	t.Logf("device span %v, host span %v", deviceSpan, hostSpan)

	// Host controller: every CTA runs the role, the yield word is set by a
	// stream memory write and the acks are read from mapped host memory.
	if err := dWords.CopyFromHost(make([]uint32, 4)); err != nil {
		t.Fatal(err)
	}
	h := hAcks.HostSlice()
	for i := range h {
		atomic.StoreUint32(&h[i], notStarted)
	}
	if err := launch(hAcks.DevicePtr(), 0); err != nil {
		t.Fatal(err)
	}
	waitAcks := func(w uint32) (time.Duration, error) {
		start := time.Now()
		for i := 0; i < len(h); {
			if a := atomic.LoadUint32(&h[i]); a == w || a&YieldLeave != 0 {
				i++
				continue
			}
			if time.Since(start) > time.Second {
				return 0, fmt.Errorf("CTA %d ack %#x, want %#x", i, atomic.LoadUint32(&h[i]), w)
			}
		}
		return time.Since(start), nil
	}
	setYield := func(w uint32) error {
		return yieldStream.WithHandle(func(s driver.Stream) error {
			return s.WriteValue32(dWords.Ptr()+4, w, driver.StreamWriteValueDefault)
		})
	}
	var hostLat []time.Duration
	err = func() error {
		if _, err := waitAcks(0); err != nil {
			return fmt.Errorf("start: %w", err)
		}
		var w uint32
		for k := range pauses {
			run := time.Now().Add(100*time.Microsecond + time.Duration(k*7919%30000))
			for time.Now().Before(run) {
			}
			w += YieldEpoch
			start := time.Now()
			if err := setYield(w); err != nil {
				return err
			}
			if _, err := waitAcks(w); err != nil {
				return fmt.Errorf("pause %d: %w", k, err)
			}
			hostLat = append(hostLat, time.Since(start))
			w += YieldEpoch
			if err := setYield(w); err != nil {
				return err
			}
			if _, err := waitAcks(w); err != nil {
				return fmt.Errorf("resume %d: %w", k, err)
			}
		}
		return nil
	}()
	if err != nil {
		fail("host controller: %v", err)
	}
	if err := setYield(YieldLeave); err != nil {
		t.Fatal(err)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	if len(hostLat) > 0 {
		t.Logf("host pause latency: %s", durationQuantiles(hostLat))
		if d, h := medianDuration(pauseLat), medianDuration(hostLat); h < d-3*time.Microsecond {
			fail("host median pause latency %v is below the device's %v by more than 3 µs", h, d)
		}
	}

	if mutant != "" {
		if len(bad) == 0 {
			t.Fatalf("mutant %q: the device test found nothing wrong", mutant)
		}
		t.Logf("mutant %q caught: %s", mutant, bad[0])
		return
	}
	for _, b := range bad {
		t.Error(b)
	}
}

func medianDuration(ds []time.Duration) time.Duration {
	s := slices.Clone(ds)
	slices.Sort(s)
	return s[len(s)/2]
}

func durationQuantiles(ds []time.Duration) string {
	s := slices.Clone(ds)
	slices.Sort(s)
	q := func(p float64) time.Duration { return s[int(p*float64(len(s)-1))] }
	return fmt.Sprintf("n=%d min %v p50 %v p90 %v max %v", len(s), s[0], q(0.5), q(0.9), s[len(s)-1])
}

// nativeSMClock returns a function reading device 0's SM clock in MHz
// through NVML. The function may be called from any goroutine.
func nativeSMClock(t *testing.T) func() (uint32, error) {
	t.Helper()
	if err := nvml.Load(""); err != nil {
		t.Fatalf("load nvml: %v", err)
	}
	if err := nvml.Init(); err != nil {
		t.Fatalf("nvml init: %v", err)
	}
	t.Cleanup(func() { nvml.Shutdown() })
	dev, err := nvml.NewDeviceByIndex(0)
	if err != nil {
		t.Fatalf("nvml device 0: %v", err)
	}
	return func() (uint32, error) { return dev.ClockInfo(nvml.ClockSm) }
}

// quantileDuration returns the q quantile of ds by the nearest rank below.
func quantileDuration(ds []time.Duration, q float64) time.Duration {
	s := slices.Sorted(slices.Values(ds))
	return s[int(q*float64(len(s)-1))]
}
