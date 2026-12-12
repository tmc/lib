//go:build linux

package cuda_test

import (
	"context"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// spinSource holds one thread on %globaltimer for ns nanoseconds.
const spinSource = `extern "C" __global__ void spin(unsigned long long ns) {
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
}`

type spinKernel struct {
	Spin *cuda.Kernel `cuda:"spin"`
}

// launchSpin enqueues a spin of d on s.
func (k *spinKernel) launch(s *cuda.Stream, d time.Duration) error {
	ns := uint64(d)
	return s.WithHandle(func(h driver.Stream) error {
		return k.Spin.LaunchRaw([3]uint32{1, 1, 1}, [3]uint32{1, 1, 1}, 0, h, []unsafe.Pointer{unsafe.Pointer(&ns)})
	})
}

func TestStreamSynchronizeCancelMidKernel(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	owners := cuda.NewTestOwners(t)
	owners.Add("device", dev.Close)
	cm, err := nvrtc.Compile(spinSource, nvrtc.WithDeviceArch(dev))
	if err != nil {
		t.Fatal(err)
	}
	var k spinKernel
	mod, err := cm.Bind(dev, &k)
	if err != nil {
		t.Fatal(err)
	}
	owners.Add("module", mod.Close)
	stream, err := dev.NewStream()
	if stream != nil {
		owners.Add("stream", stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}

	// A pending kernel goes through the driver wait and runs cleanups.
	var calls atomic.Int32
	stream.AddCleanup(func() { calls.Add(1) })
	if err := k.launch(stream, 2*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize = %v", err)
	}
	if n := calls.Load(); n != 1 {
		t.Fatalf("cleanup calls after Synchronize = %d, want 1", n)
	}

	// Cancel at 4ms into a 16ms kernel.
	calls.Store(0)
	stream.AddCleanup(func() { calls.Add(1) })
	if err := k.launch(stream, 16*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	launched := time.Now()
	ctx, cancel = context.WithCancel(context.Background())
	defer cancel()
	var cancelled atomic.Int64
	timer := time.AfterFunc(4*time.Millisecond, func() {
		cancelled.Store(time.Now().UnixNano())
		cancel()
	})
	defer timer.Stop()
	err = stream.Synchronize(ctx)
	returned := time.Now()
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Synchronize = %v, want %v", err, context.Canceled)
	}
	latency := returned.Sub(time.Unix(0, cancelled.Load()))
	t.Logf("cancel at %v after launch, Synchronize returned %v after cancel", time.Unix(0, cancelled.Load()).Sub(launched), latency)
	if latency > time.Millisecond {
		t.Errorf("Synchronize returned %v after cancel, want < 1ms", latency)
	}
	if n := calls.Load(); n != 0 {
		t.Fatalf("cleanup ran on cancellation: calls = %d", n)
	}

	// The abandoned wait holds only a read lock on the stream, so Query
	// returns immediately while the kernel is still running.
	idle, err := stream.Query()
	queried := time.Now()
	if err != nil || idle {
		t.Fatalf("Query after cancelled Synchronize = %v, %v; want false, nil", idle, err)
	}
	if d := queried.Sub(launched); d >= 12*time.Millisecond {
		t.Errorf("Query returned %v after launch of a 16ms kernel; want < 12ms", d)
	}
	if n := calls.Load(); n != 0 {
		t.Fatalf("cleanup ran before a successful Synchronize: calls = %d", n)
	}
	for i := range 2 {
		if err := stream.Synchronize(context.Background()); err != nil {
			t.Fatalf("Synchronize after cancel = %v", err)
		}
		if i == 0 {
			if d := time.Since(launched); d < 12*time.Millisecond {
				t.Errorf("Synchronize after cancel returned %v after launch of a 16ms kernel; want >= 12ms", d)
			}
		}
	}
	if n := calls.Load(); n != 1 {
		t.Fatalf("cleanup calls = %d, want 1", n)
	}

	// Cancel at 4ms into another 16ms kernel; Close acquires the write lock
	// and blocks until the abandoned driver wait finishes.
	if err := k.launch(stream, 16*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	launched = time.Now()
	ctx, cancel = context.WithCancel(context.Background())
	defer cancel()
	cancelled.Store(0)
	closeTimer := time.AfterFunc(4*time.Millisecond, func() {
		cancelled.Store(time.Now().UnixNano())
		cancel()
	})
	defer closeTimer.Stop()
	err = stream.Synchronize(ctx)
	returned = time.Now()
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Synchronize before Close = %v, want %v", err, context.Canceled)
	}
	latency = returned.Sub(time.Unix(0, cancelled.Load()))
	t.Logf("cancel before Close at %v after launch, Synchronize returned %v after cancel", time.Unix(0, cancelled.Load()).Sub(launched), latency)
	if latency > time.Millisecond {
		t.Errorf("Synchronize before Close returned %v after cancel, want < 1ms", latency)
	}
	if err := stream.Close(); err != nil {
		t.Fatal(err)
	}
	closed := time.Now()
	if d := closed.Sub(launched); d < 12*time.Millisecond {
		t.Errorf("Close returned %v after launch of a 16ms kernel; want it to wait for the kernel", d)
	}
}

func TestEventSynchronizeCancelMidKernel(t *testing.T) {
	dev := cudatest.RequireDevice(t)
	owners := cuda.NewTestOwners(t)
	owners.Add("device", dev.Close)
	cm, err := nvrtc.Compile(spinSource, nvrtc.WithDeviceArch(dev))
	if err != nil {
		t.Fatal(err)
	}
	var k spinKernel
	mod, err := cm.Bind(dev, &k)
	if err != nil {
		t.Fatal(err)
	}
	owners.Add("module", mod.Close)
	stream, err := dev.NewStream()
	if stream != nil {
		owners.Add("stream", stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	event, err := dev.NewEvent()
	if event != nil {
		owners.Add("event", event.Close)
	}
	if err != nil {
		t.Fatal(err)
	}

	// Pending work goes through the driver wait.
	if err := k.launch(stream, 2*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	if err := event.Record(stream); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	if err := event.Synchronize(ctx); err != nil {
		t.Fatalf("Synchronize = %v", err)
	}
	if done, err := event.Query(); err != nil || !done {
		t.Fatalf("Query after Synchronize = %v, %v; want true, nil", done, err)
	}

	// Cancel at 4ms into a 16ms kernel.
	if err := k.launch(stream, 16*time.Millisecond); err != nil {
		t.Fatal(err)
	}
	launched := time.Now()
	if err := event.Record(stream); err != nil {
		t.Fatal(err)
	}
	ctx, cancel = context.WithCancel(context.Background())
	defer cancel()
	var cancelled atomic.Int64
	timer := time.AfterFunc(4*time.Millisecond, func() {
		cancelled.Store(time.Now().UnixNano())
		cancel()
	})
	defer timer.Stop()
	err = event.Synchronize(ctx)
	returned := time.Now()
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Synchronize = %v, want %v", err, context.Canceled)
	}
	latency := returned.Sub(time.Unix(0, cancelled.Load()))
	t.Logf("cancel at %v after launch, Synchronize returned %v after cancel", time.Unix(0, cancelled.Load()).Sub(launched), latency)
	if latency > time.Millisecond {
		t.Errorf("Synchronize returned %v after cancel, want < 1ms", latency)
	}

	// The abandoned wait holds the event until the kernel ends, so Close
	// blocks until then.
	if err := event.Close(); err != nil {
		t.Fatal(err)
	}
	if d := time.Since(launched); d < 12*time.Millisecond {
		t.Errorf("Close returned %v after launch of a 16ms kernel; want it to wait for the kernel", d)
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		t.Fatalf("stream Synchronize after cancel = %v", err)
	}
}

// TestStreamSynchronizeWaitLatency compares the excess of host-observed wait
// time over device span for the old backoff wait, the current cancellable
// wait, and the blocking wait. It runs only with CUDA_SYNC_WAIT_AB=1;
// CUDA_SYNC_WAIT_SEED fixes the order and CUDA_SYNC_WAIT_OUT names a file
// for the raw samples.
func TestStreamSynchronizeWaitLatency(t *testing.T) {
	if os.Getenv("CUDA_SYNC_WAIT_AB") != "1" {
		t.Skip("set CUDA_SYNC_WAIT_AB=1 to run the wait latency comparison")
	}
	dev := cudatest.RequireDevice(t)
	owners := cuda.NewTestOwners(t)
	owners.Add("device", dev.Close)
	cm, err := nvrtc.Compile(spinSource, nvrtc.WithDeviceArch(dev))
	if err != nil {
		t.Fatal(err)
	}
	var k spinKernel
	mod, err := cm.Bind(dev, &k)
	if err != nil {
		t.Fatal(err)
	}
	owners.Add("module", mod.Close)
	stream, err := dev.NewStream()
	if stream != nil {
		owners.Add("stream", stream.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	start, err := dev.NewEvent()
	if start != nil {
		owners.Add("start", start.Close)
	}
	if err != nil {
		t.Fatal(err)
	}
	end, err := dev.NewEvent()
	if end != nil {
		owners.Add("end", end.Close)
	}
	if err != nil {
		t.Fatal(err)
	}

	cctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	arms := []struct {
		name string
		sync func() error
	}{
		{"old", func() error { return cuda.SynchronizeBackoff(stream, cctx) }},
		{"new", func() error { return stream.Synchronize(cctx) }},
		{"block", func() error { return stream.Synchronize(context.Background()) }},
	}
	sizes := []time.Duration{200 * time.Microsecond, 2 * time.Millisecond, 6 * time.Millisecond, 12 * time.Millisecond, 16 * time.Millisecond}
	const n = 200

	seed := time.Now().UnixNano()
	if v := os.Getenv("CUDA_SYNC_WAIT_SEED"); v != "" {
		if seed, err = strconv.ParseInt(v, 10, 64); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("seed %d", seed)
	type job struct{ arm, size int }
	var jobs []job
	for a := range arms {
		for s := range sizes {
			for range n {
				jobs = append(jobs, job{a, s})
			}
		}
	}
	rand.New(rand.NewSource(seed)).Shuffle(len(jobs), func(i, j int) { jobs[i], jobs[j] = jobs[j], jobs[i] })

	run := func(j job) (host, span time.Duration) {
		t0 := time.Now()
		if err := start.Record(stream); err != nil {
			t.Fatal(err)
		}
		if err := k.launch(stream, sizes[j.size]); err != nil {
			t.Fatal(err)
		}
		if err := end.Record(stream); err != nil {
			t.Fatal(err)
		}
		if err := arms[j.arm].sync(); err != nil {
			t.Fatal(err)
		}
		host = time.Since(t0)
		span, err := end.ElapsedSince(start)
		if err != nil {
			t.Fatal(err)
		}
		return host, span
	}
	for _, s := range []int{0, 4} {
		for a := range arms {
			run(job{a, s})
		}
	}
	excess := make([][][]time.Duration, len(arms))
	for a := range excess {
		excess[a] = make([][]time.Duration, len(sizes))
	}
	var raw strings.Builder
	fmt.Fprintf(&raw, "# seed %d\nseq\tarm\tsize_us\thost_ns\tspan_ns\texcess_ns\n", seed)
	for i, j := range jobs {
		host, span := run(j)
		excess[j.arm][j.size] = append(excess[j.arm][j.size], host-span)
		fmt.Fprintf(&raw, "%d\t%s\t%d\t%d\t%d\t%d\n", i, arms[j.arm].name, sizes[j.size].Microseconds(), host, span, host-span)
	}
	if out := os.Getenv("CUDA_SYNC_WAIT_OUT"); out != "" {
		if err := os.WriteFile(out, []byte(raw.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	type stat struct {
		median, p95, max time.Duration
		quanta           int
	}
	stats := make([][]stat, len(arms))
	t.Logf("%-6s %8s %10s %10s %10s %6s", "arm", "size", "median", "p95", "max", "quanta")
	for a := range arms {
		stats[a] = make([]stat, len(sizes))
		for s := range sizes {
			x := slices.Clone(excess[a][s])
			slices.Sort(x)
			buckets := map[int64]bool{}
			for _, d := range x {
				b := int64(d / (250 * time.Microsecond))
				if d < 0 {
					b-- // floor
				}
				buckets[b] = true
			}
			st := stat{x[len(x)/2], x[len(x)*95/100], x[len(x)-1], len(buckets)}
			stats[a][s] = st
			t.Logf("%-6s %8v %10v %10v %10v %6d", arms[a].name, sizes[s], st.median, st.p95, st.max, st.quanta)
		}
	}

	// Pass rule (preregistered): the new wait is within 20us of blocking at
	// the median and p95 for every size, and the old wait shows its
	// backoff steps, or the instrument cannot see them.
	const old, cur, block = 0, 1, 2
	abs := func(d time.Duration) time.Duration { return max(d, -d) }
	for s := range sizes {
		if d := abs(stats[cur][s].median - stats[block][s].median); d > 20*time.Microsecond {
			t.Errorf("size %v: new median differs from blocking by %v, want <= 20us", sizes[s], d)
		}
		if d := abs(stats[cur][s].p95 - stats[block][s].p95); d > 20*time.Microsecond {
			t.Errorf("size %v: new p95 differs from blocking by %v, want <= 20us", sizes[s], d)
		}
	}
	if m := stats[old][3].median; m < 2*time.Millisecond {
		t.Errorf("positive control: old median excess at %v is %v, want >= 2ms; the instrument does not see the backoff", sizes[3], m)
	}
	steps := 0
	for s := range sizes {
		if stats[old][s].median-stats[block][s].median >= 500*time.Microsecond {
			steps++
		}
	}
	if steps < 2 {
		t.Errorf("positive control: old wait exceeds blocking by >= 0.5ms at %d sizes, want >= 2", steps)
	}
}
