package cudamega

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestNativePartitionedYield starts a [PartitionedProgram] with a
// background role on a device and pauses and resumes the role from the
// host through its [PartitionedLaunch] until the foreground finishes.
// Each pause holds for 200 µs and counts only if the role was still
// running when it was asked: no ack had the leave bit. It fails if
//
//   - fewer than 8 pauses count,
//   - a background block runs while the role is paused,
//   - no background block runs between a resume and the next pause,
//   - the launch's receipt differs from [PartitionedProgram.SimulateCPU]
//     in train steps, sim frames or frame checksums,
//   - an ack lacks the leave bit after the launch,
//   - the role has not left 2 ms after the host sees the foreground's
//     leave word, or
//   - the median host-clock pause latency is over 50 µs.
//
// CUDAMEGA_YIELD_TRAIN_STEPS sets the train steps (default 10000, which
// gives about 50 pauses on GB10).
// CUDAMEGA_EPOCH_MUTANT names one of epochMutants or "ignore the leave
// word" to apply to the role; the test then fails if it finds nothing
// wrong.
func TestNativePartitionedYield(t *testing.T) {
	if os.Getenv("CUDA_MEGA_NATIVE") != "1" && os.Getenv("CUDAMEGA_NATIVE_TEST") != "1" {
		t.Skip("native qualification opt-in: CUDA_MEGA_NATIVE=1 or CUDAMEGA_NATIVE_TEST=1")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("CUDA_MEGA_NATIVE=1 / CUDAMEGA_NATIVE_TEST=1 requires running under the GPU lock")
	}
	if err := driver.Load(""); err != nil {
		t.Fatalf("load cuda driver: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("load nvrtc: %v", err)
	}
	var role string
	if name := os.Getenv("CUDAMEGA_EPOCH_MUTANT"); name != "" {
		ms := append(slices.Clone(epochMutants), epochMutant{
			name: "ignore the leave word",
			old:  "return leave != nullptr && cudamega_load_relaxed_ack(leave) != 0u ? CUDAMEGA_YIELD_LEAVE : 0u;",
			new:  "return 0u;",
		})
		i := slices.IndexFunc(ms, func(m epochMutant) bool { return m.name == name })
		if i < 0 {
			t.Fatalf("CUDAMEGA_EPOCH_MUTANT=%q names no mutant", name)
		}
		role = mutateBackground(t, name, ms[i].old, ms[i].new)
	}
	steps := uint32(10000)
	if s := os.Getenv("CUDAMEGA_YIELD_TRAIN_STEPS"); s != "" {
		n, err := strconv.ParseUint(s, 10, 32)
		if err != nil || n == 0 {
			t.Fatalf("CUDAMEGA_YIELD_TRAIN_STEPS=%q", s)
		}
		steps = uint32(n)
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
	target := os.Getenv("CUDA_MEGA_NATIVE_ARCH")
	if target == "" {
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			t.Fatal(err)
		}
		target = fmt.Sprintf("sm_%d%d", major, minor)
	}

	split := RoleSplit{TrainSMs: 8, ServeSMs: 2, SimSMs: 1, BackgroundSMs: 1, BlocksPerSM: 1, ThreadsPerCTA: 128}
	prog, err := DefaultPartitionedProgram(split, steps, 16, 12)
	if err != nil {
		t.Fatal(err)
	}
	prog.Background = BackgroundTile{Iters: 1024, Budget: 1 << 20}
	prog.roleSource = role
	weights := make([]float32, 64)
	for i := range weights {
		weights[i] = float32(math.Sin(float64(i+1)*0.23)) * 0.4
	}
	data := make([]int32, 32)
	for i := range data {
		data[i] = int32((i*7 + 5) % 31)
	}
	prompt := []int32{3, 11, 7, 19, 23, 5, 13, 29}
	want, err := prog.SimulateCPU(weights, data, prompt)
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	l, err := StartPartitionedProgram(ctx, dev, stream, target, prog, weights, data, prompt)
	if err != nil {
		t.Fatal(err)
	}
	// blocks reads the background role's progress, counters[9], beside
	// the running kernel, and notes when the foreground's leave word,
	// counters[12], is first seen set.
	var left time.Time
	blocks := func() uint32 {
		c := make([]uint32, 16)
		if err := l.counters.CopyToHost(c); err != nil {
			t.Fatal(err)
		}
		if c[12] != 0 && left.IsZero() {
			left = time.Now()
		}
		return c[9]
	}
	acks := l.yield.acks.HostSlice()
	running := func() bool {
		// An unset ack has no leave bit either: a CTA not yet at its
		// first boundary is running.
		for i := range acks {
			if atomic.LoadUint32(&acks[i])&YieldLeave == 0 {
				return true
			}
		}
		return false
	}
	var bad []string
	fail := func(format string, args ...any) { bad = append(bad, fmt.Sprintf(format, args...)) }
	var lat []time.Duration
	pauses := 0
	for k := 0; running() && left.IsZero(); k++ {
		before := blocks()
		start := time.Now()
		for time.Since(start) < time.Millisecond && blocks() == before {
		}
		t0 := time.Now()
		if err := l.Pause(ctx); err != nil {
			t.Fatalf("pause %d: %v", k, err)
		}
		d := time.Since(t0)
		paused := running()
		p1 := blocks()
		time.Sleep(200 * time.Microsecond)
		p2 := blocks()
		if err := l.Resume(ctx); err != nil {
			t.Fatalf("resume %d: %v", k, err)
		}
		if !paused {
			break
		}
		pauses++
		lat = append(lat, d)
		if p1 != p2 {
			fail("pause %d: background blocks %d after the acks, %d 200 µs later", k, p1, p2)
		}
		if p1 == before {
			fail("pause %d: no background block ran in the 1 ms before it", k)
		}
	}
	for running() && (left.IsZero() || time.Since(left) < 2*time.Millisecond) {
		blocks()
	}
	if running() {
		fail("the role still runs %v after the host saw the leave word", time.Since(left))
	}
	// Wait frees the acks, so read them once the kernel ends but before
	// Wait.
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	for i := range acks {
		if a := atomic.LoadUint32(&acks[i]); a&YieldLeave == 0 {
			fail("CTA %d ack %#x has no leave bit after the launch", i, a)
		}
	}
	r, err := l.Wait(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if pauses < 8 {
		fail("%d pauses while the role ran, want at least 8: raise CUDAMEGA_YIELD_TRAIN_STEPS", pauses)
	}
	if r.TrainStepsDone != want.TrainStepsDone || r.SimFramesDone != want.SimFramesDone || !slices.Equal(r.FrameChecksums, want.FrameChecksums) {
		fail("receipt train %d, frames %d; want %d, %d and the CPU's frame checksums", r.TrainStepsDone, r.SimFramesDone, want.TrainStepsDone, want.SimFramesDone)
	}
	if len(lat) > 0 {
		t.Logf("%d pauses, %d background blocks; host pause latency %s", pauses, r.BackgroundBlocks, durationQuantiles(lat))
		if m := medianDuration(lat); m > 50*time.Microsecond {
			fail("median pause latency %v, over 50 µs", m)
		}
	}
	if name := os.Getenv("CUDAMEGA_EPOCH_MUTANT"); name != "" {
		if len(bad) == 0 {
			t.Fatalf("mutant %q: the device test found nothing wrong", name)
		}
		t.Logf("mutant %q caught: %s", name, bad[0])
		return
	}
	for _, b := range bad {
		t.Error(b)
	}
}

// TestNativePartitionNotResident checks that a partitioned launch refuses,
// with [ErrNotResident], a split whose CTAs the device cannot hold at once:
// 8 CTAs of 1024 threads on every SM.
func TestNativePartitionNotResident(t *testing.T) {
	if os.Getenv("CUDA_MEGA_NATIVE") != "1" && os.Getenv("CUDAMEGA_NATIVE_TEST") != "1" {
		t.Skip("native qualification opt-in: CUDA_MEGA_NATIVE=1 or CUDAMEGA_NATIVE_TEST=1")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("CUDA_MEGA_NATIVE=1 / CUDAMEGA_NATIVE_TEST=1 requires running under the GPU lock")
	}
	if err := driver.Load(""); err != nil {
		t.Fatalf("load cuda driver: %v", err)
	}
	if err := nvrtc.Load(""); err != nil {
		t.Fatalf("load nvrtc: %v", err)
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
	sms, err := dev.MultiprocessorCount()
	if err != nil {
		t.Fatal(err)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	split := RoleSplit{TrainSMs: uint32(sms) - 3, ServeSMs: 1, SimSMs: 1, BackgroundSMs: 1, BlocksPerSM: 8, ThreadsPerCTA: 1024}
	prog, err := DefaultPartitionedProgram(split, 4, 4, 2)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	l, err := StartPartitionedProgram(ctx, dev, stream, fmt.Sprintf("sm_%d%d", major, minor), prog,
		make([]float32, 64), []int32{1, 2, 3}, []int32{1})
	if err == nil {
		r, werr := l.Wait(ctx)
		t.Fatalf("launch of %d CTAs of 1024 threads on %d SMs started; Wait: %+v, %v", split.TotalCTAs(), sms, r, werr)
	}
	if !errors.Is(err, ErrNotResident) {
		t.Fatalf("launch of %d CTAs of 1024 threads on %d SMs: %v, want ErrNotResident", split.TotalCTAs(), sms, err)
	}
	t.Log(err)
}
