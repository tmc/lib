package hostemu

import (
	"bytes"
	"errors"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// fibers returns s on the fiber engine.
func fibers(s Schedule) Schedule {
	s.Fibers = true
	return s
}

// TestFiberMatchesThreads runs programs under each schedule on the default
// engine and on the fiber engine and requires the same bytes: the order in
// which blocks take tickets, a last-block reduction, and each thread's
// schedule-point state after a run of __syncthreads, which the fiber
// engine keeps per lane.
func TestFiberMatchesThreads(t *testing.T) {
	t.Parallel()
	const pointsSrc = `
__global__ void k(unsigned long long* state) {
    for (int i = 0; i < 4; ++i) __syncthreads();
    state[blockIdx.x * blockDim.x + threadIdx.x] = eg_emu_sched_state;
}`
	progs := []struct {
		name string
		p    Program
	}{
		{"order", Program{Source: orderSrc, Launch: "eg_emu_launch(dim3(8), dim3(64), 0, k, next, ticket)",
			Buffers: []Buffer{{"next", "unsigned", zeros(4)}, {"ticket", "unsigned", zeros(32)}}}},
		{"lastblock", Program{Source: "#define LAST_BY_INDEX 0\n" + lastBlockSrc, Launch: "eg_emu_launch(dim3(6), dim3(32), 0, k, partial, done, total)",
			Buffers: []Buffer{{"partial", "unsigned", zeros(4 * 6)}, {"done", "unsigned", zeros(4)}, {"total", "unsigned", zeros(4)}}}},
		{"points", Program{Source: pointsSrc, Launch: "eg_emu_launch(dim3(2), dim3(64), 0, k, state)",
			Buffers: []Buffer{{"state", "unsigned long long", zeros(8 * 128)}}}},
	}
	for _, pr := range progs {
		for _, s := range []Schedule{
			{},
			{Order: ReverseOrder},
			{Order: ShuffleOrder, Seed: 1},
			{Seed: 2, Points: true},
		} {
			p := pr.p
			p.Schedule = s
			want := run(t, p)
			p.Schedule = fibers(s)
			got := run(t, p)
			for _, b := range p.Buffers {
				if !bytes.Equal(got[b.Name], want[b.Name]) {
					t.Errorf("%s under %v: %s differs from the default engine's", pr.name, p.Schedule, b.Name)
				}
			}
		}
	}
}

// TestFiberGridBarrier runs the bounded grid barrier on the fiber engine:
// a concurrent launch passes it in every order, and a launch one block at a
// time, or with a block held back, times out on the virtual clock with no
// block passing.
func TestFiberGridBarrier(t *testing.T) {
	t.Parallel()
	const want = 10 + 20 + 30 + 40
	for _, s := range []Schedule{
		{Concurrent: true},
		{Concurrent: true, Order: ReverseOrder},
		{Concurrent: true, Order: ShuffleOrder, Seed: 5, Points: true},
	} {
		s = fibers(s)
		sums, abort, err := gridBarrier(t, s, time.Hour)
		if err != nil {
			t.Fatalf("schedule %v: %v", s, err)
		}
		if abort != 0 {
			t.Errorf("schedule %v: abort word %d, want 0", s, abort)
		}
		for b, got := range sums {
			if got != want {
				t.Errorf("schedule %v: block %d summed %d, want %d", s, b, got, want)
			}
		}
	}
	for _, s := range []Schedule{
		{ClockStep: time.Millisecond},
		{Concurrent: true, Stall: true, StallBlock: 2, ClockStep: time.Millisecond},
	} {
		s = fibers(s)
		sums, abort, err := gridBarrier(t, s, time.Hour)
		if err != nil {
			t.Fatalf("schedule %v: %v", s, err)
		}
		if abort != 2 {
			t.Errorf("schedule %v: abort word %d, want the deadline cause 2", s, abort)
		}
		for b, got := range sums {
			if got != ^uint32(0) {
				t.Errorf("schedule %v: block %d passed the barrier with sum %d", s, b, got)
			}
		}
	}
}

// TestFiberSpinYields checks the fiber engine's yield point in a spin
// wait: lane 0 runs first and waits for a flag that lane 1 of the same
// warp sets, which happens only if the spinning lane yields to it.
func TestFiberSpinYields(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void k(unsigned* flag, unsigned* ok) {
    if (threadIdx.x == 0)
        ok[0] = eg_emu_spin_until([&] { return std::atomic_ref<unsigned>(*flag).load() != 0u; }) ? 1u : 2u;
    if (threadIdx.x == 1) std::atomic_ref<unsigned>(*flag).store(1u);
}`
	out := run(t, Program{Source: src, Launch: "eg_emu_launch(dim3(1), dim3(32), 0, k, flag, ok)",
		Buffers:  []Buffer{{"flag", "unsigned", zeros(4)}, {"ok", "unsigned", zeros(4)}},
		Schedule: Schedule{Fibers: true}})
	if got := u32s(out["ok"])[0]; got != 1 {
		t.Errorf("spin wait result %d, want 1 (2: the wait gave up)", got)
	}
}

// TestFiberEngine checks that Schedule.Fibers selects the engine: on arm64
// each lane runs as a fiber, elsewhere on the pooled engine, and without it
// on the default engine.
func TestFiberEngine(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void k(unsigned* out) {
    out[threadIdx.x] = EG_EMU_FIBERS * 2u + (eg_emu_cur_warp->fiber_mode ? 1u : 0u);
}`
	p := Program{Source: src, Launch: "eg_emu_launch(dim3(1), dim3(32), 0, k, out)",
		Buffers: []Buffer{{"out", "unsigned", zeros(4 * 32)}}}
	// CUDAHOSTEMU_FLAGS may select the fiber engine for every program.
	if !strings.Contains(os.Getenv("CUDAHOSTEMU_FLAGS"), "EG_EMU_FIBERS") {
		if got := u32s(run(t, p)["out"]); slices.ContainsFunc(got, func(v uint32) bool { return v != 0 }) {
			t.Errorf("default engine: %v, want all 0", got)
		}
	}
	want := uint32(2)
	if runtime.GOARCH == "arm64" {
		want = 3
	}
	p.Schedule = Schedule{Fibers: true}
	if got := u32s(run(t, p)["out"]); slices.ContainsFunc(got, func(v uint32) bool { return v != want }) {
		t.Errorf("fiber engine: %v, want all %d", got, want)
	}
}

// TestFiberAtomicSpin checks how the fiber engine treats a lane that spins
// on atomics waiting for a lane of its own warp: with __nanosleep in the
// loop the lanes switch and the wait ends, and without it the run fails,
// naming the cause, after EG_EMU_WAIT_TIMEOUT_MS. The default engine runs
// both, as does Schedule.Fibers off arm64, where it selects the pooled
// thread engine rather than fibers.
func TestFiberAtomicSpin(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void k(unsigned* flag, unsigned* ok) {
    if (threadIdx.x == 0) {
        while (atomicAdd(flag, 0u) == 0u) {
#if NAP
            __nanosleep(100);
#endif
        }
        ok[0] = 1u;
    }
    if (threadIdx.x == 1) atomicExch(flag, 1u);
}`
	// CUDAHOSTEMU_FLAGS may select the fiber engine for every program.
	allFibers := strings.Contains(os.Getenv("CUDAHOSTEMU_FLAGS"), "EG_EMU_FIBERS")
	for _, tt := range []struct {
		name   string
		nap    bool
		fibers bool
	}{
		{"nanosleep/default", true, false},
		{"nanosleep/fibers", true, true},
		{"atomics only/default", false, false},
		{"atomics only/fibers", false, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			want := "" // error substring, or "" for success
			if !tt.nap && (tt.fibers || allFibers) && runtime.GOARCH == "arm64" {
				want = "with no fiber switch"
			}
			flags := []string{"-DNAP=0"}
			if tt.nap {
				flags[0] = "-DNAP=1"
			}
			ctx := testdeadline.Context(t)
			out, err := Run(ctx, t.TempDir(), Program{Source: src, Flags: flags,
				Launch:   `setenv("EG_EMU_WAIT_TIMEOUT_MS", "2000", 1); eg_emu_launch(dim3(1), dim3(32), 0, k, flag, ok)`,
				Buffers:  []Buffer{{"flag", "unsigned", zeros(4)}, {"ok", "unsigned", zeros(4)}},
				Schedule: Schedule{Fibers: tt.fibers}})
			if errors.Is(err, ErrNoCompiler) {
				t.Skip(err)
			}
			if want != "" {
				if err == nil || !strings.Contains(err.Error(), want) {
					t.Fatalf("err = %v, want %q", testdeadline.Err(ctx, err), want)
				}
				return
			}
			if err != nil {
				t.Fatal(testdeadline.Err(ctx, err))
			}
			if got := u32s(out["ok"])[0]; got != 1 {
				t.Errorf("ok = %d, want 1", got)
			}
		})
	}
}
