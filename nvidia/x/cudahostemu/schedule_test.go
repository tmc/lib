package cudahostemu

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// runErr is run for programs that may fail or hang: it returns Run's
// error, and kills a program that runs past a minute, so that a barrier a
// schedule should have completed or bounded fails instead of hanging.
func runErr(t *testing.T, p Program) (map[string][]byte, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(testdeadline.Context(t), time.Minute)
	defer cancel()
	out, err := Run(ctx, t.TempDir(), p)
	if errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	}
	return out, err
}

func TestScheduleFlags(t *testing.T) {
	for _, tt := range []struct {
		s    Schedule
		want string
	}{
		{Schedule{}, "default"},
		{Schedule{Order: ReverseOrder}, "-DEG_EMU_BLOCK_ORDER=1"},
		{Schedule{Order: ShuffleOrder, Seed: 7, Points: true}, "-DEG_EMU_BLOCK_ORDER=2 -DEG_EMU_SEED=7ull -DEG_EMU_SCHED_POINTS=1"},
		{Schedule{Concurrent: true, Stall: true, StallBlock: 0}, "-DEG_EMU_CONCURRENT=1 -DEG_EMU_STALL_BLOCK=0"},
		{Schedule{ClockStep: time.Microsecond}, "-DEG_EMU_CLOCK_STEP_NS=1000ull"},
		{Schedule{Fibers: true, Order: ReverseOrder}, "-DEG_EMU_BLOCK_ORDER=1 -DEG_EMU_FIBERS=1"},
	} {
		if got := tt.s.String(); got != tt.want {
			t.Errorf("%#v.String() = %q, want %q", tt.s, got, tt.want)
		}
	}
	for _, s := range []Schedule{
		{Order: 3},
		{Stall: true},
		{Concurrent: true, Stall: true, StallBlock: -1},
		{ClockStep: -1},
	} {
		if _, err := Run(testdeadline.Context(t), t.TempDir(), Program{Schedule: s}); err == nil || errors.Is(err, ErrNoCompiler) {
			t.Errorf("Run accepted schedule %#v: %v", s, err)
		}
	}
}

// orderSrc records the order in which blocks run: thread 0 of each block
// takes a ticket.
const orderSrc = `
__global__ void k(unsigned* next, unsigned* ticket) {
    if (threadIdx.x == 0) ticket[blockIdx.x] = atomicAdd(next, 1u);
}`

func blockOrder(t *testing.T, s Schedule) []uint32 {
	t.Helper()
	const blocks = 8
	return u32s(run(t, Program{Source: orderSrc, Launch: "eg_emu_launch(dim3(8), dim3(32), 0, k, next, ticket)",
		Buffers:  []Buffer{{"next", "unsigned", zeros(4)}, {"ticket", "unsigned", zeros(4 * blocks)}},
		Schedule: s})["ticket"])
}

func TestBlockOrder(t *testing.T) {
	t.Parallel()
	grid := blockOrder(t, Schedule{})
	if want := []uint32{0, 1, 2, 3, 4, 5, 6, 7}; !slices.Equal(grid, want) {
		t.Fatalf("grid order tickets %v, want %v", grid, want)
	}
	if got, want := blockOrder(t, Schedule{Order: ReverseOrder}), []uint32{7, 6, 5, 4, 3, 2, 1, 0}; !slices.Equal(got, want) {
		t.Fatalf("reverse order tickets %v, want %v", got, want)
	}
	a := blockOrder(t, Schedule{Order: ShuffleOrder, Seed: 1})
	if b := blockOrder(t, Schedule{Order: ShuffleOrder, Seed: 1}); !slices.Equal(a, b) {
		t.Fatalf("seed 1 shuffled to %v, then to %v", a, b)
	}
	if b := blockOrder(t, Schedule{Order: ShuffleOrder, Seed: 2}); slices.Equal(a, b) {
		t.Fatalf("seeds 1 and 2 both shuffled to %v", a)
	}
	if sorted := slices.Sorted(slices.Values(a)); !slices.Equal(sorted, grid) {
		t.Fatalf("shuffle tickets %v are not a permutation", a)
	}
	if slices.Equal(a, grid) {
		t.Fatalf("seed 1 left grid order")
	}
}

// lastBlockSrc sums one value per block into total. The block that
// finishes last does the final step; LAST_BY_INDEX picks it by index
// instead of by ticket, which is right only when blocks finish in grid
// order.
const lastBlockSrc = `
__global__ void k(unsigned* partial, unsigned* done, unsigned* total) {
    if (threadIdx.x != 0) return;
    partial[blockIdx.x] = blockIdx.x + 1;
    __threadfence();
    const unsigned ticket = atomicAdd(done, 1u);
#if LAST_BY_INDEX
    const bool last = blockIdx.x == gridDim.x - 1;
#else
    const bool last = ticket == gridDim.x - 1;
#endif
    if (last) {
        unsigned s = 0;
        for (unsigned b = 0; b < gridDim.x; ++b) s += partial[b];
        *total = s;
    }
}`

// TestBlockOrderFindsLastBlockBug shows that the order knob discriminates:
// picking the last block by index passes in grid order and fails once the
// blocks run in another order.
func TestBlockOrderFindsLastBlockBug(t *testing.T) {
	t.Parallel()
	total := func(byIndex bool, s Schedule) uint32 {
		def := "#define LAST_BY_INDEX 0\n"
		if byIndex {
			def = "#define LAST_BY_INDEX 1\n"
		}
		return u32s(run(t, Program{Source: def + lastBlockSrc, Launch: "eg_emu_launch(dim3(6), dim3(32), 0, k, partial, done, total)",
			Buffers:  []Buffer{{"partial", "unsigned", zeros(4 * 6)}, {"done", "unsigned", zeros(4)}, {"total", "unsigned", zeros(4)}},
			Schedule: s})["total"])[0]
	}
	const want = 1 + 2 + 3 + 4 + 5 + 6
	for _, s := range []Schedule{{}, {Order: ReverseOrder}, {Order: ShuffleOrder, Seed: 3}} {
		if got := total(false, s); got != want {
			t.Errorf("ticket kernel under %v: total %d, want %d", s, got, want)
		}
	}
	if got := total(true, Schedule{}); got != want {
		t.Errorf("index kernel in grid order: total %d, want %d", got, want)
	}
	if got := total(true, Schedule{Order: ReverseOrder}); got == want {
		t.Errorf("index kernel in reverse order: total %d; the order knob did not expose the bug", got)
	}
}

// gridBarrierSrc is a bounded grid barrier: thread 0 of each block
// arrives on a counter and waits for every block, giving up after
// budget_ns of eg_emu_now_ns with cause 2 in the abort word, and leaving at
// once if another block set the abort word, before or during the wait. After the
// barrier each block reads every block's value, so a barrier that let a
// block through early shows up as a wrong sum.
const gridBarrierSrc = `
__device__ bool grid_barrier(unsigned* arrived, unsigned* abort_word, unsigned long long budget_ns) {
    CUDAHOSTEMU_SHARED(unsigned, s_ok, [1]);
    if (threadIdx.x == 0) {
        s_ok[0] = atomicAdd(abort_word, 0u) == 0u;
        atomicAdd(arrived, 1u);
        const unsigned long long t0 = eg_emu_now_ns();
        while (s_ok[0] && atomicAdd(arrived, 0u) < gridDim.x) {
            if (atomicAdd(abort_word, 0u) != 0u) { s_ok[0] = 0u; break; }
            if (eg_emu_now_ns() - t0 > budget_ns) {
                atomicCAS(abort_word, 0u, 2u);
                s_ok[0] = 0u;
                break;
            }
        }
    }
    __syncthreads();
    return s_ok[0] != 0u;
}

__global__ void k(unsigned* value, unsigned* arrived, unsigned* abort_word, unsigned* sum, unsigned long long budget_ns) {
    if (threadIdx.x == 0) value[blockIdx.x] = 10u * (blockIdx.x + 1);
    __threadfence();
    if (!grid_barrier(arrived, abort_word, budget_ns)) {
        if (threadIdx.x == 0) sum[blockIdx.x] = ~0u;
        return;
    }
    if (threadIdx.x == 0) {
        unsigned s = 0;
        for (unsigned b = 0; b < gridDim.x; ++b) s += value[b];
        sum[blockIdx.x] = s;
    }
}`

const gridBlocks = 4

// gridBarrier runs gridBarrierSrc and returns each block's sum and the
// abort word.
func gridBarrier(t *testing.T, s Schedule, budget time.Duration) ([]uint32, uint32, error) {
	t.Helper()
	out, err := runErr(t, Program{Source: gridBarrierSrc,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(64), 0, k, value, arrived, abort_word, sum, %dull)", gridBlocks, int64(budget)),
		Buffers: []Buffer{
			{"value", "unsigned", zeros(4 * gridBlocks)},
			{"arrived", "unsigned", zeros(4)},
			{"abort_word", "unsigned", zeros(4)},
			{"sum", "unsigned", zeros(4 * gridBlocks)},
		},
		Schedule: s})
	if err != nil {
		return nil, 0, err
	}
	return u32s(out["sum"]), u32s(out["abort_word"])[0], nil
}

// TestConcurrentGridBarrier runs the bounded grid barrier as a cooperative
// grid under several block orders and seeded schedule points: every block
// must pass it and read every block's value.
func TestConcurrentGridBarrier(t *testing.T) {
	t.Parallel()
	const want = 10 + 20 + 30 + 40
	for _, s := range []Schedule{
		{Concurrent: true},
		{Concurrent: true, Order: ReverseOrder},
		{Concurrent: true, Order: ShuffleOrder, Seed: 5, Points: true},
		{Concurrent: true, Order: ShuffleOrder, Seed: 6, Points: true},
	} {
		// The budget is an hour of host time: only a barrier that never
		// completes reaches it.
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
}

// TestGridBarrierTimesOut checks the barrier's bound on the virtual
// clock, in host time that does not depend on the budget: run one block
// at a time, or with one block held back, the waiting blocks must give up
// with the deadline cause rather than hang, and no block may read the
// values.
func TestGridBarrierTimesOut(t *testing.T) {
	t.Parallel()
	for _, s := range []Schedule{
		{ClockStep: time.Millisecond},
		{Concurrent: true, Stall: true, StallBlock: 2, ClockStep: time.Millisecond},
		{Concurrent: true, Stall: true, StallBlock: 0, Order: ShuffleOrder, Seed: 9, ClockStep: time.Millisecond},
	} {
		start := time.Now()
		// On the host's clock an hour's budget would outlast the test; at
		// 1ms a read it is 3.6 million polls.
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
		t.Logf("schedule %v: %v", s, time.Since(start))
	}
}

func TestVirtualClock(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void k(unsigned long long* t) {
    if (threadIdx.x == 0) for (int i = 0; i < 3; ++i) t[i] = eg_emu_now_ns();
}`
	got := run(t, Program{Source: src, Launch: "eg_emu_launch(dim3(1), dim3(32), 0, k, t)",
		Buffers:  []Buffer{{"t", "unsigned long long", zeros(24)}},
		Schedule: Schedule{ClockStep: 250 * time.Nanosecond}})["t"]
	for i, want := range []uint32{250, 500, 750} {
		if v := u32s(got)[2*i]; v != want {
			t.Errorf("read %d = %d, want %d", i, v, want)
		}
	}
}

func TestConcurrentRefusesStaticShared(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void k(unsigned* out) {
    __shared__ unsigned s[4];
    s[threadIdx.x % 4] = threadIdx.x;
    __syncthreads();
    out[blockIdx.x] = s[0];
}`
	p := Program{Source: src, Launch: "eg_emu_launch(dim3(2), dim3(32), 0, k, out)",
		Buffers: []Buffer{{"out", "unsigned", zeros(8)}}}
	if _, err := runErr(t, p); err != nil {
		t.Fatalf("sequential launch: %v", err)
	}
	p.Schedule = Schedule{Concurrent: true, Seed: 11}
	_, err := runErr(t, p)
	if err == nil || !strings.Contains(err.Error(), "bytes of static __shared__ storage") {
		t.Fatalf("concurrent launch with static shared memory: %v", err)
	}
	if !strings.Contains(err.Error(), "-DEG_EMU_SEED=11ull -DEG_EMU_CONCURRENT=1") {
		t.Fatalf("error does not name the schedule to replay: %v", err)
	}
}

// TestSequentialGridBarrierFails is the control for the concurrent tests:
// one block at a time, an unbounded barrier cannot complete, and the
// emulator reports the stuck wait rather than hanging.
func TestSequentialGridBarrierFails(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void k(unsigned* arrived) {
    if (threadIdx.x == 0) {
        atomicAdd(arrived, 1u);
        if (!eg_emu_spin_until([&] { return std::atomic_ref<unsigned>(*arrived).load() >= gridDim.x; })) {
            std::fprintf(stderr, "barrier stuck in block %u\n", blockIdx.x);
            std::_Exit(3);
        }
    }
}`
	p := Program{Source: src, Launch: "eg_emu_launch(dim3(3), dim3(32), 0, k, arrived)",
		Buffers: []Buffer{{"arrived", "unsigned", zeros(4)}}}
	if _, err := runErr(t, p); err == nil || !strings.Contains(err.Error(), "barrier stuck in block 0") {
		t.Fatalf("sequential grid barrier: %v", err)
	}
	p.Schedule = Schedule{Concurrent: true}
	if _, err := runErr(t, p); err != nil {
		t.Fatalf("concurrent grid barrier: %v", err)
	}
}

// TestSchedulePointsReplay checks that schedule points draw from Seed:
// each thread's generator state after a run of schedule points is the same
// for the same seed, differs between seeds, threads and blocks, and does
// not move with points off.
func TestSchedulePointsReplay(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void k(unsigned long long* state) {
    for (int i = 0; i < 4; ++i) __syncthreads();
    state[blockIdx.x * blockDim.x + threadIdx.x] = eg_emu_sched_state;
}`
	draws := func(s Schedule) []uint64 {
		b := run(t, Program{Source: src, Launch: "eg_emu_launch(dim3(2), dim3(2), 0, k, state)",
			Buffers: []Buffer{{"state", "unsigned long long", zeros(8 * 4)}}, Schedule: s})["state"]
		out := make([]uint64, 4)
		for i := range out {
			out[i] = uint64(u32s(b)[2*i]) | uint64(u32s(b)[2*i+1])<<32
		}
		return out
	}
	off := draws(Schedule{Seed: 1})
	a := draws(Schedule{Seed: 1, Points: true})
	if b := draws(Schedule{Seed: 1, Points: true}); !slices.Equal(a, b) {
		t.Fatalf("seed 1 drew %x, then %x", a, b)
	}
	if b := draws(Schedule{Seed: 2, Points: true}); slices.Equal(a, b) {
		t.Fatalf("seeds 1 and 2 both drew %x", a)
	}
	if len(slices.Compact(slices.Sorted(slices.Values(a)))) != len(a) {
		t.Fatalf("threads drew the same state: %x", a)
	}
	if slices.Equal(a, off) {
		t.Fatalf("points on drew %x, the same as points off", a)
	}
}
