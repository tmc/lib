package cudalower

import (
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// The engine that patchHostEmuHeader puts into eg_emu_run_group runs each
// warp's lanes as fibers on one host thread (on arm64; elsewhere one thread
// per lane from a pool). These tests hold it to cudahostemu's schedule
// control: block order, concurrent launches, stalled blocks, the virtual
// clock and schedule points must mean the same under it as under
// cudahostemu.Run, which runs the unpatched header.

// fiberRun runs p through the patched engine.
func fiberRun(t *testing.T, p cudahostemu.Program) map[string][]byte {
	t.Helper()
	out, err := runProgram(t, p)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("schedule %v: %v", p.Schedule, err)
	}
	return out
}

// threadRun runs p through cudahostemu.Run.
func threadRun(t *testing.T, p cudahostemu.Program) map[string][]byte {
	t.Helper()
	out, err := cudahostemu.Run(t.Context(), t.TempDir(), p)
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("schedule %v: %v", p.Schedule, err)
	}
	return out
}

func le32s(b []byte) []uint32 {
	v := make([]uint32, len(b)/4)
	for i := range v {
		v[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return v
}

func le64s(b []byte) []uint64 {
	v := make([]uint64, len(b)/8)
	for i := range v {
		v[i] = binary.LittleEndian.Uint64(b[8*i:])
	}
	return v
}

// TestFiberBlockOrder checks that the fiber engine runs blocks in the
// schedule's order: thread 0 of each block takes a ticket.
func TestFiberBlockOrder(t *testing.T) {
	const src = `
__global__ void k(unsigned* next, unsigned* ticket) {
    if (threadIdx.x == 0) ticket[blockIdx.x] = atomicAdd(next, 1u);
}`
	tickets := func(s cudahostemu.Schedule) []uint32 {
		return le32s(fiberRun(t, cudahostemu.Program{Source: src, Launch: "eg_emu_launch(dim3(8), dim3(64), 0, k, next, ticket)",
			Buffers:  []cudahostemu.Buffer{{Name: "next", CType: "unsigned", Data: make([]byte, 4)}, {Name: "ticket", CType: "unsigned", Data: make([]byte, 32)}},
			Schedule: s})["ticket"])
	}
	for _, tt := range []struct {
		s    cudahostemu.Schedule
		want []uint32
	}{
		{cudahostemu.Schedule{}, []uint32{0, 1, 2, 3, 4, 5, 6, 7}},
		{cudahostemu.Schedule{Order: cudahostemu.ReverseOrder}, []uint32{7, 6, 5, 4, 3, 2, 1, 0}},
	} {
		if got := tickets(tt.s); !slices.Equal(got, tt.want) {
			t.Errorf("schedule %v: tickets %v, want %v", tt.s, got, tt.want)
		}
	}
	shuffle := cudahostemu.Schedule{Order: cudahostemu.ShuffleOrder, Seed: 1}
	got := tickets(shuffle)
	if slices.Equal(got, []uint32{0, 1, 2, 3, 4, 5, 6, 7}) {
		t.Errorf("schedule %v left grid order", shuffle)
	}
	// The thread engine draws the same permutation from the same seed.
	want := le32s(threadRun(t, cudahostemu.Program{Source: src, Launch: "eg_emu_launch(dim3(8), dim3(64), 0, k, next, ticket)",
		Buffers:  []cudahostemu.Buffer{{Name: "next", CType: "unsigned", Data: make([]byte, 4)}, {Name: "ticket", CType: "unsigned", Data: make([]byte, 32)}},
		Schedule: shuffle})["ticket"])
	if !slices.Equal(got, want) {
		t.Errorf("schedule %v: fiber tickets %v, thread tickets %v", shuffle, got, want)
	}
}

// TestFiberSchedulePoints checks that each fiber lane draws its schedule
// points from its own generator, seeded as cudahostemu seeds a thread's:
// after a run of __syncthreads every lane of two warps in two blocks holds
// the state that the thread engine's lane holds.
func TestFiberSchedulePoints(t *testing.T) {
	const src = `
__global__ void k(unsigned long long* state) {
    for (int i = 0; i < 4; ++i) __syncthreads();
    state[blockIdx.x * blockDim.x + threadIdx.x] = eg_emu_sched_state;
}`
	const threads = 2 * 64
	p := func(s cudahostemu.Schedule) cudahostemu.Program {
		return cudahostemu.Program{Source: src, Launch: "eg_emu_launch(dim3(2), dim3(64), 0, k, state)",
			Buffers:  []cudahostemu.Buffer{{Name: "state", CType: "unsigned long long", Data: make([]byte, 8*threads)}},
			Schedule: s}
	}
	for _, s := range []cudahostemu.Schedule{
		{Seed: 1, Points: true},
		{Seed: 2, Points: true, Order: cudahostemu.ReverseOrder},
	} {
		got := le64s(fiberRun(t, p(s))["state"])
		want := le64s(threadRun(t, p(s))["state"])
		if !slices.Equal(got, want) {
			t.Errorf("schedule %v: fiber lanes drew\n%x\nthread lanes drew\n%x", s, got, want)
		}
		if n := len(slices.Compact(slices.Sorted(slices.Values(got)))); n != threads {
			t.Errorf("schedule %v: %d distinct lane states, want %d", s, n, threads)
		}
	}
}

// gridBarrierSrc is a bounded grid barrier, as in cudahostemu's schedule
// tests: thread 0 of each block arrives and waits for every block, giving
// up with cause 2 after budget_ns of eg_emu_now_ns. A block that passes
// reads every block's value.
const fiberGridBarrierSrc = `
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

// TestFiberGridBarrier runs the bounded grid barrier under the fiber
// engine: a concurrent launch passes it in every order, and a launch one
// block at a time, or with a block held back, times out on the virtual
// clock with no block passing.
func TestFiberGridBarrier(t *testing.T) {
	const blocks = 4
	barrier := func(s cudahostemu.Schedule) ([]uint32, uint32) {
		out := fiberRun(t, cudahostemu.Program{Source: fiberGridBarrierSrc,
			Launch: fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(64), 0, k, value, arrived, abort_word, sum, %dull)", blocks, int64(time.Hour)),
			Buffers: []cudahostemu.Buffer{
				{Name: "value", CType: "unsigned", Data: make([]byte, 4*blocks)},
				{Name: "arrived", CType: "unsigned", Data: make([]byte, 4)},
				{Name: "abort_word", CType: "unsigned", Data: make([]byte, 4)},
				{Name: "sum", CType: "unsigned", Data: make([]byte, 4*blocks)},
			},
			Schedule: s})
		return le32s(out["sum"]), le32s(out["abort_word"])[0]
	}
	const want = 10 + 20 + 30 + 40
	for _, s := range []cudahostemu.Schedule{
		{Concurrent: true},
		{Concurrent: true, Order: cudahostemu.ReverseOrder},
		{Concurrent: true, Order: cudahostemu.ShuffleOrder, Seed: 5, Points: true},
	} {
		sums, abort := barrier(s)
		if abort != 0 {
			t.Errorf("schedule %v: abort word %d, want 0", s, abort)
		}
		for b, got := range sums {
			if got != want {
				t.Errorf("schedule %v: block %d summed %d, want %d", s, b, got, want)
			}
		}
	}
	for _, s := range []cudahostemu.Schedule{
		{ClockStep: time.Millisecond},
		{Concurrent: true, Stall: true, StallBlock: 2, ClockStep: time.Millisecond},
	} {
		sums, abort := barrier(s)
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
	const src = `
__global__ void k(unsigned* flag, unsigned* ok) {
    if (threadIdx.x == 0)
        ok[0] = eg_emu_spin_until([&] { return std::atomic_ref<unsigned>(*flag).load() != 0u; }) ? 1u : 2u;
    if (threadIdx.x == 1) std::atomic_ref<unsigned>(*flag).store(1u);
}`
	out := fiberRun(t, cudahostemu.Program{Source: src, Launch: "eg_emu_launch(dim3(1), dim3(32), 0, k, flag, ok)",
		Buffers: []cudahostemu.Buffer{{Name: "flag", CType: "unsigned", Data: make([]byte, 4)}, {Name: "ok", CType: "unsigned", Data: make([]byte, 4)}}})
	if got := le32s(out["ok"])[0]; got != 1 {
		t.Errorf("spin wait result %d, want 1 (2: the wait gave up)", got)
	}
}

// TestEmuPatchesApply checks that every edit of patchHostEmuHeader and
// every rewrite of fastEmuSource applies to the sources it is for, and
// that a source whose target has changed is an error naming the edit.
func TestEmuPatchesApply(t *testing.T) {
	hdr, err := cudahostemu.Source(cudahostemu.Header)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := patchHostEmuHeader(string(hdr)); err != nil {
		t.Fatalf("patchHostEmuHeader: %v", err)
	}
	// A changed target fails with the edit's name.
	const syncthreads = "inline void __syncthreads() {\n    eg_emu_sched_point();\n"
	if !strings.Contains(string(hdr), syncthreads) {
		t.Fatalf("header has no %q", syncthreads)
	}
	changed := strings.Replace(string(hdr), syncthreads, "inline void __syncthreads() {\n", 1)
	if _, err := patchHostEmuHeader(changed); err == nil || !strings.Contains(err.Error(), "(__syncthreads)") {
		t.Errorf("patchHostEmuHeader of a changed __syncthreads: %v, want an error naming the edit", err)
	}

	gemm, err := SkinnyGEMM{Name: "g", N: 8, K: 256, MaxM: 4, Weight: WeightBF16, Out: BF16}.Source()
	if err != nil {
		t.Fatal(err)
	}
	// pdlPrelude's no-op eg_emu_pdl_wait follows the real one, as in a PDL
	// chain's source; the rewrite must leave it alone.
	src := Prelude + cudahostemu.PDLHeader() + cudahostemu.CLCHeader() + pdlPrelude + gemm
	got, err := fastEmuSource(src)
	if err != nil {
		t.Fatalf("fastEmuSource: %v", err)
	}
	for _, want := range []string{
		"w->fiber_mode && w->active_mask == 0xffffffffu",
		"eg_warp_sum_many(&acc[0][0], R * M);",
		"eg_emu_cur_warp->yield_mbar(lock);",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("fastEmuSource output lacks %q", want)
		}
	}
	if n := strings.Count(got, "eg_emu_cur_warp->finish_mbar(lock);"); n != 2 {
		t.Errorf("fastEmuSource rewrote %d of the PDL and CLC waits, want 2", n)
	}
	for _, tt := range []struct {
		name, src, old, new string
	}{
		{"CLC wait", cudahostemu.CLCHeader(), "if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(5)) {", "if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(6)) {"},
		{"PDL wait", cudahostemu.PDLHeader(), "++b->delaying;\n        eg_emu_release_delayers(b);", "++b->delaying;\n        eg_emu_wake_delayers();"},
		{"skinny reduction loop", gemm, "#pragma unroll\n        for (int m = 0; m < M; ++m) acc[r][m] = eg_warp_sum", "        for (int m = 0; m < M; ++m) acc[r][m] = eg_warp_sum"},
	} {
		if !strings.Contains(tt.src, tt.old) {
			t.Fatalf("%s: source has no %q", tt.name, tt.old)
		}
		_, err := fastEmuSource(strings.Replace(tt.src, tt.old, tt.new, 1))
		if err == nil || !strings.Contains(err.Error(), "rewrite "+tt.name+":") {
			t.Errorf("fastEmuSource of a changed %s: %v, want an error naming it", tt.name, err)
		}
	}
}
