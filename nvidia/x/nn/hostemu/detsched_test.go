package hostemu

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"strings"
	"testing"
	"time"
)

func f32Bytes(xs []float32) []byte {
	b := make([]byte, 4*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

func bytesToF32(b []byte) []float32 {
	xs := make([]float32, len(b)/4)
	for i := range xs {
		xs[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return xs
}

func u32Bytes(xs []uint32) []byte {
	b := make([]byte, 4*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint32(b[4*i:], x)
	}
	return b
}

func bytesToU32(b []byte) []uint32 {
	xs := make([]uint32, len(b)/4)
	for i := range xs {
		xs[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return xs
}

func countNonZero(b []byte) int {
	n := 0
	for _, v := range b {
		if v != 0 {
			n++
		}
	}
	return n
}

func compileDetOrSkip(t *testing.T, k DetKernel) *DetWorker {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	w, err := CompileDetWorker(ctx, t.TempDir(), k)
	if errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("CompileDetWorker: %v", err)
	}
	t.Cleanup(func() { _ = w.Close() })
	return w
}

// TestDetSchedReplayDeterministic verifies that both tape mode and seed mode
// replay identically 100/100 times, and that changing one byte changes the
// schedule hash.
func TestDetSchedReplayDeterministic(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void order_ticket(unsigned* next, unsigned* ticket) {
    if (threadIdx.x == 0) {
        ticket[blockIdx.x] = atomicAdd(next, 1u);
    }
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "order_ticket",
		Buffers: []DetBufferSpec{
			{Name: "next", CType: "unsigned"},
			{Name: "ticket", CType: "unsigned"},
		},
		SanCov: true,
	})

	ctx := context.Background()
	tapeA := []byte{3, 1, 5, 2, 0, 4, 7, 2, 1, 6, 3, 0, 2, 5, 1, 4}
	tapeB := bytes.Clone(tapeA)
	tapeB[0] = 6

	launch := func(tape []byte, useSeed bool, seed uint64) *DetResult {
		r, err := w.Run(ctx, DetLaunch{
			Grid:    Dim3{X: 8, Y: 1, Z: 1},
			Block:   Dim3{X: 1, Y: 1, Z: 1},
			SMCount: 48,
			Tape:    tape,
			UseSeed: useSeed,
			Seed:    seed,
			Buffers: [][]byte{make([]byte, 4), make([]byte, 4*8)},
		})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if r.Status != DetOK {
			t.Fatalf("status = %v, want ok", r.Status)
		}
		return r
	}

	first := launch(tapeA, false, 0)
	if first.TapeUsed == 0 {
		t.Fatal("expected nonzero TapeUsed")
	}
	for i := range 100 {
		got := launch(tapeA, false, 0)
		if got.ScheduleHash != first.ScheduleHash || !bytes.Equal(got.Buffers[1], first.Buffers[1]) {
			t.Fatalf("tape replay %d diverged: hash %#x vs %#x, tickets %v vs %v",
				i, got.ScheduleHash, first.ScheduleHash, bytesToU32(got.Buffers[1]), bytesToU32(first.Buffers[1]))
		}
		if !bytes.Equal(got.L1, first.L1) || !bytes.Equal(got.L2, first.L2) {
			t.Fatalf("tape replay %d coverage diverged", i)
		}
	}

	other := launch(tapeB, false, 0)
	if other.ScheduleHash == first.ScheduleHash {
		t.Fatalf("flipping tape[0] did not change ScheduleHash (%#x)", first.ScheduleHash)
	}

	seedFirst := launch(nil, true, 42)
	for i := range 100 {
		got := launch(nil, true, 42)
		if got.ScheduleHash != seedFirst.ScheduleHash || !bytes.Equal(got.Buffers[1], seedFirst.Buffers[1]) {
			t.Fatalf("seed replay %d diverged", i)
		}
	}
	seedOther := launch(nil, true, 43)
	if seedOther.ScheduleHash == seedFirst.ScheduleHash {
		t.Fatalf("seed 42 and 43 produced identical ScheduleHash %#x", seedFirst.ScheduleHash)
	}
}

// TestDetWorkerCounterResetAndDigest checks that L1/L2 counters reset cleanly
// between inputs and that the build digest is deterministic and sensitive to
// kernel edits.
func TestDetWorkerCounterResetAndDigest(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void branchy(unsigned* out, unsigned* shared_flag, int mode) {
    if (mode == 1) {
        atomicAdd(shared_flag, 1u);
        if (blockIdx.x % 2 == 0) {
            eg_det_store(&out[blockIdx.x], 11u);
        } else {
            eg_det_store(&out[blockIdx.x], 22u);
        }
    } else if (mode == 2) {
        for (int k = 0; k < 4; ++k) {
            if (k == 3) eg_det_store(&out[blockIdx.x], 33u);
        }
    } else {
        out[blockIdx.x] = 0u;
    }
}
`
	k := DetKernel{
		Source:     src,
		KernelName: "branchy",
		Buffers: []DetBufferSpec{
			{Name: "out", CType: "unsigned"},
			{Name: "shared_flag", CType: "unsigned"},
		},
		Scalars: []DetScalarSpec{
			{Name: "mode", CType: "int"},
		},
		SanCov:     true,
		L2Counters: 1024,
	}
	w1 := compileDetOrSkip(t, k)
	w2 := compileDetOrSkip(t, k)

	l1, l2 := w1.Layout(), w2.Layout()
	if l1.L1Counters == 0 {
		t.Fatalf("SanCov enabled but L1Counters = 0")
	}
	if l1 != l2 {
		t.Fatalf("same kernel compiled to different layouts: %+v vs %+v", l1, l2)
	}

	kMod := k
	kMod.Source += "\n// edited\n"
	w3 := compileDetOrSkip(t, kMod)
	if w3.Layout().Digest == l1.Digest {
		t.Fatalf("modified source kept identical digest %s", l1.Digest)
	}

	ctx := context.Background()
	runMode := func(mode uint64) *DetResult {
		r, err := w1.Run(ctx, DetLaunch{
			Grid:    Dim3{X: 4, Y: 1, Z: 1},
			Block:   Dim3{X: 1, Y: 1, Z: 1},
			SMCount: 48,
			Scalars: []uint64{mode},
			Buffers: [][]byte{make([]byte, 16), make([]byte, 4)},
		})
		if err != nil {
			t.Fatalf("Run(mode=%d): %v", mode, err)
		}
		if r.Status != DetOK {
			t.Fatalf("Run(mode=%d) status=%v", mode, r.Status)
		}
		return r
	}

	r1 := runMode(1)
	r0 := runMode(0)
	if countNonZero(r1.L1) <= countNonZero(r0.L1) {
		t.Fatalf("L1 did not reset or distinguish paths: mode1=%d mode0=%d", countNonZero(r1.L1), countNonZero(r0.L1))
	}
	if countNonZero(r1.L2) == 0 || countNonZero(r0.L2) != 0 {
		t.Fatalf("L2 did not reset: mode1=%d mode0=%d", countNonZero(r1.L2), countNonZero(r0.L2))
	}
}

// TestDetSchedVectorClockReleaseAcquire checks global WAR race detection on
// unordered resets, zero false positives under release/acquire + acquire fence,
// and catches a missing acquire fence mutant.
func TestDetSchedVectorClockReleaseAcquire(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void partial_reset(unsigned* acc, unsigned* reads, unsigned* seen, int k, int with_fence) {
    auto grid = cooperative_groups::this_grid();
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> ann(*reads);
    const int b = (int)blockIdx.x;
    if (b == 0) eg_det_store(acc, 42u);
    grid.sync();

    unsigned v = __ldcg(acc);
    seen[b] = v;
    if (b < k) {
        ann.fetch_add(1u, cuda::memory_order_release);
    }
    if (b == 0) {
        while (ann.load(cuda::memory_order_relaxed) < (unsigned)k) {
            __nanosleep(1);
        }
        if (with_fence) {
            cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
        }
        eg_det_store(acc, 0u);
    }
    grid.sync();
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "partial_reset",
		Buffers: []DetBufferSpec{
			{Name: "acc", CType: "unsigned"},
			{Name: "reads", CType: "unsigned"},
			{Name: "seen", CType: "unsigned"},
		},
		Scalars: []DetScalarSpec{
			{Name: "k", CType: "int"},
			{Name: "with_fence", CType: "int"},
		},
		SanCov: true,
	})

	ctx := context.Background()
	runCase := func(k, withFence uint64) *DetResult {
		r, err := w.Run(ctx, DetLaunch{
			Grid:    Dim3{X: 4, Y: 1, Z: 1},
			Block:   Dim3{X: 1, Y: 1, Z: 1},
			SMCount: 48,
			Scalars: []uint64{k, withFence},
			Buffers: [][]byte{make([]byte, 4), make([]byte, 4), make([]byte, 16)},
		})
		if err != nil {
			t.Fatalf("Run(k=%d, fence=%d): %v", k, withFence, err)
		}
		if r.Status != DetOK {
			t.Fatalf("Run(k=%d, fence=%d) status=%v", k, withFence, r.Status)
		}
		return r
	}

	// Fixed: all 4 blocks announce + acquire fence -> 0 races.
	clean := runCase(4, 1)
	if len(clean.Hazards) != 0 {
		t.Fatalf("clean release/acquire reported false-positive hazards: %+v", clean.Hazards)
	}

	// Partial: only first 2 blocks announce -> blocks 2,3 race with block 0 reset.
	partial := runCase(2, 1)
	if len(partial.Hazards) == 0 {
		t.Fatal("partial ordering (k=2 of 4) missed WAR race on blocks >= 2")
	}
	for _, h := range partial.Hazards {
		if h.Kind != HazardGlobalRace {
			t.Errorf("unexpected hazard kind %v, want %v", h.Kind, HazardGlobalRace)
		}
		if h.BlockA < 2 && h.BlockB < 2 {
			t.Errorf("false positive between ordered blocks %d and %d: %+v", h.BlockA, h.BlockB, h)
		}
	}

	// Missing acquire fence mutant: even with k=4, relaxed loads without acquire
	// fence do not establish happens-before -> race reported.
	noFence := runCase(4, 0)
	if len(noFence.Hazards) == 0 {
		t.Fatal("missing acquire fence mutant was not caught")
	}
}

// TestDetSchedWatchdogAndDeadlock checks the deterministic step-budget hang
// watchdog, oversubscribed grid.sync() deadlock detection, SM count reporting,
// and Go context timeout kill+restart recovery.
func TestDetSchedWatchdogAndDeadlock(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void spin_or_sync(unsigned* out, int mode) {
    if (mode == 0) {
        // Return observed SM count.
        if (threadIdx.x == 0) out[blockIdx.x] = eg_det_sm_count();
    } else if (mode == 1) {
        // Livelock spin with yield points -> hits deterministic MaxSteps watchdog.
        while (out[0] == 0u) {
            __nanosleep(1);
        }
    } else if (mode == 2) {
        // Cooperative grid.sync() -> deadlocks if grid > sm_count * blocks_per_sm.
        cooperative_groups::this_grid().sync();
        out[blockIdx.x] = 7u;
    } else {
        // Tight unyielding spin -> hits Go context timeout watchdog.
        volatile unsigned* p = out;
        while (*p == 0u) {}
    }
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "spin_or_sync",
		Buffers:    []DetBufferSpec{{Name: "out", CType: "unsigned"}},
		Scalars:    []DetScalarSpec{{Name: "mode", CType: "int"}},
	})

	ctx := context.Background()

	// SM count 48 vs 188.
	for _, sm := range []int{48, 188} {
		r, err := w.Run(ctx, DetLaunch{
			Grid:    Dim3{X: 2, Y: 1, Z: 1},
			Block:   Dim3{X: 1, Y: 1, Z: 1},
			SMCount: sm,
			Scalars: []uint64{0},
			Buffers: [][]byte{make([]byte, 8)},
		})
		if err != nil || r.Status != DetOK {
			t.Fatalf("sm=%d: err=%v status=%v", sm, err, r)
		}
		if got := bytesToU32(r.Buffers[0])[0]; int(got) != sm {
			t.Fatalf("eg_det_sm_count() = %d, want %d", got, sm)
		}
	}

	// Deterministic step-budget hang watchdog.
	hangRes, err := w.Run(ctx, DetLaunch{
		Grid:     Dim3{X: 2, Y: 1, Z: 1},
		Block:    Dim3{X: 1, Y: 1, Z: 1},
		SMCount:  48,
		MaxSteps: 200,
		Scalars:  []uint64{1},
		Buffers:  [][]byte{make([]byte, 8)},
	})
	if err != nil {
		t.Fatalf("hang run error: %v", err)
	}
	if hangRes.Status != DetHang {
		t.Fatalf("livelock status = %v, want %v", hangRes.Status, DetHang)
	}

	// Oversubscribed cooperative grid.sync() deadlock (grid=4 > sm=2*1).
	dlRes, err := w.Run(ctx, DetLaunch{
		Grid:        Dim3{X: 4, Y: 1, Z: 1},
		Block:       Dim3{X: 1, Y: 1, Z: 1},
		SMCount:     2,
		BlocksPerSM: 1,
		Scalars:     []uint64{2},
		Buffers:     [][]byte{make([]byte, 16)},
	})
	if err != nil {
		t.Fatalf("deadlock run error: %v", err)
	}
	if dlRes.Status != DetDeadlock {
		t.Fatalf("oversubscribed grid.sync status = %v, want %v", dlRes.Status, DetDeadlock)
	}

	// Go-side wall-clock timeout kills hung worker and restarts cleanly.
	tctx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
	defer cancel()
	if _, err := w.Run(tctx, DetLaunch{
		Grid:    Dim3{X: 1, Y: 1, Z: 1},
		Block:   Dim3{X: 1, Y: 1, Z: 1},
		SMCount: 48,
		Scalars: []uint64{3},
		Buffers: [][]byte{make([]byte, 4)},
	}); !errors.Is(err, ErrWorkerTimeout) {
		t.Fatalf("unyielding spin err = %v, want %v", err, ErrWorkerTimeout)
	}

	// Worker must recover lazily and run cleanly after a timeout kill.
	recRes, err := w.Run(ctx, DetLaunch{
		Grid:    Dim3{X: 2, Y: 1, Z: 1},
		Block:   Dim3{X: 1, Y: 1, Z: 1},
		SMCount: 48,
		Scalars: []uint64{0},
		Buffers: [][]byte{make([]byte, 8)},
	})
	if err != nil || recRes.Status != DetOK || bytesToU32(recRes.Buffers[0])[0] != 48 {
		t.Fatalf("post-timeout recovery failed: err=%v res=%+v", err, recRes)
	}

	// Non-deadline context.WithCancel also kills a hung worker, returns
	// context.Canceled, and lazily restarts on the next call.
	cctx, ccancel := context.WithCancel(ctx)
	defer ccancel()
	timer := time.AfterFunc(150*time.Millisecond, ccancel)
	defer timer.Stop()
	if _, err := w.Run(cctx, DetLaunch{
		Grid:    Dim3{X: 1, Y: 1, Z: 1},
		Block:   Dim3{X: 1, Y: 1, Z: 1},
		SMCount: 48,
		Scalars: []uint64{3},
		Buffers: [][]byte{make([]byte, 4)},
	}); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled spin err = %v, want %v", err, context.Canceled)
	}

	recCancel, err := w.Run(ctx, DetLaunch{
		Grid:    Dim3{X: 2, Y: 1, Z: 1},
		Block:   Dim3{X: 1, Y: 1, Z: 1},
		SMCount: 48,
		Scalars: []uint64{0},
		Buffers: [][]byte{make([]byte, 8)},
	})
	if err != nil || recCancel.Status != DetOK || bytesToU32(recCancel.Buffers[0])[0] != 48 {
		t.Fatalf("post-cancel recovery failed: err=%v res=%+v", err, recCancel)
	}
}

// TestDetSchedScopeEnforcement verifies memory-scope-aware vector clocks:
//   - .cta release/acquire and fences synchronize within the same CTA (0 races),
//   - .cta release/acquire and fences do NOT synchronize across different CTAs (race detected),
//   - .gpu and .sys release/acquire and fences synchronize across CTAs (0 races),
//   - omitting the acquire fence is caught as a race in both same-CTA and cross-CTA modes.
func TestDetSchedScopeEnforcement(t *testing.T) {
	t.Parallel()
	// Modes:
	//  0: direct .cta atomic_ref release/acquire
	//  1: __threadfence_block + relaxed .cta atomic_ref
	//  2: atomic_thread_fence(.cta) + relaxed .gpu atomic_ref (both sides .cta fence)
	//  3: __threadfence_block (release) + relaxed .gpu atomic_ref -> relaxed .gpu + __threadfence (acquire)
	//  4: __threadfence (release) + relaxed .gpu atomic_ref -> relaxed .gpu + __threadfence_block (acquire)
	//  5: mixed direct .cta release -> .gpu acquire
	//  6: direct .gpu atomic_ref release/acquire
	//  7: __threadfence + relaxed .gpu atomic_ref
	//  8: atomic_thread_fence(.gpu) + relaxed .gpu atomic_ref
	//  9: direct .sys atomic_ref + __threadfence_system
	// 10: missing acquire fence mutant (.gpu release fence + relaxed .gpu load, no acquire fence)
	// 11: missing acquire fence mutant (.cta release fence + relaxed .cta load, no acquire fence)
	const src = `
__global__ void scope_handoff(unsigned* data, unsigned* flag, unsigned* seen, int mode) {
    const bool is_prod = (blockIdx.x == 0 && threadIdx.x == 0);
    const bool is_cons = (gridDim.x > 1)
        ? (blockIdx.x == 1 && threadIdx.x == 0)
        : (blockIdx.x == 0 && threadIdx.x == 1);
    if (!is_prod && !is_cons) return;

    cuda::atomic_ref<unsigned, cuda::thread_scope_block>  f_cta(*flag);
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> f_gpu(*flag);
    cuda::atomic_ref<unsigned, cuda::thread_scope_system> f_sys(*flag);

    if (is_prod) {
        eg_det_store(data, 0x12345678u);
        switch (mode) {
            case 0:
                f_cta.store(1u, cuda::memory_order_release);
                break;
            case 1:
                __threadfence_block();
                f_cta.store(1u, cuda::memory_order_relaxed);
                break;
            case 2:
                cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_block);
                f_gpu.store(1u, cuda::memory_order_relaxed);
                break;
            case 3:
                __threadfence_block();
                f_gpu.store(1u, cuda::memory_order_relaxed);
                break;
            case 4:
                __threadfence();
                f_gpu.store(1u, cuda::memory_order_relaxed);
                break;
            case 5:
                f_cta.store(1u, cuda::memory_order_release);
                break;
            case 6:
                f_gpu.store(1u, cuda::memory_order_release);
                break;
            case 7:
                __threadfence();
                f_gpu.store(1u, cuda::memory_order_relaxed);
                break;
            case 8:
                cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
                f_gpu.store(1u, cuda::memory_order_relaxed);
                break;
            case 9:
                __threadfence_system();
                f_sys.store(1u, cuda::memory_order_relaxed);
                break;
            case 10:
                cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_device);
                f_gpu.store(1u, cuda::memory_order_relaxed);
                break;
            case 11:
                __threadfence_block();
                f_cta.store(1u, cuda::memory_order_relaxed);
                break;
        }
    } else {
        switch (mode) {
            case 0:
                while (f_cta.load(cuda::memory_order_acquire) == 0u) __nanosleep(1);
                break;
            case 1:
                while (f_cta.load(cuda::memory_order_relaxed) == 0u) __nanosleep(1);
                __threadfence_block();
                break;
            case 2:
                while (f_gpu.load(cuda::memory_order_relaxed) == 0u) __nanosleep(1);
                cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_block);
                break;
            case 3:
                while (f_gpu.load(cuda::memory_order_relaxed) == 0u) __nanosleep(1);
                __threadfence();
                break;
            case 4:
                while (f_gpu.load(cuda::memory_order_relaxed) == 0u) __nanosleep(1);
                __threadfence_block();
                break;
            case 5:
                while (f_gpu.load(cuda::memory_order_acquire) == 0u) __nanosleep(1);
                break;
            case 6:
                while (f_gpu.load(cuda::memory_order_acquire) == 0u) __nanosleep(1);
                break;
            case 7:
                while (f_gpu.load(cuda::memory_order_relaxed) == 0u) __nanosleep(1);
                __threadfence();
                break;
            case 8:
                while (f_gpu.load(cuda::memory_order_relaxed) == 0u) __nanosleep(1);
                cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_device);
                break;
            case 9:
                while (f_sys.load(cuda::memory_order_relaxed) == 0u) __nanosleep(1);
                __threadfence_system();
                break;
            case 10:
                while (f_gpu.load(cuda::memory_order_relaxed) == 0u) __nanosleep(1);
                // Missing acquire fence mutant (cross-CTA).
                break;
            case 11:
                while (f_cta.load(cuda::memory_order_relaxed) == 0u) __nanosleep(1);
                // Missing acquire fence mutant (same-CTA).
                break;
        }
        seen[0] = eg_det_load(data);
    }
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "scope_handoff",
		Buffers: []DetBufferSpec{
			{Name: "data", CType: "unsigned"},
			{Name: "flag", CType: "unsigned"},
			{Name: "seen", CType: "unsigned"},
		},
		Scalars: []DetScalarSpec{{Name: "mode", CType: "int"}},
	})

	ctx := context.Background()
	sameCTA := struct{ grid, block Dim3 }{Dim3{X: 1, Y: 1, Z: 1}, Dim3{X: 2, Y: 1, Z: 1}}
	crossCTA := struct{ grid, block Dim3 }{Dim3{X: 2, Y: 1, Z: 1}, Dim3{X: 1, Y: 1, Z: 1}}

	cases := []struct {
		name     string
		dims     struct{ grid, block Dim3 }
		mode     uint64
		wantRace bool
	}{
		// Same-CTA .cta sync -> 0 races.
		{name: "same_cta_direct_cta_atomic", dims: sameCTA, mode: 0, wantRace: false},
		{name: "same_cta_threadfence_block", dims: sameCTA, mode: 1, wantRace: false},
		{name: "same_cta_cta_fence_gpu_atomic", dims: sameCTA, mode: 2, wantRace: false},
		{name: "same_cta_rel_cta_fence_acq_gpu_fence", dims: sameCTA, mode: 3, wantRace: false},
		{name: "same_cta_rel_gpu_fence_acq_cta_fence", dims: sameCTA, mode: 4, wantRace: false},
		{name: "same_cta_mixed_cta_rel_gpu_acq", dims: sameCTA, mode: 5, wantRace: false},

		// Cross-CTA .cta sync -> race MUST be detected!
		{name: "cross_cta_direct_cta_atomic_race", dims: crossCTA, mode: 0, wantRace: true},
		{name: "cross_cta_threadfence_block_race", dims: crossCTA, mode: 1, wantRace: true},
		{name: "cross_cta_cta_fence_gpu_atomic_race", dims: crossCTA, mode: 2, wantRace: true},
		{name: "cross_cta_rel_cta_fence_acq_gpu_fence_race", dims: crossCTA, mode: 3, wantRace: true},
		{name: "cross_cta_rel_gpu_fence_acq_cta_fence_race", dims: crossCTA, mode: 4, wantRace: true},
		{name: "cross_cta_mixed_cta_rel_gpu_acq_race", dims: crossCTA, mode: 5, wantRace: true},

		// Cross-CTA .gpu / .sys sync -> 0 races.
		{name: "cross_cta_direct_gpu_atomic", dims: crossCTA, mode: 6, wantRace: false},
		{name: "cross_cta_threadfence", dims: crossCTA, mode: 7, wantRace: false},
		{name: "cross_cta_gpu_fence_api", dims: crossCTA, mode: 8, wantRace: false},
		{name: "cross_cta_sys_fence_and_atomic", dims: crossCTA, mode: 9, wantRace: false},

		// Missing acquire fence mutants -> race MUST be detected!
		{name: "cross_cta_missing_acq_fence_mutant", dims: crossCTA, mode: 10, wantRace: true},
		{name: "same_cta_missing_acq_fence_mutant", dims: sameCTA, mode: 11, wantRace: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, err := w.Run(ctx, DetLaunch{
				Grid:    tc.dims.grid,
				Block:   tc.dims.block,
				SMCount: 48,
				Scalars: []uint64{tc.mode},
				Buffers: [][]byte{make([]byte, 4), make([]byte, 4), make([]byte, 4)},
			})
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			if r.Status != DetOK {
				t.Fatalf("status = %v, want ok (hazards=%+v)", r.Status, r.Hazards)
			}
			if got := bytesToU32(r.Buffers[2])[0]; got != 0x12345678 {
				t.Fatalf("seen = %#x, want 0x12345678", got)
			}
			hasRawDataRace := false
			for _, h := range r.Hazards {
				if h.Kind == HazardGlobalRace && h.ConflictKind == DetConflictRAW {
					hasRawDataRace = true
				}
			}
			if tc.wantRace && !hasRawDataRace {
				t.Fatalf("expected RAW global race hazard, got %+v", r.Hazards)
			}
			if !tc.wantRace && len(r.Hazards) != 0 {
				t.Fatalf("expected 0 hazards, got %+v", r.Hazards)
			}
		})
	}
}

// TestDetSchedExactAllocASanAndMultiWave verifies:
//   - exact-size eg_det_buf allocations catch 1-byte OOB under ASan even after
//     a larger prior request (no std::vector capacity slack hiding OOB),
//   - ASan + mmap guard-paged fiber stacks survive hang aborts and recover cleanly,
//   - multi-wave launches with a smaller tail wave complete cleanly under ASan.
func TestDetSchedExactAllocASanAndMultiWave(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void asan_probe(uint8_t* buf, int n, int mode) {
    if (mode == 0) {
        // In-bounds write of every byte across all blocks.
        if (threadIdx.x == 0 && (int)blockIdx.x < n) {
            eg_det_store(&buf[blockIdx.x], static_cast<uint8_t>(blockIdx.x + 1));
        }
    } else if (mode == 1) {
        // Deliberate 1-byte out-of-bounds write past exact buffer size n.
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            buf[n] = 0x5au;
        }
    } else {
        // Yielding spin to exercise abandoned-fiber stack cleanup under ASan.
        while (buf[0] == 0u) {
            __nanosleep(1);
        }
    }
}
`
	ctx := context.Background()
	w, err := CompileDetWorker(ctx, t.TempDir(), DetKernel{
		Source:     src,
		KernelName: "asan_probe",
		Buffers:    []DetBufferSpec{{Name: "buf", CType: "uint8_t"}},
		Scalars: []DetScalarSpec{
			{Name: "n", CType: "int"},
			{Name: "mode", CType: "int"},
		},
		Flags: []string{"-fsanitize=address"},
	})
	if errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("CompileDetWorker(-fsanitize=address): %v", err)
	}
	t.Cleanup(func() { _ = w.Close() })

	// 1. Large prior request (1024 bytes) + multi-wave with smaller tail wave (5 blocks, SM=2 -> 2+2+1).
	r1, err := w.Run(ctx, DetLaunch{
		Grid:        Dim3{X: 5, Y: 1, Z: 1},
		Block:       Dim3{X: 1, Y: 1, Z: 1},
		SMCount:     2,
		BlocksPerSM: 1,
		Scalars:     []uint64{1024, 0},
		Buffers:     [][]byte{make([]byte, 1024)},
	})
	if err != nil || r1.Status != DetOK {
		t.Fatalf("multi-wave large run failed: err=%v res=%+v", err, r1)
	}
	for i := range 5 {
		if r1.Buffers[0][i] != byte(i+1) {
			t.Fatalf("buf[%d] = %d, want %d", i, r1.Buffers[0][i], i+1)
		}
	}

	// 2. Hang abort under ASan (abandons suspended fibers safely), followed by clean run.
	rHang, err := w.Run(ctx, DetLaunch{
		Grid:     Dim3{X: 3, Y: 1, Z: 1},
		Block:    Dim3{X: 1, Y: 1, Z: 1},
		SMCount:  48,
		MaxSteps: 100,
		Scalars:  []uint64{16, 2},
		Buffers:  [][]byte{make([]byte, 16)},
	})
	if err != nil || rHang.Status != DetHang {
		t.Fatalf("hang run under ASan: err=%v res=%+v, want DetHang", err, rHang)
	}

	// 3. Smaller request (16 bytes) with 1-byte OOB write at buf[16]: ASan MUST catch it!
	_, oobErr := w.Run(ctx, DetLaunch{
		Grid:    Dim3{X: 1, Y: 1, Z: 1},
		Block:   Dim3{X: 1, Y: 1, Z: 1},
		SMCount: 48,
		Scalars: []uint64{16, 1},
		Buffers: [][]byte{make([]byte, 16)},
	})
	if oobErr == nil {
		t.Fatal("expected ASan heap-buffer-overflow on 1-byte OOB write after 1024-byte request, got nil")
	}
	if !strings.Contains(oobErr.Error(), "heap-buffer-overflow") && !strings.Contains(oobErr.Error(), "AddressSanitizer") {
		t.Fatalf("expected AddressSanitizer heap-buffer-overflow in error, got: %v", oobErr)
	}

	// 4. Worker must restart cleanly after ASan trap and pass an in-bounds 16-byte run.
	rRec, err := w.Run(ctx, DetLaunch{
		Grid:    Dim3{X: 4, Y: 1, Z: 1},
		Block:   Dim3{X: 1, Y: 1, Z: 1},
		SMCount: 48,
		Scalars: []uint64{16, 0},
		Buffers: [][]byte{make([]byte, 16)},
	})
	if err != nil || rRec.Status != DetOK {
		t.Fatalf("post-ASan recovery run failed: err=%v res=%+v", err, rRec)
	}
}

func bytesToU64(b []byte) []uint64 {
	xs := make([]uint64, len(b)/8)
	for i := range xs {
		xs[i] = binary.LittleEndian.Uint64(b[8*i:])
	}
	return xs
}

// TestDetSchedFakeClock verifies the S1 deterministic fake clock:
//   - FrozenClock=true keeps eg_det_globaltimer() and clock64() frozen at 0ns,
//   - FrozenClock=false advances deterministically by +1ns when b==0 and
//     +(1<<(b&31))ns when b>0, resets to 0 per launch, and replays 100/100 identically,
//   - clock64() matches eg_det_globaltimer(),
//   - spinning on eg_det_globaltimer() yields so peer fibers run under both modes.
func TestDetSchedFakeClock(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void fake_clock_probe(uint64_t* out, unsigned* flag, int n, int mode) {
    if (mode == 0 || mode == 1) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            for (int i = 0; i < n; ++i) {
                out[i] = (mode == 1) ? static_cast<uint64_t>(clock64()) : eg_det_globaltimer();
            }
        }
        return;
    }
    // mode == 2: block 0 polls ready flag while reading eg_det_globaltimer(); block 1 sets flag.
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> ready(*flag);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint64_t t0 = eg_det_globaltimer();
        uint64_t last = t0;
        while (ready.load(cuda::memory_order_acquire) == 0u) {
            last = eg_det_globaltimer();
        }
        out[0] = t0;
        out[1] = last;
    } else if (blockIdx.x == 1 && threadIdx.x == 0) {
        ready.store(1u, cuda::memory_order_release);
    }
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "fake_clock_probe",
		Buffers: []DetBufferSpec{
			{Name: "out", CType: "uint64_t"},
			{Name: "flag", CType: "unsigned"},
		},
		Scalars: []DetScalarSpec{
			{Name: "n", CType: "int"},
			{Name: "mode", CType: "int"},
		},
	})

	ctx := context.Background()
	tape := []byte{0, 1, 5, 30, 31, 32, 33}
	const nReads = 8 // 8th read exercises tape overrun -> b=0 -> +1ns.
	wantTimes := []uint64{
		1,          // b=0  -> +1
		3,          // b=1  -> +(1<<1)=2
		35,         // b=5  -> +(1<<5)=32
		1073741859, // b=30 -> +(1<<30)=1073741824
		3221225507, // b=31 -> +(1<<31)=2147483648
		3221225508, // b=32 -> +(1<<(32&31))=1
		3221225510, // b=33 -> +(1<<(33&31))=2
		3221225511, // overrun -> b=0 -> +1
	}

	runSingle := func(tBytes []byte, mode uint64, frozen bool) *DetResult {
		r, err := w.Run(ctx, DetLaunch{
			Grid:        Dim3{X: 1, Y: 1, Z: 1},
			Block:       Dim3{X: 1, Y: 1, Z: 1},
			SMCount:     48,
			Tape:        tBytes,
			FrozenClock: frozen,
			Scalars:     []uint64{nReads, mode},
			Buffers:     [][]byte{make([]byte, 8*nReads), make([]byte, 4)},
		})
		if err != nil {
			t.Fatalf("Run(mode=%d, frozen=%v): %v", mode, frozen, err)
		}
		if r.Status != DetOK {
			t.Fatalf("Run(mode=%d, frozen=%v) status=%v, want ok", mode, frozen, r.Status)
		}
		return r
	}

	// (a) Frozen clock stays at 0 across all reads for both eg_det_globaltimer() and clock64().
	for _, mode := range []uint64{0, 1} {
		r := runSingle(tape, mode, true)
		got := bytesToU64(r.Buffers[0])
		for i, v := range got {
			if v != 0 {
				t.Fatalf("frozen mode=%d out[%d] = %d, want 0", mode, i, v)
			}
		}
		if r.TapeUsed != 0 || r.TapeOverrun {
			t.Fatalf("frozen mode=%d consumed tape: used=%d overrun=%v", mode, r.TapeUsed, r.TapeOverrun)
		}
	}

	// (b) Fake clock advances deterministically and replays 100/100 identically.
	first := runSingle(tape, 0, false)
	gotFirst := bytesToU64(first.Buffers[0])
	for i, want := range wantTimes {
		if gotFirst[i] != want {
			t.Fatalf("fake clock out[%d] = %d, want %d (full=%v)", i, gotFirst[i], want, gotFirst)
		}
	}
	if first.TapeUsed != len(tape) || !first.TapeOverrun {
		t.Fatalf("fake clock tape stats: used=%d (want %d) overrun=%v (want true)",
			first.TapeUsed, len(tape), first.TapeOverrun)
	}
	for i := range 100 {
		got := runSingle(tape, 0, false)
		if got.ScheduleHash != first.ScheduleHash || !bytes.Equal(got.Buffers[0], first.Buffers[0]) {
			t.Fatalf("fake clock replay %d diverged: hash %#x vs %#x", i, got.ScheduleHash, first.ScheduleHash)
		}
	}

	// Flipping one tape byte changes the timestamp and ScheduleHash.
	tapeMut := bytes.Clone(tape)
	tapeMut[2] = 6 // +(1<<6)=64 instead of 32
	mut := runSingle(tapeMut, 0, false)
	if mut.ScheduleHash == first.ScheduleHash {
		t.Fatalf("mutating tape[2] kept identical ScheduleHash %#x", first.ScheduleHash)
	}
	if got := bytesToU64(mut.Buffers[0])[2]; got != 3+64 {
		t.Fatalf("mutated out[2] = %d, want %d", got, 3+64)
	}

	// (c) clock64() alias matches eg_det_globaltimer() exactly.
	clk64 := runSingle(tape, 1, false)
	if !bytes.Equal(clk64.Buffers[0], first.Buffers[0]) || clk64.TapeUsed != first.TapeUsed {
		t.Fatalf("clock64() diverged from eg_det_globaltimer(): got=%v want=%v",
			bytesToU64(clk64.Buffers[0]), gotFirst)
	}

	// (d) Multi-fiber poll yields cleanly under both frozen and fake clocks.
	for _, frozen := range []bool{true, false} {
		r, err := w.Run(ctx, DetLaunch{
			Grid:        Dim3{X: 2, Y: 1, Z: 1},
			Block:       Dim3{X: 1, Y: 1, Z: 1},
			SMCount:     48,
			Tape:        []byte{1, 30, 1, 30, 0, 0, 0, 0},
			FrozenClock: frozen,
			Scalars:     []uint64{2, 2},
			Buffers:     [][]byte{make([]byte, 16), make([]byte, 4)},
		})
		if err != nil || r.Status != DetOK {
			t.Fatalf("multi-fiber poll frozen=%v: err=%v res=%+v", frozen, err, r)
		}
		ts := bytesToU64(r.Buffers[0])
		if frozen && (ts[0] != 0 || ts[1] != 0) {
			t.Fatalf("multi-fiber frozen clock advanced: %v", ts)
		}
		if !frozen && ts[0] == 0 {
			t.Fatalf("multi-fiber fake clock did not advance: %v", ts)
		}
	}
}

// TestDetSchedSpinUntilDeadlockAndLive verifies S2 semantics:
//   - (a) eg_det_spin_until waiting on an unreachable count returns DetDeadlock
//     with identical Steps at MaxSteps=200_000 and MaxSteps=10_000_000,
//   - (b) long-but-live 50,000-step producer + eg_det_spin_until consumer
//     completes DetOK (while unannotated spin hits DetHang),
//   - (c) per-block slot refill launches block 2 when block 0 exits while
//     block 1 is parked, waking block 1 with 0 races and exact data handoff,
//   - (d) clock rule (b) quiescence jump wakes eg_det_spin_until waiting on
//     eg_det_globaltimer() >= 1_000_000 when !FrozenClock, and returns
//     DetDeadlock when FrozenClock is true.
func TestDetSchedSpinUntilDeadlockAndLive(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void s2_probe(unsigned* flag, unsigned* data, uint64_t* out, int mode, int target) {
    if (mode == 0) {
        // (a) K4-like spin waiting on unreachable arrived count via eg_det_spin_until.
        if (threadIdx.x != 0) return;
        atomicAdd(flag, 1u);
        if (blockIdx.x == 0) {
            eg_det_spin_until([&] { return atomicAdd(flag, 0u) >= (unsigned)target; });
            out[0] = atomicAdd(flag, 0u);
        }
    } else if (mode == 1 || mode == 2) {
        // (b) K6-like long-but-live: block 1 performs target yielding increments;
        // block 0 waits either via unannotated spin (mode=1) or eg_det_spin_until (mode=2).
        if (threadIdx.x != 0) return;
        if (blockIdx.x == 1) {
            for (int i = 0; i < target; ++i) {
                atomicAdd(flag, 1u);
            }
        } else if (blockIdx.x == 0) {
            if (mode == 1) {
                while (atomicAdd(flag, 0u) < (unsigned)target) {
                    __nanosleep(1);
                }
            } else {
                eg_det_spin_until([&] { return atomicAdd(flag, 0u) >= (unsigned)target; });
            }
            out[0] = atomicAdd(flag, 0u);
        }
    } else if (mode == 3) {
        // (c) Slot refill: grid=4, sm=2, blocks_per_sm=1.
        // Block 0 exits immediately; block 1 parks waiting for block 2;
        // slot refill launches block 2 into slot 0, which writes data and
        // release-stores flag, waking block 1 cleanly across slot refills.
        if (threadIdx.x != 0) return;
        cuda::atomic_ref<unsigned, cuda::thread_scope_device> ready(*flag);
        if (blockIdx.x == 0) {
            return;
        } else if (blockIdx.x == 1) {
            eg_det_spin_until([&] { return ready.load(cuda::memory_order_acquire) != 0u; });
            out[0] = eg_det_load(data);
        } else if (blockIdx.x == 2) {
            eg_det_store(data, 0xcafebabeu);
            ready.store(1u, cuda::memory_order_release);
        }
    } else if (mode == 4) {
        // (d) Clock rule (b): quiescence clock jump wakes spin_until on globaltimer.
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            eg_det_spin_until([&] { return eg_det_globaltimer() >= (uint64_t)target; });
            out[0] = eg_det_globaltimer();
        }
    }
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "s2_probe",
		Buffers: []DetBufferSpec{
			{Name: "flag", CType: "unsigned"},
			{Name: "data", CType: "unsigned"},
			{Name: "out", CType: "uint64_t"},
		},
		Scalars: []DetScalarSpec{
			{Name: "mode", CType: "int"},
			{Name: "target", CType: "int"},
		},
	})

	ctx := context.Background()

	// (a) K4-like unreachable count: DetDeadlock with identical Steps at 200k vs 10M.
	t.Run("unreachable_spin_deadlock_steps_invariant", func(t *testing.T) {
		runBudget := func(maxSteps int) *DetResult {
			r, err := w.Run(ctx, DetLaunch{
				Grid:     Dim3{X: 48, Y: 1, Z: 1},
				Block:    Dim3{X: 1, Y: 1, Z: 1},
				SMCount:  48,
				MaxSteps: maxSteps,
				Scalars:  []uint64{0, 64},
				Buffers:  [][]byte{make([]byte, 4), make([]byte, 4), make([]byte, 8)},
			})
			if err != nil {
				t.Fatalf("Run(maxSteps=%d): %v", maxSteps, err)
			}
			if r.Status != DetDeadlock {
				t.Fatalf("maxSteps=%d status = %v, want %v", maxSteps, r.Status, DetDeadlock)
			}
			return r
		}
		r200k := runBudget(200_000)
		r10m := runBudget(10_000_000)
		if r200k.Steps != r10m.Steps {
			t.Fatalf("Steps varied with MaxSteps: 200k=%d vs 10M=%d", r200k.Steps, r10m.Steps)
		}
		if r200k.Steps == 0 || r200k.Steps >= 200_000 {
			t.Fatalf("unexpected deadlock step count %d", r200k.Steps)
		}
		foundSpinDeadlock := false
		for _, h := range r200k.Hazards {
			if h.Kind == HazardDeadlock && strings.Contains(h.Detail, "spin=1") {
				foundSpinDeadlock = true
			}
		}
		if !foundSpinDeadlock {
			t.Fatalf("expected HazardDeadlock with spin=1 detail, got %+v", r200k.Hazards)
		}
	})

	// (b) K6-like long-but-live: 50,000 producer increments (~50k steps) within
	// MaxSteps=80_000; unannotated FIFO polling doubles steps to ~100k -> DetHang,
	// while eg_det_spin_until predicate re-checks cost 0 steps -> DetOK (~50k steps).
	t.Run("long_but_live_spin_until_vs_unannotated", func(t *testing.T) {
		const target = 50_000
		const budget = 80_000

		unann, err := w.Run(ctx, DetLaunch{
			Grid:     Dim3{X: 2, Y: 1, Z: 1},
			Block:    Dim3{X: 1, Y: 1, Z: 1},
			SMCount:  48,
			MaxSteps: budget,
			Scalars:  []uint64{1, target},
			Buffers:  [][]byte{make([]byte, 4), make([]byte, 4), make([]byte, 8)},
		})
		if err != nil {
			t.Fatalf("unannotated Run: %v", err)
		}
		if unann.Status != DetHang {
			t.Fatalf("unannotated status = %v (steps=%d), want %v", unann.Status, unann.Steps, DetHang)
		}

		ann, err := w.Run(ctx, DetLaunch{
			Grid:     Dim3{X: 2, Y: 1, Z: 1},
			Block:    Dim3{X: 1, Y: 1, Z: 1},
			SMCount:  48,
			MaxSteps: budget,
			Scalars:  []uint64{2, target},
			Buffers:  [][]byte{make([]byte, 4), make([]byte, 4), make([]byte, 8)},
		})
		if err != nil {
			t.Fatalf("annotated Run: %v", err)
		}
		if ann.Status != DetOK {
			t.Fatalf("annotated status = %v (steps=%d hazards=%+v), want %v", ann.Status, ann.Steps, ann.Hazards, DetOK)
		}
		if ann.Steps > 55_000 {
			t.Fatalf("annotated spin burned too many steps: %d (predicate re-checks must cost 0 steps)", ann.Steps)
		}
		if got := bytesToU64(ann.Buffers[2])[0]; got != target {
			t.Fatalf("annotated out[0] = %d, want %d", got, target)
		}
		if len(ann.Hazards) != 0 {
			t.Fatalf("annotated run reported unexpected hazards: %+v", ann.Hazards)
		}
	})

	// (c) Per-block slot refill: grid=4, sm=2, blocks_per_sm=1.
	t.Run("per_block_slot_refill_wakes_parked_block", func(t *testing.T) {
		r, err := w.Run(ctx, DetLaunch{
			Grid:        Dim3{X: 4, Y: 1, Z: 1},
			Block:       Dim3{X: 1, Y: 1, Z: 1},
			SMCount:     2,
			BlocksPerSM: 1,
			Scalars:     []uint64{3, 0},
			Buffers:     [][]byte{make([]byte, 4), make([]byte, 4), make([]byte, 8)},
		})
		if err != nil {
			t.Fatalf("slot refill Run: %v", err)
		}
		if r.Status != DetOK {
			t.Fatalf("slot refill status = %v (hazards=%+v), want %v", r.Status, r.Hazards, DetOK)
		}
		if got := bytesToU64(r.Buffers[2])[0]; got != 0xcafebabe {
			t.Fatalf("slot refill out[0] = %#x, want 0xcafebabe", got)
		}
		if len(r.Hazards) != 0 {
			t.Fatalf("slot refill reported false-positive hazards: %+v", r.Hazards)
		}
	})

	// (d) Clock rule (b): quiescence jump wakes fake clock, deadlocks frozen clock.
	t.Run("clock_rule_b_quiescence_jump", func(t *testing.T) {
		const targetNs = 1_000_000
		okRes, err := w.Run(ctx, DetLaunch{
			Grid:        Dim3{X: 1, Y: 1, Z: 1},
			Block:       Dim3{X: 1, Y: 1, Z: 1},
			SMCount:     48,
			FrozenClock: false,
			Scalars:     []uint64{4, targetNs},
			Buffers:     [][]byte{make([]byte, 4), make([]byte, 4), make([]byte, 8)},
		})
		if err != nil {
			t.Fatalf("quiescence fake-clock Run: %v", err)
		}
		if okRes.Status != DetOK {
			t.Fatalf("quiescence fake-clock status = %v (hazards=%+v), want %v", okRes.Status, okRes.Hazards, DetOK)
		}
		if got := bytesToU64(okRes.Buffers[2])[0]; got < targetNs {
			t.Fatalf("quiescence fake-clock out[0] = %d, want >= %d", got, targetNs)
		}

		dlRes, err := w.Run(ctx, DetLaunch{
			Grid:        Dim3{X: 1, Y: 1, Z: 1},
			Block:       Dim3{X: 1, Y: 1, Z: 1},
			SMCount:     48,
			FrozenClock: true,
			Scalars:     []uint64{4, targetNs},
			Buffers:     [][]byte{make([]byte, 4), make([]byte, 4), make([]byte, 8)},
		})
		if err != nil {
			t.Fatalf("quiescence frozen-clock Run: %v", err)
		}
		if dlRes.Status != DetDeadlock {
			t.Fatalf("quiescence frozen-clock status = %v, want %v", dlRes.Status, DetDeadlock)
		}
	})
}
