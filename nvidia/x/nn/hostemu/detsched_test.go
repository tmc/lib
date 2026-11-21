package hostemu

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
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

func detUsesClang(t *testing.T) bool {
	t.Helper()
	cxx, err := Compiler()
	if errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	family, err := CompilerFamily(cxx)
	if err != nil {
		t.Fatal(err)
	}
	return family == "clang"
}

func detSanCov(t *testing.T) bool {
	t.Helper()
	if !detUsesClang(t) {
		t.Log("L1 sanitizer coverage skipped: requires Clang")
		return false
	}
	return true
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
		SanCov: detSanCov(t),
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
		SanCov:     detSanCov(t),
		L2Counters: 1024,
	}
	w1 := compileDetOrSkip(t, k)
	w2 := compileDetOrSkip(t, k)

	l1, l2 := w1.Layout(), w2.Layout()
	if k.SanCov && l1.L1Counters == 0 {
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
	if k.SanCov && countNonZero(r1.L1) <= countNonZero(r0.L1) {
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
		SanCov: detSanCov(t),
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
	} else if strings.Contains(err.Error(), "EOF") {
		t.Fatalf("canceled spin err = %q, want clean context.Canceled without EOF noise", err.Error())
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

// TestDetSchedSpinStuckRecognizer verifies S3 tier-2 watch-set recognition and
// architectural-state-cycle soundness across the M=2048 probe boundary:
//   - (a) unannotated atomicAdd(flag, 0u) infinite spin -> DetSpinStuck + HazardSpinStuck,
//   - (b) counter-bounded retry loops at max_retries = 1000, 2047, 2049, 2070, 10000
//     all complete DetOK with sufficient MaxSteps and DetHang (NEVER DetSpinStuck!)
//     when MaxSteps expires before completion,
//   - (c) infinite loop mutating a live counter (value changes every step) still
//     hits DetHang (keeping DetHang distinct from DetSpinStuck and DetDeadlock),
//   - (d) value-changing write from a peer wakes a watch-parked fiber cleanly.
func TestDetSchedSpinStuckRecognizer(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void s3_probe(unsigned* flag, unsigned* out, int mode, int max_retries) {
    if (threadIdx.x != 0) return;
    if (mode == 0) {
        // (a) Unannotated infinite spin via no-op atomicAdd(flag, 0u).
        atomicAdd(flag, 1u);
        if (blockIdx.x == 0) {
            while (atomicAdd(flag, 0u) < 64u) {
                __nanosleep(1);
            }
            out[0] = 1u;
        }
    } else if (mode == 1) {
        // (b) Counter-bounded retry loop (max_retries polls) followed by fallback.
        if (blockIdx.x == 0) {
            bool ready = false;
            for (int i = 0; i < max_retries; ++i) {
                if (atomicAdd(flag, 0u) != 0u) {
                    ready = true;
                    break;
                }
                __nanosleep(1);
            }
            out[0] = ready ? 1u : 42u;
        }
    } else if (mode == 2) {
        // (c) Infinite loop mutating a live counter -> value changes every step -> DetHang.
        if (blockIdx.x == 0) {
            for (;;) {
                atomicAdd(flag, 1u);
                __nanosleep(1);
            }
        }
    } else if (mode == 3) {
        // (d) Block 0 polls long enough to watch-park; block 1 mutates flag to wake it.
        if (blockIdx.x == 0) {
            while (atomicAdd(flag, 0u) == 0u) {
                __nanosleep(1);
            }
            out[0] = atomicAdd(flag, 0u);
        } else if (blockIdx.x == 1) {
            atomicAdd(flag, 7u);
        }
    }
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "s3_probe",
		Buffers: []DetBufferSpec{
			{Name: "flag", CType: "unsigned"},
			{Name: "out", CType: "unsigned"},
		},
		Scalars: []DetScalarSpec{
			{Name: "mode", CType: "int"},
			{Name: "max_retries", CType: "int"},
		},
	})

	ctx := context.Background()

	// (a) Unannotated infinite spin -> DetSpinStuck.
	t.Run("unannotated_infinite_spin_stuck", func(t *testing.T) {
		if got := DetSpinStuck.String(); got != "spin_stuck" {
			t.Fatalf("DetSpinStuck.String() = %q, want %q", got, "spin_stuck")
		}
		r, err := w.Run(ctx, DetLaunch{
			Grid:     Dim3{X: 48, Y: 1, Z: 1},
			Block:    Dim3{X: 1, Y: 1, Z: 1},
			SMCount:  48,
			MaxSteps: 200_000,
			Scalars:  []uint64{0, 0},
			Buffers:  [][]byte{make([]byte, 4), make([]byte, 4)},
		})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if r.Status != DetSpinStuck {
			t.Fatalf("status = %v (steps=%d hazards=%+v), want %v", r.Status, r.Steps, r.Hazards, DetSpinStuck)
		}
		if r.Diagnostic != "" {
			t.Fatalf("proved DetSpinStuck should not carry heuristic diagnostic, got %q", r.Diagnostic)
		}
		foundHazard := false
		for _, h := range r.Hazards {
			if h.Kind == HazardSpinStuck && strings.Contains(h.Detail, "watch=1") {
				foundHazard = true
			}
		}
		if !foundHazard {
			t.Fatalf("expected HazardSpinStuck with watch=1 detail, got %+v", r.Hazards)
		}
	})

	// (b) Counter-bounded retry loops below, at, and well above M=2048 -> DetOK
	// with sufficient budget, and DetHang (NEVER DetSpinStuck, 0 hazards) with
	// tight budget. Once a retry loop exhausts M=2048 unchanged probe polls
	// without state repetition, Diagnostic reports "spin suspected (M-poll heuristic)"
	// without emitting any hazard.
	const wantDiag = "spin suspected (M-poll heuristic)"
	for _, tc := range []struct {
		retries  uint64
		wantDiag bool
	}{
		{retries: 1000, wantDiag: false},
		{retries: 2047, wantDiag: false},
		{retries: 2049, wantDiag: false},
		{retries: 2065, wantDiag: true},
		{retries: 2070, wantDiag: true},
		{retries: 10000, wantDiag: true},
	} {
		t.Run(fmt.Sprintf("counter_bounded_retry_%d_ok", tc.retries), func(t *testing.T) {
			r, err := w.Run(ctx, DetLaunch{
				Grid:     Dim3{X: 2, Y: 1, Z: 1},
				Block:    Dim3{X: 1, Y: 1, Z: 1},
				SMCount:  48,
				MaxSteps: 200_000,
				Scalars:  []uint64{1, tc.retries},
				Buffers:  [][]byte{make([]byte, 4), make([]byte, 4)},
			})
			if err != nil {
				t.Fatalf("Run(retries=%d): %v", tc.retries, err)
			}
			if r.Status != DetOK {
				t.Fatalf("retries=%d status = %v (steps=%d hazards=%+v), want %v",
					tc.retries, r.Status, r.Steps, r.Hazards, DetOK)
			}
			if got := bytesToU32(r.Buffers[1])[0]; got != 42 {
				t.Fatalf("retries=%d fallback out[0] = %d, want 42", tc.retries, got)
			}
			if len(r.Hazards) != 0 {
				t.Fatalf("retries=%d unexpected hazards: %+v", tc.retries, r.Hazards)
			}
			if tc.wantDiag && r.Diagnostic != wantDiag {
				t.Fatalf("retries=%d diagnostic = %q, want %q", tc.retries, r.Diagnostic, wantDiag)
			}
			if !tc.wantDiag && r.Diagnostic != "" {
				t.Fatalf("retries=%d diagnostic = %q, want empty", tc.retries, r.Diagnostic)
			}
		})
	}
	for _, tc := range []struct {
		name     string
		retries  uint64
		maxSteps int
	}{
		{name: "counter_bounded_retry_10000_tight_budget_hang_not_stuck", retries: 10_000, maxSteps: 10_000},
		{name: "counter_bounded_retry_1e6_hang_not_stuck", retries: 1_000_000, maxSteps: 20_000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, err := w.Run(ctx, DetLaunch{
				Grid:     Dim3{X: 2, Y: 1, Z: 1},
				Block:    Dim3{X: 1, Y: 1, Z: 1},
				SMCount:  48,
				MaxSteps: tc.maxSteps,
				Scalars:  []uint64{1, tc.retries},
				Buffers:  [][]byte{make([]byte, 4), make([]byte, 4)},
			})
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			if r.Status != DetHang {
				t.Fatalf("retries=%d budget=%d status = %v (steps=%d hazards=%+v), want %v (NEVER DetSpinStuck)",
					tc.retries, tc.maxSteps, r.Status, r.Steps, r.Hazards, DetHang)
			}
			if len(r.Hazards) != 0 {
				t.Fatalf("retries=%d budget=%d unexpected hazards: %+v", tc.retries, tc.maxSteps, r.Hazards)
			}
			if r.Diagnostic != wantDiag {
				t.Fatalf("retries=%d budget=%d diagnostic = %q, want %q", tc.retries, tc.maxSteps, r.Diagnostic, wantDiag)
			}
		})
	}

	// (c) Mutating infinite counter -> DetHang (distinct from DetSpinStuck/DetDeadlock).
	t.Run("mutating_infinite_loop_still_hang", func(t *testing.T) {
		r, err := w.Run(ctx, DetLaunch{
			Grid:     Dim3{X: 1, Y: 1, Z: 1},
			Block:    Dim3{X: 1, Y: 1, Z: 1},
			SMCount:  48,
			MaxSteps: 2000,
			Scalars:  []uint64{2, 0},
			Buffers:  [][]byte{make([]byte, 4), make([]byte, 4)},
		})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if r.Status != DetHang {
			t.Fatalf("mutating infinite loop status = %v, want %v", r.Status, DetHang)
		}
	})

	// (d) Watch-parked fiber woken by a peer's value-changing write -> DetOK.
	t.Run("watch_parked_fiber_woken_by_write", func(t *testing.T) {
		// Fast-forward tape (b=1) keeps block 0 polling >=16 times so it watch-parks,
		// then block 1 runs and mutates flag=7 to wake block 0.
		tape := bytes.Repeat([]byte{1}, 64)
		r, err := w.Run(ctx, DetLaunch{
			Grid:    Dim3{X: 2, Y: 1, Z: 1},
			Block:   Dim3{X: 1, Y: 1, Z: 1},
			SMCount: 48,
			Tape:    tape,
			Scalars: []uint64{3, 0},
			Buffers: [][]byte{make([]byte, 4), make([]byte, 4)},
		})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if r.Status != DetOK {
			t.Fatalf("status = %v (hazards=%+v), want %v", r.Status, r.Hazards, DetOK)
		}
		if got := bytesToU32(r.Buffers[1])[0]; got != 7 {
			t.Fatalf("out[0] = %d, want 7", got)
		}
		if len(r.Hazards) != 0 {
			t.Fatalf("unexpected hazards: %+v", r.Hazards)
		}
	})
}

// TestDetSchedDeadlockOutranksSpinStuck verifies that a proved structural
// deadlock (sync, grid, or spin_until) always outranks DetSpinStuck when both
// apply simultaneously in the same launch.
func TestDetSchedDeadlockOutranksSpinStuck(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void deadlock_vs_watch(unsigned* flag, int mode) {
    if (mode == 0) {
        // sync + watch: thread 0 enters __syncthreads while thread 1 spins infinitely.
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            __syncthreads();
        } else if (blockIdx.x == 0 && threadIdx.x == 1) {
            while (atomicAdd(flag, 0u) == 0u) {
                __nanosleep(1);
            }
        }
    } else if (mode == 1) {
        // grid + watch: block 0 enters grid.sync while block 1 spins infinitely.
        if (threadIdx.x != 0) return;
        if (blockIdx.x == 0) {
            cooperative_groups::this_grid().sync();
        } else if (blockIdx.x == 1) {
            while (atomicAdd(flag, 0u) == 0u) {
                __nanosleep(1);
            }
        }
    } else if (mode == 2) {
        // spin_until + watch: block 0 parks in eg_det_spin_until while block 1 spins infinitely.
        if (threadIdx.x != 0) return;
        if (blockIdx.x == 0) {
            eg_det_spin_until([&] { return atomicAdd(flag, 0u) != 0u; });
        } else if (blockIdx.x == 1) {
            while (atomicAdd(flag, 0u) == 0u) {
                __nanosleep(1);
            }
        }
    }
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "deadlock_vs_watch",
		Buffers:    []DetBufferSpec{{Name: "flag", CType: "unsigned"}},
		Scalars:    []DetScalarSpec{{Name: "mode", CType: "int"}},
	})

	ctx := context.Background()
	cases := []struct {
		name       string
		grid       Dim3
		block      Dim3
		mode       uint64
		wantDetail string
	}{
		{
			name:       "sync_and_watch",
			grid:       Dim3{X: 1, Y: 1, Z: 1},
			block:      Dim3{X: 2, Y: 1, Z: 1},
			mode:       0,
			wantDetail: "sync=1",
		},
		{
			name:       "grid_and_watch",
			grid:       Dim3{X: 2, Y: 1, Z: 1},
			block:      Dim3{X: 1, Y: 1, Z: 1},
			mode:       1,
			wantDetail: "grid=1",
		},
		{
			name:       "spin_and_watch",
			grid:       Dim3{X: 2, Y: 1, Z: 1},
			block:      Dim3{X: 1, Y: 1, Z: 1},
			mode:       2,
			wantDetail: "spin=1",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, err := w.Run(ctx, DetLaunch{
				Grid:     tc.grid,
				Block:    tc.block,
				SMCount:  48,
				MaxSteps: 200_000,
				Scalars:  []uint64{tc.mode},
				Buffers:  [][]byte{make([]byte, 4)},
			})
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			if r.Status != DetDeadlock {
				t.Fatalf("status = %v (steps=%d hazards=%+v), want %v (structural deadlock must outrank DetSpinStuck)",
					r.Status, r.Steps, r.Hazards, DetDeadlock)
			}
			foundDeadlock := false
			for _, h := range r.Hazards {
				if h.Kind == HazardSpinStuck {
					t.Fatalf("unexpected HazardSpinStuck when structural deadlock also applies: %+v", r.Hazards)
				}
				if h.Kind == HazardDeadlock &&
					strings.Contains(h.Detail, tc.wantDetail) &&
					strings.Contains(h.Detail, "watch=1") {
					foundDeadlock = true
				}
			}
			if !foundDeadlock {
				t.Fatalf("expected HazardDeadlock with %q and \"watch=1\", got %+v", tc.wantDetail, r.Hazards)
			}
		})
	}
}

// TestDetSchedSpinStuckASanRedzoneAndUAR verifies that eg_det_fiber_state_hash
// safely scans fiber stacks with ASan stack redzones AND tracks address-taken
// retry counters allocated on ASan fake stacks (use-after-return mode) without
// crashing or falsely reporting DetSpinStuck.
func TestDetSchedSpinStuckASanRedzoneAndUAR(t *testing.T) {
	t.Parallel()
	if !detUsesClang(t) {
		t.Skip("requires Clang's -fsanitize-address-use-after-return=always")
	}
	const src = `
__global__ void asan_spin_probe(unsigned* flag, unsigned* out, int mode) {
    if (mode == 0) {
        // Local array forces ASan stack redzones on the fiber stack (or fake stack under UAR).
        volatile char local_buf[32];
        local_buf[0] = 1;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            while (atomicAdd(flag, 0u) == 0u) {
                __nanosleep(1);
            }
            out[0] = static_cast<unsigned>(local_buf[0]);
        }
    } else if (mode == 1) {
        // Address-taken retry counter lives on ASan fake_stack under use-after-return=always.
        int retries = 0;
        auto bump = [&]() __attribute__((noinline)) -> bool {
            return ++retries < 3000;
        };
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            while (atomicAdd(flag, 0u) == 0u && bump()) {
                __nanosleep(1);
            }
            out[0] = static_cast<unsigned>(retries);
        }
    }
}
`
	ctx := context.Background()
	w, err := CompileDetWorker(ctx, t.TempDir(), DetKernel{
		Source:     src,
		KernelName: "asan_spin_probe",
		Buffers: []DetBufferSpec{
			{Name: "flag", CType: "unsigned"},
			{Name: "out", CType: "unsigned"},
		},
		Scalars: []DetScalarSpec{{Name: "mode", CType: "int"}},
		Flags:   []string{"-fsanitize=address", "-fsanitize-address-use-after-return=always"},
	})
	if errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatalf("CompileDetWorker(-fsanitize=address -fsanitize-address-use-after-return=always): %v", err)
	}
	t.Cleanup(func() { _ = w.Close() })

	t.Run("redzone_infinite_spin_proved_stuck", func(t *testing.T) {
		r, err := w.Run(ctx, DetLaunch{
			Grid:     Dim3{X: 1, Y: 1, Z: 1},
			Block:    Dim3{X: 1, Y: 1, Z: 1},
			SMCount:  48,
			MaxSteps: 200_000,
			Scalars:  []uint64{0},
			Buffers:  [][]byte{make([]byte, 4), make([]byte, 4)},
		})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if r.Status != DetSpinStuck {
			t.Fatalf("status = %v (hazards=%+v), want %v", r.Status, r.Hazards, DetSpinStuck)
		}
	})

	t.Run("addr_taken_retry_3000_uar_ok_not_stuck", func(t *testing.T) {
		r, err := w.Run(ctx, DetLaunch{
			Grid:     Dim3{X: 1, Y: 1, Z: 1},
			Block:    Dim3{X: 1, Y: 1, Z: 1},
			SMCount:  48,
			MaxSteps: 200_000,
			Scalars:  []uint64{1},
			Buffers:  [][]byte{make([]byte, 4), make([]byte, 4)},
		})
		if err != nil {
			t.Fatalf("Run: %v", err)
		}
		if r.Status != DetOK {
			t.Fatalf("status = %v (steps=%d hazards=%+v diag=%q), want %v (NEVER DetSpinStuck)",
				r.Status, r.Steps, r.Hazards, r.Diagnostic, DetOK)
		}
		if got := bytesToU32(r.Buffers[1])[0]; got != 3000 {
			t.Fatalf("out[0] = %d, want 3000", got)
		}
		if len(r.Hazards) != 0 {
			t.Fatalf("unexpected hazards: %+v", r.Hazards)
		}
		if r.Diagnostic != "spin suspected (M-poll heuristic)" {
			t.Fatalf("diagnostic = %q, want %q", r.Diagnostic, "spin suspected (M-poll heuristic)")
		}
	})
}

// TestDetSchedByteGranularShadowing verifies that detsched.h tracks shared and
// global memory races and L2 conflicts at exact byte granularity rather than
// 4-byte word granularity:
//   - Adjacent-byte (uint8_t / FP8) and adjacent-halfword (uint16_t / BF16/FP16)
//     stores within the same 4-byte word produce 0 hazards and 0 L2 conflicts.
//   - Same-byte, overlapping-subword (u32 vs u8 in either order, u32 vs u16),
//     and cross-word unaligned overlapping subword stores catch exact races.
func TestDetSchedByteGranularShadowing(t *testing.T) {
	t.Parallel()
	const src = `
__global__ void subword_probe(uint8_t* gbuf, uint8_t* out, int mode) {
    CUDAHOSTEMU_SHARED(uint8_t, sbuf, [16]);
    const int is_global = (mode >= 100);
    const int sub = is_global ? (mode - 100) : mode;
    uint8_t* base = is_global ? gbuf : sbuf;
    const bool is_a = is_global
        ? ((gridDim.x > 1) ? (blockIdx.x == 0 && threadIdx.x == 0) : (threadIdx.x == 0))
        : (threadIdx.x == 0);
    const bool is_b = is_global
        ? ((gridDim.x > 1) ? (blockIdx.x == 1 && threadIdx.x == 0) : (threadIdx.x == 1))
        : (threadIdx.x == 1);
    if (!is_a && !is_b) return;

    switch (sub) {
        case 0:
            // Negative control: adjacent uint8_t (FP8) stores in the same 4-byte word.
            if (is_a) eg_det_store(&base[0], static_cast<uint8_t>(0x11u));
            if (is_b) eg_det_store(&base[1], static_cast<uint8_t>(0x22u));
            break;
        case 1: {
            // Negative control: adjacent uint16_t (BF16/FP16) stores in the same 4-byte word.
            auto* b16 = reinterpret_cast<uint16_t*>(base);
            if (is_a) eg_det_store(&b16[0], static_cast<uint16_t>(0x1234u));
            if (is_b) eg_det_store(&b16[1], static_cast<uint16_t>(0x5678u));
            break;
        }
        case 2:
            // Negative control: unaligned 2-byte store at bytes [3,4] vs adjacent bytes 2 and 5.
            if (is_a) {
                eg_det_store(&base[2], static_cast<uint8_t>(0x2au));
                eg_det_store(&base[5], static_cast<uint8_t>(0x5au));
            }
            if (is_b) {
                uint16_t v = 0x3443u;
                eg_det_sched_point_impl(eg_det_site_id(__FILE__, __LINE__));
                eg_det_track_access_impl(&base[3], 2, false, true, false, 0,
                                         static_cast<int>(cuda::thread_scope_thread),
                                         eg_det_site_id(__FILE__, __LINE__));
                std::memcpy(&base[3], &v, 2);
            }
            break;
        case 3:
            // Positive control: same-byte uint8_t WAW race on base[1].
            if (is_a) eg_det_store(&base[1], static_cast<uint8_t>(0xaau));
            if (is_b) eg_det_store(&base[1], static_cast<uint8_t>(0xbbu));
            break;
        case 4: {
            // Positive control: overlapping subword WAW (u32[0] vs u8[1]).
            auto* b32 = reinterpret_cast<uint32_t*>(base);
            if (is_a) eg_det_store(&b32[0], 0xdeadbeefu);
            if (is_b) eg_det_store(&base[1], static_cast<uint8_t>(0x77u));
            break;
        }
        case 5: {
            // Positive control: reverse overlapping subword WAW (u8[1] vs u32[0]).
            auto* b32 = reinterpret_cast<uint32_t*>(base);
            if (is_a) eg_det_store(&base[1], static_cast<uint8_t>(0x77u));
            if (is_b) eg_det_store(&b32[0], 0xfeedfaceu);
            break;
        }
        case 6: {
            // Positive control: overlapping subword WAW/RAW (u32[0] write vs u16[1] read).
            auto* b32 = reinterpret_cast<uint32_t*>(base);
            auto* b16 = reinterpret_cast<uint16_t*>(base);
            if (is_a) eg_det_store(&b32[0], 0x11223344u);
            if (is_b) {
                uint16_t v = eg_det_load(&b16[1]);
                out[8] = static_cast<uint8_t>(v & 0xffu);
            }
            break;
        }
        case 7:
            // Positive control: unaligned 2-byte store at [3,4] overlapping byte 4.
            if (is_a) eg_det_store(&base[4], static_cast<uint8_t>(0x44u));
            if (is_b) {
                uint16_t v = 0x3443u;
                eg_det_sched_point_impl(eg_det_site_id(__FILE__, __LINE__));
                eg_det_track_access_impl(&base[3], 2, false, true, false, 0,
                                         static_cast<int>(cuda::thread_scope_thread),
                                         eg_det_site_id(__FILE__, __LINE__));
                std::memcpy(&base[3], &v, 2);
            }
            break;
    }

    if (!is_global) {
        __syncthreads();
        if (is_a) {
            for (int i = 0; i < 8; ++i) out[i] = sbuf[i];
        }
    } else if (is_a && (sub == 0 || sub == 1 || sub == 2)) {
        // Global buffers are read back directly by host after launch.
    }
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "subword_probe",
		Buffers: []DetBufferSpec{
			{Name: "gbuf", CType: "uint8_t"},
			{Name: "out", CType: "uint8_t"},
		},
		Scalars:    []DetScalarSpec{{Name: "mode", CType: "int"}},
		L2Counters: 1024,
	})

	ctx := context.Background()
	sameCTA := struct{ grid, block Dim3 }{Dim3{X: 1, Y: 1, Z: 1}, Dim3{X: 2, Y: 1, Z: 1}}
	crossCTA := struct{ grid, block Dim3 }{Dim3{X: 2, Y: 1, Z: 1}, Dim3{X: 1, Y: 1, Z: 1}}

	cases := []struct {
		name         string
		dims         struct{ grid, block Dim3 }
		mode         uint64
		wantKind     HazardKind // empty means expect 0 hazards and 0 L2 conflicts
		wantConflict DetConflictKind
		checkBytes   func(t *testing.T, gbuf, out []byte)
	}{
		// Negative controls: shared memory (same-CTA).
		{
			name: "shared_adjacent_u8_fp8_no_race",
			dims: sameCTA,
			mode: 0,
			checkBytes: func(t *testing.T, _, out []byte) {
				if out[0] != 0x11 || out[1] != 0x22 {
					t.Fatalf("shared u8 = [%#x %#x], want [0x11 0x22]", out[0], out[1])
				}
			},
		},
		{
			name: "shared_adjacent_u16_bf16_no_race",
			dims: sameCTA,
			mode: 1,
			checkBytes: func(t *testing.T, _, out []byte) {
				got0 := binary.LittleEndian.Uint16(out[0:2])
				got1 := binary.LittleEndian.Uint16(out[2:4])
				if got0 != 0x1234 || got1 != 0x5678 {
					t.Fatalf("shared u16 = [%#x %#x], want [0x1234 0x5678]", got0, got1)
				}
			},
		},
		{
			name: "shared_unaligned_crossword_adjacent_no_race",
			dims: sameCTA,
			mode: 2,
			checkBytes: func(t *testing.T, _, out []byte) {
				got34 := binary.LittleEndian.Uint16(out[3:5])
				if out[2] != 0x2a || got34 != 0x3443 || out[5] != 0x5a {
					t.Fatalf("shared cross-word = [2]=%#x [3..4]=%#x [5]=%#x, want 0x2a 0x3443 0x5a", out[2], got34, out[5])
				}
			},
		},

		// Negative controls: global memory (cross-CTA and same-CTA).
		{
			name: "global_cross_cta_adjacent_u8_fp8_no_race",
			dims: crossCTA,
			mode: 100,
			checkBytes: func(t *testing.T, gbuf, _ []byte) {
				if gbuf[0] != 0x11 || gbuf[1] != 0x22 {
					t.Fatalf("global u8 = [%#x %#x], want [0x11 0x22]", gbuf[0], gbuf[1])
				}
			},
		},
		{
			name: "global_same_cta_adjacent_u8_fp8_no_race",
			dims: sameCTA,
			mode: 100,
			checkBytes: func(t *testing.T, gbuf, _ []byte) {
				if gbuf[0] != 0x11 || gbuf[1] != 0x22 {
					t.Fatalf("global u8 = [%#x %#x], want [0x11 0x22]", gbuf[0], gbuf[1])
				}
			},
		},
		{
			name: "global_cross_cta_adjacent_u16_bf16_no_race",
			dims: crossCTA,
			mode: 101,
			checkBytes: func(t *testing.T, gbuf, _ []byte) {
				got0 := binary.LittleEndian.Uint16(gbuf[0:2])
				got1 := binary.LittleEndian.Uint16(gbuf[2:4])
				if got0 != 0x1234 || got1 != 0x5678 {
					t.Fatalf("global u16 = [%#x %#x], want [0x1234 0x5678]", got0, got1)
				}
			},
		},
		{
			name: "global_cross_cta_unaligned_crossword_adjacent_no_race",
			dims: crossCTA,
			mode: 102,
			checkBytes: func(t *testing.T, gbuf, _ []byte) {
				got34 := binary.LittleEndian.Uint16(gbuf[3:5])
				if gbuf[2] != 0x2a || got34 != 0x3443 || gbuf[5] != 0x5a {
					t.Fatalf("global cross-word = [2]=%#x [3..4]=%#x [5]=%#x, want 0x2a 0x3443 0x5a", gbuf[2], got34, gbuf[5])
				}
			},
		},

		// Positive controls: shared memory.
		{
			name:         "shared_same_byte_u8_waw_race",
			dims:         sameCTA,
			mode:         3,
			wantKind:     HazardSharedRace,
			wantConflict: DetConflictWAW,
		},
		{
			name:         "shared_overlap_u32_vs_u8_waw_race",
			dims:         sameCTA,
			mode:         4,
			wantKind:     HazardSharedRace,
			wantConflict: DetConflictWAW,
		},
		{
			name:         "shared_overlap_u8_vs_u32_waw_race",
			dims:         sameCTA,
			mode:         5,
			wantKind:     HazardSharedRace,
			wantConflict: DetConflictWAW,
		},
		{
			name:     "shared_overlap_u32_vs_u16_rw_race",
			dims:     sameCTA,
			mode:     6,
			wantKind: HazardSharedRace,
		},
		{
			name:         "shared_unaligned_crossword_overlap_waw_race",
			dims:         sameCTA,
			mode:         7,
			wantKind:     HazardSharedRace,
			wantConflict: DetConflictWAW,
		},

		// Positive controls: global memory.
		{
			name:         "global_same_byte_u8_waw_race",
			dims:         crossCTA,
			mode:         103,
			wantKind:     HazardGlobalRace,
			wantConflict: DetConflictWAW,
		},
		{
			name:         "global_overlap_u32_vs_u8_waw_race",
			dims:         crossCTA,
			mode:         104,
			wantKind:     HazardGlobalRace,
			wantConflict: DetConflictWAW,
		},
		{
			name:         "global_overlap_u8_vs_u32_waw_race",
			dims:         crossCTA,
			mode:         105,
			wantKind:     HazardGlobalRace,
			wantConflict: DetConflictWAW,
		},
		{
			name:     "global_overlap_u32_vs_u16_rw_race",
			dims:     crossCTA,
			mode:     106,
			wantKind: HazardGlobalRace,
		},
		{
			name:         "global_unaligned_crossword_overlap_waw_race",
			dims:         crossCTA,
			mode:         107,
			wantKind:     HazardGlobalRace,
			wantConflict: DetConflictWAW,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, err := w.Run(ctx, DetLaunch{
				Grid:    tc.dims.grid,
				Block:   tc.dims.block,
				SMCount: 48,
				Scalars: []uint64{tc.mode},
				Buffers: [][]byte{make([]byte, 16), make([]byte, 16)},
			})
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			if r.Status != DetOK {
				t.Fatalf("status = %v, want %v (hazards=%+v)", r.Status, DetOK, r.Hazards)
			}
			if tc.wantKind == "" {
				if len(r.Hazards) != 0 {
					t.Fatalf("expected 0 hazards on non-overlapping subword stores, got %+v", r.Hazards)
				}
				if nz := countNonZero(r.L2); nz != 0 {
					t.Fatalf("expected 0 L2 conflicts on non-overlapping subword stores, got %d non-zero buckets", nz)
				}
				if tc.checkBytes != nil {
					tc.checkBytes(t, r.Buffers[0], r.Buffers[1])
				}
				return
			}
			matched := false
			for _, h := range r.Hazards {
				if h.Kind != tc.wantKind {
					continue
				}
				if tc.wantConflict != 0 && h.ConflictKind != tc.wantConflict {
					continue
				}
				matched = true
				break
			}
			if !matched {
				t.Fatalf("expected hazard kind=%v conflict=%v, got %+v", tc.wantKind, tc.wantConflict, r.Hazards)
			}
			if nz := countNonZero(r.L2); nz == 0 {
				t.Fatalf("expected non-zero L2 conflict bucket for race %s", tc.name)
			}
		})
	}
}

// TestDetSchedMixedSizeAtomicRace verifies PTX morally-strong complete-overlap
// enforcement (same base address and same byte size) for both atomic race
// detection and release/acquire happens-before synchronization:
//   - Mixed-size or partially-overlapping atomics (u64 at p vs u32 at p,
//     u64 at p vs u32 at p+4) report HazardSharedRace / HazardGlobalRace.
//   - Mixed-size atomic release/acquire (u64 release vs u32 acquire at p or
//     p+4) does NOT establish happens-before on payload data (both the mixed-size
//     atomic race and the plain payload RAW data race are caught).
//   - Same-base same-size atomics (u32 vs u32, u64 vs u64, u64 rel->u64 acq)
//     and adjacent non-overlapping atomics (u32 at p vs u32 at p+4) report 0
//     hazards (DetOK).
func TestDetSchedMixedSizeAtomicRace(t *testing.T) {
	t.Parallel()
	const src = `
// CUDA atomicAdd's 64-bit unsigned overload takes unsigned long long*
// even on platforms where uint64_t is unsigned long.
__global__ void mixed_atomic_probe(unsigned long long* gflag, uint32_t* gdata, uint32_t* gout, int mode) {
    CUDAHOSTEMU_SHARED(unsigned long long, sflag, [2]);
    CUDAHOSTEMU_SHARED(uint32_t, sdata, [2]);
    const bool is_global = (mode >= 100);
    const int sub = is_global ? (mode - 100) : mode;

    // Initialize shared slots before concurrent section in shared-memory modes.
    if (!is_global) {
        if (threadIdx.x == 0) {
            sflag[0] = 0ull;
            sflag[1] = 0ull;
            sdata[0] = 0u;
            sdata[1] = 0u;
        }
        __syncthreads();
    }

    unsigned long long* p64 = is_global ? gflag : sflag;
    uint32_t* p32 = reinterpret_cast<uint32_t*>(p64);
    uint32_t* data = is_global ? gdata : sdata;

    const bool is_a = is_global
        ? (blockIdx.x == 0 && threadIdx.x == 0)
        : (threadIdx.x == 0);
    const bool is_b = is_global
        ? (blockIdx.x == 1 && threadIdx.x == 0)
        : (threadIdx.x == 1);
    if (!is_a && !is_b) return;

    switch (sub) {
        case 0:
            // Positive control: u64 atomic at p vs u32 atomic at p (same base, diff size).
            if (is_a) atomicAdd(&p64[0], 1ull);
            if (is_b) atomicAdd(&p32[0], 1u);
            break;
        case 1:
            // Positive control: u64 atomic at p vs u32 atomic at p+4 (overlapping high half).
            if (is_a) atomicAdd(&p64[0], 1ull);
            if (is_b) atomicAdd(&p32[1], 1u);
            break;
        case 2: {
            // Positive control: u64 release at p vs u32 acquire at p (low half) MUST NOT sync data.
            cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> rel64(p64[0]);
            cuda::atomic_ref<uint32_t, cuda::thread_scope_device> acq32(p32[0]);
            if (is_a) {
                eg_det_store(&data[0], 0x12345678u);
                rel64.store(1ull, cuda::memory_order_release);
            } else {
                while (acq32.load(cuda::memory_order_acquire) == 0u) __nanosleep(1);
                gout[0] = eg_det_load(&data[0]);
            }
            break;
        }
        case 3: {
            // Positive control: u64 release at p vs u32 acquire at p+4 (high half) MUST NOT sync data.
            cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> rel64(p64[0]);
            cuda::atomic_ref<uint32_t, cuda::thread_scope_device> acq32(p32[1]);
            if (is_a) {
                eg_det_store(&data[0], 0x87654321u);
                rel64.store(1ull << 32, cuda::memory_order_release);
            } else {
                while (acq32.load(cuda::memory_order_acquire) == 0u) __nanosleep(1);
                gout[0] = eg_det_load(&data[0]);
            }
            break;
        }
        case 4:
            // Negative control: same-base, same-size u32 atomics at p.
            if (is_a) atomicAdd(&p32[0], 1u);
            if (is_b) atomicAdd(&p32[0], 2u);
            break;
        case 5:
            // Negative control: same-base, same-size u64 atomics at p.
            if (is_a) atomicAdd(&p64[0], 1ull);
            if (is_b) atomicAdd(&p64[0], 2ull);
            break;
        case 6:
            // Negative control: adjacent non-overlapping u32 atomics at p and p+4.
            if (is_a) atomicAdd(&p32[0], 1u);
            if (is_b) atomicAdd(&p32[1], 2u);
            break;
        case 7: {
            // Negative control: same-base, same-size u64 release -> u64 acquire syncs data.
            cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> f64(p64[0]);
            if (is_a) {
                eg_det_store(&data[0], 0xabcdef01u);
                f64.store(1ull, cuda::memory_order_release);
            } else {
                while (f64.load(cuda::memory_order_acquire) == 0u) __nanosleep(1);
                gout[0] = eg_det_load(&data[0]);
            }
            break;
        }
        case 8: {
            // Negative control: two independent u16 release/acquire handoffs packed
            // in the same 4-byte word (exercises lazy subword_rel without clobbering).
            auto* p16 = reinterpret_cast<uint16_t*>(p64);
            cuda::atomic_ref<uint16_t, cuda::thread_scope_device> f_lo(p16[0]);
            cuda::atomic_ref<uint16_t, cuda::thread_scope_device> f_hi(p16[1]);
            if (is_a) {
                eg_det_store(&data[0], 0x11112222u);
                f_lo.store(1u, cuda::memory_order_release);
                while (f_hi.load(cuda::memory_order_acquire) == 0u) __nanosleep(1);
                gout[1] = eg_det_load(&data[1]);
            } else {
                eg_det_store(&data[1], 0x33334444u);
                f_hi.store(1u, cuda::memory_order_release);
                while (f_lo.load(cuda::memory_order_acquire) == 0u) __nanosleep(1);
                gout[0] = eg_det_load(&data[0]);
            }
            break;
        }
        case 9: {
            // Positive control: u64 release at p followed by partial plain u8 overwrite
            // at p+7 breaks the u64 release sequence so a subsequent u64 acquire MUST
            // NOT establish happens-before on data[0].
            auto* p8 = reinterpret_cast<uint8_t*>(p64);
            cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> f64(p64[0]);
            if (is_a) {
                eg_det_store(&data[0], 0x55667788u);
                f64.store(1ull, cuda::memory_order_release);
                eg_det_store(&p8[7], static_cast<uint8_t>(1u));
            } else {
                while (f64.load(cuda::memory_order_acquire) != ((1ull << 56) | 1ull)) __nanosleep(1);
                gout[0] = eg_det_load(&data[0]);
            }
            break;
        }
    }
}
`
	w := compileDetOrSkip(t, DetKernel{
		Source:     src,
		KernelName: "mixed_atomic_probe",
		Buffers: []DetBufferSpec{
			{Name: "gflag", CType: "unsigned long long"},
			{Name: "gdata", CType: "uint32_t"},
			{Name: "gout", CType: "uint32_t"},
		},
		Scalars:    []DetScalarSpec{{Name: "mode", CType: "int"}},
		L2Counters: 1024,
	})

	ctx := context.Background()
	sameCTA := struct{ grid, block Dim3 }{Dim3{X: 1, Y: 1, Z: 1}, Dim3{X: 2, Y: 1, Z: 1}}
	crossCTA := struct{ grid, block Dim3 }{Dim3{X: 2, Y: 1, Z: 1}, Dim3{X: 1, Y: 1, Z: 1}}

	cases := []struct {
		name          string
		dims          struct{ grid, block Dim3 }
		mode          uint64
		wantKind      HazardKind // empty means expect 0 hazards
		wantMixedAtom bool       // require a "mixed-size atomic race" hazard
		wantPlainData bool       // require a plain "RAW race:" hazard (proves no false HB sync)
		wantZeroL2    bool       // require 0 L2 conflicts (for non-overlapping adjacent atomics)
		wantOut0      uint32
		checkOut0     bool
	}{
		// Positive controls: shared memory.
		{
			name:          "shared_u64_vs_u32_same_base_race",
			dims:          sameCTA,
			mode:          0,
			wantKind:      HazardSharedRace,
			wantMixedAtom: true,
		},
		{
			name:          "shared_u64_vs_u32_high_half_race",
			dims:          sameCTA,
			mode:          1,
			wantKind:      HazardSharedRace,
			wantMixedAtom: true,
		},
		{
			name:          "shared_u64_rel_vs_u32_acq_low_no_sync",
			dims:          sameCTA,
			mode:          2,
			wantKind:      HazardSharedRace,
			wantMixedAtom: true,
			wantPlainData: true,
			wantOut0:      0x12345678,
			checkOut0:     true,
		},
		{
			name:          "shared_u64_rel_vs_u32_acq_high_no_sync",
			dims:          sameCTA,
			mode:          3,
			wantKind:      HazardSharedRace,
			wantMixedAtom: true,
			wantPlainData: true,
			wantOut0:      0x87654321,
			checkOut0:     true,
		},

		// Positive controls: global memory (cross-CTA).
		{
			name:          "global_u64_vs_u32_same_base_race",
			dims:          crossCTA,
			mode:          100,
			wantKind:      HazardGlobalRace,
			wantMixedAtom: true,
		},
		{
			name:          "global_u64_vs_u32_high_half_race",
			dims:          crossCTA,
			mode:          101,
			wantKind:      HazardGlobalRace,
			wantMixedAtom: true,
		},
		{
			name:          "global_u64_rel_vs_u32_acq_low_no_sync",
			dims:          crossCTA,
			mode:          102,
			wantKind:      HazardGlobalRace,
			wantMixedAtom: true,
			wantPlainData: true,
			wantOut0:      0x12345678,
			checkOut0:     true,
		},
		{
			name:          "global_u64_rel_vs_u32_acq_high_no_sync",
			dims:          crossCTA,
			mode:          103,
			wantKind:      HazardGlobalRace,
			wantMixedAtom: true,
			wantPlainData: true,
			wantOut0:      0x87654321,
			checkOut0:     true,
		},

		// Negative controls: shared memory.
		{
			name: "shared_u32_vs_u32_same_base_ok",
			dims: sameCTA,
			mode: 4,
		},
		{
			name: "shared_u64_vs_u64_same_base_ok",
			dims: sameCTA,
			mode: 5,
		},
		{
			name:       "shared_u32_adjacent_p_and_p4_ok",
			dims:       sameCTA,
			mode:       6,
			wantZeroL2: true,
		},
		{
			name:      "shared_u64_rel_vs_u64_acq_sync_ok",
			dims:      sameCTA,
			mode:      7,
			wantOut0:  0xabcdef01,
			checkOut0: true,
		},

		// Negative controls: global memory (cross-CTA).
		{
			name: "global_u32_vs_u32_same_base_ok",
			dims: crossCTA,
			mode: 104,
		},
		{
			name: "global_u64_vs_u64_same_base_ok",
			dims: crossCTA,
			mode: 105,
		},
		{
			name:       "global_u32_adjacent_p_and_p4_ok",
			dims:       crossCTA,
			mode:       106,
			wantZeroL2: true,
		},
		{
			name:      "global_u64_rel_vs_u64_acq_sync_ok",
			dims:      crossCTA,
			mode:      107,
			wantOut0:  0xabcdef01,
			checkOut0: true,
		},
		{
			name:      "shared_packed_u16_subword_rel_acq_sync_ok",
			dims:      sameCTA,
			mode:      8,
			wantOut0:  0x11112222,
			checkOut0: true,
		},
		{
			name:      "global_packed_u16_subword_rel_acq_sync_ok",
			dims:      crossCTA,
			mode:      108,
			wantOut0:  0x11112222,
			checkOut0: true,
		},
		{
			name:          "shared_u64_rel_partial_u8_clobber_breaks_sync",
			dims:          sameCTA,
			mode:          9,
			wantKind:      HazardSharedRace,
			wantPlainData: true,
			wantOut0:      0x55667788,
			checkOut0:     true,
		},
		{
			name:          "global_u64_rel_partial_u8_clobber_breaks_sync",
			dims:          crossCTA,
			mode:          109,
			wantKind:      HazardGlobalRace,
			wantPlainData: true,
			wantOut0:      0x55667788,
			checkOut0:     true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r, err := w.Run(ctx, DetLaunch{
				Grid:    tc.dims.grid,
				Block:   tc.dims.block,
				SMCount: 48,
				Scalars: []uint64{tc.mode},
				Buffers: [][]byte{make([]byte, 16), make([]byte, 8), make([]byte, 8)},
			})
			if err != nil {
				t.Fatalf("Run: %v", err)
			}
			if r.Status != DetOK {
				t.Fatalf("status = %v, want %v (hazards=%+v)", r.Status, DetOK, r.Hazards)
			}
			if tc.checkOut0 {
				if got := bytesToU32(r.Buffers[2])[0]; got != tc.wantOut0 {
					t.Fatalf("out[0] = %#x, want %#x", got, tc.wantOut0)
				}
			}
			if tc.wantKind == "" {
				if len(r.Hazards) != 0 {
					t.Fatalf("expected 0 hazards, got %+v", r.Hazards)
				}
				if tc.wantZeroL2 {
					if nz := countNonZero(r.L2); nz != 0 {
						t.Fatalf("expected 0 L2 conflicts for adjacent non-overlapping atomics, got %d", nz)
					}
				}
				return
			}
			gotMixed := false
			gotPlain := false
			for _, h := range r.Hazards {
				if h.Kind != tc.wantKind {
					continue
				}
				if strings.Contains(h.Detail, "mixed-size atomic race") {
					gotMixed = true
				}
				if strings.HasPrefix(h.Detail, "RAW race:") && h.ConflictKind == DetConflictRAW {
					gotPlain = true
				}
			}
			if tc.wantMixedAtom && !gotMixed {
				t.Fatalf("expected %v mixed-size atomic race hazard, got %+v", tc.wantKind, r.Hazards)
			}
			if tc.wantPlainData && !gotPlain {
				t.Fatalf("expected %v plain payload RAW race (mixed-size atomic must not establish happens-before), got %+v", tc.wantKind, r.Hazards)
			}
		})
	}
}
