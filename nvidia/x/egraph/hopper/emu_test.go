package hopper

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

func TestMain(m *testing.M) {
	code := m.Run()
	if emuCacheDir != "" {
		os.RemoveAll(emuCacheDir)
	}
	os.Exit(code)
}

var (
	emuOnce     sync.Once
	emuCacheDir string
	emuPCHPath  string
	emuCXX      string
	emuInitErr  error
	emuBinMu    sync.Map // map[string]*sync.Mutex
	emuParallel sync.Map // map[*testing.T]bool
)

func parallelTest(t *testing.T) {
	t.Helper()
	if _, loaded := emuParallel.LoadOrStore(t, true); !loaded {
		t.Parallel()
	}
}

func initEmuCache() {
	emuCXX, emuInitErr = cudahostemu.Compiler()
	if emuInitErr != nil {
		return
	}
	emuCacheDir, emuInitErr = os.MkdirTemp("", "hopper-emu-cache-*")
	if emuInitErr != nil {
		return
	}
	if emuInitErr = cudahostemu.WriteHeaders(emuCacheDir); emuInitErr != nil {
		return
	}
	hdrPath := filepath.Join(emuCacheDir, cudahostemu.Header)
	rawHdr, err := os.ReadFile(hdrPath)
	if err != nil {
		emuInitErr = err
		return
	}
	patched, err := patchHostEmuHeader(string(rawHdr))
	if err != nil {
		emuInitErr = err
		return
	}
	patched = "#ifndef EG_CUDAHOSTEMU_H\n#define EG_CUDAHOSTEMU_H\n" + patched + "\n#endif\n"
	if err := os.WriteFile(hdrPath, []byte(patched), 0o644); err != nil {
		emuInitErr = err
		return
	}
	const anchorLine = "__attribute__((used)) __shared__ unsigned char eg_emu_shared_anchor;"
	pchHdr := strings.Replace(patched, anchorLine, "// anchor in translation unit", 1)
	pchHdrPath := filepath.Join(emuCacheDir, "cudahostemu_pch.h")
	if err := os.WriteFile(pchHdrPath, []byte(pchHdr), 0o644); err != nil {
		emuInitErr = err
		return
	}
	pchOut := filepath.Join(emuCacheDir, "cudahostemu_pch.h.pch")
	cmd := exec.Command(emuCXX, "-std=c++20", "-O0", "-w", "-pthread", "-I", emuCacheDir, "-x", "c++-header", pchHdrPath, "-o", pchOut)
	if out, err := cmd.CombinedOutput(); err == nil {
		emuPCHPath = pchOut
	} else {
		_ = out
	}
}

func patchHostEmuHeader(h string) (string, error) {
	edits := []struct{ old, new string }{
		{
			old: `inline void eg_emu_wake_delayers();

struct eg_emu_warp {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t active_mask;
    uint32_t arrived_mask = 0;
    uint32_t target_mask[32] = {};
    uint32_t released_eff[32] = {};
    unsigned lane_gen[32] = {};
    uint64_t val[32] = {};
    const void* ptr[32] = {};
    uint32_t regs[32][8] = {};
    std::atomic<int>* stalled = nullptr;  // the block's count of lanes blocked here

    explicit eg_emu_warp(int n)
        : active_mask(n >= 32 ? 0xffffffffu : ((1u << n) - 1u)) {}

    uint32_t sync(uint32_t mask, int lane) {
        std::unique_lock<std::mutex> lock(mu);
        const uint32_t bit = 1u << lane;
        if (!(mask & bit)) {
            std::fprintf(stderr, "cudahostemu: lane %d not in warp sync mask %#x\n", lane, mask);
            std::fflush(stderr);
            std::_Exit(3);
        }
        uint32_t eff = mask & active_mask;
        for (uint32_t m = eff & arrived_mask; m; m &= m - 1) {
            int k = __builtin_ctz(m);
            if ((target_mask[k] & active_mask) != eff) {
                std::fprintf(stderr, "cudahostemu: conflicting warp sync masks %#x (lane %d) and %#x (lane %d)\n",
                             mask, lane, target_mask[k], k);
                std::fflush(stderr);
                std::_Exit(3);
            }
        }
        arrived_mask |= bit;
        target_mask[lane] = mask;
        unsigned g = lane_gen[lane];
        if ((arrived_mask & eff) == eff) {
            arrived_mask &= ~eff;
            for (uint32_t m = eff; m; m &= m - 1) {
                int k = __builtin_ctz(m);
                target_mask[k] = 0;
                released_eff[k] = eff;
                ++lane_gen[k];
            }
            if (stalled) stalled->fetch_sub(__builtin_popcount(eff) - 1);
            cv.notify_all();
            return eff;
        }
        if (stalled) {
            stalled->fetch_add(1);
            eg_emu_wake_delayers();
        }
        cv.wait(lock, [&] { return lane_gen[lane] != g; });
        return released_eff[lane];
    }

    void drop(int lane) {
        std::lock_guard<std::mutex> lock(mu);
        active_mask &= ~(1u << lane);
        bool woke = false;
        for (int k = 0; k < 32; ++k) {
            if (!(arrived_mask & (1u << k))) continue;
            uint32_t eff = target_mask[k] & active_mask;
            if (eff && (arrived_mask & eff) == eff) {
                arrived_mask &= ~eff;
                for (uint32_t m = eff; m; m &= m - 1) {
                    int j = __builtin_ctz(m);
                    target_mask[j] = 0;
                    released_eff[j] = eff;
                    ++lane_gen[j];
                }
                if (stalled) stalled->fetch_sub(__builtin_popcount(eff));
                woke = true;
            }
        }
        if (woke) cv.notify_all();
    }
};`,
			new: `inline thread_local int eg_emu_lane;
inline void eg_emu_wake_delayers();
inline void eg_emu_warp_deadlock(uint32_t mask);
inline void eg_emu_swap_lane_tls(int prev, int next);

struct eg_emu_ctx {
    uint64_t regs[22] = {};
};

#if defined(__aarch64__)
__attribute__((naked)) inline void eg_emu_ctx_swap(eg_emu_ctx* from, const eg_emu_ctx* to) {
    asm volatile(
        "stp x19, x20, [x0, #0]\n\t"
        "stp x21, x22, [x0, #16]\n\t"
        "stp x23, x24, [x0, #32]\n\t"
        "stp x25, x26, [x0, #48]\n\t"
        "stp x27, x28, [x0, #64]\n\t"
        "stp x29, x30, [x0, #80]\n\t"
        "mov x2, sp\n\t"
        "str x2, [x0, #96]\n\t"
        "stp d8, d9, [x0, #104]\n\t"
        "stp d10, d11, [x0, #120]\n\t"
        "stp d12, d13, [x0, #136]\n\t"
        "stp d14, d15, [x0, #152]\n\t"
        "ldp x19, x20, [x1, #0]\n\t"
        "ldp x21, x22, [x1, #16]\n\t"
        "ldp x23, x24, [x1, #32]\n\t"
        "ldp x25, x26, [x1, #48]\n\t"
        "ldp x27, x28, [x1, #64]\n\t"
        "ldp x29, x30, [x1, #80]\n\t"
        "ldr x2, [x1, #96]\n\t"
        "mov sp, x2\n\t"
        "ldp d8, d9, [x1, #104]\n\t"
        "ldp d10, d11, [x1, #120]\n\t"
        "ldp d12, d13, [x1, #136]\n\t"
        "ldp d14, d15, [x1, #152]\n\t"
        "ret\n\t"
    );
}

__attribute__((naked)) inline void eg_emu_fiber_trampoline() {
    asm volatile(
        "mov x0, x20\n\t"
        "blr x19\n\t"
        "brk #0\n\t"
    );
}
#else
inline void eg_emu_ctx_swap(eg_emu_ctx*, const eg_emu_ctx*) {}
inline void eg_emu_fiber_trampoline() {}
#endif

struct eg_emu_warp {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t active_mask;
    uint32_t arrived_mask = 0;
    uint32_t target_mask[32] = {};
    uint32_t released_eff[32] = {};
    unsigned lane_gen[32] = {};
    unsigned full_gen = 0;
    unsigned ldmat_gen = 0xffffffffu;
    uint64_t val[2][32] = {};
    uint64_t div_val[32] = {};
    const void* ptr[2][32] = {};
    uint32_t ldmat_out[2][32][4] = {};
    uint32_t regs[2][32][8] = {};
    std::vector<float> bulk_val[2][32];
    std::atomic<int>* stalled = nullptr;  // the block's count of lanes blocked here

    bool fiber_mode = false;
    int cur_fiber = -1;
    int local_stalled = 0;
    int local_sync_arrived = 0;
    uint32_t runnable_mask = 0;
    uint32_t sync_mask = 0;
    uint32_t mbar_mask = 0;
    uint32_t cluster_mask = 0;
    uint32_t named_mask[16] = {};
    eg_emu_ctx sched_ctx;
    eg_emu_ctx fiber_ctx[32];
    dim3 lane_tidx[32];
    dim3 lane_bidx[32];

    explicit eg_emu_warp(int n)
        : active_mask(n >= 32 ? 0xffffffffu : ((1u << n) - 1u)),
          runnable_mask(active_mask) {}

    int next_runnable(int after_lane) const {
        uint32_t higher = (after_lane < 31) ? (runnable_mask & ~((1u << (after_lane + 1)) - 1u)) : 0u;
        return __builtin_ctz(higher ? higher : runnable_mask);
    }

    void flush_stalled() {
        if (local_stalled != 0 && stalled) {
            stalled->fetch_add(local_stalled);
            local_stalled = 0;
        }
    }

    void switch_to(int next) {
        int prev = cur_fiber;
        if (next == prev) return;
        if (prev >= 0) {
            lane_tidx[prev] = threadIdx;
            lane_bidx[prev] = blockIdx;
        }
        eg_emu_swap_lane_tls(prev, next);
        cur_fiber = next;
        if (next >= 0) {
            eg_emu_lane = next;
            threadIdx = lane_tidx[next];
            blockIdx = lane_bidx[next];
        }
        eg_emu_ctx* from = (prev >= 0) ? &fiber_ctx[prev] : &sched_ctx;
        const eg_emu_ctx* to = (next >= 0) ? &fiber_ctx[next] : &sched_ctx;
        eg_emu_ctx_swap(from, to);
    }

    void yield_runnable() {
        if (!fiber_mode || runnable_mask == 0) return;
        int next = next_runnable(cur_fiber);
        if (next != cur_fiber) switch_to(next);
    }

    void yield_mbar(std::unique_lock<std::mutex>& lock) {
        flush_stalled();
        const uint32_t bit = 1u << cur_fiber;
        mbar_mask |= bit;
        runnable_mask &= ~bit;
        if (runnable_mask != 0) {
            int next = next_runnable(cur_fiber);
            lock.unlock();
            switch_to(next);
            lock.lock();
        }
    }

    void finish_mbar(std::unique_lock<std::mutex>& lock) {
        const uint32_t bit = 1u << cur_fiber;
        mbar_mask &= ~bit;
        runnable_mask |= bit;
        if (mbar_mask != 0) {
            int next = __builtin_ctz(mbar_mask);
            mbar_mask &= ~(1u << next);
            runnable_mask |= (1u << next);
            lock.unlock();
            switch_to(next);
            lock.lock();
        }
    }

    uint32_t sync(uint32_t mask, int lane) {
        const uint32_t bit = 1u << lane;
        if (!(mask & bit)) {
            std::fprintf(stderr, "cudahostemu: lane %d not in warp sync mask %#x\n", lane, mask);
            std::fflush(stderr);
            std::_Exit(3);
        }
        if (fiber_mode) {
            uint32_t eff = mask & active_mask;
            for (uint32_t m = eff & arrived_mask; m; m &= m - 1) {
                int k = __builtin_ctz(m);
                if ((target_mask[k] & active_mask) != eff) {
                    std::fprintf(stderr, "cudahostemu: conflicting warp sync masks %#x (lane %d) and %#x (lane %d)\n",
                                 mask, lane, target_mask[k], k);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
            arrived_mask |= bit;
            target_mask[lane] = mask;
            unsigned g = lane_gen[lane];
            if ((arrived_mask & eff) == eff) {
                arrived_mask &= ~eff;
                if (eff == 0xffffffffu) ++full_gen;
                for (uint32_t m = eff; m; m &= m - 1) {
                    int k = __builtin_ctz(m);
                    target_mask[k] = 0;
                    released_eff[k] = eff;
                    ++lane_gen[k];
                }
                int released_others = __builtin_popcount(eff) - 1;
                local_stalled -= released_others;
                if (local_stalled < 0) {
                    if (stalled) stalled->fetch_add(local_stalled);
                    local_stalled = 0;
                }
                runnable_mask |= eff;
                int next = __builtin_ctz(runnable_mask);
                if (next != lane) switch_to(next);
                return eff;
            }
            runnable_mask &= ~bit;
            ++local_stalled;
            while (lane_gen[lane] == g) {
                if (runnable_mask != 0) {
                    switch_to(next_runnable(lane));
                    continue;
                }
                if (mbar_mask != 0) {
                    flush_stalled();
                    int next = __builtin_ctz(mbar_mask);
                    mbar_mask &= ~(1u << next);
                    runnable_mask |= (1u << next);
                    switch_to(next);
                    continue;
                }
                flush_stalled();
                eg_emu_warp_deadlock(mask);
            }
            return released_eff[lane];
        }
        std::unique_lock<std::mutex> lock(mu);
        uint32_t eff = mask & active_mask;
        for (uint32_t m = eff & arrived_mask; m; m &= m - 1) {
            int k = __builtin_ctz(m);
            if ((target_mask[k] & active_mask) != eff) {
                std::fprintf(stderr, "cudahostemu: conflicting warp sync masks %#x (lane %d) and %#x (lane %d)\n",
                             mask, lane, target_mask[k], k);
                std::fflush(stderr);
                std::_Exit(3);
            }
        }
        arrived_mask |= bit;
        target_mask[lane] = mask;
        unsigned g = lane_gen[lane];
        if ((arrived_mask & eff) == eff) {
            arrived_mask &= ~eff;
            if (eff == 0xffffffffu) ++full_gen;
            for (uint32_t m = eff; m; m &= m - 1) {
                int k = __builtin_ctz(m);
                target_mask[k] = 0;
                released_eff[k] = eff;
                ++lane_gen[k];
            }
            if (stalled) stalled->fetch_sub(__builtin_popcount(eff) - 1);
            cv.notify_all();
            return eff;
        }
        if (stalled) {
            stalled->fetch_add(1);
            eg_emu_wake_delayers();
        }
        cv.wait(lock, [&] { return lane_gen[lane] != g; });
        return released_eff[lane];
    }

    void drop(int lane) {
        if (fiber_mode) {
            active_mask &= ~(1u << lane);
            runnable_mask &= ~(1u << lane);
            for (int k = 0; k < 32; ++k) {
                if (!(arrived_mask & (1u << k))) continue;
                uint32_t eff = target_mask[k] & active_mask;
                if (eff && (arrived_mask & eff) == eff) {
                    arrived_mask &= ~eff;
                    for (uint32_t m = eff; m; m &= m - 1) {
                        int j = __builtin_ctz(m);
                        target_mask[j] = 0;
                        released_eff[j] = eff;
                        ++lane_gen[j];
                    }
                    int released = __builtin_popcount(eff);
                    local_stalled -= released;
                    if (local_stalled < 0) {
                        if (stalled) stalled->fetch_add(local_stalled);
                        local_stalled = 0;
                    }
                    runnable_mask |= eff;
                }
            }
            flush_stalled();
            return;
        }
        std::lock_guard<std::mutex> lock(mu);
        active_mask &= ~(1u << lane);
        bool woke = false;
        for (int k = 0; k < 32; ++k) {
            if (!(arrived_mask & (1u << k))) continue;
            uint32_t eff = target_mask[k] & active_mask;
            if (eff && (arrived_mask & eff) == eff) {
                arrived_mask &= ~eff;
                for (uint32_t m = eff; m; m &= m - 1) {
                    int j = __builtin_ctz(m);
                    target_mask[j] = 0;
                    released_eff[j] = eff;
                    ++lane_gen[j];
                }
                if (stalled) stalled->fetch_sub(__builtin_popcount(eff));
                woke = true;
            }
        }
        if (woke) cv.notify_all();
    }
};`,
		},
		{
			old: `inline thread_local eg_emu_cluster* eg_emu_cur_cluster;
inline thread_local int eg_emu_lane;
inline thread_local int eg_emu_rank;`,
			new: `inline thread_local eg_emu_cluster* eg_emu_cur_cluster;
inline thread_local int eg_emu_rank;`,
		},
		{
			old: `inline void __syncthreads() {
    eg_emu_block* b = eg_emu_cur_block;
    std::unique_lock<std::mutex> lock(b->bar_mu);
    if (++b->sync_arrived == b->live_threads) {
        eg_emu_sync_release(b, b->sync_arrived - 1);
        return;
    }
    ++b->waiting_sync;
    eg_emu_check_deadlock(b, "__syncthreads");
    eg_emu_release_delayers(b);
    const unsigned g = b->sync_gen;
    b->sync_cv.wait(lock, [&] { return b->sync_gen != g; });
}`,
			new: `inline void eg_emu_warp_deadlock(uint32_t mask) {
    if (eg_emu_block* b = eg_emu_cur_block) {
        std::lock_guard<std::mutex> lock(b->bar_mu);
        eg_emu_check_deadlock(b, "warp sync");
    }
    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) warp deadlock in sync mask %#x\n",
                 blockIdx.x, blockIdx.y, blockIdx.z, mask);
    std::fflush(stderr);
    std::_Exit(3);
}

inline void __syncthreads() {
    eg_emu_block* b = eg_emu_cur_block;
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w && w->fiber_mode) {
        const uint32_t bit = 1u << eg_emu_lane;
        w->sync_mask |= bit;
        w->runnable_mask &= ~bit;
        ++w->local_sync_arrived;
        if (w->runnable_mask != 0) {
            w->switch_to(w->next_runnable(eg_emu_lane));
            return;
        }
        w->flush_stalled();
        std::unique_lock<std::mutex> lock(b->bar_mu);
        const unsigned g = b->sync_gen;
        for (;;) {
            if (w->local_sync_arrived > 0) {
                int arr = w->local_sync_arrived;
                w->local_sync_arrived = 0;
                b->sync_arrived += arr;
                if (b->sync_arrived == b->live_threads) {
                    eg_emu_sync_release(b, b->sync_arrived - arr);
                    break;
                }
                b->waiting_sync += arr;
            }
            if (b->sync_gen != g) break;
            if (w->runnable_mask != 0) {
                int next = w->next_runnable(eg_emu_lane);
                lock.unlock();
                w->switch_to(next);
                if (b->sync_gen != g) return;
                lock.lock();
                continue;
            }
            if (w->mbar_mask != 0) {
                int next = __builtin_ctz(w->mbar_mask);
                w->mbar_mask &= ~(1u << next);
                w->runnable_mask |= (1u << next);
                lock.unlock();
                w->switch_to(next);
                if (b->sync_gen != g) return;
                lock.lock();
                continue;
            }
            eg_emu_check_deadlock(b, "__syncthreads");
            eg_emu_release_delayers(b);
            b->sync_cv.wait(lock, [&] { return b->sync_gen != g; });
        }
        if (w->sync_mask != 0) {
            w->runnable_mask |= w->sync_mask;
            w->sync_mask = 0;
            int next = __builtin_ctz(w->runnable_mask);
            if (next != eg_emu_lane) {
                lock.unlock();
                w->switch_to(next);
                return;
            }
        }
        return;
    }
    std::unique_lock<std::mutex> lock(b->bar_mu);
    if (++b->sync_arrived == b->live_threads) {
        eg_emu_sync_release(b, b->sync_arrived - 1);
        return;
    }
    ++b->waiting_sync;
    eg_emu_check_deadlock(b, "__syncthreads");
    eg_emu_release_delayers(b);
    const unsigned g = b->sync_gen;
    b->sync_cv.wait(lock, [&] { return b->sync_gen != g; });
}`,
		},
		{
			old: `    ++nb.arrived;
    ++b->waiting_named;
    if (nb.arrived == nb.expected) {
        b->waiting_named -= nb.expected;
        nb.arrived = 0;
        nb.expected = 0;
        ++nb.gen;
        nb.cv.notify_all();
        return;
    }
    for (int j = 0; j < 16; ++j) {
        auto& m = b->named[j];
        if (m.arrived > 0 && (b->live_threads < m.expected || b->waiting_named == b->live_threads)) {
            std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived)\n",
                         blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
            std::fflush(stderr);
            std::_Exit(3);
        }
    }
    eg_emu_check_deadlock(b, "named barrier");
    eg_emu_release_delayers(b);
    unsigned g = nb.gen;
    nb.cv.wait(lock, [&] { return nb.gen != g; });`,
			new: `    eg_emu_warp* w = eg_emu_cur_warp;
    ++nb.arrived;
    ++b->waiting_named;
    if (nb.arrived == nb.expected) {
        b->waiting_named -= nb.expected;
        nb.arrived = 0;
        nb.expected = 0;
        ++nb.gen;
        nb.cv.notify_all();
        if (w && w->fiber_mode && w->named_mask[id] != 0) {
            w->runnable_mask |= w->named_mask[id];
            w->named_mask[id] = 0;
            int next = __builtin_ctz(w->runnable_mask);
            if (next != eg_emu_lane) {
                lock.unlock();
                w->switch_to(next);
                return;
            }
        }
        return;
    }
    unsigned g = nb.gen;
    if (w && w->fiber_mode) {
        w->flush_stalled();
        const uint32_t bit = 1u << eg_emu_lane;
        w->named_mask[id] |= bit;
        w->runnable_mask &= ~bit;
        if (w->runnable_mask != 0) {
            int next = w->next_runnable(eg_emu_lane);
            lock.unlock();
            w->switch_to(next);
            return;
        }
        while (nb.gen == g) {
            if (w->mbar_mask != 0) {
                int next = __builtin_ctz(w->mbar_mask);
                w->mbar_mask &= ~(1u << next);
                w->runnable_mask |= (1u << next);
                lock.unlock();
                w->switch_to(next);
                if (nb.gen != g) return;
                lock.lock();
                continue;
            }
            for (int j = 0; j < 16; ++j) {
                auto& m = b->named[j];
                if (m.arrived > 0 && (b->live_threads < m.expected || b->waiting_named == b->live_threads)) {
                    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived)\n",
                                 blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
            eg_emu_check_deadlock(b, "named barrier");
            eg_emu_release_delayers(b);
            nb.cv.wait(lock, [&] { return nb.gen != g; });
        }
        if (w->named_mask[id] != 0) {
            w->runnable_mask |= w->named_mask[id];
            w->named_mask[id] = 0;
            int next = __builtin_ctz(w->runnable_mask);
            if (next != eg_emu_lane) {
                lock.unlock();
                w->switch_to(next);
                return;
            }
        }
        return;
    }
    for (int j = 0; j < 16; ++j) {
        auto& m = b->named[j];
        if (m.arrived > 0 && (b->live_threads < m.expected || b->waiting_named == b->live_threads)) {
            std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived)\n",
                         blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
            std::fflush(stderr);
            std::_Exit(3);
        }
    }
    eg_emu_check_deadlock(b, "named barrier");
    eg_emu_release_delayers(b);
    nb.cv.wait(lock, [&] { return nb.gen != g; });`,
		},
		{
			old: `inline void eg_emu_cluster_sync() {
    if (!eg_emu_cur_cluster) {
        std::fprintf(stderr, "cudahostemu: cluster_sync outside cluster\n");
        std::fflush(stderr);
        std::_Exit(3);
    }
    eg_emu_cur_block->cluster_stalled.fetch_add(1);
    eg_emu_wake_delayers();
    eg_emu_cur_cluster->bar.arrive_and_wait();
    eg_emu_cur_block->cluster_stalled.fetch_sub(1);
}`,
			new: `inline void eg_emu_cluster_sync() {
    if (!eg_emu_cur_cluster) {
        std::fprintf(stderr, "cudahostemu: cluster_sync outside cluster\n");
        std::fflush(stderr);
        std::_Exit(3);
    }
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w && w->fiber_mode) {
        w->flush_stalled();
        const uint32_t bit = 1u << eg_emu_lane;
        w->cluster_mask |= bit;
        w->runnable_mask &= ~bit;
        if (w->runnable_mask != 0) {
            w->switch_to(w->next_runnable(eg_emu_lane));
            return;
        }
        int cnt = __builtin_popcount(w->cluster_mask);
        eg_emu_cur_block->cluster_stalled.fetch_add(cnt);
        eg_emu_wake_delayers();
        eg_emu_cur_cluster->bar.arrive_and_wait();
        eg_emu_cur_block->cluster_stalled.fetch_sub(cnt);
        w->runnable_mask |= w->cluster_mask;
        w->cluster_mask = 0;
        int next = __builtin_ctz(w->runnable_mask);
        if (next != eg_emu_lane) w->switch_to(next);
        return;
    }
    eg_emu_cur_block->cluster_stalled.fetch_add(1);
    eg_emu_wake_delayers();
    eg_emu_cur_cluster->bar.arrive_and_wait();
    eg_emu_cur_block->cluster_stalled.fetch_sub(1);
}`,
		},
		{
			old: `template <typename T> T eg_emu_exchange(unsigned mask, T v, int src) {
    static_assert(sizeof(T) <= 8, "shuffle operand too large");
    eg_emu_warp* w = eg_emu_cur_warp;
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(T));
    w->val[eg_emu_lane] = bits;
    w->sync(mask, eg_emu_lane);
    uint64_t got = w->val[src & 31];
    w->sync(mask, eg_emu_lane);
    T r;
    std::memcpy(&r, &got, sizeof(T));
    return r;
}`,
			new: `template <typename T> T eg_emu_exchange(unsigned mask, T v, int src) {
    static_assert(sizeof(T) <= 8, "shuffle operand too large");
    eg_emu_warp* w = eg_emu_cur_warp;
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(T));
    if (w->fiber_mode && mask == 0xffffffffu && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->val[slot][eg_emu_lane] = bits;
        w->sync(0xffffffffu, eg_emu_lane);
        uint64_t got = w->val[slot][src & 31];
        T r;
        std::memcpy(&r, &got, sizeof(T));
        return r;
    }
    w->div_val[eg_emu_lane] = bits;
    w->sync(mask, eg_emu_lane);
    uint64_t got = w->div_val[src & 31];
    w->sync(mask, eg_emu_lane);
    T r;
    std::memcpy(&r, &got, sizeof(T));
    return r;
}
inline void eg_warp_sum_many(float* v, int n) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->bulk_val[slot][eg_emu_lane].assign(v, v + n);
        w->sync(0xffffffffu, eg_emu_lane);
        for (int k = 0; k < n; ++k) {
            float b[32];
            for (int i = 0; i < 32; ++i) b[i] = w->bulk_val[slot][i][k];
            for (int m = 16; m > 0; m >>= 1) {
                float nxt[32];
                for (int i = 0; i < 32; ++i) nxt[i] = b[i] + b[i ^ m];
                for (int i = 0; i < 32; ++i) b[i] = nxt[i];
            }
            v[k] = b[eg_emu_lane];
        }
        return;
    }
    for (int k = 0; k < n; ++k) {
        float x = v[k];
        for (int m = 16; m > 0; m >>= 1) x += eg_emu_exchange(0xffffffffu, x, eg_emu_lane ^ m);
        v[k] = x;
    }
}`,
		},
		{
			old: `        std::this_thread::yield();
    }`,
			new: `        if (eg_emu_cur_warp) eg_emu_cur_warp->yield_runnable();
        std::this_thread::yield();
    }`,
		},
		{
			old: `#if !defined(EG_EMU_SYNC_MBAR)
        ++b->delaying;
#endif`,
			new: `#if !defined(EG_EMU_SYNC_MBAR)
        if (!std::getenv("EG_EMU_SYNC_MBAR")) ++b->delaying;
#endif`,
		},
		{
			old: `#if defined(EG_EMU_SYNC_MBAR)
    {
        std::lock_guard<std::mutex> lock(b->bar_mu);
        effect();
    }
    eg_emu_mbar_arrive_tx(bar, 0, "eg_emu_mbar_arrive_effect");
#else
    {
        std::lock_guard<std::mutex> lock(b->bar_mu);
        eg_emu_mbar& m = eg_emu_mbar_get(b, bar, "eg_emu_mbar_arrive_effect");
        m.effects.push_back({m.phase, std::move(effect)});
    }
    eg_emu_mbar_arrive_tx(bar, 0, "eg_emu_mbar_arrive_effect");
#endif`,
			new: `    if (std::getenv("EG_EMU_SYNC_MBAR")) {
        std::lock_guard<std::mutex> lock(b->bar_mu);
        effect();
    } else {
        std::lock_guard<std::mutex> lock(b->bar_mu);
        eg_emu_mbar& m = eg_emu_mbar_get(b, bar, "eg_emu_mbar_arrive_effect");
        m.effects.push_back({m.phase, std::move(effect)});
    }
    eg_emu_mbar_arrive_tx(bar, 0, "eg_emu_mbar_arrive_effect");`,
		},
		{
			old: `        while (!w.done) {
            b->mbar_cv.wait_for(lock, std::chrono::microseconds(200));
            if (!w.done) eg_emu_check_deadlock(b, "mbarrier wait");
        }
        c = w.target;
        gen = w.gen;
    }
#if !defined(EG_EMU_SYNC_MBAR)
    while (b->delay_gen == gen) {
        if (eg_emu_quiescent(b)) {
            ++b->delay_gen;
            b->delaying = 0;
            b->mbar_cv.notify_all();
            break;
        }
        b->mbar_cv.wait_for(lock, std::chrono::microseconds(200));
    }
#endif
    eg_emu_mbar_deliver(b, m, c);`,
			new: `        while (!w.done) {
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->runnable_mask != (1u << eg_emu_lane)) {
                eg_emu_cur_warp->yield_mbar(lock);
                continue;
            }
            eg_emu_check_deadlock(b, "mbarrier wait");
            eg_emu_release_delayers(b);
            b->mbar_cv.wait_for(lock, std::chrono::microseconds(200));
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->mbar_mask != 0) {
                eg_emu_cur_warp->runnable_mask |= eg_emu_cur_warp->mbar_mask;
                eg_emu_cur_warp->mbar_mask = 0;
            }
        }
        c = w.target;
        gen = w.gen;
    }
#if !defined(EG_EMU_SYNC_MBAR)
    if (!std::getenv("EG_EMU_SYNC_MBAR")) {
        while (b->delay_gen == gen) {
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->runnable_mask != (1u << eg_emu_lane)) {
                eg_emu_cur_warp->yield_mbar(lock);
                continue;
            }
            if (eg_emu_quiescent(b)) {
                ++b->delay_gen;
                b->delaying = 0;
                b->mbar_cv.notify_all();
                break;
            }
            b->mbar_cv.wait_for(lock, std::chrono::microseconds(200));
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->mbar_mask != 0) {
                eg_emu_cur_warp->runnable_mask |= eg_emu_cur_warp->mbar_mask;
                eg_emu_cur_warp->mbar_mask = 0;
            }
        }
    }
#endif
    if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode) {
        eg_emu_cur_warp->finish_mbar(lock);
    }
    eg_emu_mbar_deliver(b, m, c);`,
		},
		{
			old: `#if defined(EG_EMU_SYNC_MBAR)
    std::memcpy(dst, data.data(), n);
#else
    std::memset(dst, 0xff, n);
    const uint64_t seq = ++b->bulk_seq;
    b->bulk.emplace(dst, eg_emu_bulk{bar, m.phase, seq, std::move(data)});
    m.copies.push_back({dst, seq});
#endif`,
			new: `    if (std::getenv("EG_EMU_SYNC_MBAR")) {
        std::memcpy(dst, data.data(), n);
    } else {
        std::memset(dst, 0xff, n);
        const uint64_t seq = ++b->bulk_seq;
        b->bulk.emplace(dst, eg_emu_bulk{bar, m.phase, seq, std::move(data)});
        m.copies.push_back({dst, seq});
    }`,
		},
		{
			old: `inline unsigned __ballot_sync(unsigned mask, int pred) {
    eg_emu_warp* w = eg_emu_cur_warp;
    w->val[eg_emu_lane] = pred != 0;
    uint32_t eff = w->sync(mask, eg_emu_lane);
    unsigned r = 0;
    for (uint32_t m = eff; m; m &= m - 1) {
        int i = __builtin_ctz(m);
        r |= (unsigned)(w->val[i] & 1) << i;
    }
    w->sync(mask, eg_emu_lane);
    return r;
}
inline int __any_sync(unsigned mask, int pred) {
    return __ballot_sync(mask, pred) != 0;
}
inline int __all_sync(unsigned mask, int pred) {
    eg_emu_warp* w = eg_emu_cur_warp;
    w->val[eg_emu_lane] = pred != 0;
    uint32_t eff = w->sync(mask, eg_emu_lane);
    int r = 1;
    for (uint32_t m = eff; m; m &= m - 1) {
        int i = __builtin_ctz(m);
        if (!(w->val[i] & 1)) r = 0;
    }
    w->sync(mask, eg_emu_lane);
    return r;
}`,
			new: `inline unsigned __ballot_sync(unsigned mask, int pred) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && mask == 0xffffffffu && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->val[slot][eg_emu_lane] = pred != 0;
        uint32_t eff = w->sync(0xffffffffu, eg_emu_lane);
        unsigned r = 0;
        for (uint32_t m = eff; m; m &= m - 1) {
            int i = __builtin_ctz(m);
            r |= (unsigned)(w->val[slot][i] & 1) << i;
        }
        return r;
    }
    w->div_val[eg_emu_lane] = pred != 0;
    uint32_t eff = w->sync(mask, eg_emu_lane);
    unsigned r = 0;
    for (uint32_t m = eff; m; m &= m - 1) {
        int i = __builtin_ctz(m);
        r |= (unsigned)(w->div_val[i] & 1) << i;
    }
    w->sync(mask, eg_emu_lane);
    return r;
}
inline int __any_sync(unsigned mask, int pred) {
    return __ballot_sync(mask, pred) != 0;
}
inline int __all_sync(unsigned mask, int pred) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && mask == 0xffffffffu && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->val[slot][eg_emu_lane] = pred != 0;
        uint32_t eff = w->sync(0xffffffffu, eg_emu_lane);
        int r = 1;
        for (uint32_t m = eff; m; m &= m - 1) {
            int i = __builtin_ctz(m);
            if (!(w->val[slot][i] & 1)) r = 0;
        }
        return r;
    }
    w->div_val[eg_emu_lane] = pred != 0;
    uint32_t eff = w->sync(mask, eg_emu_lane);
    int r = 1;
    for (uint32_t m = eff; m; m &= m - 1) {
        int i = __builtin_ctz(m);
        if (!(w->div_val[i] & 1)) r = 0;
    }
    w->sync(mask, eg_emu_lane);
    return r;
}`,
		},
		{
			old: `inline void eg_emu_ldmatrix_x4(uint32_t r[4], const void* row, bool trans) {
    eg_emu_warp* w = eg_emu_cur_warp;
    w->ptr[eg_emu_lane] = row;
    w->sync(0xffffffffu, eg_emu_lane);
    for (int j = 0; j < 4; ++j) {
        uint16_t h[2];
        for (int k = 0; k < 2; ++k) {
            int rr = eg_emu_lane / 4, cc = 2 * (eg_emu_lane % 4) + k;
            if (trans) std::swap(rr, cc);
            std::memcpy(&h[k], (const uint16_t*)w->ptr[8 * j + rr] + cc, 2);
        }
        r[j] = h[0] | ((uint32_t)h[1] << 16);
    }
    w->sync(0xffffffffu, eg_emu_lane);
}`,
			new: `inline void eg_emu_ldmatrix_x4(uint32_t r[4], const void* row, bool trans) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->ptr[slot][eg_emu_lane] = row;
        w->sync(0xffffffffu, eg_emu_lane);
        if (w->ldmat_gen != w->full_gen) {
            w->ldmat_gen = w->full_gen;
            for (int l = 0; l < 32; ++l) {
                for (int j = 0; j < 4; ++j) {
                    uint16_t h[2];
                    for (int k = 0; k < 2; ++k) {
                        int rr = l / 4, cc = 2 * (l % 4) + k;
                        if (trans) std::swap(rr, cc);
                        std::memcpy(&h[k], (const uint16_t*)w->ptr[slot][8 * j + rr] + cc, 2);
                    }
                    w->ldmat_out[slot][l][j] = h[0] | ((uint32_t)h[1] << 16);
                }
            }
        }
        for (int j = 0; j < 4; ++j) r[j] = w->ldmat_out[slot][eg_emu_lane][j];
        return;
    }
    w->ptr[0][eg_emu_lane] = row;
    w->sync(0xffffffffu, eg_emu_lane);
    for (int j = 0; j < 4; ++j) {
        uint16_t h[2];
        for (int k = 0; k < 2; ++k) {
            int rr = eg_emu_lane / 4, cc = 2 * (eg_emu_lane % 4) + k;
            if (trans) std::swap(rr, cc);
            std::memcpy(&h[k], (const uint16_t*)w->ptr[0][8 * j + rr] + cc, 2);
        }
        r[j] = h[0] | ((uint32_t)h[1] << 16);
    }
    w->sync(0xffffffffu, eg_emu_lane);
}`,
		},
		{
			old: `template <float (*eg_emu_elem)(uint32_t, int)>
inline void eg_emu_mma_16816(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    eg_emu_warp* w = eg_emu_cur_warp;
    uint32_t* mine = w->regs[eg_emu_lane];
    for (int i = 0; i < 4; ++i) mine[i] = a[i];
    mine[4] = b[0];
    mine[5] = b[1];
    w->sync(0xffffffffu, eg_emu_lane);
    auto A = [&](int row, int col) {
        int lane = (row % 8) * 4 + (col % 8) / 2;
        int reg = (row / 8) + 2 * (col / 8);
        return eg_emu_elem(w->regs[lane][reg], col & 1);
    };
    auto B = [&](int k, int col) {
        int lane = col * 4 + (k % 8) / 2;
        return eg_emu_elem(w->regs[lane][4 + k / 8], k & 1);
    };
    int g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        int row = g + 8 * (i / 2), col = 2 * t + (i & 1);
        float acc = c[i];
        for (int k = 0; k < 16; ++k) acc += A(row, k) * B(k, col);
        out[i] = acc;
    }
    w->sync(0xffffffffu, eg_emu_lane);
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}`,
			new: `template <float (*eg_emu_elem)(uint32_t, int)>
inline void eg_emu_mma_16816(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    eg_emu_warp* w = eg_emu_cur_warp;
    unsigned slot = (w->fiber_mode && w->active_mask == 0xffffffffu) ? (w->full_gen & 1u) : 0u;
    uint32_t* mine = w->regs[slot][eg_emu_lane];
    for (int i = 0; i < 4; ++i) mine[i] = a[i];
    mine[4] = b[0];
    mine[5] = b[1];
    w->sync(0xffffffffu, eg_emu_lane);
    auto A = [&](int row, int col) {
        int lane = (row % 8) * 4 + (col % 8) / 2;
        int reg = (row / 8) + 2 * (col / 8);
        return eg_emu_elem(w->regs[slot][lane][reg], col & 1);
    };
    auto B = [&](int k, int col) {
        int lane = col * 4 + (k % 8) / 2;
        return eg_emu_elem(w->regs[slot][lane][4 + k / 8], k & 1);
    };
    int g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        int row = g + 8 * (i / 2), col = 2 * t + (i & 1);
        float acc = c[i];
        for (int k = 0; k < 16; ++k) acc += A(row, k) * B(k, col);
        out[i] = acc;
    }
    if (!w->fiber_mode || w->active_mask != 0xffffffffu) w->sync(0xffffffffu, eg_emu_lane);
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}`,
		},
		{
			old: `inline void eg_emu_mma_e4m3_16832(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    eg_emu_warp* w = eg_emu_cur_warp;
    uint32_t* mine = w->regs[eg_emu_lane];
    for (int i = 0; i < 4; ++i) mine[i] = a[i];
    mine[4] = b[0];
    mine[5] = b[1];
    w->sync(0xffffffffu, eg_emu_lane);
    auto A = [&](int row, int col) {
        int lane = (row % 8) * 4 + (col % 16) / 4;
        int reg = (row / 8) + 2 * (col / 16);
        return eg_emu_e4m3((w->regs[lane][reg] >> (8 * (col % 4))) & 0xff);
    };
    auto B = [&](int k, int col) {
        int lane = col * 4 + (k % 16) / 4;
        return eg_emu_e4m3((w->regs[lane][4 + k / 16] >> (8 * (k % 4))) & 0xff);
    };
    int g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        int row = g + 8 * (i / 2), col = 2 * t + (i & 1);
        float acc = c[i];
        for (int k = 0; k < 32; ++k) acc += A(row, k) * B(k, col);
        out[i] = acc;
    }
    w->sync(0xffffffffu, eg_emu_lane);
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}`,
			new: `inline void eg_emu_mma_e4m3_16832(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    eg_emu_warp* w = eg_emu_cur_warp;
    unsigned slot = (w->fiber_mode && w->active_mask == 0xffffffffu) ? (w->full_gen & 1u) : 0u;
    uint32_t* mine = w->regs[slot][eg_emu_lane];
    for (int i = 0; i < 4; ++i) mine[i] = a[i];
    mine[4] = b[0];
    mine[5] = b[1];
    w->sync(0xffffffffu, eg_emu_lane);
    auto A = [&](int row, int col) {
        int lane = (row % 8) * 4 + (col % 16) / 4;
        int reg = (row / 8) + 2 * (col / 16);
        return eg_emu_e4m3((w->regs[slot][lane][reg] >> (8 * (col % 4))) & 0xff);
    };
    auto B = [&](int k, int col) {
        int lane = col * 4 + (k % 16) / 4;
        return eg_emu_e4m3((w->regs[slot][lane][4 + k / 16] >> (8 * (k % 4))) & 0xff);
    };
    int g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        int row = g + 8 * (i / 2), col = 2 * t + (i & 1);
        float acc = c[i];
        for (int k = 0; k < 32; ++k) acc += A(row, k) * B(k, col);
        out[i] = acc;
    }
    if (!w->fiber_mode || w->active_mask != 0xffffffffu) w->sync(0xffffffffu, eg_emu_lane);
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}`,
		},
		{
			old: `inline void eg_emu_mma_nvfp4_16864(float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb) {
    eg_emu_warp* w = eg_emu_cur_warp;
    uint32_t* mine = w->regs[eg_emu_lane];
    for (int i = 0; i < 4; ++i) mine[i] = a[i];
    mine[4] = b[0];
    mine[5] = b[1];
    mine[6] = sfa;
    mine[7] = sfb;
    w->sync(0xffffffffu, eg_emu_lane);
    auto A = [&](int row, int k) {
        const int lane = (row % 8) * 4 + (k % 32) / 8;
        const int reg = (row / 8) + 2 * (k / 32);
        const float code = eg_emu_e2m1((w->regs[lane][reg] >> (4 * (k % 8))) & 0xfu);
        const int slane = (row % 8) * 4 + (row / 8);
        const float sf = eg_emu_e4m3((w->regs[slane][6] >> (8 * (k / 16))) & 0xffu);
        return code * sf;
    };
    auto B = [&](int k, int col) {
        const int lane = col * 4 + (k % 32) / 8;
        const float code = eg_emu_e2m1((w->regs[lane][4 + k / 32] >> (4 * (k % 8))) & 0xfu);
        const int slane = col * 4;
        const float sf = eg_emu_e4m3((w->regs[slane][7] >> (8 * (k / 16))) & 0xffu);
        return code * sf;
    };
    const int g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        const int row = g + 8 * (i / 2), col = 2 * t + (i & 1);
        float acc = d[i];
        for (int k = 0; k < 64; ++k) acc += A(row, k) * B(k, col);
        out[i] = acc;
    }
    w->sync(0xffffffffu, eg_emu_lane);
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}`,
			new: `inline void eg_emu_mma_nvfp4_16864(float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb) {
    eg_emu_warp* w = eg_emu_cur_warp;
    unsigned slot = (w->fiber_mode && w->active_mask == 0xffffffffu) ? (w->full_gen & 1u) : 0u;
    uint32_t* mine = w->regs[slot][eg_emu_lane];
    for (int i = 0; i < 4; ++i) mine[i] = a[i];
    mine[4] = b[0];
    mine[5] = b[1];
    mine[6] = sfa;
    mine[7] = sfb;
    w->sync(0xffffffffu, eg_emu_lane);
    auto A = [&](int row, int k) {
        const int lane = (row % 8) * 4 + (k % 32) / 8;
        const int reg = (row / 8) + 2 * (k / 32);
        const float code = eg_emu_e2m1((w->regs[slot][lane][reg] >> (4 * (k % 8))) & 0xfu);
        const int slane = (row % 8) * 4 + (row / 8);
        const float sf = eg_emu_e4m3((w->regs[slot][slane][6] >> (8 * (k / 16))) & 0xffu);
        return code * sf;
    };
    auto B = [&](int k, int col) {
        const int lane = col * 4 + (k % 32) / 8;
        const float code = eg_emu_e2m1((w->regs[slot][lane][4 + k / 32] >> (4 * (k % 8))) & 0xfu);
        const int slane = col * 4;
        const float sf = eg_emu_e4m3((w->regs[slot][slane][7] >> (8 * (k / 16))) & 0xffu);
        return code * sf;
    };
    const int g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        const int row = g + 8 * (i / 2), col = 2 * t + (i & 1);
        float acc = d[i];
        for (int k = 0; k < 64; ++k) acc += A(row, k) * B(k, col);
        out[i] = acc;
    }
    if (!w->fiber_mode || w->active_mask != 0xffffffffu) w->sync(0xffffffffu, eg_emu_lane);
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}`,
		},
		{
			old: `inline thread_local bool eg_emu_wg_async;
inline thread_local std::vector<eg_emu_wg_op> eg_emu_wg_pending;
inline thread_local std::vector<eg_emu_wg_acc> eg_emu_wg_accs;
inline thread_local int eg_emu_wg_committed;`,
			new: `inline thread_local bool eg_emu_wg_async;
inline thread_local std::vector<eg_emu_wg_op> eg_emu_wg_pending;
inline thread_local std::vector<eg_emu_wg_acc> eg_emu_wg_accs;
inline thread_local int eg_emu_wg_committed;

struct eg_emu_warp_tls_bank {
    std::vector<eg_emu_cp> cp_pending[32];
    int cp_committed[32] = {};
    bool wg_async[32] = {};
    std::vector<eg_emu_wg_op> wg_pending[32];
    std::vector<eg_emu_wg_acc> wg_accs[32];
    int wg_committed[32] = {};
    void reset(int nlanes) {
        for (int i = 0; i < nlanes; ++i) {
            cp_pending[i].clear();
            cp_committed[i] = 0;
            wg_async[i] = false;
            wg_pending[i].clear();
            wg_accs[i].clear();
            wg_committed[i] = 0;
        }
    }
};
inline thread_local eg_emu_warp_tls_bank eg_emu_tls_bank;

inline void eg_emu_swap_lane_tls(int prev, int next) {
    auto& b = eg_emu_tls_bank;
    if (prev >= 0) {
        if (!eg_emu_cp_pending.empty() || !b.cp_pending[prev].empty())
            b.cp_pending[prev].swap(eg_emu_cp_pending);
        b.cp_committed[prev] = eg_emu_cp_committed;
        b.wg_async[prev] = eg_emu_wg_async;
        if (!eg_emu_wg_pending.empty() || !b.wg_pending[prev].empty())
            b.wg_pending[prev].swap(eg_emu_wg_pending);
        if (!eg_emu_wg_accs.empty() || !b.wg_accs[prev].empty())
            b.wg_accs[prev].swap(eg_emu_wg_accs);
        b.wg_committed[prev] = eg_emu_wg_committed;
    }
    if (next >= 0) {
        if (!eg_emu_cp_pending.empty() || !b.cp_pending[next].empty())
            eg_emu_cp_pending.swap(b.cp_pending[next]);
        eg_emu_cp_committed = b.cp_committed[next];
        eg_emu_wg_async = b.wg_async[next];
        if (!eg_emu_wg_pending.empty() || !b.wg_pending[next].empty())
            eg_emu_wg_pending.swap(b.wg_pending[next]);
        if (!eg_emu_wg_accs.empty() || !b.wg_accs[next].empty())
            eg_emu_wg_accs.swap(b.wg_accs[next]);
        eg_emu_wg_committed = b.wg_committed[next];
    }
}`,
		},
		{
			old: `inline void eg_emu_wgmma_fill_reg_a(eg_emu_wg_op& op, const uint32_t a[4]) {
    eg_emu_warp* w = eg_emu_cur_warp;
    for (int i = 0; i < 4; ++i) w->regs[eg_emu_lane][i] = a[i];
    w->sync(0xffffffffu, eg_emu_lane);
    const int g = eg_emu_lane / 4;
    if (op.kind == eg_emu_wg_kind_e4m3) {
        for (int r = 0; r < 2; ++r)
            for (int k = 0; k < 32; ++k) {
                int lane = g * 4 + (k % 16) / 4;
                int reg = r + 2 * (k / 16);
                op.a_rows[r][k] = eg_emu_e4m3((w->regs[lane][reg] >> (8 * (k % 4))) & 0xffu);
            }
    } else {
        for (int r = 0; r < 2; ++r)
            for (int k = 0; k < 16; ++k) {
                int lane = g * 4 + (k % 8) / 2;
                int reg = r + 2 * (k / 8);
                uint32_t word = w->regs[lane][reg];
                op.a_rows[r][k] = (op.kind == eg_emu_wg_kind_f16) ? eg_emu_f16(word, k & 1) : eg_emu_bf16(word, k & 1);
            }
    }
    w->sync(0xffffffffu, eg_emu_lane);
}`,
			new: `inline void eg_emu_wgmma_fill_reg_a(eg_emu_wg_op& op, const uint32_t a[4]) {
    eg_emu_warp* w = eg_emu_cur_warp;
    unsigned slot = (w->fiber_mode && w->active_mask == 0xffffffffu) ? (w->full_gen & 1u) : 0u;
    for (int i = 0; i < 4; ++i) w->regs[slot][eg_emu_lane][i] = a[i];
    w->sync(0xffffffffu, eg_emu_lane);
    const int g = eg_emu_lane / 4;
    if (op.kind == eg_emu_wg_kind_e4m3) {
        for (int r = 0; r < 2; ++r)
            for (int k = 0; k < 32; ++k) {
                int lane = g * 4 + (k % 16) / 4;
                int reg = r + 2 * (k / 16);
                op.a_rows[r][k] = eg_emu_e4m3((w->regs[slot][lane][reg] >> (8 * (k % 4))) & 0xffu);
            }
    } else {
        for (int r = 0; r < 2; ++r)
            for (int k = 0; k < 16; ++k) {
                int lane = g * 4 + (k % 8) / 2;
                int reg = r + 2 * (k / 8);
                uint32_t word = w->regs[slot][lane][reg];
                op.a_rows[r][k] = (op.kind == eg_emu_wg_kind_f16) ? eg_emu_f16(word, k & 1) : eg_emu_bf16(word, k & 1);
            }
    }
    if (!w->fiber_mode || w->active_mask != 0xffffffffu) w->sync(0xffffffffu, eg_emu_lane);
}`,
		},
		{
			old: `inline void eg_emu_wgmma_fence() {
#if !defined(EG_EMU_SYNC_WGMMA)
    eg_emu_wg_async = true;
#endif
}`,
			new: `inline void eg_emu_wgmma_fence() {
#if !defined(EG_EMU_SYNC_WGMMA)
    if (!std::getenv("EG_EMU_SYNC_WGMMA")) eg_emu_wg_async = true;
#endif
}`,
		},
		{
			old: `template <typename F>
void eg_emu_run(dim3 grid, dim3 block, size_t smem, int cluster, F body) {
    eg_emu_last_grid = grid;
    const long n = (long)block.x * block.y * block.z;
    if (n <= 0 || n > 1024 || grid.x == 0 || grid.y == 0 || grid.z == 0 ||
        cluster < 1 || cluster > 16 || grid.x % cluster != 0) {
        eg_emu_fail(cudaErrorInvalidConfiguration);
        return;
    }
    gridDim = grid;
    blockDim = block;
    for (unsigned bz = 0; bz < grid.z; ++bz)
    for (unsigned by = 0; by < grid.y; ++by)
    for (unsigned cx = 0; cx < grid.x; cx += cluster) {
        std::memset(eg_emu_shared_start, eg_emu_smem_fill, eg_emu_shared_end - eg_emu_shared_start);
        eg_emu_cluster cl((int)(n * cluster));
        std::vector<std::unique_ptr<eg_emu_block>> blocks;
        for (int r = 0; r < cluster; ++r) {
            blocks.emplace_back(new eg_emu_block((int)n));
            eg_emu_block& b = *blocks.back();
            b.smem.assign(smem + 16, eg_emu_smem_fill);
            for (int w = 0; w * 32 < n; ++w) {
                b.warps.emplace_back(new eg_emu_warp(std::min(32, (int)n - 32 * w)));
                b.warps.back()->stalled = &b.warp_stalled;
            }
            cl.blocks.push_back(&b);
        }
        std::vector<std::thread> threads;
        for (int r = 0; r < cluster; ++r)
            for (int i = 0; i < n; ++i)
                threads.emplace_back([&, r, i] {
                    eg_emu_block& b = *blocks[r];
                    threadIdx = dim3(i % block.x, (i / block.x) % block.y, i / (block.x * block.y));
                    blockIdx = dim3(cx + r, by, bz);
                    eg_emu_cur_block = &b;
                    eg_emu_cur_warp = b.warps[i / 32].get();
                    eg_emu_cur_cluster = &cl;
                    eg_emu_lane = i % 32;
                    eg_emu_rank = r;
                    eg_emu_cp_pending.clear();
                    eg_emu_cp_committed = 0;
                    eg_emu_wg_async = false;
                    eg_emu_wg_pending.clear();
                    eg_emu_wg_accs.clear();
                    eg_emu_wg_committed = 0;
                    body();
                    if (!eg_emu_wg_pending.empty()) {
                        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) thread %d returned with %zu wgmma ops pending (no wgmma.wait_group)\n",
                                     blockIdx.x, blockIdx.y, blockIdx.z, i, eg_emu_wg_pending.size());
                        std::fflush(stderr);
                        std::_Exit(3);
                    }
                    // Drop out of the warp first, so lanes waiting for this one are not
                    // counted as stalled once it is no longer live.
                    eg_emu_cur_warp->drop(eg_emu_lane);
                    {
                        std::lock_guard<std::mutex> lock(b.bar_mu);
                        --b.live_threads;
                        for (int j = 0; j < 16; ++j) {
                            auto& m = b.named[j];
                            if (m.arrived > 0 && (b.live_threads < m.expected || b.waiting_named == b.live_threads)) {
                                std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived before exit)\n",
                                             blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
                                std::fflush(stderr);
                                std::_Exit(3);
                            }
                        }
                        if (b.sync_arrived > 0 && b.sync_arrived == b.live_threads) eg_emu_sync_release(&b, b.sync_arrived);
                        eg_emu_check_deadlock(&b, "thread exit");
                        eg_emu_release_delayers(&b);
                    }
                    cl.bar.arrive_and_drop();
                });
        for (auto& t : threads) t.join();
        for (int r = 0; r < cluster; ++r) {
            eg_emu_block& b = *blocks[r];
            for (auto& [bar, m] : b.mbars) {
                bool inflight = m.tx != 0;
                for (auto& [dst, seq] : m.copies) {
                    auto it = b.bulk.find(dst);
                    if (it != b.bulk.end() && it->second.seq == seq && it->second.phase >= m.phase) inflight = true;
                }
                if (inflight) {
                    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) exited with mbarrier %p phase %lld incomplete: %lld transaction bytes outstanding\n",
                                 cx + r, by, bz, (void*)bar, (long long)m.phase, (long long)m.tx);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
        }
    }
}`,
			new: `struct eg_emu_batch_pool {
    std::mutex mu;
    std::condition_variable start_cv, done_cv;
    std::vector<std::thread> threads;
    std::function<void(int)> task;
    uint64_t batch_id = 0;
    int active_count = 0;
    int remaining = 0;
    bool stop = false;

    void ensure(int total) {
        while ((int)threads.size() < total) {
            int tid = (int)threads.size();
            threads.emplace_back([this, tid] {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        start_cv.wait(lk, [&] { return stop || (batch_id > seen && tid < active_count); });
                        if (stop) return;
                        seen = batch_id;
                        fn = task;
                    }
                    fn(tid);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--remaining == 0) done_cv.notify_one();
                    }
                }
            });
        }
    }
    void run(int total, std::function<void(int)> fn) {
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure(total);
            task = std::move(fn);
            active_count = total;
            remaining = total;
            ++batch_id;
        }
        start_cv.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return remaining == 0; });
    }
    ~eg_emu_batch_pool() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        start_cv.notify_all();
        for (auto& t : threads) if (t.joinable()) t.join();
    }
};

template <typename F>
void eg_emu_run_cluster_at(dim3 block, size_t smem, int cluster, unsigned cx, unsigned by, unsigned bz, F&& body) {
    const long n = (long)block.x * block.y * block.z;
    const int nwarps = (int)((n + 31) / 32);
#if defined(__aarch64__)
    const bool use_fibers = true;
#else
    const bool use_fibers = false;
#endif
    std::memset(eg_emu_shared_start, eg_emu_smem_fill, eg_emu_shared_end - eg_emu_shared_start);
    eg_emu_cluster cl(use_fibers ? (nwarps * cluster) : (int)(n * cluster));
    std::vector<std::unique_ptr<eg_emu_block>> blocks;
    for (int r = 0; r < cluster; ++r) {
        blocks.emplace_back(new eg_emu_block((int)n));
        eg_emu_block& b = *blocks.back();
        b.smem.assign(smem + 16, eg_emu_smem_fill);
        for (int w = 0; w * 32 < n; ++w) {
            int wl = std::min(32, (int)n - 32 * w);
            b.warps.emplace_back(new eg_emu_warp(wl));
            b.warps.back()->stalled = &b.warp_stalled;
            b.warps.back()->fiber_mode = use_fibers;
            for (int l = 0; l < wl; ++l) {
                int ti = w * 32 + l;
                b.warps.back()->lane_tidx[l] = dim3(ti % block.x, (ti / block.x) % block.y, ti / (block.x * block.y));
                b.warps.back()->lane_bidx[l] = dim3(cx + r, by, bz);
            }
        }
        cl.blocks.push_back(&b);
    }
    static eg_emu_batch_pool pool;
    if (use_fibers) {
        pool.run(cluster * nwarps, [&](int flat_wid) {
            int r = flat_wid / nwarps;
            int w_idx = flat_wid % nwarps;
            eg_emu_block& b = *blocks[r];
            eg_emu_warp* w = b.warps[w_idx].get();
            const int wl = std::min(32, (int)n - 32 * w_idx);
            blockIdx = dim3(cx + r, by, bz);
            eg_emu_cur_block = &b;
            eg_emu_cur_warp = w;
            eg_emu_cur_cluster = &cl;
            eg_emu_rank = r;
            eg_emu_tls_bank.reset(wl);
            eg_emu_cp_pending.clear();
            eg_emu_cp_committed = 0;
            eg_emu_wg_async = false;
            eg_emu_wg_pending.clear();
            eg_emu_wg_accs.clear();
            eg_emu_wg_committed = 0;

            static thread_local std::vector<uint64_t> fiber_stacks(32 * 8192);
            auto lane_fn = [&]() {
                int i = w_idx * 32 + eg_emu_lane;
                body();
                if (!eg_emu_wg_pending.empty()) {
                    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) thread %d returned with %zu wgmma ops pending (no wgmma.wait_group)\n",
                                 blockIdx.x, blockIdx.y, blockIdx.z, i, eg_emu_wg_pending.size());
                    std::fflush(stderr);
                    std::_Exit(3);
                }
                w->drop(eg_emu_lane);
                std::unique_lock<std::mutex> lock(b.bar_mu);
                --b.live_threads;
                if (w->local_sync_arrived > 0 && w->runnable_mask == 0) {
                    int arr = w->local_sync_arrived;
                    w->local_sync_arrived = 0;
                    b.sync_arrived += arr;
                    b.waiting_sync += arr;
                }
                for (int j = 0; j < 16; ++j) {
                    auto& m = b.named[j];
                    if (m.arrived > 0 && (b.live_threads < m.expected || b.waiting_named == b.live_threads)) {
                        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived before exit)\n",
                                     blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
                        std::fflush(stderr);
                        std::_Exit(3);
                    }
                }
                if (b.sync_arrived > 0 && b.sync_arrived == b.live_threads) {
                    eg_emu_sync_release(&b, b.sync_arrived);
                    if (w->sync_mask != 0) {
                        w->runnable_mask |= w->sync_mask;
                        w->sync_mask = 0;
                    }
                }
                if (w->runnable_mask != 0) {
                    int next = w->next_runnable(eg_emu_lane);
                    lock.unlock();
                    w->switch_to(next);
                }
                if (w->mbar_mask != 0) {
                    int next = __builtin_ctz(w->mbar_mask);
                    w->mbar_mask &= ~(1u << next);
                    w->runnable_mask |= (1u << next);
                    lock.unlock();
                    w->switch_to(next);
                }
                if (w->sync_mask != 0) {
                    const unsigned g = b.sync_gen;
                    eg_emu_check_deadlock(&b, "thread exit");
                    eg_emu_release_delayers(&b);
                    b.sync_cv.wait(lock, [&] { return b.sync_gen != g; });
                    w->runnable_mask |= w->sync_mask;
                    w->sync_mask = 0;
                    int next = __builtin_ctz(w->runnable_mask);
                    lock.unlock();
                    w->switch_to(next);
                }
                for (int j = 0; j < 16; ++j) {
                    if (w->named_mask[j] != 0) {
                        auto& nb = b.named[j];
                        const unsigned g = nb.gen;
                        eg_emu_check_deadlock(&b, "thread exit");
                        eg_emu_release_delayers(&b);
                        nb.cv.wait(lock, [&] { return nb.gen != g; });
                        w->runnable_mask |= w->named_mask[j];
                        w->named_mask[j] = 0;
                        int next = __builtin_ctz(w->runnable_mask);
                        lock.unlock();
                        w->switch_to(next);
                    }
                }
                if (w->arrived_mask != 0) {
                    int next = __builtin_ctz(w->arrived_mask);
                    lock.unlock();
                    w->switch_to(next);
                }
                eg_emu_check_deadlock(&b, "thread exit");
                eg_emu_release_delayers(&b);
                lock.unlock();
                w->switch_to(-1);
            };
            using LaneFn = decltype(lane_fn);
            auto tramp = +[](void* arg) { (*static_cast<LaneFn*>(arg))(); };
            for (int l = 0; l < wl; ++l) {
                uint64_t sp = reinterpret_cast<uint64_t>(fiber_stacks.data() + (l + 1) * 8192) & ~15ULL;
                w->fiber_ctx[l].regs[0] = reinterpret_cast<uint64_t>(tramp);
                w->fiber_ctx[l].regs[1] = reinterpret_cast<uint64_t>(&lane_fn);
                w->fiber_ctx[l].regs[10] = 0;
                w->fiber_ctx[l].regs[11] = reinterpret_cast<uint64_t>(&eg_emu_fiber_trampoline);
                w->fiber_ctx[l].regs[12] = sp;
            }
            w->switch_to(0);
            cl.bar.arrive_and_drop();
        });
    } else {
        pool.run((int)(cluster * n), [&](int flat_tid) {
            int r = flat_tid / (int)n;
            int i = flat_tid % (int)n;
            eg_emu_block& b = *blocks[r];
            threadIdx = dim3(i % block.x, (i / block.x) % block.y, i / (block.x * block.y));
            blockIdx = dim3(cx + r, by, bz);
            eg_emu_cur_block = &b;
            eg_emu_cur_warp = b.warps[i / 32].get();
            eg_emu_cur_cluster = &cl;
            eg_emu_lane = i % 32;
            eg_emu_rank = r;
            eg_emu_cp_pending.clear();
            eg_emu_cp_committed = 0;
            eg_emu_wg_async = false;
            eg_emu_wg_pending.clear();
            eg_emu_wg_accs.clear();
            eg_emu_wg_committed = 0;
            body();
            if (!eg_emu_wg_pending.empty()) {
                std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) thread %d returned with %zu wgmma ops pending (no wgmma.wait_group)\n",
                             blockIdx.x, blockIdx.y, blockIdx.z, i, eg_emu_wg_pending.size());
                std::fflush(stderr);
                std::_Exit(3);
            }
            eg_emu_cur_warp->drop(eg_emu_lane);
            {
                std::lock_guard<std::mutex> lock(b.bar_mu);
                --b.live_threads;
                for (int j = 0; j < 16; ++j) {
                    auto& m = b.named[j];
                    if (m.arrived > 0 && (b.live_threads < m.expected || b.waiting_named == b.live_threads)) {
                        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived before exit)\n",
                                     blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
                        std::fflush(stderr);
                        std::_Exit(3);
                    }
                }
                if (b.sync_arrived > 0 && b.sync_arrived == b.live_threads) eg_emu_sync_release(&b, b.sync_arrived);
                eg_emu_check_deadlock(&b, "thread exit");
                eg_emu_release_delayers(&b);
            }
            cl.bar.arrive_and_drop();
        });
    }
    for (int r = 0; r < cluster; ++r) {
        eg_emu_block& b = *blocks[r];
        for (auto& [bar, m] : b.mbars) {
            bool inflight = m.tx != 0;
            for (auto& [dst, seq] : m.copies) {
                auto it = b.bulk.find(dst);
                if (it != b.bulk.end() && it->second.seq == seq && it->second.phase >= m.phase) inflight = true;
            }
            if (inflight) {
                std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) exited with mbarrier %p phase %lld incomplete: %lld transaction bytes outstanding\n",
                             cx + r, by, bz, (void*)bar, (long long)m.phase, (long long)m.tx);
                std::fflush(stderr);
                std::_Exit(3);
            }
        }
    }
}

template <typename F>
void eg_emu_run(dim3 grid, dim3 block, size_t smem, int cluster, F body) {
    eg_emu_last_grid = grid;
    const long n = (long)block.x * block.y * block.z;
    if (n <= 0 || n > 1024 || grid.x == 0 || grid.y == 0 || grid.z == 0 ||
        cluster < 1 || cluster > 16 || grid.x % cluster != 0) {
        eg_emu_fail(cudaErrorInvalidConfiguration);
        return;
    }
    gridDim = grid;
    blockDim = block;
    for (unsigned bz = 0; bz < grid.z; ++bz)
    for (unsigned by = 0; by < grid.y; ++by)
    for (unsigned cx = 0; cx < grid.x; cx += cluster) {
        eg_emu_run_cluster_at(block, smem, cluster, cx, by, bz, body);
    }
}`,
		},
	}
	for i, e := range edits {
		if !strings.Contains(h, e.old) {
			return "", fmt.Errorf("patchHostEmuHeader edit %d target not found", i)
		}
		h = strings.ReplaceAll(h, e.old, e.new)
	}
	return h, nil
}

func fastEmuSource(src string) string {
	const oldWarp = `EG_DEV float eg_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

EG_DEV float eg_warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}`
	const newWarp = `EG_DEV float eg_warp_sum(float v) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->val[slot][eg_emu_lane] = __float_as_uint(v);
        w->sync(0xffffffffu, eg_emu_lane);
        float b[32];
        for (int i = 0; i < 32; ++i) b[i] = __uint_as_float((uint32_t)w->val[slot][i]);
        for (int m = 16; m > 0; m >>= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = b[i] + b[i ^ m];
            for (int i = 0; i < 32; ++i) b[i] = nxt[i];
        }
        return b[eg_emu_lane];
    }
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

EG_DEV float eg_warp_max(float v) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->val[slot][eg_emu_lane] = __float_as_uint(v);
        w->sync(0xffffffffu, eg_emu_lane);
        float b[32];
        for (int i = 0; i < 32; ++i) b[i] = __uint_as_float((uint32_t)w->val[slot][i]);
        for (int m = 16; m > 0; m >>= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = fmaxf(b[i], b[i ^ m]);
            for (int i = 0; i < 32; ++i) b[i] = nxt[i];
        }
        return b[eg_emu_lane];
    }
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}`
	src = strings.Replace(src, oldWarp, newWarp, 1)

	const oldSkinnyLoop = `#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = eg_warp_sum(acc[r][m]);`
	const newSkinnyLoop = `    eg_warp_sum_many(&acc[0][0], R * M);`
	src = strings.ReplaceAll(src, oldSkinnyLoop, newSkinnyLoop)

	const oldPDLWait = `        const uint64_t g = b->delay_gen;
        ++b->delaying;
        eg_emu_release_delayers(b);
        if (!b->mbar_cv.wait_for(lock, std::chrono::milliseconds(50), [&] { return b->delay_gen != g; })) {
            if (b->delay_gen == g && b->delaying > 0) {
                --b->delaying;
                eg_emu_release_delayers(b);
            }
        }`
	const newPDLWait = `        const uint64_t g = b->delay_gen;
        ++b->delaying;
        while (b->delay_gen == g) {
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->runnable_mask != (1u << eg_emu_lane)) {
                eg_emu_cur_warp->yield_mbar(lock);
                continue;
            }
            eg_emu_release_delayers(b);
            if (b->delay_gen != g) break;
            if (!b->mbar_cv.wait_for(lock, std::chrono::milliseconds(50), [&] { return b->delay_gen != g; })) {
                if (b->delay_gen == g && b->delaying > 0) {
                    --b->delaying;
                    eg_emu_release_delayers(b);
                }
                break;
            }
        }
        if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode) {
            eg_emu_cur_warp->finish_mbar(lock);
        }`
	src = strings.Replace(src, oldPDLWait, newPDLWait, 1)

	const oldPDLRun = `        std::memset(eg_emu_shared_start, eg_emu_smem_fill, eg_emu_shared_end - eg_emu_shared_start);
        eg_emu_cluster cl(static_cast<int>(n * cluster));
        std::vector<std::unique_ptr<eg_emu_block>> blocks;
        for (int r = 0; r < cluster; ++r) {
            blocks.emplace_back(new eg_emu_block(static_cast<int>(n)));
            eg_emu_block& b = *blocks.back();
            b.smem.assign(smem + 16, eg_emu_smem_fill);
            for (int w = 0; w * 32 < n; ++w) {
                b.warps.emplace_back(new eg_emu_warp(std::min(32, static_cast<int>(n) - 32 * w)));
                b.warps.back()->stalled = &b.warp_stalled;
            }
            cl.blocks.push_back(&b);
        }
        std::vector<std::thread> threads;
        for (int r = 0; r < cluster; ++r)
            for (int i = 0; i < n; ++i)
                threads.emplace_back([&, r, i] {
                    eg_emu_block& b = *blocks[r];
                    threadIdx = dim3(i % block.x, (i / block.x) % block.y, i / (block.x * block.y));
                    blockIdx = dim3(cx + r, by, bz);
                    eg_emu_cur_block = &b;
                    eg_emu_cur_warp = b.warps[i / 32].get();
                    eg_emu_cur_cluster = &cl;
                    eg_emu_lane = i % 32;
                    eg_emu_rank = r;
                    eg_emu_pdl_tid = i;
                    eg_emu_cp_pending.clear();
                    eg_emu_cp_committed = 0;
                    eg_emu_wg_async = false;
                    eg_emu_wg_pending.clear();
                    eg_emu_wg_accs.clear();
                    eg_emu_wg_committed = 0;
                    body();
                    if (!eg_emu_wg_pending.empty()) {
                        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) thread %d returned with %zu wgmma ops pending (no wgmma.wait_group)\n",
                                     blockIdx.x, blockIdx.y, blockIdx.z, i, eg_emu_wg_pending.size());
                        std::fflush(stderr);
                        std::_Exit(3);
                    }
                    eg_emu_cur_warp->drop(eg_emu_lane);
                    {
                        std::lock_guard<std::mutex> lock(b.bar_mu);
                        --b.live_threads;
                        for (int j = 0; j < 16; ++j) {
                            auto& m = b.named[j];
                            if (m.arrived > 0 && (b.live_threads < m.expected || b.waiting_named == b.live_threads)) {
                                std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived before exit)\n",
                                             blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
                                std::fflush(stderr);
                                std::_Exit(3);
                            }
                        }
                        if (b.sync_arrived > 0 && b.sync_arrived == b.live_threads) eg_emu_sync_release(&b, b.sync_arrived);
                        eg_emu_check_deadlock(&b, "thread exit");
                        eg_emu_release_delayers(&b);
                    }
                    cl.bar.arrive_and_drop();
                });
        for (auto& t : threads) t.join();
        for (int r = 0; r < cluster; ++r) {
            eg_emu_block& b = *blocks[r];
            for (auto& [bar, m] : b.mbars) {
                bool inflight = m.tx != 0;
                for (auto& [dst, seq] : m.copies) {
                    auto it = b.bulk.find(dst);
                    if (it != b.bulk.end() && it->second.seq == seq && it->second.phase >= m.phase) inflight = true;
                }
                if (inflight) {
                    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) exited with mbarrier %p phase %lld incomplete: %lld transaction bytes outstanding\n",
                                 cx + r, by, bz, (void*)bar, (long long)m.phase, (long long)m.tx);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
        }`
	const newPDLRun = `        eg_emu_run_cluster_at(block, smem, cluster, cx, by, bz, [&] {
            eg_emu_pdl_tid = static_cast<int>((threadIdx.z * block.y + threadIdx.y) * block.x + threadIdx.x);
            body();
        });`
	src = strings.Replace(src, oldPDLRun, newPDLRun, 1)

	const oldCLCWait = `        const auto t0 = std::chrono::steady_clock::now();
        while (b->delay_gen == gen) {
            if (eg_emu_quiescent(b)) {
                ++b->delay_gen;
                b->delaying = 0;
                b->mbar_cv.notify_all();
                break;
            }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(5)) {
                --b->delaying;
                break;
            }
            b->mbar_cv.wait_for(lock, std::chrono::microseconds(200));
        }`
	const newCLCWait = `        const auto t0 = std::chrono::steady_clock::now();
        while (b->delay_gen == gen) {
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->runnable_mask != (1u << eg_emu_lane)) {
                eg_emu_cur_warp->yield_mbar(lock);
                continue;
            }
            if (eg_emu_quiescent(b)) {
                ++b->delay_gen;
                b->delaying = 0;
                b->mbar_cv.notify_all();
                break;
            }
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(5)) {
                --b->delaying;
                break;
            }
            b->mbar_cv.wait_for(lock, std::chrono::microseconds(200));
        }
        if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode) {
            eg_emu_cur_warp->finish_mbar(lock);
        }`
	src = strings.Replace(src, oldCLCWait, newCLCWait, 1)
	return src
}

func runProgram(t *testing.T, p cudahostemu.Program) (map[string][]byte, error) {
	t.Helper()
	if !strings.Contains(t.Name(), "/") {
		parallelTest(t)
	}
	emuOnce.Do(initEmuCache)
	if emuInitErr != nil {
		return nil, emuInitErr
	}

	var compileFlags []string
	syncMbar := false
	syncWGMMA := false
	for _, f := range p.Flags {
		switch f {
		case "-DEG_EMU_SYNC_MBAR", "-DEG_EMU_SYNC_MBAR=1":
			syncMbar = true
		case "-DEG_EMU_SYNC_WGMMA", "-DEG_EMU_SYNC_WGMMA=1":
			syncWGMMA = true
		default:
			compileFlags = append(compileFlags, f)
		}
	}

	usePCH := emuPCHPath != "" && len(compileFlags) == 0
	var mainCC strings.Builder
	if usePCH {
		mainCC.WriteString("__attribute__((used)) __shared__ unsigned char eg_emu_shared_anchor;\n")
		if p.Mock {
			fmt.Fprintf(&mainCC, "#include %q\n", cudahostemu.SGLangMock)
		}
	} else {
		fmt.Fprintf(&mainCC, "#include %q\n", cudahostemu.Header)
		if p.Mock {
			fmt.Fprintf(&mainCC, "#include %q\n", cudahostemu.SGLangMock)
		}
	}
	mainCC.WriteString("#line 1 \"source\"\n")
	mainCC.WriteString(fastEmuSource(p.Source))
	mainCC.WriteString("\n#line 1 \"main\"\nint main() {\n")
	for _, b := range p.Buffers {
		fmt.Fprintf(&mainCC, "    auto cudahostemu_b_%s = eg_emu_read(%q);\n", b.Name, b.Name+".bin")
		fmt.Fprintf(&mainCC, "    auto* %s = reinterpret_cast<%s*>(cudahostemu_b_%s.data());\n", b.Name, b.CType, b.Name)
	}
	fmt.Fprintf(&mainCC, "    %s;\n", p.Launch)
	for _, b := range p.Buffers {
		fmt.Fprintf(&mainCC, "    eg_emu_write(%q, %s, cudahostemu_b_%s.size() - 16);\n", b.Name+".out", b.Name, b.Name)
	}
	mainCC.WriteString("    return 0;\n}\n")
	ccText := mainCC.String()

	h := sha256.New()
	fmt.Fprintf(h, "pch=%v\nmock=%v\nflags=%q\n", usePCH, p.Mock, compileFlags)
	h.Write([]byte(ccText))
	key := hex.EncodeToString(h.Sum(nil)[:16])

	muAny, _ := emuBinMu.LoadOrStore(key, &sync.Mutex{})
	mu := muAny.(*sync.Mutex)
	mu.Lock()
	binPath := filepath.Join(emuCacheDir, "bin_"+key)
	if _, err := os.Stat(binPath); err != nil {
		ccPath := filepath.Join(emuCacheDir, "src_"+key+".cc")
		tmpBin := binPath + ".tmp"
		if err := os.WriteFile(ccPath, []byte(ccText), 0o644); err != nil {
			mu.Unlock()
			return nil, err
		}
		args := []string{"-std=c++20", "-O0", "-w", "-pthread", "-I", emuCacheDir}
		if usePCH {
			args = append(args, "-include-pch", emuPCHPath)
		}
		args = append(args, compileFlags...)
		args = append(args, ccPath, "-o", tmpBin)
		if out, err := exec.CommandContext(t.Context(), emuCXX, args...).CombinedOutput(); err != nil {
			mu.Unlock()
			return nil, fmt.Errorf("compile emulated kernel (%s): %w\n%s", emuCXX, err, out)
		}
		if err := os.Rename(tmpBin, binPath); err != nil {
			mu.Unlock()
			return nil, err
		}
	}
	mu.Unlock()

	runDir := t.TempDir()
	for _, b := range p.Buffers {
		if err := os.WriteFile(filepath.Join(runDir, b.Name+".bin"), b.Data, 0o644); err != nil {
			return nil, err
		}
	}
	var env []string
	if syncMbar || syncWGMMA {
		env = os.Environ()
		if syncMbar {
			env = append(env, "EG_EMU_SYNC_MBAR=1")
		}
		if syncWGMMA {
			env = append(env, "EG_EMU_SYNC_WGMMA=1")
		}
	}
	timeout, err := emuRunTimeout()
	if err != nil {
		return nil, err
	}
	if out, err := runEmuBinary(t.Context(), binPath, runDir, env, timeout); err != nil {
		return nil, fmt.Errorf("run emulated kernel: %w\n%s", err, out)
	}
	res := make(map[string][]byte, len(p.Buffers))
	for _, b := range p.Buffers {
		out, err := os.ReadFile(filepath.Join(runDir, b.Name+".out"))
		if err != nil {
			return nil, err
		}
		res[b.Name] = out
	}
	if vdata, err := os.ReadFile(filepath.Join(runDir, "pdl_violations.tsv")); err == nil && len(strings.TrimSpace(string(vdata))) > 0 {
		return res, fmt.Errorf("cudahostemu: PDL ordering violation: %s", strings.TrimSpace(string(vdata)))
	}
	return res, nil
}

// emuRunTimeout returns how long one run of an emulated kernel may take:
// 5 minutes, or $EG_EMU_TIMEOUT as a Go duration. A livelocked kernel, such
// as a mutant whose wait never ends, then fails its test instead of
// hanging the package until go test's own timeout.
func emuRunTimeout() (time.Duration, error) {
	s := os.Getenv("EG_EMU_TIMEOUT")
	if s == "" {
		return 5 * time.Minute, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil || d <= 0 {
		return 0, fmt.Errorf("EG_EMU_TIMEOUT=%q is not a positive duration", s)
	}
	return d, nil
}

// runEmuBinary runs bin in dir with env (nil for the test's environment)
// and returns its combined output. It kills bin after timeout, and stops
// waiting for its output a second later, should a child of bin hold it open.
func runEmuBinary(ctx context.Context, bin, dir string, env []string, timeout time.Duration) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin)
	cmd.Dir, cmd.Env = dir, env
	cmd.WaitDelay = time.Second
	out, err := cmd.CombinedOutput()
	if err != nil && errors.Is(ctx.Err(), context.DeadlineExceeded) {
		return out, fmt.Errorf("killed after %v (set EG_EMU_TIMEOUT to change): %w", timeout, err)
	}
	return out, err
}

// TestRunEmuBinaryTimeout runs a stub that hangs, through a shell that
// keeps its output open in a child, and requires runEmuBinary to kill it
// and return promptly.
func TestRunEmuBinaryTimeout(t *testing.T) {
	dir := t.TempDir()
	stub := filepath.Join(dir, "hang")
	if err := os.WriteFile(stub, []byte("#!/bin/sh\nsleep 20\necho finished\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	out, err := runEmuBinary(t.Context(), stub, dir, nil, 200*time.Millisecond)
	if err == nil || !strings.Contains(err.Error(), "killed after 200ms") {
		t.Errorf("runEmuBinary = %v, %q; want killed after 200ms", err, out)
	}
	if d := time.Since(start); d > 5*time.Second {
		t.Errorf("runEmuBinary returned after %v, want under 5s", d)
	}
	// The control: with time to finish, the stub succeeds.
	if testing.Short() {
		return
	}
	quick := filepath.Join(dir, "quick")
	if err := os.WriteFile(quick, []byte("#!/bin/sh\necho finished\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if out, err := runEmuBinary(t.Context(), quick, dir, nil, time.Minute); err != nil || string(out) != "finished\n" {
		t.Errorf("quick stub: %v, %q", err, out)
	}
}

func TestEmuRunTimeout(t *testing.T) {
	for _, tt := range []struct {
		env  string
		want time.Duration
		ok   bool
	}{
		{"", 5 * time.Minute, true},
		{"90s", 90 * time.Second, true},
		{"0s", 0, false},
		{"soon", 0, false},
	} {
		t.Setenv("EG_EMU_TIMEOUT", tt.env)
		got, err := emuRunTimeout()
		if got != tt.want || (err == nil) != tt.ok {
			t.Errorf("EG_EMU_TIMEOUT=%q: %v, %v; want %v, ok %v", tt.env, got, err, tt.want, tt.ok)
		}
	}
}

// An emuBuf is one kernel buffer for runEmu. Every buffer is read back after
// the launch; out-only buffers start zeroed with len(data) bytes.
type emuBuf struct {
	name  string
	ctype string
	data  []byte
}

// runEmu compiles Prelude+src as host C++ against cudahostemu.Header, runs
// launch (a C++ statement that may name the buffers), and returns every
// buffer's final contents.
func runEmu(t *testing.T, src, launch string, bufs ...emuBuf) map[string][]byte {
	t.Helper()
	return runEmuWithFlags(t, nil, src, launch, bufs...)
}

func runEmuWithFlags(t *testing.T, flags []string, src, launch string, bufs ...emuBuf) map[string][]byte {
	t.Helper()
	res, err := runEmuErrWithFlags(t, flags, src, launch, bufs...)
	if err != nil {
		t.Fatalf("emulated kernel: %v\n--- source ---\n%s", err, numbered(Prelude+src))
	}
	return res
}

// runEmuErr is runEmu returning the compile or run error, for tests that
// expect the emulation to fail.
func runEmuErr(t *testing.T, src, launch string, bufs ...emuBuf) (map[string][]byte, error) {
	t.Helper()
	return runEmuErrWithFlags(t, nil, src, launch, bufs...)
}

func runEmuErrWithFlags(t *testing.T, flags []string, src, launch string, bufs ...emuBuf) (map[string][]byte, error) {
	t.Helper()
	cbufs := make([]cudahostemu.Buffer, len(bufs))
	for i, b := range bufs {
		cbufs[i] = cudahostemu.Buffer{Name: b.name, CType: b.ctype, Data: b.data}
	}
	if len(flags) == 0 {
		flags = strings.Fields(os.Getenv("EG_EMU_FLAGS"))
	}
	res, err := runProgram(t, cudahostemu.Program{
		Source:  Prelude + src,
		Launch:  launch,
		Buffers: cbufs,
		Flags:   flags,
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip("no host C++ compiler; emulated kernel not run")
	}
	return res, err
}

func numbered(s string) string {
	var b strings.Builder
	for i, line := range strings.Split(s, "\n") {
		fmt.Fprintf(&b, "%4d %s\n", i+1, line)
	}
	return b.String()
}

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(f))
	}
	return b
}

func bytesF32(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func u16Bytes(v []uint16) []byte {
	b := make([]byte, 2*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint16(b[2*i:], x)
	}
	return b
}

func bytesU16(b []byte) []uint16 {
	v := make([]uint16, len(b)/2)
	for i := range v {
		v[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return v
}

func i32Bytes(v []int32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(x))
	}
	return b
}

func i64Bytes(v []int64) []byte {
	b := make([]byte, 8*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint64(b[8*i:], uint64(x))
	}
	return b
}

// TestPreludeConversions checks the device conversions against the Go codecs
// for every E4M3 and E2M1 code and a spread of BF16 inputs.
func TestPreludeConversions(t *testing.T) {
	const kernel = `
__global__ void conv(const float* in, uint16_t* bf, uint8_t* e4, float* e4dec, uint16_t* e2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        bf[i] = eg_f32_to_bf16(in[i]);
        uint16_t pair = eg_f32x2_to_e4m3x2(in[i], -in[i]);
        e4[2 * i] = pair & 0xff;
        e4[2 * i + 1] = pair >> 8;
    }
    if (i < 256) e4dec[i] = eg_e4m3_to_f32(i);
    if (i < 64) {
        // codes 4i .. 4i+3 (mod 16) in one 16-bit word
        uint32_t q = 0;
        for (int k = 0; k < 4; ++k) q |= ((4 * i + k) & 15u) << (4 * k);
        uint32_t out[2];
        eg_e2m1x4_to_bf16x4(q, out);
        e2[4 * i] = out[0] & 0xffff; e2[4 * i + 1] = out[0] >> 16;
        e2[4 * i + 2] = out[1] & 0xffff; e2[4 * i + 3] = out[1] >> 16;
    }
}
`
	var in []float32
	for b := 0; b < 0x7f; b++ {
		v := FromE4M3Bits(uint8(b))
		in = append(in, v, math.Nextafter32(v, 1000), v*1.0625)
	}
	in = append(in, 1e6, 1+1.0/256, 1+3.0/256, -0.3333, 3e-39)
	n := len(in)
	res := runEmu(t, kernel, fmt.Sprintf("eg_emu_launch(dim3((%d+127)/128), dim3(128), 0, conv, in, bf, e4, e4dec, e2, %d)", n, n),
		emuBuf{"in", "float", f32Bytes(in)},
		emuBuf{"bf", "uint16_t", poison(2 * n)},
		emuBuf{"e4", "uint8_t", poison(2 * n)},
		emuBuf{"e4dec", "float", poison(4 * 256)},
		emuBuf{"e2", "uint16_t", poison(2 * 256)},
	)
	bf := bytesU16(res["bf"])
	for i, f := range in {
		if want := BF16Bits(f); bf[i] != want {
			t.Errorf("bf16(%g) = %#x, want %#x", f, bf[i], want)
		}
		if got, want := res["e4"][2*i], E4M3Bits(f); got != want {
			t.Errorf("e4m3(%g) = %#x, want %#x", f, got, want)
		}
		if got, want := res["e4"][2*i+1], E4M3Bits(-f); got != want {
			t.Errorf("e4m3(%g) = %#x, want %#x", -f, got, want)
		}
	}
	for i, got := range bytesF32(res["e4dec"]) {
		want := FromE4M3Bits(uint8(i))
		if got != want && !(math.IsNaN(float64(got)) && math.IsNaN(float64(want))) {
			t.Errorf("decode e4m3 %#x = %g, want %g", i, got, want)
		}
	}
	for i, got := range bytesU16(res["e2"]) {
		if want := FromE2M1(uint8(i % 16)); FromBF16Bits(got) != want {
			t.Errorf("decode e2m1 %d = %g, want %g", i%16, FromBF16Bits(got), want)
		}
	}
}

// TestPreludeMMA multiplies one 16x16 by 16x8 BF16 tile through ldmatrix and
// mma.sync and compares with a direct product.
func TestPreludeMMA(t *testing.T) {
	const kernel = `
__global__ void mma(const uint16_t* a, const uint16_t* bt, float* d) {
    alignas(16) __shared__ uint16_t sa[16 * 16];
    alignas(16) __shared__ uint16_t sb[8 * 16];
    int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) sa[i] = a[i];
    for (int i = lane; i < 128; i += 32) sb[i] = bt[i];
    __syncthreads();
    uint32_t fa[4], fb[4];
    // A row-major 16x16: matrices (rows 0-7, k 0-7), (rows 8-15, k 0-7), (rows 0-7, k 8-15), (rows 8-15, k 8-15).
    eg_ldmatrix_x4(fa, &sa[(lane % 16) * 16 + (lane / 16) * 8]);
    // B stored as [n][k] (k contiguous): matrices (n 0-7, k 0-7), (n 0-7, k 8-15).
    eg_ldmatrix_x4(fb, &sb[(lane % 8) * 16 + ((lane / 8) % 2) * 8]);
    float c[4] = {0, 0, 0, 0}, out[4];
    eg_mma_bf16(out, fa, fb, c);
    int g = lane / 4, t = lane % 4;
    d[g * 8 + 2 * t] = out[0];
    d[g * 8 + 2 * t + 1] = out[1];
    d[(g + 8) * 8 + 2 * t] = out[2];
    d[(g + 8) * 8 + 2 * t + 1] = out[3];
}
`
	a := make([]uint16, 256)
	bt := make([]uint16, 128)
	for i := range a {
		a[i] = BF16Bits(float32(i%7) - 3)
	}
	for i := range bt {
		bt[i] = BF16Bits(float32(i%5)*0.5 - 1)
	}
	res := runEmu(t, kernel, "eg_emu_launch(dim3(1), dim3(32), 0, mma, a, bt, d)",
		emuBuf{"a", "uint16_t", u16Bytes(a)},
		emuBuf{"bt", "uint16_t", u16Bytes(bt)},
		emuBuf{"d", "float", poison(4 * 128)},
	)
	d := bytesF32(res["d"])
	for m := 0; m < 16; m++ {
		for n := 0; n < 8; n++ {
			var want float32
			for k := 0; k < 16; k++ {
				want += FromBF16Bits(a[m*16+k]) * FromBF16Bits(bt[n*16+k])
			}
			if d[m*8+n] != want {
				t.Fatalf("d[%d][%d] = %g, want %g", m, n, d[m*8+n], want)
			}
		}
	}
}

// TestPreludeMMAE4M3 multiplies one 16x32 by 32x8 E4M3 tile through
// ldmatrix (on the b16 view of the bytes) and eg_mma_e4m3, as
// PagedAttention's QKFP8 path addresses them.
func TestPreludeMMAE4M3(t *testing.T) {
	const kernel = `
__global__ void mma8(const uint8_t* a, const uint8_t* bt, float* d) {
    alignas(16) __shared__ uint16_t sa[16 * 16];
    alignas(16) __shared__ uint16_t sb[8 * 16];
    int lane = threadIdx.x;
    for (int i = lane; i < 256; i += 32) sa[i] = a[2 * i] | (uint16_t)(a[2 * i + 1] << 8);
    for (int i = lane; i < 128; i += 32) sb[i] = bt[2 * i] | (uint16_t)(bt[2 * i + 1] << 8);
    __syncthreads();
    uint32_t fa[4], fb[4];
    eg_ldmatrix_x4(fa, &sa[(lane % 16) * 16 + (lane / 16) * 8]);
    // B stored as [n][k] bytes: matrices (n 0-7, k 0-15), (n 0-7, k 16-31).
    eg_ldmatrix_x4(fb, &sb[(lane % 8) * 16 + ((lane / 8) % 2) * 8]);
    float c[4] = {0, 0, 0, 0}, out[4];
    eg_mma_e4m3(out, fa, fb, c);
    int g = lane / 4, t = lane % 4;
    d[g * 8 + 2 * t] = out[0];
    d[g * 8 + 2 * t + 1] = out[1];
    d[(g + 8) * 8 + 2 * t] = out[2];
    d[(g + 8) * 8 + 2 * t + 1] = out[3];
}
`
	a := make([]uint8, 16*32)
	bt := make([]uint8, 8*32)
	for i := range a {
		a[i] = E4M3Bits(float32(i%7) - 3.5)
	}
	for i := range bt {
		bt[i] = E4M3Bits(float32(i%11)*0.25 - 1)
	}
	res := runEmu(t, kernel, "eg_emu_launch(dim3(1), dim3(32), 0, mma8, a, bt, d)",
		emuBuf{"a", "uint8_t", a},
		emuBuf{"bt", "uint8_t", bt},
		emuBuf{"d", "float", poison(4 * 128)},
	)
	d := bytesF32(res["d"])
	for m := 0; m < 16; m++ {
		for n := 0; n < 8; n++ {
			var want float64
			for k := 0; k < 32; k++ {
				want += float64(FromE4M3Bits(a[m*32+k])) * float64(FromE4M3Bits(bt[n*32+k]))
			}
			if float64(d[m*8+n]) != want {
				t.Fatalf("d[%d][%d] = %g, want %g", m, n, d[m*8+n], want)
			}
		}
	}
}

// poison returns n bytes of 0xff (NaN in every float format the kernels
// use), standing in for a fresh device allocation a kernel must overwrite.
func poison(n int) []byte { return bytes.Repeat([]byte{0xff}, n) }

// f16Bits rounds f to IEEE binary16 bits, nearest even.
func f16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	s, a := uint16(u>>16)&0x8000, u&0x7fffffff
	switch {
	case a > 0x7f800000:
		return s | 0x7e00
	case a >= 0x477ff000:
		return s | 0x7c00
	case a < 0x38800000:
		return s | uint16(math.RoundToEven(float64(math.Float32frombits(a))*(1<<24)))
	}
	r := ((a>>23)-112)<<10 | (a>>13)&0x3ff
	if rem := a & 0x1fff; rem > 0x1000 || rem == 0x1000 && r&1 == 1 {
		r++
	}
	return s | uint16(r)
}

// TestPreludeF16 widens every E4M3 pair to F16 and rounds FP32 values,
// halfway cases and subnormals included, to F16.
func TestPreludeF16(t *testing.T) {
	const kernel = `
__global__ void f16(const float* x, uint32_t* wide, uint32_t* packed) {
    for (int i = threadIdx.x; i < 256; i += 32) wide[i] = eg_e4m3x2_to_f16x2(i | (255 - i) << 8);
    for (int i = threadIdx.x; i < 64; i += 32) packed[i] = eg_pack_f16x2(x[2 * i], x[2 * i + 1]);
}
`
	x := []float32{0, 1, -1, 65504, 65519, 65520, 1e-8, 3e-5, 6.1e-5, -2.9802322e-08, 2.9802326e-08}
	for _, b := range []uint32{0x3f800000, 0x3f801000, 0x3f802000, 0x3f803000, 0x3f800fff, 0x38800000, 0x387fe000} {
		x = append(x, math.Float32frombits(b))
	}
	r := rand.New(rand.NewPCG(1, 1))
	for len(x) < 128 {
		x = append(x, float32(r.NormFloat64()*math.Pow(2, float64(r.IntN(40)-20))))
	}
	res := runEmu(t, kernel, "eg_emu_launch(dim3(1), dim3(32), 0, f16, x, wide, packed)",
		emuBuf{"x", "float", f32Bytes(x)},
		emuBuf{"wide", "uint32_t", poison(4 * 256)},
		emuBuf{"packed", "uint32_t", poison(4 * 64)})
	wide, packed := i32s(res["wide"]), i32s(res["packed"])
	for i := range 256 {
		lo, hi := FromE4M3Bits(uint8(i)), FromE4M3Bits(uint8(255-i))
		want := uint32(f16Bits(lo)) | uint32(f16Bits(hi))<<16
		if i == 0x7f || i == 0xff || 255-i == 0x7f || 255-i == 0xff {
			continue // NaN payloads are not specified
		}
		if uint32(wide[i]) != want {
			t.Fatalf("e4m3x2 %#04x -> %#08x, want %#08x", i|(255-i)<<8, uint32(wide[i]), want)
		}
	}
	for i := range 64 {
		want := uint32(f16Bits(x[2*i])) | uint32(f16Bits(x[2*i+1]))<<16
		if uint32(packed[i]) != want {
			t.Fatalf("pack_f16x2(%g, %g) = %#08x, want %#08x", x[2*i], x[2*i+1], uint32(packed[i]), want)
		}
	}
}

// TestPreludeMMAF16 multiplies one 16x16 by 16x8 F16 tile with eg_mma_f16.
func TestPreludeMMAF16(t *testing.T) {
	const kernel = `
__global__ void mma16(const float* a, const float* bt, float* d) {
    const int lane = threadIdx.x, g = lane / 4, c = lane % 4;
    auto A = [&](int r, int k) { return a[r * 16 + k]; };
    auto B = [&](int k, int n) { return bt[n * 16 + k]; };
    const uint32_t fa[4] = {eg_pack_f16x2(A(g, 2 * c), A(g, 2 * c + 1)), eg_pack_f16x2(A(g + 8, 2 * c), A(g + 8, 2 * c + 1)),
                            eg_pack_f16x2(A(g, 2 * c + 8), A(g, 2 * c + 9)), eg_pack_f16x2(A(g + 8, 2 * c + 8), A(g + 8, 2 * c + 9))};
    const uint32_t fb[2] = {eg_pack_f16x2(B(2 * c, g), B(2 * c + 1, g)), eg_pack_f16x2(B(2 * c + 8, g), B(2 * c + 9, g))};
    float z[4] = {0, 0, 0, 0}, out[4];
    eg_mma_f16(out, fa, fb, z);
    d[g * 8 + 2 * c] = out[0];
    d[g * 8 + 2 * c + 1] = out[1];
    d[(g + 8) * 8 + 2 * c] = out[2];
    d[(g + 8) * 8 + 2 * c + 1] = out[3];
}
`
	a := make([]float32, 16*16)
	bt := make([]float32, 8*16)
	for i := range a {
		a[i] = float32(i%9)*0.375 - 1.5
	}
	for i := range bt {
		bt[i] = float32(i%13)*0.0625 - 0.25
	}
	res := runEmu(t, kernel, "eg_emu_launch(dim3(1), dim3(32), 0, mma16, a, bt, d)",
		emuBuf{"a", "float", f32Bytes(a)},
		emuBuf{"bt", "float", f32Bytes(bt)},
		emuBuf{"d", "float", poison(4 * 128)})
	d := bytesF32(res["d"])
	for m := range 16 {
		for n := range 8 {
			var want float64
			for k := range 16 {
				want += float64(a[m*16+k]) * float64(bt[n*16+k])
			}
			if float64(d[m*8+n]) != want {
				t.Fatalf("d[%d][%d] = %g, want %g", m, n, d[m*8+n], want)
			}
		}
	}
}

// TestF16Bits pins f16Bits, the oracle of TestPreludeF16, to known encodings.
func TestF16Bits(t *testing.T) {
	tests := []struct {
		in   uint32 // float32 bits
		want uint16
	}{
		{0x3f800000, 0x3c00}, // 1
		{0x3f801000, 0x3c00}, // 1 + 2^-11, halfway, to even
		{0x3f803000, 0x3c02}, // 1 + 3·2^-11, halfway, to even
		{0x477fe000, 0x7bff}, // 65504
		{0x477ff000, 0x7c00}, // 65520 rounds to infinity
		{0x33800000, 0x0001}, // 2^-24
		{0x33000000, 0x0000}, // 2^-25, halfway, to even
		{0x38800000, 0x0400}, // 2^-14
		{0xc0000000, 0xc000}, // -2
	}
	for _, tt := range tests {
		if got := f16Bits(math.Float32frombits(tt.in)); got != tt.want {
			t.Errorf("f16Bits(%#x) = %#04x, want %#04x", tt.in, got, tt.want)
		}
	}
}

// TestEmuPoisonsSharedMemory checks that each block starts with static and
// dynamic shared memory holding 0xff bytes, whatever an earlier block wrote.
func TestEmuPoisonsSharedMemory(t *testing.T) {
	const kernel = `
__global__ void stale(uint32_t* out) {
    __shared__ uint32_t s[4];
    EG_DYNAMIC_SMEM(uint32_t, d);
    if (threadIdx.x == 0) {
        out[blockIdx.x * 2] = s[blockIdx.x];
        out[blockIdx.x * 2 + 1] = d[blockIdx.x];
        s[blockIdx.x + 1] = 7;
        d[blockIdx.x + 1] = 7;
    }
}
`
	res := runEmu(t, kernel, "eg_emu_launch(dim3(3), dim3(32), 64, stale, out)",
		emuBuf{"out", "uint32_t", poison(4 * 6)})
	for i, v := range i32s(res["out"]) {
		if uint32(v) != 0xffffffff {
			t.Errorf("out[%d] = %#x, want 0xffffffff", i, uint32(v))
		}
	}
}
