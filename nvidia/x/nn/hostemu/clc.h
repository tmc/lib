// clc.h: Blackwell sm_100a clusterlaunchcontrol (PTX ISA 8.6+) dynamic
// work-stealing emulation and async mbarrier hazard detector for cudahostemu.
//
// Included after cudahostemu.h when RunWithCLC compiles kernel source.
#pragma once

#ifndef EG_EMU
#define EG_EMU 1
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

struct eg_emu_clc_mbar_state {
    uint4* dst = nullptr;
    uint4 response = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    uint64_t issue_seq = 0;
    uint64_t wait_seq = 0;
    int last_wait_parity = -1;
};

// One scheduler state per host-emulated launch. A reserved unit has
// started, a canceled unit belongs to the requesting resident cluster.
enum class eg_emu_clc_unit { pending, reserved, canceled };
inline std::vector<eg_emu_clc_unit> eg_emu_clc_units;
inline std::vector<unsigned> eg_emu_clc_tiles;
inline unsigned eg_emu_clc_cluster_size;
inline size_t eg_emu_clc_pending;
inline std::atomic<int> eg_emu_clc_errors{0};

inline std::mutex eg_emu_clc_mu;
inline std::vector<std::string> eg_emu_clc_error_msgs;
inline std::map<uint64_t*, eg_emu_clc_mbar_state> eg_emu_clc_mbars;
struct eg_emu_clc_peer { uint4* dst; uint64_t* bar; };
inline std::vector<eg_emu_clc_peer> eg_emu_clc_peers;

// eg_emu_clc_error_count returns the number of clusterlaunchcontrol hazard
// violations observed since eg_emu_clc_init.
inline int eg_emu_clc_error_count() {
    return eg_emu_clc_errors.load(std::memory_order_acquire);
}

inline void eg_emu_clc_record_error(const char* op, const char* detail) {
    eg_emu_clc_errors.fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "cudahostemu: clc hazard in block (%u,%u,%u) thread %u: %s: %s",
                  blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, op, detail);
    eg_emu_clc_error_msgs.emplace_back(buf);
}

// eg_emu_clc_check exits with a non-zero status and descriptive diagnostic if
// any clusterlaunchcontrol hazard was recorded during the kernel launch.
inline void eg_emu_clc_check() {
    const int n = eg_emu_clc_error_count();
    if (n <= 0) return;
    std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
    for (const auto& msg : eg_emu_clc_error_msgs) {
        std::fprintf(stderr, "%s\n", msg.c_str());
    }
    std::fprintf(stderr, "cudahostemu: %d clusterlaunchcontrol mbarrier hazard(s) detected\n", n);
    std::fflush(stderr);
    std::_Exit(4);
}

// Kernels under coverage checking report each completed tile from its writer.
inline void eg_emu_clc_record_tile(int tile) {
    {
        std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
        if (tile >= 0 && static_cast<size_t>(tile) < eg_emu_clc_tiles.size()) {
            ++eg_emu_clc_tiles[tile];
            return;
        }
    }
    eg_emu_clc_record_error("eg_emu_clc_record_tile", "tile outside logical grid");
}

template <typename K, typename... Args>
void eg_emu_clc_launch(dim3 grid, dim3 block, size_t smem, unsigned active,
                      unsigned total, unsigned cluster, bool check_coverage,
                      K kernel, Args... args) {
    eg_emu_last_grid = grid;
    gridDim = grid;
    blockDim = block;
    eg_emu_clc_cluster_size = cluster;
    eg_emu_clc_units.assign(gridDim.x / cluster, eg_emu_clc_unit::pending);
    eg_emu_clc_pending = active / cluster;
    std::fill_n(eg_emu_clc_units.begin(), eg_emu_clc_pending, eg_emu_clc_unit::reserved);
    eg_emu_clc_tiles.assign(total, 0);
    eg_emu_clc_errors.store(0);
    eg_emu_clc_error_msgs.clear();

    for (size_t unit = 0; unit < eg_emu_clc_units.size(); ++unit) {
        if (eg_emu_clc_units[unit] == eg_emu_clc_unit::canceled) continue;
        eg_emu_clc_units[unit] = eg_emu_clc_unit::reserved;
        eg_emu_clc_mbars.clear();
        eg_emu_clc_peers.assign(cluster, {});
        std::vector<dim3> ids;
        for (unsigned rank = 0; rank < cluster; ++rank) {
            ids.emplace_back(unsigned(unit * cluster + rank), 0, 0);
        }
        auto body = [&] { kernel(args...); };
        eg_emu_run_group(ids, block, smem, false, -1, body);
    }
    if (check_coverage) {
        for (unsigned tile = 0; tile < total; ++tile) {
            if (eg_emu_clc_tiles[tile] == 1) continue;
            const auto detail = std::string(eg_emu_clc_tiles[tile] == 0 ? "missing tile " : "duplicate tile ") +
                std::to_string(tile) + " (writes=" + std::to_string(eg_emu_clc_tiles[tile]) + ")";
            eg_emu_clc_record_error("eg_emu_clc_coverage", detail.c_str());
            break;
        }
    }
    eg_emu_clc_check();
}

inline uint4 eg_emu_clc_take_locked() {
    while (eg_emu_clc_pending < eg_emu_clc_units.size()) {
        const auto unit = eg_emu_clc_pending++;
        if (eg_emu_clc_units[unit] == eg_emu_clc_unit::pending) {
            eg_emu_clc_units[unit] = eg_emu_clc_unit::canceled;
            return make_uint4(unsigned(unit * eg_emu_clc_cluster_size), 0u, 0u, 1u);
        }
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

inline bool eg_emu_clc_issue_locked(eg_emu_clc_peer peer, uint4 response) {
    auto& st = eg_emu_clc_mbars[peer.bar];
    if (st.issue_seq != st.wait_seq) return false;
    *peer.dst = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
    st.dst = peer.dst;
    st.response = response;
    ++st.issue_seq;
    return true;
}

// Register local storage in each CTA, then synchronize the cluster before
// rank zero issues. Each peer waits on its own barrier and phase.
inline void eg_emu_clc_register_peer(uint4* dst, uint64_t* bar) {
    if (!dst || !bar || !eg_emu_in_cluster()) {
        eg_emu_clc_record_error("eg_emu_clc_register_peer", "invalid peer registration");
        return;
    }
    std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
    eg_emu_clc_peers[eg_emu_rank] = {dst, bar};
}

inline void eg_emu_clc_try_cancel_multicast() {
    bool ok = eg_emu_in_cluster() && eg_emu_rank == 0;
    if (ok) {
        std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
        for (size_t i = 0; i < eg_emu_clc_peers.size(); ++i) {
            const auto peer = eg_emu_clc_peers[i];
            if (!peer.bar || !peer.dst) { ok = false; break; }
            const auto& st = eg_emu_clc_mbars[peer.bar];
            if (st.issue_seq != st.wait_seq) { ok = false; break; }
            for (size_t j = 0; j < i; ++j) {
                if (peer.bar == eg_emu_clc_peers[j].bar || peer.dst == eg_emu_clc_peers[j].dst) ok = false;
            }
        }
        if (ok) {
            const uint4 response = eg_emu_clc_take_locked();
            for (const auto peer : eg_emu_clc_peers) eg_emu_clc_issue_locked(peer, response);
        }
    }
    if (!ok) eg_emu_clc_record_error("eg_emu_clc_try_cancel_multicast", "invalid peer or unconsumed response");
}

// eg_emu_clc_try_cancel_async emulates
// clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128.
// It atomically steals the next uncancelled tile ID from the gigathread work
// queue, immediately poisons *response_smem with 0xffffffff, and defers
// materializing the 16-byte response until *mbar is awaited.
inline void eg_emu_clc_try_cancel_async(uint4* response_smem, uint64_t* mbar) {
    if (!response_smem || !mbar) {
        eg_emu_clc_record_error("eg_emu_clc_try_cancel_async", "null response_smem or mbar pointer");
        return;
    }
    bool issued;
    {
        std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
        auto& st = eg_emu_clc_mbars[mbar];
        issued = st.issue_seq == st.wait_seq &&
            eg_emu_clc_issue_locked({response_smem, mbar}, eg_emu_clc_take_locked());
    }
    if (!issued) {
        eg_emu_clc_record_error("eg_emu_clc_try_cancel_async", "unconsumed response");
        return;
    }

    if (eg_emu_cur_block) {
        std::lock_guard<std::mutex> lock(eg_emu_cur_block->bar_mu);
        auto it = eg_emu_cur_block->mbars.find(mbar);
        if (it != eg_emu_cur_block->mbars.end()) {
            it->second.tx = 0;
            it->second.pending = 0;
            eg_emu_mbar_advance(eg_emu_cur_block, it->second);
        }
    }
}

// eg_emu_clc_wait awaits the mbarrier associated with an asynchronous
// clusterlaunchcontrol.try_cancel request and materializes the 16-byte
// response into *response_smem.
inline void eg_emu_clc_wait(uint64_t* mbar, int phase = 0) {
    if (!mbar) {
        eg_emu_clc_record_error("eg_emu_clc_wait", "null mbar pointer");
        return;
    }
    // 0: no request to await yet; 1: a new response; 2: phase already observed.
    auto state = [mbar, phase] {
        std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
        auto it = eg_emu_clc_mbars.find(mbar);
        if (it == eg_emu_clc_mbars.end()) return 0;
        const eg_emu_clc_mbar_state& st = it->second;
        if (st.issue_seq > st.wait_seq) {
            return unsigned(phase & 1) == ((st.issue_seq - 1) & 1) ? 1 : 3;
        }
        if (st.issue_seq > 0 && st.last_wait_parity == (phase & 1)) return 2;
        return 0;
    };
    if (!eg_emu_spin_until([state] { return state() != 0; })) {
        eg_emu_clc_record_error("eg_emu_clc_wait", "no eg_emu_clc_try_cancel_async can complete the wait");
        return;
    }
    const int ready = state();
    if (ready == 2) return;
    if (ready == 3) {
        eg_emu_clc_record_error("eg_emu_clc_wait", "wrong mbarrier phase");
        return;
    }

    // Adversarial delay: wait until all other live threads in the block are
    // blocked (or up to a short bound) so any unsynchronized reader observes
    // the 0xffffffff poison before the response lands.
    if (eg_emu_cur_block) {
        eg_emu_block* b = eg_emu_cur_block;
        std::unique_lock<std::mutex> lock(b->bar_mu);
        const uint64_t gen = b->delay_gen;
        ++b->delaying;
        const auto t0 = std::chrono::steady_clock::now();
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
        }
    }

    {
        std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
        auto it = eg_emu_clc_mbars.find(mbar);
        if (it != eg_emu_clc_mbars.end()) {
            eg_emu_clc_mbar_state& st = it->second;
            if (st.issue_seq > st.wait_seq && st.dst != nullptr) {
                *st.dst = st.response;
                st.wait_seq = st.issue_seq;
                st.last_wait_parity = phase & 1;
            }
        }
    }
}

// eg_emu_clc_query_is_canceled emulates
// clusterlaunchcontrol.query_cancel.is_canceled.pred.b128.
// Reading a poisoned (0xffffffff) response before awaiting mbar increments
// eg_emu_clc_error_count() and returns false.
inline bool eg_emu_clc_query_is_canceled(uint4 resp) {
    if (resp.w == 0xffffffffu || resp.x == 0xffffffffu) {
        eg_emu_clc_record_error(
            "eg_emu_clc_query_is_canceled",
            "read poisoned response_smem (0xffffffff) before awaiting mbarrier");
        return false;
    }
    return resp.w != 0u;
}

inline bool eg_emu_clc_query_is_canceled(const uint4* resp) {
    if (!resp) {
        eg_emu_clc_record_error("eg_emu_clc_query_is_canceled", "null response_smem pointer");
        return false;
    }
    return eg_emu_clc_query_is_canceled(*resp);
}

// eg_emu_clc_query_first_ctaid_x emulates
// clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128.
// Reading a poisoned (0xffffffff) response before awaiting mbar increments
// eg_emu_clc_error_count() and returns 0xffffffffu.
inline uint32_t eg_emu_clc_query_first_ctaid_x(uint4 resp) {
    if (resp.x == 0xffffffffu || resp.w == 0xffffffffu) {
        eg_emu_clc_record_error(
            "eg_emu_clc_query_first_ctaid_x",
            "read poisoned response_smem (0xffffffff) before awaiting mbarrier");
        return 0xffffffffu;
    }
    return resp.x;
}

inline uint32_t eg_emu_clc_query_first_ctaid_x(const uint4* resp) {
    if (!resp) {
        eg_emu_clc_record_error("eg_emu_clc_query_first_ctaid_x", "null response_smem pointer");
        return 0xffffffffu;
    }
    return eg_emu_clc_query_first_ctaid_x(*resp);
}

inline uint32_t eg_emu_clc_query_first_ctaid_y(uint4 resp) {
    if (resp.y == 0xffffffffu || resp.w == 0xffffffffu) {
        eg_emu_clc_record_error(
            "eg_emu_clc_query_first_ctaid_y",
            "read poisoned response_smem (0xffffffff) before awaiting mbarrier");
        return 0xffffffffu;
    }
    return resp.y;
}

inline uint32_t eg_emu_clc_query_first_ctaid_z(uint4 resp) {
    if (resp.z == 0xffffffffu || resp.w == 0xffffffffu) {
        eg_emu_clc_record_error(
            "eg_emu_clc_query_first_ctaid_z",
            "read poisoned response_smem (0xffffffff) before awaiting mbarrier");
        return 0xffffffffu;
    }
    return resp.z;
}

// --- MBarrier wrappers for CLC integration ---------------------------------

// eg_emu_clc_mbar_arrive_expect_tx returns 0, which no state wait accepts,
// for an arrival it leaves to the CLC response.
inline uint64_t eg_emu_clc_mbar_arrive_expect_tx(uint64_t* bar, uint32_t tx) {
    bool is_clc = false;
    {
        std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
        is_clc = (eg_emu_clc_mbars.find(bar) != eg_emu_clc_mbars.end());
    }
    if (is_clc) {
        return 0;
    }
    if (eg_emu_cur_block) {
        std::lock_guard<std::mutex> lock(eg_emu_cur_block->bar_mu);
        auto it = eg_emu_cur_block->mbars.find(bar);
        if (it != eg_emu_cur_block->mbars.end() && it->second.copies.empty() && tx == 16) {
            return 0;
        }
    }
    return eg_emu_mbar_arrive_expect_tx(bar, tx);
}

inline void eg_emu_clc_mbar_wait(uint64_t* bar, int phase_parity) {
    bool is_clc = false;
    {
        std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
        is_clc = (eg_emu_clc_mbars.find(bar) != eg_emu_clc_mbars.end());
    }
    if (!is_clc && eg_emu_cur_block) {
        std::lock_guard<std::mutex> lock(eg_emu_cur_block->bar_mu);
        auto it = eg_emu_cur_block->mbars.find(bar);
        if (it == eg_emu_cur_block->mbars.end() || (it->second.copies.empty() && it->second.tx == 0)) {
            is_clc = true;
        }
    }
    if (is_clc) {
        eg_emu_clc_wait(bar, phase_parity);
        return;
    }
    eg_emu_mbar_wait(bar, phase_parity);
}

inline bool eg_emu_clc_mbar_test_wait(uint64_t* bar, int phase_parity) {
    bool is_clc = false;
    {
        std::lock_guard<std::mutex> lock(eg_emu_clc_mu);
        is_clc = (eg_emu_clc_mbars.find(bar) != eg_emu_clc_mbars.end());
    }
    if (is_clc) {
        eg_emu_clc_wait(bar, phase_parity);
        return true;
    }
    return eg_emu_mbar_test_wait(bar, phase_parity);
}

#define eg_emu_mbar_arrive_expect_tx eg_emu_clc_mbar_arrive_expect_tx
#define eg_emu_mbar_wait eg_emu_clc_mbar_wait
#define eg_emu_mbar_test_wait eg_emu_clc_mbar_test_wait
