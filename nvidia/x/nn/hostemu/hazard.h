// hazard.h: deterministic host-CPU concurrency, barrier, DSMEM, and WGMMA
// hazard sanitizer for cudahostemu.
//
// Included after cudahostemu.h when CheckHazards compiles kernel source with
// EG_EMU_HAZARD_CHECK enabled.
#pragma once

#ifndef EG_EMU_HAZARD_CHECK
#define EG_EMU_HAZARD_CHECK 1
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

struct eg_emu_hazard_record {
    std::string kind;
    int cta;
    int thread;
    int peer_tid;
    int offset;
    std::string detail;
    std::string tags; // for a race: its conflict, and "copy" if a copy's write is one access
};

inline std::mutex eg_emu_hazard_mu;
inline std::vector<eg_emu_hazard_record> eg_emu_hazard_list;

inline void eg_emu_record_hazard(const char* kind, int cta, int thread, int peer_tid, int offset, const std::string& detail,
                                 const std::string& tags = "") {
    std::lock_guard<std::mutex> lock(eg_emu_hazard_mu);
    for (const auto& h : eg_emu_hazard_list) {
        if (h.kind == kind && h.cta == cta && h.thread == thread && h.peer_tid == peer_tid && h.offset == offset) {
            return;
        }
        // Deduplicate warpgroup-level WGMMA divergence and barrier-level count mismatches per CTA/offset.
        if (h.kind == kind && h.cta == cta && h.offset == offset &&
            (std::strcmp(kind, "wgmma_warpgroup_divergence") == 0 ||
             std::strcmp(kind, "named_barrier_count_mismatch") == 0)) {
            return;
        }
    }
    eg_emu_hazard_list.push_back({kind, cta, thread, peer_tid, offset, detail, tags});
#ifdef EG_EMU_HAZARD_FILE
    // Append at once, so a run that the emulator fails later (std::_Exit)
    // still reports the hazards found before; eg_emu_flush_hazards rewrites
    // the file sorted at the end of a launch.
    if (FILE* f = std::fopen(EG_EMU_HAZARD_FILE, "ab")) {
        std::fprintf(f, "%s\t%d\t%d\t%d\t%d\t%s\t%s\n", kind, cta, thread, peer_tid, offset, tags.c_str(), detail.c_str());
        std::fclose(f);
    }
#endif
}

// Coverage counters: what the run tracked, so that a report with no
// hazards says what it is evidence for.
enum eg_emu_cov_kind {
    eg_emu_cov_read_bytes,
    eg_emu_cov_write_bytes,
    eg_emu_cov_copy_bytes,
    eg_emu_cov_syncthreads,
    eg_emu_cov_named_barrier,
    eg_emu_cov_syncwarp,
    eg_emu_cov_cluster_barrier,
    eg_emu_cov_mbar_arrive,
    eg_emu_cov_mbar_wait,
    eg_emu_cov_cp_async_wait,
    eg_emu_cov_n,
};

inline const char* const eg_emu_cov_names[eg_emu_cov_n] = {
    "shared_read_bytes", "shared_write_bytes", "copy_write_bytes", "__syncthreads", "bar.sync",
    "__syncwarp", "cluster_barrier", "mbarrier.arrive", "mbarrier.wait", "cp.async.wait_group",
};

inline std::atomic<long long> eg_emu_cov[eg_emu_cov_n];

inline void eg_emu_count(eg_emu_cov_kind k, long long n = 1) { eg_emu_cov[k].fetch_add(n, std::memory_order_relaxed); }

inline void eg_emu_flush_coverage() {
#ifdef EG_EMU_COVERAGE_FILE
    FILE* f = std::fopen(EG_EMU_COVERAGE_FILE, "wb");
    if (!f) return;
    for (int i = 0; i < eg_emu_cov_n; ++i) std::fprintf(f, "%s\t%lld\n", eg_emu_cov_names[i], eg_emu_cov[i].load());
    std::fclose(f);
#endif
}

inline void eg_emu_flush_hazards() {
    eg_emu_flush_coverage();
#ifdef EG_EMU_HAZARD_FILE
    std::lock_guard<std::mutex> lock(eg_emu_hazard_mu);
    std::stable_sort(eg_emu_hazard_list.begin(), eg_emu_hazard_list.end(),
                     [](const eg_emu_hazard_record& a, const eg_emu_hazard_record& b) {
                         if (a.cta != b.cta) return a.cta < b.cta;
                         if (a.kind != b.kind) return a.kind < b.kind;
                         if (a.offset != b.offset) return a.offset < b.offset;
                         if (a.thread != b.thread) return a.thread < b.thread;
                         return a.peer_tid < b.peer_tid;
                     });
    FILE* f = std::fopen(EG_EMU_HAZARD_FILE, "wb");
    if (!f) return;
    for (const auto& h : eg_emu_hazard_list) {
        std::fprintf(f, "%s\t%d\t%d\t%d\t%d\t%s\t%s\n",
                     h.kind.c_str(), h.cta, h.thread, h.peer_tid, h.offset, h.tags.c_str(), h.detail.c_str());
    }
    std::fclose(f);
#endif
}

// --- 0. Happens-before clocks ----------------------------------------------
//
// The rules follow detsched.h's vector-clock detector: every thread has a
// vector clock, synchronization joins clocks, and an access races with an
// earlier one by another agent unless the earlier epoch is covered by the
// accessing thread's clock. Agents are the cluster's threads, numbered
// rank*blockDim+tid, and asynchronous copy agents: one per issuing thread
// for cp.async, and one per issuing thread and mbarrier for bulk copies,
// kept sparsely by key. A tcgen05.mma's operand reads belong to a reader
// agent of the issuing thread (eg_emu_agent_umma), which only reads.

// EG_EMU_HB_MUTATE breaks one ordering rule, for the detector's own tests:
// 1 makes .relaxed arrives release, 2 drops the scope rule.
#ifndef EG_EMU_HB_MUTATE
#define EG_EMU_HB_MUTATE 0
#endif

constexpr uint64_t eg_emu_agent_async = 1ull << 63;
constexpr uint64_t eg_emu_agent_cp_async = 1ull << 62;
constexpr uint64_t eg_emu_agent_umma = 1ull << 61;
constexpr int eg_emu_hb_max_threads = 8192;

struct eg_emu_vc {
    std::vector<uint32_t> t;          // threads, by cluster thread id
    std::map<uint64_t, uint32_t> a;   // async agents, by key

    uint32_t get(uint64_t agent) const {
        if (!(agent & eg_emu_agent_async)) return agent < t.size() ? t[agent] : 0;
        auto it = a.find(agent);
        return it == a.end() ? 0 : it->second;
    }
    void set(uint64_t agent, uint32_t v) {
        if (!(agent & eg_emu_agent_async)) t[agent] = v;
        else a[agent] = v;
    }
    void join(const eg_emu_vc& o) {
        if (o.t.size() > t.size()) t.resize(o.t.size(), 0);
        for (size_t i = 0; i < o.t.size(); ++i) t[i] = std::max(t[i], o.t[i]);
        for (const auto& [k, v] : o.a) {
            uint32_t& x = a[k];
            x = std::max(x, v);
        }
    }
};

// An eg_emu_epoch is one access: by agent at clock clk. tid and rank name
// the thread, or the thread that issued an async agent's copy.
struct eg_emu_epoch {
    uint64_t agent = ~0ull;
    uint32_t clk = 0;
    int tid = -1;
    int rank = 0;
    bool atomic = false;
    uintptr_t base = 0;  // an atomic's address and size
    size_t size = 0;
    bool valid() const { return agent != ~0ull; }
};

struct eg_emu_shadow_byte {
    eg_emu_epoch w;               // the last plain write
    std::vector<eg_emu_epoch> r;  // reads since it, plain and atomic
    std::vector<eg_emu_epoch> a;  // atomic writes since it
};

#ifndef EG_EMU_RELAXED
#define EG_EMU_RELAXED 0x1u
#define EG_EMU_SCOPE_CLUSTER 0x2u
#endif

// An eg_emu_mbar_release is one arrival's contribution to the release
// clock of an mbarrier phase. sem holds the arrive's qualifiers: a
// .relaxed arrive releases nothing, but its clock is kept so a race report
// can name the edge it failed to make. A copy agent's completion (agent)
// orders the copy before every observer of the phase.
struct eg_emu_mbar_release {
    eg_emu_vc vc;
    int gid = -1;
    int rank = 0;
    unsigned sem = 0;
    bool agent = false;
};

// An eg_emu_mbar_phase is what one phase of an mbarrier releases: the
// arrivals' and copies' clocks, and the tx bytes the phase expects and the
// bulk copies issued while it was current carry. A copy issued beyond the
// expected count may complete a later phase, so a phase whose copies carry
// more bytes than it expects orders none of them.
struct eg_emu_mbar_phase {
    std::vector<eg_emu_mbar_release> rel;
    int64_t tx_expected = 0;
    int64_t tx_issued = 0;
};

struct eg_emu_hazard_cluster;

struct eg_emu_hazard_block {
    eg_emu_block* block = nullptr;
    int cta_id = 0;
    int rank = 0;
    int nthreads = 0;
    int num_warpgroups = 0;

    std::mutex smem_mu;
    std::map<uintptr_t, eg_emu_shadow_byte> shadow;

    // Participants of the current generation of __syncthreads and of each
    // named barrier, by cluster thread id; bar_mu guards them.
    std::vector<int> sync_parts;
    std::vector<int> named_parts[16];

    // Release clocks of this block's mbarriers by (address, phase).
    std::mutex mbar_mu;
    std::map<std::pair<const void*, int64_t>, eg_emu_mbar_phase> mbar_rel;

    // __syncwarp clock exchange, by warp and lane.
    std::mutex warp_mu;
    std::vector<std::vector<eg_emu_vc>> warp_slot;
    std::vector<uint32_t> warp_valid;

    std::vector<int> wgmma_step;
    std::mutex wgmma_mu;
    std::vector<bool> wg_reported;

    int named_first_tid[16] = {};
    bool named_reported[16] = {};

    eg_emu_hazard_block(eg_emu_block* b, int cta, int r, int n)
        : block(b),
          cta_id(cta),
          rank(r),
          nthreads(n),
          num_warpgroups((n + 127) / 128),
          warp_slot((n + 31) / 32, std::vector<eg_emu_vc>(32)),
          warp_valid((n + 31) / 32, 0),
          wgmma_step(((n + 127) / 128) * 128, 0),
          wg_reported((n + 127) / 128, false) {
        for (int i = 0; i < 16; ++i) {
            named_first_tid[i] = -1;
            named_reported[i] = false;
        }
    }

    bool owns_ptr(const unsigned char* p) const {
        if (!block) return false;
        if (!block->smem.empty() && p >= block->smem.data() && p < block->smem.data() + block->smem.size()) {
            return true;
        }
        std::lock_guard<std::mutex> l(block->mu);
        for (const auto& [k, buf] : block->keyed) {
            if (!buf.empty() && p >= buf.data() && p < buf.data() + buf.size()) {
                return true;
            }
        }
        return false;
    }

    int offset_of(const void* ptr) const {
        const unsigned char* p = static_cast<const unsigned char*>(ptr);
        if (block && !block->smem.empty()) {
            const unsigned char* base = block->smem.data();
            if (p >= base && p < base + block->smem.size()) {
                return static_cast<int>(p - base);
            }
        }
        if (block) {
            std::lock_guard<std::mutex> l(block->mu);
            for (const auto& [k, buf] : block->keyed) {
                if (!buf.empty() && p >= buf.data() && p < buf.data() + buf.size()) {
                    return static_cast<int>(p - buf.data());
                }
            }
        }
        if (p >= eg_emu_shared_start && p < eg_emu_shared_end) {
            return static_cast<int>(p - eg_emu_shared_start);
        }
        return 0;
    }

    void record_wgmma_step(int tid) {
        std::lock_guard<std::mutex> lock(wgmma_mu);
        if (tid >= 0 && tid < static_cast<int>(wgmma_step.size())) {
            ++wgmma_step[tid];
        }
    }

    void check_wgmma_uniformity(const char* where) {
        std::lock_guard<std::mutex> lock(wgmma_mu);
        for (int wg = 0; wg < num_warpgroups; ++wg) {
            if (wg_reported[wg]) continue;
            const int base = wg * 128;
            const int ref_steps = wgmma_step[base];
            bool any_active = (ref_steps > 0);
            int div_tid = -1;
            int div_steps = 0;
            for (int i = 1; i < 128; ++i) {
                const int tid = base + i;
                const int s = wgmma_step[tid];
                if (s > 0) any_active = true;
                if (s != ref_steps && div_tid == -1) {
                    div_tid = tid;
                    div_steps = s;
                }
            }
            if (any_active && div_tid != -1) {
                wg_reported[wg] = true;
                std::ostringstream oss;
                oss << "warpgroup " << wg << " WGMMA divergence (C7519) at " << where
                    << ": thread " << div_tid << " executed " << div_steps
                    << " wgmma ops, thread " << base << " executed " << ref_steps;
                eg_emu_record_hazard("wgmma_warpgroup_divergence", cta_id, div_tid, base, wg, oss.str());
            }
        }
    }
};

// An eg_emu_atomic_release is the clock of thread gid's last fence,
// released to an atomic location by the atomic writes after the fence, at
// scope: the fence's, as the atomic functions' own (.gpu) includes it.
struct eg_emu_atomic_release {
    eg_emu_vc vc;
    int gid = -1;
    int rank = 0;
    unsigned scope = 0;
};

struct eg_emu_hazard_cluster {
    int cluster_size = 1;
    int nthreads = 0;  // per block
    std::mutex mu;
    std::condition_variable cv;
    unsigned gen = 0;
    std::vector<eg_emu_hazard_block*> blocks;
    std::vector<int> arrive_count;
    std::vector<int> wait_count;
    std::vector<int> waiting_threads;
    std::vector<bool> exited;

    // Vector clocks by cluster thread id. A thread updates its own; a
    // barrier's last arriver updates the participants', which are blocked.
    std::vector<eg_emu_vc> vc;
    // Release clocks of atomic locations by address and size, at most one
    // per releasing thread and scope; eg_emu_hazard_atomic_mu guards them, and
    // atomic_n counts the locations so a plain write can skip the lock
    // when there are none. Clocks are per cluster, so these are too.
    std::map<std::pair<uintptr_t, size_t>, std::vector<eg_emu_atomic_release>> atomic_rel;
    std::atomic<size_t> atomic_n{0};

    // Clocks published by cluster_arrive, and the threads waiting in
    // cluster_wait, guarded by mu.
    std::vector<eg_emu_vc> cluster_snap;
    std::vector<int> cluster_waiters;

    struct dsmem_access {
        int src_cta;
        int src_rank;
        int src_tid;
        int peer_rank;
        int offset;
        int peer_wait_count_at_access;
    };
    std::vector<dsmem_access> accesses_since_wait;

    eg_emu_hazard_cluster(int c, int n)
        : cluster_size(c),
          nthreads(n),
          arrive_count(c, 0),
          wait_count(c, 0),
          waiting_threads(c, 0),
          exited(c, false),
          vc(static_cast<size_t>(c) * n),
          cluster_snap(static_cast<size_t>(c) * n) {
        const size_t total = static_cast<size_t>(c) * n;
        for (size_t g = 0; g < total; ++g) {
            vc[g].t.assign(total, 0);
            vc[g].t[g] = 1;
        }
    }

    eg_emu_hazard_block* block_of(const eg_emu_block* b) const {
        for (eg_emu_hazard_block* hb : blocks)
            if (hb && hb->block == b) return hb;
        return nullptr;
    }
};

inline thread_local int eg_emu_tid = 0;

// Per-thread state of the mbarrier ordering model: the clock a release
// fence published for later relaxed arrives, the contributions a relaxed
// wait observed for a later acquire fence, each with the wait's scope,
// and the edges that the
// qualifiers dropped, kept to explain a race.
inline thread_local eg_emu_vc eg_emu_hb_fence_rel;
inline thread_local bool eg_emu_hb_fence_rel_valid = false;
inline thread_local unsigned eg_emu_hb_fence_rel_scope = 0;
inline thread_local std::vector<std::pair<eg_emu_mbar_release, unsigned>> eg_emu_hb_relaxed_acq;
inline thread_local std::vector<std::pair<eg_emu_vc, std::string>> eg_emu_hb_dropped;
// The release clocks this thread's atomics observed, for its next fence
// that reaches them, at most one per releasing thread and scope.
inline thread_local std::vector<eg_emu_atomic_release> eg_emu_hb_atomic_acq;
inline thread_local int eg_emu_gid = 0;
inline thread_local eg_emu_hazard_block* eg_emu_cur_hb = nullptr;
inline thread_local eg_emu_hazard_cluster* eg_emu_cur_hc = nullptr;

inline eg_emu_vc* eg_emu_cur_vc() {
    return eg_emu_cur_hc ? &eg_emu_cur_hc->vc[eg_emu_gid] : nullptr;
}

// eg_emu_hazard_atomic_mu orders each atomic function with its update of the
// release clocks, so the clocks change in the location's modification
// order: a read cannot take a clock from a write it did not observe.
inline std::mutex eg_emu_hazard_atomic_mu;

// eg_emu_atomic_rel_clear_locked drops the release clocks of every atomic
// location that bytes at p overlap, other than keep. A write there that is
// not an atomic of that location ends the chain of atomics through which
// a later atomic read could observe a fenced write (PTX observation
// order). The caller holds eg_emu_hazard_atomic_mu.
inline void eg_emu_atomic_rel_clear_locked(eg_emu_hazard_cluster* hc, uintptr_t p, size_t bytes,
                                           std::pair<uintptr_t, size_t> keep) {
    for (auto it = hc->atomic_rel.begin(); it != hc->atomic_rel.end();) {
        const auto [b, n] = it->first;
        if (it->first != keep && b < p + bytes && p < b + n) {
            it = hc->atomic_rel.erase(it);
            --hc->atomic_n;
        } else {
            ++it;
        }
    }
}

// eg_emu_atomic_rel_clear is a plain or copy write of bytes at ptr.
inline void eg_emu_atomic_rel_clear(const void* ptr, size_t bytes) {
    eg_emu_hazard_cluster* hc = eg_emu_cur_hc;
    if (!hc || bytes == 0 || hc->atomic_n.load(std::memory_order_relaxed) == 0) return;
    std::lock_guard<std::mutex> lock(eg_emu_hazard_atomic_mu);
    eg_emu_atomic_rel_clear_locked(hc, reinterpret_cast<uintptr_t>(ptr), bytes, {0, 0});
}

// eg_emu_hb_tick advances the current thread's own clock component, after
// it publishes its clock in a release.
inline void eg_emu_hb_tick() {
    if (eg_emu_vc* c = eg_emu_cur_vc()) ++c->t[eg_emu_gid];
}

// eg_emu_hb_join_all joins the clocks of the threads in parts, by cluster
// thread id, and gives each the result: a barrier whose participants are
// exactly parts. The caller holds the lock that orders the barrier.
inline void eg_emu_hb_join_all(eg_emu_hazard_cluster* hc, std::vector<int>& parts) {
    if (!hc || parts.empty()) {
        parts.clear();
        return;
    }
    eg_emu_vc j;
    for (int g : parts) j.join(hc->vc[g]);
    for (int g : parts) {
        hc->vc[g] = j;
        ++hc->vc[g].t[g];
    }
    parts.clear();
}

// eg_emu_owner_hb returns the block whose shared memory holds ptr, or nil
// if ptr is not shared memory: a tracked pointer may also point to global
// memory, which is not checked. Static __shared__ storage, which the
// emulation does not place in a block, belongs to the current block.
inline eg_emu_hazard_block* eg_emu_owner_hb(const void* ptr) {
    const unsigned char* p = static_cast<const unsigned char*>(ptr);
    if (eg_emu_cur_hc) {
        for (eg_emu_hazard_block* hb : eg_emu_cur_hc->blocks) {
            if (hb && hb->owns_ptr(p)) return hb;
        }
    }
    if (p >= eg_emu_shared_start && p < eg_emu_shared_end) return eg_emu_cur_hb;
    return nullptr;
}

// --- 1. Shared memory race tracking ----------------------------------------

inline const char* eg_emu_hb_kind(bool earlier_write, bool write) {
    if (earlier_write) return write ? "write-after-write" : "read-after-write";
    return "write-after-read";
}

inline std::string eg_emu_hb_who(const eg_emu_epoch& e) {
    std::ostringstream oss;
    if (e.agent & eg_emu_agent_async) {
        oss << ((e.agent & eg_emu_agent_umma)       ? "tcgen05.mma operand read"
                : (e.agent & eg_emu_agent_cp_async) ? "cp.async copy"
                                                    : "bulk copy")
            << " issued by thread " << e.tid;
    } else {
        oss << "thread " << e.tid << " (warp " << e.tid / 32 << ")";
    }
    if (eg_emu_cur_hc && eg_emu_cur_hc->cluster_size > 1) oss << " of CTA rank " << e.rank;
    return oss.str();
}

// eg_emu_hb_access checks an access of bytes at ptr by me against the
// shadow of the block that owns ptr and records it. c is the clock that
// orders the access: the accessing thread's, or for a copy agent its
// issuer's at the issue.
//
// An atomic access (me.atomic) is relaxed, so it orders nothing, but two
// atomics of the same size at the same address never race with each
// other: they are morally strong, since every thread that reaches a
// CTA's shared memory is within the scope of the other's atomic. An
// atomic races a conflicting plain access, or a partly overlapping
// atomic, that it is not ordered with.
//
// The exemption decides only whether to report. The shadow drops an
// earlier access only when it happens before this one and every later
// access that would race with the earlier one races with this one too.
inline void eg_emu_hb_access(const void* ptr, size_t bytes, bool write, const eg_emu_vc& c, const eg_emu_epoch& me) {
    const bool atomic = me.atomic;
    eg_emu_hazard_block* hb = eg_emu_owner_hb(ptr);
    if (!hb) return;
    eg_emu_count(write && (me.agent & eg_emu_agent_async) ? eg_emu_cov_copy_bytes
                 : write                                  ? eg_emu_cov_write_bytes
                                                          : eg_emu_cov_read_bytes,
                 static_cast<long long>(bytes));
    std::lock_guard<std::mutex> lock(hb->smem_mu);
    const int base_off = hb->offset_of(ptr);
    auto before = [&](const eg_emu_epoch& e) { return e.agent == me.agent || e.clk <= c.get(e.agent); };
    auto strong = [&](const eg_emu_epoch& e) {
        return atomic && e.atomic && e.base == me.base && e.size == me.size;
    };
    auto ordered = [&](const eg_emu_epoch& e) { return before(e) || strong(e); };
    auto covered = [&](const eg_emu_epoch& e) {
        return before(e) && (!atomic || strong(e));
    };
    auto report = [&](const eg_emu_epoch& e, bool earlier_write, int off) {
        std::ostringstream oss;
        oss << eg_emu_hb_kind(earlier_write, write) << " shared memory race at byte offset " << off << " between "
            << (atomic ? "atomic " : write ? "writer " : "reader ") << eg_emu_hb_who(me) << " and "
            << (e.atomic ? "atomic " : earlier_write ? "writer " : "reader ") << eg_emu_hb_who(e)
            << ": no happens-before edge";
        if (!(me.agent & eg_emu_agent_async))
            // The newest drop first: a fence that promotes a relaxed wait
            // may drop its edge again, for a narrower reason.
            for (auto it = eg_emu_hb_dropped.rbegin(); it != eg_emu_hb_dropped.rend(); ++it)
                if (e.clk <= it->first.get(e.agent)) {
                    oss << "; an edge would order them, but " << it->second;
                    break;
                }
        std::string tags = eg_emu_hb_kind(earlier_write, write);
        auto copy = [](uint64_t agent) { return (agent & eg_emu_agent_async) && !(agent & eg_emu_agent_umma); };
        if (copy(me.agent) || copy(e.agent)) tags += ",copy";
        eg_emu_record_hazard("shared_memory_race", hb->cta_id, me.tid, e.tid, off, oss.str(), tags);
    };
    bool reported = false;
    for (size_t i = 0; i < bytes; ++i) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr) + i;
        const int off = base_off + static_cast<int>(i);
        eg_emu_shadow_byte& sb = hb->shadow[addr];
        if (!reported && sb.w.valid() && !ordered(sb.w)) {
            report(sb.w, true, off);
            reported = true;
        }
        for (const eg_emu_epoch& a : sb.a) {
            if (!reported && !ordered(a)) {
                report(a, true, off);
                reported = true;
            }
        }
        if (write) {
            for (const eg_emu_epoch& r : sb.r) {
                if (!reported && !ordered(r)) {
                    report(r, false, off);
                    reported = true;
                }
            }
        }
        if (write && atomic) {
            sb.a.erase(std::remove_if(sb.a.begin(), sb.a.end(), [&](const eg_emu_epoch& a) { return covered(a); }),
                       sb.a.end());
            sb.a.push_back(me);
            continue;
        }
        if (write) {
            sb.w = me;
            sb.r.clear();
            sb.a.clear();
            continue;
        }
        // Keep one read per agent, and drop reads this one is ordered after:
        // a later write unordered with them is unordered with this one too.
        sb.r.erase(std::remove_if(sb.r.begin(), sb.r.end(), [&](const eg_emu_epoch& r) { return covered(r); }),
                   sb.r.end());
        sb.r.push_back(me);
    }
}

inline eg_emu_epoch eg_emu_hb_self() {
    eg_emu_epoch e;
    eg_emu_vc* c = eg_emu_cur_vc();
    e.agent = static_cast<uint64_t>(eg_emu_gid);
    e.clk = c ? c->t[eg_emu_gid] : 0;
    e.tid = eg_emu_tid;
    e.rank = eg_emu_rank;
    return e;
}

inline void eg_emu_smem_write(const void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!c) return;
    eg_emu_atomic_rel_clear(ptr, bytes);
    eg_emu_hb_access(ptr, bytes, true, *c, eg_emu_hb_self());
}

// eg_emu_smem_atomic checks an atomic access of shared memory: a
// read-modify-write, or a read alone for a compare-and-swap that failed.
inline void eg_emu_smem_atomic(const void* ptr, size_t bytes, bool write) {
    if (!ptr || bytes == 0) return;
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!c) return;
    eg_emu_epoch me = eg_emu_hb_self();
    me.atomic = true;
    me.base = reinterpret_cast<uintptr_t>(ptr);
    me.size = bytes;
    eg_emu_hb_access(ptr, bytes, write, *c, me);
}

inline void eg_emu_smem_read(const void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!c) return;
    eg_emu_hb_access(ptr, bytes, false, *c, eg_emu_hb_self());
}

#ifdef EG_EMU_TRACK_RAW
// When CheckHazards checks raw pointers, the kernel source is compiled with
// the address sanitizer's instrumentation and no runtime: every load,
// store and memory intrinsic in it calls the functions below, which check
// the accesses that fall in a CTA's shared memory and ignore the rest.
// Functions defined in the emulator's headers or the C++ library are not
// instrumented (see rawPointerIgnore in hazard.go), so the emulator's own accesses, to mbarriers and by
// copies, never arrive here, and the hooks never run inside one of the
// emulator's critical sections; nor do the accesses the rewritten arrays
// check already, which happen inside this header.
inline void eg_emu_raw_access(uintptr_t a, size_t n, bool write) {
    if (n == 0 || !eg_emu_cur_vc()) return;
    if (!eg_emu_owner_hb(reinterpret_cast<const void*>(a))) {
        // Not checked, but a write still ends an atomic location's chain.
        if (write) eg_emu_atomic_rel_clear(reinterpret_cast<const void*>(a), n);
        return;
    }
    if (write) eg_emu_smem_write(reinterpret_cast<const void*>(a), n);
    else eg_emu_smem_read(reinterpret_cast<const void*>(a), n);
}

extern "C" {
#define EG_EMU_RAW_HOOKS(n)                                                        \
    void __asan_load##n(uintptr_t a) { eg_emu_raw_access(a, n, false); }           \
    void __asan_store##n(uintptr_t a) { eg_emu_raw_access(a, n, true); }
EG_EMU_RAW_HOOKS(1)
EG_EMU_RAW_HOOKS(2)
EG_EMU_RAW_HOOKS(4)
EG_EMU_RAW_HOOKS(8)
EG_EMU_RAW_HOOKS(16)
#undef EG_EMU_RAW_HOOKS
void __asan_loadN(uintptr_t a, size_t n) { eg_emu_raw_access(a, n, false); }
void __asan_storeN(uintptr_t a, size_t n) { eg_emu_raw_access(a, n, true); }
void* __asan_memcpy(void* d, const void* s, size_t n) {
    eg_emu_raw_access(reinterpret_cast<uintptr_t>(s), n, false);
    eg_emu_raw_access(reinterpret_cast<uintptr_t>(d), n, true);
    return std::memcpy(d, s, n);
}
void* __asan_memmove(void* d, const void* s, size_t n) {
    eg_emu_raw_access(reinterpret_cast<uintptr_t>(s), n, false);
    eg_emu_raw_access(reinterpret_cast<uintptr_t>(d), n, true);
    return std::memmove(d, s, n);
}
void* __asan_memset(void* d, int c, size_t n) {
    eg_emu_raw_access(reinterpret_cast<uintptr_t>(d), n, true);
    return std::memset(d, c, n);
}
void __asan_handle_no_return() {}
// libc++ annotates its containers under the sanitizer; there is no shadow
// memory to annotate.
void __sanitizer_annotate_contiguous_container(const void*, const void*, const void*, const void*) {}
void __sanitizer_annotate_double_ended_contiguous_container(const void*, const void*, const void*, const void*,
                                                            const void*, const void*) {}
}
#endif

template <typename T>
inline void eg_emu_smem_write(const T* ptr) {
    eg_emu_smem_write(static_cast<const void*>(ptr), sizeof(T));
}

template <typename T>
inline void eg_emu_smem_read(const T* ptr) {
    eg_emu_smem_read(static_cast<const void*>(ptr), sizeof(T));
}

// Smart shared-memory element reference and pointer wrappers so direct
// smem[idx] reads and writes are automatically tracked.
template <typename T>
struct eg_emu_smem_ref {
    T* ptr_;
    explicit eg_emu_smem_ref(T* p) : ptr_(p) {}

    operator T() const {
        eg_emu_smem_read(ptr_, sizeof(T));
        return *ptr_;
    }
    // By value, so that a volatile source (a flag read through a volatile
    // pointer) converts.
    eg_emu_smem_ref& operator=(T v) {
        eg_emu_smem_write(ptr_, sizeof(T));
        *ptr_ = v;
        return *this;
    }
    eg_emu_smem_ref& operator=(const eg_emu_smem_ref& o) {
        T v = static_cast<T>(o);
        return *this = v;
    }
    eg_emu_smem_ref& operator+=(T v) {
        eg_emu_smem_read(ptr_, sizeof(T));
        eg_emu_smem_write(ptr_, sizeof(T));
        *ptr_ += v;
        return *this;
    }
    eg_emu_smem_ref& operator-=(T v) {
        eg_emu_smem_read(ptr_, sizeof(T));
        eg_emu_smem_write(ptr_, sizeof(T));
        *ptr_ -= v;
        return *this;
    }
    eg_emu_smem_ref& operator*=(T v) {
        eg_emu_smem_read(ptr_, sizeof(T));
        eg_emu_smem_write(ptr_, sizeof(T));
        *ptr_ *= v;
        return *this;
    }
    eg_emu_smem_ref& operator/=(T v) {
        eg_emu_smem_read(ptr_, sizeof(T));
        eg_emu_smem_write(ptr_, sizeof(T));
        *ptr_ /= v;
        return *this;
    }
    eg_emu_smem_ref& operator|=(T v) {
        eg_emu_smem_read(ptr_, sizeof(T));
        eg_emu_smem_write(ptr_, sizeof(T));
        *ptr_ |= v;
        return *this;
    }
    eg_emu_smem_ref& operator&=(T v) {
        eg_emu_smem_read(ptr_, sizeof(T));
        eg_emu_smem_write(ptr_, sizeof(T));
        *ptr_ &= v;
        return *this;
    }
    eg_emu_smem_ref& operator^=(T v) {
        eg_emu_smem_read(ptr_, sizeof(T));
        eg_emu_smem_write(ptr_, sizeof(T));
        *ptr_ ^= v;
        return *this;
    }
    T* operator&() const { return ptr_; }
};

template <typename T, size_t N>
struct eg_emu_smem_ref<T[N]> {
    using Sub = T[N];
    Sub* ptr_;
    explicit eg_emu_smem_ref(Sub* p) : ptr_(p) {}
    eg_emu_smem_ref<T> operator[](ptrdiff_t i) const {
        return eg_emu_smem_ref<T>(&((*ptr_)[i]));
    }
    operator T*() const { return *ptr_; }
    Sub* operator&() const { return ptr_; }
};

template <typename T>
struct eg_emu_smem_ptr {
    T* ptr_;
    eg_emu_smem_ptr() : ptr_(nullptr) {}
    eg_emu_smem_ptr(T* p) : ptr_(p) {}
    explicit eg_emu_smem_ptr(void* p) : ptr_( static_cast<T*>(p)) {}

    T* get() const { return ptr_; }
    operator T*() const { return ptr_; }
    operator const T*() const { return ptr_; }
    operator void*() const { return static_cast<void*>(ptr_); }
    operator const void*() const { return static_cast<const void*>(ptr_); }

    eg_emu_smem_ref<T> operator[](ptrdiff_t i) const { return eg_emu_smem_ref<T>(ptr_ + i); }
    eg_emu_smem_ref<T> operator*() const { return eg_emu_smem_ref<T>(ptr_); }
    eg_emu_smem_ptr<T> operator+(ptrdiff_t i) const { return eg_emu_smem_ptr<T>(ptr_ + i); }
    eg_emu_smem_ptr<T> operator-(ptrdiff_t i) const { return eg_emu_smem_ptr<T>(ptr_ - i); }
    eg_emu_smem_ptr<T>& operator+=(ptrdiff_t i) { ptr_ += i; return *this; }
    eg_emu_smem_ptr<T>& operator-=(ptrdiff_t i) { ptr_ -= i; return *this; }
};

template <typename T>
inline void eg_emu_smem_write(eg_emu_smem_ptr<T> ptr, size_t bytes = sizeof(T)) {
    eg_emu_smem_write(static_cast<const void*>(ptr.get()), bytes);
}

template <typename T>
inline void eg_emu_smem_read(eg_emu_smem_ptr<T> ptr, size_t bytes = sizeof(T)) {
    eg_emu_smem_read(static_cast<const void*>(ptr.get()), bytes);
}

// --- 2. Barriers and Named Barrier Count Checking --------------------------

inline void eg_emu_release_incomplete_named_barriers(eg_emu_block* b, eg_emu_hazard_block* hb, const char* context) {
    for (int j = 0; j < 16; ++j) {
        auto& m = b->named[j];
        if (m.arrived > 0 && m.arrived < m.expected) {
            if (!hb->named_reported[j]) {
                hb->named_reported[j] = true;
                std::ostringstream oss;
                oss << "named barrier " << j << " incomplete at " << context << " ("
                    << m.arrived << " of " << m.expected << " threads arrived)";
                eg_emu_record_hazard("named_barrier_count_mismatch", hb->cta_id,
                                     hb->named_first_tid[j] >= 0 ? hb->named_first_tid[j] : eg_emu_tid,
                                     eg_emu_tid, j, oss.str());
            }
            b->waiting_named -= m.arrived;
            m.arrived = 0;
            m.expected = 0;
            ++m.gen;
            hb->named_parts[j].clear();
            m.cv.notify_all();
        }
    }
}

inline void eg_emu_hazard_syncthreads() {
    eg_emu_block* b = eg_emu_cur_block;
    eg_emu_hazard_block* hb = eg_emu_cur_hb;
    std::unique_lock<std::mutex> lock(b->bar_mu);
    ++b->sync_arrived;
    if (hb) hb->sync_parts.push_back(eg_emu_gid);
    eg_emu_count(eg_emu_cov_syncthreads);
    if (b->sync_arrived + b->waiting_named >= b->live_threads && b->waiting_named > 0) {
        eg_emu_release_incomplete_named_barriers(b, hb, "__syncthreads");
    }
    if (b->sync_arrived >= b->live_threads) {
        if (hb) {
            hb->check_wgmma_uniformity("__syncthreads");
            eg_emu_hb_join_all(eg_emu_cur_hc, hb->sync_parts);
        }
        eg_emu_sync_release(b, b->sync_arrived - 1);
        return;
    }
    ++b->waiting_sync;
    eg_emu_check_deadlock(b, "__syncthreads");
    eg_emu_release_delayers(b);
    const unsigned g = b->sync_gen;
    b->sync_cv.wait(lock, [&] { return b->sync_gen != g; });
}

inline void eg_emu_hazard_bar_sync(int id, int count) {
    eg_emu_block* b = eg_emu_cur_block;
    eg_emu_hazard_block* hb = eg_emu_cur_hb;
    if (id < 0 || id >= 16 || count <= 0 || count % 32 != 0 || count > b->nthreads) {
        if (hb) {
            std::ostringstream oss;
            oss << "eg_emu_bar_sync(" << id << ", " << count
                << "): invalid barrier id or non-multiple-of-32 thread count (block has " << b->nthreads << " threads)";
            eg_emu_record_hazard("named_barrier_count_mismatch", hb->cta_id, eg_emu_tid, -1, id, oss.str());
        }
        return;
    }
    std::unique_lock<std::mutex> lock(b->bar_mu);
    if (hb && hb->named_reported[id]) {
        return;
    }
    eg_emu_named_bar& nb = b->named[id];
    if (nb.arrived == 0) {
        nb.expected = count;
        if (hb) hb->named_first_tid[id] = eg_emu_tid;
    } else if (nb.expected != count) {
        if (hb && !hb->named_reported[id]) {
            hb->named_reported[id] = true;
            std::ostringstream oss;
            oss << "eg_emu_bar_sync(" << id << ", " << count
                << "): count mismatch (expected " << nb.expected << ")";
            eg_emu_record_hazard("named_barrier_count_mismatch", hb->cta_id, eg_emu_tid,
                                 hb->named_first_tid[id], id, oss.str());
        }
        b->waiting_named -= nb.arrived;
        nb.arrived = 0;
        nb.expected = 0;
        ++nb.gen;
        if (hb) hb->named_parts[id].clear();
        nb.cv.notify_all();
        return;
    }
    ++nb.arrived;
    ++b->waiting_named;
    if (hb) hb->named_parts[id].push_back(eg_emu_gid);
    eg_emu_count(eg_emu_cov_named_barrier);
    if (nb.arrived == nb.expected) {
        b->waiting_named -= nb.expected;
        nb.arrived = 0;
        nb.expected = 0;
        ++nb.gen;
        if (hb) {
            // Only the warps that took part are ordered (bar.sync id, count).
            eg_emu_hb_join_all(eg_emu_cur_hc, hb->named_parts[id]);
        }
        nb.cv.notify_all();
        return;
    }
    if (b->waiting_named + b->waiting_sync >= b->live_threads) {
        eg_emu_release_incomplete_named_barriers(b, hb, "named barrier");
        if (b->sync_arrived > 0 && b->sync_arrived >= b->live_threads) {
            if (hb) {
                hb->check_wgmma_uniformity("__syncthreads");
                eg_emu_hb_join_all(eg_emu_cur_hc, hb->sync_parts);
            }
            eg_emu_sync_release(b, b->sync_arrived);
        }
        return;
    }
    eg_emu_release_delayers(b);
    const unsigned g = nb.gen;
    nb.cv.wait(lock, [&] { return nb.gen != g; });
}

// --- 3. __syncwarp and mbarriers -------------------------------------------

// eg_emu_hazard_syncwarp is __syncwarp: the lanes in mask exchange clocks
// through the warp's slots between two warp syncs, so no lane overwrites
// its slot before every lane has read it.
inline void eg_emu_hazard_syncwarp(unsigned mask = 0xffffffffu) {
    eg_emu_hazard_block* hb = eg_emu_cur_hb;
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!hb || !c) {
        eg_emu_cur_warp->sync(mask, eg_emu_lane);
        return;
    }
    const int w = eg_emu_tid / 32, lane = eg_emu_tid % 32;
    eg_emu_count(eg_emu_cov_syncwarp);
    {
        std::lock_guard<std::mutex> l(hb->warp_mu);
        hb->warp_slot[w][lane] = *c;
        hb->warp_valid[w] |= 1u << lane;
    }
    eg_emu_cur_warp->sync(mask, eg_emu_lane);
    {
        std::lock_guard<std::mutex> l(hb->warp_mu);
        const uint32_t from = mask & hb->warp_valid[w];
        for (int i = 0; i < 32; ++i)
            if (from >> i & 1) c->join(hb->warp_slot[w][i]);
    }
    eg_emu_hb_tick();
    eg_emu_cur_warp->sync(mask, eg_emu_lane);
    {
        std::lock_guard<std::mutex> l(hb->warp_mu);
        hb->warp_valid[w] &= ~(1u << lane);
    }
}

// eg_emu_hb_mbar_phase returns the record of phase of the mbarrier at bar
// in hb, dropping older ones: a wait names the current phase or the one
// before it, so older phases are never joined again. The caller holds
// hb->mbar_mu.
inline eg_emu_mbar_phase& eg_emu_hb_mbar_phase(eg_emu_hazard_block* hb, const void* bar, int64_t phase) {
    auto lo = hb->mbar_rel.lower_bound({bar, INT64_MIN});
    while (lo != hb->mbar_rel.end() && lo->first.first == bar && lo->first.second < phase - 1)
        lo = hb->mbar_rel.erase(lo);
    return hb->mbar_rel[{bar, phase}];
}

// eg_emu_hb_mbar_release adds vc to the release clock of phase of the
// mbarrier at bar in block b. The caller holds b->bar_mu, so the phase
// cannot complete, and no waiter can join, before the release is recorded.
inline void eg_emu_hb_mbar_release(eg_emu_block* b, const void* bar, int64_t phase, const eg_emu_vc& vc, unsigned sem = 0,
                                   bool agent = false) {
    eg_emu_hazard_cluster* hc = eg_emu_cur_hc;
    eg_emu_hazard_block* hb = hc ? hc->block_of(b) : nullptr;
    if (!hb) return;
    std::lock_guard<std::mutex> l(hb->mbar_mu);
    eg_emu_hb_mbar_phase(hb, bar, phase).rel.push_back({vc, eg_emu_gid, eg_emu_rank, sem, agent});
}

// eg_emu_hb_mbar_tx adds expected tx bytes, and bytes issued by bulk
// copies, to phase of the mbarrier at bar in block b. The caller holds
// b->bar_mu.
inline void eg_emu_hb_mbar_tx(eg_emu_block* b, const void* bar, int64_t phase, int64_t expected, int64_t issued) {
    eg_emu_hazard_cluster* hc = eg_emu_cur_hc;
    eg_emu_hazard_block* hb = hc ? hc->block_of(b) : nullptr;
    if (!hb) return;
    std::lock_guard<std::mutex> l(hb->mbar_mu);
    eg_emu_mbar_phase& p = eg_emu_hb_mbar_phase(hb, bar, phase);
    p.tx_expected += expected;
    p.tx_issued += issued;
}

// eg_emu_hb_synchronizes reports whether the arrival r synchronizes with an
// acquire by the current thread at scope wait_scope (0 or
// EG_EMU_SCOPE_CLUSTER), as the PTX memory model's morally-strong rule
// gives it: the arrive must be a release, and each side's scope must
// include the other thread. Otherwise why says what dropped the edge.
//
// A .release.cluster arrive from another CTA, observed by a .cta wait, is
// a race by the letter of the rule; EG_EMU_PERMISSIVE_SCOPES makes it
// synchronize, for cluster pipelines that rely on it.
inline bool eg_emu_hb_synchronizes(const eg_emu_mbar_release& r, unsigned wait_scope, std::string* why) {
    if (r.agent) return true;
    const bool same_cta = r.rank == eg_emu_rank;
    const bool arrive_cluster = r.sem & EG_EMU_SCOPE_CLUSTER;
    const bool wait_cluster = wait_scope & EG_EMU_SCOPE_CLUSTER;
    std::ostringstream oss;
    if ((r.sem & EG_EMU_RELAXED) && !(EG_EMU_HB_MUTATE == 1)) {
        oss << "thread " << r.gid % eg_emu_cur_hc->nthreads << "'s arrive is .relaxed (no fence.acq_rel before it)";
    } else if (EG_EMU_HB_MUTATE == 2 || same_cta) {
        return true;
    } else if (!arrive_cluster) {
        oss << "the arrive of thread " << r.gid % eg_emu_cur_hc->nthreads << " in CTA rank " << r.rank
            << " is .cta-scoped and does not reach CTA rank " << eg_emu_rank;
    } else if (!wait_cluster) {
#ifndef EG_EMU_PERMISSIVE_SCOPES
        oss << "the wait is .cta-scoped and does not include the .release.cluster arrive of CTA rank " << r.rank;
#else
        return true;
#endif
    } else {
        return true;
    }
    if (why) *why = oss.str();
    return false;
}

// eg_emu_hb_drop keeps an edge the qualifiers dropped, to explain a race
// it would have prevented; only the most recent ones are kept.
inline void eg_emu_hb_drop(const eg_emu_vc& vc, const std::string& why) {
    if (eg_emu_hb_dropped.size() >= 64) eg_emu_hb_dropped.erase(eg_emu_hb_dropped.begin());
    eg_emu_hb_dropped.push_back({vc, why});
}

// eg_emu_hb_join_releases joins the arrivals of rs that synchronize with an
// acquire at wait_scope, and keeps the others to explain races.
inline void eg_emu_hb_join_releases(eg_emu_vc* c, const std::vector<eg_emu_mbar_release>& rs, unsigned wait_scope) {
    for (const eg_emu_mbar_release& r : rs) {
        std::string why;
        if (eg_emu_hb_synchronizes(r, wait_scope, &why)) c->join(r.vc);
        else eg_emu_hb_drop(r.vc, why);
    }
}

// eg_emu_hb_mbar_acquire is a satisfied wait with qualifiers sem on phase
// of the mbarrier at bar in block b: an acquire joins the phase's release
// clock into the current thread's clock, and a .relaxed wait keeps it for a
// later fence.acq_rel.
inline void eg_emu_hb_mbar_acquire(eg_emu_block* b, const void* bar, int64_t phase, unsigned sem = 0) {
    eg_emu_hazard_cluster* hc = eg_emu_cur_hc;
    eg_emu_hazard_block* hb = hc ? hc->block_of(b) : nullptr;
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!hb || !c) return;
    eg_emu_count(eg_emu_cov_mbar_wait);
    std::lock_guard<std::mutex> l(hb->mbar_mu);
    auto it = hb->mbar_rel.find({bar, phase});
    if (it == hb->mbar_rel.end()) return;
    std::vector<eg_emu_mbar_release> rs;
    for (const eg_emu_mbar_release& r : it->second.rel) {
        if (r.agent && it->second.tx_issued > it->second.tx_expected) {
            std::ostringstream oss;
            oss << "the mbarrier phase expects " << it->second.tx_expected << " tx bytes but its bulk copies carry "
                << it->second.tx_issued << ", so one may complete a later phase";
            eg_emu_hb_drop(r.vc, oss.str());
            continue;
        }
        rs.push_back(r);
    }
    if (sem & EG_EMU_RELAXED) {
        for (const eg_emu_mbar_release& r : rs) {
            eg_emu_hb_relaxed_acq.push_back({r, sem & EG_EMU_SCOPE_CLUSTER});
            eg_emu_hb_drop(r.vc, "the wait is .relaxed (no fence.acq_rel after it)");
        }
        return;
    }
    eg_emu_hb_join_releases(c, rs, sem & EG_EMU_SCOPE_CLUSTER);
}

// eg_emu_atomic_synchronizes reports whether the fence that released r
// synchronizes with a fence at fence_scope in the current thread, after
// an atomic read that observed r: both fences must include both threads.
inline bool eg_emu_atomic_synchronizes(const eg_emu_atomic_release& r, unsigned fence_scope, std::string* why) {
    if (r.rank == eg_emu_rank || ((r.scope & fence_scope) & EG_EMU_SCOPE_CLUSTER)) return true;
    std::ostringstream oss;
    oss << "an atomic read observed a fenced atomic write by thread " << r.gid % eg_emu_cur_hc->nthreads
        << " of CTA rank " << r.rank << ", but ";
    if (!(r.scope & EG_EMU_SCOPE_CLUSTER))
        oss << "that thread's fence is .cta-scoped and does not reach CTA rank " << eg_emu_rank;
    else
        oss << "the fence after the read is .cta-scoped and does not reach CTA rank " << r.rank;
    if (why) *why = oss.str();
    return false;
}

// eg_emu_atomic_order_locked applies an atomic of bytes at ptr to the
// release clocks, under eg_emu_hazard_atomic_mu with the atomic itself. Every
// atomic function reads: it keeps the location's clocks for the thread's
// next fence (PTX acquire pattern 3). One that writes ends other atomic
// locations it overlaps and, after a fence, releases the fence's clock
// (release pattern 3); being a read-modify-write, it keeps the clocks of
// the writes it follows (observation order).
inline void eg_emu_atomic_order_locked(const void* ptr, size_t bytes, bool write) {
    eg_emu_hazard_cluster* hc = eg_emu_cur_hc;
    if (!hc || !eg_emu_cur_vc() || bytes == 0) return;
    const std::pair<uintptr_t, size_t> key{reinterpret_cast<uintptr_t>(ptr), bytes};
    if (auto it = hc->atomic_rel.find(key); it != hc->atomic_rel.end()) {
        for (const eg_emu_atomic_release& r : it->second) {
            auto same = [&](const eg_emu_atomic_release& a) { return a.gid == r.gid && a.scope == r.scope; };
            auto acq = std::find_if(eg_emu_hb_atomic_acq.begin(), eg_emu_hb_atomic_acq.end(), same);
            if (acq == eg_emu_hb_atomic_acq.end()) eg_emu_hb_atomic_acq.push_back(r);
            else acq->vc.join(r.vc);
        }
    }
    if (!write) return;
    eg_emu_atomic_rel_clear_locked(hc, key.first, bytes, key);
    if (!eg_emu_hb_fence_rel_valid) return;
    auto& rs = hc->atomic_rel[key];
    if (rs.empty()) ++hc->atomic_n;
    for (eg_emu_atomic_release& r : rs) {
        if (r.gid == eg_emu_gid && r.scope == eg_emu_hb_fence_rel_scope) {
            r.vc.join(eg_emu_hb_fence_rel);
            return;
        }
    }
    eg_emu_atomic_release r;
    r.vc = eg_emu_hb_fence_rel;
    r.gid = eg_emu_gid;
    r.rank = eg_emu_rank;
    r.scope = eg_emu_hb_fence_rel_scope;
    rs.push_back(std::move(r));
}

// eg_emu_hazard_fence_acq_rel is fence.acq_rel at scope: the relaxed waits
// before it become acquires, and the relaxed arrives after it release the
// clock it publishes. Each promoted operation keeps the narrower of its own
// scope and the fence's, as both must include the other thread. So do the
// release clocks that atomic reads before it observed; one it does not
// reach stays for a later fence that does.
inline void eg_emu_hazard_fence_acq_rel(unsigned scope) {
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!c) return;
    std::vector<std::pair<eg_emu_mbar_release, unsigned>> rs;
    rs.swap(eg_emu_hb_relaxed_acq);
    for (const auto& [r, wait_scope] : rs) eg_emu_hb_join_releases(c, {r}, wait_scope & scope & EG_EMU_SCOPE_CLUSTER);
    for (auto it = eg_emu_hb_atomic_acq.begin(); it != eg_emu_hb_atomic_acq.end();) {
        std::string why;
        if (eg_emu_atomic_synchronizes(*it, scope, &why)) {
            c->join(it->vc);
            it = eg_emu_hb_atomic_acq.erase(it);
        } else {
            eg_emu_hb_drop(it->vc, why);
            ++it;
        }
    }
    eg_emu_hb_fence_rel = *c;
    eg_emu_hb_fence_rel_valid = true;
    eg_emu_hb_fence_rel_scope = scope & EG_EMU_SCOPE_CLUSTER;
    eg_emu_hb_tick();
}

// eg_emu_hb_arrive_release records an arrive with qualifiers sem on the
// current phase of the mbarrier at bar in block b. A .relaxed arrive after
// a fence.acq_rel releases the fence's clock at the narrower of the two
// scopes.
inline void eg_emu_hb_arrive_release(eg_emu_block* b, uint64_t* bar, unsigned sem, uint32_t tx, const char* op) {
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!c) return;
    const int64_t phase = eg_emu_mbar_get(b, bar, op).phase;
    if (tx) eg_emu_hb_mbar_tx(b, bar, phase, tx, 0);
    if ((sem & EG_EMU_RELAXED) && eg_emu_hb_fence_rel_valid)
        eg_emu_hb_mbar_release(b, bar, phase, eg_emu_hb_fence_rel, eg_emu_hb_fence_rel_scope & sem & EG_EMU_SCOPE_CLUSTER);
    else
        eg_emu_hb_mbar_release(b, bar, phase, *c, sem);
    eg_emu_hb_tick();
}

inline uint64_t eg_emu_hb_arrive_at(uint64_t* bar, uint32_t count, uint32_t tx, bool drop, bool no_complete,
                                    bool remote, const char* op, unsigned sem = 0) {
    eg_emu_block* b = eg_emu_mbar_owner(bar, remote, op);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_count(eg_emu_cov_mbar_arrive);
    if (eg_emu_cur_vc()) {
        eg_emu_mbar_check_live(b, bar, op);
        eg_emu_hb_arrive_release(b, bar, sem, tx, op);
    }
    return eg_emu_mbar_arrive_on(b, bar, count, tx, drop, no_complete, op);
}

inline uint64_t eg_emu_hazard_mbar_arrive(uint64_t* bar, uint32_t count = 1) {
    return eg_emu_hb_arrive_at(bar, count, 0, false, false, false, "eg_emu_mbar_arrive");
}
inline uint64_t eg_emu_hazard_mbar_arrive_expect_tx(uint64_t* bar, uint32_t tx) {
    return eg_emu_hb_arrive_at(bar, 1, tx, false, false, false, "eg_emu_mbar_arrive_expect_tx");
}
inline uint64_t eg_emu_hazard_mbar_arrive_no_complete(uint64_t* bar, uint32_t count) {
    return eg_emu_hb_arrive_at(bar, count, 0, false, true, false, "eg_emu_mbar_arrive_no_complete");
}
inline uint64_t eg_emu_hazard_mbar_arrive_drop(uint64_t* bar, uint32_t count = 1) {
    return eg_emu_hb_arrive_at(bar, count, 0, true, false, false, "eg_emu_mbar_arrive_drop");
}
inline uint64_t eg_emu_hazard_mbar_arrive_drop_expect_tx(uint64_t* bar, uint32_t tx) {
    return eg_emu_hb_arrive_at(bar, 1, tx, true, false, false, "eg_emu_mbar_arrive_drop_expect_tx");
}
inline uint64_t eg_emu_hazard_mbar_arrive_drop_no_complete(uint64_t* bar, uint32_t count) {
    return eg_emu_hb_arrive_at(bar, count, 0, true, true, false, "eg_emu_mbar_arrive_drop_no_complete");
}
inline void eg_emu_hazard_mbar_arrive_cluster(uint64_t* bar, uint32_t count = 1) {
    eg_emu_hb_arrive_at(bar, count, 0, false, false, true, "eg_emu_mbar_arrive_cluster", EG_EMU_SCOPE_CLUSTER);
}
inline void eg_emu_hazard_mbar_arrive_expect_tx_cluster(uint64_t* bar, uint32_t tx) {
    eg_emu_hb_arrive_at(bar, 1, tx, false, false, true, "eg_emu_mbar_arrive_expect_tx_cluster", EG_EMU_SCOPE_CLUSTER);
}
inline void eg_emu_hazard_mbar_arrive_drop_cluster(uint64_t* bar, uint32_t count = 1) {
    eg_emu_hb_arrive_at(bar, count, 0, true, false, true, "eg_emu_mbar_arrive_drop_cluster", EG_EMU_SCOPE_CLUSTER);
}
// eg_emu_hazard_mbar_arrive_multicast_sem arrives on the mbarrier at bar's
// offset in each CTA of cta_mask, a release at sem's scope in each.
inline void eg_emu_hazard_mbar_arrive_multicast_sem(uint64_t* bar, uint32_t count, uint32_t cta_mask, unsigned sem) {
    const char* op = "eg_emu_mbar_arrive_multicast";
    eg_emu_cta_mask(cta_mask, op);
    eg_emu_vc* c = eg_emu_cur_vc();
    for (int r = 0; r < 32; ++r)
        if (cta_mask >> r & 1) {
            uint64_t* p = (uint64_t*)eg_emu_shared_at(bar, r, op);
            eg_emu_block* b = eg_emu_cur_cluster->blocks[r];
            std::lock_guard<std::mutex> lock(b->bar_mu);
            if (c) eg_emu_hb_mbar_release(b, p, eg_emu_mbar_get(b, p, op).phase, *c, sem);
            eg_emu_mbar_arrive_on(b, p, count, 0, false, false, op);
        }
    eg_emu_hb_tick();
}

// eg_emu_hazard_mbar_arrive_multicast is
// mbarrier.arrive.release.cta.shared::cluster.multicast::cluster, as
// MBarrierForms records it: at .cta scope it orders no other CTA's wait.
inline void eg_emu_hazard_mbar_arrive_multicast(uint64_t* bar, uint32_t count, uint32_t cta_mask) {
    eg_emu_hazard_mbar_arrive_multicast_sem(bar, count, cta_mask, 0);
}

inline uint64_t eg_emu_hazard_mbar_arrive_sem(uint64_t* bar, uint32_t count, unsigned sem) {
    return eg_emu_hb_arrive_at(bar, count, 0, false, false, false, "eg_emu_mbar_arrive_sem", sem);
}
inline uint64_t eg_emu_hazard_mbar_arrive_expect_tx_sem(uint64_t* bar, uint32_t tx, unsigned sem) {
    return eg_emu_hb_arrive_at(bar, 1, tx, false, false, false, "eg_emu_mbar_arrive_expect_tx_sem", sem);
}
inline void eg_emu_hazard_mbar_arrive_cluster_sem(uint64_t* bar, uint32_t count, unsigned sem) {
    eg_emu_hb_arrive_at(bar, count, 0, false, false, true, "eg_emu_mbar_arrive_cluster_sem", sem);
}

// eg_emu_hb_tx_at adds delta to the expected tx bytes of the current phase
// of the mbarrier at bar, as mbarrier.expect_tx (delta > 0) or
// mbarrier.complete_tx (delta < 0) does.
inline void eg_emu_hb_tx_at(uint64_t* bar, int64_t delta, const char* op) {
    if (!eg_emu_cur_vc()) return;
    eg_emu_block* b = eg_emu_mbar_owner(bar, true, op);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_hb_mbar_tx(b, bar, eg_emu_mbar_get(b, bar, op).phase, delta, 0);
}

inline void eg_emu_hazard_mbar_expect_tx(uint64_t* bar, uint32_t tx) {
    eg_emu_hb_tx_at(bar, tx, "eg_emu_mbar_expect_tx");
    eg_emu_mbar_expect_tx(bar, tx);
}

inline void eg_emu_hazard_mbar_complete_tx(uint64_t* bar, uint32_t tx) {
    eg_emu_hb_tx_at(bar, -(int64_t)tx, "eg_emu_mbar_complete_tx");
    eg_emu_mbar_complete_tx(bar, tx);
}

inline void eg_emu_hazard_mbar_init(uint64_t* bar, int count) {
    eg_emu_mbar_init(bar, count);
    eg_emu_hazard_cluster* hc = eg_emu_cur_hc;
    eg_emu_hazard_block* hb = hc ? hc->block_of(eg_emu_mbar_owner(bar, false, "eg_emu_mbar_init")) : nullptr;
    if (!hb) return;
    std::lock_guard<std::mutex> l(hb->mbar_mu);
    auto lo = hb->mbar_rel.lower_bound({bar, INT64_MIN});
    while (lo != hb->mbar_rel.end() && lo->first.first == bar) lo = hb->mbar_rel.erase(lo);
}

// eg_emu_hb_wait_target returns the block holding the mbarrier at bar and
// the phase a wait with phase_parity (state < 0) or with a state token
// names, as the emulated wait computes it.
inline std::pair<eg_emu_block*, int64_t> eg_emu_hb_wait_target(uint64_t* bar, int phase_parity, uint64_t state,
                                                               bool use_state, const char* op) {
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, op);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    if (use_state) return {b, eg_emu_mbar_token_phase(m, state, bar, op)};
    return {b, eg_emu_mbar_parity_phase(m, phase_parity, op)};
}

inline void eg_emu_hazard_mbar_wait(uint64_t* bar, int phase_parity) {
    auto [b, p] = eg_emu_hb_wait_target(bar, phase_parity, 0, false, "eg_emu_mbar_wait");
    eg_emu_mbar_wait(bar, phase_parity);
    eg_emu_hb_mbar_acquire(b, bar, p);
}

inline bool eg_emu_hazard_mbar_test_wait(uint64_t* bar, int phase_parity) {
    auto [b, p] = eg_emu_hb_wait_target(bar, phase_parity, 0, false, "eg_emu_mbar_test_wait");
    bool ok = eg_emu_mbar_test_wait(bar, phase_parity);
    if (ok) eg_emu_hb_mbar_acquire(b, bar, p);
    return ok;
}

inline void eg_emu_hazard_mbar_wait_state(uint64_t* bar, uint64_t state) {
    auto [b, p] = eg_emu_hb_wait_target(bar, 0, state, true, "eg_emu_mbar_wait_state");
    eg_emu_mbar_wait_state(bar, state);
    eg_emu_hb_mbar_acquire(b, bar, p);
}

inline bool eg_emu_hazard_mbar_try_wait(uint64_t* bar, int phase_parity, uint32_t time_hint_ns = 0) {
    auto [b, p] = eg_emu_hb_wait_target(bar, phase_parity, 0, false, "eg_emu_mbar_try_wait");
    bool ok = eg_emu_mbar_try_wait(bar, phase_parity, time_hint_ns);
    if (ok) eg_emu_hb_mbar_acquire(b, bar, p);
    return ok;
}

inline bool eg_emu_hazard_mbar_try_wait_state(uint64_t* bar, uint64_t state, uint32_t time_hint_ns = 0) {
    auto [b, p] = eg_emu_hb_wait_target(bar, 0, state, true, "eg_emu_mbar_try_wait_state");
    bool ok = eg_emu_mbar_try_wait_state(bar, state, time_hint_ns);
    if (ok) eg_emu_hb_mbar_acquire(b, bar, p);
    return ok;
}

inline bool eg_emu_hazard_mbar_test_wait_state(uint64_t* bar, uint64_t state) {
    auto [b, p] = eg_emu_hb_wait_target(bar, 0, state, true, "eg_emu_mbar_test_wait_state");
    bool ok = eg_emu_mbar_test_wait_state(bar, state);
    if (ok) eg_emu_hb_mbar_acquire(b, bar, p);
    return ok;
}

inline void eg_emu_hazard_mbar_wait_sem(uint64_t* bar, int phase_parity, unsigned sem) {
    auto [b, p] = eg_emu_hb_wait_target(bar, phase_parity, 0, false, "eg_emu_mbar_wait_sem");
    eg_emu_mbar_wait(bar, phase_parity);
    eg_emu_hb_mbar_acquire(b, bar, p, sem);
}

inline bool eg_emu_hazard_mbar_try_wait_sem(uint64_t* bar, int phase_parity, unsigned sem) {
    auto [b, p] = eg_emu_hb_wait_target(bar, phase_parity, 0, false, "eg_emu_mbar_try_wait_sem");
    bool ok = eg_emu_mbar_try_wait(bar, phase_parity);
    if (ok) eg_emu_hb_mbar_acquire(b, bar, p, sem);
    return ok;
}

inline bool eg_emu_hazard_mbar_test_wait_sem(uint64_t* bar, int phase_parity, unsigned sem) {
    auto [b, p] = eg_emu_hb_wait_target(bar, phase_parity, 0, false, "eg_emu_mbar_test_wait_sem");
    bool ok = eg_emu_mbar_test_wait(bar, phase_parity);
    if (ok) eg_emu_hb_mbar_acquire(b, bar, p, sem);
    return ok;
}

inline void eg_emu_mbarrier_init(uint64_t* bar, int count) { eg_emu_hazard_mbar_init(bar, count); }
inline void eg_emu_mbarrier_arrive(uint64_t* bar) { eg_emu_hazard_mbar_arrive(bar); }
inline void eg_emu_mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx) { eg_emu_hazard_mbar_arrive_expect_tx(bar, tx); }
inline void eg_emu_mbarrier_wait(uint64_t* bar, int phase_parity) { eg_emu_hazard_mbar_wait(bar, phase_parity); }
inline bool eg_emu_mbarrier_try_wait(uint64_t* bar, int phase_parity) { return eg_emu_hazard_mbar_test_wait(bar, phase_parity); }
inline bool eg_emu_mbarrier_test_wait(uint64_t* bar, int phase_parity) { return eg_emu_hazard_mbar_test_wait(bar, phase_parity); }

// --- 4. Cluster barriers and DSMEM tracking --------------------------------

inline bool eg_emu_cluster_ready_locked(eg_emu_hazard_cluster* hc) {
    for (int r = 0; r < hc->cluster_size; ++r) {
        eg_emu_hazard_block* hb = hc->blocks[r];
        if (!hb || !hb->block) continue;
        eg_emu_block* b = hb->block;
        const int live = b->live_threads;
        if (live <= 0) continue;
        if (hc->waiting_threads[r] == 0) return false;
        const int blocked = hc->waiting_threads[r] + b->waiting_sync + b->waiting_named +
                            b->waiting_mbar + b->warp_stalled.load();
        if (blocked < live) return false;
    }
    return true;
}

// eg_emu_hb_cluster_release completes a cluster barrier: every waiting
// thread joins the clocks the waiting threads published at their
// cluster_arrive. The caller holds hc->mu.
inline void eg_emu_hb_cluster_release(eg_emu_hazard_cluster* hc) {
    eg_emu_vc j;
    for (int g : hc->cluster_waiters) j.join(hc->cluster_snap[g]);
    for (int g : hc->cluster_waiters) {
        hc->vc[g].join(j);
        ++hc->vc[g].t[g];
    }
    hc->cluster_waiters.clear();
}

// eg_emu_cluster_passed counts the cluster barriers the current thread has
// completed. Every live thread of the cluster takes part in each, so once
// it is nonzero every peer CTA has started.
inline thread_local int eg_emu_cluster_passed = 0;

inline void eg_emu_cluster_arrive() {
    if (!eg_emu_cur_hc) return;
    std::lock_guard<std::mutex> lock(eg_emu_cur_hc->mu);
    ++eg_emu_cur_hc->arrive_count[eg_emu_rank];
    eg_emu_cur_hc->cluster_snap[eg_emu_gid] = eg_emu_cur_hc->vc[eg_emu_gid];
    ++eg_emu_cur_hc->vc[eg_emu_gid].t[eg_emu_gid];
}

inline void eg_emu_cluster_wait() {
    if (!eg_emu_cur_cluster || !eg_emu_cur_hc) {
        std::fprintf(stderr, "cudahostemu: cluster_wait outside cluster\n");
        std::fflush(stderr);
        std::_Exit(3);
    }
    eg_emu_hazard_cluster* hc = eg_emu_cur_hc;
    eg_emu_block* b = eg_emu_cur_block;
    b->cluster_stalled.fetch_add(1);
    eg_emu_wake_delayers();
    {
        std::unique_lock<std::mutex> lock(hc->mu);
        if (hc->waiting_threads[eg_emu_rank] == 0) {
            ++hc->wait_count[eg_emu_rank];
        }
        ++hc->waiting_threads[eg_emu_rank];
        hc->cluster_waiters.push_back(eg_emu_gid);
        eg_emu_count(eg_emu_cov_cluster_barrier);
        const unsigned g = hc->gen;
        if (eg_emu_cluster_ready_locked(hc)) {
            hc->accesses_since_wait.clear();
            for (int r = 0; r < hc->cluster_size; ++r) {
                hc->waiting_threads[r] = 0;
                if (hc->blocks[r]) {
                    hc->blocks[r]->check_wgmma_uniformity("cluster_wait");
                }
            }
            eg_emu_hb_cluster_release(hc);
            ++hc->gen;
            hc->cv.notify_all();
        } else {
            hc->cv.wait(lock, [&] { return hc->gen != g; });
        }
    }
    ++eg_emu_cluster_passed;
    b->cluster_stalled.fetch_sub(1);
}

inline void eg_emu_cluster_reset_wait() {
    if (!eg_emu_cur_hc) return;
    std::lock_guard<std::mutex> lock(eg_emu_cur_hc->mu);
    eg_emu_cur_hc->wait_count[eg_emu_rank] = 0;
}

inline void eg_emu_hazard_cluster_sync() {
    eg_emu_cluster_arrive();
    eg_emu_cluster_wait();
}

template <typename T>
inline T* eg_emu_hazard_map_shared_rank(T* p, int r) {
    T* mapped = cooperative_groups::this_cluster().map_shared_rank(p, r);
    eg_emu_hazard_cluster* hc = eg_emu_cur_hc;
    eg_emu_hazard_block* hb = eg_emu_cur_hb;
    if (hc && hb && r != eg_emu_rank) {
        const int off = hb->offset_of(p);
        std::lock_guard<std::mutex> lock(hc->mu);
        if (eg_emu_cluster_passed == 0) {
            std::ostringstream oss;
            oss << "CTA " << hb->cta_id << " (rank " << eg_emu_rank << ", thread " << eg_emu_tid
                << ") mapped peer CTA rank " << r << " shared memory at offset " << off
                << " before cluster_wait (wait_count=" << hc->wait_count[eg_emu_rank]
                << ", peer_wait_count=" << hc->wait_count[r]
                << ", peer_exited=" << (hc->exited[r] ? 1 : 0) << ")";
            eg_emu_record_hazard("dsmem_before_cluster_wait", hb->cta_id, eg_emu_tid, r, off, oss.str());
        } else {
            hc->accesses_since_wait.push_back({hb->cta_id, eg_emu_rank, eg_emu_tid, r, off, hc->wait_count[r]});
        }
    }
    return mapped;
}

template <typename T>
inline eg_emu_smem_ptr<T> eg_emu_hazard_map_shared_rank(eg_emu_smem_ptr<T> p, int r) {
    return eg_emu_smem_ptr<T>(eg_emu_hazard_map_shared_rank(p.get(), r));
}

namespace eg_emu_hazard_cg {
struct cluster_group {
    void sync() const { eg_emu_hazard_cluster_sync(); }
    void arrive() const { eg_emu_cluster_arrive(); }
    void wait() const { eg_emu_cluster_wait(); }
    unsigned block_rank() const { return static_cast<unsigned>(eg_emu_rank); }
    unsigned num_blocks() const { return static_cast<unsigned>(eg_emu_cur_cluster->blocks.size()); }
    template <class T>
    T* map_shared_rank(T* p, int r) const {
        return eg_emu_hazard_map_shared_rank(p, r);
    }
    template <class T>
    eg_emu_smem_ptr<T> map_shared_rank(eg_emu_smem_ptr<T> p, int r) const {
        return eg_emu_hazard_map_shared_rank(p, r);
    }
};
inline cluster_group this_cluster() { return {}; }
struct thread_block {
    void sync() const { eg_emu_hazard_syncthreads(); }
};
inline thread_block this_thread_block() { return {}; }
}  // namespace eg_emu_hazard_cg

// --- Asynchronous copies ----------------------------------------------------
//
// A copy's write to shared memory belongs to a copy agent, not to the
// issuing thread. It is checked at the issue with the issuer's clock, so it
// races with accesses the issuer is not ordered after, and stamped with
// the agent's epoch, so the issuer is not ordered after it by program order.
// cp.async's agent is ordered before its issuer by cp.async.wait_group;
// a bulk copy's agent is ordered before any thread that observes the
// completion of the mbarrier phase the copy completes.

inline thread_local std::map<uint64_t, uint32_t> eg_emu_agent_ticks;
inline thread_local std::vector<uint32_t> eg_emu_hb_cp_groups;  // newest cp.async tick of each committed group
inline thread_local uint32_t eg_emu_hb_cp_uncommitted = 0;

inline uint64_t eg_emu_hb_cp_agent() { return eg_emu_agent_async | eg_emu_agent_cp_async | (uint64_t)eg_emu_gid; }

// Bulk copies in flight at once are unordered with each other, even on
// one mbarrier, so each gets its own agent. An agent is reused for a later
// copy only once the issuer has observed its last write, which orders the
// two; the number of agents is then the most copies a thread has had
// unobserved at once.
inline thread_local std::vector<uint64_t> eg_emu_hb_bulk_agents;

inline uint64_t eg_emu_hb_bulk_agent() {
    eg_emu_vc* c = eg_emu_cur_vc();
    for (uint64_t a : eg_emu_hb_bulk_agents)
        if (eg_emu_agent_ticks[a] <= c->get(a)) return a;
    const uint64_t a = eg_emu_agent_async | ((uint64_t)eg_emu_gid << 32) | eg_emu_hb_bulk_agents.size();
    eg_emu_hb_bulk_agents.push_back(a);
    return a;
}

// eg_emu_hb_copy_write checks and records a copy agent's write of bytes at
// dst, and returns the agent's clock after it.
inline eg_emu_vc eg_emu_hb_copy_write(uint64_t agent, const void* dst, size_t bytes) {
    eg_emu_vc a;
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!c) return a;
    const uint32_t tick = ++eg_emu_agent_ticks[agent];
    eg_emu_vc order = *c;
    order.set(agent, tick);
    eg_emu_epoch me;
    me.agent = agent;
    me.clk = tick;
    me.tid = eg_emu_tid;
    me.rank = eg_emu_rank;
    eg_emu_atomic_rel_clear(dst, bytes);
    eg_emu_hb_access(dst, bytes, true, order, me);
    a.set(agent, tick);
    return a;
}

inline void eg_emu_hazard_cp_async(void* dst, const void* src, int n) {
    if (eg_emu_cur_vc()) {
        const uint64_t agent = eg_emu_hb_cp_agent();
        eg_emu_hb_copy_write(agent, dst, static_cast<size_t>(n));
        eg_emu_hb_cp_uncommitted = eg_emu_agent_ticks[agent];
    }
    eg_emu_cp_async(dst, src, n);
}

inline void eg_emu_hazard_cp_async_commit() {
    const uint32_t prev = eg_emu_hb_cp_groups.empty() ? 0 : eg_emu_hb_cp_groups.back();
    eg_emu_hb_cp_groups.push_back(std::max(prev, eg_emu_hb_cp_uncommitted));
    eg_emu_cp_async_commit();
}

// eg_emu_hazard_cp_async_wait is cp.async.wait_group n: the issuer is
// ordered after the copies of every committed group but the newest n.
inline void eg_emu_hazard_cp_async_wait(int n) {
    eg_emu_count(eg_emu_cov_cp_async_wait);
    const int keep = static_cast<int>(eg_emu_hb_cp_groups.size()) - n;
    if (keep > 0) {
        if (eg_emu_vc* c = eg_emu_cur_vc()) {
            const uint64_t agent = eg_emu_hb_cp_agent();
            c->set(agent, std::max(c->get(agent), eg_emu_hb_cp_groups[keep - 1]));
        }
        eg_emu_hb_cp_groups.erase(eg_emu_hb_cp_groups.begin(), eg_emu_hb_cp_groups.begin() + keep);
    }
    eg_emu_cp_async_wait(n);
}

// eg_emu_hb_bulk_issue records a bulk copy of bytes to dst that completes
// on the mbarrier at bar: the copy agent's write, and its release into the
// phase of bar current at the issue, whose completion the copy signals.
inline void eg_emu_hb_bulk_issue(void* dst, size_t bytes, uint64_t* bar, const char* op) {
    if (!eg_emu_cur_vc()) return;
    eg_emu_block* b = eg_emu_mbar_owner(bar, true, op);
    int64_t phase;
    {
        std::lock_guard<std::mutex> lock(b->bar_mu);
        phase = eg_emu_mbar_get(b, bar, op).phase;
        eg_emu_hb_mbar_tx(b, bar, phase, 0, (int64_t)bytes);
    }
    const eg_emu_vc a = eg_emu_hb_copy_write(eg_emu_hb_bulk_agent(), dst, bytes);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_hb_mbar_release(b, bar, phase, a, 0, true);
}

inline void eg_emu_hazard_cp_async_bulk(void* smem_dst, const void* gmem_src, uint32_t size, uint64_t* bar) {
    eg_emu_hb_bulk_issue(smem_dst, size, bar, "eg_emu_cp_async_bulk");
    eg_emu_cp_async_bulk(smem_dst, gmem_src, size, bar);
}

inline void eg_emu_hazard_cp_async_bulk_tensor_2d(void* smem_dst, const eg_emu_tensor_map* map, int c0, int c1,
                                                  uint64_t* bar) {
    if (map) eg_emu_hb_bulk_issue(smem_dst, (size_t)map->box[0] * map->box[1] * map->elem_bytes, bar,
                                  "eg_emu_cp_async_bulk_tensor_2d");
    eg_emu_cp_async_bulk_tensor_2d(smem_dst, map, c0, c1, bar);
}

inline void eg_emu_hazard_ldmatrix_x4(uint32_t r[4], const void* row, bool trans) {
    eg_emu_smem_read(row, 16);
    eg_emu_ldmatrix_x4(r, row, trans);
}

// eg_emu_hazard_umma_read and eg_emu_hazard_umma_commit are the race
// checker's view of tcgen05.mma and tcgen05.commit, for umma.h to call
// under EG_EMU_HAZARD_CHECK. The tensor core reads an MMA's shared-memory
// operands asynchronously, at any time until the mbarrier arrival of the
// tcgen05.commit that covers it, so the read of n bytes at p belongs to a
// reader agent of the issuing thread, not to the thread. It is checked at
// the issue with the issuer's clock, so it races with a write the issuer
// is not ordered after, and stamped with the agent's epoch, so a later
// write races with it unless the writer observed the completion of a
// commit's phase. The issuer's own later write races with it too: program
// order does not order the issuer after its MMA. MMAs between two commits
// share an agent; as with bulk copies, an agent is reused once the issuer
// has observed its last read.
inline thread_local std::vector<uint64_t> eg_emu_hb_umma_agents;
inline thread_local uint64_t eg_emu_hb_umma_open = 0;  // agent of the uncommitted MMAs, or 0

inline void eg_emu_hazard_umma_read(const void* p, size_t n) {
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!c || !p || n == 0) return;
    if (!eg_emu_hb_umma_open) {
        for (uint64_t a : eg_emu_hb_umma_agents)
            if (eg_emu_agent_ticks[a] <= c->get(a)) {
                eg_emu_hb_umma_open = a;
                break;
            }
        if (!eg_emu_hb_umma_open) {
            eg_emu_hb_umma_open = eg_emu_agent_async | eg_emu_agent_umma | ((uint64_t)eg_emu_gid << 32) |
                                  eg_emu_hb_umma_agents.size();
            eg_emu_hb_umma_agents.push_back(eg_emu_hb_umma_open);
        }
        ++eg_emu_agent_ticks[eg_emu_hb_umma_open];
    }
    const uint64_t agent = eg_emu_hb_umma_open;
    eg_emu_vc order = *c;
    order.set(agent, eg_emu_agent_ticks[agent]);
    eg_emu_epoch me;
    me.agent = agent;
    me.clk = eg_emu_agent_ticks[agent];
    me.tid = eg_emu_tid;
    me.rank = eg_emu_rank;
    eg_emu_hb_access(p, n, false, order, me);
}

// eg_emu_hazard_umma_commit must precede the commit's arrival on bar. It
// releases, on the phase of bar the arrival completes, the issuer's clock
// and the reads of every MMA the issuer has issued: a commit tracks all of
// the thread's earlier tcgen05 operations, including those an earlier
// commit covered.
inline void eg_emu_hazard_umma_commit(uint64_t* bar) {
    const char* op = "tcgen05.commit";
    eg_emu_vc* c = eg_emu_cur_vc();
    if (!c) return;
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, op);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_mbar_check_live(b, bar, op);
    eg_emu_vc rel = *c;
    for (uint64_t a : eg_emu_hb_umma_agents) rel.set(a, eg_emu_agent_ticks[a]);
    eg_emu_hb_umma_open = 0;
    eg_emu_hb_mbar_release(b, bar, eg_emu_mbar_get(b, bar, op).phase, rel);
    eg_emu_hb_tick();
}

// --- 5. WGMMA warpgroup divergence tracking (C7519 detector) ---------------

inline void eg_emu_wgmma_record_op() {
    if (eg_emu_cur_hb) {
        eg_emu_cur_hb->record_wgmma_step(eg_emu_tid);
    }
}

inline void eg_emu_hazard_wgmma_fence() {
    eg_emu_wgmma_record_op();
    eg_emu_wgmma_fence();
}

inline void eg_emu_hazard_wgmma_commit() {
    eg_emu_wgmma_record_op();
    eg_emu_wgmma_commit();
}

inline void eg_emu_hazard_wgmma_wait(int n = 0) {
    eg_emu_wgmma_record_op();
    eg_emu_wgmma_wait(n);
}

inline void eg_emu_wgmma_Fence() { eg_emu_hazard_wgmma_fence(); }
inline void eg_emu_wgmma_commit_group() { eg_emu_hazard_wgmma_commit(); }
inline void eg_emu_wgmma_CommitGroup() { eg_emu_hazard_wgmma_commit(); }
inline void eg_emu_wgmma_wait_group(int n = 0) { eg_emu_hazard_wgmma_wait(n); }
inline void eg_emu_wgmma_WaitGroup(int n = 0) { eg_emu_hazard_wgmma_wait(n); }

inline void eg_emu_hazard_wgmma_bf16(float* d, uint64_t da, uint64_t db, int n = 64, int trans_a = 0, int trans_b = 0, int scale_d = 1) {
    eg_emu_wgmma_record_op();
    if (d) eg_emu_wgmma_bf16(d, da, db, n, trans_a, trans_b, scale_d);
}

inline void eg_emu_hazard_wgmma_f16(float* d, uint64_t da, uint64_t db, int n = 64, int trans_a = 0, int trans_b = 0, int scale_d = 1) {
    eg_emu_wgmma_record_op();
    if (d) eg_emu_wgmma_f16(d, da, db, n, trans_a, trans_b, scale_d);
}

inline void eg_emu_hazard_wgmma_e4m3(float* d, uint64_t da, uint64_t db, int n = 64, int scale_d = 1) {
    eg_emu_wgmma_record_op();
    if (d) eg_emu_wgmma_e4m3(d, da, db, n, scale_d);
}

inline void eg_emu_hazard_wgmma_rs_bf16(float* d, const uint32_t a[4], uint64_t db, int n = 64, int trans_b = 0, int scale_d = 1) {
    eg_emu_wgmma_record_op();
    if (d && a) eg_emu_wgmma_rs_bf16(d, a, db, n, trans_b, scale_d);
}

inline void eg_emu_hazard_wgmma_rs_f16(float* d, const uint32_t a[4], uint64_t db, int n = 64, int trans_b = 0, int scale_d = 1) {
    eg_emu_wgmma_record_op();
    if (d && a) eg_emu_wgmma_rs_f16(d, a, db, n, trans_b, scale_d);
}

inline void eg_emu_hazard_wgmma_rs_e4m3(float* d, const uint32_t a[4], uint64_t db, int n = 64, int scale_d = 1) {
    eg_emu_wgmma_record_op();
    if (d && a) eg_emu_wgmma_rs_e4m3(d, a, db, n, scale_d);
}

template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_hazard_wgmma_bf16(float* d, Ptr a, uint64_t db, int n = 64, int trans_b = 0, int scale_d = 1) {
    eg_emu_hazard_wgmma_rs_bf16(d, a, db, n, trans_b, scale_d);
}

template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_hazard_wgmma_f16(float* d, Ptr a, uint64_t db, int n = 64, int trans_b = 0, int scale_d = 1) {
    eg_emu_hazard_wgmma_rs_f16(d, a, db, n, trans_b, scale_d);
}

template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_hazard_wgmma_e4m3(float* d, Ptr a, uint64_t db, int n = 64, int scale_d = 1) {
    eg_emu_hazard_wgmma_rs_e4m3(d, a, db, n, scale_d);
}

// Explicit m64n64k16 / m64n64k32 helpers (accepting 0 args or descriptor/register args).
inline void eg_emu_wgmma_m64n64k16_f16() { eg_emu_wgmma_record_op(); }
inline void eg_emu_wgmma_m64n64k16_f16(float* d, uint64_t da, uint64_t db, int trans_a = 0, int trans_b = 0, int scale_d = 1) {
    eg_emu_hazard_wgmma_f16(d, da, db, 64, trans_a, trans_b, scale_d);
}
template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_wgmma_m64n64k16_f16(float* d, Ptr a, uint64_t db, int trans_b = 0, int scale_d = 1) {
    eg_emu_hazard_wgmma_rs_f16(d, a, db, 64, trans_b, scale_d);
}

inline void eg_emu_wgmma_m64n64k16_bf16() { eg_emu_wgmma_record_op(); }
inline void eg_emu_wgmma_m64n64k16_bf16(float* d, uint64_t da, uint64_t db, int trans_a = 0, int trans_b = 0, int scale_d = 1) {
    eg_emu_hazard_wgmma_bf16(d, da, db, 64, trans_a, trans_b, scale_d);
}
template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_wgmma_m64n64k16_bf16(float* d, Ptr a, uint64_t db, int trans_b = 0, int scale_d = 1) {
    eg_emu_hazard_wgmma_rs_bf16(d, a, db, 64, trans_b, scale_d);
}

inline void eg_emu_wgmma_m64n64k16_e4m3() { eg_emu_wgmma_record_op(); }
inline void eg_emu_wgmma_m64n64k16_e4m3(float* d, uint64_t da, uint64_t db, int scale_d = 1) {
    eg_emu_hazard_wgmma_e4m3(d, da, db, 64, scale_d);
}
template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_wgmma_m64n64k16_e4m3(float* d, Ptr a, uint64_t db, int scale_d = 1) {
    eg_emu_hazard_wgmma_rs_e4m3(d, a, db, 64, scale_d);
}

inline void eg_emu_wgmma_m64n64k32_e4m3() { eg_emu_wgmma_record_op(); }
inline void eg_emu_wgmma_m64n64k32_e4m3(float* d, uint64_t da, uint64_t db, int scale_d = 1) {
    eg_emu_hazard_wgmma_e4m3(d, da, db, 64, scale_d);
}
template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_wgmma_m64n64k32_e4m3(float* d, Ptr a, uint64_t db, int scale_d = 1) {
    eg_emu_hazard_wgmma_rs_e4m3(d, a, db, 64, scale_d);
}

// --- 6. Hazard-aware kernel runner -----------------------------------------

template <typename F>
void eg_emu_hazard_run(dim3 grid, dim3 block, size_t smem, int cluster, F body) {
    eg_emu_last_grid = grid;
    const long n = static_cast<long>(block.x) * block.y * block.z;
    if (n <= 0 || n > 1024 || grid.x == 0 || grid.y == 0 || grid.z == 0 ||
        cluster < 1 || cluster > 16 || grid.x % cluster != 0) {
        eg_emu_fail(cudaErrorInvalidConfiguration);
        return;
    }
    gridDim = grid;
    blockDim = block;
    const size_t alloc_smem = std::max<size_t>(smem, 65536) + 16;
    for (unsigned bz = 0; bz < grid.z; ++bz)
    for (unsigned by = 0; by < grid.y; ++by)
    for (unsigned cx = 0; cx < grid.x; cx += cluster) {
        std::memset(eg_emu_shared_start, eg_emu_smem_fill, eg_emu_shared_end - eg_emu_shared_start);
        if (n * cluster > eg_emu_hb_max_threads) {
            std::fprintf(stderr, "cudahostemu: hazard check of a %ld-thread cluster: happens-before clocks support at most %d threads\n",
                         n * cluster, eg_emu_hb_max_threads);
            std::fflush(stderr);
            std::_Exit(3);
        }
        eg_emu_cluster cl(static_cast<int>(n * cluster));
        eg_emu_hazard_cluster hc(cluster, static_cast<int>(n));
        std::vector<std::unique_ptr<eg_emu_block>> blocks;
        std::vector<std::unique_ptr<eg_emu_hazard_block>> hblocks;
        for (int r = 0; r < cluster; ++r) {
            blocks.emplace_back(new eg_emu_block(static_cast<int>(n)));
            eg_emu_block& b = *blocks.back();
            b.smem.assign(alloc_smem, eg_emu_smem_fill);
            for (int w = 0; w * 32 < n; ++w) {
                b.warps.emplace_back(new eg_emu_warp(std::min(32, static_cast<int>(n) - 32 * w)));
                b.warps.back()->stalled = &b.warp_stalled;
            }
            cl.blocks.push_back(&b);
            const int cta_id = static_cast<int>((bz * grid.y + by) * grid.x + cx + r);
            hblocks.emplace_back(new eg_emu_hazard_block(&b, cta_id, r, static_cast<int>(n)));
            hc.blocks.push_back(hblocks.back().get());
        }
        std::vector<std::thread> threads;
        for (int r = 0; r < cluster; ++r) {
            for (int i = 0; i < n; ++i) {
                threads.emplace_back([&, r, i] {
                    eg_emu_block& b = *blocks[r];
                    eg_emu_hazard_block& hb = *hblocks[r];
                    threadIdx = dim3(i % block.x, (i / block.x) % block.y, i / (block.x * block.y));
                    blockIdx = dim3(cx + r, by, bz);
                    eg_emu_cur_block = &b;
                    eg_emu_cur_warp = b.warps[i / 32].get();
                    eg_emu_cur_cluster = &cl;
                    eg_emu_lane = i % 32;
                    eg_emu_rank = r;
                    eg_emu_tid = i;
                    eg_emu_gid = r * static_cast<int>(n) + i;
                    eg_emu_cur_hb = &hb;
                    eg_emu_cur_hc = &hc;
                    eg_emu_cp_pending.clear();
                    eg_emu_cp_committed = 0;
                    eg_emu_wg_async = false;
                    eg_emu_wg_pending.clear();
                    eg_emu_wg_accs.clear();
                    eg_emu_wg_committed = 0;

                    body();

                    // Clear any uncommitted/unwaited async wgmma ops so divergent warpgroup
                    // kernels report HazardWGMMADivergence instead of aborting with _Exit(3).
                    eg_emu_wg_pending.clear();
                    eg_emu_wg_accs.clear();

                    eg_emu_cur_warp->drop(eg_emu_lane);
                    int rem_live = 0;
                    {
                        std::lock_guard<std::mutex> lock(b.bar_mu);
                        rem_live = --b.live_threads;
                        if (b.waiting_named + b.waiting_sync >= b.live_threads && b.waiting_named > 0) {
                            eg_emu_release_incomplete_named_barriers(&b, &hb, "thread exit");
                        }
                        if (b.sync_arrived > 0 && b.sync_arrived >= b.live_threads) {
                            hb.check_wgmma_uniformity("__syncthreads");
                            eg_emu_hb_join_all(&hc, hb.sync_parts);
                            eg_emu_sync_release(&b, b.sync_arrived);
                        }
                        eg_emu_release_delayers(&b);
                    }
                    {
                        std::lock_guard<std::mutex> lock(hc.mu);
                        if (rem_live == 0) {
                            hc.exited[r] = true;
                        }
                        if (eg_emu_cluster_ready_locked(&hc)) {
                            bool any_waiting = false;
                            for (int k = 0; k < cluster; ++k) {
                                if (hc.waiting_threads[k] > 0) any_waiting = true;
                            }
                            if (any_waiting) {
                                hc.accesses_since_wait.clear();
                                for (int k = 0; k < cluster; ++k) {
                                    hc.waiting_threads[k] = 0;
                                    if (hc.blocks[k]) {
                                        hc.blocks[k]->check_wgmma_uniformity("cluster_wait");
                                    }
                                }
                                eg_emu_hb_cluster_release(&hc);
                                ++hc.gen;
                                hc.cv.notify_all();
                            }
                        }
                    }
                    cl.bar.arrive_and_drop();
                });
            }
        }
        for (auto& t : threads) t.join();
        for (int r = 0; r < cluster; ++r) {
            hblocks[r]->check_wgmma_uniformity("kernel exit");
        }
        // Check if any CTA accessed peer DSMEM when the peer had fewer cluster_wait synchronizations.
        {
            std::lock_guard<std::mutex> lock(hc.mu);
            for (const auto& acc : hc.accesses_since_wait) {
                if (hc.wait_count[acc.peer_rank] < hc.wait_count[acc.src_rank]) {
                    std::ostringstream oss;
                    oss << "CTA " << acc.src_cta << " accessed peer CTA rank " << acc.peer_rank
                        << " DSMEM at offset " << acc.offset << " after peer exited without matching cluster_wait";
                    eg_emu_record_hazard("dsmem_before_cluster_wait", acc.src_cta, acc.src_tid, acc.peer_rank, acc.offset, oss.str());
                }
            }
        }
    }
    eg_emu_flush_hazards();
}

template <typename K, typename... Args>
void eg_emu_hazard_launch_cluster(dim3 grid, dim3 block, size_t smem, int cluster, K kernel, Args... args) {
    eg_emu_hazard_run(grid, block, smem, cluster, [&] { kernel(args...); });
}

template <typename K, typename... Args>
void eg_emu_hazard_launch(dim3 grid, dim3 block, size_t smem, K kernel, Args... args) {
    if constexpr (std::is_pointer_v<std::decay_t<K>>) {
        const void* p = reinterpret_cast<const void*>(kernel);
        if (eg_emu_cluster_kernels.count(p)) {
            auto it = eg_emu_cluster_sizes.find(p);
            int cluster = (it != eg_emu_cluster_sizes.end()) ? it->second : 8;
            eg_emu_hazard_launch_cluster(grid, block, smem, cluster, kernel, args...);
            return;
        }
    }
    eg_emu_hazard_run(grid, block, smem, 1, [&] { kernel(args...); });
}

template <class F>
void eg_emu_hazard_run_grid(dim3 grid, dim3 block, F kernel) {
    eg_emu_hazard_run(grid, block, 0, 1, kernel);
    eg_emu_check_launch("run_grid");
}

template <class F>
void eg_emu_hazard_run_cluster_grid(dim3 grid, dim3 block, int n, F kernel) {
    eg_emu_hazard_run(grid, block, 0, n, kernel);
    eg_emu_check_launch("run_cluster_grid");
}

// --- 7. Macro redirections for kernel source -------------------------------

inline void eg_emu_syncthreads() { eg_emu_hazard_syncthreads(); }

#define __syncthreads eg_emu_hazard_syncthreads
#define eg_emu_bar_sync eg_emu_hazard_bar_sync
#define bar_sync eg_emu_hazard_bar_sync
#define __syncwarp eg_emu_hazard_syncwarp
#define eg_emu_mbar_init eg_emu_hazard_mbar_init
#define eg_emu_mbar_arrive eg_emu_hazard_mbar_arrive
#define eg_emu_mbar_arrive_expect_tx eg_emu_hazard_mbar_arrive_expect_tx
#define eg_emu_mbar_expect_tx eg_emu_hazard_mbar_expect_tx
#define eg_emu_mbar_complete_tx eg_emu_hazard_mbar_complete_tx
#define eg_emu_mbar_arrive_no_complete eg_emu_hazard_mbar_arrive_no_complete
#define eg_emu_mbar_arrive_drop eg_emu_hazard_mbar_arrive_drop
#define eg_emu_mbar_arrive_drop_expect_tx eg_emu_hazard_mbar_arrive_drop_expect_tx
#define eg_emu_mbar_arrive_drop_no_complete eg_emu_hazard_mbar_arrive_drop_no_complete
#define eg_emu_mbar_arrive_cluster eg_emu_hazard_mbar_arrive_cluster
#define eg_emu_mbar_arrive_expect_tx_cluster eg_emu_hazard_mbar_arrive_expect_tx_cluster
#define eg_emu_mbar_arrive_drop_cluster eg_emu_hazard_mbar_arrive_drop_cluster
#define eg_emu_mbar_arrive_multicast eg_emu_hazard_mbar_arrive_multicast
#define eg_emu_mbar_arrive_sem eg_emu_hazard_mbar_arrive_sem
#define eg_emu_mbar_arrive_expect_tx_sem eg_emu_hazard_mbar_arrive_expect_tx_sem
#define eg_emu_mbar_arrive_cluster_sem eg_emu_hazard_mbar_arrive_cluster_sem
#define eg_emu_mbar_arrive_multicast_sem eg_emu_hazard_mbar_arrive_multicast_sem
#define eg_emu_mbar_wait_sem eg_emu_hazard_mbar_wait_sem
#define eg_emu_mbar_try_wait_sem eg_emu_hazard_mbar_try_wait_sem
#define eg_emu_mbar_test_wait_sem eg_emu_hazard_mbar_test_wait_sem
#define eg_emu_fence_acq_rel eg_emu_hazard_fence_acq_rel
#define eg_emu_mbar_wait eg_emu_hazard_mbar_wait
#define eg_emu_mbar_test_wait eg_emu_hazard_mbar_test_wait
#define eg_emu_mbar_wait_state eg_emu_hazard_mbar_wait_state
#define eg_emu_mbar_try_wait eg_emu_hazard_mbar_try_wait
#define eg_emu_mbar_try_wait_state eg_emu_hazard_mbar_try_wait_state
#define eg_emu_mbar_test_wait_state eg_emu_hazard_mbar_test_wait_state
#define eg_emu_cluster_sync eg_emu_hazard_cluster_sync
#define eg_emu_map_shared_rank eg_emu_hazard_map_shared_rank
#define cooperative_groups eg_emu_hazard_cg
#define eg_emu_cp_async eg_emu_hazard_cp_async
#define eg_emu_cp_async_commit eg_emu_hazard_cp_async_commit
#define eg_emu_cp_async_wait eg_emu_hazard_cp_async_wait
#define eg_emu_cp_async_bulk eg_emu_hazard_cp_async_bulk
#define eg_emu_cp_async_bulk_tensor_2d eg_emu_hazard_cp_async_bulk_tensor_2d
#define eg_emu_ldmatrix_x4 eg_emu_hazard_ldmatrix_x4

#define eg_emu_wgmma_fence eg_emu_hazard_wgmma_fence
#define eg_emu_wgmma_commit eg_emu_hazard_wgmma_commit
#define eg_emu_wgmma_wait eg_emu_hazard_wgmma_wait
#define eg_emu_wgmma_bf16 eg_emu_hazard_wgmma_bf16
#define eg_emu_wgmma_f16 eg_emu_hazard_wgmma_f16
#define eg_emu_wgmma_e4m3 eg_emu_hazard_wgmma_e4m3
#define eg_emu_wgmma_rs_bf16 eg_emu_hazard_wgmma_rs_bf16
#define eg_emu_wgmma_rs_f16 eg_emu_hazard_wgmma_rs_f16
#define eg_emu_wgmma_rs_e4m3 eg_emu_hazard_wgmma_rs_e4m3

#define eg_emu_run eg_emu_hazard_run
#define eg_emu_launch eg_emu_hazard_launch
#define eg_emu_launch_cluster eg_emu_hazard_launch_cluster
#define run_grid eg_emu_hazard_run_grid
#define run_cluster_grid eg_emu_hazard_run_cluster_grid
#undef CUDAHOSTEMU_LAUNCH
#define CUDAHOSTEMU_LAUNCH(kernel, grid, block, smem, stream, ...) eg_emu_hazard_launch(grid, block, smem, kernel __VA_OPT__(,) __VA_ARGS__)

#undef CUDAHOSTEMU_SHARED
#undef MOE8_SHARED
#undef EG_EMU_SHARED
#define CUDAHOSTEMU_SHARED(T, name, dims) eg_emu_smem_ptr<std::remove_extent_t<T dims>> name(reinterpret_cast<std::remove_extent_t<T dims>*>(eg_emu_keyed_shared<T dims>(#name ":" EG_EMU_STR(__LINE__), 0)))
#define MOE8_SHARED(T, name, dims) CUDAHOSTEMU_SHARED(T, name, dims)
#define EG_EMU_SHARED(T, name, dims) eg_emu_smem_ptr<std::remove_extent_t<T dims>> name(reinterpret_cast<std::remove_extent_t<T dims>*>(eg_emu_shared<T dims>(#name ":" EG_EMU_STR(__LINE__))))

// The kernel source's atomics are checked as atomic accesses before they
// run, and atomicCAS after, when it is known whether it wrote;
// eg_emu_smem_atomic ignores those outside shared memory. Each runs under
// eg_emu_hazard_atomic_mu with its update of the release clocks. Its
// operands are the wrapper's arguments, evaluated before it takes the
// lock, as they may call atomic functions too. The parenthesized name
// calls the emulator's function, not the macro.
template <typename Op, typename T, typename... A>
inline auto eg_emu_hazard_atomic(Op op, T* p, A... a) {
    eg_emu_smem_atomic((const void*)p, sizeof(T), true);
    std::lock_guard<std::mutex> lock(eg_emu_hazard_atomic_mu);
    auto old = op(p, a...);
    eg_emu_atomic_order_locked((const void*)p, sizeof(T), true);
    return old;
}

template <typename T, typename C, typename V>
inline T eg_emu_hazard_atomic_cas(T* p, C cmp, V v) {
    T old;
    {
        std::lock_guard<std::mutex> lock(eg_emu_hazard_atomic_mu);
        old = (atomicCAS)(p, static_cast<T>(cmp), static_cast<T>(v));
        eg_emu_atomic_order_locked((const void*)p, sizeof(T), old == static_cast<T>(cmp));
    }
    eg_emu_smem_atomic((const void*)p, sizeof(T), old == static_cast<T>(cmp));
    return old;
}
#define EG_EMU_HAZARD_ATOMIC(f, p, ...) \
    eg_emu_hazard_atomic([](auto* eg_emu_p, auto... eg_emu_a) { return (f)(eg_emu_p, eg_emu_a...); }, (p), __VA_ARGS__)
#define atomicAdd(p, ...) EG_EMU_HAZARD_ATOMIC(atomicAdd, p, __VA_ARGS__)
#define atomicAnd(p, ...) EG_EMU_HAZARD_ATOMIC(atomicAnd, p, __VA_ARGS__)
#define atomicCAS(p, ...) eg_emu_hazard_atomic_cas((p), __VA_ARGS__)
#define atomicExch(p, ...) EG_EMU_HAZARD_ATOMIC(atomicExch, p, __VA_ARGS__)
#define atomicMax(p, ...) EG_EMU_HAZARD_ATOMIC(atomicMax, p, __VA_ARGS__)
#define atomicMin(p, ...) EG_EMU_HAZARD_ATOMIC(atomicMin, p, __VA_ARGS__)
#define atomicOr(p, ...) EG_EMU_HAZARD_ATOMIC(atomicOr, p, __VA_ARGS__)

// __threadfence_block and __threadfence are fence.sc.cta and fence.sc.gpu
// (membar.cta and membar.gl), modelled as fence.acq_rel at those scopes,
// .gpu capped at the cluster: the edges a fence.sc adds beyond that, by
// its total order alone, are left out.
#define __threadfence_block() (eg_emu_hazard_fence_acq_rel(0), (__threadfence_block)())
#define __threadfence() (eg_emu_hazard_fence_acq_rel(EG_EMU_SCOPE_CLUSTER), (__threadfence)())
