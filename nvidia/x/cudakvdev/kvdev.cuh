// kvdev.cuh: device-owned KV metadata (package cudakvdev).
//
// The metadata is an array of 64-bit words laid out by cudakvdev.Config.
// These functions follow cudakvdev.Region's algorithm step for step; the Go
// code is the reference, and its doc comments explain each step.
//
// Every access to a metadata word is morally strong (PTX ISA 9.5, 8.7): an
// atom, or an ld.acquire / st.release at gpu scope, on the full 64-bit word.
// Reference counts use atom, never red, since reductions do not form acquire
// patterns (8.11.1) and the decrement that frees a page must order the
// page's earlier reads before its reuse. A page-table entry is published by
// st.release of the sequence word after the entry (8.8); a reader that
// loads the sequence word with ld.acquire sees the entry.
#pragma once

struct kvd_cfg {
    int pages, page_tokens, max_seqs, max_seq_pages, journal_len;
    int bitmap_off, bitmap_len, pages_off, limbo_off, seqs_off, tables_off, journal_off;
};

enum : int {
    KVD_FREE_COUNT = 0, KVD_STEP, KVD_CAUSE, KVD_JOURNAL_HEAD, KVD_LIMBO_LEN,
    KVD_ALLOCS, KVD_FREES, KVD_HITS, KVD_MISSES, KVD_PRESSURE,
};
enum : unsigned long long { KVD_PAGE_FREE = 0, KVD_PAGE_OWNED = 1, KVD_PAGE_SHARED = 2 };
enum : unsigned long long { KVD_SEQ_FREE = 0, KVD_SEQ_ACTIVE = 1, KVD_SEQ_RETIRED = 2 };
enum : unsigned long long { KVD_CAUSE_DOUBLE_FREE = 1, KVD_CAUSE_STATE_CORRUPT = 2, KVD_CAUSE_SEQ_TOO_LONG = 3 };
enum : unsigned long long {
    KVD_EV_ALLOC = 1, KVD_EV_SHARE, KVD_EV_MISS, KVD_EV_RELEASE, KVD_EV_FREE, KVD_EV_RETIRE, KVD_EV_STEP,
};
// Results of kvd_append and kvd_finish.
enum : int { KVD_OK = 0, KVD_PRESSURE_ERR = 1, KVD_ERR = 2 };

constexpr unsigned long long KVD_EMPTY = ~0ull;
constexpr unsigned long long KVD_GEN_MASK = (1ull << 30) - 1;

#if defined(CUDAHOSTEMU)
#include <atomic>
#include <thread>
#if defined(KVD_YIELD)
inline thread_local unsigned long long kvd_rng = 0;
inline void kvd_yield() {
    if (kvd_rng == 0) kvd_rng = 0x9e3779b97f4a7c15ull * (1 + threadIdx.x + 1024ull * blockIdx.x) + KVD_YIELD;
    kvd_rng = kvd_rng * 6364136223846793005ull + 1442695040888963407ull;
    if (kvd_rng >> 63) std::this_thread::yield();
}
#else
inline void kvd_yield() {}
#endif
__device__ inline unsigned long long kvd_ld(unsigned long long* p) {
    kvd_yield();
    return std::atomic_ref<unsigned long long>(*p).load(std::memory_order_acquire);
}
__device__ inline void kvd_st(unsigned long long* p, unsigned long long v) {
    kvd_yield();
    std::atomic_ref<unsigned long long>(*p).store(v, std::memory_order_release);
}
__device__ inline unsigned long long kvd_add(unsigned long long* p, unsigned long long v) {
    kvd_yield();
    return std::atomic_ref<unsigned long long>(*p).fetch_add(v, std::memory_order_acq_rel);
}
__device__ inline unsigned long long kvd_and(unsigned long long* p, unsigned long long v) {
    kvd_yield();
    return std::atomic_ref<unsigned long long>(*p).fetch_and(v, std::memory_order_acq_rel);
}
__device__ inline unsigned long long kvd_or(unsigned long long* p, unsigned long long v) {
    kvd_yield();
    return std::atomic_ref<unsigned long long>(*p).fetch_or(v, std::memory_order_acq_rel);
}
__device__ inline bool kvd_cas(unsigned long long* p, unsigned long long old, unsigned long long v) {
    kvd_yield();
    return std::atomic_ref<unsigned long long>(*p).compare_exchange_strong(old, v, std::memory_order_acq_rel);
}
__device__ inline int kvd_ctz(unsigned long long v) { return __builtin_ctzll(v); }
#else
__device__ __forceinline__ unsigned long long kvd_ld(unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void kvd_st(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long kvd_add(unsigned long long* p, unsigned long long v) {
    unsigned long long old;
    asm volatile("atom.acq_rel.gpu.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    return old;
}
__device__ __forceinline__ unsigned long long kvd_and(unsigned long long* p, unsigned long long v) {
    unsigned long long old;
    asm volatile("atom.acq_rel.gpu.global.and.b64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    return old;
}
__device__ __forceinline__ unsigned long long kvd_or(unsigned long long* p, unsigned long long v) {
    unsigned long long old;
    asm volatile("atom.acq_rel.gpu.global.or.b64 %0, [%1], %2;" : "=l"(old) : "l"(p), "l"(v) : "memory");
    return old;
}
__device__ __forceinline__ bool kvd_cas(unsigned long long* p, unsigned long long old, unsigned long long v) {
    unsigned long long got;
    asm volatile("atom.acq_rel.gpu.global.cas.b64 %0, [%1], %2, %3;" : "=l"(got) : "l"(p), "l"(old), "l"(v) : "memory");
    return got == old;
}
__device__ __forceinline__ int kvd_ctz(unsigned long long v) { return __ffsll((long long)v) - 1; }
#endif

__device__ inline unsigned long long kvd_page_word(unsigned long long state, unsigned long long gen, unsigned long long ref) {
    return state << 62 | (gen & KVD_GEN_MASK) << 32 | (ref & 0xffffffffull);
}
__device__ inline unsigned long long kvd_pw_state(unsigned long long w) { return w >> 62; }
__device__ inline unsigned long long kvd_pw_gen(unsigned long long w) { return (w >> 32) & KVD_GEN_MASK; }
__device__ inline unsigned long long kvd_pw_ref(unsigned long long w) { return w & 0xffffffffull; }
__device__ inline unsigned long long kvd_seq_word(unsigned long long state, unsigned long long len) { return len << 32 | state; }
__device__ inline unsigned long long kvd_entry(unsigned long long page, unsigned long long gen) { return (gen & KVD_GEN_MASK) << 32 | page; }

__device__ inline void kvd_fail(unsigned long long* w, unsigned long long cause) { kvd_cas(&w[KVD_CAUSE], 0, cause); }

__device__ inline unsigned long long kvd_step(unsigned long long* w) { return kvd_ld(&w[KVD_STEP]); }

__device__ inline void kvd_journal(const kvd_cfg& c, unsigned long long* w, unsigned long long kind,
                                   unsigned long long seq, unsigned long long page, unsigned long long gen) {
    const unsigned long long i = kvd_add(&w[KVD_JOURNAL_HEAD], 1);
    unsigned long long* e = &w[c.journal_off + 2 * (int)(i & (unsigned long long)(c.journal_len - 1))];
    kvd_st(&e[1], (gen & KVD_GEN_MASK) << 32 | page);
    kvd_st(&e[0], kvd_step(w) << 32 | (seq & 0xffffffull) << 8 | kind);
}

__device__ inline unsigned long long* kvd_table(const kvd_cfg& c, unsigned long long* w, int seq) {
    return &w[c.tables_off + seq * c.max_seq_pages];
}

// kvd_admit starts sequence seq with no tokens. It returns false if the
// handle is active.
__device__ inline bool kvd_admit(const kvd_cfg& c, unsigned long long* w, int seq) {
    unsigned long long* s = &w[c.seqs_off + seq];
    const unsigned long long old = kvd_ld(s);
    return (old & 0xff) != KVD_SEQ_ACTIVE && kvd_cas(s, old, kvd_seq_word(KVD_SEQ_ACTIVE, 0));
}

// kvd_alloc reserves a page from the free count, then claims a bitmap bit.
__device__ inline int kvd_alloc(const kvd_cfg& c, unsigned long long* w, int seq, unsigned long long* entry) {
    if ((long long)kvd_add(&w[KVD_FREE_COUNT], ~0ull) <= 0) {
        kvd_add(&w[KVD_FREE_COUNT], 1);
        kvd_add(&w[KVD_PRESSURE], 1);
        return KVD_PRESSURE_ERR;
    }
    const int start = seq % c.bitmap_len;
    unsigned long long page = 0;
    for (int i = 0;; ++i) {
        unsigned long long* bw = &w[c.bitmap_off + (start + i) % c.bitmap_len];
        const unsigned long long v = kvd_ld(bw);
        if (v == 0) continue;
        const int b = kvd_ctz(v);
        if (kvd_and(bw, ~(1ull << b)) & (1ull << b)) {
            page = (unsigned long long)((start + i) % c.bitmap_len) * 64 + b;
            break;
        }
    }
    unsigned long long* pw = &w[c.pages_off + page];
    const unsigned long long old = kvd_ld(pw);
    if (kvd_pw_state(old) != KVD_PAGE_FREE || !kvd_cas(pw, old, kvd_page_word(KVD_PAGE_OWNED, kvd_pw_gen(old), 1))) {
        kvd_fail(w, KVD_CAUSE_STATE_CORRUPT);
        return KVD_ERR;
    }
    kvd_add(&w[KVD_ALLOCS], 1);
    kvd_journal(c, w, KVD_EV_ALLOC, seq, page, kvd_pw_gen(old));
    *entry = kvd_entry(page, kvd_pw_gen(old));
    return KVD_OK;
}

// kvd_append reserves room for one more token of seq, taking a fresh page
// when the token starts one, and stores that page's entry in *entry.
__device__ inline int kvd_append(const kvd_cfg& c, unsigned long long* w, int seq, unsigned long long* entry) {
    unsigned long long* s = &w[c.seqs_off + seq];
    const unsigned long long sw = kvd_ld(s);
    if ((sw & 0xff) != KVD_SEQ_ACTIVE) return KVD_ERR;
    const unsigned long long n = sw >> 32;
    *entry = KVD_EMPTY;
    if (n % c.page_tokens == 0) {
        const int idx = (int)(n / c.page_tokens);
        if (idx >= c.max_seq_pages) {
            kvd_fail(w, KVD_CAUSE_SEQ_TOO_LONG);
            return KVD_ERR;
        }
        const int r = kvd_alloc(c, w, seq, entry);
        if (r != KVD_OK) return r;
        kvd_st(&kvd_table(c, w, seq)[idx], *entry);
    }
    kvd_st(s, kvd_seq_word(KVD_SEQ_ACTIVE, n + 1));
    return KVD_OK;
}

// kvd_ref takes a reference to the page e names if it still has e's
// generation.
__device__ inline bool kvd_ref(const kvd_cfg& c, unsigned long long* w, int seq, unsigned long long e) {
    const unsigned long long page = e & 0xffffffffull, gen = (e >> 32) & KVD_GEN_MASK;
    unsigned long long* pw = &w[c.pages_off + page];
    for (;;) {
        const unsigned long long old = kvd_ld(pw);
        if (kvd_pw_state(old) == KVD_PAGE_FREE || kvd_pw_gen(old) != gen) {
            kvd_add(&w[KVD_MISSES], 1);
            kvd_journal(c, w, KVD_EV_MISS, seq, page, gen);
            return false;
        }
        if (kvd_cas(pw, old, kvd_page_word(KVD_PAGE_SHARED, gen, kvd_pw_ref(old) + 1))) {
            kvd_add(&w[KVD_HITS], 1);
            kvd_journal(c, w, KVD_EV_SHARE, seq, page, gen);
            return true;
        }
    }
}

// kvd_share gives dst, with no tokens yet, the first n full pages of src,
// and returns how many it took, or -1 if dst is not an empty active
// sequence.
__device__ inline int kvd_share(const kvd_cfg& c, unsigned long long* w, int dst, int src, int n) {
    unsigned long long* d = &w[c.seqs_off + dst];
    if (kvd_ld(d) != kvd_seq_word(KVD_SEQ_ACTIVE, 0)) return -1;
    if (n > c.max_seq_pages) n = c.max_seq_pages;
    int hits = 0;
    for (; hits < n; ++hits) {
        const unsigned long long sw = kvd_ld(&w[c.seqs_off + src]);
        if ((sw & 0xff) != KVD_SEQ_ACTIVE || (sw >> 32) < (unsigned long long)(hits + 1) * c.page_tokens) break;
        const unsigned long long e = kvd_ld(&kvd_table(c, w, src)[hits]);
        if (e == KVD_EMPTY || !kvd_ref(c, w, dst, e)) break;
        kvd_st(&kvd_table(c, w, dst)[hits], e);
    }
    kvd_st(d, kvd_seq_word(KVD_SEQ_ACTIVE, (unsigned long long)hits * c.page_tokens));
    return hits;
}

__device__ inline int kvd_drop(const kvd_cfg& c, unsigned long long* w, int seq, unsigned long long e) {
    const unsigned long long page = e & 0xffffffffull, gen = (e >> 32) & KVD_GEN_MASK;
    unsigned long long* pw = &w[c.pages_off + page];
    for (;;) {
        const unsigned long long old = kvd_ld(pw);
        if (kvd_pw_state(old) == KVD_PAGE_FREE || kvd_pw_gen(old) != gen || kvd_pw_ref(old) == 0) {
            kvd_fail(w, KVD_CAUSE_STATE_CORRUPT);
            return KVD_ERR;
        }
        if (kvd_pw_ref(old) > 1) {
            if (kvd_cas(pw, old, kvd_page_word(kvd_pw_state(old), gen, kvd_pw_ref(old) - 1))) {
                kvd_journal(c, w, KVD_EV_RELEASE, seq, page, gen);
                return KVD_OK;
            }
            continue;
        }
        if (kvd_cas(pw, old, kvd_page_word(KVD_PAGE_FREE, gen + 1, 0))) {
            const unsigned long long i = kvd_add(&w[KVD_LIMBO_LEN], 1);
            kvd_st(&w[c.limbo_off + (int)i], page);
            kvd_add(&w[KVD_FREES], 1);
            kvd_journal(c, w, KVD_EV_FREE, seq, page, gen);
            return KVD_OK;
        }
    }
}

// kvd_finish drops every page seq holds and retires it.
__device__ inline int kvd_finish(const kvd_cfg& c, unsigned long long* w, int seq) {
    unsigned long long* s = &w[c.seqs_off + seq];
    const unsigned long long sw = kvd_ld(s);
    if ((sw & 0xff) != KVD_SEQ_ACTIVE) return KVD_ERR;
    const int pages = (int)(((sw >> 32) + c.page_tokens - 1) / c.page_tokens);
    int r = KVD_OK;
    unsigned long long* t = kvd_table(c, w, seq);
    for (int i = 0; i < pages; ++i) {
        if (kvd_drop(c, w, seq, kvd_ld(&t[i])) != KVD_OK) r = KVD_ERR;
        kvd_st(&t[i], KVD_EMPTY);
    }
    kvd_st(s, kvd_seq_word(KVD_SEQ_RETIRED, sw >> 32));
    kvd_journal(c, w, KVD_EV_RETIRE, seq, 0, 0);
    return r;
}

// kvd_end_step returns the pages in limbo to the bitmap and starts the next
// step. One thread runs it, between two grid barriers.
__device__ inline int kvd_end_step(const kvd_cfg& c, unsigned long long* w) {
    const int n = (int)kvd_ld(&w[KVD_LIMBO_LEN]);
    int r = KVD_OK;
    for (int i = 0; i < n; ++i) {
        const unsigned long long p = kvd_ld(&w[c.limbo_off + i]);
        const unsigned long long bit = 1ull << (p % 64);
        if (kvd_or(&w[c.bitmap_off + (int)(p / 64)], bit) & bit) {
            kvd_fail(w, KVD_CAUSE_DOUBLE_FREE);
            r = KVD_ERR;
            continue;
        }
        kvd_add(&w[KVD_FREE_COUNT], 1);
    }
    kvd_st(&w[KVD_LIMBO_LEN], 0);
    kvd_journal(c, w, KVD_EV_STEP, 0, (unsigned long long)n, 0);
    kvd_add(&w[KVD_STEP], 1);
    return r;
}
