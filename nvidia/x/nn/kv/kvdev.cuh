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
    int bitmap_off, bitmap_len, clock_off, pages_off, keys_off, key_words, hash_off, hash_slots;
    int limbo_off, seqs_off, tables_off, journal_off;
};

enum : int {
    KVD_FREE_COUNT = 0, KVD_STEP, KVD_CAUSE, KVD_JOURNAL_HEAD, KVD_LIMBO_LEN,
    KVD_ALLOCS, KVD_FREES, KVD_HITS, KVD_MISSES, KVD_PRESSURE,
    KVD_CLOCK, KVD_EVICTIONS, KVD_INSERTS,
};
enum : unsigned long long { KVD_PAGE_FREE = 0, KVD_PAGE_OWNED = 1, KVD_PAGE_SHARED = 2, KVD_PAGE_CACHED = 3 };
enum : unsigned long long { KVD_SEQ_FREE = 0, KVD_SEQ_ACTIVE = 1, KVD_SEQ_RETIRED = 2 };
enum : unsigned long long {
    KVD_CAUSE_DOUBLE_FREE = 1, KVD_CAUSE_STATE_CORRUPT = 2, KVD_CAUSE_SEQ_TOO_LONG = 3, KVD_CAUSE_HASH_FULL = 4,
};
enum : unsigned long long {
    KVD_EV_EVICT = 1, KVD_EV_ALLOC, KVD_EV_INSERT, KVD_EV_HIT, KVD_EV_MISS,
    KVD_EV_RELEASE, KVD_EV_CACHE, KVD_EV_FREE, KVD_EV_RETIRE, KVD_EV_STEP,
};
// Results of kvd_append and kvd_finish.
enum : int { KVD_OK = 0, KVD_PRESSURE_ERR = 1, KVD_ERR = 2 };

// The longest page key kvd_lookup builds on the stack, in words: 64 tokens
// per page.
constexpr int KVD_MAX_KEY_WORDS = 33;

constexpr unsigned long long KVD_EMPTY = ~0ull;
constexpr unsigned long long KVD_TOMBSTONE = ~0ull - 1;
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

__device__ inline unsigned long long* kvd_key(const kvd_cfg& c, unsigned long long* w, unsigned long long page) {
    return &w[c.keys_off + (int)page * c.key_words];
}

__device__ inline unsigned long long* kvd_slot(const kvd_cfg& c, unsigned long long* w, unsigned long long h, int i) {
    return &w[c.hash_off + (int)((h + (unsigned long long)i) & (unsigned long long)(c.hash_slots - 1))];
}

// kvd_hash is 64-bit FNV-1a over a packed key's bytes, as cudakvdev's hashKey.
__device__ inline unsigned long long kvd_hash_word(unsigned long long h, unsigned long long v) {
    for (int b = 0; b < 8; ++b) {
        h ^= v & 0xff;
        h *= 1099511628211ull;
        v >>= 8;
    }
    return h;
}

// kvd_page_hash hashes page's key, loading it from the metadata.
__device__ inline unsigned long long kvd_page_hash(const kvd_cfg& c, unsigned long long* w, unsigned long long page) {
    unsigned long long h = 14695981039346656037ull;
    for (int i = 0; i < c.key_words; ++i) h = kvd_hash_word(h, kvd_ld(&kvd_key(c, w, page)[i]));
    return h;
}

__device__ inline bool kvd_matches(const kvd_cfg& c, unsigned long long* w, unsigned long long e, const unsigned long long* k) {
    for (int i = 0; i < c.key_words; ++i)
        if (kvd_ld(&kvd_key(c, w, e & 0xffffffffull)[i]) != k[i]) return false;
    return true;
}

__device__ inline bool kvd_hashed(const kvd_cfg& c, unsigned long long* w, unsigned long long e) {
    const unsigned long long pw = kvd_ld(&w[c.pages_off + (int)(e & 0xffffffffull)]);
    const unsigned long long st = kvd_pw_state(pw);
    return (st == KVD_PAGE_SHARED || st == KVD_PAGE_CACHED) && kvd_pw_gen(pw) == ((e >> 32) & KVD_GEN_MASK);
}

// kvd_unhash replaces e's hash entry with a tombstone.
__device__ inline bool kvd_unhash(const kvd_cfg& c, unsigned long long* w, unsigned long long e) {
    const unsigned long long h = kvd_page_hash(c, w, e & 0xffffffffull);
    for (int i = 0; i < c.hash_slots; ++i) {
        unsigned long long* s = kvd_slot(c, w, h, i);
        const unsigned long long v = kvd_ld(s);
        if (v == KVD_EMPTY) return false;
        if (v == e && kvd_cas(s, v, KVD_TOMBSTONE)) return true;
    }
    return false;
}

// kvd_evict takes a cached page for seq by CLOCK.
__device__ inline bool kvd_evict(const kvd_cfg& c, unsigned long long* w, int seq, unsigned long long* page, unsigned long long* gen) {
    const unsigned long long step = kvd_step(w);
    for (int n = 0; n < 2 * c.pages; ++n) {
        const unsigned long long p = kvd_add(&w[KVD_CLOCK], 1) % (unsigned long long)c.pages;
        unsigned long long* pw = &w[c.pages_off + (int)p];
        const unsigned long long old = kvd_ld(pw);
        if (kvd_pw_state(old) != KVD_PAGE_CACHED || kvd_pw_ref(old) == (step & 0xffffffffull)) continue;
        unsigned long long* cw = &w[c.clock_off + (int)(p / 64)];
        const unsigned long long bit = 1ull << (p % 64);
        if (kvd_ld(cw) & bit) {
            kvd_and(cw, ~bit);
            continue;
        }
        const unsigned long long g = (kvd_pw_gen(old) + 1) & KVD_GEN_MASK;
        if (!kvd_cas(pw, old, kvd_page_word(KVD_PAGE_OWNED, g, 1))) continue;
        if (!kvd_unhash(c, w, kvd_entry(p, kvd_pw_gen(old)))) kvd_fail(w, KVD_CAUSE_STATE_CORRUPT);
        kvd_add(&w[KVD_EVICTIONS], 1);
        kvd_journal(c, w, KVD_EV_EVICT, seq, p, kvd_pw_gen(old));
        *page = p;
        *gen = g;
        return true;
    }
    return false;
}

// kvd_alloc reserves a page from the free count, then claims a bitmap bit.
// With nothing to reserve, it evicts a cached page.
__device__ inline int kvd_alloc(const kvd_cfg& c, unsigned long long* w, int seq, unsigned long long* entry) {
    if ((long long)kvd_add(&w[KVD_FREE_COUNT], ~0ull) <= 0) {
        kvd_add(&w[KVD_FREE_COUNT], 1);
        unsigned long long page, gen;
        if (!kvd_evict(c, w, seq, &page, &gen)) {
            kvd_add(&w[KVD_PRESSURE], 1);
            return KVD_PRESSURE_ERR;
        }
        kvd_add(&w[KVD_ALLOCS], 1);
        kvd_journal(c, w, KVD_EV_ALLOC, seq, page, gen);
        *entry = kvd_entry(page, gen);
        return KVD_OK;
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

// kvd_seal enters seq's full, owned page e in the hash table and makes it
// shared, unless a hashed page with the same key is there.
__device__ inline int kvd_seal(const kvd_cfg& c, unsigned long long* w, int seq, unsigned long long e) {
    const unsigned long long page = e & 0xffffffffull, gen = (e >> 32) & KVD_GEN_MASK;
    unsigned long long* pw = &w[c.pages_off + (int)page];
    if (kvd_pw_state(kvd_ld(pw)) != KVD_PAGE_OWNED) return KVD_OK;
    unsigned long long k[KVD_MAX_KEY_WORDS];
    for (int i = 0; i < c.key_words; ++i) k[i] = kvd_ld(&kvd_key(c, w, page)[i]);
    unsigned long long h = 14695981039346656037ull;
    for (int i = 0; i < c.key_words; ++i) h = kvd_hash_word(h, k[i]);
    for (;;) {
        unsigned long long* free = nullptr;
        unsigned long long was = 0;
        for (int i = 0; i < c.hash_slots; ++i) {
            unsigned long long* s = kvd_slot(c, w, h, i);
            const unsigned long long v = kvd_ld(s);
            if (v != KVD_EMPTY && v != KVD_TOMBSTONE) {
                if (kvd_matches(c, w, v, k) && kvd_hashed(c, w, v)) return KVD_OK;
                continue;
            }
            if (!free) {
                free = s;
                was = v;
            }
            if (v == KVD_EMPTY) break;
        }
        if (!free) {
            kvd_fail(w, KVD_CAUSE_HASH_FULL);
            return KVD_ERR;
        }
        if (kvd_cas(free, was, e)) break;
    }
    if (!kvd_cas(pw, kvd_page_word(KVD_PAGE_OWNED, gen, 1), kvd_page_word(KVD_PAGE_SHARED, gen, 1))) {
        kvd_fail(w, KVD_CAUSE_STATE_CORRUPT);
        return KVD_ERR;
    }
    kvd_add(&w[KVD_INSERTS], 1);
    kvd_journal(c, w, KVD_EV_INSERT, seq, page, gen);
    return KVD_OK;
}

// kvd_append appends token tok to seq. When the token starts a page it
// enters the previous, full page in the hash table and takes a fresh page,
// whose entry it stores in *entry.
__device__ inline int kvd_append(const kvd_cfg& c, unsigned long long* w, int seq, unsigned int tok, unsigned long long* entry) {
    unsigned long long* s = &w[c.seqs_off + seq];
    const unsigned long long sw = kvd_ld(s);
    if ((sw & 0xff) != KVD_SEQ_ACTIVE) return KVD_ERR;
    const unsigned long long n = sw >> 32;
    unsigned long long* t = kvd_table(c, w, seq);
    const int idx = (int)(n / c.page_tokens), off = (int)(n % c.page_tokens);
    *entry = KVD_EMPTY;
    if (off == 0) {
        if (idx >= c.max_seq_pages) {
            kvd_fail(w, KVD_CAUSE_SEQ_TOO_LONG);
            return KVD_ERR;
        }
        unsigned long long parent = KVD_EMPTY;
        if (idx > 0) {
            parent = kvd_ld(&t[idx - 1]);
            if (kvd_seal(c, w, seq, parent) != KVD_OK) return KVD_ERR;
        }
        const int r = kvd_alloc(c, w, seq, entry);
        if (r != KVD_OK) return r;
        kvd_st(&kvd_key(c, w, *entry & 0xffffffffull)[0], parent);
        kvd_st(&t[idx], *entry);
    }
    unsigned long long* kw = &kvd_key(c, w, kvd_ld(&t[idx]) & 0xffffffffull)[1 + off / 2];
    if (off % 2 == 0)
        kvd_st(kw, tok);
    else
        kvd_st(kw, kvd_ld(kw) | (unsigned long long)tok << 32);
    kvd_st(s, kvd_seq_word(KVD_SEQ_ACTIVE, n + 1));
    return KVD_OK;
}

// kvd_ref takes a reference to the hashed page e names if it still has
// e's generation.
__device__ inline bool kvd_ref(const kvd_cfg& c, unsigned long long* w, int seq, unsigned long long e) {
    const unsigned long long page = e & 0xffffffffull, gen = (e >> 32) & KVD_GEN_MASK;
    unsigned long long* pw = &w[c.pages_off + page];
    for (;;) {
        const unsigned long long old = kvd_ld(pw);
        const unsigned long long st = kvd_pw_state(old);
        if (kvd_pw_gen(old) != gen || (st != KVD_PAGE_SHARED && st != KVD_PAGE_CACHED)) return false;
        const unsigned long long ref = st == KVD_PAGE_CACHED ? 1 : kvd_pw_ref(old) + 1;
        if (kvd_cas(pw, old, kvd_page_word(KVD_PAGE_SHARED, gen, ref))) {
            kvd_or(&w[c.clock_off + (int)(page / 64)], 1ull << (page % 64));
            kvd_add(&w[KVD_HITS], 1);
            kvd_journal(c, w, KVD_EV_HIT, seq, page, gen);
            return true;
        }
    }
}

// kvd_lookup gives seq, with no tokens yet, the hashed pages holding the
// longest whole-page prefix of toks[0:n] that leaves at least one token,
// and returns how many it took, or -1 if seq is not an empty active
// sequence.
__device__ inline int kvd_lookup(const kvd_cfg& c, unsigned long long* w, int seq, const unsigned int* toks, int n) {
    unsigned long long* s = &w[c.seqs_off + seq];
    if (kvd_ld(s) != kvd_seq_word(KVD_SEQ_ACTIVE, 0)) return -1;
    const int P = c.page_tokens;
    int blocks = n > 0 ? (n - 1) / P : 0;
    if (blocks > c.max_seq_pages) blocks = c.max_seq_pages;
    unsigned long long parent = KVD_EMPTY;
    int hits = 0;
    for (; hits < blocks; ++hits) {
        unsigned long long k[KVD_MAX_KEY_WORDS] = {};
        k[0] = parent;
        for (int i = 0; i < P; ++i) k[1 + i / 2] |= (unsigned long long)toks[hits * P + i] << (32 * (i % 2));
        unsigned long long h = 14695981039346656037ull;
        for (int i = 0; i < c.key_words; ++i) h = kvd_hash_word(h, k[i]);
        unsigned long long e = KVD_EMPTY;
        for (int i = 0; i < c.hash_slots; ++i) {
            const unsigned long long v = kvd_ld(kvd_slot(c, w, h, i));
            if (v == KVD_EMPTY) break;
            if (v == KVD_TOMBSTONE || !kvd_matches(c, w, v, k)) continue;
            if (kvd_ref(c, w, seq, v)) {
                e = v;
                break;
            }
        }
        if (e == KVD_EMPTY) {
            kvd_add(&w[KVD_MISSES], 1);
            kvd_journal(c, w, KVD_EV_MISS, seq, (unsigned long long)hits, 0);
            break;
        }
        kvd_st(&kvd_table(c, w, seq)[hits], e);
        parent = e;
    }
    kvd_st(s, kvd_seq_word(KVD_SEQ_ACTIVE, (unsigned long long)hits * P));
    return hits;
}

__device__ inline int kvd_drop(const kvd_cfg& c, unsigned long long* w, int seq, unsigned long long e) {
    const unsigned long long page = e & 0xffffffffull, gen = (e >> 32) & KVD_GEN_MASK;
    unsigned long long* pw = &w[c.pages_off + page];
    for (;;) {
        const unsigned long long old = kvd_ld(pw);
        const unsigned long long st = kvd_pw_state(old);
        if ((st != KVD_PAGE_OWNED && st != KVD_PAGE_SHARED) || kvd_pw_gen(old) != gen || kvd_pw_ref(old) == 0) {
            kvd_fail(w, KVD_CAUSE_STATE_CORRUPT);
            return KVD_ERR;
        }
        if (kvd_pw_ref(old) > 1) {
            if (kvd_cas(pw, old, kvd_page_word(st, gen, kvd_pw_ref(old) - 1))) {
                kvd_journal(c, w, KVD_EV_RELEASE, seq, page, gen);
                return KVD_OK;
            }
        } else if (st == KVD_PAGE_SHARED) {
            const unsigned long long step = kvd_step(w);
            if (kvd_cas(pw, old, kvd_page_word(KVD_PAGE_CACHED, gen, step))) {
                kvd_journal(c, w, KVD_EV_CACHE, seq, page, gen);
                return KVD_OK;
            }
        } else if (kvd_cas(pw, old, kvd_page_word(KVD_PAGE_FREE, gen + 1, 0))) {
            const unsigned long long i = kvd_add(&w[KVD_LIMBO_LEN], 1);
            kvd_st(&w[c.limbo_off + (int)i], page);
            kvd_add(&w[KVD_FREES], 1);
            kvd_journal(c, w, KVD_EV_FREE, seq, page, gen);
            return KVD_OK;
        }
    }
}

// kvd_finish enters seq's last page in the hash table if it is full, drops
// every page seq holds, and retires it.
__device__ inline int kvd_finish(const kvd_cfg& c, unsigned long long* w, int seq) {
    unsigned long long* s = &w[c.seqs_off + seq];
    const unsigned long long sw = kvd_ld(s);
    if ((sw & 0xff) != KVD_SEQ_ACTIVE) return KVD_ERR;
    const unsigned long long len = sw >> 32;
    const int pages = (int)((len + c.page_tokens - 1) / c.page_tokens);
    int r = KVD_OK;
    unsigned long long* t = kvd_table(c, w, seq);
    if (pages > 0 && len % c.page_tokens == 0 && kvd_seal(c, w, seq, kvd_ld(&t[pages - 1])) != KVD_OK) r = KVD_ERR;
    for (int i = 0; i < pages; ++i) {
        if (kvd_drop(c, w, seq, kvd_ld(&t[i])) != KVD_OK) r = KVD_ERR;
        kvd_st(&t[i], KVD_EMPTY);
    }
    kvd_st(s, kvd_seq_word(KVD_SEQ_RETIRED, len));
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
