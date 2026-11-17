package syncprobe

import (
	"strings"
)

// An Op is one synchronization primitive timed by the P4 kernel.
type Op struct {
	Name  string
	Setup string // C++ statements run once, before the timed loop
	Body  string // C++ statements run reps times between two timer reads
	Peer  bool   // a second warp of the block answers on the mbarriers
}

func load(sem string) string {
	return `{ u32 v; asm volatile("ld.` + sem + `.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory"); acc += v; }`
}

// store returns a store to one of 16 words in turn: the compiler drops
// all but the last of consecutive stores to one word.
func store(sem string) string {
	return `asm volatile("st.` + sem + `.global.u32 [%0], %1;" :: "l"(flag + (i & 15)), "r"(i | 1) : "memory");`
}

// poll returns one turn of a polling loop: unlike a bare load, the next
// load is not issued until this one's value is known.
func poll(sem string) string {
	return `{ u32 v; asm volatile("ld.` + sem + `.global.u32 %0, [%1];" : "=r"(v) : "l"(flag) : "memory"); if (v == 0) { fail++; break; } }`
}

func fence(spelling string) string {
	return `asm volatile("` + spelling + `;" ::: "memory");`
}

// Ops lists the primitives of probe P4. The first is the control: the timed
// loop with one multiply and add in it, since the compiler deletes an empty
// one. A spelling the toolchain rejects is reported by the device test and
// has no samples.
var Ops = []Op{
	{Name: "empty", Body: `acc = acc * 1664525u + i;`},
	{Name: "timer", Body: `acc += (u32)now();`},
	{Name: "ld.weak", Body: load("weak")},
	{Name: "ld.volatile", Body: `acc += *(volatile u32*)flag;`},
	{Name: "ld.relaxed.gpu", Body: load("relaxed.gpu")},
	{Name: "ld.acquire.gpu", Body: load("acquire.gpu")},
	{Name: "ld.relaxed.sys", Body: load("relaxed.sys")},
	{Name: "ld.acquire.sys", Body: load("acquire.sys")},
	{Name: "poll.volatile", Body: `if (*(volatile u32*)flag == 0) { fail++; break; }`},
	{Name: "poll.relaxed.gpu", Body: poll("relaxed.gpu")},
	{Name: "poll.acquire.gpu", Body: poll("acquire.gpu")},
	{Name: "poll.relaxed.gpu+fence.acquire.gpu", Body: poll("relaxed.gpu") + " " + fence("fence.acquire.gpu")},
	{Name: "threadfence_block", Body: `__threadfence_block();`},
	{Name: "threadfence", Body: `__threadfence();`},
	{Name: "threadfence_system", Body: `__threadfence_system();`},
	{Name: "fence.acq_rel.cta", Body: fence("fence.acq_rel.cta")},
	{Name: "fence.acq_rel.gpu", Body: fence("fence.acq_rel.gpu")},
	{Name: "fence.acq_rel.sys", Body: fence("fence.acq_rel.sys")},
	{Name: "fence.sc.gpu", Body: fence("fence.sc.gpu")},
	{Name: "fence.sc.sys", Body: fence("fence.sc.sys")},
	{Name: "fence.release.gpu", Body: fence("fence.release.gpu")},
	{Name: "fence.release.sys", Body: fence("fence.release.sys")},
	{Name: "fence.acquire.gpu", Body: fence("fence.acquire.gpu")},
	{Name: "fence.acquire.sys", Body: fence("fence.acquire.sys")},
	{Name: "st.weak", Body: store("weak")},
	{Name: "st.relaxed.gpu", Body: store("relaxed.gpu")},
	{Name: "st.release.gpu", Body: store("release.gpu")},
	{Name: "st.release.sys", Body: store("release.sys")},
	{Name: "st+threadfence", Body: store("weak") + ` __threadfence();`},
	{Name: "st+threadfence_system", Body: store("weak") + ` __threadfence_system();`},
	{
		Name: "mbarrier.self",
		Body: `asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mb0) : "memory");
        fail += !mbar_wait(mb0, i & 1, maxspin);`,
	},
	{
		Name: "mbarrier.pingpong",
		Peer: true,
		Body: `asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mb0) : "memory");
        if (!mbar_wait(mb1, i & 1, maxspin)) { fail++; break; }`,
	},
}

// common is the code shared by both kernels: the clock, the bounded
// mbarrier wait, and the bulk-load stream.
const common = `
typedef unsigned long long u64;
typedef unsigned int u32;

static __device__ __forceinline__ u64 now() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __device__ __forceinline__ u32 smid() {
    u32 r;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
    return r;
}

static __device__ __forceinline__ u32 smem(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}

// mbar_wait waits for the phase of the given parity to complete, trying at
// most maxspin times. It reports whether the phase completed.
static __device__ __forceinline__ u32 mbar_wait(u32 mb, u32 parity, u32 maxspin) {
    u32 ok = 0;
    for (u32 spin = 0; spin < maxspin && !ok; spin++)
        asm volatile("{\n.reg .pred p;\n"
                     "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                     "selp.u32 %0, 1, 0, p;\n}"
                     : "=r"(ok) : "r"(mb), "r"(parity) : "memory");
    return ok;
}

struct Stream {
    u64 mbar;
    volatile u32 rounds;   // completed rounds of bulk copies
    volatile u32 stop;     // set by the measuring thread
    volatile u32 timeout;  // a round's copies did not land in maxspin waits
};

// stream keeps inflight bulk copies of chunk bytes each in flight from
// global memory to shared memory until s->stop, for at most maxrounds
// rounds. Each round reads memory the last one did not.
static __device__ void stream(Stream* s, unsigned char* dst, const unsigned char* src, u64 srcbytes,
                              u32 chunk, u32 inflight, u32 maxrounds, u32 maxspin) {
    u32 mb = smem(&s->mbar);
    u64 off = 0;
    for (u32 r = 0; r < maxrounds && !s->stop; r++) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(mb), "r"(chunk * inflight) : "memory");
        for (u32 i = 0; i < inflight; i++) {
            asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(smem(dst + i * chunk)), "l"(src + off), "r"(chunk), "r"(mb) : "memory");
            off += chunk;
            if (off + chunk > srcbytes) off = 0;
        }
        if (!mbar_wait(mb, r & 1, maxspin)) {
            s->timeout = 1;
            return;
        }
        s->rounds = r + 1;
    }
}

enum { STREAMS = 8 };  // most warps of a block that stream

// streams_init readies the block's streams. One thread calls it, before a
// barrier.
static __device__ void streams_init(Stream* s) {
    for (u32 w = 0; w < STREAMS; w++) {
        s[w].rounds = 0;
        s[w].stop = 0;
        s[w].timeout = 0;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(&s[w].mbar)) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

// streams_run runs a stream in lane 0 of each of warps 1 to n: each has
// its own part of shared memory and of the source.
static __device__ void streams_run(Stream* s, u32 n, unsigned char* dyn, const unsigned char* src,
                                   u64 srcbytes, u32 chunk, u32 inflight, u32 maxspin) {
    const u32 w = threadIdx.x / 32;
    if (threadIdx.x % 32 != 0 || w < 1 || w > n) return;
    const u64 part = (srcbytes / n) & ~(u64)4095;
    stream(s + w - 1, dyn + (w - 1) * chunk * inflight, src + (w - 1) * part, part, chunk, inflight,
           1u << 24, maxspin);
}

// streams_rounds returns the rounds the n streams have completed.
static __device__ u32 streams_rounds(Stream* s, u32 n) {
    u32 sum = 0;
    for (u32 w = 0; w < n; w++) sum += s[w].rounds;
    return sum;
}

static __device__ u32 streams_timeout(Stream* s, u32 n) {
    u32 any = 0;
    for (u32 w = 0; w < n; w++) any |= s[w].timeout;
    return any;
}

static __device__ void streams_stop(Stream* s) {
    for (u32 w = 0; w < STREAMS; w++) s[w].stop = 1;
}

// streams_start waits, for at most maxspin polls, until each of the n
// streams has completed two rounds. It reports whether it gave up.
static __device__ u32 streams_start(Stream* s, u32 n, u32 maxspin) {
    u32 slow = n;
    for (u32 spin = 0; slow && !streams_timeout(s, n) && spin < maxspin; spin++) {
        slow = 0;
        for (u32 w = 0; w < n; w++) slow += s[w].rounds < 2;
    }
    return slow != 0;
}

static __device__ __forceinline__ u32 ld_acquire(const u32* p) {
    u32 v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ u32 ld_relaxed(const u32* p) {
    u32 v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void st_word(u32* p, u32 v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
`

// p4 is the P4 kernel: thread 0 times reps repetitions of BODY while
// warps 1 to streams of its block stream bulk loads into the same SM.
// The block has ten warps.
//
// out: 0 device ns, 1 acc, 2 failed waits, 3 stream rounds in the timed
// window, 4 stream did not start, 5 stream timed out, 6 SM id.
const p4 = `
extern "C" __global__ void p4(u64* out, u32* flag, const unsigned char* src, u64 srcbytes,
                              u32 reps, u32 streams, u32 chunk, u32 inflight, u32 maxspin) {
    __shared__ Stream s[STREAMS];
    __shared__ u64 bar[2];
    extern __shared__ __align__(16) unsigned char dyn[];
    const u32 mb0 = smem(&bar[0]), mb1 = smem(&bar[1]);
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb0) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb1) : "memory");
        streams_init(s);
    }
    __syncthreads();
    streams_run(s, streams, dyn, src, srcbytes, chunk, inflight, maxspin);
    if (threadIdx.x == 288 && PEER) {
        for (u32 i = 0; i < reps; i++) {
            if (!mbar_wait(mb0, i & 1, maxspin)) break;
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(mb1) : "memory");
        }
    }
    if (threadIdx.x != 0) return;
    u32 late = streams_start(s, streams, maxspin);
    u32 acc = 0, fail = 0;
    SETUP
    u32 r0 = streams_rounds(s, streams);
    u64 t0 = now();
    for (u32 i = 0; i < reps; i++) {
        BODY
    }
    u64 t1 = now();
    u32 r1 = streams_rounds(s, streams);
    streams_stop(s);
    out[0] = t1 - t0;
    out[1] = acc;
    out[2] = fail;
    out[3] = r1 - r0;
    out[4] = late;
    out[5] = streams_timeout(s, streams);
    out[6] = smid();
}
`

// P4Source returns the CUDA source of the P4 kernel for op.
func P4Source(op Op) string {
	peer := "0"
	if op.Peer {
		peer = "1"
	}
	return common + strings.NewReplacer("SETUP", op.Setup, "BODY", op.Body, "PEER", peer).Replace(p4)
}

// A Slot is the element type of a P5 buffer with its "empty" pattern.
type Slot struct {
	Name   string
	CType  string // unsigned short or unsigned int
	PTX    string // u16 or u32
	Empty  string // the pattern no producer writes
	Encode string // C++ expression for the bits of value number n
}

// Slots lists the buffers of probe P5. A bf16 slot is empty when all its
// bits are set. A float slot of a sum is empty when it is +0, and a real
// zero is written as -0.
var Slots = []Slot{
	{
		Name: "bf16", CType: "unsigned short", PTX: "u16", Empty: "0xffffu",
		Encode: "(hash(n) >> 16 == 0xffffu ? 0xfffeu : hash(n) >> 16)",
	},
	{
		Name: "f32sum", CType: "unsigned int", PTX: "u32", Empty: "0u",
		Encode: "(n % 4 == 0 ? 0x80000000u : __float_as_uint((float)(n % 4)))",
	},
}

// Protocols of probe P5, as the kernel numbers them.
const (
	ProtoFence    = 0 // A: stores, __threadfence, flag; the consumer polls with ld.acquire.gpu
	ProtoFenceSys = 1 // A with __threadfence_system
	ProtoNoFence  = 2 // A without the fence: not a correct protocol
	ProtoDataSeq  = 3 // B: stores only; each lane polls one slot at a time
	ProtoOneLane  = 4 // A, but only lane 0 of the consumer acquires the flag: not a correct protocol
	ProtoData     = 5 // B: stores only; each lane reads all its slots and repeats until none is empty
	ProtoRelaxed  = 6 // A; the consumer polls with ld.relaxed.gpu, then fence.acquire.gpu
)

// p5 is the P5 kernel. One block produces and one consumes; each uses its
// warp 0, one slot in 32 per lane. Warps 1 to streams of the producer's
// block stream bulk loads. With psm ANYSM, block 0 produces and block 1
// consumes; otherwise the first block to find itself on SM psm produces,
// the first on SM csm consumes, and the grid has a block or more per SM.
//
// ctl words are 64 bytes apart: 0 is the consumer's "ready for round r",
// 1 the producer's flag, 2 and 3 the claims of the two roles. Round r of
// n is r = 1..n.
//
// out: 0 producer SM id, 1 consumer SM id, 2 stream rounds, 3 mismatched
// slots, 4 timed-out waits, 5 stream did not start, 6 stream timed out,
// 7 sum of the producer's clock reads, which keeps them alive, 8 mismatched
// slots that held the round before's value, 9 mask of lanes that saw a
// mismatch, 10 device ns the producer spent on all rounds.
const p5 = `
typedef CTYPE slot_t;
static const u32 ANYSM = 0xffffffffu;

static __device__ __forceinline__ u32 hash(u32 n) { return n * 2654435761u; }
static __device__ __forceinline__ slot_t enc(u32 n) { return (slot_t)ENCODE; }

static __device__ __forceinline__ u32 ld_poll(const slot_t* p) {
    u32 v;
    asm volatile("ld.relaxed.gpu.global.PTXT %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ u32 ld_plain(const slot_t* p) {
    u32 v;
    asm volatile("ld.weak.global.PTXT %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void st_plain(slot_t* p, u32 v) {
    asm volatile("st.weak.global.PTXT [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

extern "C" __global__ void p5(u64* out, slot_t* buf, u32* ctl, u64* t0s, u64* t1s, u64* resets,
                              const unsigned char* src, u64 srcbytes,
                              u32 k, u32 rounds, u32 proto, u32 nobarrier, u32 delay, u32 resetfence,
                              u32 streams, u32 chunk, u32 inflight, u32 maxspin, u32 psm, u32 csm) {
    __shared__ Stream s[STREAMS];
    __shared__ u32 role;  // 0 produces, 1 consumes, 2 leaves
    extern __shared__ __align__(16) unsigned char dyn[];
    u32* ready = ctl;
    u32* flag = ctl + 16;
    const u32 lane = threadIdx.x;
    if (lane == 0) {
        role = 2;
        if (psm == ANYSM) {
            if (blockIdx.x < 2) role = blockIdx.x;
        } else if (smid() == psm) {
            if (atomicCAS(ctl + 32, 0u, 1u) == 0u) role = 0;
        } else if (smid() == csm) {
            if (atomicCAS(ctl + 48, 0u, 1u) == 0u) role = 1;
        }
        streams_init(s);
    }
    __syncthreads();
    if (role == 2) return;
    if (role == 0) streams_run(s, streams, dyn, src, srcbytes, chunk, inflight, maxspin);
    if (lane >= 32) return;

    if (role == 0) {
        // Producer.
        u32 late = 0, dead = 0, sink = 0;
        u64 begin = 0;
        u32 r0 = 0;
        if (lane == 0) {
            late = streams_start(s, streams, maxspin);
            r0 = streams_rounds(s, streams);
            begin = now();
        }
        for (u32 r = 1; r <= rounds; r++) {
            u64 t0 = 0;
            if (lane == 0) {
                u32 spin = 0;
                while (ld_acquire(ready) != r && spin < maxspin) spin++;
                dead = spin == maxspin;
                // Let the consumer settle into its poll, then start the clock.
                for (u32 d = 0; d < 64; d++) sink += (u32)now();
                t0 = now();
                for (u32 d = 0; d < delay; d++) sink += (u32)now();
            }
            dead = __shfl_sync(0xffffffffu, dead, 0);
            if (dead) break;
            for (u32 i = lane; i < k; i += 32) st_plain(buf + i, enc(r * k + i));
            if (proto == 0 || proto == 4 || proto == 6) __threadfence();
            if (proto == 1) __threadfence_system();
            // A fence orders only the stores of the thread that runs it, and
            // the lanes of a warp are threads: lane 0 may run ahead of the
            // rest. The barrier puts every lane's stores and fence before
            // the flag.
            if (!nobarrier) __syncwarp();
            if (proto != 3 && proto != 5 && lane == 0) st_word(flag, r);
            if (lane == 0) t0s[r - 1] = t0;
        }
        if (lane == 0) {
            out[10] = now() - begin;
            out[2] = streams_rounds(s, streams) - r0;
            streams_stop(s);
            out[0] = smid();
            out[7] = sink;
            out[5] = late;
            out[6] = streams_timeout(s, streams);
            if (dead) atomicAdd(out + 4, 1ull);
        }
        return;
    }

    // Consumer.
    u32 mism = 0, stale = 0, tmo = 0, dead = 0;
    for (u32 r = 1; r <= rounds && !dead; r++) {
        u64 ta = 0, tb = 0;
        if (lane == 0) ta = now();
        const bool b = proto == 3 || proto == 5;
        if (b) {
            // Reuse: reset to empty, and fence so that the reset is ordered
            // before the "ready" the producer waits for.
            for (u32 i = lane; i < k; i += 32) st_plain(buf + i, EMPTY);
            if (resetfence) __threadfence();
            __syncwarp();
        }
        if (lane == 0) {
            tb = now();
            st_word(ready, r);
        }
        if (!b) {
            // The acquire is per thread: every lane that reads the data
            // with plain loads polls the flag itself.
            if (lane == 0 || proto != 4) {
                u32 spin = 0;
                if (proto == 6) {
                    while (ld_relaxed(flag) != r && spin < maxspin) spin++;
                    asm volatile("fence.acquire.gpu;" ::: "memory");
                } else {
                    while (ld_acquire(flag) != r && spin < maxspin) spin++;
                }
                dead = spin == maxspin;
                tmo += dead && lane == 0;
            }
            dead = __shfl_sync(0xffffffffu, dead, 0);
            if (!dead)
                for (u32 i = lane; i < k; i += 32) {
                    u32 v = ld_plain(buf + i);
                    mism += v != enc(r * k + i);
                    stale += v != enc(r * k + i) && v == enc((r - 1) * k + i);
                }
        } else if (proto == 5) {
            u32 empty = 1, m = 0;
            for (u32 spin = 0; empty && spin < maxspin; spin++) {
                empty = 0;
                m = 0;
                for (u32 i = lane; i < k; i += 32) {
                    u32 v = ld_poll(buf + i);
                    empty += v == EMPTY;
                    m += v != enc(r * k + i);
                }
            }
            if (empty) {
                dead = 1;
                tmo++;
            } else {
                mism += m;
            }
            dead = __any_sync(0xffffffffu, dead);
        } else {
            for (u32 i = lane; i < k && !dead; i += 32) {
                u32 v = ld_poll(buf + i);
                for (u32 spin = 1; v == EMPTY && spin < maxspin; spin++) v = ld_poll(buf + i);
                if (v == EMPTY) {
                    dead = 1;
                    tmo++;
                } else {
                    mism += v != enc(r * k + i);
                }
            }
            dead = __any_sync(0xffffffffu, dead);
        }
        __syncwarp();
        if (lane == 0) {
            t1s[r - 1] = now();
            resets[r - 1] = tb - ta;
        }
    }
    if (mism) atomicAdd(out + 3, (u64)mism);
    if (mism) atomicOr(out + 9, 1ull << lane);
    if (stale) atomicAdd(out + 8, (u64)stale);
    if (tmo) atomicAdd(out + 4, (u64)tmo);
    if (lane == 0) out[1] = smid();
}
`

// P5Source returns the CUDA source of the P5 kernel for slot.
func P5Source(slot Slot) string {
	return common + strings.NewReplacer(
		"CTYPE", slot.CType, "PTXT", slot.PTX, "EMPTY", slot.Empty, "ENCODE", slot.Encode,
	).Replace(p5)
}
