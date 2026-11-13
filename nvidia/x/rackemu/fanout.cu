// fanout.cu: the device half of the rack control plane's two-hop step
// fan-out, run on cudahostemu with one emulated GPU per rank.
//
// For each step s the planner writes the encoded descriptor header at
// planned(s) = base + s*period_ns. Hop 1 (network to tray) is modeled: the
// tray's leader, its first GPU, receives the header hop1_ns[tray*steps+s]
// later. Hop 2 is the leader's write of the header into the tray's mailbox,
// a ring of slots in tray memory, followed by a release of the tray's
// sequence word. Every GPU of the tray, the leader included, waits for the
// sequence word with a deadline, checks the header it reads, and records
// the time from planned(s) to its acknowledged read.
//
// With FANOUT_VIRTUAL defined (host emulation only), each rank keeps its
// own virtual clock instead of reading the host's: waiting until an
// instant jumps the clock to it, each clock read advances it by
// FANOUT_VIRTUAL_STEP_NS, and the leader stamps each slot it writes with
// its clock, which a reader's clock catches up to when it reads the slot.
// Every latency is then a function of the hop-1 delays and the protocol's
// own steps, not of how the host schedules the emulated GPUs. Waits that
// end by timing out need time to pass while a rank polls, so the planner's
// deadline check and the drills are not available in this mode.

#ifdef EG_EMU
__device__ __forceinline__ long long fanout_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

#else
__device__ __forceinline__ long long fanout_now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return (long long)t;
}

#endif

#ifdef FANOUT_VIRTUAL
#ifndef EG_EMU
#error FANOUT_VIRTUAL needs host emulation
#endif
#define FANOUT_VIRTUAL_STEP_NS 1
// A virtual run gives up on a wait after this long on the host clock, so a
// leader that never publishes ends the run instead of hanging it.
#define FANOUT_VIRTUAL_BACKSTOP std::chrono::seconds(10)
#define FANOUT_NOW() (vclk += FANOUT_VIRTUAL_STEP_NS)
#define FANOUT_IDLE_UNTIL(t) (vclk = vclk > (t) ? vclk : (t))
#else
#define FANOUT_NOW() fanout_now_ns()
#define FANOUT_IDLE_UNTIL(t) fanout_idle_until(t)
#endif

// fanout_idle_until returns at or shortly after t.
__device__ __forceinline__ void fanout_idle_until(long long t) {
    while (fanout_now_ns() < t) __nanosleep(100);
}

// Outcomes, matching rackemu.Outcome.
#define FANOUT_READ 0
#define FANOUT_MISSED 1
#define FANOUT_OVERRUN 2
#define FANOUT_BAD_HEADER 3
#define FANOUT_STOPPED 4

// Abort codes, from the stepdesc table.
#define FANOUT_ABORT_SPIN_EXHAUSTED 4u
#define FANOUT_ABORT_DEADLINE 7u
#define FANOUT_ABORT_RANK_LOST 18u

// Drills, matching rackemu.DrillKind, and the drill array's layout.
#define FANOUT_DROP_TRAY 1
#define FANOUT_CUT_TRAY 2
#define FANOUT_LATE_RANK 3
enum { DRILL_ABORT, DRILL_KIND, DRILL_TARGET, DRILL_STEP, DRILL_LEN };

// In abort mode a rank's wait has a backstop of this many deadlines, so a
// build without the planner's deadline check ends instead of hanging.
#define FANOUT_BACKSTOP 10

#define FANOUT_RING 8
// The sequence and ack words of different trays and ranks sit on
// different cache lines.
#define FANOUT_SEQ_STRIDE 8

__device__ __forceinline__ unsigned long long fanout_load_u64(const unsigned char* p) {
    unsigned long long v;
    memcpy(&v, p, 8);
    return v;
}

__device__ __forceinline__ unsigned fanout_load_u32(const unsigned char* p) {
    unsigned v;
    memcpy(&v, p, 4);
    return v;
}

// fanout_check returns the outcome of reading step s from slot.
__device__ int fanout_check(const unsigned char* slot, int s, unsigned long long epoch) {
    if (fanout_load_u32(slot) != 0x43534453u) return FANOUT_BAD_HEADER;  // stepdesc.Magic
    const unsigned long long step = fanout_load_u64(slot + 24);
    if (step != (unsigned long long)s) return step > (unsigned long long)s ? FANOUT_OVERRUN : FANOUT_BAD_HEADER;
    if (fanout_load_u64(slot + 16) != epoch) return FANOUT_BAD_HEADER;
    return FANOUT_READ;
}

// fanout_watch is the planner's deadline check: it waits for every rank
// to acknowledge each step and, when one has not by the step's deadline,
// raises the abort word.
__device__ void fanout_watch(volatile unsigned long long* ack, unsigned* abort_word, long long* abort_at,
                             long long base, int steps, long long period_ns, long long deadline_ns) {
    const int nr = eg_emu_num_ranks();
    for (int s = 0; s < steps; ++s) {
        const long long deadline = base + (long long)s * period_ns + deadline_ns;
        for (;;) {
            bool all = true;
            for (int q = 0; q < nr && all; ++q) all = ack[(size_t)q * FANOUT_SEQ_STRIDE] > (unsigned long long)s;
            if (all) break;
            const long long now = fanout_now_ns();
#ifndef FANOUT_NO_DEADLINE
            if (now > deadline) {
                *abort_at = now - base;
                __threadfence();
                atomicCAS(abort_word, 0u, FANOUT_ABORT_DEADLINE);
                return;
            }
#endif
            if (now > deadline + FANOUT_BACKSTOP * deadline_ns) return;
            __nanosleep(100);
        }
    }
}

__global__ void rack_fanout(
    const unsigned char* net,        // [steps][slot_bytes] headers as hop 1 delivers them
    const long long* hop1_ns,        // [trays][steps] modeled hop-1 delay
    unsigned char* mailbox,          // [trays][FANOUT_RING][slot_bytes] tray memory
    long long* stamp,                // [trays][FANOUT_RING] virtual time of each slot's write
    unsigned long long* seq,         // [trays][FANOUT_SEQ_STRIDE] steps published
    unsigned long long* ack,         // [ranks][FANOUT_SEQ_STRIDE] steps acknowledged
    unsigned* abort_word,            // [1] the planner's abort word
    long long* abort_at,             // [1] ns after base the abort word was raised
    long long* stop,                 // [ranks][2] ns after base the rank stopped, and why
    const long long* drill,          // [DRILL_LEN]
    unsigned long long* start,       // [1] latest rank arrival
    unsigned* bar,                   // start barrier flag
    long long* lat_ns,               // [ranks][steps] planned(s) to acknowledged read
    unsigned char* outcome,          // [ranks][steps]
    int steps, int gpus_per_tray, long long period_ns, long long deadline_ns,
    int slot_bytes, unsigned long long epoch) {
    const int r = eg_emu_rank();
    const int tray = r / gpus_per_tray;
    const bool leader = r % gpus_per_tray == 0;
    unsigned char* box = mailbox + (size_t)tray * FANOUT_RING * slot_bytes;
    volatile unsigned long long* tseq = seq + (size_t)tray * FANOUT_SEQ_STRIDE;
    volatile unsigned long long* vack = ack;
    volatile unsigned* vabort = abort_word;
    const bool abort_mode = drill[DRILL_ABORT] != 0;
    const int kind = (int)drill[DRILL_KIND], target = (int)drill[DRILL_TARGET], at = (int)drill[DRILL_STEP];

    // Start every rank's clock from the same instant, 1 ms after the last
    // rank arrives.
#ifdef FANOUT_VIRTUAL
    long long vclk = 0;
    const long long base = 1000000;
    (void)start;
    (void)bar;
#else
    atomicMax(start, (unsigned long long)fanout_now_ns());
    eg_emu_nvlink_barrier(bar, eg_emu_num_ranks(), 1);
    const long long base = (long long)atomicAdd(start, 0ull) + 1000000;
#endif

    // Thread 1 of rank 0 is the planner's deadline check; thread 0 of each
    // rank is the rank.
    if (threadIdx.x == 1) {
        if (r == 0 && abort_mode) fanout_watch(vack, abort_word, abort_at, base, steps, period_ns, deadline_ns);
        return;
    }
    if (threadIdx.x != 0) return;

    int s = 0;
    unsigned cause = 0;
    for (; s < steps && cause == 0; ++s) {
        const long long planned = base + (long long)s * period_ns;
        const long long deadline = planned + deadline_ns;
        if (kind == FANOUT_DROP_TRAY && tray == target && s == at) {
            cause = FANOUT_ABORT_RANK_LOST;  // the tray is gone
            break;
        }
        FANOUT_IDLE_UNTIL(planned);
        if (leader && !(kind == FANOUT_CUT_TRAY && tray == target && s >= at)) {
            // Hop 1: the header arrives from the network.
            FANOUT_IDLE_UNTIL(planned + hop1_ns[(size_t)tray * steps + s]);
#ifdef FANOUT_VIRTUAL
            // No period paces a virtual leader, so it reuses a slot only
            // once every rank of the tray has acknowledged the step that
            // used it.
            if (s >= FANOUT_RING) {
                const auto backstop = std::chrono::steady_clock::now() + FANOUT_VIRTUAL_BACKSTOP;
                for (int q = tray * gpus_per_tray; q < (tray + 1) * gpus_per_tray && q < eg_emu_num_ranks(); ++q)
                    while (vack[(size_t)q * FANOUT_SEQ_STRIDE] < (unsigned long long)(s - FANOUT_RING + 1) &&
                           std::chrono::steady_clock::now() < backstop)
                        __nanosleep(100);
            }
#endif
            // Hop 2: write it into tray memory, then publish.
            memcpy(box + (size_t)(s % FANOUT_RING) * slot_bytes, net + (size_t)s * slot_bytes, slot_bytes);
#ifdef FANOUT_VIRTUAL
            stamp[(size_t)tray * FANOUT_RING + s % FANOUT_RING] = FANOUT_NOW();
#endif
            __threadfence();
            *tseq = (unsigned long long)s + 1;
        }
        if (kind == FANOUT_LATE_RANK && r == target && s == at) {
            // The rank is busy past the deadline and does not poll.
            fanout_idle_until(planned + deadline_ns * 3 / 2);
        }
        int out = FANOUT_MISSED;
        long long now;
#ifdef FANOUT_VIRTUAL
        // Polling takes no virtual time; the read below catches up to the
        // leader's write.
        const auto backstop = std::chrono::steady_clock::now() + FANOUT_VIRTUAL_BACKSTOP;
        while (*tseq <= (unsigned long long)s && std::chrono::steady_clock::now() < backstop) __nanosleep(100);
        if (*tseq > (unsigned long long)s) {
            __threadfence();
            FANOUT_IDLE_UNTIL(stamp[(size_t)tray * FANOUT_RING + s % FANOUT_RING]);
            out = fanout_check(box + (size_t)(s % FANOUT_RING) * slot_bytes, s, epoch);
        }
        now = FANOUT_NOW();
        if (out == FANOUT_READ && now > deadline) out = FANOUT_MISSED;
#else
        for (;;) {
            now = fanout_now_ns();
            if (abort_mode && *vabort != 0) {
                cause = *vabort;
                out = FANOUT_STOPPED;
                break;
            }
            if (*tseq > (unsigned long long)s) {
                __threadfence();
                out = fanout_check(box + (size_t)(s % FANOUT_RING) * slot_bytes, s, epoch);
                now = fanout_now_ns();
                if (out == FANOUT_READ && now > deadline) out = FANOUT_MISSED;
                break;
            }
            // In abort mode the planner owns the deadline; the rank waits
            // for the header or the abort word, up to its backstop.
            if (abort_mode ? now > deadline + FANOUT_BACKSTOP * deadline_ns : now > deadline) {
                if (abort_mode) cause = FANOUT_ABORT_SPIN_EXHAUSTED;
                break;
            }
            __nanosleep(100);
        }
#endif
        lat_ns[(size_t)r * steps + s] = now - planned;
        outcome[(size_t)r * steps + s] = (unsigned char)out;
        if (out != FANOUT_STOPPED && cause == 0) vack[(size_t)r * FANOUT_SEQ_STRIDE] = (unsigned long long)s + 1;
    }
    if (cause != 0) {
        stop[2 * r] = fanout_now_ns() - base;
        stop[2 * r + 1] = cause;
    }
    for (; s < steps; ++s) {
        if (outcome[(size_t)r * steps + s] == 0xff) outcome[(size_t)r * steps + s] = FANOUT_STOPPED;
    }
}
