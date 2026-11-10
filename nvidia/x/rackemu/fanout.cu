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

// fanout_idle_until returns at or shortly after t.
__device__ __forceinline__ void fanout_idle_until(long long t) {
    while (fanout_now_ns() < t) __nanosleep(100);
}

// Outcomes, matching rackemu.Outcome.
#define FANOUT_READ 0
#define FANOUT_MISSED 1
#define FANOUT_OVERRUN 2
#define FANOUT_BAD_HEADER 3
#define FANOUT_NOT_RUN 255

#define FANOUT_RING 8
// The sequence words of different trays sit on different cache lines.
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

__global__ void rack_fanout(
    const unsigned char* net,        // [steps][slot_bytes] headers as hop 1 delivers them
    const long long* hop1_ns,        // [trays][steps] modeled hop-1 delay
    unsigned char* mailbox,          // [trays][FANOUT_RING][slot_bytes] tray memory
    unsigned long long* seq,         // [trays][FANOUT_SEQ_STRIDE] steps published
    unsigned long long* start,       // [1] latest rank arrival
    unsigned* bar,                   // start barrier flag
    long long* lat_ns,               // [ranks][steps] planned(s) to acknowledged read
    unsigned char* outcome,          // [ranks][steps]
    int steps, int gpus_per_tray, long long period_ns, long long deadline_ns,
    int slot_bytes, unsigned long long epoch) {
    if (threadIdx.x != 0) return;
    const int r = eg_emu_rank();
    const int tray = r / gpus_per_tray;
    const bool leader = r % gpus_per_tray == 0;
    unsigned char* box = mailbox + (size_t)tray * FANOUT_RING * slot_bytes;
    volatile unsigned long long* tseq = seq + (size_t)tray * FANOUT_SEQ_STRIDE;

    // Start every rank's clock from the same instant, 1 ms after the last
    // rank arrives.
    atomicMax(start, (unsigned long long)fanout_now_ns());
    eg_emu_nvlink_barrier(bar, eg_emu_num_ranks(), 1);
    const long long base = (long long)atomicAdd(start, 0ull) + 1000000;

    for (int s = 0; s < steps; ++s) {
        const long long planned = base + (long long)s * period_ns;
        const long long deadline = planned + deadline_ns;
        fanout_idle_until(planned);
        if (leader) {
            // Hop 1: the header arrives from the network.
            fanout_idle_until(planned + hop1_ns[(size_t)tray * steps + s]);
            // Hop 2: write it into tray memory, then publish.
            memcpy(box + (size_t)(s % FANOUT_RING) * slot_bytes, net + (size_t)s * slot_bytes, slot_bytes);
            __threadfence();
            *tseq = (unsigned long long)s + 1;
        }
        int out = FANOUT_MISSED;
        long long now;
        for (;;) {
            now = fanout_now_ns();
            if (*tseq > (unsigned long long)s) {
                __threadfence();
                out = fanout_check(box + (size_t)(s % FANOUT_RING) * slot_bytes, s, epoch);
                now = fanout_now_ns();
                if (out == FANOUT_READ && now > deadline) out = FANOUT_MISSED;
                break;
            }
            if (now > deadline) break;
            __nanosleep(100);
        }
        lat_ns[(size_t)r * steps + s] = now - planned;
        outcome[(size_t)r * steps + s] = (unsigned char)out;
    }
}
