package syncprobe

// AnySM, as a P5 kernel's psm, puts the producer in block 0 and the
// consumer in block 1.
const AnySM = 0xffffffff

// Kinds of work and of polling in the neighbour kernel, as it numbers
// them.
const (
	WorkArith  = 0 // multiply and add in registers
	WorkShared = 1 // loads from shared memory
	WorkGlobal = 2 // loads from global memory, a line per lane per repetition
	WorkBulk   = 3 // rounds of four 8 KB bulk copies from global to shared memory

	PollAcquire = 0 // ld.acquire.gpu
	PollRelaxed = 1 // ld.relaxed.gpu
	PollBackoff = 2 // ld.relaxed.gpu, then __nanosleep of 64 ns doubling to 1024 ns, as x/cudaready waits
)

// neighbour is the kernel of the neighbour probe: warp 0 of block 0 times
// iters repetitions of one kind of work, which warps 1 to nwork-1 do
// beside it, while lane 0 of each of warps 8 to 7+npoll, of block 0 or of
// block 1, polls a word that does not change until the work is done.
// Blocks have sixteen warps.
//
// ctl words are 64 bytes apart: 0 is the polled word, 1 counts the
// pollers that have started, 2 their polls, 3 those that reached maxspin
// polls before the work was done.
//
// out: 0 device ns, 1 sum of the work's results, 2 the pollers did not
// start, 3 worker's SM id, 4 the other block's SM id, 5 a bulk copy timed
// out.
const neighbour = `
extern "C" __global__ void neighbour(u64* out, u32* ctl, const u32* words, u64 nwords,
                                     u32 work, u32 nwork, u32 iters, u32 poll, u32 npoll, u32 where,
                                     u32 maxspin) {
    __shared__ Stream s;
    __shared__ volatile u32 table[1024];
    __shared__ volatile u32 go;
    extern __shared__ __align__(16) unsigned char dyn[];
    const u32 warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (blockIdx.x == 1 && threadIdx.x == 0) out[4] = smid();
    if (threadIdx.x == 0) go = 0;
    __syncthreads();

    if (warp >= 8) {
        if (lane != 0 || warp >= 8 + npoll || blockIdx.x != where) return;
        atomicAdd(ctl + 16, 1u);
        u32 spin = 0;
        if (poll == 0) {
            while (ld_acquire(ctl) == 0 && spin < maxspin) spin++;
        } else if (poll == 1) {
            while (ld_relaxed(ctl) == 0 && spin < maxspin) spin++;
        } else {
            for (u32 ns = 64; ld_relaxed(ctl) == 0 && spin < maxspin; ns = ns < 1024 ? 2 * ns : ns) {
                __nanosleep(ns);
                spin++;
            }
        }
        atomicAdd(ctl + 32, spin);
        if (spin == maxspin) atomicAdd(ctl + 48, 1u);
        return;
    }
    if (blockIdx.x != 0 || warp >= nwork) return;

    // Workers. Warp 0 starts the others once the pollers have started.
    u32 late = 0, acc = lane;
    for (u32 i = lane; i < 1024; i += 32) table[i] = i;
    if (lane == 0 && warp != 0) {
        u32 spin = 0;
        while (!go && spin < maxspin) spin++;
    }
    if (threadIdx.x == 0) {
        s.rounds = 0;
        s.stop = 0;
        s.timeout = 0;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(&s.mbar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        u32 spin = 0;
        while (ld_relaxed(ctl + 16) < npoll && spin < maxspin) spin++;
        late = spin == maxspin;
        go = 1;
    }
    __syncwarp();
    u64 t0 = now();
    if (work == 0) {
        for (u32 i = 0; i < iters; i++) acc = acc * 1664525u + i;
    } else if (work == 1) {
        for (u32 i = 0; i < iters; i++) acc += table[(acc + i * 33u + lane) & 1023u];
    } else if (work == 2) {
        for (u32 i = 0; i < iters; i++) acc += words[((u64)i * 32u + lane) * 16u % nwords];
    } else if (threadIdx.x == 0) {
        stream(&s, dyn, (const unsigned char*)words, nwords * 4u, 8192u, 4u, iters, maxspin);
    }
    __syncwarp();
    u64 t1 = now();
    atomicAdd(out + 1, (u64)acc);
    if (threadIdx.x != 0) return;
    st_word(ctl, 1u);
    out[0] = t1 - t0;
    out[2] = late;
    out[3] = smid();
    out[5] = s.timeout;
}
`

// NeighbourSource returns the CUDA source of the neighbour kernel.
func NeighbourSource() string { return common + neighbour }

// census records the SM each block of a grid runs on.
const census = `
extern "C" __global__ void census(u32* out) {
    if (threadIdx.x == 0) out[blockIdx.x] = smid();
}
`

// CensusSource returns the CUDA source of a kernel that stores the SM id
// of each block of its grid.
func CensusSource() string { return common + census }
