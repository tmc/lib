// Memory-model litmus tests for one CUDA device. Each arm runs many trials
// between blocks launched cooperatively, one block per SM, and prints one
// line of outcome counts:
//
//	<arm> trials=<n> <outcome>=<count> ...
//
// or "<arm> unsupported" when the device code lacks an instruction the arm
// needs. The program only counts; which outcomes the PTX memory model
// allows is in cudalitmus.go.
//
// Built with -DLITMUS_NO_FENCES every fence is dropped, so outcomes the
// model forbids must appear.
//
// Exit status 77 means no device. Exit status 78 means the driver
// rejected the kernel's PTX as built by a newer toolkit than it supports.
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

enum Fence { NONE, SC, ACQ_REL, ACQUIRE };

__device__ unsigned unsupported, timedout;

// fence executes a gpu-scope fence of kind F and reports whether the
// device code has it: fence.acquire needs sm_90.
template <int F>
__device__ __forceinline__ bool fence() {
#ifndef LITMUS_NO_FENCES
  if constexpr (F == SC) {
    asm volatile("fence.sc.gpu;" ::: "memory");
  } else if constexpr (F == ACQ_REL) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
  } else if constexpr (F == ACQUIRE) {
#if __CUDA_ARCH__ >= 900
    asm volatile("fence.acquire.gpu;" ::: "memory");
#else
    return false;
#endif
  }
#endif
  return true;
}

__device__ __forceinline__ unsigned ld_relaxed(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed(unsigned* p, unsigned v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release(unsigned* p, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// spin polls *p until it holds at least want, giving up after about a
// second so a broken arm reports instead of hanging.
template <bool ACQ>
__device__ void spin(const unsigned* p, unsigned want) {
  for (long n = 0; (ACQ ? ld_acquire(p) : ld_relaxed(p)) < want; n++) {
    if (n > (1L << 24)) {
      atomicExch(&timedout, 1);
      return;
    }
    if (n > 64) __nanosleep(64);
  }
}

// Message passing. For each epoch e a producer block writes e to every
// word of a payload with all its threads and sets a flag to e from thread
// 0; its consumer block's thread 0 polls the flag, fences, and after a
// barrier every consumer thread reads the payload. A word that does not
// hold e is stale. The consumer acknowledges each epoch with a release
// store before the producer overwrites the payload.
//
// The publish modes, each run by every producer thread:
//
//	FENCE_BAR  store; fence.sc; bar.sync; thread 0: relaxed flag store
//	BAR_FENCE  store; bar.sync; thread 0: fence.sc; relaxed flag store
//	NO_BAR     store; fence.sc; thread 0: relaxed flag store
//
// Every producer thread but thread 0 sleeps before its stores, so thread
// 0 runs ahead of the rest of its warp and block, as a lane that took a
// divergent branch does: a barrier waits for them, and without one the
// flag can be seen before their stores.
enum Publish { FENCE_BAR, BAR_FENCE, NO_BAR };

constexpr int WORDS = 4096, EPOCHS = 1000, MP_THREADS = 256, SKEW_NS = 500;

template <int P, int CF, bool WAIT>
__global__ void mp(unsigned* flag, unsigned* ack, unsigned* payload, unsigned long long* stale) {
  const int pair = blockIdx.x / 2;
  unsigned* p = payload + (size_t)pair * WORDS;
  unsigned long long bad = 0;
  for (unsigned e = 1; e <= EPOCHS; e++) {
    if (blockIdx.x % 2 == 0) {
      if (threadIdx.x == 0) spin<true>(ack + pair, e - 1);
      __syncthreads();
      if (threadIdx.x != 0) __nanosleep(SKEW_NS);
      for (int i = threadIdx.x; i < WORDS; i += blockDim.x) p[i] = e;
      if (P != BAR_FENCE) fence<SC>();
      if (P != NO_BAR) __syncthreads();
      if (threadIdx.x == 0) {
        if (P == BAR_FENCE) fence<SC>();
        st_relaxed(flag + pair, e);
      }
    } else {
      if (threadIdx.x == 0) {
        if (WAIT) spin<false>(flag + pair, e);
        if (!fence<CF>()) unsupported = 1;
      }
      __syncthreads();
      for (int i = threadIdx.x; i < WORDS; i += blockDim.x) bad += p[i] != e;
      __syncthreads();
      if (threadIdx.x == 0) st_release(ack + pair, e);
    }
  }
  if (bad) atomicAdd(stale, bad);
}

// Store buffering and load buffering. Pairs of threads, lane 0 of the
// same warp in two blocks, meet at a counter for each iteration and then
// run, on fresh zeroed words x and y:
//
//	SB  T0: x = 1; fence; r0 = y     T1: y = 1; fence; r1 = x
//	LB  T0: r0 = y; fence; x = 1     T1: r1 = x; fence; y = 1
//
// with relaxed gpu-scope loads and stores.
constexpr int ITERS = 4000, SB_WARPS = 8;

template <bool LB, int F>
__global__ void sblb(unsigned* x, unsigned* y, unsigned* meet, unsigned* r0, unsigned* r1) {
  if (threadIdx.x % 32 != 0) return;
  const int pair = blockIdx.x / 2 * SB_WARPS + threadIdx.x / 32;
  const bool t0 = blockIdx.x % 2 == 0;
  for (int i = 0; i < ITERS; i++) {
    const size_t s = (size_t)pair * ITERS + i;
    atomicAdd(meet + s, 1);
    spin<false>(meet + s, 2);
    unsigned* mine = t0 ? x + s : y + s;
    const unsigned* other = t0 ? y + s : x + s;
    unsigned r;
    if (LB) {
      r = ld_relaxed(other);
      fence<F>();
      st_relaxed(mine, 1);
    } else {
      st_relaxed(mine, 1);
      fence<F>();
      r = ld_relaxed(other);
    }
    (t0 ? r0 : r1)[s] = r;
  }
}

enum Kind { MP, SBLB };

struct Arm {
  const char* name;
  Kind kind;
  void* fn;
};

#define MPARM(name, p, cf, wait) {name, MP, (void*)mp<p, cf, wait>}
#define SBARM(name, lb, f) {name, SBLB, (void*)sblb<lb, f>}

const Arm arms[] = {
    MPARM("mp/fence-bar/sc", FENCE_BAR, SC, true),
    MPARM("mp/fence-bar/acq_rel", FENCE_BAR, ACQ_REL, true),
    MPARM("mp/fence-bar/acquire", FENCE_BAR, ACQUIRE, true),
    MPARM("mp/fence-bar/none", FENCE_BAR, NONE, true),
    MPARM("mp/bar-fence/sc", BAR_FENCE, SC, true),
    MPARM("mp/bar-fence/acq_rel", BAR_FENCE, ACQ_REL, true),
    MPARM("mp/bar-fence/acquire", BAR_FENCE, ACQUIRE, true),
    MPARM("mp/bar-fence/none", BAR_FENCE, NONE, true),
    MPARM("mp/no-bar/sc", NO_BAR, SC, true),
    MPARM("mp/no-bar/acq_rel", NO_BAR, ACQ_REL, true),
    MPARM("mp/no-bar/acquire", NO_BAR, ACQUIRE, true),
    MPARM("mp/no-wait", BAR_FENCE, SC, false),
    SBARM("sb/none", false, NONE),
    SBARM("sb/acq_rel", false, ACQ_REL),
    SBARM("sb/sc", false, SC),
    SBARM("lb/none", true, NONE),
    SBARM("lb/acq_rel", true, ACQ_REL),
    SBARM("lb/sc", true, SC),
};

#define check(call)                                                \
  do {                                                             \
    cudaError_t e_ = (call);                                       \
    if (e_ != cudaSuccess) {                                       \
      fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e_));  \
      exit(1);                                                     \
    }                                                              \
  } while (0)

static void launch(const Arm& a, int blocks, int threads, void** args) {
  cudaError_t err = cudaLaunchCooperativeKernel(a.fn, blocks, threads, args, 0, 0);
  if (err == cudaErrorUnsupportedPtxVersion) {
    int drv = 0;
    cudaDriverGetVersion(&drv);
    fprintf(stderr, "toolchain mismatch: PTX from nvcc %d.%d, driver supports CUDA %d.%d\n",
            __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, drv / 1000, drv % 1000 / 10);
    exit(78);
  }
  check(err);
  check(cudaDeviceSynchronize());
}

// flags reads and clears the unsupported and timedout flags.
static void flags(unsigned* unsup, unsigned* timeout) {
  unsigned zero = 0;
  check(cudaMemcpyFromSymbol(unsup, unsupported, sizeof zero));
  check(cudaMemcpyFromSymbol(timeout, timedout, sizeof zero));
  check(cudaMemcpyToSymbol(unsupported, &zero, sizeof zero));
  check(cudaMemcpyToSymbol(timedout, &zero, sizeof zero));
}

int main(int argc, char** argv) {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    fprintf(stderr, "no CUDA device\n");
    return 77;
  }
  cudaDeviceProp prop;
  check(cudaGetDeviceProperties(&prop, 0));
  const int pairs = prop.multiProcessorCount / 2 < 32 ? prop.multiProcessorCount / 2 : 32;
  printf("# device %s sm_%d%d pairs=%d\n", prop.name, prop.major, prop.minor, pairs);

  const size_t sbn = (size_t)pairs * SB_WARPS * ITERS;
  unsigned *flag, *ack, *payload, *x, *y, *meet, *r0, *r1;
  unsigned long long* stale;
  check(cudaMalloc(&flag, pairs * sizeof *flag));
  check(cudaMalloc(&ack, pairs * sizeof *ack));
  check(cudaMalloc(&payload, (size_t)pairs * WORDS * sizeof *payload));
  check(cudaMalloc(&stale, sizeof *stale));
  check(cudaMalloc(&x, sbn * sizeof *x));
  check(cudaMalloc(&y, sbn * sizeof *y));
  check(cudaMalloc(&meet, sbn * sizeof *meet));
  check(cudaMalloc(&r0, sbn * sizeof *r0));
  check(cudaMalloc(&r1, sbn * sizeof *r1));
  unsigned* h0 = new unsigned[sbn];
  unsigned* h1 = new unsigned[sbn];

  for (const Arm& a : arms) {
    if (argc > 1 && strcmp(argv[1], a.name) != 0) continue;
    unsigned unsup = 0, timeout = 0;
    if (a.kind == MP) {
      check(cudaMemset(flag, 0, pairs * sizeof *flag));
      check(cudaMemset(ack, 0, pairs * sizeof *ack));
      check(cudaMemset(payload, 0, (size_t)pairs * WORDS * sizeof *payload));
      check(cudaMemset(stale, 0, sizeof *stale));
      void* args[] = {&flag, &ack, &payload, &stale};
      launch(a, 2 * pairs, MP_THREADS, args);
      flags(&unsup, &timeout);
      unsigned long long bad = 0;
      check(cudaMemcpy(&bad, stale, sizeof bad, cudaMemcpyDeviceToHost));
      const long long trials = (long long)pairs * EPOCHS * WORDS;
      if (!unsup && !timeout)
        printf("%s trials=%lld fresh=%lld stale=%llu\n", a.name, trials, trials - (long long)bad, bad);
    } else {
      check(cudaMemset(x, 0, sbn * sizeof *x));
      check(cudaMemset(y, 0, sbn * sizeof *y));
      check(cudaMemset(meet, 0, sbn * sizeof *meet));
      void* args[] = {&x, &y, &meet, &r0, &r1};
      launch(a, 2 * pairs, 32 * SB_WARPS, args);
      flags(&unsup, &timeout);
      check(cudaMemcpy(h0, r0, sbn * sizeof *h0, cudaMemcpyDeviceToHost));
      check(cudaMemcpy(h1, r1, sbn * sizeof *h1, cudaMemcpyDeviceToHost));
      long long c[4] = {};
      for (size_t i = 0; i < sbn; i++) c[2 * (h0[i] != 0) + (h1[i] != 0)]++;
      if (!unsup && !timeout)
        printf("%s trials=%zu 00=%lld 01=%lld 10=%lld 11=%lld\n", a.name, sbn, c[0], c[1], c[2], c[3]);
    }
    if (unsup) printf("%s unsupported\n", a.name);
    if (timeout) printf("%s timedout\n", a.name);
  }
  return 0;
}
