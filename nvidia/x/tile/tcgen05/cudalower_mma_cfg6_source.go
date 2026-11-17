package tcgen05

// mmaCfg6HandPrefix is the hand-written G1 helpers and template, with no
// Torch binding or G2 launcher. It compiles for sm_90a; its numerics are
// unmeasured on device.
const CUDALowerMMACfg6HandPrefix = `
// NVFP4 (E2M1 + E4M3 block scales + FP32 global) W4A16 routed experts for
// the moe8 model on H200 (sm_90a). Hand-written.
//
// K1 moe_gemm<true>:  inter[p] = silu(x[tok] W_gate^T) * (x[tok] W_up^T)
// K2 moe_gemm<false>: y[p]     = inter[p] W_2^T
// K3 moe_norm_sum:    out[t]   = sum_k g_k rmsnorm(y[t*8+k] * (1 + w))
//
// p = token*8 + slot indexes a (token, routed expert) pair; only local pairs
// are written and read. Weights are pre-packed by prepare() (see pack_*).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace moe {

constexpr int H = 4096;      // d_hidden
constexpr int I = 4096;      // d_expert
constexpr int NLOC = 32;     // local experts
constexpr int TOPK = 8;

__device__ __forceinline__ void griddep_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void griddep_launch() {
  asm volatile("griddepcontrol.launch_dependents;");
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(0u), "r"(sel));
  return r;
}

// bf16x2 of (s, s) where s = sf * 2^118, for the E4M3 byte selected by sel
// (sel puts the byte in bytes 0 and 2, zeros in 1 and 3).
template <bool FAST>
__device__ __forceinline__ uint32_t scale2(uint32_t w, uint32_t sel) {
  uint32_t b = prmt(w, sel);
  if (FAST) {
    // Normal, positive E4M3: shift into bf16's exponent/mantissa and rebias.
    return b * 16u + 0x77007700u;
  } else {
    uint32_t byte = b & 0xff;
    // E4M3 NaN (0x7f, 0xff) scales give NaN, as in the reference (found by
    // egraph-expander's exhaustive scale test).
    if ((byte & 0x7f) == 0x7f) return 0x7fc07fc0u;
    // Exact E4M3 decode (handles zero and subnormals).
    uint32_t e = (byte >> 3) & 0xf, m = byte & 7;
    float v = e ? ldexpf(1.0f + m * 0.125f, (int)e - 7) : ldexpf((float)m, -9);
    if (byte & 0x80) v = -v;
    v = ldexpf(v, 118);
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    uint32_t u = *reinterpret_cast<uint16_t*>(&h);
    return u | (u << 16);
  }
}

__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One 8-code word -> the four A registers, unscaled (v * 2^-126 as bf16).
// Layout written by prepare(): a0 mags 6-8 sign 15, a1 mags 3-5 sign 12,
// a2 mags 0-2 sign 14, a3 mags 9-11 sign 13; high element at +16.
__device__ __forceinline__ void dequant(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                        uint32_t& a3) {
  constexpr uint32_t M = 0x81C081C0u, MAG = 0x01C001C0u, SGN = 0x80008000u;
  a0 = q & M;
  a1 = (q << 3) & M;
  a2 = ((q << 6) & MAG) | ((q << 1) & SGN);
  a3 = ((q >> 3) & MAG) | ((q << 2) & SGN);
}

// dequant for the layout _SRC9 in prepare() (egraph-expander's search): 9
// integer instructions instead of 11, the same four registers. Bit sources
// of bf16 bits 6-8, 15, 22-24, 31: a0 q 6-8 15 22-24 31, a1 2-4 11 18-20 27,
// a2 28-30 5 12-14 21, a3 0 1 10 9 16 17 26 25.
__device__ __forceinline__ void dequant9(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                         uint32_t& a3) {
  constexpr uint32_t M = 0x81C081C0u, C1 = 0x01000100u, C2 = 0x80C080C0u;
  a0 = q & M;
  a1 = (q << 4) & M;
  a2 = __funnelshift_l(q, q, 10) & M;
  a3 = ((q >> 2) & C1) | ((q << 6) & C2);
}

// dequant for the layout _SRC16 (egraph-expander's bitopt): words q0, q1 a
// lane loads together, decoded jointly in 16 integer instructions, 8 per
// word. a[4j + r] is register r of word j, in dequant9's order.
__device__ __forceinline__ void dequant16(uint32_t q0, uint32_t q1, uint32_t (&a)[8]) {
  constexpr uint32_t M = 0x81C081C0u;
  a[0] = (q0 << 2) & M;
  a[1] = (q0 << 6) & M;
  a[2] = __funnelshift_l(q0, q0, 12) & M;
  a[3] = (q1 << 4) & M;
  a[4] = __funnelshift_l(q1, q1, 10) & M;
  a[5] = __funnelshift_l(q1, q1, 14) & M;
  a[6] = __byte_perm(q0, q1, 0x4163) & M;
  a[7] = (q0 & 0x01800180u) | (q1 & 0x80408040u);
}

struct Route {
  int cnt[NLOC];
  int off[NLOC];
  int cur[NLOC];
  int ntg[NLOC];
  int items[NLOC + 1];
};

// Builds per-local-expert pair lists in shared memory. list[off[e] + i] is
// the i-th pair p = token*8 + slot routed to local expert e.
__device__ void build_routes(Route& r, uint16_t* list, const int* ids, int npairs, int local_start,
                             int units, int tg) {
  int tid = threadIdx.x;
  if (tid < NLOC) {
    r.cnt[tid] = 0;
    r.cur[tid] = 0;
  }
  __syncthreads();
  for (int j = tid; j < npairs; j += blockDim.x) {
    unsigned e = (unsigned)(ids[j] - local_start);
    if (e < NLOC) atomicAdd(&r.cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int o = 0, it = 0;
    for (int e = 0; e < NLOC; e++) {
      r.off[e] = o;
      o += r.cnt[e];
      int n = (r.cnt[e] + tg - 1) / tg;
      r.ntg[e] = n;
      r.items[e] = it;
      it += units * n;
    }
    r.items[NLOC] = it;
  }
  __syncthreads();
  // Scatter in increasing j with one warp, so every CTA builds the same
  // lists: token groups of one expert are split across CTAs.
  if (tid < 32) {
    const unsigned lt = (1u << tid) - 1;
    for (int j0 = 0; j0 < npairs; j0 += 32) {
      const int j = j0 + tid;
      unsigned e = j < npairs ? (unsigned)(ids[j] - local_start) : ~0u;
      const bool ok = e < NLOC;
      const unsigned peers = __match_any_sync(0xffffffffu, ok ? e : ~0u);
      const int base = ok ? r.cur[e] : 0;
      __syncwarp();
      if (ok) {
        list[r.off[e] + base + __popc(peers & lt)] = (uint16_t)j;
        if ((peers >> tid) == 1u) r.cur[e] = base + __popc(peers);
      }
      __syncwarp();
    }
  }
  __syncthreads();
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count));
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile(
        "{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}"
        : "=r"(ok)
        : "r"(bar), "r"(parity)
        : "memory");
  } while (!ok);
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(n)
               : "memory");
}

// Bulk copy of n bytes into shared memory, completing on bar.
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
          dst),
      "l"(src), "r"(n), "r"(bar)
      : "memory");
}

__device__ __forceinline__ float silu(float v) { return v / (1.0f + __expf(-v)); }

constexpr int WSTAGE = 4608;  // weight bytes per unit per stage: 256 k, two tiles + scales
constexpr int XSTAGE = 512;   // activation bytes per row per stage: 256 bf16
constexpr int NSTAGE_UNIT = 16;

struct Item {
  int e, rg, base, nt;
};

// Items are (expert, row group, token group), token group fastest so the
// groups that share a slab of weights run at the same time.
template <int TG, int RG>
__device__ __forceinline__ Item decode_item(const Route& rt, int it) {
  Item x;
  int e = 0;
  while (rt.items[e + 1] <= it) e++;
  const int loc = it - rt.items[e];
  const int ntg = rt.ntg[e];
  const int tg = loc % ntg;
  x.e = e;
  x.rg = loc / ntg;
  x.base = rt.off[e] + tg * TG;
  x.nt = min(TG, rt.cnt[e] - tg * TG);
  return x;
}

// Runs f.operator()<NN>() for the smallest power of two NN <= NTN that
// covers nn n-tiles, except exactly 3 when NTN is 4 (bench5 4718ca50abb84747:
// 1.5-2% at bs128/256 on config 6).
template <int NTN, typename F>
__device__ __forceinline__ void by_tiles(int nn, F& f) {
  if constexpr (NTN > 1) {
    if (nn <= NTN / 2) {
      by_tiles<NTN / 2>(nn, f);
      return;
    }
  }
  if constexpr (NTN == 4) {
    if (nn == 3) {
      f.template operator()<3>();
      return;
    }
  }
  f.template operator()<NTN>();
}

// The post-expert norm fused into GEMM2 (Args.mask bit 4). GEMM1 zeroes
// ss, cnt and the output rows of tokens with no local pair. GEMM2 adds each
// pair's sum of squares of y*w1 into ss and the units it finished into
// cnt[token]; the block that finishes a token's last unit writes out[token]
// with moe_norm_sum's math.
struct Norm {
  float* ss;  // [M*8]; null when moe_norm_sum runs instead
  int* cnt;   // [M]
  const float* w1;
  const float* tw;
  __nv_bfloat16* out;
};

__device__ __forceinline__ int local_pairs(const int* ids, int tok, int local_start) {
  int n = 0;
#pragma unroll
  for (int k = 0; k < TOPK; k++) n += (unsigned)(ids[tok * TOPK + k] - local_start) < NLOC;
  return n;
}

// out[tok] = sum over local slots k of g_k * rmsnorm(y[tok*8+k] * w1), by
// threads tid < nthr. y and ss were written by other blocks: read them
// through L2.
__device__ void norm_token(const Norm& nm, const __nv_bfloat16* Y, const int* ids, int local_start,
                           int tok, int tid, int nthr) {
  float fac[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    const int p = tok * TOPK + k;
    fac[k] = (unsigned)(ids[p] - local_start) < NLOC
                 ? nm.tw[p] * rsqrtf(__ldcg(&nm.ss[p]) / H + 1e-8f)
                 : 0.f;
  }
  for (int c = tid; c < H / 8; c += nthr) {
    float o[8];
#pragma unroll
    for (int q = 0; q < 8; q++) o[q] = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      if (fac[k] == 0.f) continue;
      const uint4 u = __ldcg(reinterpret_cast<const uint4*>(Y + (size_t)(tok * TOPK + k) * H) + c);
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float2 f = __bfloat1622float2(h[q]);
        o[2 * q] += fac[k] * f.x;
        o[2 * q + 1] += fac[k] * f.y;
      }
    }
    const float4* wp = reinterpret_cast<const float4*>(nm.w1 + c * 8);
    const float4 wa = wp[0], wb = wp[1];
    const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
    uint4 u;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
    for (int q = 0; q < 4; q++)
      h[q] = __floats2bfloat162_rn(o[2 * q] * wv[2 * q], o[2 * q + 1] * wv[2 * q + 1]);
    reinterpret_cast<uint4*>(nm.out + (size_t)tok * H)[c] = u;
  }
}

// GEMM1 (w13, SwiGLU epilogue) when G1, else GEMM2 (w2).
//
// A block owns an item: U units for up to 8*NTN tokens (pairs). A unit is
// two 16-row tiles over all of K. G1: tile 0 = gate rows 16r.., tile 1 =
// the matching up rows. G2: tile i = output rows 32r + 16i ...
//
// Warps WPB = U*KS .. WPB+P-1 are producers; producer p owns the stages q
// with q % P == p. Per stage of 256 k its lanes bulk-copy each unit's 4608
// weight bytes and each token's 512 activation bytes into a ring of STAGES
// buffers (full/empty mbarriers), running ahead across items. STAGES is a
// multiple of P, so each ring slot has one producer. Consumer warp w takes unit w / KS and the stages hs with
// hs % KS == w % KS; the KS partial sums of a unit are added through
// shared memory before the epilogue. Block b takes items b, b + grid, ...
// STAGES is a multiple of KS (see slot below).
//
// The launch bounds name a minimum of one block per SM. Without it ptxas
// picks its own register target: the M1 schedule (2 units, KS 2, 6 stages,
// 3 producers) then spills 4 item-loop scalars at 56 registers. Shared
// memory, not registers, limits every schedule's blocks per SM.
template <int NTN, bool G1, bool FAST, int U, int KS, int STAGES, int COMPUTE, int P>
__global__ void __launch_bounds__((U * KS + P) * 32, 1)
    moe_gemm(const uint8_t* __restrict__ W, const float* __restrict__ gsx,
             const __nv_bfloat16* __restrict__ X, const int* __restrict__ ids, int M,
             int local_start, __nv_bfloat16* __restrict__ Y, Norm nm) {
  constexpr int WPB = U * KS;
  constexpr int TG = 8 * NTN;
  constexpr int UNITS = G1 ? I / 16 : H / 32;
  constexpr int RG = UNITS / U;
  constexpr int SBYTES = U * WSTAGE + TG * XSTAGE;
  constexpr int ROW = G1 ? H : I;
  constexpr int ACC = 2 * NTN * 4;  // accumulator floats per lane
  // The ring is split per k slice: stage q (k slice q % KS) uses slot
  // (q % KS) * D + (q / KS) % D, so each slot is filled and drained in order
  // by one set of U warps and mbarrier parity never skips a phase.
  static_assert(STAGES % KS == 0, "STAGES must be a multiple of KS");
  static_assert(STAGES % P == 0, "STAGES must be a multiple of P");
  constexpr int D = STAGES / KS;
  static_assert(U <= 32, "one producer lane per unit");
  auto slot = [](int q) { return (q % KS) * D + (q / KS) % D; };
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Route rt;
  __shared__ __align__(8) uint64_t full[STAGES], empty[STAGES];
  __shared__ int fin[G1 ? 1 : TG], nfin;

  griddep_launch();
  if (G1 && nm.ss) {
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x, di = gridDim.x * blockDim.x;
    for (int i = i0; i < M * TOPK; i += di) nm.ss[i] = 0.f;
    for (int i = i0; i < M; i += di) nm.cnt[i] = 0;
    const int w0 = i0 >> 5, dw = di >> 5, l = threadIdx.x & 31;
    for (int tok = w0; tok < M; tok += dw)
      if (local_pairs(ids, tok, local_start) == 0)
        for (int c = l; c < H / 8; c += 32)
          reinterpret_cast<uint4*>(nm.out + (size_t)tok * H)[c] = make_uint4(0, 0, 0, 0);
  }
  if (threadIdx.x == 0) nfin = 0;
  float* red = reinterpret_cast<float*>(smem + STAGES * SBYTES);
  uint16_t* s_list =
      reinterpret_cast<uint16_t*>(smem + STAGES * SBYTES + (KS > 1 ? WPB * 32 * ACC * 4 : 0));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; s++) {
      mbar_init(smem_u32(&full[s]), 1);
      mbar_init(smem_u32(&empty[s]), U);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  build_routes(rt, s_list, ids, M * TOPK, local_start, RG, TG);
  const int total = rt.items[NLOC];
  const uint32_t ring = smem_u32(smem);

  if (warp >= WPB) {
    const int pw = warp - WPB;
    // Lane 0 posts the stage's byte count; lanes u < U copy unit u and
    // lanes j < nt copy token row j, so the copies issue in parallel.
    int q = 0;
    for (int it = blockIdx.x; it < total; it += gridDim.x) {
      const Item x = decode_item<TG, RG>(rt, it);
      const uint8_t* wsrc = W + (size_t)(x.e * UNITS + x.rg * U) * NSTAGE_UNIT * WSTAGE;
      const __nv_bfloat16* xrow[TG / 32 + 1];
#pragma unroll
      for (int r = 0; r * 32 < TG; r++) {
        const int j = r * 32 + lane;
        const int p = j < x.nt ? s_list[x.base + j] : 0;
        xrow[r] = X + (size_t)(G1 ? p / TOPK : p) * ROW;
      }
      auto load_w = [&](int hs, int s) {
        const uint32_t bar = smem_u32(&full[s]);
        // Diagnostics: compute 6 loads nothing (stages complete empty), 7
        // loads the weights but no activations.
        if (lane == 0)
          mbar_expect(bar, COMPUTE == 6 ? 0 : U * WSTAGE + (COMPUTE == 7 ? 0 : x.nt * XSTAGE));
        __syncwarp();
        if (COMPUTE != 6 && lane < U)
          tma_load(ring + s * SBYTES + lane * WSTAGE,
                   wsrc + ((size_t)lane * NSTAGE_UNIT + hs) * WSTAGE, WSTAGE, bar);
      };
      auto load_x = [&](int hs, int s) {
        if constexpr (COMPUTE == 6 || COMPUTE == 7) return;
#pragma unroll
        for (int r = 0; r * 32 < TG; r++) {
          const int j = r * 32 + lane;
          if (j < x.nt)
            tma_load(ring + s * SBYTES + U * WSTAGE + j * XSTAGE, xrow[r] + hs * 256, XSTAGE,
                     smem_u32(&full[s]));
        }
      };
      int hs = 0;
      if (!G1 && q == 0) {
        // GEMM2 reads GEMM1's output. Before waiting for it, fill the ring
        // with weights (stages 0..STAGES-1 take distinct slots).
        for (; hs < STAGES; hs++)
          if (hs % P == pw) load_w(hs, slot(hs));
        griddep_wait();
        for (int h = 0; h < STAGES; h++)
          if (h % P == pw) load_x(h, slot(h));
        q = STAGES;
      }
      for (; hs < NSTAGE_UNIT; hs++, q++) {
        if (q % P != pw) continue;
        const int s = slot(q), n = q / KS / D;
        if (n > 0) mbar_wait(smem_u32(&empty[s]), (n - 1) & 1);
        load_w(hs, s);
        load_x(hs, s);
      }
    }
    if (!G1 && q == 0) griddep_wait();
    return;
  }

  const int g = lane >> 2, t = lane & 3;
  const int uw = warp / KS, ks = warp % KS;
  int q0 = 0;
  for (int it = blockIdx.x; it < total; it += gridDim.x, q0 += NSTAGE_UNIT) {
    const Item x = decode_item<TG, RG>(rt, it);
    const int r = x.rg * U + uw;
    const int nn = (x.nt + 7) >> 3;  // n-tiles holding real tokens

    float acc[2][NTN][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int n = 0; n < NTN; n++)
#pragma unroll
        for (int k = 0; k < 4; k++) acc[i][n][k] = 0.f;

    // The k loop over NN n-tiles. Tiles past the item's tokens multiply
    // stale shared memory into accumulator columns the epilogue skips, so
    // the mma needs no per-tile guard (which cost a WARPSYNC per mma).
    auto kloop = [&]<int NN>() {
      for (int hs = ks; hs < NSTAGE_UNIT; hs += KS) {
        const int q = q0 + hs;
        const int s = slot(q);
        mbar_wait(smem_u32(&full[s]), (q / KS / D) & 1);
        const uint8_t* st = smem + s * SBYTES + uw * WSTAGE;
        const uint8_t* xs = smem + s * SBYTES + U * WSTAGE + g * XSTAGE + t * 32;
        const uint2 scw[2] = {*reinterpret_cast<const uint2*>(st + lane * 8),
                              *reinterpret_cast<const uint2*>(st + 256 + lane * 8)};
        if constexpr (COMPUTE) {
#pragma unroll
          for (int cc = 0; cc < 4; cc++) {
            // Scales: byte 2cc + h of the lane's 8 bytes is row g + 8h.
            const uint32_t selg = (cc & 1) ? 0x4242u : 0x4040u;
            const uint32_t selh = (cc & 1) ? 0x4343u : 0x4141u;
            uint32_t sv[2][2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
              const uint32_t w = (cc >> 1) ? scw[i].y : scw[i].x;
              sv[i][0] = scale2<FAST>(w, selg);
              sv[i][1] = scale2<FAST>(w, selh);
            }
            uint4 wq[2];
#pragma unroll
            for (int i = 0; i < 2; i++)
              wq[i] = *reinterpret_cast<const uint4*>(st + 512 + (cc * 2 + i) * 512 + lane * 16);
            // Half kh of the 64 k: words 2kh and 2kh+1 of each tile, one uint4
            // of x per n-tile, so 4*NN B registers are live, not 8*NN.
#pragma unroll
            for (int kh = 0; kh < 2; kh++) {
              uint4 bx[NN];
#pragma unroll
              for (int n = 0; n < NN; n++)
                bx[n] = reinterpret_cast<const uint4*>(xs + n * 8 * XSTAGE + cc * 128)[kh];
#pragma unroll
              for (int i = 0; i < 2; i++) {
                uint32_t pa[8];
                if constexpr (COMPUTE >= 5)
                  dequant16(kh == 0 ? wq[i].x : wq[i].z, kh == 0 ? wq[i].y : wq[i].w, pa);
#pragma unroll
                for (int k1 = 0; k1 < 2; k1++) {
                  const uint32_t qw = kh == 0 ? (k1 == 0 ? wq[i].x : wq[i].y)
                                              : (k1 == 0 ? wq[i].z : wq[i].w);
                  uint32_t a0 = qw, a1 = qw, a2 = qw, a3 = qw;
                  if constexpr (COMPUTE != 2) {
                    if constexpr (COMPUTE >= 5) {
                      a0 = pa[4 * k1];
                      a1 = pa[4 * k1 + 1];
                      a2 = pa[4 * k1 + 2];
                      a3 = pa[4 * k1 + 3];
                    } else if constexpr (COMPUTE == 4) {
                      dequant9(qw, a0, a1, a2, a3);
                    } else {
                      dequant(qw, a0, a1, a2, a3);
                    }
                    a0 = bmul(a0, sv[i][0]);
                    a1 = bmul(a1, sv[i][1]);
                    a2 = bmul(a2, sv[i][0]);
                    a3 = bmul(a3, sv[i][1]);
                  }
                  if constexpr (COMPUTE == 3) {
                    acc[i][0][0] += __uint_as_float(a0 ^ a1 ^ a2 ^ a3);
                    continue;
                  }
#pragma unroll
                  for (int n = 0; n < NN; n++) {
                    const uint32_t b0 = k1 ? bx[n].z : bx[n].x;
                    const uint32_t b1 = k1 ? bx[n].w : bx[n].y;
                    mma(acc[i][n], a0, a1, a2, a3, b0, b1);
                  }
                }
              }
            }
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_u32(&empty[s]));
      }
    };
    by_tiles<NTN>(nn, kloop);

    if (KS > 1) {
      // Add the KS partial sums of each unit; warp ks == 0 keeps the total.
      float* mine = red + (warp * 32 + lane) * ACC;
      if (ks != 0) {
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
          for (int n = 0; n < NTN; n++)
#pragma unroll
            for (int k = 0; k < 4; k++) mine[(i * NTN + n) * 4 + k] = acc[i][n][k];
      }
      asm volatile("bar.sync 1, %0;" ::"r"(WPB * 32) : "memory");
      if (ks == 0) {
#pragma unroll
        for (int o = 1; o < KS; o++) {
          const float* other = mine + o * 32 * ACC;
#pragma unroll
          for (int i = 0; i < 2; i++)
#pragma unroll
            for (int n = 0; n < NTN; n++)
#pragma unroll
              for (int k = 0; k < 4; k++) acc[i][n][k] += other[(i * NTN + n) * 4 + k];
        }
      }
      asm volatile("bar.sync 1, %0;" ::"r"(WPB * 32) : "memory");
      if (ks != 0) continue;
    }

    // Epilogue. acc[i][n]: c0 (row g, col 2t), c1 (row g, col 2t+1),
    // c2 (row g+8, col 2t), c3 (row g+8, col 2t+1).
    const float gs = gsx[x.e];
    float w1r[2][2] = {};
    if (!G1 && nm.ss) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        w1r[i][0] = nm.w1[32 * r + 16 * i + g];
        w1r[i][1] = nm.w1[32 * r + 16 * i + g + 8];
      }
    }
#pragma unroll
    for (int n = 0; n < NTN; n++) {
#pragma unroll
      for (int cb = 0; cb < 2; cb++) {
        const int j = n * 8 + 2 * t + cb;
        const bool ok = j < x.nt;
        const int p = ok ? s_list[x.base + j] : 0;
        __nv_bfloat16* yp = Y + (size_t)p * (G1 ? I : H);
        if (G1) {
          if (!ok) continue;
          const int row = 16 * r + g;
          float g0 = acc[0][n][cb] * gs, u0 = acc[1][n][cb] * gs;
          float g1 = acc[0][n][2 + cb] * gs, u1 = acc[1][n][2 + cb] * gs;
          yp[row] = __float2bfloat16_rn(silu(g0) * u0);
          yp[row + 8] = __float2bfloat16_rn(silu(g1) * u1);
        } else {
          float sq = 0.f;
#pragma unroll
          for (int i = 0; i < 2; i++) {
            const int row = 32 * r + 16 * i + g;
            const __nv_bfloat16 lo = __float2bfloat16_rn(acc[i][n][cb] * gs);
            const __nv_bfloat16 hi = __float2bfloat16_rn(acc[i][n][2 + cb] * gs);
            if (ok) {
              yp[row] = lo;
              yp[row + 8] = hi;
            }
            const float a = __bfloat162float(lo) * w1r[i][0], b = __bfloat162float(hi) * w1r[i][1];
            sq += a * a + b * b;
          }
          if (nm.ss) {
            // Lanes 4g + t hold the same column: add over g.
            sq += __shfl_xor_sync(0xffffffffu, sq, 4);
            sq += __shfl_xor_sync(0xffffffffu, sq, 8);
            sq += __shfl_xor_sync(0xffffffffu, sq, 16);
            if (ok && g == 0) atomicAdd(&nm.ss[p], sq);
          }
        }
      }
    }

    if (!G1 && nm.ss) {
      // Count this item's units per token; the block completing a token's
      // 128 units per local pair normalizes and sums it.
      const int tid = uw * 32 + lane;
      __threadfence();
      asm volatile("bar.sync 2, %0;" ::"r"(U * 32) : "memory");
      for (int j = tid; j < x.nt; j += U * 32) {
        const int tok = s_list[x.base + j] / TOPK;
        const int need = (H / 32) * local_pairs(ids, tok, local_start);
        if (atomicAdd(&nm.cnt[tok], U) + U == need) fin[atomicAdd(&nfin, 1)] = tok;
      }
      asm volatile("bar.sync 2, %0;" ::"r"(U * 32) : "memory");
      if (nfin > 0) {
        __threadfence();
        for (int f = 0; f < nfin; f++) norm_token(nm, Y, ids, local_start, fin[f], tid, U * 32);
      }
      asm volatile("bar.sync 2, %0;" ::"r"(U * 32) : "memory");
      if (tid == 0) nfin = 0;
    }
  }
}

`
