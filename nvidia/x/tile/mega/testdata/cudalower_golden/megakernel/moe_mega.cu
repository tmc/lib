#ifndef EG_PRELUDE
#define EG_PRELUDE
#if !defined(EG_HOST_EMU)
#if defined(__CUDACC_RTC__)
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#else
#include <stdint.h>
#endif
#endif

#define EG_DEV static __device__ __forceinline__

// EG_LAUNCH launches kernel; host launchers use it so the emulator can run them.
#if defined(EG_HOST_EMU)
#define EG_LAUNCH(kernel, grid, block, smem, stream, ...) eg_emu_launch(grid, block, smem, kernel, __VA_ARGS__)
#else
#define EG_LAUNCH(kernel, grid, block, smem, stream, ...) kernel<<<grid, block, smem, stream>>>(__VA_ARGS__)
#endif

struct alignas(16) eg_u32x4 { uint32_t x, y, z, w; };

EG_DEV float eg_bf16_to_f32(uint32_t b) { return __uint_as_float((b & 0xffffu) << 16); }
EG_DEV float eg_bf16_hi_to_f32(uint32_t b) { return __uint_as_float(b & 0xffff0000u); }

// eg_f32_to_bf16 rounds to nearest even (cvt.rn.bf16.f32).
EG_DEV uint16_t eg_f32_to_bf16(float f) {
#if defined(EG_HOST_EMU)
    return eg_emu_f32_to_bf16(f);
#else
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f));
    return r;
#endif
}

// eg_pack_bf16x2 packs lo into bits 0-15 and hi into bits 16-31.
EG_DEV uint32_t eg_pack_bf16x2(float lo, float hi) {
#if defined(EG_HOST_EMU)
    return eg_emu_f32_to_bf16(lo) | ((uint32_t)eg_emu_f32_to_bf16(hi) << 16);
#else
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#endif
}

// eg_e4m3_to_f32 decodes float8_e4m3fn bits; 0x7f and 0xff are NaN.
EG_DEV float eg_e4m3_to_f32(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    float v;
    if (e == 0) v = (float)m * (1.0f / 512.0f);
    else if (e == 15 && m == 7) v = __uint_as_float(0x7fc00000u);
    else v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (b & 0x80u) ? -v : v;
}

// eg_pack_f16x2 rounds lo and hi to F16 (nearest even) into bits 0-15 and 16-31.
EG_DEV uint32_t eg_pack_f16x2(float lo, float hi) {
#if defined(EG_HOST_EMU)
    return eg_emu_f32_to_f16(lo) | ((uint32_t)eg_emu_f32_to_f16(hi) << 16);
#else
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#endif
}

// eg_e4m3x2_to_f16x2 widens the two E4M3 bytes in bits 0-15 of x to F16
// (exactly; cvt.rn.f16x2.e4m3x2, sm_89+), the low byte into bits 0-15.
EG_DEV uint32_t eg_e4m3x2_to_f16x2(uint32_t x) {
#if defined(EG_HOST_EMU)
    return eg_emu_f32_to_f16(eg_emu_e4m3(x & 0xffu)) | ((uint32_t)eg_emu_f32_to_f16(eg_emu_e4m3((x >> 8) & 0xffu)) << 16);
#else
    uint32_t r;
    asm("{\n.reg .b16 lo;\ncvt.u16.u32 lo, %1;\ncvt.rn.f16x2.e4m3x2 %0, lo;\n}" : "=r"(r) : "r"(x));
    return r;
#endif
}

// eg_f32x2_to_e4m3x2 rounds to nearest even, saturating to ±448
// (cvt.rn.satfinite.e4m3x2.f32); lo lands in bits 0-7.
EG_DEV uint16_t eg_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(EG_HOST_EMU)
    return eg_emu_f32_to_e4m3(lo) | ((uint16_t)eg_emu_f32_to_e4m3(hi) << 8);
#else
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
#endif
}

EG_DEV uint32_t eg_prmt(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(EG_HOST_EMU)
    return eg_emu_prmt(a, b, sel);
#else
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
#endif
}

// eg_e2m1x4_to_bf16x4 decodes the four E2M1 codes in the low 16 bits of q
// (code i in bits 4i..4i+3) to bfloat16: out[0] holds codes 0 and 1, out[1]
// codes 2 and 3. Each magnitude's two bytes come from a byte-permute table
// lookup and the sign is bit 3 of the code.
EG_DEV void eg_e2m1x4_to_bf16x4(uint32_t q, uint32_t out[2]) {
    // bf16 bytes of 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    const uint32_t lo_a = 0xc0800000u, lo_b = 0xc0804000u;
    const uint32_t hi_a = 0x3f3f3f00u, hi_b = 0x40404040u;
    const uint32_t idx = q & 0x7777u;
    const uint32_t lo = eg_prmt(lo_a, lo_b, idx), hi = eg_prmt(hi_a, hi_b, idx);
    out[0] = eg_prmt(lo, hi, 0x5140u) | ((q & 0x8u) << 12) | ((q & 0x80u) << 24);
    out[1] = eg_prmt(lo, hi, 0x7362u) | ((q & 0x800u) << 4) | ((q & 0x8000u) << 16);
}

EG_DEV float eg_warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

EG_DEV float eg_warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

// eg_ldg_stream loads 16 bytes that are read once (weights), bypassing L1.
EG_DEV eg_u32x4 eg_ldg_stream(const void* p) {
#if defined(EG_HOST_EMU)
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    eg_u32x4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#endif
}

EG_DEV eg_u32x4 eg_ldg16(const void* p) { return *reinterpret_cast<const eg_u32x4*>(p); }

// eg_ld_cg loads through L2 only, to read another block's fenced writes.
EG_DEV float eg_ld_cg(const float* p) {
#if defined(EG_HOST_EMU)
    return *(volatile const float*)p;
#else
    return __ldcg(p);
#endif
}

// eg_ld_cg2 loads two floats (8-byte aligned) through L2 only.
EG_DEV float2 eg_ld_cg2(const float* p) {
#if defined(EG_HOST_EMU)
    const volatile float* q = p;
    return float2{q[0], q[1]};
#else
    return __ldcg(reinterpret_cast<const float2*>(p));
#endif
}

// eg_cp_async16 copies 16 bytes global to shared without staging in registers.
EG_DEV void eg_cp_async16(void* smem, const void* gmem) {
#if defined(EG_HOST_EMU)
    eg_emu_cp_async(smem, gmem, 16);
#else
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem) : "memory");
#endif
}

// eg_cp_async4 copies 4 bytes global to shared (through L1).
EG_DEV void eg_cp_async4(void* smem, const void* gmem) {
#if defined(EG_HOST_EMU)
    eg_emu_cp_async(smem, gmem, 4);
#else
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(gmem) : "memory");
#endif
}

EG_DEV void eg_cp_async_commit() {
#if defined(EG_HOST_EMU)
    eg_emu_cp_async_commit();
#else
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

// eg_cp_async_wait waits until at most n committed groups are pending.
template <int n> EG_DEV void eg_cp_async_wait() {
#if defined(EG_HOST_EMU)
    eg_emu_cp_async_wait(n);
#else
    asm volatile("cp.async.wait_group %0;" :: "n"(n) : "memory");
#endif
}

EG_DEV void eg_ldmatrix_x4(uint32_t r[4], const void* row) {
#if defined(EG_HOST_EMU)
    eg_emu_ldmatrix_x4(r, row, false);
#else
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s) : "memory");
#endif
}

EG_DEV void eg_ldmatrix_x4_trans(uint32_t r[4], const void* row) {
#if defined(EG_HOST_EMU)
    eg_emu_ldmatrix_x4(r, row, true);
#else
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s) : "memory");
#endif
}

// eg_mma_bf16 is d = a·b + c for one m16n8k16 tile, BF16 inputs, FP32 accumulate.
EG_DEV void eg_mma_bf16(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
#if defined(EG_HOST_EMU)
    eg_emu_mma_bf16_16816(d, a, b, c);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#endif
}

// eg_mma_f16 is d = a·b + c for one m16n8k16 tile, F16 inputs, FP32 accumulate.
EG_DEV void eg_mma_f16(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
#if defined(EG_HOST_EMU)
    eg_emu_mma_f16_16816(d, a, b, c);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#endif
}

// eg_wgmma_desc returns a wgmma shared-memory matrix descriptor (no
// swizzle) for the matrix at p with leading and stride byte offsets.
EG_DEV uint64_t eg_wgmma_desc(const void* p, uint32_t lbo, uint32_t sbo) {
#if defined(EG_HOST_EMU)
    const uint64_t a = (uint64_t)((const unsigned char*)p - eg_emu_dynamic_smem());
#else
    const uint64_t a = (uint32_t)__cvta_generic_to_shared(p);
#endif
    return ((a & 0x3ffffu) >> 4) | (uint64_t)((lbo & 0x3ffffu) >> 4) << 16 | (uint64_t)((sbo & 0x3ffffu) >> 4) << 32;
}

// eg_fence_proxy_async orders this thread's generic-proxy shared memory
// writes (st.shared, cp.async) before later async-proxy reads (wgmma).
EG_DEV void eg_fence_proxy_async() {
#if !defined(EG_HOST_EMU)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

// eg_wgmma_fence, eg_wgmma_commit and eg_wgmma_wait emit wgmma PTX on sm_90a
// (__CUDA_ARCH_FEAT_SM90_ALL) and whenever instantiated on a non-900 target so
// ptxas rejects an accidental non-Hopper call, while uncalled static inline
// definitions in Prelude elide on non-Hopper builds. The generic compute_90
// pass under -arch=sm_90a (__CUDA_ARCH__ == 900 without FEAT_SM90_ALL) emits
// __trap().
EG_DEV void eg_wgmma_fence() {
#if defined(EG_HOST_EMU)
    eg_emu_wgmma_fence();
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900))
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#else
    __trap();
#endif
}

EG_DEV void eg_wgmma_commit() {
#if defined(EG_HOST_EMU)
    eg_emu_wgmma_commit();
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900))
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#else
    __trap();
#endif
}

// eg_wgmma_wait waits until at most n wgmma groups are pending.
template <int n> EG_DEV void eg_wgmma_wait() {
#if defined(EG_HOST_EMU)
    eg_emu_wgmma_wait(n);
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900))
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(n) : "memory");
#else
    __trap();
#endif
}

// eg_mma_e4m3 is d = a·b + c for one m16n8k32 tile, E4M3 inputs (four per
// register, k ascending from the low byte), FP32 accumulate (sm_89+).
EG_DEV void eg_mma_e4m3(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
#if defined(EG_HOST_EMU)
    eg_emu_mma_e4m3_16832(d, a, b, c);
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#endif
}

// Programmatic dependent launch: wait for the previous kernel's writes, and
// let the next kernel start its preamble.
EG_DEV void eg_pdl_wait() {
#if !defined(EG_HOST_EMU)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

EG_DEV void eg_pdl_launch_dependents() {
#if !defined(EG_HOST_EMU)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

#if defined(EG_HOST_EMU)
#define EG_DYNAMIC_SMEM(T, name) T* name = reinterpret_cast<T*>(eg_emu_dynamic_smem())
#else
#define EG_DYNAMIC_SMEM(T, name) extern __shared__ __align__(16) unsigned char eg_smem_raw[]; T* name = reinterpret_cast<T*>(eg_smem_raw)
#endif

struct alignas(8) eg_u32x2 { uint32_t x, y; };

// eg_load converts V contiguous elements at p (aligned to their width) to FP32.
template <int V> EG_DEV void eg_load(const float* p, float* o) {
    if constexpr (V % 4 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 4) {
            const eg_u32x4 u = *reinterpret_cast<const eg_u32x4*>(p + i);
            o[i] = __uint_as_float(u.x); o[i + 1] = __uint_as_float(u.y);
            o[i + 2] = __uint_as_float(u.z); o[i + 3] = __uint_as_float(u.w);
        }
    } else {
#pragma unroll
        for (int i = 0; i < V; i += 2) {
            const eg_u32x2 u = *reinterpret_cast<const eg_u32x2*>(p + i);
            o[i] = __uint_as_float(u.x); o[i + 1] = __uint_as_float(u.y);
        }
    }
}

template <int V> EG_DEV void eg_load(const uint16_t* p, float* o) {
    uint32_t w[V / 2];
    if constexpr (V % 8 == 0) {
#pragma unroll
        for (int i = 0; i < V / 2; i += 4) {
            const eg_u32x4 u = *reinterpret_cast<const eg_u32x4*>(p + 2 * i);
            w[i] = u.x; w[i + 1] = u.y; w[i + 2] = u.z; w[i + 3] = u.w;
        }
    } else if constexpr (V % 4 == 0) {
#pragma unroll
        for (int i = 0; i < V / 2; i += 2) {
            const eg_u32x2 u = *reinterpret_cast<const eg_u32x2*>(p + 2 * i);
            w[i] = u.x; w[i + 1] = u.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < V / 2; ++i) w[i] = reinterpret_cast<const uint32_t*>(p)[i];
    }
#pragma unroll
    for (int i = 0; i < V / 2; ++i) { o[2 * i] = eg_bf16_to_f32(w[i]); o[2 * i + 1] = eg_bf16_hi_to_f32(w[i]); }
}

template <int V> EG_DEV void eg_load(const uint8_t* p, float* o) {
    if constexpr (V % 4 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 4) {
            const uint32_t u = reinterpret_cast<const uint32_t*>(p)[i / 4];
            o[i] = eg_e4m3_to_f32(u & 0xffu); o[i + 1] = eg_e4m3_to_f32((u >> 8) & 0xffu);
            o[i + 2] = eg_e4m3_to_f32((u >> 16) & 0xffu); o[i + 3] = eg_e4m3_to_f32(u >> 24);
        }
    } else {
#pragma unroll
        for (int i = 0; i < V; i += 2) {
            const uint32_t u = reinterpret_cast<const uint16_t*>(p)[i / 2];
            o[i] = eg_e4m3_to_f32(u & 0xffu); o[i + 1] = eg_e4m3_to_f32(u >> 8);
        }
    }
}

// eg_store rounds V FP32 values to the element type at p.
template <int V> EG_DEV void eg_store(float* p, const float* v) {
    if constexpr (V % 4 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 4)
            *reinterpret_cast<eg_u32x4*>(p + i) = eg_u32x4{__float_as_uint(v[i]), __float_as_uint(v[i + 1]), __float_as_uint(v[i + 2]), __float_as_uint(v[i + 3])};
    } else {
#pragma unroll
        for (int i = 0; i < V; i += 2) *reinterpret_cast<eg_u32x2*>(p + i) = eg_u32x2{__float_as_uint(v[i]), __float_as_uint(v[i + 1])};
    }
}

template <int V> EG_DEV void eg_store(uint16_t* p, const float* v) {
    if constexpr (V % 8 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 8)
            *reinterpret_cast<eg_u32x4*>(p + i) = eg_u32x4{eg_pack_bf16x2(v[i], v[i + 1]), eg_pack_bf16x2(v[i + 2], v[i + 3]),
                                                           eg_pack_bf16x2(v[i + 4], v[i + 5]), eg_pack_bf16x2(v[i + 6], v[i + 7])};
    } else if constexpr (V % 4 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 4)
            *reinterpret_cast<eg_u32x2*>(p + i) = eg_u32x2{eg_pack_bf16x2(v[i], v[i + 1]), eg_pack_bf16x2(v[i + 2], v[i + 3])};
    } else {
#pragma unroll
        for (int i = 0; i < V; i += 2) reinterpret_cast<uint32_t*>(p)[i / 2] = eg_pack_bf16x2(v[i], v[i + 1]);
    }
}

// The E4M3 store packs four codes per 32-bit store, eight per 64-bit store.
template <int V> EG_DEV void eg_store(uint8_t* p, const float* v) {
    if constexpr (V % 8 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 8)
            *reinterpret_cast<eg_u32x2*>(p + i) = eg_u32x2{
                eg_f32x2_to_e4m3x2(v[i], v[i + 1]) | (uint32_t)eg_f32x2_to_e4m3x2(v[i + 2], v[i + 3]) << 16,
                eg_f32x2_to_e4m3x2(v[i + 4], v[i + 5]) | (uint32_t)eg_f32x2_to_e4m3x2(v[i + 6], v[i + 7]) << 16};
    } else if constexpr (V % 4 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 4)
            reinterpret_cast<uint32_t*>(p)[i / 4] = eg_f32x2_to_e4m3x2(v[i], v[i + 1]) | (uint32_t)eg_f32x2_to_e4m3x2(v[i + 2], v[i + 3]) << 16;
    } else {
#pragma unroll
        for (int i = 0; i < V; i += 2) reinterpret_cast<uint16_t*>(p)[i / 2] = eg_f32x2_to_e4m3x2(v[i], v[i + 1]);
    }
}

// eg_block_combine combines one warp-reduced value per warp (OP 0: sum,
// 1: max) with a butterfly over the warp values, as llama-infer's
// block_sum and block_max do; every thread gets the result. red holds one
// float per warp.
template <int OP> EG_DEV float eg_block_combine(float v, float* red) {
    const int lane = threadIdx.x & 31;
    if (lane == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float s = lane < (int)(blockDim.x >> 5) ? red[lane] : OP ? -__uint_as_float(0x7f800000u) : 0.0f;
    s = OP ? eg_warp_max(s) : eg_warp_sum(s);
    __syncthreads();
    return s;
}

EG_DEV float eg_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
EG_DEV float eg_silu(float x) { return x / (1.0f + expf(-x)); }
#endif // EG_PRELUDE

// Code generated by stepdesc.CauseHeader; DO NOT EDIT.
#ifndef STEPDESC_CAUSES_H
#define STEPDESC_CAUSES_H
#define STEPDESC_ABORT_NONE 0u
#define STEPDESC_ABORT_HOST_REQUEST 1u
#define STEPDESC_ABORT_BAD_LAUNCH 2u
#define STEPDESC_ABORT_BAD_EXTENT 3u
#define STEPDESC_ABORT_SPIN_EXHAUSTED 4u
#define STEPDESC_ABORT_BAD_COMPLETION 5u
#define STEPDESC_ABORT_STALE_COMPLETION 6u
#define STEPDESC_ABORT_DEADLINE 7u
#define STEPDESC_ABORT_BAD_INSTRUCTION 8u
#define STEPDESC_ABORT_STALE_EPOCH 16u
#define STEPDESC_ABORT_BAD_DESCRIPTOR 17u
#define STEPDESC_ABORT_RANK_LOST 18u
#define STEPDESC_ABORT_SHUTDOWN 19u
#endif
#ifndef STEPWAIT_H
#define STEPWAIT_H
#if defined(CUDAHOSTEMU)
#include <atomic>
#include <chrono>
#include <thread>
#endif

// eg_now_ns returns the time in nanoseconds: %globaltimer on the device,
// the host's monotonic clock under cudahostemu.
__device__ __forceinline__ unsigned long long eg_now_ns() {
#if defined(CUDAHOSTEMU)
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

// eg_load_acquire_u64 loads *p with acquire semantics at GPU scope, or
// with SYS at system scope, for words that peer GPUs write.
template <bool SYS = false>
__device__ __forceinline__ unsigned long long eg_load_acquire_u64(const unsigned long long* p) {
#if defined(CUDAHOSTEMU)
    return std::atomic_ref<unsigned long long>(*const_cast<unsigned long long*>(p)).load(std::memory_order_acquire);
#elif __CUDA_ARCH__ >= 700
    unsigned long long v;
    if (SYS) {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    } else {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    }
    return v;
#else
    const unsigned long long v = *reinterpret_cast<const volatile unsigned long long*>(p);
    __threadfence();
    return v;
#endif
}

__device__ __forceinline__ unsigned eg_load_abort(const unsigned* abort) {
#if defined(CUDAHOSTEMU)
    return std::atomic_ref<unsigned>(*const_cast<unsigned*>(abort)).load(std::memory_order_acquire);
#else
    return *reinterpret_cast<const volatile unsigned*>(abort);
#endif
}

// eg_raise stores cause into *abort unless it already holds a nonzero
// cause, and returns the cause *abort holds afterward. With a null abort
// it returns cause.
__device__ __forceinline__ unsigned eg_raise(unsigned* abort, unsigned cause) {
    if (abort == nullptr) {
        return cause;
    }
    const unsigned prev = atomicCAS(abort, 0u, cause);
    return prev != 0u ? prev : cause;
}

// eg_wait_ge polls *word with acquire loads until it is at least want and
// returns STEPDESC_ABORT_NONE. After each poll that falls short it checks,
// in order: a nonzero *abort ends the wait with that cause; a %globaltimer
// at or past deadline_ns raises STEPDESC_ABORT_DEADLINE; and the
// spin_limit-th poll, if spin_limit is not zero, raises
// STEPDESC_ABORT_SPIN_EXHAUSTED. abort may be null. There is no form
// without a deadline. eg_wait_ge<true> loads *word at system scope, for a
// word that peer GPUs publish.
template <bool SYS = false>
__device__ __forceinline__ unsigned eg_wait_ge(
    const unsigned long long* word,
    unsigned long long want,
    unsigned long long deadline_ns,
    unsigned* abort,
    unsigned long long spin_limit
) {
#if defined(CUDAHOSTEMU)
    // Without a poll count, wait as cudahostemu's spin waits do, so the
    // emulator schedules the threads that can end the wait. If it finds
    // none can, the deadline is as good as passed.
    if (spin_limit == 0ull) {
        const bool ended = eg_emu_spin_until([=] {
            return eg_load_acquire_u64<SYS>(word) >= want ||
                (abort != nullptr && eg_load_abort(abort) != 0u) ||
                eg_now_ns() >= deadline_ns;
        });
        if (eg_load_acquire_u64<SYS>(word) >= want) {
            return STEPDESC_ABORT_NONE;
        }
        if (abort != nullptr) {
            const unsigned c = eg_load_abort(abort);
            if (c != 0u) {
                return c;
            }
        }
        (void)ended;
        return eg_raise(abort, STEPDESC_ABORT_DEADLINE);
    }
#endif
    for (unsigned long long spins = 1ull;; ++spins) {
        if (eg_load_acquire_u64<SYS>(word) >= want) {
            return STEPDESC_ABORT_NONE;
        }
        if (abort != nullptr) {
            const unsigned c = eg_load_abort(abort);
            if (c != 0u) {
                return c;
            }
        }
        if (eg_now_ns() >= deadline_ns) {
            return eg_raise(abort, STEPDESC_ABORT_DEADLINE);
        }
        if (spins == spin_limit) {
            return eg_raise(abort, STEPDESC_ABORT_SPIN_EXHAUSTED);
        }
#if defined(CUDAHOSTEMU)
        std::this_thread::yield();
#elif __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
    }
}

// eg_grid_arrive adds one arrival to the epoch-tagged counter *slot:
// (epoch << 32) | count, where advancing to a new epoch with atomicMax
// restarts the count, so the counter needs no reset between launches
// that use increasing epochs.
__device__ __forceinline__ void eg_grid_arrive(unsigned long long* slot, unsigned epoch) {
#if defined(CUDAHOSTEMU)
    eg_emu_ready_signal(slot, epoch, 1u);
#else
    __threadfence();
    atomicMax(slot, (unsigned long long)epoch << 32);
    atomicAdd(slot, 1ull);
#endif
}

#if defined(CUDAHOSTEMU)
#define STEPWAIT_SHARED(T, name) CUDAHOSTEMU_SHARED(T, name, [1])
#else
#define STEPWAIT_SHARED(T, name) __shared__ T name[1]
#endif

// eg_grid_barrier is a grid-wide barrier that every thread of every CTA
// calls with the same slot and epoch (nonzero, and larger than the slot's
// last). Thread 0 of each CTA arrives on *slot and waits with eg_wait_ge
// for all gridDim CTAs. It returns, alike in every thread of a CTA, zero
// when the grid may go on, or the cause it must stop for: the wait's
// cause, or else the cause *abort held after the wait, so that a grid
// stops at the next barrier after anyone raises one. After a stop the
// slot is mid-epoch, and the host must reset it before reusing the epoch.
__device__ __forceinline__ unsigned eg_grid_barrier(
    unsigned long long* slot,
    unsigned epoch,
    unsigned long long deadline_ns,
    unsigned* abort,
    unsigned long long spin_limit
) {
    STEPWAIT_SHARED(unsigned, eg_barrier_cause);
    __syncthreads();
    if (threadIdx.x == 0u && threadIdx.y == 0u && threadIdx.z == 0u) {
        const unsigned n = gridDim.x * gridDim.y * gridDim.z;
        eg_grid_arrive(slot, epoch);
        unsigned c = eg_wait_ge(slot, ((unsigned long long)epoch << 32) | n, deadline_ns, abort, spin_limit);
        if (c == 0u && abort != nullptr) {
            c = eg_load_abort(abort);
        }
#if defined(CUDAHOSTEMU)
        if (c == 0u) {
            eg_emu_ready_wait(slot, epoch, n);
        }
#endif
        eg_barrier_cause[0] = c;
    }
    __syncthreads();
    return eg_barrier_cause[0];
}
#endif
#ifndef EG_READY_PRELUDE
#define EG_READY_PRELUDE

#ifndef EG_READY_BUDGET_NS
#define EG_READY_BUDGET_NS 10000000000ull
#endif

#if defined(EG_HOST_EMU)
#define EG_READY_STAGE(slot, epoch, expected, ptr, bytes) \
    eg_emu_ready_stage(slot, epoch, expected, ptr, bytes)
inline void eg_emu_asm_bar_sync(const char* s) {
    int id = 0, count = 0;
    if (std::sscanf(s, "\"bar.sync %d, %d;", &id, &count) == 2 ||
        std::sscanf(s, "bar.sync %d, %d;", &id, &count) == 2) {
        eg_emu_bar_sync(id, count);
    }
}
#define asm
#define volatile(...) eg_emu_asm_bar_sync(#__VA_ARGS__)
#else
#define EG_READY_STAGE(slot, epoch, expected, ptr, bytes) ((void)0)
#endif

// eg_ready_resolve_epoch resolves the 1-based launch epoch for a persistent
// megakernel of total_blocks CTAs. When epoch > 0, it returns epoch directly.
// When epoch == 0 (e.g. inside an instantiated CUDA graph replayed without
// host parameter updates), thread 0 of each CTA atomically claims one ticket
// from *epoch_slot; since each launch dispatches total_blocks CTAs and
// completes before the next launch begins, 1 + (ticket / total_blocks)
// yields the identical 1-based epoch across all CTAs of the launch.
EG_DEV unsigned int eg_ready_resolve_epoch(unsigned long long* epoch_slot, unsigned int epoch, unsigned int total_blocks) {
    if (epoch != 0) return epoch;
    __shared__ unsigned int eg_s_epoch;
    if (threadIdx.x == 0) {
        unsigned long long t = atomicAdd(epoch_slot, 1ULL);
        eg_s_epoch = 1u + (unsigned int)(t / (unsigned long long)(total_blocks > 0 ? total_blocks : 1u));
    }
    __syncthreads();
    return eg_s_epoch;
}

// eg_ready_signal publishes units of producer work for epoch on *slot.
// atomicMax advances a word left by an earlier epoch to (epoch << 32) and
// leaves a current-epoch word unchanged; atomicAdd then increments the count
// within this epoch without a CAS retry loop.
EG_DEV void eg_ready_signal(unsigned long long* slot, unsigned int epoch, unsigned int units = 1) {
#if defined(EG_HOST_EMU)
    eg_emu_ready_signal(slot, epoch, units);
#else
    __threadfence();
    atomicMax(slot, (unsigned long long)epoch << 32);
    atomicAdd(slot, (unsigned long long)units);
#endif
}

// eg_ready_wait waits, for at most EG_READY_BUDGET_NS, until *slot holds
// at least need units in epoch, then orders subsequent reads after the
// producers' global stores. It returns zero, or the cause it ended with,
// which *abort then holds: one already there, or STEPDESC_ABORT_DEADLINE.
EG_DEV unsigned eg_ready_wait(unsigned long long* slot, unsigned int epoch, unsigned int need, unsigned* abort) {
#if defined(EG_NO_READY_WAIT)
    (void)slot;
    (void)epoch;
    (void)need;
    (void)abort;
    return 0u;
#else
    if (need == 0) return 0u;
    const unsigned long long want = ((unsigned long long)epoch << 32) | need;
    const unsigned c = eg_wait_ge(slot, want, eg_now_ns() + EG_READY_BUDGET_NS, abort, 0ull);
    if (c != 0u) return c;
#if defined(EG_HOST_EMU)
    eg_emu_ready_wait(slot, epoch, need);
#else
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
    return 0u;
#endif
}

// eg_ready_gate returns, alike in every thread of the CTA, the cause
// thread 0 passes it; the other threads' arguments are ignored. Every
// thread of the CTA must call it.
EG_DEV unsigned eg_ready_gate(unsigned cause) {
    STEPWAIT_SHARED(unsigned, eg_ready_gate_cause);
    if (threadIdx.x == 0) eg_ready_gate_cause[0] = cause;
    __syncthreads();
    const unsigned c = eg_ready_gate_cause[0];
    __syncthreads();
    return c;
}

// eg_ready_abort returns the abort word of a ready counter array: the low
// half of ready[slot].
EG_DEV unsigned* eg_ready_abort(unsigned long long* ready, unsigned int slot) {
    return reinterpret_cast<unsigned*>(ready + slot);
}

#endif // EG_READY_PRELUDE

// moe_down: out = (mul $0 (add 1 $1)) over x[M, 64] · W[64, 64]ᵀ (bf16), 64x64 tiles, 3 stages.
EG_DEV void moe_down_dev(
    dim3 eg_bidx,
    dim3 eg_gdim,
    int m_total,
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const int32_t* __restrict__ offsets,
    const uint16_t* __restrict__ post_w,
    uint16_t* __restrict__ out,
    float* __restrict__ ss) {
    constexpr int N = 64, K = 64, BM = 64, BN = 64, BK = 64, STAGES = 3, LD = 72;
    constexpr int NOUT = N;
    constexpr int WM = BM / 2, WN = BN / 4, MT = WM / 16, NT = WN / 8, KT = K / BK;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wm = warp / 4, wn = warp % 4;
    const int e = eg_bidx.z, row0 = offsets[e], row1 = offsets[e + 1];
    const int bm0 = row0 + eg_bidx.y * BM, bn0 = eg_bidx.x * BN;
    if (bm0 >= row1) return;
    EG_DYNAMIC_SMEM(uint16_t, sa); // [STAGES][BM][LD], then the W ring
    auto wrow = [&](int j) { return bn0 + j; };
    uint16_t* const sb = sa + STAGES * BM * LD; // [STAGES][BN][LD]
    const uint16_t* const we = w + (size_t)e * N * K;
    auto load = [&](int st, int kt) {
        for (int c = tid; c < BM * 8; c += 256) {
            const int r = c / 8, ch = c % 8;
            eg_cp_async16(&sa[(st * BM + r) * LD + ch * 8], x + (size_t)min(bm0 + r, row1 - 1) * K + kt * BK + ch * 8);
        }
        for (int c = tid; c < BN * 8; c += 256) {
            const int r = c / 8, ch = c % 8;
            eg_cp_async16(&sb[(st * BN + r) * LD + ch * 8], we + (size_t)wrow(r) * K + kt * BK + ch * 8);
        }
    };
    float acc[MT][NT][4] = {};
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KT) load(s, s);
        eg_cp_async_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        eg_cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES - 1 < KT) load((kt + STAGES - 1) % STAGES, kt + STAGES - 1);
        eg_cp_async_commit();
        const int st = kt % STAGES;
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t af[MT][4], bf[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                eg_ldmatrix_x4(af[mt], &sa[(st * BM + wm * WM + mt * 16 + lane % 16) * LD + ks * 16 + (lane / 16) * 8]);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                uint32_t t4[4];
                eg_ldmatrix_x4(t4, &sb[(st * BN + wn * WN + np * 16 + lane % 8 + 8 * (lane / 16)) * LD + ks * 16 + 8 * ((lane / 8) % 2)]);
                bf[2 * np][0] = t4[0]; bf[2 * np][1] = t4[1];
                bf[2 * np + 1][0] = t4[2]; bf[2 * np + 1][1] = t4[3];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) eg_mma_bf16(acc[mt][nt], af[mt], bf[nt], acc[mt][nt]);
        }
    }
    eg_cp_async_wait<0>();
    float sq[MT][2] = {};
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float yv[2]; // a row's two adjacent columns, stored together
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int m = bm0 + wm * WM + mt * 16 + lane / 4 + 8 * (i / 2);
                const int n = bn0 + wn * WN + nt * 8 + 2 * (lane % 4) + (i & 1);
                if (m >= row1) continue;
                const float v = acc[mt][nt][i];
                const float y = ((v) * (1.0f + (eg_bf16_to_f32(post_w[n]))));
                yv[i & 1] = y;
                if (i & 1) eg_store<2>(out + (size_t)m * NOUT + n - 1, yv);
                sq[mt][i / 2] += y * y;
            }
        }
    // Row sums of squares: lanes of a row, then the warps of each 32-column
    // group in column order.
    constexpr int E = (BN) / 32, WPE = 4 / E;
    __shared__ float red_ss[4][BM];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float s = sq[mt][h];
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            if (lane % 4 == 0) red_ss[wn][wm * WM + mt * 16 + lane / 4 + 8 * h] = s;
        }
    __syncthreads();
    for (int c = tid; c < BM * E; c += 256) {
        const int r = c / E, j = c % E;
        if (bm0 + r >= row1) continue;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < WPE; ++k) s += red_ss[j * WPE + k][r];
        ss[(size_t)(bm0 + r) * (NOUT / 32) + eg_bidx.x * E + j] = s;
    }
}

// moe_esum: post-expert norm and top-2 weighted sum over 64 columns.
EG_DEV void moe_esum_dev(
    dim3 eg_bidx,
    dim3 eg_gdim,
    int tokens,
    const uint16_t* __restrict__ y,
    const float* __restrict__ ss,
    const int32_t* __restrict__ slots,
    const float* __restrict__ weights,
    float* __restrict__ out) {
    constexpr int W = 64, K = 2, G = W / 32;
    constexpr float EPS = 1e-08f;
    const int t = eg_bidx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ int row[K];
    __shared__ float inv[K], wt[K];
    // A warp per route: the row's rsqrt of mean square, from its 32-column sums.
    for (int k = warp; k < K; k += 8) {
        const int r = slots[(size_t)t * K + k];
        float sum = 0.0f;
        for (int j = lane; j < G && r >= 0; j += 32) sum += ss[(size_t)r * G + j];
        sum = eg_warp_sum(sum);
        if (lane == 0) {
            row[k] = r;
            inv[k] = rsqrtf(sum / W + EPS);
            wt[k] = weights[(size_t)t * K + k];
        }
    }
    __syncthreads();
    // Routes in increasing row order (local expert order), absent ones last.
    if (tid == 0) {
        for (int i = 1; i < K; ++i) {
            const int r = row[i];
            const float v = inv[i], w = wt[i];
            int j = i;
            for (; j > 0 && (unsigned)row[j - 1] > (unsigned)r; --j) {
                row[j] = row[j - 1]; inv[j] = inv[j - 1]; wt[j] = wt[j - 1];
            }
            row[j] = r; inv[j] = v; wt[j] = w;
        }
    }
    __syncthreads();
    for (int c = tid * 8; c < W; c += 256 * 8) {
        float acc[8] = {};
        for (int k = 0; k < K && row[k] >= 0; ++k) {
            float v[8];
            eg_load<8>(y + (size_t)row[k] * W + c, v);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += v[i] * inv[k] * wt[k];
        }
        eg_store<8>(out + (size_t)t * W + c, acc);
    }
}

// moe_mega: persistent 2-stage megakernel (5 blocks, 3 ready counter words).
__global__ void __launch_bounds__(256) moe_mega(
    const uint16_t* __restrict__ inter,
    const uint16_t* __restrict__ w2,
    const int32_t* __restrict__ offsets,
    const uint16_t* __restrict__ post_w,
    const int32_t* __restrict__ slots,
    const float* __restrict__ weights,
    uint16_t* __restrict__ y,
    float* __restrict__ ss,
    float* __restrict__ out,
    unsigned long long* __restrict__ ready,
    unsigned int epoch) {
    const int eg_bid = blockIdx.x;
    epoch = eg_ready_resolve_epoch(&ready[1], epoch, 5);
    unsigned* const eg_abort = eg_ready_abort(ready, 2);
    if (eg_bid < 2) {
        const int eg_local = eg_bid - 0;
        const dim3 eg_bidx(eg_local % 1, (eg_local / 1) % 1, eg_local / 1);
        const dim3 eg_gdim(1, 1, 2);
        moe_down_dev(eg_bidx, eg_gdim, 6, inter, w2, offsets, post_w, y, ss);
        __syncthreads();
        if (threadIdx.x == 0) {
            EG_READY_STAGE(&ready[0], epoch, 2, y, 768);
            EG_READY_STAGE(&ready[0], epoch, 2, ss, 48);
            eg_ready_signal(&ready[0], epoch, 1);
        }
        return;
    }
    if (eg_bid < 5) {
        const int eg_local = eg_bid - 2;
        const dim3 eg_bidx(eg_local % 3, (eg_local / 3) % 1, eg_local / 3);
        const dim3 eg_gdim(3, 1, 1);
        {
            unsigned eg_cause = 0u;
            if (threadIdx.x == 0) {
                if (eg_cause == 0u) eg_cause = eg_ready_wait(&ready[0], epoch, 2, eg_abort);
            }
            if (eg_ready_gate(eg_cause) != 0u) return;
        }
        moe_esum_dev(eg_bidx, eg_gdim, 3, y, ss, slots, weights, out);
        return;
    }
}

inline void moe_mega_launch(const uint16_t* __restrict__ inter, const uint16_t* __restrict__ w2, const int32_t* __restrict__ offsets, const uint16_t* __restrict__ post_w, const int32_t* __restrict__ slots, const float* __restrict__ weights, uint16_t* __restrict__ y, float* __restrict__ ss, float* __restrict__ out, unsigned long long* __restrict__ ready, unsigned int epoch, cudaStream_t stream) {
    constexpr int smem = 55296;
    static const cudaError_t attr = cudaFuncSetAttribute(moe_mega, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    (void)attr;
    const dim3 grid(5), block(256);
    EG_LAUNCH(moe_mega, grid, block, smem, stream, inter, w2, offsets, post_w, slots, weights, y, ss, out, ready, epoch);
}

inline void moe_mega_run(const uint16_t* __restrict__ inter, const uint16_t* __restrict__ w2, const int32_t* __restrict__ offsets, const uint16_t* __restrict__ post_w, const int32_t* __restrict__ slots, const float* __restrict__ weights, uint16_t* __restrict__ y, float* __restrict__ ss, float* __restrict__ out, unsigned long long* __restrict__ ready, unsigned int epoch, cudaStream_t stream) {
    moe_mega_launch(inter, w2, offsets, post_w, slots, weights, y, ss, out, ready, epoch, stream);
}
