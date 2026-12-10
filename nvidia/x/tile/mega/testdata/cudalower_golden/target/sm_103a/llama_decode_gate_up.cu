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

#ifndef EG_CLUSTER_PRELUDE
#define EG_CLUSTER_PRELUDE

#if defined(EG_HOST_EMU)
#define EG_SHARED(T, name, dims) EG_EMU_SHARED(T, name, dims)
#define EG_REGISTER_CLUSTER(fn) \
    static const bool eg_reg_##fn = (eg_emu_cluster_kernels.insert(reinterpret_cast<const void*>(fn)), true);
#else
#define EG_SHARED(T, name, dims) alignas(16) __shared__ T name dims
#define EG_REGISTER_CLUSTER(fn)
#endif

EG_DEV int eg_cluster_rank() {
#if defined(EG_HOST_EMU)
    return eg_emu_cluster_rank;
#else
    uint32_t r;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return (int)r;
#endif
}

EG_DEV void eg_cluster_sync() {
#if defined(EG_HOST_EMU)
    eg_emu_cluster_sync();
#else
    asm volatile("barrier.cluster.arrive.aligned;\n"
                 "barrier.cluster.wait.aligned;" ::: "memory");
#endif
}

EG_DEV float* eg_map_shared_rank(float* p, int r) {
#if defined(EG_HOST_EMU)
    return eg_emu_map_shared_rank(p, r);
#else
    float* m;
    asm("mapa.u64 %0, %1, %2;" : "=l"(m) : "l"(p), "r"((uint32_t)r));
    return m;
#endif
}

// eg_stwb16 writes 16 bytes with st.global.wb.v4.u32 so nvcc never splits a
// 16-byte store into scalar stores when alignment is not proved statically.
EG_DEV void eg_stwb16(void* p, eg_u32x4 v) {
#if defined(EG_HOST_EMU)
    *reinterpret_cast<eg_u32x4*>(p) = v;
#else
    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}

template <int V> EG_DEV void eg_store_wb(float* p, const float* v) {
    if constexpr (V % 4 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 4) {
            eg_stwb16(p + i, eg_u32x4{
                __float_as_uint(v[i]), __float_as_uint(v[i + 1]),
                __float_as_uint(v[i + 2]), __float_as_uint(v[i + 3])});
        }
    } else {
        eg_store<V>(p, v);
    }
}

template <int V> EG_DEV void eg_store_wb(uint16_t* p, const float* v) {
    if constexpr (V % 8 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 8) {
            eg_stwb16(p + i, eg_u32x4{
                eg_pack_bf16x2(v[i], v[i + 1]), eg_pack_bf16x2(v[i + 2], v[i + 3]),
                eg_pack_bf16x2(v[i + 4], v[i + 5]), eg_pack_bf16x2(v[i + 6], v[i + 7])});
        }
    } else {
        eg_store<V>(p, v);
    }
}

template <int V> EG_DEV void eg_store_wb(uint8_t* p, const float* v) {
    eg_store<V>(p, v);
}

// eg_cluster_sum sums v over an 8-CTA cluster: warp butterfly, the CTA's
// warps in order, then an xor butterfly (4, 2, 1) across the 8 CTA ranks
// via map_shared_rank. red is [2][32] of EG_SHARED memory; slot alternates
// so back-to-back calls do not race on one buffer.
EG_DEV float eg_cluster_sum(float v, float (*red)[32], int slot) {
    v = eg_warp_sum(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int j = 0; j < nwarps; ++j) s += red[slot][j];
        red[slot][31] = s;
    }
    eg_cluster_sync();
    float s = lane < 8 ? eg_map_shared_rank(&red[slot][31], lane)[0] : 0.0f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    return __shfl_sync(0xffffffffu, s, 0);
}

// eg_block_sum8 sums v over one wide CTA of 8*chunks threads in the exact
// association order of eg_cluster_sum over 8 CTAs of chunks threads.
EG_DEV float eg_block_sum8(float v, float (*red)[32], int slot) {
    v = eg_warp_sum(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, per = blockDim.x >> 8;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    float s = 0.0f;
    if (lane < 8) {
        for (int j = 0; j < per; ++j) s += red[slot][lane * per + j];
    }
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    return __shfl_sync(0xffffffffu, s, 0);
}

EG_DEV float eg_cluster_max(float v, float (*red)[32], int slot) {
    v = eg_warp_max(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = red[slot][0];
        for (int j = 1; j < nwarps; ++j) s = fmaxf(s, red[slot][j]);
        red[slot][31] = s;
    }
    eg_cluster_sync();
    float s = lane < 8 ? eg_map_shared_rank(&red[slot][31], lane)[0] : -__uint_as_float(0x7f800000u);
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, m));
    return __shfl_sync(0xffffffffu, s, 0);
}

EG_DEV float eg_block_max8(float v, float (*red)[32], int slot) {
    v = eg_warp_max(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, per = blockDim.x >> 8;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    float s = -__uint_as_float(0x7f800000u);
    if (lane < 8) {
        s = red[slot][lane * per];
        for (int j = 1; j < per; ++j) s = fmaxf(s, red[slot][lane * per + j]);
    }
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, m));
    return __shfl_sync(0xffffffffu, s, 0);
}

// eg_cluster_sum_slots reduces K slot sums at once across an 8-CTA cluster of
// NW warps per CTA, adding the 8 ranks in order 0..7 into tot[k].
template <int K, int NW>
EG_DEV void eg_cluster_sum_slots(const float (&ss)[K], float* red, float (*part)[K], float* tot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float v = eg_warp_sum(ss[k]);
        if (lane == 0) part[warp][k] = v;
    }
    __syncthreads();
    if ((int)threadIdx.x < K) {
        float s = part[0][threadIdx.x];
#pragma unroll
        for (int j = 1; j < NW; ++j) s += part[j][threadIdx.x];
        red[threadIdx.x] = s;
    }
    eg_cluster_sync();
    if ((int)threadIdx.x < K) {
        float s = 0.0f;
        for (int r = 0; r < 8; ++r) s += eg_map_shared_rank(&red[threadIdx.x], r)[0];
        tot[threadIdx.x] = s;
    }
    __syncthreads();
}

// eg_block_sum8_slots reduces K slot sums over one wide CTA of 8*NW warps in
// the exact association order of eg_cluster_sum_slots.
template <int K, int NW>
EG_DEV void eg_block_sum8_slots(const float (&ss)[K], float (*part)[K], float* tot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float v = eg_warp_sum(ss[k]);
        if (lane == 0) part[warp][k] = v;
    }
    __syncthreads();
    if ((int)threadIdx.x < K) {
        float t = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float s = part[r * NW][threadIdx.x];
#pragma unroll
            for (int j = 1; j < NW; ++j) s += part[r * NW + j][threadIdx.x];
            t += s;
        }
        tot[threadIdx.x] = t;
    }
    __syncthreads();
}

#endif // EG_CLUSTER_PRELUDE

// llama_decode_gate_up_llama_decode_gate_up_t2: row kernel over rows of 4096 values.
__global__ void __launch_bounds__(256) llama_decode_gate_up_llama_decode_gate_up_t2(
    int rows,
    const float* __restrict__ x,
    const float* __restrict__ ffn_norm,
    uint16_t* __restrict__ llama_decode_gate_up_t2) {
    const int r = blockIdx.x, lane = threadIdx.x;
    __shared__ float eg_red[8];
    constexpr int PER = 16, VEC = 4, THREADS = 256;
    // Element j of this thread is column c(j).
#define EG_COL(j) (((j) / VEC) * (THREADS * VEC) + lane * VEC + (j) % VEC)
    float in1_v[PER];
    {
        const float* p = x + (size_t)0 + (size_t)(r / 1) * 4096 + (size_t)(r % 1) * 4096;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) eg_load<VEC>(p + EG_COL(j), &in1_v[j]);
    }
    float in2_v[PER];
    {
        const float* p = x + (size_t)0 + (size_t)(r / 1) * 4096 + (size_t)(r % 1) * 4096;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) eg_load<VEC>(p + EG_COL(j), &in2_v[j]);
    }
    float in5_v[PER];
#pragma unroll
    for (int j = 0; j < PER; j += VEC) eg_load<VEC>(ffn_norm + 0 + EG_COL(j), &in5_v[j]);
    float v3_v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) v3_v[j] = ((in2_v[j]) * (in2_v[j]));
    float s4_s = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) s4_s += (v3_v[j]);
    s4_s = eg_warp_sum(s4_s);
    s4_s = eg_block_combine<0>(s4_s, eg_red);
    float v6_v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) v6_v[j] = (((in1_v[j]) * rsqrtf((((s4_s) / 4096.0f) + 1e-05f))) * (in5_v[j]));
    {
        {
            uint16_t* p = llama_decode_gate_up_t2 + (size_t)0 + (size_t)(r / 1) * 4096 + (size_t)(r % 1) * 4096;
#pragma unroll
            for (int j = 0; j < PER; j += VEC) eg_store<VEC>(p + EG_COL(j), &v6_v[j]);
        }
    }
#undef EG_COL
}

// llama_decode_gate_up_llama_decode_gate_up_t2_cluster: llama_decode_gate_up_llama_decode_gate_up_t2 split over an 8-CTA cluster, grid (8, rows), 64 threads.
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(64, 1) llama_decode_gate_up_llama_decode_gate_up_t2_cluster(
    int rows,
    const float* __restrict__ x,
    const float* __restrict__ ffn_norm,
    uint16_t* __restrict__ llama_decode_gate_up_t2) {
    EG_SHARED(float, eg_red, [2][32]);
    const int r = blockIdx.y, g = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int PER = 8, VEC = 8;
#define EG_COL(j) (g * PER + (j))
    float in1_v[PER];
    {
        const float* p = x + (size_t)0 + (size_t)(r / 1) * 4096 + (size_t)(r % 1) * 4096;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_load<VEC>(p + EG_COL(j), &in1_v[j]);
        }
    }
    float in2_v[PER];
    {
        const float* p = x + (size_t)0 + (size_t)(r / 1) * 4096 + (size_t)(r % 1) * 4096;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_load<VEC>(p + EG_COL(j), &in2_v[j]);
        }
    }
    float in5_v[PER];
#pragma unroll
    for (int j = 0; j < PER; j += VEC) {
        eg_load<VEC>(ffn_norm + 0 + EG_COL(j), &in5_v[j]);
    }
    float v3_v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        v3_v[j] = ((in2_v[j]) * (in2_v[j]));
    }
    float s4_s = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) s4_s += (v3_v[j]);
    s4_s = eg_cluster_sum(s4_s, eg_red, 0);
    float v6_v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        v6_v[j] = (((in1_v[j]) * rsqrtf((((s4_s) / 4096.0f) + 1e-05f))) * (in5_v[j]));
    }
    {
        uint16_t* p = llama_decode_gate_up_t2 + (size_t)0 + (size_t)(r / 1) * 4096 + (size_t)(r % 1) * 4096;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_store_wb<VEC>(p + EG_COL(j), &v6_v[j]);
        }
    }
#undef EG_COL
    eg_cluster_sync();
}
EG_REGISTER_CLUSTER(llama_decode_gate_up_llama_decode_gate_up_t2_cluster)

// llama_decode_gate_up_llama_decode_gate_up_t2_wide: llama_decode_gate_up_llama_decode_gate_up_t2_cluster's 8 CTAs as one block, grid (rows), 512 threads.
__global__ void __launch_bounds__(512) llama_decode_gate_up_llama_decode_gate_up_t2_wide(
    int rows,
    const float* __restrict__ x,
    const float* __restrict__ ffn_norm,
    uint16_t* __restrict__ llama_decode_gate_up_t2) {
    EG_SHARED(float, eg_red, [2][32]);
    const int r = blockIdx.x, g = threadIdx.x;
    constexpr int PER = 8, VEC = 8;
#define EG_COL(j) (g * PER + (j))
    float in1_v[PER];
    {
        const float* p = x + (size_t)0 + (size_t)(r / 1) * 4096 + (size_t)(r % 1) * 4096;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_load<VEC>(p + EG_COL(j), &in1_v[j]);
        }
    }
    float in2_v[PER];
    {
        const float* p = x + (size_t)0 + (size_t)(r / 1) * 4096 + (size_t)(r % 1) * 4096;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_load<VEC>(p + EG_COL(j), &in2_v[j]);
        }
    }
    float in5_v[PER];
#pragma unroll
    for (int j = 0; j < PER; j += VEC) {
        eg_load<VEC>(ffn_norm + 0 + EG_COL(j), &in5_v[j]);
    }
    float v3_v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        v3_v[j] = ((in2_v[j]) * (in2_v[j]));
    }
    float s4_s = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) s4_s += (v3_v[j]);
    s4_s = eg_block_sum8(s4_s, eg_red, 0);
    float v6_v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        v6_v[j] = (((in1_v[j]) * rsqrtf((((s4_s) / 4096.0f) + 1e-05f))) * (in5_v[j]));
    }
    {
        uint16_t* p = llama_decode_gate_up_t2 + (size_t)0 + (size_t)(r / 1) * 4096 + (size_t)(r % 1) * 4096;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_store_wb<VEC>(p + EG_COL(j), &v6_v[j]);
        }
    }
#undef EG_COL
}

inline void llama_decode_gate_up_llama_decode_gate_up_t2_launch(
    int rows,
    const float* __restrict__ x,
    const float* __restrict__ ffn_norm,
    uint16_t* __restrict__ llama_decode_gate_up_t2,
    cudaStream_t stream) {
    if (rows <= 0) return;
    if (rows <= 64) {
        const dim3 grid(8, rows), block(64);
        EG_LAUNCH(llama_decode_gate_up_llama_decode_gate_up_t2_cluster, grid, block, 0, stream, rows, x, ffn_norm, llama_decode_gate_up_t2);
    } else {
        const dim3 grid(rows), block(512);
        EG_LAUNCH(llama_decode_gate_up_llama_decode_gate_up_t2_wide, grid, block, 0, stream, rows, x, ffn_norm, llama_decode_gate_up_t2);
    }
}

#ifndef EG_UMMA_HELPERS
#define EG_UMMA_HELPERS
#if defined(EG_HOST_EMU)
#include "umma.h"
typedef eg_emu_tensor_map eg_tmap;
#define EG_TMAP const eg_tmap
#elif defined(__CUDACC_RTC__)
// NVRTC has no cuda.h. The host encodes the maps with the driver and
// passes their 128 bytes by value.
struct alignas(64) eg_tmap { unsigned long long opaque[16]; };
#define EG_TMAP const __grid_constant__ eg_tmap
#else
#include <cuda.h>
typedef CUtensorMap eg_tmap;
#define EG_TMAP const __grid_constant__ eg_tmap
#endif

// eg_umma_saddr returns p's address in the shared window, as descriptors
// and mbarrier operands take it.
EG_DEV uint32_t eg_umma_saddr(const void* p) {
#if defined(EG_HOST_EMU)
    return (uint32_t)((const unsigned char*)p - eg_emu_dynamic_smem());
#else
    return (uint32_t)__cvta_generic_to_shared(p);
#endif
}

// eg_umma_align1024 rounds p up to a 1024-byte aligned shared address, as
// the 128-byte swizzle needs.
EG_DEV unsigned char* eg_umma_align1024(unsigned char* p) {
    return p + ((1024u - (eg_umma_saddr(p) & 1023u)) & 1023u);
}

EG_DEV void eg_umma_bar_init(uint64_t* bar, uint32_t count) {
#if defined(EG_HOST_EMU)
    eg_emu_mbar_init(bar, (int)count);
#else
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(eg_umma_saddr(bar)), "r"(count) : "memory");
#endif
}

// eg_umma_bar_fence_init makes initialized mbarriers visible to the async proxy.
EG_DEV void eg_umma_bar_fence_init() {
#if !defined(EG_HOST_EMU)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

// eg_umma_bar_expect arrives on bar and adds bytes to the transaction bytes
// its phase waits for.
EG_DEV void eg_umma_bar_expect(uint64_t* bar, uint32_t bytes) {
#if defined(EG_HOST_EMU)
    eg_emu_mbar_arrive_expect_tx(bar, bytes);
#else
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(eg_umma_saddr(bar)), "r"(bytes) : "memory");
#endif
}

// eg_umma_bar_wait returns once the phase of bar with parity parity has completed.
EG_DEV void eg_umma_bar_wait(uint64_t* bar, uint32_t parity) {
#if defined(EG_HOST_EMU)
    eg_emu_mbar_wait(bar, (int)parity);
#else
    asm volatile(
        "{\n.reg .pred p;\nEG_UMMA_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra EG_UMMA_WAIT_%=;\n}\n" :: "r"(eg_umma_saddr(bar)), "r"(parity) : "memory");
#endif
}

// eg_umma_tma loads the box of map at element (c0, c1) into dst, completing
// its bytes on bar.
EG_DEV void eg_umma_tma(void* dst, const eg_tmap* map, int c0, int c1, uint64_t* bar) {
#if defined(EG_HOST_EMU)
    eg_emu_cp_async_bulk_tensor_2d(dst, map, c0, c1, bar);
#else
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(eg_umma_saddr(dst)), "l"(map), "r"(c0), "r"(c1), "r"(eg_umma_saddr(bar)) : "memory");
#endif
}

// eg_umma_alloc allocates cols tensor-memory columns, storing the base
// address in *slot, and gives up the right to allocate more. One warp calls it.
EG_DEV void eg_umma_alloc(uint32_t* slot, uint32_t cols) {
#if defined(EG_HOST_EMU)
    if ((threadIdx.x & 31) == 0) {
        eg_emu_umma_alloc(slot, cols);
        eg_emu_umma_relinquish();
    }
#else
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                 "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;"
                 :: "r"(eg_umma_saddr(slot)), "r"(cols) : "memory");
#endif
}

// eg_umma_dealloc frees the cols columns at taddr. One warp calls it.
EG_DEV void eg_umma_dealloc(uint32_t taddr, uint32_t cols) {
#if defined(EG_HOST_EMU)
    if ((threadIdx.x & 31) == 0) eg_emu_umma_dealloc(taddr, cols);
#else
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(taddr), "r"(cols) : "memory");
#endif
}

// eg_umma_fence_before and eg_umma_fence_after order tcgen05 operations
// around a thread synchronization.
EG_DEV void eg_umma_fence_before() {
#if !defined(EG_HOST_EMU)
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#endif
}

EG_DEV void eg_umma_fence_after() {
#if !defined(EG_HOST_EMU)
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
}

// eg_umma_desc_sw128 describes a K-major operand at p, 1024-byte aligned up
// to a K step's byte offset within the row: rows of 128 bytes with the
// 128-byte swizzle, 8-row groups 1024 bytes apart.
EG_DEV uint64_t eg_umma_desc_sw128(const void* p) {
    return (uint64_t)((eg_umma_saddr(p) >> 4) & 0x3fffu) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}

// eg_umma_desc_plain describes an unswizzled K-major operand at p: 8-row by
// 16-byte core matrices, lbo bytes apart along K and sbo bytes apart along rows.
EG_DEV uint64_t eg_umma_desc_plain(const void* p, uint32_t lbo, uint32_t sbo) {
    return (uint64_t)((eg_umma_saddr(p) >> 4) & 0x3fffu) | ((uint64_t)((lbo >> 4) & 0x3fffu) << 16) |
           ((uint64_t)((sbo >> 4) & 0x3fffu) << 32) | (1ull << 46);
}

// eg_umma_f16 issues D (+)= A·Bᵀ, one 16-element K step of BF16 or F16
// operands, FP32 accumulator in tensor memory at d. One thread calls it.
EG_DEV void eg_umma_f16(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t accumulate) {
#if defined(EG_HOST_EMU)
    eg_emu_umma_mma(eg_umma_kind_f16, d, a, b, idesc, (int)accumulate, 0, 0);
#else
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                 :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(accumulate) : "memory");
#endif
}

// eg_umma_nvfp4 issues D (+)= (A·sfa)·(B·sfb)ᵀ, one 64-element K step of
// E2M1 operands with UE4M3 scales per 16 elements in tensor memory at sfa
// and sfb. One thread calls it.
EG_DEV void eg_umma_nvfp4(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t accumulate, uint32_t sfa, uint32_t sfb) {
#if defined(EG_HOST_EMU)
    eg_emu_umma_mma(eg_umma_kind_mxf4nvf4, d, a, b, idesc, (int)accumulate, sfa, sfb);
#else
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%5], [%6], p;\n}"
                 :: "r"(d), "l"(a), "l"(b), "r"(idesc), "r"(accumulate), "r"(sfa), "r"(sfb) : "memory");
#endif
}

// eg_umma_cp_scales copies a 128-row scale chunk, 32 rows of 16 bytes
// described by s, into four columns at taddr of every lane quadrant.
EG_DEV void eg_umma_cp_scales(uint32_t taddr, uint64_t s) {
#if defined(EG_HOST_EMU)
    eg_emu_umma_cp_32x128b_warpx4(taddr, s);
#else
    asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" :: "r"(taddr), "l"(s) : "memory");
#endif
}

// eg_umma_commit arrives on bar once this thread's earlier tcgen05
// operations complete.
EG_DEV void eg_umma_commit(uint64_t* bar) {
#if defined(EG_HOST_EMU)
    eg_emu_umma_commit(bar);
#else
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(eg_umma_saddr(bar)) : "memory");
#endif
}

// eg_umma_ld16 loads 16 consecutive 32-bit columns of the calling thread's
// tensor-memory lane and waits for them. The warp's 32 threads call it.
EG_DEV void eg_umma_ld16(uint32_t r[16], uint32_t taddr) {
#if defined(EG_HOST_EMU)
    eg_emu_umma_ld(r, taddr, 16);
#else
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
                 "tcgen05.wait::ld.sync.aligned;"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(taddr) : "memory");
#endif
}

// eg_umma_e2m1 rounds f to the nearest E2M1 code, ties to even, saturating.
EG_DEV uint32_t eg_umma_e2m1(float f) {
    const float a = fabsf(f);
    const uint32_t c = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u : a <= 2.5f ? 4u : a < 3.5f ? 5u : a <= 5.0f ? 6u : 7u;
    return c | (f < 0.0f && c != 0u ? 8u : 0u);
}

#if !defined(__CUDACC_RTC__)
#if !defined(EG_HOST_EMU)
#ifndef EG_TMAP_ENCODE
#define EG_TMAP_ENCODE
// eg_tmap_encode_2d encodes in map a 2D tiled tensor map over a row-major
// [outer, inner] tensor of elem_bytes elements (BF16 for 2, bytes for 1),
// rows stride bytes apart, read in boxes of box_inner by box_outer
// elements. It returns the error of looking up cuTensorMapEncodeTiled,
// cudaErrorNotSupported if the driver has no such entry point, and
// cudaErrorInvalidValue if the driver refuses the map.
static inline cudaError_t eg_tmap_encode_2d(CUtensorMap* map, const void* base, int elem_bytes, uint64_t inner, uint64_t outer, uint64_t stride,
                                            uint32_t box_inner, uint32_t box_outer, bool swizzle128, bool promote256) {
    typedef CUresult (*encode_fn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static encode_fn encode = nullptr;
    if (!encode) {
        encode_fn fn = nullptr;
        cudaDriverEntryPointQueryResult q;
        const cudaError_t err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&fn, 12000, cudaEnableDefault, &q);
        if (err != cudaSuccess) return err;
        if (q != cudaDriverEntryPointSuccess || !fn) return cudaErrorNotSupported;
        encode = fn;
    }
    const cuuint64_t dims[2] = {inner, outer}, strides[1] = {stride};
    const cuuint32_t box[2] = {box_inner, box_outer}, elem[2] = {1, 1};
    const CUresult r = encode(map, elem_bytes == 2 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base),
                              dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE,
                              swizzle128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                              promote256 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) return cudaErrorInvalidValue;
    return cudaSuccess;
}
#endif // EG_TMAP_ENCODE
#endif
// eg_umma_tmap_2d encodes in map a 2D tensor map over a row-major [outer,
// inner] tensor of elem_bytes elements (BF16 for 2, bytes for 1), rows
// stride bytes apart, read in boxes of box_inner by box_outer elements. It
// returns an error, and no map, for a tensor it cannot encode.
static inline cudaError_t eg_umma_tmap_2d(eg_tmap* map, const void* base, int elem_bytes, uint64_t inner, uint64_t outer, uint64_t stride,
                                          uint32_t box_inner, uint32_t box_outer, bool swizzle128) {
    if (!map || !base) return cudaErrorInvalidValue;
#if defined(EG_HOST_EMU)
    *map = eg_emu_make_tensor_map_2d(base, (uint32_t)elem_bytes, inner, outer, stride, box_inner, box_outer, swizzle128);
    return cudaSuccess;
#else
    return eg_tmap_encode_2d(map, base, elem_bytes, inner, outer, stride, box_inner, box_outer, swizzle128, true);
#endif
}
#endif // !__CUDACC_RTC__
#endif // EG_UMMA_HELPERS

// llama_decode_gate_up_llama_decode_gate_up_t1: tcgen05 decode GEMM, bf16, N=28672 K=4096, 128x16 accumulator, 8 stages.
__global__ void __launch_bounds__(128) llama_decode_gate_up_llama_decode_gate_up_t1(
    int m_total,
    EG_TMAP tm_a,
    EG_TMAP tm_b,
    float* __restrict__ out) {
    constexpr int N = 28672, S = 8, KT = 64, NQ = 16, TCOLS = 32;
    constexpr uint32_t IDESC = 0x8040490u;
    constexpr uint32_t A_BYTES = 128 * 128, B_BYTES = NQ * 128;
    constexpr uint32_t TX = A_BYTES + B_BYTES;
    constexpr uint32_t STAGE = 18432; // TX rounded up to 1024 bytes
    EG_DYNAMIC_SMEM(unsigned char, smem_raw);
    uint64_t* const full = reinterpret_cast<uint64_t*>(smem_raw);
    uint64_t* const empty = full + S;
    uint64_t* const accum = empty + S;
    uint32_t* const tslot = reinterpret_cast<uint32_t*>(accum + 1);
    unsigned char* const tiles = eg_umma_align1024(smem_raw + 1024);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int a_row0 = blockIdx.x * 128, b_row0 = 0; // A: W rows n, B: x rows m
    if (warp == 0) {
        if (lane == 0) {
            for (int s = 0; s < S; ++s) {
                eg_umma_bar_init(&full[s], 1);
                eg_umma_bar_init(&empty[s], 1);
            }
            eg_umma_bar_init(accum, 1);
            eg_umma_bar_fence_init();
        }
        eg_umma_alloc(tslot, TCOLS);
    }
    eg_umma_fence_before();
    __syncthreads();
    eg_umma_fence_after();
    const uint32_t tmem = *tslot;

    if (warp == 0 && lane == 0) {
        // Producer: a stage is free once the MMAs reading it commit.
        for (int kt = 0; kt < KT; ++kt) {
            const int s = kt % S;
            if (kt >= S) eg_umma_bar_wait(&empty[s], (kt / S - 1) & 1);
            unsigned char* const st = tiles + s * STAGE;
            eg_umma_bar_expect(&full[s], TX);
            eg_umma_tma(st, &tm_a, kt * 64, a_row0, &full[s]);
            eg_umma_tma(st + A_BYTES, &tm_b, kt * 64, b_row0, &full[s]);
        }
    } else if (warp == 1) {
        // MMA issuer.
        for (int kt = 0; kt < KT; ++kt) {
            const int s = kt % S;
            unsigned char* const st = tiles + s * STAGE;
            eg_umma_bar_wait(&full[s], (kt / S) & 1);
            __syncwarp();
            eg_umma_fence_after();
            if (lane == 0) {
                for (int kk = 0; kk < 4; ++kk) {
                    const uint64_t da = eg_umma_desc_sw128(st + kk * 32), db = eg_umma_desc_sw128(st + A_BYTES + kk * 32);
                    eg_umma_f16(tmem, da, db, IDESC, (kt | kk) != 0);
                }
                eg_umma_commit(&empty[s]);
            }
            __syncwarp();
        }
        if (lane == 0) eg_umma_commit(accum);
        __syncwarp();
    }

    // Epilogue: warp w reads TMEM lanes [32w, 32w + 32), row p of A.
    eg_umma_bar_wait(accum, 0);
    __syncwarp();
    eg_umma_fence_after();
    const int p = a_row0 + 32 * warp + lane;
    for (int c0 = 0; c0 < NQ; c0 += 16) {
        uint32_t r[16];
        eg_umma_ld16(r, tmem + ((uint32_t)(32 * warp) << 16) + (uint32_t)c0);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int m = c0 + j, n = p;
            if (m >= m_total) continue;
            float v = __uint_as_float(r[j]);
            out[(size_t)m * N + n] = (v);
        }
    }
    eg_umma_fence_before();
    __syncthreads();
    if (warp == 0) {
        eg_umma_fence_after();
        eg_umma_dealloc(tmem, TCOLS);
    }
}

inline cudaError_t llama_decode_gate_up_llama_decode_gate_up_t1_launch(int m, const uint16_t* x, const uint16_t* w, float* out, cudaStream_t stream) {
    if (m == 0) return cudaSuccess;
    if (m < 0 || m > 4) return cudaErrorInvalidValue;
    constexpr int smem = 149504, N = 28672, K = 4096;
    static const cudaError_t attr = cudaFuncSetAttribute(llama_decode_gate_up_llama_decode_gate_up_t1, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    (void)attr;
    eg_tmap ta, tb;
    cudaError_t err = eg_umma_tmap_2d(&ta, w, 2, K, N, K * 2, 64, 128, true);
    if (err == cudaSuccess) err = eg_umma_tmap_2d(&tb, x, 2, K, m, K * 2, 64, 16, true);
    if (err != cudaSuccess) return err;
    const dim3 grid(N / 128, 1), block(128);
    EG_LAUNCH(llama_decode_gate_up_llama_decode_gate_up_t1, grid, block, smem, stream, m, ta, tb, out);
    return cudaPeekAtLastError();
}

#ifndef EG_CLUSTER_PRELUDE
#define EG_CLUSTER_PRELUDE

#if defined(EG_HOST_EMU)
#define EG_SHARED(T, name, dims) EG_EMU_SHARED(T, name, dims)
#define EG_REGISTER_CLUSTER(fn) \
    static const bool eg_reg_##fn = (eg_emu_cluster_kernels.insert(reinterpret_cast<const void*>(fn)), true);
#else
#define EG_SHARED(T, name, dims) alignas(16) __shared__ T name dims
#define EG_REGISTER_CLUSTER(fn)
#endif

EG_DEV int eg_cluster_rank() {
#if defined(EG_HOST_EMU)
    return eg_emu_cluster_rank;
#else
    uint32_t r;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return (int)r;
#endif
}

EG_DEV void eg_cluster_sync() {
#if defined(EG_HOST_EMU)
    eg_emu_cluster_sync();
#else
    asm volatile("barrier.cluster.arrive.aligned;\n"
                 "barrier.cluster.wait.aligned;" ::: "memory");
#endif
}

EG_DEV float* eg_map_shared_rank(float* p, int r) {
#if defined(EG_HOST_EMU)
    return eg_emu_map_shared_rank(p, r);
#else
    float* m;
    asm("mapa.u64 %0, %1, %2;" : "=l"(m) : "l"(p), "r"((uint32_t)r));
    return m;
#endif
}

// eg_stwb16 writes 16 bytes with st.global.wb.v4.u32 so nvcc never splits a
// 16-byte store into scalar stores when alignment is not proved statically.
EG_DEV void eg_stwb16(void* p, eg_u32x4 v) {
#if defined(EG_HOST_EMU)
    *reinterpret_cast<eg_u32x4*>(p) = v;
#else
    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}

template <int V> EG_DEV void eg_store_wb(float* p, const float* v) {
    if constexpr (V % 4 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 4) {
            eg_stwb16(p + i, eg_u32x4{
                __float_as_uint(v[i]), __float_as_uint(v[i + 1]),
                __float_as_uint(v[i + 2]), __float_as_uint(v[i + 3])});
        }
    } else {
        eg_store<V>(p, v);
    }
}

template <int V> EG_DEV void eg_store_wb(uint16_t* p, const float* v) {
    if constexpr (V % 8 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 8) {
            eg_stwb16(p + i, eg_u32x4{
                eg_pack_bf16x2(v[i], v[i + 1]), eg_pack_bf16x2(v[i + 2], v[i + 3]),
                eg_pack_bf16x2(v[i + 4], v[i + 5]), eg_pack_bf16x2(v[i + 6], v[i + 7])});
        }
    } else {
        eg_store<V>(p, v);
    }
}

template <int V> EG_DEV void eg_store_wb(uint8_t* p, const float* v) {
    eg_store<V>(p, v);
}

// eg_cluster_sum sums v over an 8-CTA cluster: warp butterfly, the CTA's
// warps in order, then an xor butterfly (4, 2, 1) across the 8 CTA ranks
// via map_shared_rank. red is [2][32] of EG_SHARED memory; slot alternates
// so back-to-back calls do not race on one buffer.
EG_DEV float eg_cluster_sum(float v, float (*red)[32], int slot) {
    v = eg_warp_sum(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int j = 0; j < nwarps; ++j) s += red[slot][j];
        red[slot][31] = s;
    }
    eg_cluster_sync();
    float s = lane < 8 ? eg_map_shared_rank(&red[slot][31], lane)[0] : 0.0f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    return __shfl_sync(0xffffffffu, s, 0);
}

// eg_block_sum8 sums v over one wide CTA of 8*chunks threads in the exact
// association order of eg_cluster_sum over 8 CTAs of chunks threads.
EG_DEV float eg_block_sum8(float v, float (*red)[32], int slot) {
    v = eg_warp_sum(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, per = blockDim.x >> 8;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    float s = 0.0f;
    if (lane < 8) {
        for (int j = 0; j < per; ++j) s += red[slot][lane * per + j];
    }
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    return __shfl_sync(0xffffffffu, s, 0);
}

EG_DEV float eg_cluster_max(float v, float (*red)[32], int slot) {
    v = eg_warp_max(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = red[slot][0];
        for (int j = 1; j < nwarps; ++j) s = fmaxf(s, red[slot][j]);
        red[slot][31] = s;
    }
    eg_cluster_sync();
    float s = lane < 8 ? eg_map_shared_rank(&red[slot][31], lane)[0] : -__uint_as_float(0x7f800000u);
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, m));
    return __shfl_sync(0xffffffffu, s, 0);
}

EG_DEV float eg_block_max8(float v, float (*red)[32], int slot) {
    v = eg_warp_max(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, per = blockDim.x >> 8;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    float s = -__uint_as_float(0x7f800000u);
    if (lane < 8) {
        s = red[slot][lane * per];
        for (int j = 1; j < per; ++j) s = fmaxf(s, red[slot][lane * per + j]);
    }
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, m));
    return __shfl_sync(0xffffffffu, s, 0);
}

// eg_cluster_sum_slots reduces K slot sums at once across an 8-CTA cluster of
// NW warps per CTA, adding the 8 ranks in order 0..7 into tot[k].
template <int K, int NW>
EG_DEV void eg_cluster_sum_slots(const float (&ss)[K], float* red, float (*part)[K], float* tot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float v = eg_warp_sum(ss[k]);
        if (lane == 0) part[warp][k] = v;
    }
    __syncthreads();
    if ((int)threadIdx.x < K) {
        float s = part[0][threadIdx.x];
#pragma unroll
        for (int j = 1; j < NW; ++j) s += part[j][threadIdx.x];
        red[threadIdx.x] = s;
    }
    eg_cluster_sync();
    if ((int)threadIdx.x < K) {
        float s = 0.0f;
        for (int r = 0; r < 8; ++r) s += eg_map_shared_rank(&red[threadIdx.x], r)[0];
        tot[threadIdx.x] = s;
    }
    __syncthreads();
}

// eg_block_sum8_slots reduces K slot sums over one wide CTA of 8*NW warps in
// the exact association order of eg_cluster_sum_slots.
template <int K, int NW>
EG_DEV void eg_block_sum8_slots(const float (&ss)[K], float (*part)[K], float* tot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float v = eg_warp_sum(ss[k]);
        if (lane == 0) part[warp][k] = v;
    }
    __syncthreads();
    if ((int)threadIdx.x < K) {
        float t = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float s = part[r * NW][threadIdx.x];
#pragma unroll
            for (int j = 1; j < NW; ++j) s += part[r * NW + j][threadIdx.x];
            t += s;
        }
        tot[threadIdx.x] = t;
    }
    __syncthreads();
}

#endif // EG_CLUSTER_PRELUDE

// llama_decode_gate_up_llama_decode_gate_up_out: row kernel over rows of 14336 values.
__global__ void __launch_bounds__(1024) llama_decode_gate_up_llama_decode_gate_up_out(
    int rows,
    const float* __restrict__ llama_decode_gate_up_t1,
    uint16_t* __restrict__ llama_decode_gate_up_out) {
    const int r = blockIdx.x, lane = threadIdx.x;
    __shared__ float eg_red[32];
    constexpr int PER = 14, VEC = 2, THREADS = 1024;
    // Element j of this thread is column c(j).
#define EG_COL(j) (((j) / VEC) * (THREADS * VEC) + lane * VEC + (j) % VEC)
    float in1_v[PER];
    {
        const float* p = llama_decode_gate_up_t1 + (size_t)0 + (size_t)(r / 1) * 28672 + (size_t)(r % 1) * 28672;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) eg_load<VEC>(p + EG_COL(j), &in1_v[j]);
    }
    float in2_v[PER];
    {
        const float* p = llama_decode_gate_up_t1 + (size_t)14336 + (size_t)(r / 1) * 28672 + (size_t)(r % 1) * 28672;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) eg_load<VEC>(p + EG_COL(j), &in2_v[j]);
    }
    float v3_v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) v3_v[j] = (eg_silu((in1_v[j])) * (in2_v[j]));
    {
        {
            uint16_t* p = llama_decode_gate_up_out + (size_t)0 + (size_t)(r / 1) * 14336 + (size_t)(r % 1) * 14336;
#pragma unroll
            for (int j = 0; j < PER; j += VEC) eg_store<VEC>(p + EG_COL(j), &v3_v[j]);
        }
    }
#undef EG_COL
}

// llama_decode_gate_up_llama_decode_gate_up_out_cluster: llama_decode_gate_up_llama_decode_gate_up_out split over an 8-CTA cluster, grid (8, rows), 128 threads.
__global__ void __cluster_dims__(8, 1, 1) __launch_bounds__(128, 1) llama_decode_gate_up_llama_decode_gate_up_out_cluster(
    int rows,
    const float* __restrict__ llama_decode_gate_up_t1,
    uint16_t* __restrict__ llama_decode_gate_up_out) {
    EG_SHARED(float, eg_red, [2][32]);
    const int r = blockIdx.y, g = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int PER = 14, VEC = 8;
#define EG_COL(j) (g * PER + (j))
    float in1_v[PER];
    {
        const float* p = llama_decode_gate_up_t1 + (size_t)0 + (size_t)(r / 1) * 28672 + (size_t)(r % 1) * 28672;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_load<VEC>(p + EG_COL(j), &in1_v[j]);
        }
    }
    float in2_v[PER];
    {
        const float* p = llama_decode_gate_up_t1 + (size_t)14336 + (size_t)(r / 1) * 28672 + (size_t)(r % 1) * 28672;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_load<VEC>(p + EG_COL(j), &in2_v[j]);
        }
    }
    float v3_v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        v3_v[j] = (eg_silu((in1_v[j])) * (in2_v[j]));
    }
    {
        uint16_t* p = llama_decode_gate_up_out + (size_t)0 + (size_t)(r / 1) * 14336 + (size_t)(r % 1) * 14336;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_store_wb<VEC>(p + EG_COL(j), &v3_v[j]);
        }
    }
#undef EG_COL
    eg_cluster_sync();
}
EG_REGISTER_CLUSTER(llama_decode_gate_up_llama_decode_gate_up_out_cluster)

// llama_decode_gate_up_llama_decode_gate_up_out_wide: llama_decode_gate_up_llama_decode_gate_up_out_cluster's 8 CTAs as one block, grid (rows), 1024 threads.
__global__ void __launch_bounds__(1024) llama_decode_gate_up_llama_decode_gate_up_out_wide(
    int rows,
    const float* __restrict__ llama_decode_gate_up_t1,
    uint16_t* __restrict__ llama_decode_gate_up_out) {
    EG_SHARED(float, eg_red, [2][32]);
    const int r = blockIdx.x, g = threadIdx.x;
    constexpr int PER = 14, VEC = 8;
#define EG_COL(j) (g * PER + (j))
    float in1_v[PER];
    {
        const float* p = llama_decode_gate_up_t1 + (size_t)0 + (size_t)(r / 1) * 28672 + (size_t)(r % 1) * 28672;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_load<VEC>(p + EG_COL(j), &in1_v[j]);
        }
    }
    float in2_v[PER];
    {
        const float* p = llama_decode_gate_up_t1 + (size_t)14336 + (size_t)(r / 1) * 28672 + (size_t)(r % 1) * 28672;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_load<VEC>(p + EG_COL(j), &in2_v[j]);
        }
    }
    float v3_v[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        v3_v[j] = (eg_silu((in1_v[j])) * (in2_v[j]));
    }
    {
        uint16_t* p = llama_decode_gate_up_out + (size_t)0 + (size_t)(r / 1) * 14336 + (size_t)(r % 1) * 14336;
#pragma unroll
        for (int j = 0; j < PER; j += VEC) {
            eg_store_wb<VEC>(p + EG_COL(j), &v3_v[j]);
        }
    }
#undef EG_COL
}

inline void llama_decode_gate_up_llama_decode_gate_up_out_launch(
    int rows,
    const float* __restrict__ llama_decode_gate_up_t1,
    uint16_t* __restrict__ llama_decode_gate_up_out,
    cudaStream_t stream) {
    if (rows <= 0) return;
    if (rows <= 64) {
        const dim3 grid(8, rows), block(128);
        EG_LAUNCH(llama_decode_gate_up_llama_decode_gate_up_out_cluster, grid, block, 0, stream, rows, llama_decode_gate_up_t1, llama_decode_gate_up_out);
    } else {
        const dim3 grid(rows), block(1024);
        EG_LAUNCH(llama_decode_gate_up_llama_decode_gate_up_out_wide, grid, block, 0, stream, rows, llama_decode_gate_up_t1, llama_decode_gate_up_out);
    }
}

inline void llama_decode_gate_up_run(const float* x, const float* ffn_norm, const uint16_t* w_gu, uint16_t* llama_decode_gate_up_t2, float* llama_decode_gate_up_t1, uint16_t* llama_decode_gate_up_out, cudaStream_t stream) {
    llama_decode_gate_up_llama_decode_gate_up_t2_launch(4, x, ffn_norm, llama_decode_gate_up_t2, stream);
    llama_decode_gate_up_llama_decode_gate_up_t1_launch(4, llama_decode_gate_up_t2, w_gu, llama_decode_gate_up_t1, stream);
    llama_decode_gate_up_llama_decode_gate_up_out_launch(4, llama_decode_gate_up_t1, llama_decode_gate_up_out, stream);
}
