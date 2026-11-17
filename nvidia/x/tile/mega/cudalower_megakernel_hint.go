package mega

// CUDALowerHintPolicyHelpers defines the 16-byte loads hinted with a policy
// descriptor. The descriptors come from
// [L2PersistencePlan.CUDAPolicyPrelude], which builds them only on sm_90
// and later, so the loads refuse to compile before it.
const CUDALowerHintPolicyHelpers = `#ifndef EG_LOAD_HINT_POLICY_HELPERS
#define EG_LOAD_HINT_POLICY_HELPERS
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900 && !defined(EG_EMU) && !defined(EG_HOST_EMU)
#error "an L2 cache hint policy needs sm_90 or later"
#endif

// eg_ldg_hint_nc loads 16 bytes that no one writes during the launch,
// with the L2 eviction priority of policy.
EG_DEV eg_u32x4 eg_ldg_hint_nc(uint64_t policy, const void* p) {
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    (void)policy;
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    eg_u32x4 r;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(policy));
    return r;
#endif
}

// eg_ldg_hint is eg_ldg_hint_nc on the coherent path.
EG_DEV eg_u32x4 eg_ldg_hint(uint64_t policy, const void* p) {
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    (void)policy;
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    eg_u32x4 r;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(policy));
    return r;
#endif
}

#endif // EG_LOAD_HINT_POLICY_HELPERS
`

// CUDALowerHintHelpers defines the 16-byte loads hinted on the instruction.
const CUDALowerHintHelpers = `#ifndef EG_LOAD_HINT_HELPERS
#define EG_LOAD_HINT_HELPERS
// eg_ldg_cs_nc loads 16 bytes that are read once and that no one writes
// during the launch.
EG_DEV eg_u32x4 eg_ldg_cs_nc(const void* p) {
#if defined(EG_HOST_EMU)
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    eg_u32x4 r;
    asm volatile("ld.global.cs.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#endif
}

// eg_ldg_cs is eg_ldg_cs_nc on the coherent path.
EG_DEV eg_u32x4 eg_ldg_cs(const void* p) {
#if defined(EG_HOST_EMU)
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    eg_u32x4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#endif
}

// eg_ldg_ldcs is eg_ldg_cs as the compiler's builtin writes it.
EG_DEV eg_u32x4 eg_ldg_ldcs(const void* p) {
#if defined(EG_HOST_EMU)
    eg_u32x4 r;
    memcpy(&r, p, 16);
    return r;
#else
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(p));
    return eg_u32x4{v.x, v.y, v.z, v.w};
#endif
}
#endif // EG_LOAD_HINT_HELPERS
`
