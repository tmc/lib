// Device-side global memory bounds-checking patch for sanpatch.
//
// Compiled with:
//   nvcc -arch=sm_<cc> --cubin --compile-as-tools-patch -I<cuda>/compute-sanitizer/include
//
// Returning SANITIZER_PATCH_ERROR exits the warp before the illegal access
// executes, preventing context poisoning so one worker process can execute
// warm-context fuzz inputs continuously.

#include <cstdint>
#include <sanitizer_patching.h>

static constexpr uint32_t SANPATCH_MAX_RANGES = 16;

// High-byte violation kind tags stored in SanPatchTracker.first_flags alongside
// the sanitizer memory access flags in the low 16 bits.
static constexpr uint32_t SANPATCH_KIND_GLOBAL_OOB       = 0x01000000u;
static constexpr uint32_t SANPATCH_KIND_SHARED_OOB       = 0x02000000u;
static constexpr uint32_t SANPATCH_KIND_BARRIER_DIVERGE  = 0x04000000u;

struct SanPatchRange {
    uint64_t lo;
    uint64_t hi;
};

struct SanPatchTracker {
    unsigned long long accesses;
    unsigned long long violations;
    uint64_t first_pc;
    uint64_t first_addr;
    uint32_t first_size;
    uint32_t first_flags;
    uint32_t range_count;
    uint32_t reserved;
    SanPatchRange ranges[SANPATCH_MAX_RANGES];
    uint64_t shared_limit;
    unsigned long long shared_accesses;
    unsigned long long shared_violations;
    unsigned long long barrier_hits;
    unsigned long long barrier_divergences;
};

extern "C" __device__ SanitizerPatchResult
sanpatch_global_memaccess(void* userdata, uint64_t pc, void* ptr, uint32_t size,
                          uint32_t flags, const void* pData) {
    (void)pData;
    auto* t = static_cast<SanPatchTracker*>(userdata);
    if (t == nullptr) {
        return SANITIZER_PATCH_SUCCESS;
    }

    atomicAdd(&t->accesses, 1ULL);

    // Unarmed / warm-up launch: count accesses for liveness without checking bounds.
    const uint32_t count = t->range_count;
    if (count == 0u) {
        return SANITIZER_PATCH_SUCCESS;
    }
    const uint32_t n = (count < SANPATCH_MAX_RANGES) ? count : SANPATCH_MAX_RANGES;

    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    const uint64_t end = addr + static_cast<uint64_t>(size);
    bool covered = false;
    if (end >= addr) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t lo = t->ranges[i].lo;
            const uint64_t hi = t->ranges[i].hi;
            if (addr >= lo && end <= hi) {
                covered = true;
                break;
            }
        }
    }
    if (!covered) {
        const unsigned long long prev = atomicAdd(&t->violations, 1ULL);
        if (prev == 0ULL) {
            t->first_pc = pc;
            t->first_addr = addr;
            t->first_size = size;
            t->first_flags = (flags & 0x00ffffffu) | SANPATCH_KIND_GLOBAL_OOB;
        }
        return SANITIZER_PATCH_ERROR;
    }
    return SANITIZER_PATCH_SUCCESS;
}

extern "C" __device__ SanitizerPatchResult
sanpatch_shared_memaccess(void* userdata, uint64_t pc, void* ptr, uint32_t size,
                          uint32_t flags, const void* pData) {
    (void)pData;
    auto* t = static_cast<SanPatchTracker*>(userdata);
    if (t == nullptr) {
        return SANITIZER_PATCH_SUCCESS;
    }

    atomicAdd(&t->shared_accesses, 1ULL);

    const uint64_t limit = t->shared_limit;
    if (limit == 0ULL) {
        return SANITIZER_PATCH_SUCCESS;
    }

    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    const uint64_t end = addr + static_cast<uint64_t>(size);
    if (end < addr || end > limit) {
        atomicAdd(&t->shared_violations, 1ULL);
        const unsigned long long prev = atomicAdd(&t->violations, 1ULL);
        if (prev == 0ULL) {
            t->first_pc = pc;
            t->first_addr = addr;
            t->first_size = size;
            t->first_flags = (flags & 0x00ffffffu) | SANPATCH_KIND_SHARED_OOB;
        }
        return SANITIZER_PATCH_ERROR;
    }
    return SANITIZER_PATCH_SUCCESS;
}

extern "C" __device__ SanitizerPatchResult
sanpatch_barrier(void* userdata, uint64_t pc, uint32_t barIndex,
                 uint32_t threadCount, uint32_t flags) {
    (void)barIndex;
    (void)flags;
    auto* t = static_cast<SanPatchTracker*>(userdata);
    if (t == nullptr) {
        return SANITIZER_PATCH_SUCCESS;
    }

    const uint32_t active = __activemask();
    const uint32_t tid =
        threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const uint32_t block_threads = blockDim.x * blockDim.y * blockDim.z;
    const uint32_t warp_base = tid & ~31u;
    const uint32_t warp_lanes =
        (block_threads - warp_base >= 32u) ? 32u : (block_threads - warp_base);
    const uint32_t expected =
        (warp_lanes == 32u) ? 0xffffffffu : ((1u << warp_lanes) - 1u);

    // Count once per warp (lowest active lane) to keep atomic traffic low.
    if ((tid & 31u) == static_cast<uint32_t>(__ffs(static_cast<int>(active)) - 1)) {
        atomicAdd(&t->barrier_hits, 1ULL);
        // Full-CTA barrier (threadCount == 0 or threadCount == block_threads)
        // reached by only a subset of the warp indicates warp divergence.
        const bool full_cta = (threadCount == 0u || threadCount == block_threads);
        if (full_cta && active != expected) {
            atomicAdd(&t->barrier_divergences, 1ULL);
            const unsigned long long prev = atomicAdd(&t->violations, 1ULL);
            if (prev == 0ULL) {
                t->first_pc = pc;
                t->first_addr = static_cast<uint64_t>(active);
                t->first_size = expected;
                t->first_flags = SANPATCH_KIND_BARRIER_DIVERGE | (barIndex & 0xffu);
            }
        }
    }
    // Never return SANITIZER_PATCH_ERROR from a barrier hook: exiting one warp
    // at a barrier can deadlock sibling warps waiting at the same barrier.
    return SANITIZER_PATCH_SUCCESS;
}
