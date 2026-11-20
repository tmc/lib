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
            t->first_flags = flags;
        }
        return SANITIZER_PATCH_ERROR;
    }
    return SANITIZER_PATCH_SUCCESS;
}
