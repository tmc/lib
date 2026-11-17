package mega

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/layout"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

// CUDALowerPreloadPrelude returns the definitions the L2 preloads of a megakernel
// need: the tensor map type, its host encoder and the prefetch loop.
func CUDALowerPreloadPrelude() (string, error) {
	prefetch, err := layout.EmitPrefetchTile2DL2("%0", "%1", "%2", "%3")
	if err != nil {
		return "", fmt.Errorf("megakernel: l2 preload: %w", err)
	}
	return "\n" + strings.Replace(preloadHelpers, "EG_PRELOAD_PREFETCH", prefetch, 1), nil
}

// preloadHelpers follows the tensor map conventions of [UMMAGEMM]: a map
// is a grid constant the host encodes with the driver.
const preloadHelpers = `#ifndef EG_PRELOAD_HELPERS
#define EG_PRELOAD_HELPERS
#if defined(EG_HOST_EMU) || defined(EG_EMU)
struct eg_pl_tmap { const void* base; };
#define EG_PL_TMAP const eg_pl_tmap
#elif defined(__CUDACC_RTC__)
// NVRTC has no cuda.h. The host encodes the maps with the driver and
// passes their 128 bytes by value.
struct alignas(64) eg_pl_tmap { unsigned long long opaque[16]; };
#define EG_PL_TMAP const __grid_constant__ eg_pl_tmap
#else
#include <cuda.h>
typedef CUtensorMap eg_pl_tmap;
#define EG_PL_TMAP const __grid_constant__ eg_pl_tmap
#endif

// eg_preload_l2 asks for bytes of a row-major [outer, inner] byte tensor
// in the L2 cache, a box at a time, and does not wait for them. Of the
// boxes, counted along a row and then down the rows, it asks for those
// whose index is part modulo parts: callers that pass each part once ask
// for each box once.
EG_DEV void eg_preload_l2(const eg_pl_tmap* map, int inner, int outer, int box_inner, int box_outer, int part, int parts) {
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    (void)map; (void)inner; (void)outer; (void)box_inner; (void)box_outer; (void)part; (void)parts;
#else
    uint64_t policy;
    const float all = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, %1;" : "=l"(policy) : "f"(all));
    int box = 0;
    for (int c1 = 0; c1 < outer; c1 += box_outer)
        for (int c0 = 0; c0 < inner; c0 += box_inner, ++box)
            if (box % parts == part)
                asm volatile("EG_PRELOAD_PREFETCH" :: "l"(map), "r"(c0), "r"(c1), "l"(policy) : "memory");
#endif
}

#if !defined(__CUDACC_RTC__)
#if !defined(EG_HOST_EMU) && !defined(EG_EMU)
` + tcgen05.TensorMapEncode + `#endif
// eg_preload_map encodes in map the byte tensor map eg_preload_l2 reads.
// It returns an error, and no map, for a tensor it cannot encode.
static inline cudaError_t eg_preload_map(eg_pl_tmap* map, const void* base, uint64_t inner, uint64_t outer, uint32_t box_inner, uint32_t box_outer) {
    if (!map || !base) return cudaErrorInvalidValue;
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    (void)inner; (void)outer; (void)box_inner; (void)box_outer;
    *map = eg_pl_tmap{base};
    return cudaSuccess;
#else
    return eg_tmap_encode_2d(map, base, 1, inner, outer, inner, box_inner, box_outer, false, false);
#endif
}
#endif // !__CUDACC_RTC__
#endif // EG_PRELOAD_HELPERS
`
