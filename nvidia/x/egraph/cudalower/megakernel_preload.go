package cudalower

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudatma"
)

// The largest box a tensor map prefetches at once, in bytes along a row
// and in rows.
const preloadBox = 256

// preloadMap returns the shape of the byte tensor map an L2 preload of t
// prefetches through: rows of inner bytes, outer of them, read in boxes of
// boxInner by boxOuter. It returns why t has no such map, or "".
//
// The map views t as bytes, whatever its element type, with every
// dimension but the last folded into the rows.
func preloadMap(t Tensor) (inner, outer, boxInner, boxOuter int, refusal string) {
	if len(t.Shape) == 0 || size(t.Shape) <= 0 {
		return 0, 0, 0, 0, fmt.Sprintf("%s has no extent", t.Name)
	}
	inner = t.Shape[len(t.Shape)-1] * t.DType.Bits() / 8
	outer = size(t.Shape) / t.Shape[len(t.Shape)-1]
	if inner%16 != 0 {
		return 0, 0, 0, 0, fmt.Sprintf("rows of %s are %d bytes, and a tensor map needs a multiple of 16", t.Name, inner)
	}
	return inner, outer, min(inner, preloadBox), min(outer, preloadBox), ""
}

// preloadEmitRefusal returns why the plain emitter cannot issue the legal
// preload p of stage i, or "".
func (m Megakernel) preloadEmitRefusal(i int, p Preload) string {
	if p.Place != LoadL2 {
		return fmt.Sprintf("a preload to %s is not implemented", p.Place)
	}
	t := m.Inputs[slices.IndexFunc(m.Inputs, func(t Tensor) bool { return t.Name == p.Tensor })]
	_, _, _, _, refusal := preloadMap(t)
	return refusal
}

// l2Preloads returns the tensors the stages of m preload to L2, each once,
// in stage order, or an error naming a preload that is not legal or that
// the emitter cannot issue.
func (m Megakernel) l2Preloads() ([]Tensor, error) {
	var tensors []Tensor
	for i, st := range m.Stages {
		for j, p := range st.Impl.Preload {
			if p.Place != LoadL2 {
				continue
			}
			reason := m.preloadRefusal(i, p)
			if reason == "" && slices.ContainsFunc(st.Impl.Preload[:j], func(q Preload) bool { return q.Tensor == p.Tensor }) {
				reason = fmt.Sprintf("%s is preloaded twice", p.Tensor)
			}
			if reason == "" {
				reason = m.preloadEmitRefusal(i, p)
			}
			if reason != "" {
				return nil, fmt.Errorf("megakernel %s: stage %d: %s: %s", m.Name, i, p, reason)
			}
			if !slices.ContainsFunc(tensors, func(t Tensor) bool { return t.Name == p.Tensor }) {
				tensors = append(tensors, m.Inputs[slices.IndexFunc(m.Inputs, func(t Tensor) bool { return t.Name == p.Tensor })])
			}
		}
	}
	return tensors, nil
}

// preloadParam returns the name of the kernel parameter that holds the
// tensor map of the preloaded tensor named name.
func preloadParam(name string) string {
	return "eg_pl_" + name
}

// kernelParams returns the parameters of the megakernel's entry: those of
// its launchers ([Megakernel.params]) and then a tensor map for each
// tensor in preloads. The launchers encode the maps; their own parameters
// do not change.
func (m Megakernel) kernelParams(preloads []Tensor) []string {
	params := m.params()
	for _, t := range preloads {
		params = append(params, "EG_PL_TMAP "+preloadParam(t.Name))
	}
	return params
}

// preloadCUDA returns the statements that issue the L2 preloads of st.
// The stage's blocks divide a tensor's boxes among them, so that each box
// is asked for once in a launch and not once by every block: the first
// thread of the block with stage-local index eg_local asks for the boxes
// whose index, counting along rows first, is eg_local modulo the stage's
// blocks.
func preloadCUDA(ind string, st MegaStage, preloads []Tensor) string {
	var b strings.Builder
	for _, p := range st.Impl.Preload {
		if p.Place != LoadL2 {
			continue
		}
		t := preloads[slices.IndexFunc(preloads, func(t Tensor) bool { return t.Name == p.Tensor })]
		inner, outer, boxInner, boxOuter, _ := preloadMap(t)
		fmt.Fprintf(&b, "%sif (threadIdx.x == 0) eg_preload_l2(&%s, %d, %d, %d, %d, eg_local, %d);\n",
			ind, preloadParam(t.Name), inner, outer, boxInner, boxOuter, max(st.Blocks, 1))
	}
	return b.String()
}

// preloadPrelude returns the definitions the L2 preloads of a megakernel
// need: the tensor map type, its host encoder and the prefetch loop.
func preloadPrelude() (string, error) {
	prefetch, err := cudatma.EmitPrefetchTile2DL2("%0", "%1", "%2", "%3")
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
// eg_preload_map encodes the byte tensor map eg_preload_l2 reads.
static inline eg_pl_tmap eg_preload_map(const void* base, uint64_t inner, uint64_t outer, uint32_t box_inner, uint32_t box_outer) {
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    (void)inner; (void)outer; (void)box_inner; (void)box_outer;
    return eg_pl_tmap{base};
#else
    typedef CUresult (*encode_fn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static encode_fn encode = nullptr;
    if (!encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    }
    CUtensorMap m;
    const cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner};
    const cuuint32_t box[2] = {box_inner, box_outer}, elem[2] = {1, 1};
    encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides, box, elem,
           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return m;
#endif
}
#endif // !__CUDACC_RTC__
#endif // EG_PRELOAD_HELPERS
`
