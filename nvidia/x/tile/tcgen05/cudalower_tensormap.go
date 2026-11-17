package tcgen05

// TensorMapEncode is the host function with which a launcher encodes a
// tensor map on a device. It needs cuda.h and the CUDA runtime, so NVRTC
// and the host emulation do not take it.
//
// The driver's encoder comes from the runtime's driver entry point, which
// an older driver does not have, and it refuses a map it cannot encode.
// eg_tmap_encode_2d reports both: a launcher that went on would call a null
// function or launch a kernel on a map that is not one.
const TensorMapEncode = `#ifndef EG_TMAP_ENCODE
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
`

const tensorMapEncode = TensorMapEncode
