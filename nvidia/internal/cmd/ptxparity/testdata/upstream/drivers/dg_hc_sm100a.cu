// Instantiates tf32_hc_prenorm with the corpus template arguments (kNumSplits=1) and with kNumSplits=16.
// Shim: math.cuh calls the sm_100 intrinsic __fmul2_rn from a non-template host-device
// function, which does not compile for sm_90a; the shim does not touch index arithmetic.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
#include <cuda_runtime.h>
static __device__ __forceinline__ float2 __fmul2_rn(float2 a, float2 b) { return make_float2(a.x * b.x, a.y * b.y); }
#endif
#include <deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh>
using namespace deep_gemm;
void* instantiate_1() { return reinterpret_cast<void*>(&sm100_tf32_hc_prenorm_gemm_impl<24, 4096, 64, 32, 64, 1, 128, 12, 128, 128, float>); }
void* instantiate_16() { return reinterpret_cast<void*>(&sm100_tf32_hc_prenorm_gemm_impl<24, 4096, 64, 32, 64, 16, 128, 12, 128, 128, float>); }
