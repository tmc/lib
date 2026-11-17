package diag

import (
	"fmt"
	"strings"
)

// EmitQualifyPacedPrologueCUDA returns CUDA C++ source for the cluster-staggered
// nanosleep prologue and paced AXPY probe kernel.
func EmitQualifyPacedPrologueCUDA(rampBuckets int, bucketStepNs uint32) string {
	return strings.NewReplacer("$BUCKETS", fmt.Sprint(rampBuckets), "$STEP", fmt.Sprint(bucketStepNs)).Replace(pacedCUDASrc)
}

const pacedCUDASrc = `
#include <cstdint>

__device__ __forceinline__ uint32_t qp_cluster_id() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t x, y, z, nx, ny;
    asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(x));
    asm volatile("mov.u32 %0, %%clusterid.y;" : "=r"(y));
    asm volatile("mov.u32 %0, %%clusterid.z;" : "=r"(z));
    asm volatile("mov.u32 %0, %%nclusterid.x;" : "=r"(nx));
    asm volatile("mov.u32 %0, %%nclusterid.y;" : "=r"(ny));
    return (z * ny + y) * nx + x;
#else
    return (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
#endif
}

__device__ __forceinline__ uint64_t qp_globaltimer() {
#if defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0;
#endif
}

__device__ __forceinline__ void qp_paced_prologue() {
    __nanosleep((qp_cluster_id() % $BUCKETSu) * $STEPu);
}

__global__ void qp_paced_axpy(const float* x, float* y, float a, int n, uint64_t* starts) {
    qp_paced_prologue();
    if (threadIdx.x == 0) starts[blockIdx.x] = qp_globaltimer();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __fadd_rn(__fmul_rn(a, x[i]), y[i]);
}
`
