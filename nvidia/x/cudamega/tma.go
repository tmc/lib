package cudamega

import (
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudatma"
)

// LocalityDomainSource provides CUDA C++ device helpers for reading the PTX 9.5
// %locality_domain_id and %locality_domain_supplemental_sm special registers
// and issuing an async-proxy restricted bulk wait on sm_100+ and sm_120+
// targets under CUDA 13.5+ (falling back to cp.async.bulk.wait_group 0 on
// sm_90+ or pre-13.5 toolkits).
//
// Note that on sm_100+ under CUDA 13.5+, cudamega_async_proxy_bulk_wait_zero
// emits cp.async.bulk.wait_group.sync_restrict::proxy::async 0, which orders
// prior async-proxy accesses only before subsequent async-proxy accesses (not
// generic-proxy reads or writes), whereas the sm_90 fallback
// (cp.async.bulk.wait_group 0) also orders subsequent generic-proxy accesses.
// Callers that next reuse the shared-memory source generically or read the
// destination with generic loads on sm_100+ must use an unrestricted
// cp.async.bulk.wait_group or an explicit proxy fence.
const LocalityDomainSource = `
__device__ __forceinline__ unsigned int cudamega_locality_domain_id() {
    unsigned int id = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
    asm volatile("mov.u32 %0, %%locality_domain_id;" : "=r"(id));
#endif
    return id;
}

__device__ __forceinline__ unsigned int cudamega_locality_domain_supplemental_sm() {
    unsigned int supp = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
    asm volatile("mov.u32 %0, %%locality_domain_supplemental_sm;" : "=r"(supp));
#endif
    return supp;
}

__device__ __forceinline__ void cudamega_async_proxy_bulk_wait_zero() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
    asm volatile("cp.async.bulk.wait_group.sync_restrict::proxy::async 0;" ::: "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
#endif
}
`

// EmitLocalityDomainID emits a PTX 9.5 mov.u32 instruction that reads the
// %locality_domain_id special register into dstReg:
//
//	mov.u32 dstReg, %locality_domain_id;
func EmitLocalityDomainID(dstReg string) (string, error) {
	dstReg = strings.TrimSpace(dstReg)
	if dstReg == "" {
		return "", errors.New("cudamega: empty destination register operand")
	}
	return fmt.Sprintf("mov.u32 %s, %%locality_domain_id;", dstReg), nil
}

// EmitLocalityDomainSupplementalSM emits a PTX 9.5 mov.u32 instruction that
// reads the %locality_domain_supplemental_sm special register into dstReg:
//
//	mov.u32 dstReg, %locality_domain_supplemental_sm;
func EmitLocalityDomainSupplementalSM(dstReg string) (string, error) {
	dstReg = strings.TrimSpace(dstReg)
	if dstReg == "" {
		return "", errors.New("cudamega: empty destination register operand")
	}
	return fmt.Sprintf("mov.u32 %s, %%locality_domain_supplemental_sm;", dstReg), nil
}

// EmitAsyncProxyBulkWait emits a PTX 9.5 cp.async.bulk.wait_group instruction
// restricted to the async proxy (PTX ISA 9.5 Section 9.7.10.28.6.2):
//
//	cp.async.bulk.wait_group.sync_restrict::proxy::async N;
func EmitAsyncProxyBulkWait(pending int) (string, error) {
	return cudatma.EmitWaitGroupAsyncProxy(pending)
}
