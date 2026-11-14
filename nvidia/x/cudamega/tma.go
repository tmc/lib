package cudamega

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudatma"
)

// LocalityDomainSource provides CUDA C++ device helpers for reading the PTX 9.5
// %locality_domain_id and %locality_domain_supplemental_sm special registers
// and issuing an async-proxy restricted bulk wait.
//
// The registers are read only where CUDAMEGA_LOCALITY_REGISTERS is 1: when
// the source is compiled by CUDA 13.5 or later for an sm_100, sm_103 or
// sm_110 target, the parts that can have more than one locality domain.
// Elsewhere, on the host and on sm_120 and sm_121 among others, the
// helpers return the defined fallback, domain 0 and not supplemental. ptxas
// 13.5 accepts the registers for every target from sm_100 up, but an older
// assembler rejects them; the guard keeps the source independent of which
// one runs. On sm_121a ptxas 13.5 lowers both to the compile-time constant
// 0, and no instruction reads them at run time; on sm_100a it reads them
// from SR_VIRTID and a byte table in constant bank 0.
// Defining CUDAMEGA_REQUIRE_LOCALITY_REGISTERS turns the fallback into a
// compile error, for a kernel that must not run without real domain IDs;
// [CheckLocalityRegisters] answers the same question on the host.
//
// cudamega_async_proxy_bulk_wait_zero, on sm_100+ under CUDA 13.5+, emits
// cp.async.bulk.wait_group.sync_restrict::proxy::async 0 (falling back to
// cp.async.bulk.wait_group 0 on sm_90+ or pre-13.5 toolkits), which orders
// prior async-proxy accesses only before subsequent async-proxy accesses (not
// generic-proxy reads or writes), whereas the sm_90 fallback
// (cp.async.bulk.wait_group 0) also orders subsequent generic-proxy accesses.
// Callers that next reuse the shared-memory source generically or read the
// destination with generic loads on sm_100+ must use an unrestricted
// cp.async.bulk.wait_group or an explicit proxy fence.
const LocalityDomainSource = `
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
#define CUDAMEGA_LOCALITY_REGISTERS 1
#else
#define CUDAMEGA_LOCALITY_REGISTERS 0
#if defined(__CUDA_ARCH__) && defined(CUDAMEGA_REQUIRE_LOCALITY_REGISTERS)
#error "cudamega: %locality_domain_id needs CUDA 13.5 (PTX ISA 9.5) and an sm_100, sm_103 or sm_110 target"
#endif
#endif

__device__ __forceinline__ unsigned int cudamega_locality_domain_id() {
    unsigned int id = 0u;
#if CUDAMEGA_LOCALITY_REGISTERS
    asm volatile("mov.u32 %0, %%locality_domain_id;" : "=r"(id));
#endif
    return id;
}

__device__ __forceinline__ unsigned int cudamega_locality_domain_supplemental_sm() {
    unsigned int supp = 0u;
#if CUDAMEGA_LOCALITY_REGISTERS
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

// ErrNoLocalityRegisters reports a target or toolkit for which
// [LocalityDomainSource] does not read the locality-domain registers.
var ErrNoLocalityRegisters = errors.New("cudamega: no locality-domain registers")

// CheckLocalityRegisters reports whether [LocalityDomainSource], compiled
// for target, such as "sm_100a", by CUDA cudaMajor.cudaMinor, reads
// %locality_domain_id and %locality_domain_supplemental_sm rather than
// returning the fallback, domain 0 and not supplemental. It returns an
// error wrapping [ErrNoLocalityRegisters] that names the reason if not.
func CheckLocalityRegisters(target string, cudaMajor, cudaMinor int) error {
	digits := strings.TrimRight(strings.TrimPrefix(target, "sm_"), "af")
	cc, err := strconv.Atoi(digits)
	if !strings.HasPrefix(target, "sm_") || err != nil || cc <= 0 {
		return fmt.Errorf("cudamega: target %q", target)
	}
	if cc < 100 || cc >= 120 {
		return fmt.Errorf("%w: target %s; the registers are read on sm_100, sm_103 and sm_110", ErrNoLocalityRegisters, target)
	}
	if cudaMajor < 13 || cudaMajor == 13 && cudaMinor < 5 {
		return fmt.Errorf("%w: CUDA %d.%d; PTX ISA 9.5 needs CUDA 13.5", ErrNoLocalityRegisters, cudaMajor, cudaMinor)
	}
	return nil
}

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
