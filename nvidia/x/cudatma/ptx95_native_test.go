package cudatma

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudaptx"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

// TestNativePTX95TMAAllocClassAndAsyncProxyWait compiles and runs the PTX 9.5
// TMA alloc_class and async-proxy bulk wait probe on GB10 (sm_121a).
//
// Note on the async-proxy wait checks:
//   - The nvdisasm check (verifyAsyncProxyWaitSASSPosition) is a lowering-present
//     check verifying UBLKCP / DEPBAR / UBLKCP in the SASS stream.
//   - The device-side data check on smem_dst[0] and smem_dst[3] (h_status[4..5])
//     is a positive control only: under the R2 ordering mutant (wait before
//     commit_group) the second copy races the first on hardware (unmeasured and
//     not expected to fail reliably on a single run). R2 is killed by two static
//     checks: the PTX text-order check and AuditTensormapReplaceAllocClass (on
//     both the host fixture and nvcc's emitted PTX below).
func TestNativePTX95TMAAllocClassAndAsyncProxyWait(t *testing.T) {
	if os.Getenv("CUDATMA_NATIVE_TEST") != "1" && os.Getenv("CUDA_TMA_NATIVE") != "1" {
		t.Skip("set CUDATMA_NATIVE_TEST=1 to run native GB10 TMA alloc_class and async-proxy bulk wait test")
	}
	if os.Getenv("GPU_LOCK_DISABLED") != "" || os.Getenv("CUDATEST_NO_LOCK") != "" {
		t.Fatalf("%v: native lock bypass is set", cudalock.ErrNotInherited)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("gpu-lock required for native test: %v", err)
	}

	target := tmaTarget()
	kernelSrc, err := PTX95AllocClassFixtureSource(target)
	if err != nil {
		t.Fatalf("emit PTX 9.5 fixture for %s: %v", target, err)
	}

	nvcc, nvccVer := cudatest.NVCC(t)
	t.Logf("nvcc=%s version=%s target=%s", nvcc, nvccVer, target)
	cudatest.SkipUnlessTarget(t, nvcc, target)

	dir := t.TempDir()
	cuPath := filepath.Join(dir, "ptx95_alloc_class.cu")
	ptxPath := filepath.Join(dir, "ptx95_alloc_class.ptx")
	cubinPath := filepath.Join(dir, "ptx95_alloc_class.cubin")
	binPath := filepath.Join(dir, "ptx95_alloc_class")

	harness := kernelSrc + `
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>

int main() {
    if (cuInit(0) != CUDA_SUCCESS) return 2;
    void *backing_a = 0, *backing_b = 0;
    if (cudaMalloc(&backing_a, 512) != cudaSuccess) return 3;
    if (cudaMalloc(&backing_b, 512) != cudaSuccess) return 4;

    CUtensorMap host_map __attribute__((aligned(128)));
    cuuint64_t global_dim[2] = {16, 16};
    cuuint64_t global_strides[1] = {16 * 2};
    cuuint32_t box_dim[2] = {16, 16};
    cuuint32_t elem_strides[2] = {1, 1};
    CUresult res = cuTensorMapEncodeTiled(
        &host_map,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        2,
        backing_a,
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    if (res != CUDA_SUCCESS) {
        fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", (int)res);
        return 5;
    }

    unsigned char* d_desc = 0;
    if (cudaMalloc((void**)&d_desc, sizeof(CUtensorMap)) != cudaSuccess) return 6;
    if (((uintptr_t)d_desc & 127u) != 0u) return 7;
    if (cudaMemcpy(d_desc, &host_map, sizeof(CUtensorMap), cudaMemcpyHostToDevice) != cudaSuccess) return 8;

    unsigned int h_bulk[4] = {0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu};
    unsigned int* d_bulk = 0;
    if (cudaMalloc((void**)&d_bulk, sizeof(h_bulk)) != cudaSuccess) return 9;
    if (((uintptr_t)d_bulk & 15u) != 0u) return 10;
    if (cudaMemcpy(d_bulk, h_bulk, sizeof(h_bulk), cudaMemcpyHostToDevice) != cudaSuccess) return 11;

    unsigned int h_status[6] = {
        0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu,
        0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu
    };
    unsigned int* d_status = 0;
    if (cudaMalloc((void**)&d_status, sizeof(h_status)) != cudaSuccess) return 12;
    if (cudaMemcpy(d_status, h_status, sizeof(h_status), cudaMemcpyHostToDevice) != cudaSuccess) return 13;

    cudatma_ptx95_alloc_class_and_async_proxy_probe<<<1, 1>>>(d_desc, backing_b, d_bulk, d_status);
    if (cudaDeviceSynchronize() != cudaSuccess) return 14;
    if (cudaMemcpy(h_status, d_status, sizeof(h_status), cudaMemcpyDeviceToHost) != cudaSuccess) return 15;

    if (h_status[0] != 1u) {
        fprintf(stderr, "alloc_class_large after .alloc_large = %u, want 1\n", h_status[0]);
        return 17;
    }
    if (h_status[1] != 1u) {
        fprintf(stderr, "alloc_class_large after .alloc_same (following .alloc_large) = %u, want 1\n", h_status[1]);
        return 18;
    }
    if (h_status[2] != 0u) {
        fprintf(stderr, "alloc_class_large after .alloc_small = %u, want 0\n", h_status[2]);
        return 19;
    }
    if (h_status[3] != 0u) {
        fprintf(stderr, "alloc_class_large after .alloc_same (following .alloc_small) = %u, want 0\n", h_status[3]);
        return 20;
    }
    if (h_status[4] != 0x13579bdfu || h_status[5] != 0x76543210u) {
        fprintf(stderr, "chained async-proxy smem_dst mismatch: smem_dst[0]=%#x smem_dst[3]=%#x\n",
            h_status[4], h_status[5]);
        return 21;
    }
    return 0;
}
`
	if err := os.WriteFile(cuPath, []byte(harness), 0600); err != nil {
		t.Fatal(err)
	}
	ctx := testdeadline.Context(t)
	if out, err := testdeadline.Command(ctx, nvcc, "-arch="+target, "-ptx", cuPath, "-o", ptxPath).CombinedOutput(); err != nil {
		t.Fatalf("compile PTX: %v\n%s", testdeadline.Err(ctx, err), out)
	}
	ptxBytes, err := os.ReadFile(ptxPath)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := cudaptx.ParseString(string(ptxBytes))
	if err != nil {
		t.Fatalf("cudaptx.ParseString on nvcc PTX: %v", err)
	}
	if err := AuditTensormapReplaceAllocClass(mod); err != nil {
		t.Fatalf("AuditTensormapReplaceAllocClass on nvcc PTX: %v", err)
	}

	if out, err := testdeadline.Command(ctx, nvcc, "-arch="+target, "-cubin", cuPath, "-o", cubinPath).CombinedOutput(); err != nil {
		t.Fatalf("compile cubin: %v\n%s", testdeadline.Err(ctx, err), out)
	}
	nvdisasm := filepath.Join(filepath.Dir(nvcc), "nvdisasm")
	sassOut, err := testdeadline.Command(ctx, nvdisasm, cubinPath).CombinedOutput()
	if err != nil {
		t.Fatalf("nvdisasm %s: %v\n%s", cubinPath, testdeadline.Err(ctx, err), sassOut)
	}
	if err := verifyAsyncProxyWaitSASSPosition(string(sassOut)); err != nil {
		t.Fatalf("verifyAsyncProxyWaitSASSPosition failed: %v\nSASS:\n%s", err, sassOut)
	}

	// Name the virtual architecture: -arch=sm_121a alone lets nvcc assemble
	// the executable's PTX for compute_121, which rejects the alloc_* and
	// tensormap.query forms the -ptx and -cubin steps above accept.
	gencode := "arch=compute_" + strings.TrimPrefix(target, "sm_") + ",code=" + target
	if out, err := testdeadline.Command(ctx, nvcc, "-gencode", gencode, cuPath, "-lcuda", "-o", binPath).CombinedOutput(); err != nil {
		t.Fatalf("compile binary: %v\n%s", testdeadline.Err(ctx, err), out)
	}
	if out, err := exec.CommandContext(ctx, binPath).CombinedOutput(); err != nil {
		t.Fatalf("native execution failed: %v\n%s", testdeadline.Err(ctx, err), out)
	}
}
