package mega

import (
	"strings"
	"testing"
)

func TestCUDALowerStageDevicePartsBarrierMemoryClobber(t *testing.T) {
	raw := `// stage kernel
__global__ void __launch_bounds__(128) my_stage(
    float* x) {
    __shared__ float s[128];
    s[threadIdx.x] = x[blockIdx.x * 128 + threadIdx.x];
    __syncthreads();
    x[blockIdx.x * 128 + threadIdx.x] = s[threadIdx.x];
}
`
	_, fnBody, err := CUDALowerStageDeviceParts("my_stage", raw, 128, false, map[string]bool{})
	if err != nil {
		t.Fatalf("CUDALowerStageDeviceParts: %v", err)
	}
	const want = `asm volatile("bar.sync 1, 128;" ::: "memory")`
	if !strings.Contains(fnBody, want) {
		t.Errorf("lowered body missing %q:\n%s", want, fnBody)
	}
	if strings.Contains(fnBody, "__syncthreads()") {
		t.Errorf("lowered body still contains __syncthreads():\n%s", fnBody)
	}
}

func TestCUDALowerStageDeviceParts256ThreadsKeepsSyncThreads(t *testing.T) {
	raw := `// stage kernel
__global__ void __launch_bounds__(256) my_stage(
    float* x) {
    __syncthreads();
}
`
	_, fnBody, err := CUDALowerStageDeviceParts("my_stage", raw, 256, false, map[string]bool{})
	if err != nil {
		t.Fatalf("CUDALowerStageDeviceParts: %v", err)
	}
	if !strings.Contains(fnBody, "__syncthreads()") {
		t.Errorf("256-thread stage should keep __syncthreads():\n%s", fnBody)
	}
	if strings.Contains(fnBody, "bar.sync 1,") {
		t.Errorf("256-thread stage unexpectedly emitted bar.sync 1:\n%s", fnBody)
	}
}
