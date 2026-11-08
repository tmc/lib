package cudadiag

import (
	"context"
	"errors"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

func TestNativeSystemInfoCapture(t *testing.T) {
	if os.Getenv("CUDADIAG_NATIVE_TEST") != "1" && os.Getenv("CUDATEST_NATIVE") != "1" {
		t.Skip("skipping native SystemInfo capture test; set CUDADIAG_NATIVE_TEST=1 under gpu-lock")
	}
	if os.Getenv("GPU_LOCK_HELD") != "1" {
		t.Fatal("GPU_LOCK_HELD=1 is required when CUDADIAG_NATIVE_TEST=1")
	}
	_, _ = cudatest.NVCC(t)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	opts := SystemInfoOptions{
		GPUIndex:   0,
		EngineName: "cudadiag-native-test",
		PIDs:       []int{os.Getpid()},
	}
	info, err := StartCaptureSystemInfo(ctx, opts)
	if err != nil {
		t.Fatalf("StartCaptureSystemInfo: %v", err)
	}
	FinishCaptureSystemInfo(ctx, info, opts)

	t.Logf("captured SystemInfo: host=%s os=%s/%s gpu[%d]=%q uuid=%s arch=%s sms=%d l2=%d drv=%s cuda_drv=%s cuda_rt=%s toolkit=%s cublaslt=%s nvrtc=%s nvcc=%s clocks=%d->%d/%dMHz power=%d->%d/%dmW throttle=0x%x load=%v->%v contended=%v git=%s(dirty=%v) libs=%v",
		info.Host, info.OS, info.Arch, info.GPUIndex, info.GPUName, info.UUID,
		info.SMArch, info.SMCount, info.L2CacheBytes,
		info.DriverVersion, info.CUDADriverVersion, info.CUDARuntimeVersion,
		info.CUDAToolkitVersion, info.CuBLASLtVersion, info.NVRTCVersion, info.NVCCVersion,
		info.StartSMClockMHz, info.EndSMClockMHz, info.MaxSMClockMHz,
		info.StartPowerMW, info.EndPowerMW, info.PowerLimitMW, info.ThrottleReasonsBitmask,
		info.HostLoadAvgStart, info.HostLoadAvgEnd, info.HostCPUContended,
		info.GitCommit, info.GitDirty, info.CUDALibs,
	)

	if err := info.Validate(); err != nil {
		t.Fatalf("live SystemInfo failed Validate(): %v", err)
	}

	// Verify that clearing a required hardware or library provenance field fails with ErrIncompleteSystemInfo.
	incomplete := *info
	incomplete.CuBLASLtVersion = ""
	if err := incomplete.Validate(); !errors.Is(err, ErrIncompleteSystemInfo) {
		t.Fatalf("incomplete SystemInfo (missing CuBLASLtVersion) Validate() = %v, want ErrIncompleteSystemInfo", err)
	}
}
