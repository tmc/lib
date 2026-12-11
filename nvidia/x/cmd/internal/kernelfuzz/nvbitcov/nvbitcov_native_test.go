// SPDX-License-Identifier: Apache-2.0

package nvbitcov

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// branchingKernelCU is a small clean-room CUDA kernel with three mutually
// exclusive control-flow branches selected by mode so native NVBit coverage
// tests prove true intra-kernel basic-block differentiation (not merely CTA
// entry).
const branchingKernelCU = `extern "C" __global__ void nvbitcov_branch_probe(float* out, int n, int mode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    float v = static_cast<float>(i + 1);
    if (mode == 0) {
        out[i] = v * 2.0f + 1.0f;
    } else if (mode == 1) {
        float t = v * v;
        out[i] = t - 3.0f;
    } else {
        float acc = v;
        for (int k = 0; k < 4; ++k) {
            acc = acc * 0.5f + 1.0f;
        }
        out[i] = acc;
    }
}
`

// carchiveHarnessGo is built with -buildmode=c-archive and linked behind
// tool/carchive_main.cpp so Go's nvidia/x/cuda launches are instrumented by
// NVBit under both LD_PRELOAD and CUDA_INJECTION64_PATH.
const carchiveHarnessGo = `package main

import "C"

import (
	"fmt"
	"os"
	"strconv"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

//export GoNVBitMain
func GoNVBitMain(argc C.int, argv **C.char) C.int {
	if int(argc) < 3 {
		fmt.Fprintf(os.Stderr, "usage: harness <cubin> <mode>\n")
		return 2
	}
	args := unsafe.Slice(argv, int(argc))
	cubinPath := C.GoString(args[1])
	mode, err := strconv.Atoi(C.GoString(args[2]))
	if err != nil {
		fmt.Fprintf(os.Stderr, "bad mode: %v\n", err)
		return 2
	}

	img, err := os.ReadFile(cubinPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "read cubin: %v\n", err)
		return 3
	}
	if err := driver.Load(""); err != nil {
		fmt.Fprintf(os.Stderr, "driver.Load: %v\n", err)
		return 4
	}
	if err := cuda.Init(); err != nil {
		fmt.Fprintf(os.Stderr, "cuda.Init: %v\n", err)
		return 5
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		fmt.Fprintf(os.Stderr, "NewDevice: %v\n", err)
		return 6
	}
	defer dev.Close()

	mod, err := cuda.LoadModule(dev, img)
	if err != nil {
		fmt.Fprintf(os.Stderr, "LoadModule: %v\n", err)
		return 7
	}
	defer mod.Close()

	fn, err := mod.Function("nvbitcov_branch_probe")
	if err != nil {
		fmt.Fprintf(os.Stderr, "Function: %v\n", err)
		return 8
	}

	const n = 64
	outBuf, err := cuda.Alloc[float32](dev, n)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Alloc: %v\n", err)
		return 9
	}
	defer outBuf.Close()

	stream := dev.DefaultStream()
	if err := fn.Grid(2, 1, 1).Block(32, 1, 1).On(stream).Launch(outBuf, int32(n), int32(mode)); err != nil {
		fmt.Fprintf(os.Stderr, "Launch: %v\n", err)
		return 10
	}
	host := make([]float32, n)
	if err := outBuf.CopyToHost(host); err != nil {
		fmt.Fprintf(os.Stderr, "CopyToHost: %v\n", err)
		return 11
	}
	fmt.Printf("NVBITCOV_HARNESS_OK mode=%d out[0]=%.2f out[63]=%.2f\n", mode, host[0], host[63])
	return 0
}

func main() {}
`

// TestNVBitCovNativeClosedGateControl verifies that with NVBITCOV_NATIVE unset,
// LocateNVBit reports ErrNVBitNotFound when NVBIT_PATH is empty.
func TestNVBitCovNativeClosedGateControl(t *testing.T) {
	if os.Getenv(EnvNativeGate) == "1" {
		t.Skip("closed-gate control runs only when NVBITCOV_NATIVE is unset")
	}
	t.Setenv(EnvNVBitPath, "")
	if _, err := LocateNVBit(""); !errors.Is(err, ErrNVBitNotFound) {
		t.Fatalf("closed-gate LocateNVBit err = %v, want ErrNVBitNotFound", err)
	}
}

// TestNVBitCovNative builds libnvbit_bb_cov.so against NVBIT_PATH, builds a
// c-archive Go CUDA harness linked with tool/carchive_main.cpp, runs a
// branching sm_121a kernel across distinct branch modes under LD_PRELOAD and
// CUDA_INJECTION64_PATH, and verifies per-kernel basic-block differentiation
// and liveness.
//
// Env-gated on:
//   - NVBITCOV_NATIVE=1
//   - NVBIT_PATH=<external NVBit installation directory>
//   - GPU_LOCK_HELD (verified via lock.Inherited)
func TestNVBitCovNative(t *testing.T) {
	if os.Getenv(EnvNativeGate) != "1" {
		t.Skip("native qualification pending: set NVBITCOV_NATIVE=1 and NVBIT_PATH under gpu-lock")
	}
	inst, err := LocateNVBit("")
	if err != nil {
		t.Fatalf("NVBITCOV_NATIVE=1 requires valid %s: %v", EnvNVBitPath, err)
	}
	h, err := lock.Ensure(t.Context(), lock.WithLabel(t.Name()))
	if err != nil {
		t.Fatalf("NVBITCOV_NATIVE=1 acquire gpu-lock: %v", err)
	}
	t.Cleanup(func() {
		if err := h.Close(); err != nil {
			t.Errorf("release gpu-lock: %v", err)
		}
	})
	t.Logf("gpu-lock: %s; nvbit core: %s", h.Dir(), inst.CoreDir)

	nvcc, _ := cudatest.NVCC(t)
	arch := strings.TrimSpace(os.Getenv("NVBITCOV_GPU_ARCH"))
	if arch == "" {
		arch = "sm_121a"
	}
	cudatest.SkipUnlessTarget(t, nvcc, arch)

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	baseTmp := filepath.Join(home, "tmp", "lib", "nvbitcov-native")
	if err := os.MkdirAll(baseTmp, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", baseTmp, err)
	}
	workDir, err := os.MkdirTemp(baseTmp, "run-")
	if err != nil {
		t.Fatalf("MkdirTemp: %v", err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(workDir) })

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	// 1. Build libnvbit_bb_cov.so outside the repo.
	toolSO, err := BuildTool(ctx, BuildConfig{
		NVBitPath: inst.CoreDir,
		OutDir:    workDir,
		Arch:      arch,
		NVCC:      nvcc,
	})
	if err != nil {
		t.Fatalf("BuildTool: %v", err)
	}

	// 2. Compile clean-room branching probe cubin.
	probeCU := filepath.Join(workDir, "branch_probe.cu")
	probeCubin := filepath.Join(workDir, "branch_probe.cubin")
	if err := os.WriteFile(probeCU, []byte(branchingKernelCU), 0o644); err != nil {
		t.Fatalf("write probe cu: %v", err)
	}
	if out, err := exec.CommandContext(ctx, nvcc, "-arch="+arch, "--cubin", "-o", probeCubin, probeCU).CombinedOutput(); err != nil {
		t.Fatalf("nvcc probe cubin: %v\n%s", err, out)
	}

	// 3. Build Go c-archive harness and link with tool/carchive_main.cpp.
	pkgDir, err := PackageDir()
	if err != nil {
		t.Fatalf("PackageDir: %v", err)
	}
	harnessDir := filepath.Join(workDir, "carch")
	if err := os.MkdirAll(harnessDir, 0o755); err != nil {
		t.Fatalf("mkdir harness: %v", err)
	}
	harnessGo := filepath.Join(harnessDir, "main.go")
	if err := os.WriteFile(harnessGo, []byte(carchiveHarnessGo), 0o644); err != nil {
		t.Fatalf("write harness go: %v", err)
	}
	archivePath := filepath.Join(workDir, "libgoharness.a")
	goCmd := exec.CommandContext(ctx, "go", "build", "-buildmode=c-archive", "-o", archivePath, harnessGo)
	goCmd.Dir = pkgDir
	if out, err := goCmd.CombinedOutput(); err != nil {
		t.Fatalf("go build -buildmode=c-archive: %v\n%s", err, out)
	}

	cxx := strings.TrimSpace(os.Getenv("CXX"))
	if cxx == "" {
		cxx = "c++"
	}
	harnessBin := filepath.Join(workDir, "nvbitcov_harness")
	mainCPP := filepath.Join(pkgDir, "tool", "carchive_main.cpp")
	linkCmd := exec.CommandContext(ctx, cxx, "-O2", mainCPP, archivePath, "-lpthread", "-ldl", "-o", harnessBin)
	if out, err := linkCmd.CombinedOutput(); err != nil {
		t.Fatalf("link c-archive harness: %v\n%s", err, out)
	}

	runMode := func(label string, mode int, useInjection bool) *CoverageMap {
		t.Helper()
		covFile := filepath.Join(workDir, label+".cov")
		cmd := exec.CommandContext(ctx, harnessBin, probeCubin, strconv.Itoa(mode))
		cmd.Env = HarnessEnv(os.Environ(), toolSO, covFile, useInjection)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("%s (mode=%d, injection=%v): %v\n%s", label, mode, useInjection, err, out)
		}
		if !strings.Contains(string(out), "NVBITCOV_HARNESS_OK") {
			t.Fatalf("%s missing NVBITCOV_HARNESS_OK:\n%s", label, out)
		}
		cm, err := ParseFile(covFile)
		if err != nil {
			t.Fatalf("%s ParseFile(%s): %v", label, covFile, err)
		}
		if err := cm.CheckLiveness(); err != nil {
			t.Fatalf("%s CheckLiveness: %v", label, err)
		}
		k := cm.Kernel("nvbitcov_branch_probe")
		if k == nil {
			t.Fatalf("%s missing kernel nvbitcov_branch_probe (got %d kernels)", label, len(cm.Kernels))
		}
		t.Logf("%s: launches=%d bbs=%d/%d edges=%d hits=%d",
			label, k.Launches, k.CoveredBlocks(), k.TotalBlocks(), cm.CoveredEdges(), k.TotalHits())
		return cm
	}

	// 4. Measure branch differentiation under LD_PRELOAD across modes 0, 1, 2.
	cm0 := runMode("ld_preload_mode0", 0, false)
	cm1 := runMode("ld_preload_mode1", 1, false)
	cm2 := runMode("ld_preload_mode2", 2, false)

	if cm1.DiffBlocks(cm0) == 0 && cm0.DiffBlocks(cm1) == 0 {
		t.Fatalf("mode=0 and mode=1 covered identical basic blocks; expected intra-kernel branch differentiation")
	}
	var merged CoverageMap
	merged.Merge(cm0)
	merged.Merge(cm1)
	merged.Merge(cm2)
	if merged.CoveredBlocks() <= cm0.CoveredBlocks() {
		t.Fatalf("merged covered BBs (%d) did not grow over single-mode run (%d)",
			merged.CoveredBlocks(), cm0.CoveredBlocks())
	}

	// 5. Verify CUDA_INJECTION64_PATH mode also instruments the c-archive harness.
	cmInj := runMode("cuda_injection_mode0", 0, true)
	if cmInj.CoveredBlocks() != cm0.CoveredBlocks() {
		t.Fatalf("CUDA_INJECTION64_PATH covered %d BBs, LD_PRELOAD covered %d BBs",
			cmInj.CoveredBlocks(), cm0.CoveredBlocks())
	}
	t.Logf("NVBITCOV_NATIVE_PASS arch=%s mode0_bbs=%d mode1_bbs=%d mode2_bbs=%d merged_bbs=%d total_bbs=%d merged_edges=%d",
		arch, cm0.CoveredBlocks(), cm1.CoveredBlocks(), cm2.CoveredBlocks(),
		merged.CoveredBlocks(), merged.TotalBlocks(), merged.CoveredEdges())
}
