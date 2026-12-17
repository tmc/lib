// Copyright 2026 The Authors. All rights reserved.

// Package ceilingcmd implements the `cudaprof ceiling` hardware microbenchmark
// suite and the `cudaprof roofline` analytic phase/step SOL and SVG/HTML
// renderer.
package ceilingcmd

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublas"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

const microbenchCUDA = `
#include <cuda_runtime.h>
typedef unsigned long long u64;

extern "C" __global__ void empty_kernel() {}

// Dense FP32 FMA microbenchmark: 8 independent accumulators, unrolled 64x per
// outer iteration, 2 FLOPs per FMA => 8 * 64 * 2 = 1024 FLOPs per iter per thread.
// m and c are passed as runtime arguments and every thread has a live sink
// predicate so ptxas cannot constant-fold or DCE non-zero threads.
extern "C" __global__ void fp32_fma_kernel(float* out, int iters, float m, float c) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a0 = 1.0001f + (tid & 255) * 1e-4f;
    float a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
    float a4 = 1.0005f, a5 = 1.0006f, a6 = 1.0007f, a7 = 1.0008f;
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int u = 0; u < 64; ++u) {
            a0 = fmaf(a0, m, c);
            a1 = fmaf(a1, m, c);
            a2 = fmaf(a2, m, c);
            a3 = fmaf(a3, m, c);
            a4 = fmaf(a4, m, c);
            a5 = fmaf(a5, m, c);
            a6 = fmaf(a6, m, c);
            a7 = fmaf(a7, m, c);
        }
    }
    float s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    if (s == 123456789.0f) out[tid & 15] = s;
}

extern "C" __global__ void dram_read_f4(const float4* __restrict__ in, float* __restrict__ sink, u64 n) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (u64 i = idx; i < n; i += stride) {
        float4 v = __ldcs(&in[i]);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (idx == 0) sink[0] = acc.x + acc.y + acc.z + acc.w;
}

extern "C" __global__ void dram_write_f4(float4* __restrict__ out, u64 n) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
    for (u64 i = idx; i < n; i += stride) {
        out[i] = v;
    }
}

extern "C" __global__ void dram_copy_f4(const float4* __restrict__ in, float4* __restrict__ out, u64 n) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = idx; i < n; i += stride) {
        out[i] = __ldcs(&in[i]);
    }
}

extern "C" __global__ void dram_triad_f4(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ c, float alpha, u64 n) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = idx; i < n; i += stride) {
        float4 va = __ldcs(&a[i]);
        float4 vb = __ldcs(&b[i]);
        c[i] = make_float4(va.x + alpha * vb.x, va.y + alpha * vb.y, va.z + alpha * vb.z, va.w + alpha * vb.w);
    }
}

extern "C" __global__ void l2_read_f4(const float4* __restrict__ in, float* __restrict__ sink, u64 n, int passes) {
    u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    u64 stride = (u64)gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < passes; ++p) {
        for (u64 i = idx; i < n; i += stride) {
            float4 v = __ldcg(&in[i]);
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
    }
    if (idx == 0) sink[0] = acc.x + acc.y + acc.z + acc.w;
}
`

// RunCeiling executes `cudaprof ceiling`.
func RunCeiling(args []string) int {
	log.SetFlags(0)
	log.SetPrefix("cudaprof ceiling: ")
	fs := flag.NewFlagSet("ceiling", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	outPath := fs.String("o", "", "output JSON path (default stdout)")
	commit := fs.String("commit", "", "git commit hash of the measuring code (defaults to VCS stamp)")
	gpu := fs.Int("gpu", 0, "CUDA device ordinal")
	runs := fs.Int("runs", 10, "timed iterations per microbenchmark")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if err := runCeiling(*outPath, *commit, *gpu, *runs); err != nil {
		log.Print(err)
		return 1
	}
	return 0
}

func runCeiling(outPath, commit string, gpu, runs int) error {
	if commit == "" {
		commit = vcsCommit()
	}
	if commit == "" {
		commit = "unknown"
	}
	lease, err := lock.Ensure(context.Background(), lock.WithHostExclusive(), lock.WithLabel("cudaprof-ceiling"))
	if err != nil {
		return fmt.Errorf("acquire gpu lock: %w", err)
	}
	defer lease.Close()
	if runs < 3 {
		runs = 3
	}

	runtime.LockOSThread()
	defer runtime.UnlockOSThread()

	if err := driver.Init(0); err != nil {
		return fmt.Errorf("cuInit: %w", err)
	}
	dev, err := driver.DeviceGet(gpu)
	if err != nil {
		return fmt.Errorf("cuDeviceGet(%d): %w", gpu, err)
	}
	ctx, err := dev.PrimaryCtxRetain()
	if err != nil {
		return fmt.Errorf("PrimaryCtxRetain: %w", err)
	}
	defer dev.PrimaryCtxRelease()
	if err := ctx.SetCurrent(); err != nil {
		return fmt.Errorf("SetCurrent: %w", err)
	}

	devName, err := dev.Name()
	if err != nil {
		return err
	}
	smCount, err := dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil {
		return err
	}
	major, err := dev.Attribute(driver.DevAttrComputeCapabilityMajor)
	if err != nil {
		return err
	}
	minor, err := dev.Attribute(driver.DevAttrComputeCapabilityMinor)
	if err != nil {
		return err
	}
	arch := fmt.Sprintf("sm_%d%d", major, minor)
	if major >= 9 {
		arch += "a"
	}
	drvVer, _ := driver.DriverGetVersion()
	host, _ := os.Hostname()

	log.Printf("measuring ceilings on %s (%s, %d SMs, host=%s)", devName, arch, smCount, host)

	cm, err := nvrtc.Compile(microbenchCUDA, nvrtc.WithName("ceiling_bench.cu"), nvrtc.WithPhysicalArch(int(major), int(minor)), nvrtc.WithNoCache())
	if err != nil {
		return fmt.Errorf("nvrtc compile: %w", err)
	}
	mod, err := driver.ModuleLoadData(cm.CUBIN())
	if err != nil {
		return fmt.Errorf("ModuleLoadData: %w", err)
	}
	defer mod.Close()

	fnEmpty, err := mod.Function("empty_kernel")
	if err != nil {
		return err
	}
	fnFMA, err := mod.Function("fp32_fma_kernel")
	if err != nil {
		return err
	}
	fnRead, err := mod.Function("dram_read_f4")
	if err != nil {
		return err
	}
	fnWrite, err := mod.Function("dram_write_f4")
	if err != nil {
		return err
	}
	fnCopy, err := mod.Function("dram_copy_f4")
	if err != nil {
		return err
	}
	fnTriad, err := mod.Function("dram_triad_f4")
	if err != nil {
		return err
	}
	fnL2, err := mod.Function("l2_read_f4")
	if err != nil {
		return err
	}

	stream, err := driver.NewStream(driver.StreamNonBlocking)
	if err != nil {
		return err
	}
	defer stream.Close()

	timeOp := func(warmup, iters int, fn func() error) (float64, error) {
		for i := 0; i < warmup; i++ {
			if err := fn(); err != nil {
				return 0, err
			}
		}
		if err := stream.Synchronize(); err != nil {
			return 0, err
		}
		evStart, err := driver.NewEvent(driver.EventDefault)
		if err != nil {
			return 0, err
		}
		defer evStart.Close()
		evEnd, err := driver.NewEvent(driver.EventDefault)
		if err != nil {
			return 0, err
		}
		defer evEnd.Close()

		samples := make([]float64, 0, iters)
		for i := 0; i < iters; i++ {
			if err := evStart.Record(stream); err != nil {
				return 0, err
			}
			if err := fn(); err != nil {
				return 0, err
			}
			if err := evEnd.Record(stream); err != nil {
				return 0, err
			}
			if err := evEnd.Synchronize(); err != nil {
				return 0, err
			}
			ms, err := evStart.ElapsedTime(evEnd)
			if err != nil {
				return 0, err
			}
			if ms <= 0 || math.IsNaN(float64(ms)) || math.IsInf(float64(ms), 0) {
				return 0, fmt.Errorf("invalid event duration %v ms", ms)
			}
			samples = append(samples, float64(ms))
		}
		return medianElapsed(samples), nil
	}

	// 1. BF16 Tensor Core peak via cublasGemmEx (both 8192^3 and 4096^3).
	blas, err := cublas.Create()
	if err != nil {
		return fmt.Errorf("cublas.Create: %w", err)
	}
	defer blas.Close()
	if err := blas.SetStream(stream); err != nil {
		return err
	}
	benchBF16 := func(n int32, warm, it int) (float64, float64, error) {
		bytes := uint(n) * uint(n) * 2
		dA, err := driver.MemAllocBytes(bytes)
		if err != nil {
			return 0, 0, err
		}
		defer dA.Free()
		dB, err := driver.MemAllocBytes(bytes)
		if err != nil {
			return 0, 0, err
		}
		defer dB.Free()
		dC, err := driver.MemAllocBytes(uint(n) * uint(n) * 4)
		if err != nil {
			return 0, 0, err
		}
		defer dC.Free()
		alpha := cublas.Float32Scalar(1.0)
		beta := cublas.Float32Scalar(0.0)
		ms, err := timeOp(warm, it, func() error {
			return blas.GemmEx(
				cublas.OpN, cublas.OpN, n, n, n,
				alpha,
				dA, cublas.R16BF, n,
				dB, cublas.R16BF, n,
				beta,
				dC, cublas.R32F, n,
				cublas.Compute32F, cublas.GemmDefault,
			)
		})
		if err != nil {
			return 0, 0, err
		}
		flops := 2.0 * float64(n) * float64(n) * float64(n)
		return flops / (ms * 1e9), ms, nil
	}

	bf16_4096, ms4096, err := benchBF16(4096, 5, runs)
	if err != nil {
		return fmt.Errorf("bf16 4096^3: %w", err)
	}
	bf16_8192, ms8192, err := benchBF16(8192, 3, runs)
	if err != nil {
		return fmt.Errorf("bf16 8192^3: %w", err)
	}
	log.Printf("BF16 Tensor: 8192^3 = %.2f TFLOP/s (%.3f ms), 4096^3 = %.2f TFLOP/s (%.3f ms)", bf16_8192, ms8192, bf16_4096, ms4096)

	// 2. FP32 FMA peak.
	dSink, err := driver.MemAllocBytes(64)
	if err != nil {
		return err
	}
	defer dSink.Free()
	fmaBlocks := uint32(smCount * 16)
	const fmaThreads = uint32(256)
	const fmaIters = int32(4096)
	msFMA, err := timeOp(3, runs, func() error {
		pOut := dSink
		it := fmaIters
		mVal := float32(0.999999)
		cVal := float32(0.000001)
		params := []unsafe.Pointer{unsafe.Pointer(&pOut), unsafe.Pointer(&it), unsafe.Pointer(&mVal), unsafe.Pointer(&cVal)}
		return fnFMA.LaunchKernel(driver.Dim3{X: fmaBlocks, Y: 1, Z: 1}, driver.Dim3{X: fmaThreads, Y: 1, Z: 1}, 0, stream, params)
	})
	if err != nil {
		return fmt.Errorf("fp32 fma: %w", err)
	}
	fmaFlops := float64(fmaBlocks) * float64(fmaThreads) * float64(fmaIters) * 1024.0
	fp32TFLOPS := fmaFlops / (msFMA * 1e9)
	log.Printf("FP32 FMA: %.2f TFLOP/s (%.3f ms)", fp32TFLOPS, msFMA)

	// 3. DRAM Read / Write / Copy / Triad (512 MiB for read/write, 256 MiB per array for copy/triad).
	const readBytes = uint64(512 << 20)
	const triadBytes = uint64(256 << 20)
	dA, err := driver.MemAllocBytes(uint(readBytes))
	if err != nil {
		return err
	}
	defer dA.Free()
	dB, err := driver.MemAllocBytes(uint(triadBytes))
	if err != nil {
		return err
	}
	defer dB.Free()
	dC, err := driver.MemAllocBytes(uint(triadBytes))
	if err != nil {
		return err
	}
	defer dC.Free()
	if err := dA.MemsetD32Async(0x3f800000, uint(readBytes/4), stream); err != nil {
		return fmt.Errorf("initialize dA: %w", err)
	}
	if err := dB.MemsetD32Async(0x3f800000, uint(triadBytes/4), stream); err != nil {
		return fmt.Errorf("initialize dB: %w", err)
	}
	if err := dC.MemsetD32Async(0x3f800000, uint(triadBytes/4), stream); err != nil {
		return fmt.Errorf("initialize dC: %w", err)
	}

	bwBlocks := uint32(smCount * 8)
	const bwThreads = uint32(256)

	nReadF4 := readBytes / 16
	msRead, err := timeOp(3, runs, func() error {
		pIn, pSink, n := dA, dSink, nReadF4
		params := []unsafe.Pointer{unsafe.Pointer(&pIn), unsafe.Pointer(&pSink), unsafe.Pointer(&n)}
		return fnRead.LaunchKernel(driver.Dim3{X: bwBlocks, Y: 1, Z: 1}, driver.Dim3{X: bwThreads, Y: 1, Z: 1}, 0, stream, params)
	})
	if err != nil {
		return fmt.Errorf("dram read: %w", err)
	}
	dramReadGBps := float64(readBytes) / (msRead * 1e6)

	msWrite, err := timeOp(3, runs, func() error {
		pOut, n := dA, nReadF4
		params := []unsafe.Pointer{unsafe.Pointer(&pOut), unsafe.Pointer(&n)}
		return fnWrite.LaunchKernel(driver.Dim3{X: bwBlocks, Y: 1, Z: 1}, driver.Dim3{X: bwThreads, Y: 1, Z: 1}, 0, stream, params)
	})
	if err != nil {
		return fmt.Errorf("dram write: %w", err)
	}
	dramWriteGBps := float64(readBytes) / (msWrite * 1e6)

	nTriadF4 := triadBytes / 16
	msCopy, err := timeOp(3, runs, func() error {
		pIn, pOut, n := dB, dC, nTriadF4
		params := []unsafe.Pointer{unsafe.Pointer(&pIn), unsafe.Pointer(&pOut), unsafe.Pointer(&n)}
		return fnCopy.LaunchKernel(driver.Dim3{X: bwBlocks, Y: 1, Z: 1}, driver.Dim3{X: bwThreads, Y: 1, Z: 1}, 0, stream, params)
	})
	if err != nil {
		return fmt.Errorf("dram copy: %w", err)
	}
	dramCopyGBps := float64(2*triadBytes) / (msCopy * 1e6)

	msTriad, err := timeOp(3, runs, func() error {
		pA, pB, pC, alpha, n := dA, dB, dC, float32(2.0), nTriadF4
		params := []unsafe.Pointer{unsafe.Pointer(&pA), unsafe.Pointer(&pB), unsafe.Pointer(&pC), unsafe.Pointer(&alpha), unsafe.Pointer(&n)}
		return fnTriad.LaunchKernel(driver.Dim3{X: bwBlocks, Y: 1, Z: 1}, driver.Dim3{X: bwThreads, Y: 1, Z: 1}, 0, stream, params)
	})
	if err != nil {
		return fmt.Errorf("dram triad: %w", err)
	}
	dramTriadGBps := float64(3*triadBytes) / (msTriad * 1e6)
	log.Printf("DRAM: read=%.2f write=%.2f copy=%.2f triad=%.2f GB/s", dramReadGBps, dramWriteGBps, dramCopyGBps, dramTriadGBps)

	// 4. Only report an L2 rate when the working set fits the cache.
	const l2Bytes = uint64(8 << 20)
	const l2Passes = int32(64)
	l2 := obsmodel.CeilingMeasurement{Provenance: obsmodel.Unmeasured}
	l2Size, err := dev.Attribute(driver.DevAttrL2CacheSize)
	switch {
	case err != nil:
		log.Printf("skipping L2 read: %v", err)
	case l2Size < int32(l2Bytes):
		log.Printf("skipping L2 read: %d bytes of cache for %d bytes of input", l2Size, l2Bytes)
	default:
		nL2F4 := l2Bytes / 16
		msL2, err := timeOp(5, runs, func() error {
			pIn, pSink, n, passes := dB, dSink, nL2F4, l2Passes
			params := []unsafe.Pointer{unsafe.Pointer(&pIn), unsafe.Pointer(&pSink), unsafe.Pointer(&n), unsafe.Pointer(&passes)}
			return fnL2.LaunchKernel(driver.Dim3{X: bwBlocks, Y: 1, Z: 1}, driver.Dim3{X: bwThreads, Y: 1, Z: 1}, 0, stream, params)
		})
		if err != nil {
			return fmt.Errorf("l2 read: %w", err)
		}
		l2ReadGBps := float64(l2Bytes*uint64(l2Passes)) / (msL2 * 1e6)
		log.Printf("L2 read (8 MiB x 64): %.2f GB/s (%.3f ms)", l2ReadGBps, msL2)
		l2 = obsmodel.CeilingMeasurement{
			Value:      round2(l2ReadGBps),
			Unit:       "GB/s",
			Method:     fmt.Sprintf("NVRTC l2_read_f4 __ldcg 8 MiB x %d passes median of %d runs", l2Passes, runs),
			Provenance: obsmodel.Measured,
		}
	}

	// 5. Launch latency (200 back-to-back empty launches).
	const nLaunches = 200
	msBatch, err := timeOp(3, runs, func() error {
		for i := 0; i < nLaunches; i++ {
			if err := fnEmpty.LaunchKernel(driver.Dim3{X: 1, Y: 1, Z: 1}, driver.Dim3{X: 1, Y: 1, Z: 1}, 0, stream, nil); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("launch latency: %w", err)
	}
	launchUs := (msBatch * 1000.0) / float64(nLaunches)
	log.Printf("Launch latency (200x empty): %.2f us/launch", launchUs)

	smClk, maxClk, powerW := queryNvidiaSMI(dev)

	rec := obsmodel.DeviceCeilingRecord{
		Version:       obsmodel.DeviceCeilingRecordVersion,
		Host:          host,
		Device:        devName,
		Architecture:  arch,
		SMCount:       int(smCount),
		Driver:        fmt.Sprintf("%d.%d", drvVer/1000, (drvVer%1000)/10),
		Commit:        commit,
		Date:          time.Now().UTC().Format("2006-01-02"),
		Residency:     obsmodel.DeviceResident,
		ClocksSMMHz:   smClk,
		MaxSMClockMHz: maxClk,
		PowerW:        powerW,
		BF16Tensor: obsmodel.CeilingMeasurement{
			Value:      round2(bf16_8192),
			Unit:       "TFLOP/s",
			Method:     fmt.Sprintf("cublasGemmEx 8192x8192x8192 BF16->FP32 CUBLAS_COMPUTE_32F median of %d runs", runs),
			Provenance: obsmodel.Measured,
			Notes:      fmt.Sprintf("4096^3 measured %.2f TFLOP/s (%.3f ms) in same run", bf16_4096, ms4096),
		},
		FP32FMA: obsmodel.CeilingMeasurement{
			Value:      round2(fp32TFLOPS),
			Unit:       "TFLOP/s",
			Method:     fmt.Sprintf("NVRTC fp32_fma_kernel (%dx256 threads, %d iters x 1024 FLOPs) median of %d runs", fmaBlocks, fmaIters, runs),
			Provenance: obsmodel.Measured,
		},
		DRAMRead: obsmodel.CeilingMeasurement{
			Value:      round2(dramReadGBps),
			Unit:       "GB/s",
			Method:     fmt.Sprintf("NVRTC dram_read_f4 __ldcs 512 MiB (%dx256) median of %d runs", bwBlocks, runs),
			Provenance: obsmodel.Measured,
			Notes:      "device-resident cudaMalloc, single launch geometry",
		},
		DRAMWrite: obsmodel.CeilingMeasurement{
			Value:      round2(dramWriteGBps),
			Unit:       "GB/s",
			Method:     fmt.Sprintf("NVRTC dram_write_f4 512 MiB (%dx256) median of %d runs", bwBlocks, runs),
			Provenance: obsmodel.Measured,
		},
		DRAMCopy: obsmodel.CeilingMeasurement{
			Value:      round2(dramCopyGBps),
			Unit:       "GB/s",
			Method:     fmt.Sprintf("NVRTC dram_copy_f4 256 MiB (512 MiB moved) median of %d runs", runs),
			Provenance: obsmodel.Measured,
		},
		DRAMTriad: obsmodel.CeilingMeasurement{
			Value:      round2(dramTriadGBps),
			Unit:       "GB/s",
			Method:     fmt.Sprintf("NVRTC dram_triad_f4 256 MiB x3 (768 MiB moved) median of %d runs", runs),
			Provenance: obsmodel.Measured,
		},
		L2Read: l2,
		LaunchLatency: obsmodel.CeilingMeasurement{
			Value:      round2(launchUs),
			Unit:       "us",
			Method:     fmt.Sprintf("amortized time per launch for 200 consecutive empty_kernel launches on one stream, median of %d runs", runs),
			Provenance: obsmodel.Measured,
		},
	}

	raw, err := rec.Encode()
	if err != nil {
		return err
	}
	if outPath == "" {
		_, err = os.Stdout.Write(raw)
		return err
	}
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return err
	}
	return os.WriteFile(outPath, raw, 0o644)
}

func round2(v float64) float64 {
	return float64(int64(v*100+0.5)) / 100.0
}

// medianElapsed sorts the nonempty set of event timings in place.
func medianElapsed(samples []float64) float64 {
	slices.Sort(samples)
	n := len(samples)
	return (samples[(n-1)/2] + samples[n/2]) / 2
}

// CUDA_VISIBLE_DEVICES can remap the CUDA ordinal. Select the same
// physical device in nvidia-smi by UUID and verify the returned identity.
func queryNvidiaSMI(dev driver.Device) (smClk, maxClk uint32, powerW float64) {
	uuid, err := dev.Uuid()
	if err != nil {
		return 0, 0, 0
	}
	id := smiDeviceID(uuid)
	if id == "" {
		return 0, 0, 0
	}
	out, err := exec.Command("nvidia-smi", "-i", id,
		"--query-gpu=uuid,clocks.sm,clocks.max.sm,power.draw",
		"--format=csv,noheader,nounits").Output()
	if err != nil {
		return 0, 0, 0
	}
	return parseSMISample(id, string(out))
}

func smiDeviceID(uuid driver.Uuid) string {
	u := uuid.Bytes
	if u == [16]byte{} {
		return ""
	}
	return fmt.Sprintf("GPU-%x-%x-%x-%x-%x", u[:4], u[4:6], u[6:8], u[8:10], u[10:])
}

func parseSMISample(id, row string) (smClk, maxClk uint32, powerW float64) {
	row = strings.TrimSpace(row)
	parts := strings.Split(row, ",")
	if id == "" || len(parts) != 4 || strings.ContainsAny(row, "\r\n") || !strings.EqualFold(strings.TrimSpace(parts[0]), id) {
		return 0, 0, 0
	}
	if v, err := strconv.ParseUint(strings.TrimSpace(parts[1]), 10, 32); err == nil {
		smClk = uint32(v)
	}
	if v, err := strconv.ParseUint(strings.TrimSpace(parts[2]), 10, 32); err == nil {
		maxClk = uint32(v)
	}
	if v, err := strconv.ParseFloat(strings.TrimSpace(parts[3]), 64); err == nil && v > 0 && !math.IsInf(v, 0) {
		powerW = v
	}
	return smClk, maxClk, powerW
}

func vcsCommit() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return ""
	}
	for _, s := range info.Settings {
		if s.Key == "vcs.revision" && len(s.Value) >= 7 {
			if len(s.Value) > 12 {
				return s.Value[:12]
			}
			return s.Value
		}
	}
	return ""
}
