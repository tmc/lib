// SPDX-License-Identifier: Apache-2.0

package calibrate_test

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/nn/quant"
	"github.com/tmc/lib/nvidia/x/nn/quant/calibrate"
)

// bf16GEMVSource is a test-only NVRTC baseline kernel computing
// y[b, n] = sum_k bf16(W[n, k]) * x[b, k] for interleaved ABBA latency
// comparison against quant.EmitNVFP4GEMV on sm_120-family GPUs.
const bf16GEMVSource = `
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;

extern "C" __global__ void __launch_bounds__(32) bf16_gemv_baseline(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y,
    int n, int k, int batch)
{
    int row = blockIdx.x * 32 + threadIdx.x;
    if (row >= n) return;
    const uint16_t* wrow = w_bf16 + row * k;
    for (int b = 0; b < batch; ++b) {
        const float* xrow = x_f32 + b * k;
        float acc = 0.0f;
        for (int c = 0; c < k; ++c) {
            float wv = __uint_as_float(((uint32_t)wrow[c]) << 16);
            acc += wv * xrow[c];
        }
        y[b * n + row] = acc;
    }
}
`

// TestCalibratedNVFP4GEMVNative qualifies a calibrated NVFP4 linear layer on an
// sm_120-family GPU (GB10 sm_121a): compiles quant.EmitNVFP4GEMV, checks exact
// numerical agreement and a halved-scale planted mutant against the host oracle,
// measures BF16 vs NVFP4 VRAM allocations via cuMemGetInfo, and records
// interleaved ABBA CUDA-event latency with explicit MEASURED provenance.
//
// Gated behind FP4CALIB_NATIVE=1 and requires an inherited gpu-lock lease
// (GPU_LOCK_HELD).
func TestCalibratedNVFP4GEMVNative(t *testing.T) {
	if os.Getenv("FP4CALIB_NATIVE") != "1" {
		t.Skip("native qualification pending: FP4CALIB_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("FP4CALIB_NATIVE=1 enabled without inherited gpu-lock (GPU_LOCK_HELD): %v", err)
	}
	_, cudaVer := cudatest.NVCC(t)

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	dev, owner := cudatest.RequireOwned(ctx, t, cudatest.MinCompute(12, 0))
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	if major != 12 {
		t.Fatalf("FP4CALIB_NATIVE=1 enabled on sm_%d%d, want sm_120-family device", major, minor)
	}
	arch := fmt.Sprintf("sm_%d%da", major, minor)
	devName, err := dev.Name()
	if err != nil {
		t.Fatal(err)
	}
	drvVer, err := driver.DriverGetVersion()
	if err != nil {
		t.Fatal(err)
	}

	const (
		n        = 256
		k        = 512
		batch    = 4
		pairs    = 20
		launches = 20
		warmup   = 10
	)
	rng := rand.New(rand.NewPCG(91, 97))
	weights := make([]float32, n*k)
	for i := range weights {
		weights[i] = float32(rng.NormFloat64() * 0.5)
	}
	stats, err := calibrate.NewActStats(k)
	if err != nil {
		t.Fatal(err)
	}
	acts := make([]float32, batch*k)
	for i := range acts {
		acts[i] = float32(rng.NormFloat64())
	}
	for b := range batch {
		acts[b*k+0] *= 50.0
		acts[b*k+17] *= 50.0
	}
	if err := stats.Observe(acts); err != nil {
		t.Fatal(err)
	}

	cl, err := calibrate.CalibrateLinear(weights, n, k, stats, acts, calibrate.Config{
		Method:          calibrate.MethodAWQ,
		Format:          calibrate.FormatNVFP4,
		RequireMMAAlign: true,
		QuantizeActs:    true,
	})
	if err != nil {
		t.Fatal(err)
	}

	// Prepare scaled and NVFP4-quantized activations matching cl.Forward.
	xScaled := make([]float32, batch*k)
	xPacked := make([]byte, batch*k/2)
	xScales := make([]byte, batch*k/quant.NVFP4BlockElements)
	for b := range batch {
		for c := range k {
			v := acts[b*k+c]
			if len(cl.InputScale) == k {
				v /= cl.InputScale[c]
			}
			xScaled[b*k+c] = v
		}
		p, s, err := quant.PackE2M1WithE4M3Scale(xScaled[b*k : (b+1)*k])
		if err != nil {
			t.Fatal(err)
		}
		copy(xPacked[b*k/2:], p)
		copy(xScales[b*k/quant.NVFP4BlockElements:], s)
	}
	wantY, err := cl.ForwardBatch(acts)
	if err != nil {
		t.Fatal(err)
	}

	// Compile calibrated NVFP4 GEMV and BF16 baseline kernels.
	nvfp4Src, err := quant.EmitNVFP4GEMV("calib_nvfp4_gemv", quant.NVFP4GEMVConfig{N: n, K: k, TargetArch: arch})
	if err != nil {
		t.Fatal(err)
	}
	nvfp4Comp, err := nvrtc.Compile(nvfp4Src, nvrtc.WithName("calib_nvfp4_gemv.cu"), nvrtc.WithPhysicalArchTarget(arch), nvrtc.WithNoCache())
	if err != nil {
		t.Fatalf("compile NVFP4 GEMV for %s: %v", arch, err)
	}
	nvfp4Mod, _, err := nvfp4Comp.LoadOwnedOutput(dev, nvrtc.OutputCUBIN)
	if nvfp4Mod != nil {
		owner.Defer(nvfp4Mod.Close)
	}
	if err != nil {
		t.Fatalf("load NVFP4 module: %v", err)
	}
	nvfp4Fn, err := nvfp4Mod.Function("calib_nvfp4_gemv")
	if err != nil {
		t.Fatal(err)
	}

	bf16Comp, err := nvrtc.Compile(bf16GEMVSource, nvrtc.WithName("bf16_gemv.cu"), nvrtc.WithPhysicalArchTarget(arch), nvrtc.WithNoCache())
	if err != nil {
		t.Fatalf("compile BF16 GEMV for %s: %v", arch, err)
	}
	bf16Mod, _, err := bf16Comp.LoadOwnedOutput(dev, nvrtc.OutputCUBIN)
	if bf16Mod != nil {
		owner.Defer(bf16Mod.Close)
	}
	if err != nil {
		t.Fatalf("load BF16 module: %v", err)
	}
	bf16Fn, err := bf16Mod.Function("bf16_gemv_baseline")
	if err != nil {
		t.Fatal(err)
	}

	memFree := func() uint64 {
		var free uint
		if err := dev.WithContext(func() error {
			var err error
			free, _, err = driver.MemGetInfo()
			return err
		}); err != nil {
			t.Fatalf("cuMemGetInfo: %v", err)
		}
		return uint64(free)
	}

	// Measure BF16 weight VRAM allocation vs NVFP4 weight allocation.
	bf16Host := make([]uint16, n*k)
	for i, v := range weights {
		bf16Host[i] = cuda.BF16bits(v)
	}
	freeBeforeBF16 := memFree()
	wBF16Dev, err := cuda.Alloc[uint16](dev, len(bf16Host))
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(wBF16Dev.Close)
	if err := wBF16Dev.CopyFromHost(bf16Host); err != nil {
		t.Fatal(err)
	}
	freeAfterBF16 := memFree()

	freeBeforeNVFP4 := memFree()
	wPDev, err := cuda.Alloc[uint8](dev, len(cl.NVFP4.Packed))
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(wPDev.Close)
	if err := wPDev.CopyFromHost(cl.NVFP4.Packed); err != nil {
		t.Fatal(err)
	}
	wSDev, err := cuda.Alloc[uint8](dev, len(cl.NVFP4.Scales))
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(wSDev.Close)
	if err := wSDev.CopyFromHost(cl.NVFP4.Scales); err != nil {
		t.Fatal(err)
	}
	freeAfterNVFP4 := memFree()

	xF32Dev, err := cuda.Alloc[float32](dev, len(acts))
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(xF32Dev.Close)
	if err := xF32Dev.CopyFromHost(acts); err != nil {
		t.Fatal(err)
	}
	xPDev, err := cuda.Alloc[uint8](dev, len(xPacked))
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(xPDev.Close)
	if err := xPDev.CopyFromHost(xPacked); err != nil {
		t.Fatal(err)
	}
	xSDev, err := cuda.Alloc[uint8](dev, len(xScales))
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(xSDev.Close)
	if err := xSDev.CopyFromHost(xScales); err != nil {
		t.Fatal(err)
	}
	yNVFP4Dev, err := cuda.Alloc[float32](dev, batch*n)
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(yNVFP4Dev.Close)
	yBF16Dev, err := cuda.Alloc[float32](dev, batch*n)
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(yBF16Dev.Close)

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	owner.DeferStream(stream)
	startEv, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(startEv.Close)
	endEv, err := dev.NewEvent()
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(endEv.Close)

	launchNVFP4 := func(scalesBuf cuda.Slice[uint8]) {
		if err := cuda.OwnedKernel(nvfp4Fn).Grid(uint32(n/16), 1, 1).Block(32, 1, 1).On(stream).
			Launch(wPDev, scalesBuf, xPDev, xSDev, cl.NVFP4.TensorScale, yNVFP4Dev, int32(batch)); err != nil {
			t.Fatalf("launch NVFP4 GEMV: %v", err)
		}
	}
	launchBF16 := func() {
		if err := cuda.OwnedKernel(bf16Fn).Grid(uint32((n+31)/32), 1, 1).Block(32, 1, 1).On(stream).
			Launch(wBF16Dev, xF32Dev, yBF16Dev, int32(n), int32(k), int32(batch)); err != nil {
			t.Fatalf("launch BF16 GEMV: %v", err)
		}
	}

	// Parity check against host oracle.
	launchNVFP4(wSDev)
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	gotY := make([]float32, batch*n)
	if err := yNVFP4Dev.CopyToHost(gotY); err != nil {
		t.Fatal(err)
	}
	for i, want := range wantY {
		tol := 1e-3 * math.Max(1, math.Abs(float64(want)))
		if math.Abs(float64(gotY[i])-float64(want)) > tol {
			t.Fatalf("GPU NVFP4 y[%d] = %v, host oracle %v", i, gotY[i], want)
		}
	}

	// Planted GPU mutant: halve weight scales and verify mismatch.
	halved := make([]uint8, len(cl.NVFP4.Scales))
	for i, c := range cl.NVFP4.Scales {
		halved[i] = c
		if c >= 16 {
			halved[i] = c - 8
		}
	}
	wSHalvedDev, err := cuda.Alloc[uint8](dev, len(halved))
	if err != nil {
		t.Fatal(err)
	}
	owner.Defer(wSHalvedDev.Close)
	if err := wSHalvedDev.CopyFromHost(halved); err != nil {
		t.Fatal(err)
	}
	launchNVFP4(wSHalvedDev)
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	mutY := make([]float32, batch*n)
	if err := yNVFP4Dev.CopyToHost(mutY); err != nil {
		t.Fatal(err)
	}
	var maxRel float64
	for i, want := range wantY {
		if want != 0 {
			maxRel = max(maxRel, math.Abs(float64(mutY[i]-want)/float64(want)))
		}
	}
	if maxRel < 0.25 {
		t.Fatalf("halved-scale GPU mutant moved y by at most %.3g relative; check cannot see fault", maxRel)
	}

	// Interleaved ABBA CUDA-event timing: A = BF16 baseline, B = calibrated NVFP4.
	for range warmup {
		launchBF16()
		launchNVFP4(wSDev)
	}
	if err := stream.Synchronize(ctx); err != nil {
		t.Fatal(err)
	}
	sample := func(fn func()) float64 {
		if err := startEv.Record(stream); err != nil {
			t.Fatal(err)
		}
		for range launches {
			fn()
		}
		if err := endEv.Record(stream); err != nil {
			t.Fatal(err)
		}
		if err := endEv.Synchronize(ctx); err != nil {
			t.Fatal(err)
		}
		d, err := endEv.ElapsedSince(startEv)
		if err != nil {
			t.Fatal(err)
		}
		return float64(d.Nanoseconds()) / 1e3 / float64(launches)
	}

	var abBlocks, aaBlocks []timing.Block
	for range pairs {
		abBlocks = append(abBlocks, timing.Block{
			A1: sample(launchBF16),
			B1: sample(func() { launchNVFP4(wSDev) }),
			B2: sample(func() { launchNVFP4(wSDev) }),
			A2: sample(launchBF16),
		})
		aaBlocks = append(aaBlocks, timing.Block{
			A1: sample(launchBF16),
			B1: sample(launchBF16),
			B2: sample(launchBF16),
			A2: sample(launchBF16),
		})
	}
	verdict, err := timing.Judge(abBlocks, aaBlocks, 0.05)
	if err != nil {
		t.Fatalf("timing.Judge: %v", err)
	}

	bench := calibrate.LatencyBench{
		EvidenceLabel:  calibrate.EvidenceMeasured,
		Device:         devName,
		Arch:           arch,
		Driver:         fmt.Sprintf("%d", drvVer),
		CUDAVersion:    cudaVer.String(),
		Workload:       fmt.Sprintf("calibrated_nvfp4_gemv_%dx%d_batch%d", n, k, batch),
		BaseMedianUS:   verdict.MedianA,
		QuantMedianUS:  verdict.MedianB,
		Speedup:        verdict.MedianA / verdict.MedianB,
		BaseVRAMBytes:  uint64(len(bf16Host) * 2),
		QuantVRAMBytes: uint64(len(cl.NVFP4.Packed) + len(cl.NVFP4.Scales)),
		Note:           fmt.Sprintf("cuMemGetInfo deltas: bf16=%dB nvfp4=%dB; ABBA verdict=%v %s", freeBeforeBF16-freeAfterBF16, freeBeforeNVFP4-freeAfterNVFP4, verdict.Outcome, verdict.Reason),
	}
	if err := calibrate.HardwareLatencyStatus(bench); err != nil {
		t.Fatalf("HardwareLatencyStatus(measured): %v", err)
	}
	bJSON, err := json.Marshal(bench)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("native-qualified on %s %s, driver %d, CUDA %s; workload %s; BF16=%.3fus NVFP4=%.3fus speedup=%.2fx; %s",
		devName, arch, drvVer, cudaVer, bench.Workload, bench.BaseMedianUS, bench.QuantMedianUS, bench.Speedup, string(bJSON))
}
