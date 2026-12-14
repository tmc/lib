//go:build linux

package qwen3

import (
	"encoding/json"
	"math"
	"os"
	"sort"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

const frontierProfileEnv = "FRONTIER_LIMITER_PROFILE"

// TestNativeFrontierLimiterProfile collects obs/cudaprof/limiter hardware
// counters, occupancy, and PC-sampling stalls on the three highest-ROI
// sm_121a training kernels at production shape (N=32768, H=KV=8, hd=64,
// V=128256, D=512):
//   - qwen3_fa2_bf16_hd64_bwd_fused_v2 (block=256, smem=66560)
//   - qwen3_bf16_cce_fwd_lse_dh (CCE V6, block=256, smem=98304)
//   - qwen3_bf16_cce_bwd_dw (CCE V6, block=256, smem=98304)
func TestNativeFrontierLimiterProfile(t *testing.T) {
	if os.Getenv(frontierProfileEnv) != "1" {
		t.Skipf("set %s=1 under gpu-lock to profile frontier kernels on GPU", frontierProfileEnv)
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	devName, _ := dev.Name()
	maj, min, _ := dev.ComputeCapability()
	t.Logf("device=%q sm_%d%d", devName, maj, min)

	src := bf16KernelSource + "\n" + bf16FlashAttnKernelSource + "\n" + bf16CCEKernelSource
	cm, err := nvrtc.Compile(src, nvrtc.WithPhysicalArch(maj, min), nvrtc.WithNoToolkitIncludes(), nvrtc.WithLineInfo())
	if err != nil {
		t.Fatalf("nvrtc compile: %v", err)
	}
	mod, err := cm.Load(dev)
	if err != nil {
		t.Fatalf("load module: %v", err)
	}
	defer dev.WithContext(mod.Close)

	getFn := func(name string, dynSmem int) driver.Function {
		var f driver.Function
		if err := dev.WithContext(func() error {
			var e error
			f, e = mod.Function(name)
			if e != nil {
				return e
			}
			if dynSmem > 0 {
				return f.SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, int32(dynSmem))
			}
			return nil
		}); err != nil {
			t.Fatalf("function %s: %v", name, err)
		}
		return f
	}
	const (
		N       = 32768
		H       = 8
		KV      = 8
		hd      = 64
		V       = 128256
		D       = 512
		block   = 256
		fa2Smem = 66560
		cceSmem = 98304
		doc0Len = 29184 // matches Step-2 mean per-mb sum(d_i^2) ~ 8.51e8
		doc1Len = N - doc0Len
	)
	fnAttnBwd := getFn("qwen3_fa2_bf16_hd64_bwd_fused_v2", fa2Smem)
	fnCCEFwd := getFn("qwen3_bf16_cce_fwd_lse_dh", cceSmem)
	fnCCEBwd := getFn("qwen3_bf16_cce_bwd_dw", cceSmem)

	// Build 128-token tiles for the two documents [0, doc0Len) and [doc0Len, N).
	var tileStart, tileDocEnd []int32
	for _, seg := range [][2]int{{0, doc0Len}, {doc0Len, N}} {
		for p := seg[0]; p < seg[1]; p += 128 {
			tileStart = append(tileStart, int32(p))
			tileDocEnd = append(tileDocEnd, int32(seg[1]))
		}
	}
	numTiles := len(tileStart)

	stream := dev.DefaultStream()

	// Allocate attention backward buffers (~144 MB total).
	dqAccum, err := cuda.Alloc[float32](dev, N*H*hd)
	if err != nil {
		t.Fatal(err)
	}
	defer dqAccum.Close()
	dk, err := cuda.Alloc[uint16](dev, N*KV*hd)
	if err != nil {
		t.Fatal(err)
	}
	defer dk.Close()
	dv, err := cuda.Alloc[uint16](dev, N*KV*hd)
	if err != nil {
		t.Fatal(err)
	}
	defer dv.Close()
	dout, err := cuda.Alloc[uint16](dev, N*H*hd)
	if err != nil {
		t.Fatal(err)
	}
	defer dout.Close()
	qBuf, err := cuda.Alloc[uint16](dev, N*H*hd)
	if err != nil {
		t.Fatal(err)
	}
	defer qBuf.Close()
	kBuf, err := cuda.Alloc[uint16](dev, N*KV*hd)
	if err != nil {
		t.Fatal(err)
	}
	defer kBuf.Close()
	vBuf, err := cuda.Alloc[uint16](dev, N*KV*hd)
	if err != nil {
		t.Fatal(err)
	}
	defer vBuf.Close()
	attnLSE, err := cuda.Alloc[float32](dev, N*H)
	if err != nil {
		t.Fatal(err)
	}
	defer attnLSE.Close()
	attnD, err := cuda.Alloc[float32](dev, N*H)
	if err != nil {
		t.Fatal(err)
	}
	defer attnD.Close()
	dTileStart, err := cuda.Alloc[int32](dev, numTiles)
	if err != nil {
		t.Fatal(err)
	}
	defer dTileStart.Close()
	dTileDocEnd, err := cuda.Alloc[int32](dev, numTiles)
	if err != nil {
		t.Fatal(err)
	}
	defer dTileDocEnd.Close()

	// Allocate CCE buffers (~480 MB total; total test VRAM < 1 GiB << 36 GiB).
	lossOut, err := cuda.Alloc[float64](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer lossOut.Close()
	cceLSE, err := cuda.Alloc[float32](dev, N)
	if err != nil {
		t.Fatal(err)
	}
	defer cceLSE.Close()
	gh, err := cuda.Alloc[uint16](dev, N*D)
	if err != nil {
		t.Fatal(err)
	}
	defer gh.Close()
	hBuf, err := cuda.Alloc[uint16](dev, N*D)
	if err != nil {
		t.Fatal(err)
	}
	defer hBuf.Close()
	wBuf, err := cuda.Alloc[uint16](dev, V*D)
	if err != nil {
		t.Fatal(err)
	}
	defer wBuf.Close()
	gWBuf, err := cuda.Alloc[float32](dev, V*D)
	if err != nil {
		t.Fatal(err)
	}
	defer gWBuf.Close()
	tgtBuf, err := cuda.Alloc[int32](dev, N)
	if err != nil {
		t.Fatal(err)
	}
	defer tgtBuf.Close()
	wMaskBuf, err := cuda.Alloc[float32](dev, N)
	if err != nil {
		t.Fatal(err)
	}
	defer wMaskBuf.Close()

	// Initialize realistic non-zero BF16 inputs.
	hHost := make([]uint16, N*D)
	for i := range hHost {
		hHost[i] = cuda.BF16bits(float32((i%17)-8) * 0.05)
	}
	wHost := make([]uint16, V*D)
	for i := range wHost {
		wHost[i] = cuda.BF16bits(float32((i%13)-6) * 0.02)
	}
	tgtHost := make([]int32, N)
	maskHost := make([]float32, N)
	for i := range N {
		tgtHost[i] = int32((i * 31) % V)
		maskHost[i] = 1.0
	}
	maskHost[N-1] = 0.0
	lseHost := make([]float32, N*H)
	dHost := make([]float32, N*H)
	for i := range lseHost {
		lseHost[i] = 2.0
		dHost[i] = 0.1
	}

	for _, cp := range []func() error{
		func() error { return qBuf.CopyFromHost(hHost) },
		func() error { return kBuf.CopyFromHost(hHost) },
		func() error { return vBuf.CopyFromHost(hHost) },
		func() error { return dout.CopyFromHost(hHost) },
		func() error { return attnLSE.CopyFromHost(lseHost) },
		func() error { return attnD.CopyFromHost(dHost) },
		func() error { return dTileStart.CopyFromHost(tileStart) },
		func() error { return dTileDocEnd.CopyFromHost(tileDocEnd) },
		func() error { return hBuf.CopyFromHost(hHost) },
		func() error { return wBuf.CopyFromHost(wHost) },
		func() error { return tgtBuf.CopyFromHost(tgtHost) },
		func() error { return wMaskBuf.CopyFromHost(maskHost) },
		func() error { return dqAccum.MemsetAsync(0, stream) },
		func() error { return lossOut.MemsetAsync(0, stream) },
		func() error { return gWBuf.MemsetAsync(0, stream) },
	} {
		if err := cp(); err != nil {
			t.Fatal(err)
		}
	}

	resAttn, err := limiter.InspectKernelOccupancy(dev, fnAttnBwd, block, fa2Smem)
	if err != nil {
		t.Fatalf("InspectKernelOccupancy attn_bwd: %v", err)
	}
	resFwd, err := limiter.InspectKernelOccupancy(dev, fnCCEFwd, block, cceSmem)
	if err != nil {
		t.Fatalf("InspectKernelOccupancy cce_fwd: %v", err)
	}
	resBwd, err := limiter.InspectKernelOccupancy(dev, fnCCEBwd, block, cceSmem)
	if err != nil {
		t.Fatalf("InspectKernelOccupancy cce_bwd: %v", err)
	}

	scale := float32(1.0 / math.Sqrt(float64(hd)))
	invN := float32(1.0 / float64(N-1))
	gridFwd := (N + 63) / 64
	gridBwd := (V + 63) / 64

	ks := []limiter.Kernel{
		{
			Name: "qwen3_fa2_bf16_hd64_bwd_fused_v2",
			Launch: limiter.Launch{
				Grid:               [3]int{numTiles, KV, 1},
				Block:              [3]int{block, 1, 1},
				RegistersPerThread: resAttn.RegistersPerThread,
				SharedBytes:        resAttn.StaticSharedBytes + fa2Smem,
				SMs:                resAttn.SMs,
			},
			Prepare: func() error { return dqAccum.MemsetAsync(0, stream) },
			Run: func() error {
				return cuda.RawKernel(fnAttnBwd).
					Grid(uint32(numTiles), KV, 1).
					Block(block, 1, 1).
					SharedMem(fa2Smem).
					Launch(dqAccum.Ptr(), dk.Ptr(), dv.Ptr(), dout.Ptr(), qBuf.Ptr(), kBuf.Ptr(), vBuf.Ptr(),
						attnLSE.Ptr(), attnD.Ptr(), dTileStart.Ptr(), dTileDocEnd.Ptr(),
						int32(numTiles), int32(H), int32(KV), scale)
			},
		},
		{
			Name: "qwen3_bf16_cce_fwd_lse_dh",
			Launch: limiter.Launch{
				Grid:               [3]int{gridFwd, 1, 1},
				Block:              [3]int{block, 1, 1},
				RegistersPerThread: resFwd.RegistersPerThread,
				SharedBytes:        resFwd.StaticSharedBytes + cceSmem,
				SMs:                resFwd.SMs,
			},
			Prepare: func() error { return lossOut.MemsetAsync(0, stream) },
			Run: func() error {
				return cuda.RawKernel(fnCCEFwd).
					Grid(uint32(gridFwd), 1, 1).
					Block(block, 1, 1).
					SharedMem(cceSmem).
					Launch(lossOut.Ptr(), cceLSE.Ptr(), gh.Ptr(), hBuf.Ptr(), wBuf.Ptr(), tgtBuf.Ptr(), wMaskBuf.Ptr(),
						int32(N), int32(V), invN)
			},
		},
		{
			Name: "qwen3_bf16_cce_bwd_dw",
			Launch: limiter.Launch{
				Grid:               [3]int{gridBwd, 1, 1},
				Block:              [3]int{block, 1, 1},
				RegistersPerThread: resBwd.RegistersPerThread,
				SharedBytes:        resBwd.StaticSharedBytes + cceSmem,
				SMs:                resBwd.SMs,
			},
			Prepare: func() error { return gWBuf.MemsetAsync(0, stream) },
			Run: func() error {
				return cuda.RawKernel(fnCCEBwd).
					Grid(uint32(gridBwd), 1, 1).
					Block(block, 1, 1).
					SharedMem(cceSmem).
					Launch(gWBuf.Ptr(), wBuf.Ptr(), hBuf.Ptr(), cceLSE.Ptr(), tgtBuf.Ptr(), wMaskBuf.Ptr(),
						int32(N), int32(V), invN)
			},
		},
	}

	ins, err := limiter.CollectAll(dev, ks, limiter.Options{Timed: 3, Sampled: 2, KeepPCs: false})
	if err != nil {
		t.Fatalf("limiter.CollectAll: %v", err)
	}

	sumD2 := float64(doc0Len)*float64(doc0Len) + float64(doc1Len)*float64(doc1Len)
	flops := []float64{
		5.0 * sumD2 * float64(H) * float64(hd),     // 5 causal GEMMs (1 layer, 1 mb)
		4.0 * float64(N) * float64(V) * float64(D), // 2 GEMMs
		4.0 * float64(N) * float64(V) * float64(D), // 2 GEMMs
	}
	stepMult := []float64{96.0, 16.0, 16.0} // 6 layers * 16 mb for attn_bwd; 16 mb for CCE
	minBytes := []float64{
		float64(N*H*hd*(6*2+4) + N*H*8),
		float64(N*D*2 + V*D*2 + N*D*2 + N*12),
		float64(V*D*2 + V*D*8 + N*D*2 + N*12),
	}
	resList := []limiter.KernelResources{resAttn, resFwd, resBwd}

	for i, in := range ins {
		v, err := limiter.Diagnose(*in)
		if err != nil {
			t.Fatalf("Diagnose %s: %v", in.Kernel, err)
		}
		cc, err := limiter.CrossCheck(limiter.CrossCheckInput{
			Kernel:     in.Kernel,
			AlgBytes:   minBytes[i],
			AlgFLOPs:   flops[i],
			PeakTFLOPS: 88.46,
			Metrics:    in.Metrics,
		})
		if err != nil {
			t.Fatalf("CrossCheck %s: %v", in.Kernel, err)
		}
		occ, err := limiter.AnalyzeOccupancy(limiter.OccupancyInput{
			Kernel:              in.Kernel,
			Launch:              in.Launch,
			LocalSpillBytes:     resList[i].LocalSpillBytes,
			ResidentBlocksPerSM: resList[i].ResidentBlocksPerSM,
			MaxWarpsPerSM:       resList[i].MaxWarpsPerSM,
			WarpSize:            resList[i].WarpSize,
			Metrics:             in.Metrics,
		})
		if err != nil {
			t.Fatalf("AnalyzeOccupancy %s: %v", in.Kernel, err)
		}

		type stallKV struct {
			name string
			cnt  uint64
		}
		var stalls []stallKV
		var totalStalls uint64
		for k, cnt := range in.Stalls {
			stalls = append(stalls, stallKV{k, cnt})
			totalStalls += cnt
		}
		sort.Slice(stalls, func(a, b int) bool { return stalls[a].cnt > stalls[b].cnt })

		t.Logf("=== %s ===", in.Kernel)
		t.Logf("  verdict=%s (conf=%.2f) dur=%.3f ms (step=%.1f ms) achieved=%.2f TF/s (%.1f%% of 88.46 TF/s)",
			v.Limiter, v.Confidence, cc.DurationNs/1e6, stepMult[i]*cc.DurationNs/1e6, cc.AchievedTFLOPS, 100*cc.AchievedTFLOPS/88.46)
		t.Logf("  counters: tensor=%.1f%% (%s) issue=%.1f%% sm_thru=%.1f%% l2_thru=%.1f%% l2_hit=%.1f%%",
			cc.TensorPipePct, cc.TensorMetricName,
			in.Metrics["smsp__issue_active.avg.pct_of_peak_sustained_active"],
			in.Metrics["sm__throughput.avg.pct_of_peak_sustained_elapsed"],
			in.Metrics["lts__t_sectors.avg.pct_of_peak_sustained_elapsed"],
			in.Metrics["lts__t_sector_hit_rate.pct"])
		t.Logf("  bytes (%s, upper=%v): measured=%.2f MB vs min_alg=%.2f MB (ratio=%.2fx) bw=%.2f GB/s flags=%v",
			cc.ByteSource, cc.ByteUpperBound, cc.MeasuredBytes/1e6, cc.AlgBytes/1e6, cc.BytesRatio, cc.MeasuredGBs, cc.Flags)
		t.Logf("  occupancy: ctas=%d sms=%d regs=%d smem=%dB spills=%dB resident=%d waves=%.2f tailEff=%.2f theo=%.1f%% ach=%.1f%% flags=%v",
			occ.CTAs, occ.SMs, occ.RegistersPerThread, occ.SharedBytes, occ.LocalSpillBytes,
			occ.ResidentBlocksPerSM, occ.Waves, occ.TailEfficiency, occ.TheoreticalOccupancyPct, occ.AchievedOccupancyPct, occ.Flags)
		t.Logf("  top PC-sampling stalls (total=%d):", totalStalls)
		for j := 0; j < len(stalls) && j < 10; j++ {
			pct := 0.0
			if totalStalls > 0 {
				pct = 100.0 * float64(stalls[j].cnt) / float64(totalStalls)
			}
			t.Logf("    %-32s %8d (%5.1f%%)", stalls[j].name, stalls[j].cnt, pct)
		}
		if b, err := json.Marshal(map[string]any{
			"kernel":     in.Kernel,
			"verdict":    v,
			"crosscheck": cc,
			"occupancy":  occ,
			"stalls":     in.Stalls,
		}); err == nil {
			t.Logf("  JSON: %s", string(b))
		}
	}
}
