//go:build linux

package qwen3

import (
	"encoding/json"
	"os"
	"sort"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

const cceProfileEnv = "CCE_LIMITER_PROFILE"

// TestNativeCCELimiterProfile profiles qwen3_bf16_cce_fwd_lse_dh and
// qwen3_bf16_cce_bwd_dw at the production shape (N=32768, V=128256, D=512)
// using obs/cudaprof/limiter (Collect + Diagnose + CrossCheck +
// InspectKernelOccupancy + PC-sampling stalls).
func TestNativeCCELimiterProfile(t *testing.T) {
	if os.Getenv(cceProfileEnv) != "1" {
		t.Skipf("set %s=1 under gpu-lock to profile CCE kernels on GPU", cceProfileEnv)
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

	getFn := func(name string) driver.Function {
		var f driver.Function
		if err := dev.WithContext(func() error {
			var e error
			f, e = mod.Function(name)
			if e != nil {
				return e
			}
			return f.SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, 98304)
		}); err != nil {
			t.Fatalf("function %s: %v", name, err)
		}
		return f
	}
	fnFwd := getFn("qwen3_bf16_cce_fwd_lse_dh")
	fnBwd := getFn("qwen3_bf16_cce_bwd_dw")

	const (
		N     = 32768
		V     = 128256
		D     = 512
		smem  = 98304
		block = 512
	)
	invN := float32(1.0 / float64(N-1))

	lossOut, err := cuda.Alloc[float64](dev, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer lossOut.Close()
	lseOut, err := cuda.Alloc[float32](dev, N)
	if err != nil {
		t.Fatal(err)
	}
	defer lseOut.Close()
	gh, err := cuda.Alloc[uint16](dev, N*D)
	if err != nil {
		t.Fatal(err)
	}
	defer gh.Close()
	h, err := cuda.Alloc[uint16](dev, N*D)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	W, err := cuda.Alloc[uint16](dev, V*D)
	if err != nil {
		t.Fatal(err)
	}
	defer W.Close()
	gW, err := cuda.Alloc[float32](dev, V*D)
	if err != nil {
		t.Fatal(err)
	}
	defer gW.Close()
	tgt, err := cuda.Alloc[int32](dev, N)
	if err != nil {
		t.Fatal(err)
	}
	defer tgt.Close()
	wMask, err := cuda.Alloc[float32](dev, N)
	if err != nil {
		t.Fatal(err)
	}
	defer wMask.Close()

	// Initialize realistic non-zero BF16 / mask / target inputs.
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

	if err := h.CopyFromHost(hHost); err != nil {
		t.Fatal(err)
	}
	if err := W.CopyFromHost(wHost); err != nil {
		t.Fatal(err)
	}
	if err := tgt.CopyFromHost(tgtHost); err != nil {
		t.Fatal(err)
	}
	if err := wMask.CopyFromHost(maskHost); err != nil {
		t.Fatal(err)
	}
	stream := dev.DefaultStream()
	if err := lossOut.MemsetAsync(0, stream); err != nil {
		t.Fatal(err)
	}
	if err := gW.MemsetAsync(0, stream); err != nil {
		t.Fatal(err)
	}

	resFwd, err := limiter.InspectKernelOccupancy(dev, fnFwd, block, smem)
	if err != nil {
		t.Fatalf("InspectKernelOccupancy fwd: %v", err)
	}
	resBwd, err := limiter.InspectKernelOccupancy(dev, fnBwd, block, smem)
	if err != nil {
		t.Fatalf("InspectKernelOccupancy bwd: %v", err)
	}

	gridFwd := (N + 63) / 64 // 512 CTAs
	gridBwd := (V + 63) / 64 // 2004 CTAs

	ks := []limiter.Kernel{
		{
			Name: "qwen3_bf16_cce_fwd_lse_dh",
			Launch: limiter.Launch{
				Grid:               [3]int{gridFwd, 1, 1},
				Block:              [3]int{block, 1, 1},
				RegistersPerThread: resFwd.RegistersPerThread,
				SharedBytes:        resFwd.StaticSharedBytes + smem,
				SMs:                resFwd.SMs,
			},
			Prepare: func() error {
				return lossOut.MemsetAsync(0, stream)
			},
			Run: func() error {
				return cuda.RawKernel(fnFwd).
					Grid(uint32(gridFwd), 1, 1).
					Block(block, 1, 1).
					SharedMem(smem).
					Launch(lossOut.Ptr(), lseOut.Ptr(), gh.Ptr(), h.Ptr(), W.Ptr(), tgt.Ptr(), wMask.Ptr(), int32(N), int32(V), invN)
			},
		},
		{
			Name: "qwen3_bf16_cce_bwd_dw",
			Launch: limiter.Launch{
				Grid:               [3]int{gridBwd, 1, 1},
				Block:              [3]int{block, 1, 1},
				RegistersPerThread: resBwd.RegistersPerThread,
				SharedBytes:        resBwd.StaticSharedBytes + smem,
				SMs:                resBwd.SMs,
			},
			Prepare: func() error {
				return gW.MemsetAsync(0, stream)
			},
			Run: func() error {
				return cuda.RawKernel(fnBwd).
					Grid(uint32(gridBwd), 1, 1).
					Block(block, 1, 1).
					SharedMem(smem).
					Launch(gW.Ptr(), W.Ptr(), h.Ptr(), lseOut.Ptr(), tgt.Ptr(), wMask.Ptr(), int32(N), int32(V), invN)
			},
		},
	}

	ins, err := limiter.CollectAll(dev, ks, limiter.Options{Timed: 3, Sampled: 2, KeepPCs: false})
	if err != nil {
		t.Fatalf("limiter.CollectAll: %v", err)
	}

	const flopsPerKernel = float64(4) * float64(N) * float64(V) * float64(D) // 2 GEMMs each
	minBytes := []float64{
		float64(N*D*2 + V*D*2 + N*D*2 + N*12), // fwd: H + W + gh + lse/tgt/mask
		float64(V*D*2 + V*D*8 + N*D*2 + N*12), // bwd: W + gW(r+w fp32) + H + lse/tgt/mask
	}
	resList := []limiter.KernelResources{resFwd, resBwd}

	for i, in := range ins {
		v, err := limiter.Diagnose(*in)
		if err != nil {
			t.Fatalf("Diagnose %s: %v", in.Kernel, err)
		}
		cc, err := limiter.CrossCheck(limiter.CrossCheckInput{
			Kernel:     in.Kernel,
			AlgBytes:   minBytes[i],
			AlgFLOPs:   flopsPerKernel,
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

		// Sort stall reasons descending.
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
		t.Logf("  verdict=%s (conf=%.2f) dur=%.3f ms (16x=%.1f ms) achieved=%.2f TF/s (%.1f%% of 88.46 TF/s)",
			v.Limiter, v.Confidence, cc.DurationNs/1e6, 16*cc.DurationNs/1e6, cc.AchievedTFLOPS, 100*cc.AchievedTFLOPS/88.46)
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
			"metrics":    in.Metrics,
		}); err == nil {
			t.Logf("  JSON: %s", string(b))
		}
	}
}
