//go:build !darwin && !tpu

package main

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudahotswap"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

func runNativeCUDACandidateHotReloadSubtest(t *testing.T) {
	t.Helper()
	if os.Getenv("LLAMA_INFER_NATIVE_TEST") != "1" && os.Getenv("MK_NATIVE_TEST") != "1" {
		t.Log("skipping native CUDA subtest of TestCandidateHotReload (set LLAMA_INFER_NATIVE_TEST=1 or MK_NATIVE_TEST=1 under gpu-lock)")
		return
	}
	if strings.TrimSpace(os.Getenv("GPU_LOCK_HELD")) == "" {
		t.Fatal("native gate enabled but GPU_LOCK_HELD is empty: run under gpu-lock")
	}

	t.Run("NativeCUDAKernelPlanHotReloadAndGraphRecapture", func(t *testing.T) {
		dev, err := cuda.NewDevice(0)
		if err != nil {
			t.Fatalf("cuda.NewDevice(0): %v", err)
		}
		defer func() {
			if cerr := dev.Close(); cerr != nil {
				t.Errorf("dev.Close: %v", cerr)
			}
		}()

		stream, err := dev.NewStream()
		if err != nil {
			t.Fatalf("dev.NewStream: %v", err)
		}
		defer func() {
			if cerr := stream.Close(); cerr != nil {
				t.Errorf("stream.Close: %v", cerr)
			}
		}()

		gm, err := CompileGPUModules(dev)
		if err != nil {
			t.Fatalf("CompileGPUModules: %v", err)
		}
		defer func() {
			if cerr := gm.Close(); cerr != nil {
				t.Errorf("gm.Close: %v", cerr)
			}
		}()

		arena := cudamem.NewArena(dev)
		defer func() {
			if cerr := arena.Free(); cerr != nil {
				t.Errorf("arena.Free: %v", cerr)
			}
		}()

		const vocab = 64
		logitsHost := make([]float32, vocab)
		for i := range logitsHost {
			logitsHost[i] = float32((i*17)%53) * 0.125
		}
		logitsHost[29] = 42.0
		logitsDev := cudamem.AllocIn[float32](arena, "test-logits", vocab)
		tokenOutDev := cudamem.AllocIn[int32](arena, "test-token-out", 1)
		if err := arena.Err(); err != nil {
			t.Fatalf("arena alloc: %v", err)
		}
		if err := logitsDev.CopyFromHost(logitsHost); err != nil {
			t.Fatalf("logitsDev.CopyFromHost: %v", err)
		}

		eng := &ModelEngine{
			dev:     dev,
			stream:  stream,
			modules: gm,
		}
		cfg := Config{
			Name:       "Llama-3.2-1B-CUDA-Native",
			Dim:        64,
			HiddenDim:  128,
			NumLayers:  2,
			NumHeads:   4,
			NumKVHeads: 2,
			HeadDim:    16,
			VocabSize:  vocab,
			MaxSeqLen:  128,
		}
		srv := NewTelemetryServer(eng, cfg)
		ctrl := srv.CandidateController()
		defer func() {
			if cerr := closeCandidatePlatformState(ctrl, eng); cerr != nil {
				t.Errorf("closeCandidatePlatformState: %v", cerr)
			}
		}()

		loader, err := cudahotswap.NewNVRTCLoader(dev)
		if err != nil {
			t.Fatalf("cudahotswap.NewNVRTCLoader: %v", err)
		}
		hsSvc, err := cudahotswap.NewService(loader)
		if err != nil {
			t.Fatalf("cudahotswap.NewService: %v", err)
		}
		defer func() {
			if cerr := hsSvc.Close(context.Background()); cerr != nil {
				t.Errorf("hsSvc.Close: %v", cerr)
			}
		}()
		ctrl.BindHotswapService(hsSvc, "BatchArgmax")

		runGreedyStep := func(ctx context.Context) ([]int32, error) {
			outHost := make([]int32, 8)
			for i := range outHost {
				var tok [1]int32
				err := dev.WithContext(func() error {
					if err := cudalaunch.OwnedKernel(eng.modules.BatchArgmax).On(stream).Grid(1, 1, 1).Block(64, 1, 1).
						Launch(logitsDev, tokenOutDev, int32(vocab), int32(1)); err != nil {
						return err
					}
					if err := tokenOutDev.CopyToHostAsync(tok[:], stream); err != nil {
						return err
					}
					return stream.Synchronize(ctx)
				})
				if err != nil {
					return nil, err
				}
				outHost[i] = tok[0] + int32(i)
			}
			return outHost, nil
		}

		ctx := context.Background()
		baseTokens, err := runGreedyStep(ctx)
		if err != nil {
			t.Fatalf("baseline runGreedyStep: %v", err)
		}
		digestBefore := GreedyTokenDigest(baseTokens)
		weightsDigestBefore := ctrl.Status().WeightsPointerDigest

		// Register initial baseline source with cudahotswap.Service.
		_, err = ctrl.LoadAndRecapture(ctx, CandidateSpec{
			Label:             "baseline-registered",
			KernelSource:      ForwardKernelsCUDA,
			KernelEntry:       "BatchArgmax",
			RecaptureGraphs:   true,
			GraphWidthBuckets: []int{1, 2},
		})
		if err != nil {
			t.Fatalf("register baseline with cudahotswap: %v", err)
		}

		// Hot-swap modified CUDA kernel + step plan + graph recapture and time first measured step.
		candCUDA := ForwardKernelsCUDA + "\n// candidate hot-reload revision\n"
		planCand := &StepPlanCandidate{
			Label:                 "cuda-c1ab-l2-256k-g124",
			MatmulAlgID:           0,
			PrefillChunkSize:      64,
			GraphWidthBuckets:     []int{1, 2, 4},
			SplitKVFactor:         2,
			L2PrefetchWindowBytes: 262144,
		}
		reloadResp, err := ctrl.ReloadAndMeasureFirstStep(ctx, CandidateSpec{
			Label:             planCand.Label,
			KernelSource:      candCUDA,
			KernelEntry:       "BatchArgmax",
			Plan:              planCand,
			RecaptureGraphs:   true,
			GraphWidthBuckets: []int{1, 2, 4},
		}, func(stepCtx context.Context) error {
			_, stepErr := runGreedyStep(stepCtx)
			return stepErr
		})
		if err != nil {
			t.Fatalf("native ReloadAndMeasureFirstStep: %v", err)
		}
		if reloadResp.FirstMeasuredStepMs <= 0 || reloadResp.FirstMeasuredStepMs >= 5000.0 {
			t.Fatalf("native FirstMeasuredStepMs = %.3f ms, want < 5000.0 ms", reloadResp.FirstMeasuredStepMs)
		}
		if reloadResp.WeightsLoadCount != 1 {
			t.Fatalf("native WeightsLoadCount = %d, want 1", reloadResp.WeightsLoadCount)
		}
		if reloadResp.WeightsPointerDigest != weightsDigestBefore {
			t.Fatalf("native WeightsPointerDigest changed: got %s, want %s", reloadResp.WeightsPointerDigest, weightsDigestBefore)
		}

		rbResp, err := ctrl.Rollback(ctx)
		if err != nil {
			t.Fatalf("native Rollback: %v", err)
		}
		if !rbResp.RolledBack || rbResp.RollbackDurationMs >= 1000.0 {
			t.Fatalf("native Rollback RolledBack=%v RollbackDurationMs=%.3f ms", rbResp.RolledBack, rbResp.RollbackDurationMs)
		}

		afterTokens, err := runGreedyStep(ctx)
		if err != nil {
			t.Fatalf("post-rollback runGreedyStep: %v", err)
		}
		digestAfter := GreedyTokenDigest(afterTokens)
		if digestAfter != digestBefore {
			t.Fatalf("native greedy token sha256 mismatch after rollback: got %s, want %s", digestAfter, digestBefore)
		}
		t.Logf("llama-infer native CUDA hot-reload verified: swap=%.3fms recapture=%.3fms first_step=%.3fms rollback=%.3fms digest=%s",
			reloadResp.SwapDurationMs, reloadResp.RecaptureDurationMs, reloadResp.FirstMeasuredStepMs, rbResp.RollbackDurationMs, digestAfter)
	})
}
