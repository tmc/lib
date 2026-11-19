//go:build !darwin && !tpu

package main

import (
	"context"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
)

const ppLayerRangeNativeEnv = "CUDA_PP_LAYER_RANGE_NATIVE"

func TestServePPLayerRangeGateClosed(t *testing.T) {
	if os.Getenv(ppLayerRangeNativeEnv) == "1" {
		t.Skip("closed-gate control skipped while native gate is open")
	}
	if os.Getenv(ppLayerRangeNativeEnv) != "" {
		t.Fatalf("%s=%q, want unset or 1", ppLayerRangeNativeEnv, os.Getenv(ppLayerRangeNativeEnv))
	}
}

func requirePPLayerRangeNative(t *testing.T) *cuda.Device {
	t.Helper()
	if os.Getenv(ppLayerRangeNativeEnv) != "1" {
		t.Skipf("native qualification pending: %s=1 required", ppLayerRangeNativeEnv)
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("native gate enabled but cuda.NewDevice(0) failed: %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })

	name, _ := dev.Name()
	maj, min, _ := dev.ComputeCapability()
	drvVer, _ := driver.DriverGetVersion()
	nvccInfo := "nvcc unavailable"
	if nvccPath, err := exec.LookPath("nvcc"); err == nil {
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()
		if out, err := exec.CommandContext(ctx, nvccPath, "--version").CombinedOutput(); err == nil {
			lines := strings.Split(strings.TrimSpace(string(out)), "\n")
			nvccInfo = fmt.Sprintf("%s (%s)", nvccPath, strings.TrimSpace(lines[len(lines)-1]))
		}
	}
	t.Logf("provenance: gpu=%q sm_%d%d driver=%d.%d nvcc=%s", name, maj, min, drvVer/1000, (drvVer%1000)/10, nvccInfo)
	return dev
}

func resolvePPModelPaths(t *testing.T) []struct {
	name string
	dir  string
} {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	model1 := os.Getenv("LLAMA_PP_MODEL1")
	if model1 == "" {
		model1 = filepath.Join(home, "models", "Llama-3.2-1B-Instruct")
	}
	model2 := os.Getenv("LLAMA_PP_MODEL2")
	if model2 == "" {
		matches, _ := filepath.Glob(filepath.Join(home, ".cache", "huggingface", "hub", "models--TinyLlama--TinyLlama-1.1B-Chat-v1.0", "snapshots", "*"))
		if len(matches) > 0 {
			model2 = matches[0]
		}
	}
	models := []struct {
		name string
		dir  string
	}{
		{"Llama-3.2-1B-Instruct", model1},
		{"TinyLlama-1.1B-Chat-v1.0", model2},
	}
	for _, m := range models {
		if m.dir == "" {
			t.Fatalf("native gate enabled but model %s path not found (set LLAMA_PP_MODEL1 / LLAMA_PP_MODEL2)", m.name)
		}
		if _, err := os.Stat(filepath.Join(m.dir, "config.json")); err != nil {
			t.Fatalf("native gate enabled but model %s config missing at %s: %v", m.name, m.dir, err)
		}
	}
	return models
}

func compareLogitsBitExact(want, got []float32) (bitDiffs int, maxAbsDiff float32, firstIdx int) {
	firstIdx = -1
	n := min(len(want), len(got))
	for i := range n {
		if math.Float32bits(want[i]) != math.Float32bits(got[i]) {
			if firstIdx < 0 {
				firstIdx = i
			}
			bitDiffs++
			d := float32(math.Abs(float64(want[i]) - float64(got[i])))
			if math.IsNaN(float64(d)) || d > maxAbsDiff {
				maxAbsDiff = d
			}
		}
	}
	if len(want) != len(got) {
		bitDiffs += int(math.Abs(float64(len(want) - len(got))))
	}
	return bitDiffs, maxAbsDiff, firstIdx
}

func ppTestSnapshot(t *testing.T, slots int) *servesettings.Snapshot {
	t.Helper()
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
		"serve.weight_dtype":      "bf16",
		"serve.cublaslt_autotune": false,
		"serve.megakernel":        false,
		"serve.eager":             false,
		"serve.max_active":        slots,
	}})
	if err != nil {
		t.Fatalf("servesettings: %v", err)
	}
	return m.Snapshot()
}

func TestServePPLayerRangeNative(t *testing.T) {
	dev := requirePPLayerRangeNative(t)
	models := resolvePPModelPaths(t)

	const (
		slots     = 2
		maxSeqLen = 256
	)
	snap := ppTestSnapshot(t, slots)
	ctx := context.Background()

	for _, mdl := range models {
		t.Run(mdl.name, func(t *testing.T) {
			retained, cfgPtr, err := LoadRetainedModel(mdl.dir)
			if err != nil {
				t.Fatalf("LoadRetainedModel(%s): %v", mdl.dir, err)
			}
			cfg := *cfgPtr
			cfg.MaxSeqLen = maxSeqLen
			L := cfg.NumHiddenLayers

			w, err := UploadRetainedModelToGPUAs(dev, new(cuda.Tracker), retained, &cfg, WeightBF16)
			if err != nil {
				t.Fatalf("UploadRetainedModelToGPUAs(%s): %v", mdl.name, err)
			}
			defer w.Free()

			// Build deterministic prompt rows within vocab bounds.
			promptTokens := []int32{1, 42, 128, 256, 512, 1024, 2048, 4096}
			prefillRows := make([]serveRow, len(promptTokens))
			for i, tok := range promptTokens {
				prefillRows[i] = serveRow{token: tok % int32(cfg.VocabSize), slot: 0, pos: i}
			}
			prefillOut := []int{len(prefillRows) - 1}

			var fullTracker cuda.Tracker
			full, err := newServeStepWithSettings(dev, &fullTracker, w, cfg, slots, snap)
			if err != nil {
				t.Fatalf("newServeStep(full): %v", err)
			}
			defer full.close()

			fullPrefillTok, err := full.run(ctx, prefillRows, prefillOut)
			if err != nil {
				t.Fatalf("full prefill: %v", err)
			}
			fullPrefillLogits, err := full.readLogits(1)
			if err != nil {
				t.Fatalf("full prefill readLogits: %v", err)
			}

			decodeRows := []serveRow{{token: fullPrefillTok[0], slot: 0, pos: len(prefillRows)}}
			fullDecodeTok, err := full.run(ctx, decodeRows, []int{0})
			if err != nil {
				t.Fatalf("full decode: %v", err)
			}
			fullDecodeLogits, err := full.readLogits(1)
			if err != nil {
				t.Fatalf("full decode readLogits: %v", err)
			}
			fullAllocBytes, _ := fullTracker.Snapshot()
			t.Logf("model=%s L=%d hidden=%d vocab=%d tiled=%v full_kv_elems=%d full_step_alloc=%dB prefill_tok=%d decode_tok=%d",
				mdl.name, L, cfg.HiddenSize, cfg.VocabSize, full.tiled, full.kvLayout.Elements(), fullAllocBytes, fullPrefillTok[0], fullDecodeTok[0])

			runSplit := func(t *testing.T, s0, s1 *serveStep) ([]float32, int32, []float32, int32) {
				t.Helper()
				if _, err := s0.run(ctx, prefillRows, nil); err != nil {
					t.Fatalf("stage0 %s prefill: %v", s0.layerRange, err)
				}
				if err := s1.copyHiddenFrom(s0, len(prefillRows)); err != nil {
					t.Fatalf("copyHiddenFrom prefill: %v", err)
				}
				pTok, err := s1.run(ctx, prefillRows, prefillOut)
				if err != nil {
					t.Fatalf("stage1 %s prefill: %v", s1.layerRange, err)
				}
				pLogits, err := s1.readLogits(1)
				if err != nil {
					t.Fatalf("stage1 prefill readLogits: %v", err)
				}

				if _, err := s0.run(ctx, decodeRows, nil); err != nil {
					t.Fatalf("stage0 %s decode: %v", s0.layerRange, err)
				}
				if err := s1.copyHiddenFrom(s0, len(decodeRows)); err != nil {
					t.Fatalf("copyHiddenFrom decode: %v", err)
				}
				dTok, err := s1.run(ctx, decodeRows, []int{0})
				if err != nil {
					t.Fatalf("stage1 %s decode: %v", s1.layerRange, err)
				}
				dLogits, err := s1.readLogits(1)
				if err != nil {
					t.Fatalf("stage1 decode readLogits: %v", err)
				}
				return pLogits, pTok[0], dLogits, dTok[0]
			}

			for _, k := range serveStageSplitPoints(L) {
				t.Run(fmt.Sprintf("split_k=%d", k), func(t *testing.T) {
					var tr0, tr1 cuda.Tracker
					s0, err := newServeStepLayerRange(dev, &tr0, w, cfg, slots, snap, 0, k)
					if err != nil {
						t.Fatalf("stage0 [0,%d): %v", k, err)
					}
					defer s0.close()
					s1, err := newServeStepLayerRange(dev, &tr1, w, cfg, slots, snap, k, L)
					if err != nil {
						t.Fatalf("stage1 [%d,%d): %v", k, L, err)
					}
					defer s1.close()

					// Verify per-stage KV and weight ownership invariants.
					if s0.kvLayout.Layers != k || s1.kvLayout.Layers != L-k {
						t.Fatalf("kvLayout.Layers = (%d, %d), want (%d, %d)", s0.kvLayout.Layers, s1.kvLayout.Layers, k, L-k)
					}
					if s0.kCache.Len()+s1.kCache.Len() != full.kCache.Len() || s0.vCache.Len()+s1.vCache.Len() != full.vCache.Len() {
						t.Fatalf("KV cache sum (%d+%d) != full (%d)", s0.kCache.Len(), s1.kCache.Len(), full.kCache.Len())
					}
					if len(s0.layers) != k || len(s1.layers) != L-k {
						t.Fatalf("len(layers) = (%d, %d), want (%d, %d)", len(s0.layers), len(s1.layers), k, L-k)
					}
					if s0.embed == 0 || s0.norm != 0 || s0.lmHead != 0 || s0.logits.Len() != 0 || len(s0.headP) != 0 {
						t.Fatalf("stage0 boundary pointers invalid: embed=%x norm=%x lmHead=%x logitsLen=%d headP=%d",
							s0.embed, s0.norm, s0.lmHead, s0.logits.Len(), len(s0.headP))
					}
					if s1.embed != 0 || s1.norm == 0 || s1.lmHead == 0 || s1.logits.Len() == 0 || len(s1.headP) == 0 {
						t.Fatalf("stage1 boundary pointers invalid: embed=%x norm=%x lmHead=%x logitsLen=%d headP=%d",
							s1.embed, s1.norm, s1.lmHead, s1.logits.Len(), len(s1.headP))
					}

					pLogits, pTok, dLogits, dTok := runSplit(t, s0, s1)
					if diffs, maxD, idx := compareLogitsBitExact(fullPrefillLogits, pLogits); diffs != 0 {
						t.Fatalf("k=%d prefill logits not bit-identical: %d/%d diffs (maxAbsDiff=%g, firstIdx=%d want=%g got=%g)",
							k, diffs, len(fullPrefillLogits), maxD, idx, fullPrefillLogits[idx], pLogits[idx])
					}
					if pTok != fullPrefillTok[0] {
						t.Fatalf("k=%d prefill argmax = %d, want %d", k, pTok, fullPrefillTok[0])
					}
					if diffs, maxD, idx := compareLogitsBitExact(fullDecodeLogits, dLogits); diffs != 0 {
						t.Fatalf("k=%d decode logits not bit-identical: %d/%d diffs (maxAbsDiff=%g, firstIdx=%d want=%g got=%g)",
							k, diffs, len(fullDecodeLogits), maxD, idx, fullDecodeLogits[idx], dLogits[idx])
					}
					if dTok != fullDecodeTok[0] {
						t.Fatalf("k=%d decode argmax = %d, want %d", k, dTok, fullDecodeTok[0])
					}
					b0, _ := tr0.Snapshot()
					b1, _ := tr1.Snapshot()
					t.Logf("PASS model=%s k=%d: prefill=0/%d bit diffs (tok=%d), decode=0/%d bit diffs (tok=%d), kv_layers=(%d,%d), alloc=(%dB,%dB)",
						mdl.name, k, len(fullPrefillLogits), pTok, len(fullDecodeLogits), dTok, s0.kvLayout.Layers, s1.kvLayout.Layers, b0, b1)
				})
			}

			// Verify pre-sliced weights (stage receives ONLY its own [lo,hi) weight slice,
			// with zeroed EmbedTokens on stage 1 and zeroed Norm/LMHead on stage 0).
			kMid := L / 2
			t.Run(fmt.Sprintf("presliced_weights_k=%d", kMid), func(t *testing.T) {
				w0 := &GPUModelWeights{
					dtype:       w.dtype,
					EmbedTokens: w.EmbedTokens,
					Layers:      w.Layers[:kMid],
				}
				w1 := &GPUModelWeights{
					dtype:  w.dtype,
					Norm:   w.Norm,
					LMHead: w.LMHead,
					Layers: w.Layers[kMid:],
				}
				s0, err := newServeStepLayerRange(dev, nil, w0, cfg, slots, snap, 0, kMid)
				if err != nil {
					t.Fatalf("presliced stage0: %v", err)
				}
				defer s0.close()
				s1, err := newServeStepLayerRange(dev, nil, w1, cfg, slots, snap, kMid, L)
				if err != nil {
					t.Fatalf("presliced stage1: %v", err)
				}
				defer s1.close()
				pLogits, pTok, dLogits, dTok := runSplit(t, s0, s1)
				if diffs, maxD, _ := compareLogitsBitExact(fullPrefillLogits, pLogits); diffs != 0 || pTok != fullPrefillTok[0] {
					t.Fatalf("presliced prefill mismatch: diffs=%d maxAbsDiff=%g tok=%d want=%d", diffs, maxD, pTok, fullPrefillTok[0])
				}
				if diffs, maxD, _ := compareLogitsBitExact(fullDecodeLogits, dLogits); diffs != 0 || dTok != fullDecodeTok[0] {
					t.Fatalf("presliced decode mismatch: diffs=%d maxAbsDiff=%g tok=%d want=%d", diffs, maxD, dTok, fullDecodeTok[0])
				}
				t.Logf("PASS model=%s presliced k=%d: 0 bit diffs on prefill & decode with stage-local weight slices only", mdl.name, kMid)
			})

			// Planted mutant (a1): off-by-one duplicate boundary [0, k) + [k-1, L).
			t.Run("mutant_off_by_one_duplicate", func(t *testing.T) {
				s0, err := newServeStepLayerRange(dev, nil, w, cfg, slots, snap, 0, kMid)
				if err != nil {
					t.Fatalf("mutant stage0: %v", err)
				}
				defer s0.close()
				s1, err := newServeStepLayerRange(dev, nil, w, cfg, slots, snap, kMid-1, L)
				if err != nil {
					t.Fatalf("mutant stage1: %v", err)
				}
				defer s1.close()
				pLogits, _, _, _ := runSplit(t, s0, s1)
				diffs, maxD, _ := compareLogitsBitExact(fullPrefillLogits, pLogits)
				if diffs == 0 {
					t.Fatalf("MUTANT SURVIVED: off-by-one duplicate [0,%d)+[%d,%d) matched full logits!", kMid, kMid-1, L)
				}
				t.Logf("MUTANT KILLED (off-by-one duplicate [0,%d)+[%d,%d)): %d/%d bit diffs, maxAbsDiff=%g",
					kMid, kMid-1, L, diffs, len(fullPrefillLogits), maxD)
			})

			// Planted mutant (a2): off-by-one skipped boundary [0, k) + [k+1, L).
			t.Run("mutant_off_by_one_skip", func(t *testing.T) {
				s0, err := newServeStepLayerRange(dev, nil, w, cfg, slots, snap, 0, kMid)
				if err != nil {
					t.Fatalf("mutant stage0: %v", err)
				}
				defer s0.close()
				s1, err := newServeStepLayerRange(dev, nil, w, cfg, slots, snap, kMid+1, L)
				if err != nil {
					t.Fatalf("mutant stage1: %v", err)
				}
				defer s1.close()
				pLogits, _, _, _ := runSplit(t, s0, s1)
				diffs, maxD, _ := compareLogitsBitExact(fullPrefillLogits, pLogits)
				if diffs == 0 {
					t.Fatalf("MUTANT SURVIVED: off-by-one skip [0,%d)+[%d,%d) matched full logits!", kMid, kMid+1, L)
				}
				t.Logf("MUTANT KILLED (off-by-one skip [0,%d)+[%d,%d)): %d/%d bit diffs, maxAbsDiff=%g",
					kMid, kMid+1, L, diffs, len(fullPrefillLogits), maxD)
			})

			// Planted mutant (b): skipped final norm on stage 1 [k, L).
			t.Run("mutant_skip_final_norm", func(t *testing.T) {
				s0, err := newServeStepLayerRange(dev, nil, w, cfg, slots, snap, 0, kMid)
				if err != nil {
					t.Fatalf("mutant stage0: %v", err)
				}
				defer s0.close()
				s1, err := newServeStepLayerRange(dev, nil, w, cfg, slots, snap, kMid, L, serveWithSkipFinalNormMutant())
				if err != nil {
					t.Fatalf("mutant stage1: %v", err)
				}
				defer s1.close()
				pLogits, _, _, _ := runSplit(t, s0, s1)
				diffs, maxD, _ := compareLogitsBitExact(fullPrefillLogits, pLogits)
				if diffs == 0 {
					t.Fatalf("MUTANT SURVIVED: skipped final norm on [%d,%d) matched full logits!", kMid, L)
				}
				t.Logf("MUTANT KILLED (skip final norm [%d,%d)): %d/%d bit diffs, maxAbsDiff=%g",
					kMid, L, diffs, len(fullPrefillLogits), maxD)
			})
		})
	}
}
