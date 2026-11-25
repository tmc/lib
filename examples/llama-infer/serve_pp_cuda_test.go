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

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

const (
	ppLayerRangeNativeEnv = "CUDA_PP_LAYER_RANGE_NATIVE"
	ppHandoffNativeEnv    = "CUDA_PP_HANDOFF_NATIVE"
)

func TestServePPLayerRangeGateClosed(t *testing.T) {
	if os.Getenv(ppLayerRangeNativeEnv) == "1" {
		t.Skip("closed-gate control skipped while native gate is open")
	}
	if os.Getenv(ppLayerRangeNativeEnv) != "" {
		t.Fatalf("%s=%q, want unset or 1", ppLayerRangeNativeEnv, os.Getenv(ppLayerRangeNativeEnv))
	}
}

func TestServePPHandoffGateClosed(t *testing.T) {
	if os.Getenv(ppHandoffNativeEnv) == "1" {
		t.Skip("closed-gate control skipped while native gate is open")
	}
	if os.Getenv(ppHandoffNativeEnv) != "" {
		t.Fatalf("%s=%q, want unset or 1", ppHandoffNativeEnv, os.Getenv(ppHandoffNativeEnv))
	}
}

func requirePPNativeEnv(t *testing.T, envVar string) *cuda.Device {
	t.Helper()
	if os.Getenv(envVar) != "1" {
		t.Skipf("native qualification pending: %s=1 required", envVar)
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

func requirePPLayerRangeNative(t *testing.T) *cuda.Device {
	t.Helper()
	return requirePPNativeEnv(t, ppLayerRangeNativeEnv)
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

// ppTestUnsplitDevice adapts a single unsplit *serveStep to stepDevice so the
// unsplit baseline and servePPStep run through the exact same serveLoop and
// continuousbatch scheduler.
type ppTestUnsplitDevice struct {
	step     *serveStep
	snapshot *servesettings.Snapshot
}

var _ stepDevice = (*ppTestUnsplitDevice)(nil)

func (d *ppTestUnsplitDevice) begin(context.Context, int) *servesettings.Snapshot { return d.snapshot }
func (d *ppTestUnsplitDevice) label(stepLabel)                                    {}
func (d *ppTestUnsplitDevice) promptRows(limit int) int                           { return limit }
func (d *ppTestUnsplitDevice) prefixCache() bool                                  { return false }
func (d *ppTestUnsplitDevice) preparePromptLocked(*servePrompt, bool)             {}
func (d *ppTestUnsplitDevice) queuePrefixStores(*servePrompt, bool)               {}
func (d *ppTestUnsplitDevice) endPrompt(*servePrompt)                             {}
func (d *ppTestUnsplitDevice) timed() bool                                        { return false }
func (d *ppTestUnsplitDevice) exec() (*serveStepExecStats, serveGraphWarmStats) {
	return nil, serveGraphWarmStats{}
}
func (d *ppTestUnsplitDevice) noteHost(int, time.Duration, time.Duration, time.Duration) {}
func (d *ppTestUnsplitDevice) logStep(*serveStepRecord)                                  {}
func (d *ppTestUnsplitDevice) speculate(context.Context, []*continuousbatch.State, []continuousbatch.Result, []int, time.Time, time.Duration) bool {
	return false
}
func (d *ppTestUnsplitDevice) run(ctx context.Context, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams, plan *serveStepTrace) ([]int32, error) {
	if sample != nil {
		return d.step.runSampled(ctx, rows, outputs, sample, plan)
	}
	return d.step.run(ctx, rows, outputs)
}

func runServeLoopGreedy(t *testing.T, dev stepDevice, slots, maxSeqLen int, prompts [][]int32, decodeTokens int) [][]int32 {
	t.Helper()
	var loop serveLoop
	loop.initLoop(dev, slots)
	loop.maxSeqLen = maxSeqLen
	loop.eos = func(int32) bool { return false }
	loop.promptTokens = func(st *continuousbatch.State) ([]int32, error) {
		return st.PromptTokenIDs, nil
	}
	sched, err := continuousbatch.New(&loop, continuousbatch.Config{
		MaxActive:   slots,
		MaxQueue:    len(prompts) + slots,
		TokenBuffer: decodeTokens + 1,
	})
	if err != nil {
		t.Fatalf("continuousbatch.New: %v", err)
	}
	defer sched.Close()

	out := make([][]int32, len(prompts))
	for i, p := range prompts {
		resp, err := sched.Submit(context.Background(), continuousbatch.Request{
			ID:             fmt.Sprintf("p%d", i),
			PromptTokenIDs: p,
			MaxTokens:      decodeTokens,
			MinTokens:      decodeTokens,
		})
		if err != nil {
			t.Fatalf("Submit prompt %d: %v", i, err)
		}
		ids := make([]int32, 0, decodeTokens)
		for tok := range resp.Tokens {
			ids = append(ids, tok.ID)
		}
		if err := <-resp.Done; err != nil {
			t.Fatalf("prompt %d stream err: %v", i, err)
		}
		if len(ids) != decodeTokens {
			t.Fatalf("prompt %d generated %d tokens, want %d", i, len(ids), decodeTokens)
		}
		out[i] = ids
	}
	return out
}

func TestServePPHandoffNative(t *testing.T) {
	dev := requirePPNativeEnv(t, ppHandoffNativeEnv)
	ref := readServeReference(t)
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	modelDir := os.Getenv("LLAMA_PP_MODEL1")
	if modelDir == "" {
		modelDir = filepath.Join(home, "models", "Llama-3.2-1B-Instruct")
	}
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Fatalf("native gate enabled but model missing at %s: %v", modelDir, err)
	}

	const (
		slots        = 2
		maxSeqLen    = 2048
		decodeTokens = 256
	)
	retained, cfgPtr, err := LoadRetainedModel(modelDir)
	if err != nil {
		t.Fatalf("LoadRetainedModel(%s): %v", modelDir, err)
	}
	cfg := *cfgPtr
	cfg.MaxSeqLen = maxSeqLen

	w, err := UploadRetainedModelToGPUAs(dev, new(cuda.Tracker), retained, &cfg, WeightBF16)
	if err != nil {
		t.Fatalf("UploadRetainedModelToGPUAs: %v", err)
	}
	defer w.Free()

	snap := ppTestSnapshot(t, slots)

	// 1. Build unsplit step and 2-stage servePPStep on distinct streams on GB10.
	unsplit, err := newServeStepWithSettings(dev, nil, w, cfg, slots, snap)
	if err != nil {
		t.Fatalf("newServeStep(unsplit): %v", err)
	}
	defer unsplit.close()

	pp, err := newServePPStep(dev, nil, w, cfg, slots, snap, 2)
	if err != nil {
		t.Fatalf("newServePPStep(2): %v", err)
	}
	defer pp.close()

	if len(pp.stages) != 2 || len(pp.handoffs) != 1 {
		t.Fatalf("got %d stages and %d handoffs, want 2 and 1", len(pp.stages), len(pp.handoffs))
	}
	if pp.handoffs[0].mode != ppHandoffSameDeviceD2D {
		t.Fatalf("single-GPU handoff mode = %v, want %v", pp.handoffs[0].mode, ppHandoffSameDeviceD2D)
	}
	if pp.stages[0].stream.Raw() == pp.stages[1].stream.Raw() {
		t.Fatal("stage 0 and stage 1 share the same CUDA stream; want distinct streams")
	}

	// 2. Gate: greedy decode of 256 tokens through servePPStep via serveLoop
	// matches the unsplit server token for token on the existing serve prompts.
	t.Run("greedy_256_tokens_parity", func(t *testing.T) {
		prompts := make([][]int32, 0, 2)
		for i := 0; i < min(2, len(ref.Prompts)); i++ {
			prompts = append(prompts, ref.Prompts[i].IDs)
		}
		want := runServeLoopGreedy(t, &ppTestUnsplitDevice{step: unsplit, snapshot: snap}, slots, maxSeqLen, prompts, decodeTokens)
		got := runServeLoopGreedy(t, pp, slots, maxSeqLen, prompts, decodeTokens)

		for i := range prompts {
			matched := commonPrefix(want[i], got[i])
			if matched != decodeTokens {
				t.Fatalf("prompt %d: matched %d/%d tokens (first mismatch at pos %d: want %d got %d)",
					i, matched, decodeTokens, matched, want[i][matched], got[i][matched])
			}
			t.Logf("PASS prompt %d (%d prompt toks): %d/%d greedy decode tokens identical to unsplit server (handoff=%s, distinct streams=%x/%x)",
				i, len(prompts[i]), matched, decodeTokens, pp.handoffs[0].mode, pp.stages[0].stream.Raw(), pp.stages[1].stream.Raw())
		}
	})

	// 3. Planted mutant: hand-off missing event wait, driven deterministically
	// by a 50ms globaltimer spin delay injected on stage 0's stream.
	t.Run("mutant_missing_event_wait_delay_injected", func(t *testing.T) {
		const spinDelay = 50 * time.Millisecond
		if err := pp.setStageDelay(0, spinDelay); err != nil {
			t.Fatalf("setStageDelay: %v", err)
		}
		defer func() {
			pp.setSkipWaitMutant(false)
			_ = pp.syncAll()
			_ = pp.setStageDelay(0, 0)
		}()

		prompt := ref.Prompts[0].IDs
		rows := make([]serveRow, len(prompt))
		for i, tok := range prompt {
			rows[i] = serveRow{token: tok, slot: 1, pos: i}
		}
		outs := []int{len(rows) - 1}
		ctx := context.Background()

		// Unsplit reference logits for slot 1.
		wantTok, err := unsplit.run(ctx, rows, outs)
		if err != nil {
			t.Fatalf("unsplit ref run: %v", err)
		}
		wantLogits, err := unsplit.readLogits(1)
		if err != nil {
			t.Fatalf("unsplit ref readLogits: %v", err)
		}

		// Warm graph capture before timing the delay-injected control & mutant.
		if err := pp.setStageDelay(0, 0); err != nil {
			t.Fatalf("disable delay for warmup: %v", err)
		}
		if _, err := pp.run(ctx, rows, outs, nil, nil); err != nil {
			t.Fatalf("pp warmup: %v", err)
		}
		if err := pp.setStageDelay(0, spinDelay); err != nil {
			t.Fatalf("enable delay: %v", err)
		}

		zeroStage0X := func() {
			t.Helper()
			if err := dev.WithContext(func() error {
				if err := pp.stages[0].x.MemsetAsync(0, pp.stages[0].stream); err != nil {
					return err
				}
				return pp.stages[0].stream.Synchronize(ctx)
			}); err != nil {
				t.Fatalf("zero stage0.x: %v", err)
			}
		}

		// Control: event wait enabled with 50ms delay on stage 0 -> must wait
		// and produce bit-identical logits.
		pp.setSkipWaitMutant(false)
		zeroStage0X()
		t0 := time.Now()
		ctrlTok, err := pp.run(ctx, rows, outs, nil, nil)
		ctrlDur := time.Since(t0)
		if err != nil {
			t.Fatalf("delay control run: %v", err)
		}
		ctrlLogits, err := pp.stages[1].readLogits(1)
		if err != nil {
			t.Fatalf("delay control readLogits: %v", err)
		}
		if diffs, maxD, idx := compareLogitsBitExact(wantLogits, ctrlLogits); diffs != 0 || ctrlTok[0] != wantTok[0] {
			t.Fatalf("delay control failed: diffs=%d maxAbsDiff=%g firstIdx=%d tok=%d want=%d",
				diffs, maxD, idx, ctrlTok[0], wantTok[0])
		}
		if ctrlDur < 45*time.Millisecond {
			t.Fatalf("delay control finished in %v (<45ms); delay injector did not hold stage 1", ctrlDur)
		}
		t.Logf("CONTROL PASS (event wait ON, 50ms stage-0 delay): 0/%d bit diffs, tok=%d, wall=%v",
			len(wantLogits), ctrlTok[0], ctrlDur.Round(time.Millisecond))

		// Mutant: omit WaitEvent on stage 1 with 50ms delay on stage 0 ->
		// stage 1 copies zeroed stage0.x before stage 0 finishes spinning.
		pp.setSkipWaitMutant(true)
		zeroStage0X()
		t1 := time.Now()
		mutTok, err := pp.run(ctx, rows, outs, nil, nil)
		mutDur := time.Since(t1)
		if err != nil {
			t.Fatalf("mutant run: %v", err)
		}
		mutLogits, err := pp.stages[1].readLogits(1)
		if err != nil {
			t.Fatalf("mutant readLogits: %v", err)
		}
		// Let delayed stage 0 finish cleanly before assertions/cleanup.
		if err := pp.syncAll(); err != nil {
			t.Fatalf("mutant syncAll: %v", err)
		}
		diffs, maxD, _ := compareLogitsBitExact(wantLogits, mutLogits)
		if diffs == 0 {
			t.Fatalf("MUTANT SURVIVED: missing event wait with 50ms stage-0 delay still matched full logits (wall=%v)!", mutDur)
		}
		t.Logf("MUTANT KILLED (missing event wait, 50ms stage-0 delay): %d/%d bit diffs, maxAbsDiff=%g, tok=%d (want %d), wall=%v",
			diffs, len(wantLogits), maxD, mutTok[0], wantTok[0], mutDur.Round(time.Millisecond))
	})
}
