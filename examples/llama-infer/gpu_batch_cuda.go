//go:build !darwin && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"

	cudaattn "github.com/tmc/lib/nvidia/x/nn/attn"
)

// cudaBatchLaunches describes one physical packed decode submission.
type cudaBatchLaunches struct {
	Rows                      int
	Dispatches                uint64
	WeightLaunches            int
	IndependentWeightLaunches int
	MatrixLaunches            int
}

// GPUBatchScratchpad owns fixed-capacity packed [B,D] activation storage.
type GPUBatchScratchpad struct {
	X, NormX, Q, K, V, AttnOut                   cuda.Slice[float32]
	Gate, Up, FFNAct, FFNOut                     cuda.Slice[float32]
	Logits                                       cuda.Slice[float32]
	TokenIn, TokenOut                            cuda.Slice[int32]
	hostTokenIn, hostTokenOut                    []int32
	capacity                                     int
	arena                                        *cuda.Arena
	lmHead                                       *cudaMatrixProjection
	gateUp                                       []cudaMatrixPlan
	prefillQ, prefillKV, prefillOut, prefillDown []cudaMatrixPlan

	// paged is the paged attention of the current batch when the engine was
	// compiled with LLAMA_INFER_PAGED_KV=1; nil otherwise. The engine binds
	// it before every batch (paged_kv_step_cuda.go). fp8 is the same for
	// LLAMA_INFER_FP8_KV=1 (fp8_kv_cuda.go); at most one is set.
	paged *pagedStep
	fp8   *fp8Step

	// step, if set on a scratchpad with neither paged nor fp8 bound, runs
	// in place of the dense RoPE, StoreKV and attention launches. A test
	// binds it to check another step against the engine's own.
	step kvStep

	// layer is non-nil only under LLAMA_INFER_CUDALAYER=1; see cudalayer_cuda.go.
	layer *cudalayerRuntime
}

// kvStep is the attention of one forward call, run once per layer in place
// of the dense launches: it rotates q and k, stores k and v at each row's
// position, and attends. q and out hold rows of qHeads*headDim, k and v rows
// of kvHeads*headDim. invFreq is GPUScratchpad.InvFreq, the table every
// step rotates by.
type kvStep interface {
	attend(stream *cuda.Stream, counter *cuda.Counter, layer int, q, k, v, out cuda.Slice[float32], rows int, invFreq cuda.Slice[float32]) error
}

// boundStep returns the step bound for the current batch, or nil for the
// dense launches.
func (sp *GPUBatchScratchpad) boundStep() kvStep {
	switch {
	case sp.paged != nil:
		return sp.paged
	case sp.fp8 != nil:
		return sp.fp8
	}
	return sp.step
}

func newGPUBatchScratchpad(dev *cuda.Device, tracker *cuda.Tracker, cfg *ModelConfig, capacity int) (*GPUBatchScratchpad, error) {
	if dev == nil || cfg == nil || capacity <= 0 {
		return nil, errors.New("cuda batch scratchpad: invalid configuration")
	}
	qDim, err := batchElements("query dimension", cfg.NumAttentionHeads, cfg.HeadDim())
	if err != nil {
		return nil, err
	}
	kvDim, err := batchElements("key/value dimension", cfg.NumKeyValueHeads, cfg.HeadDim())
	if err != nil {
		return nil, err
	}
	hiddenLen, err := batchElements("hidden", capacity, cfg.HiddenSize)
	if err != nil {
		return nil, err
	}
	qLen, err := batchElements("query", capacity, qDim)
	if err != nil {
		return nil, err
	}
	kvLen, err := batchElements("key/value", capacity, kvDim)
	if err != nil {
		return nil, err
	}
	intermediateLen, err := batchElements("intermediate", capacity, cfg.IntermediateSize)
	if err != nil {
		return nil, err
	}
	vocabLen, err := batchElements("vocabulary", capacity, cfg.VocabSize)
	if err != nil {
		return nil, err
	}
	a := cuda.NewTrackedArena(dev, tracker)
	sp := &GPUBatchScratchpad{
		X:           cuda.AllocIn[float32](a, "batch-x", hiddenLen),
		NormX:       cuda.AllocIn[float32](a, "batch-norm-x", hiddenLen),
		Q:           cuda.AllocIn[float32](a, "batch-q", qLen),
		K:           cuda.AllocIn[float32](a, "batch-k", kvLen),
		V:           cuda.AllocIn[float32](a, "batch-v", kvLen),
		AttnOut:     cuda.AllocIn[float32](a, "batch-attention", qLen),
		Gate:        cuda.AllocIn[float32](a, "batch-gate", intermediateLen),
		Up:          cuda.AllocIn[float32](a, "batch-up", intermediateLen),
		FFNAct:      cuda.AllocIn[float32](a, "batch-ffn-act", intermediateLen),
		FFNOut:      cuda.AllocIn[float32](a, "batch-ffn-out", hiddenLen),
		Logits:      cuda.AllocIn[float32](a, "batch-logits", vocabLen),
		TokenIn:     cuda.AllocIn[int32](a, "batch-token-in", capacity),
		TokenOut:    cuda.AllocIn[int32](a, "batch-token-out", capacity),
		hostTokenIn: make([]int32, capacity), hostTokenOut: make([]int32, capacity),
		capacity: capacity, arena: a,
	}
	if err := a.Err(); err != nil {
		_ = a.Close()
		return nil, fmt.Errorf("cuda batch scratchpad: %w", err)
	}
	sp.lmHead, err = newCUDAMatrixProjection(dev, a, cfg.HiddenSize, cfg.VocabSize, capacity)
	if err != nil {
		_ = a.Close()
		return nil, err
	}
	sp.gateUp, err = sp.lmHead.addPlanSet(cfg.HiddenSize, cfg.IntermediateSize, capacity)
	if err != nil {
		_ = sp.lmHead.close()
		_ = a.Close()
		return nil, fmt.Errorf("cuda batch scratchpad: gate/up matrix plans: %w", err)
	}
	if cudalayerEnabled() {
		if sp.layer, err = newCudalayerRuntime(dev, tracker, capacity); err != nil {
			_ = sp.lmHead.close()
			_ = a.Close()
			return nil, fmt.Errorf("cuda batch scratchpad: %w", err)
		}
	}
	return sp, nil
}

func batchElements(name string, factors ...int) (int, error) {
	n := 1
	for _, factor := range factors {
		if factor <= 0 || n > math.MaxInt/factor {
			return 0, fmt.Errorf("cuda batch scratchpad: %s size overflows", name)
		}
		n *= factor
	}
	return n, nil
}

func (sp *GPUBatchScratchpad) Free() {
	if sp != nil && sp.arena != nil {
		a := sp.arena
		sp.arena = nil
		_ = sp.lmHead.close()
		sp.lmHead = nil
		_ = sp.layer.close()
		sp.layer = nil
		_ = a.Close()
	}
}

// GPUForwardBatchKV submits one shared-weight [B,D] decode transaction. Weight
// kernels are launched once per operation; only private KV store and attention
// launches remain per row.
func GPUForwardBatchKV(ctx context.Context, eng *ModelEngine, sp *GPUBatchScratchpad,
	caches []*SequenceKVCache, tokens []int32, positions []int) (result []int32, stats cudaBatchLaunches, err error) {
	return gpuForwardBatchKV(ctx, eng, sp, caches, tokens, positions, false, nil)
}

// prefill selects matrix projections and returns only the last row. Rows must
// refer to consecutive positions in the same cache, in increasing order.
func gpuForwardBatchKV(ctx context.Context, eng *ModelEngine, sp *GPUBatchScratchpad,
	caches []*SequenceKVCache, tokens []int32, positions []int, prefill bool, stage *BatchArgmaxStageBinding) (result []int32, stats cudaBatchLaunches, err error) {
	stats.Rows = len(tokens)
	submitted := false
	defer func() {
		if err != nil && submitted {
			err = errors.Join(err, eng.stream.Synchronize(context.Background()))
		}
	}()
	if err := eng.checkOpen(); err != nil {
		return nil, stats, err
	}
	if ctx == nil || eng == nil || sp == nil || len(tokens) == 0 || len(tokens) != len(caches) || len(tokens) != len(positions) || len(tokens) > sp.capacity {
		return nil, stats, errors.New("cuda batch decode: invalid batch")
	}
	if err := eng.weights.checkForward(); err != nil {
		return nil, stats, err
	}
	if err := eng.mCfg.refuseQKNorm("cuda batch decode"); err != nil {
		return nil, stats, err
	}
	if err := ctx.Err(); err != nil {
		return nil, stats, err
	}
	if err := eng.drainBatchArgmaxStage(); err != nil {
		return nil, stats, err
	}
	cfg := &eng.mCfg
	batch := len(tokens)
	for i := range tokens {
		if !caches[i].usable() || tokens[i] < 0 || int(tokens[i]) >= cfg.VocabSize || positions[i] < 0 || positions[i] >= cfg.MaxSeqLen {
			return nil, stats, fmt.Errorf("cuda batch decode: invalid row %d", i)
		}
	}
	copy(sp.hostTokenIn, tokens)
	submitted = true
	if err := sp.TokenIn.Slice(0, batch).CopyFromHostAsync(sp.hostTokenIn[:batch], eng.stream); err != nil {
		return nil, stats, err
	}
	launcher := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(eng.stream) }
	var launches cuda.Counter
	launcher = func(fn *cuda.Kernel) *cuda.Launcher {
		return cuda.OwnedKernel(fn).On(eng.stream).Count(&launches)
	}
	hidden, inter := cfg.HiddenSize, cfg.IntermediateSize
	qHeads, kvHeads, headDim := cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim()
	qDim, kvDim := qHeads*headDim, kvHeads*headDim
	var noBias WeightSlice
	weightLaunches := 0
	matrixLaunches := 0
	if err := launcher(eng.modules.BatchEmbed).Grid(1, uint32(batch), 1).Block(256, 1, 1).
		Launch(eng.weights.EmbedTokens, sp.TokenIn, sp.X, int32(hidden), int32(batch)); err != nil {
		return nil, stats, err
	}
	weightLaunches++
	for layer := 0; layer < cfg.NumHiddenLayers; layer++ {
		w := &eng.weights.Layers[layer]
		fused := sp.layer.applies(w, batch, prefill)
		if fused {
			if err := sp.layer.qkv(launcher, sp, w, cfg, batch); err != nil {
				return nil, stats, err
			}
			weightLaunches += 3
		} else if !prefill && cfg.FuseEGraph && w.QBias.Len() == 0 && w.KBias.Len() == 0 && w.VBias.Len() == 0 {
			if err := launcher(eng.modules.BatchFusedQKV).Grid(uint32(qDim), uint32(batch), 1).Block(128, 1, 1).
				Launch(sp.X, w.InputNorm, w.WQ, w.WK, w.WV, sp.Q, sp.K, sp.V,
					int32(hidden), int32(qDim), int32(kvDim), int32(batch), cfg.RmsNormEps); err != nil {
				return nil, stats, err
			}
			weightLaunches++
		} else {
			if err := launcher(eng.modules.BatchNorm).Grid(1, uint32(batch), 1).Block(256, 1, 1).
				Launch(sp.X, w.InputNorm, sp.NormX, int32(hidden), int32(batch), cfg.RmsNormEps); err != nil {
				return nil, stats, err
			}
			for _, projection := range []struct {
				weight, bias WeightSlice
				out          cuda.Slice[float32]
				dim          int
				plans        []cudaMatrixPlan
			}{
				{w.WQ, w.QBias, sp.Q, qDim, sp.prefillQ}, {w.WK, w.KBias, sp.K, kvDim, sp.prefillKV}, {w.WV, w.VBias, sp.V, kvDim, sp.prefillKV},
			} {
				if prefill {
					if err := sp.lmHead.runPlanSet(projection.plans, eng.stream, sp.NormX, projection.weight, projection.out, batch); err != nil {
						return nil, stats, err
					}
					matrixLaunches++
					if projection.bias.Len() != 0 {
						if err := launcher(eng.modules.BatchAddBias).Grid(1, uint32(batch), 1).Block(256, 1, 1).
							Launch(projection.out, projection.bias, int32(projection.dim), int32(batch)); err != nil {
							return nil, stats, err
						}
					}
					continue
				}
				if err := launcher(eng.modules.BatchGEMV).Grid(uint32(projection.dim), uint32(batch), 1).Block(128, 1, 1).
					Launch(sp.NormX, projection.weight, projection.bias, projection.out, int32(hidden), int32(projection.dim), int32(batch)); err != nil {
					return nil, stats, err
				}
			}
			weightLaunches += 4
		}
		// A paged step, bound by the engine when it was compiled with
		// LLAMA_INFER_PAGED_KV=1, rotates, stores and attends every row of
		// the batch at once through the rows' block tables; an FP8 step
		// (LLAMA_INFER_FP8_KV=1) does the same row by row on E4M3 caches;
		// the dense path does the three launches per row against each row's
		// own cache.
		if step := sp.boundStep(); step != nil {
			if err := step.attend(eng.stream, &launches, layer,
				sp.Q.Slice(0, batch*qDim), sp.K.Slice(0, batch*kvDim), sp.V.Slice(0, batch*kvDim), sp.AttnOut.Slice(0, batch*qDim),
				batch, eng.scratch.InvFreq); err != nil {
				return nil, stats, err
			}
		} else {
			for row := range batch {
				q := sp.Q.Slice(row*qDim, (row+1)*qDim)
				k := sp.K.Slice(row*kvDim, (row+1)*kvDim)
				v := sp.V.Slice(row*kvDim, (row+1)*kvDim)
				out := sp.AttnOut.Slice(row*qDim, (row+1)*qDim)
				if caches[row].Cache == nil {
					return nil, stats, fmt.Errorf("cuda batch decode: row %d has no dense cache", row)
				}
				layerKV, err := caches[row].Cache.Layer(layer)
				if err != nil {
					return nil, stats, err
				}
				if err := launcher(eng.modules.RoPE).Grid(uint32(qHeads), 1, 1).Block(uint32(headDim/2), 1, 1).
					Launch(q, k, int32(positions[row]), int32(qHeads), int32(kvHeads), int32(headDim), eng.scratch.InvFreq); err != nil {
					return nil, stats, err
				}
				if err := launcher(eng.modules.StoreKV).Grid(1, 1, 1).Block(128, 1, 1).
					Launch(k, v, layerKV.K, layerKV.V, int32(positions[row]), int32(kvHeads), int32(headDim)); err != nil {
					return nil, stats, err
				}
				attnCfg := cudaattn.DefaultConfig(qHeads, kvHeads, headDim)
				attnShared, err := eng.attnFn.sharedMem((positions[row] + 1) * 4)
				if err != nil {
					return nil, stats, fmt.Errorf("attention at position %d: %w", positions[row], err)
				}
				if err := launcher(eng.attnFn.fn).Grid(uint32(qHeads), 1, 1).Block(1, 1, 1).SharedMem(attnShared).
					Launch(q, layerKV.K, layerKV.V, out, int32(positions[row]), int32(cfg.MaxSeqLen), int32(qHeads), int32(kvHeads), int32(headDim), attnCfg.Scale); err != nil {
					return nil, stats, err
				}
			}
		}
		if fused {
			if err := sp.layer.ffn(launcher, sp, w, cfg, batch); err != nil {
				return nil, stats, err
			}
			weightLaunches += 4
		} else {
			if prefill {
				if err := sp.lmHead.runPlanSet(sp.prefillOut, eng.stream, sp.AttnOut, w.WO, sp.NormX, batch); err != nil {
					return nil, stats, err
				}
				matrixLaunches++
			} else {
				if err := launcher(eng.modules.BatchGEMV).Grid(uint32(hidden), uint32(batch), 1).Block(128, 1, 1).
					Launch(sp.AttnOut, w.WO, noBias, sp.NormX, int32(qDim), int32(hidden), int32(batch)); err != nil {
					return nil, stats, err
				}
			}
			if err := launcher(eng.modules.BatchAddResidual).Grid(1, uint32(batch), 1).Block(256, 1, 1).
				Launch(sp.X, sp.NormX, int32(hidden), int32(batch)); err != nil {
				return nil, stats, err
			}
			if err := launcher(eng.modules.BatchNorm).Grid(1, uint32(batch), 1).Block(256, 1, 1).
				Launch(sp.X, w.PostNorm, sp.NormX, int32(hidden), int32(batch), cfg.RmsNormEps); err != nil {
				return nil, stats, err
			}
			if err := sp.lmHead.runPlanSet(sp.gateUp, eng.stream, sp.NormX, w.WGate, sp.Gate, batch); err != nil {
				return nil, stats, err
			}
			if err := sp.lmHead.runPlanSet(sp.gateUp, eng.stream, sp.NormX, w.WUp, sp.Up, batch); err != nil {
				return nil, stats, err
			}
			matrixLaunches += 2
			if !prefill && cfg.FuseEGraph {
				if err := launcher(eng.modules.BatchFusedSwiGLU).Grid(uint32(hidden), uint32(batch), 1).Block(128, 1, 1).
					Launch(sp.Gate, sp.Up, w.WDown, sp.FFNOut, int32(hidden), int32(inter), int32(batch)); err != nil {
					return nil, stats, err
				}
				weightLaunches += 5
			} else {
				if err := launcher(eng.modules.BatchSwiGLU).Grid(1, uint32(batch), 1).Block(256, 1, 1).
					Launch(sp.Gate, sp.Up, sp.FFNAct, int32(inter), int32(batch)); err != nil {
					return nil, stats, err
				}
				if prefill {
					if err := sp.lmHead.runPlanSet(sp.prefillDown, eng.stream, sp.FFNAct, w.WDown, sp.FFNOut, batch); err != nil {
						return nil, stats, err
					}
					matrixLaunches++
				} else {
					if err := launcher(eng.modules.BatchGEMV).Grid(uint32(hidden), uint32(batch), 1).Block(128, 1, 1).
						Launch(sp.FFNAct, w.WDown, noBias, sp.FFNOut, int32(inter), int32(hidden), int32(batch)); err != nil {
						return nil, stats, err
					}
				}
				weightLaunches += 5
			}
			if err := launcher(eng.modules.BatchAddResidual).Grid(1, uint32(batch), 1).Block(256, 1, 1).
				Launch(sp.X, sp.FFNOut, int32(hidden), int32(batch)); err != nil {
				return nil, stats, err
			}
		}
	}
	if err := launcher(eng.modules.BatchNorm).Grid(1, uint32(batch), 1).Block(256, 1, 1).
		Launch(sp.X, eng.weights.Norm, sp.NormX, int32(hidden), int32(batch), cfg.RmsNormEps); err != nil {
		return nil, stats, err
	}
	outputRows := batch
	finalInput := sp.NormX
	if prefill {
		outputRows = 1
		finalInput = sp.NormX.Slice((batch-1)*hidden, batch*hidden)
	}
	if err := sp.lmHead.run(eng.stream, finalInput, eng.weights.LMHead, sp.Logits, outputRows); err != nil {
		return nil, stats, err
	}
	var stageDispatches uint64
	if stage != nil && !prefill && outputRows == 1 && eng.scratch.graph == nil {
		if err := eng.runBatchArgmaxStage(ctx, stage, sp.Logits.Slice(0, cfg.VocabSize), sp.TokenOut.Slice(0, 1)); err != nil {
			return nil, stats, err
		}
		stageDispatches = 1
	} else if err := launcher(eng.modules.BatchArgmax).Grid(uint32(outputRows), 1, 1).Block(256, 1, 1).
		Launch(sp.Logits, sp.TokenOut, int32(cfg.VocabSize), int32(outputRows)); err != nil {
		return nil, stats, err
	}
	weightLaunches += 2
	stats.MatrixLaunches = matrixLaunches + 1
	if err := sp.TokenOut.Slice(0, outputRows).CopyToHostAsync(sp.hostTokenOut[:outputRows], eng.stream); err != nil {
		return nil, stats, err
	}
	if prefill {
		if err := eng.scratch.Logits.CopyDeviceToDeviceAsync(sp.Logits.Slice(0, cfg.VocabSize), eng.stream); err != nil {
			return nil, stats, err
		}
	}
	if sp.layer != nil && !prefill {
		if err := sp.layer.readStatus(eng.stream, batch); err != nil {
			return nil, stats, err
		}
	}
	if err := eng.stream.Synchronize(ctx); err != nil {
		return nil, stats, err
	}
	if sp.layer != nil && !prefill {
		if err := sp.layer.check(batch); err != nil {
			return nil, stats, err
		}
	}
	result = append([]int32(nil), sp.hostTokenOut[:outputRows]...)
	stats.WeightLaunches = weightLaunches
	stats.IndependentWeightLaunches = weightLaunches * batch
	stats.Dispatches = launches.Value() + stageDispatches + uint64(stats.MatrixLaunches)
	return result, stats, nil
}
