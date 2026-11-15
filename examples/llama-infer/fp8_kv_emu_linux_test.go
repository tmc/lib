//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaattn"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// emuFP8Step is the FP8 KV step emulated on a dense engine: the engine's
// own RoPE, StoreKV and attention launches, with each row's rotated k and v
// rounded through the host E4M3 codec (fp8KVRoundTrip) between RoPE and the
// store. The cache then holds exactly the values the FP8 path dequantizes,
// the current row included, so the two paths do the same arithmetic.
type emuFP8Step struct {
	eng       *ModelEngine
	caches    []*SequenceKVCache
	positions []int
	scale     float32

	// skip, if not nil, leaves one row unrounded: the mutant that the
	// comparison must catch.
	skip func(layer, row, pos int) bool
}

func (s *emuFP8Step) attend(stream *cuda.Stream, counter *cudalaunch.Counter, layer int,
	q, k, v, out cudamem.Slice[float32], rows int, invFreq cudamem.Slice[float32], _ float32) error {
	cfg := &s.eng.mCfg
	qHeads, kvHeads, headDim := cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim()
	qDim, kvDim := qHeads*headDim, kvHeads*headDim
	launcher := func(fn *cuda.Kernel) *cudalaunch.Launcher {
		return cudalaunch.OwnedKernel(fn).On(stream).Count(counter)
	}
	host := make([]float32, kvDim)
	for row := range rows {
		pos := s.positions[row]
		qr, kr, vr, or := q.Slice(row*qDim, (row+1)*qDim), k.Slice(row*kvDim, (row+1)*kvDim), v.Slice(row*kvDim, (row+1)*kvDim), out.Slice(row*qDim, (row+1)*qDim)
		if err := launcher(s.eng.modules.RoPE).Grid(uint32(qHeads), 1, 1).Block(uint32(headDim/2), 1, 1).
			Launch(qr, kr, int32(pos), int32(qHeads), int32(kvHeads), int32(headDim), invFreq); err != nil {
			return err
		}
		if s.skip == nil || !s.skip(layer, row, pos) {
			if err := stream.Synchronize(context.Background()); err != nil {
				return err
			}
			for _, x := range []cudamem.Slice[float32]{kr, vr} {
				if err := x.CopyToHost(host); err != nil {
					return err
				}
				for i := range host {
					host[i] = fp8KVRoundTrip(host[i], s.scale)
				}
				if err := x.CopyFromHost(host); err != nil {
					return err
				}
			}
		}
		layerKV, err := s.caches[row].Cache.Layer(layer)
		if err != nil {
			return err
		}
		if err := launcher(s.eng.modules.StoreKV).Grid(1, 1, 1).Block(128, 1, 1).
			Launch(kr, vr, layerKV.K, layerKV.V, int32(pos), int32(kvHeads), int32(headDim)); err != nil {
			return err
		}
		shared, err := s.eng.attnFn.sharedMem((pos + 1) * 4)
		if err != nil {
			return err
		}
		attnCfg := cudaattn.DefaultConfig(qHeads, kvHeads, headDim)
		if err := launcher(s.eng.attnFn.fn).Grid(uint32(qHeads), 1, 1).Block(1, 1, 1).SharedMem(shared).
			Launch(qr, layerKV.K, layerKV.V, or, int32(pos), int32(cfg.MaxSeqLen), int32(qHeads), int32(kvHeads), int32(headDim), attnCfg.Scale); err != nil {
			return err
		}
	}
	return nil
}

// fp8StepLogits drives eng through the same token stream on both arms:
// each prompt one token at a time, then decode steps with every sequence in
// one batch, all through GPUForwardBatchKV. bind stages a call. It returns
// the logits of every call, row by row.
func fp8StepLogits(t *testing.T, eng *ModelEngine, cfg Config, prompts [][]int32, decode [][]int32,
	bind func(sp *GPUBatchScratchpad, caches []*SequenceKVCache, positions []int)) [][]float32 {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	caches := make([]*SequenceKVCache, len(prompts))
	for i := range prompts {
		c, err := eng.NewSequenceKV(cfg)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(c.Free)
		caches[i] = c
	}
	var logits [][]float32
	call := func(sp *GPUBatchScratchpad, caches []*SequenceKVCache, tokens []int32, positions []int) {
		t.Helper()
		bind(sp, caches, positions)
		if _, _, err := GPUForwardBatchKV(ctx, eng, sp, caches, tokens, positions); err != nil {
			t.Fatalf("forward at %v: %v", positions, err)
		}
		all := make([]float32, len(tokens)*cfg.VocabSize)
		if err := sp.Logits.Slice(0, len(all)).CopyToHost(all); err != nil {
			t.Fatal(err)
		}
		for row := range tokens {
			logits = append(logits, all[row*cfg.VocabSize:(row+1)*cfg.VocabSize])
		}
	}
	one, err := newGPUBatchScratchpad(eng.dev, eng.memory, &eng.mCfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer one.Free()
	for i, p := range prompts {
		for pos, tok := range p {
			call(one, caches[i:i+1], []int32{tok}, []int{pos})
		}
	}
	batch, err := newGPUBatchScratchpad(eng.dev, eng.memory, &eng.mCfg, len(prompts))
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Free()
	positions := make([]int, len(prompts))
	for i, p := range prompts {
		positions[i] = len(p)
	}
	for _, tokens := range decode {
		call(batch, caches, tokens, positions)
		for i := range positions {
			positions[i]++
		}
	}
	return logits
}

// fp8EmuBound is the largest absolute logit difference allowed between the
// FP8 engine and its emulation. Measured on GB10 (2026-11-11, three runs of
// 28 logit rows): the maximum was 0, the paths agreeing bit for bit. The
// margin of 5e-8 admits a few ulps of reordering in logits below 1 and stays
// under both controls: a decode scale one ulp off moved the logits by
// 1.75e-7, and one row left unrounded by 4.4e-4.
const fp8EmuBound = 5e-8

// TestFP8KVEngineMatchesEmulation compares the FP8 KV engine with the same
// model on a dense engine whose cache holds the E4M3-rounded values, call
// by call. The two paths share RoPE, projections and the attention kernel
// and differ only in where the rounding happens, so the bound is tight; a
// single row left unrounded must break it.
func TestFP8KVEngineMatchesEmulation(t *testing.T) {
	requireCUDAHardware(t)
	cfg := fp8TestConfig
	t.Setenv("LLAMA_INFER_CUDA_GRAPH", "")
	t.Setenv("LLAMA_INFER_PAGED_KV", "")
	t.Setenv("LLAMA_INFER_FP8_KV", "")
	dense, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("dense engine: %v", err)
	}
	t.Setenv("LLAMA_INFER_FP8_KV", "1")
	t.Setenv("LLAMA_INFER_FP8_KV_SCALE", "")
	fp8, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("fp8 engine: %v", err)
	}
	if fp8.fp8 == nil || dense.fp8 != nil {
		t.Fatal("engine cache did not separate the fp8 and dense engines")
	}
	prompts := [][]int32{{10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170}, {60, 70, 80}}
	decode := [][]int32{{62, 237}, {8, 8}, {21, 21}, {8, 8}}

	want := fp8StepLogits(t, fp8, cfg, prompts, decode, func(sp *GPUBatchScratchpad, caches []*SequenceKVCache, positions []int) {
		if err := fp8.bindKVBatch(sp, caches, positions); err != nil {
			t.Fatal(err)
		}
	})
	emulate := func(t *testing.T, skip func(layer, row, pos int) bool) [][]float32 {
		return fp8StepLogits(t, dense, cfg, prompts, decode, func(sp *GPUBatchScratchpad, caches []*SequenceKVCache, positions []int) {
			sp.step = &emuFP8Step{eng: dense, caches: caches, positions: positions, scale: fp8.fp8.scale, skip: skip}
		})
	}
	maxDiff := func(got [][]float32) (float64, string) {
		if len(got) != len(want) {
			t.Fatalf("%d logit rows, want %d", len(got), len(want))
		}
		var m float64
		var where string
		for i := range got {
			for j := range got[i] {
				if d := math.Abs(float64(got[i][j]) - float64(want[i][j])); d > m || math.IsNaN(d) {
					m, where = d, fmt.Sprintf("call row %d, logit %d", i, j)
				}
			}
		}
		return m, where
	}

	got := emulate(t, nil)
	d, where := maxDiff(got)
	t.Logf("fp8 vs emulation: %d logit rows, max abs difference %.3g at %s (bound %g)", len(got), d, where, fp8EmuBound)
	if !(d <= fp8EmuBound) {
		t.Errorf("fp8 vs emulation: max abs logit difference %.3g at %s exceeds %g", d, where, fp8EmuBound)
	}

	// The controls. If the comparison cannot see one row left unrounded,
	// or the scale one ulp off, it cannot see the rounding at all.
	t.Run("scale one ulp off", func(t *testing.T) {
		mut := fp8StepLogits(t, dense, cfg, prompts, decode, func(sp *GPUBatchScratchpad, caches []*SequenceKVCache, positions []int) {
			sp.step = &emuFP8Step{eng: dense, caches: caches, positions: positions, scale: math.Nextafter32(fp8.fp8.scale, 2)}
		})
		d, where := maxDiff(mut)
		t.Logf("mutant: max abs difference %.3g at %s", d, where)
		if d <= fp8EmuBound {
			t.Errorf("a scale one ulp off moved the logits by only %.3g, within the bound %g", d, fp8EmuBound)
		}
	})
	// Leave one row unrounded: the first sequence's third prompt row, in
	// layer 0.
	t.Run("one row unrounded", func(t *testing.T) {
		skipped := false
		mut := emulate(t, func(layer, row, pos int) bool {
			if skipped || layer != 0 || pos != 2 {
				return false
			}
			skipped = true
			return true
		})
		d, where := maxDiff(mut)
		t.Logf("mutant: max abs difference %.3g at %s", d, where)
		if d <= fp8EmuBound {
			t.Errorf("an unrounded row moved the logits by only %.3g, within the bound %g", d, fp8EmuBound)
		}
	})
}
