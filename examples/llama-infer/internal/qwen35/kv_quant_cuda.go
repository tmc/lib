//go:build !darwin && !tpu

package qwen35

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/kv"
	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

type quantizedKV struct {
	view           kv.FP4GatedView
	kernels        *kv.FP4PagedKernels
	module         *cuda.Module
	project        *cuda.Kernel
	packed, scales cuda.Slice[byte]
	rows           cuda.Slice[int32]
	source         cuda.Slice[float32]
}

func (e *Engine) allocQuantizedKV(format kvquant.Format) error {
	c := e.cfg
	view := kv.FP4GatedView{
		Slots: e.opts.MaxBatch, Layers: c.NumFullAttnLayers(),
		KVHeads: c.NumKeyValueHeads, MaxSequence: e.opts.MaxSeqLen,
	}
	layout, err := view.Layout(format)
	if err != nil {
		return err
	}
	packedBytes, scaleBytes, err := layout.Bytes()
	if err != nil {
		return err
	}
	k := &quantizedKV{view: view}
	e.quantKV = k
	if k.kernels, err = kv.NewFP4PagedKernels(e.dev, layout); err != nil {
		return err
	}
	program, err := nvrtc.Compile(kvQuantSource, nvrtc.WithName("qwen35_kv_quant.cu"), nvrtc.WithPhysicalArchTarget("sm_121a"))
	if err != nil {
		return fmt.Errorf("qwen35: compile FP4 KV projection: %w", err)
	}
	if k.module, err = program.LoadModule(e.dev); err != nil {
		return err
	}
	if k.project, err = k.module.Function("qwen35_kv_quant_project"); err != nil {
		return err
	}
	if k.packed, err = cuda.Alloc[byte](e.dev, packedBytes); err != nil {
		return err
	}
	if k.scales, err = cuda.Alloc[byte](e.dev, scaleBytes); err != nil {
		return err
	}
	rows := 2 * view.Slots * view.KVHeads
	if k.rows, err = cuda.Alloc[int32](e.dev, rows); err != nil {
		return err
	}
	k.source, err = cuda.Alloc[float32](e.dev, rows*256)
	return err
}

func (k *quantizedKV) close() {
	if k == nil {
		return
	}
	_ = k.source.Close()
	_ = k.rows.Close()
	_ = k.packed.Close()
	_ = k.scales.Close()
	_ = k.kernels.Close()
	if k.module != nil {
		_ = k.module.Close()
	}
}

func (e *Engine) launchQuantizedKVStore(lw *GPULayerWeights, batch, layer int) error {
	k, c := e.quantKV, e.cfg
	rows := k.rows.Slice(0, batch*c.NumKeyValueHeads*2)
	source := k.source.Slice(0, rows.Len()*256)
	if err := k.project.Grid(uint32(c.NumAttentionHeads+c.NumKeyValueHeads), uint32(batch), 1).Block(256, 1, 1).On(e.stream).
		Launch(e.dQKV, e.dK, e.dV, lw.QNorm, lw.KNorm, e.dQ, e.dGate,
			source, rows, e.dSlotIDs, e.dPosIDs,
			int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads), int32(k.view.Layers),
			int32(layer), int32(k.view.MaxSequence), int32(c.RotaryDim()), float32(c.RopeTheta), c.RMSNormEps); err != nil {
		return err
	}
	return k.kernels.Append(e.stream, k.packed, k.scales, rows, source)
}

func (e *Engine) launchQuantizedKVAttention(batch, layer int) error {
	k := e.quantKV
	n := batch * e.cfg.NumAttentionHeads * e.cfg.HeadDim
	return k.kernels.DecodeGated(e.stream, k.packed, k.scales,
		e.dSlotIDs.Slice(0, batch), e.dPosIDs.Slice(0, batch),
		e.dQ.Slice(0, n), e.dGate.Slice(0, n), e.dAttnOut.Slice(0, n),
		k.view, layer, e.cfg.NumAttentionHeads)
}

// GPUKVBytes returns GPU memory reserved for attention cache payload and scales.
func (e *Engine) GPUKVBytes() uint64 {
	if k := e.quantKV; k != nil {
		return uint64(k.packed.SizeBytes()) + uint64(k.scales.SizeBytes())
	}
	return uint64(e.dKCache.SizeBytes()) + uint64(e.dVCache.SizeBytes())
}

// prefillQuantizedBatch populates the FP4 cache using the same attention
// operations as decode. Prompts advance together until they run out of tokens.
func (e *Engine) prefillQuantizedBatch(slots []int32, prompts [][]int32) ([]int32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if err := e.validateBatchPrompts(slots, prompts); err != nil {
		return nil, err
	}
	for _, slot := range slots {
		if err := e.resetSlotLocked(slot); err != nil {
			return nil, err
		}
	}
	var tokens, positions, active [maxQuantizedKVSlots]int32
	var indices [maxQuantizedKVSlots]int
	out := make([]int32, len(slots))
	for pos := 0; ; pos++ {
		batch := 0
		for i, prompt := range prompts {
			if pos < len(prompt) {
				tokens[batch], active[batch], positions[batch], indices[batch] = prompt[pos], slots[i], int32(pos), i
				batch++
			}
		}
		if batch == 0 {
			return out, nil
		}
		next, _, err := e.forwardBatchLocked(tokens[:batch], active[:batch], positions[:batch], false)
		if err != nil {
			return nil, err
		}
		for i, token := range next {
			out[indices[i]] = token
		}
	}
}

// forwardQuantizedGroups leaves each admitted slot resident while using the
// ordinary eight-row projection and graph buffers for one group at a time.
func (e *Engine) forwardQuantizedGroups(tokens, slots, positions []int32, wantLogits bool) ([]int32, [][]float32, error) {
	result := make([]int32, 0, len(tokens))
	var logits [][]float32
	for start := 0; start < len(tokens); start += maxDecodeBatch {
		end := min(start+maxDecodeBatch, len(tokens))
		next, rows, err := e.forwardBatchRememberLocked(tokens[start:end], slots[start:end],
			positions[start:end], wantLogits, cuda.Slice[float32]{})
		if err != nil {
			return nil, nil, err
		}
		result = append(result, next...)
		logits = append(logits, rows...)
	}
	return result, logits, nil
}
