//go:build linux && !tpu

package qwen35

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

type packedM7 struct {
	mu     sync.Mutex
	base   *Engine
	second *Engine
	draft  *packedDraftCUDA
	save   *m7DevicePairState
	module *cuda.Module
	fp8    *cuda.Kernel
	head   *cuda.Kernel
	isStop func(int32) bool
	ready  packedDraftPositions
	seed   [8]packedSeedPrompt
	failed error
}

type packedSeedPrompt struct {
	offset int
	tokens []int32
}

// NewPackedM7 opens the experimental dense block-FP8 packed M7 runtime.
// It leaves the ordinary model routes available for unsupported widths.
func NewPackedM7(base *Engine, model string, isStop func(int32) bool) (owner PackedM7, err error) {
	if base != nil && base.quantKV != nil {
		return nil, fmt.Errorf("qwen35: packed M7 requires a BF16 KV cache")
	}
	c := base.cfg
	if base.opts.MaxBatch != 8 || base.opts.ExactReplay || base.opts.BatchInvariant || isStop == nil ||
		c.IsMoE() || c.Quant.Method != "fp8" || c.Quant.WeightBlockSize != [2]int{128, 128} ||
		c.NumHiddenLayers != 64 || c.NumLinearAttnLayers() != 48 || c.NumFullAttnLayers() != 16 ||
		c.HiddenSize != 5120 || c.IntermediateSize != 17408 || c.VocabSize != 248320 ||
		c.HeadDim != 256 || !c.AttnOutputGate || base.weights.LMHead.Format != QuantBF16 {
		return nil, errors.New("qwen35: packed M7 requires the dense 27B block-FP8 checkpoint, eight slots and ordinary reductions")
	}
	for i := range base.weights.Layers {
		l := &base.weights.Layers[i]
		weights := []*GPUWeight{&l.GateProj, &l.UpProj, &l.DownProj}
		if l.IsLinear {
			weights = append(weights, &l.InProjQKV, &l.InProjZ, &l.OutProj)
			for _, w := range []*GPUWeight{&l.InProjA, &l.InProjB} {
				if w.Format != QuantBF16 || w.Rows > 64 {
					return nil, fmt.Errorf("qwen35: unsupported packed M7 A/B projection in layer %d", i)
				}
			}
		} else {
			weights = append(weights, &l.QProj, &l.KProj, &l.VProj, &l.OProj)
		}
		for _, w := range weights {
			if w.Format != QuantFP8Block || w.Cols%128 != 0 || w.ScaleCols != w.Cols/128 {
				return nil, fmt.Errorf("qwen35: unsupported packed M7 target projection in layer %d", i)
			}
		}
	}
	p := &packedM7{base: base, isStop: isStop}
	defer func() {
		if err != nil {
			if closeErr := p.Close(); closeErr != nil {
				// Preserve ownership so the caller cannot free the base
				// CUDA engine after a failed initialization drain.
				owner = p
				err = errors.Join(err, closeErr)
			}
		}
	}()
	code, err := nvrtc.Compile(KernelSourceCUDA+m7DualFP8ProbeCUDA+m7DualBF16HeadProbeCUDA,
		nvrtc.WithName("qwen35_m7_serving.cu"), nvrtc.WithDeviceArch(base.dev), nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
	if err != nil {
		return nil, err
	}
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	p.module, _, err = code.LoadOwnedOutput(base.dev, kind)
	if err != nil {
		return nil, err
	}
	if p.fp8, err = p.module.Function("qwen35_m7_dual_fp8_probe"); err != nil {
		return nil, err
	}
	if p.head, err = p.module.Function("qwen35_m7_dual_bf16_head_probe"); err != nil {
		return nil, err
	}
	if p.second, err = allocPackedWorkspace(base); err != nil {
		return nil, err
	}
	p.second.dConvState, p.second.dSSMState = base.dConvState, base.dSSMState
	p.second.dKCache, p.second.dVCache = base.dKCache, base.dVCache
	if p.save, err = allocM7DevicePairState(base); err != nil {
		return nil, err
	}
	if p.draft, err = loadPackedDraft(base, model); err != nil {
		return nil, err
	}
	return p, nil
}

func (p *packedM7) Close() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.base == nil {
		return nil
	}
	if p.failed != nil {
		return p.failed
	}
	if err := p.base.stream.Synchronize(context.Background()); err != nil {
		p.failed = fmt.Errorf("qwen35: quarantined paired engine: %w", err)
		return p.failed
	}
	if p.draft != nil {
		p.draft.close()
	}
	if p.save != nil {
		p.save.close()
	}
	if p.second != nil {
		p.second.dConvState, p.second.dSSMState = cuda.Slice[float32]{}, cuda.Slice[byte]{}
		p.second.dKCache, p.second.dVCache = cuda.Slice[uint16]{}, cuda.Slice[uint16]{}
		closePackedWorkspace(p.second)
	}
	if p.module != nil {
		_ = p.module.Close()
	}
	p.base = nil
	p.failed = errors.New("qwen35: packed M7 runtime is closed")
	return nil
}

func (p *packedM7) forget(slots []int32) {
	p.ready.invalidate(slots)
	for _, slot := range slots {
		if slot >= 0 && int(slot) < len(p.seed) {
			p.seed[slot] = packedSeedPrompt{}
		}
	}
}

func (p *packedM7) RetireSlot(slot int32) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.forget([]int32{slot})
}

func (p *packedM7) fail(slots []int32, err error) error {
	p.forget(slots)
	if p.save.failed != nil {
		p.failed = fmt.Errorf("qwen35: quarantined paired engine: %w", p.save.failed)
		return errors.Join(err, p.failed)
	}
	if drain := p.base.stream.Synchronize(context.Background()); drain != nil {
		p.failed = fmt.Errorf("qwen35: quarantined paired engine: %w", drain)
		return errors.Join(err, p.failed)
	}
	return err
}

func (p *packedM7) PrefillBatch(slots []int32, prompts [][]int32) ([]int32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.failed != nil {
		return nil, p.failed
	}
	positions := make([]int32, len(prompts))
	for i, tokens := range prompts {
		positions[i] = int32(len(tokens))
	}
	if !validPackedDraftSlots(slots, positions) {
		return nil, errors.New("qwen35: invalid packed M7 prefill slots")
	}
	p.forget(slots)
	clear(p.seed[:]) // the next prefill overwrites the raw packed hidden scratch
	out, err := p.base.PrefillBatch(slots, prompts)
	if err != nil {
		return nil, p.fail(slots, err)
	}
	total := 0
	for _, tokens := range prompts {
		total += len(tokens)
	}
	if len(slots) < 2 || total > maxPrefillChunk {
		return out, nil
	}
	offset := 0
	for row, slot := range slots {
		p.seed[slot] = packedSeedPrompt{offset, slices.Clone(prompts[row])}
		offset += len(prompts[row])
	}
	return out, nil
}

func (p *packedM7) ForwardBatch(tokens, slots, positions []int32, wantLogits bool) ([]int32, [][]float32, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.failed != nil {
		return nil, nil, p.failed
	}
	p.forget(slots)
	out, logits, err := p.base.ForwardBatch(tokens, slots, positions, wantLogits)
	if err != nil {
		return nil, nil, p.fail(slots, err)
	}
	return out, logits, nil
}

// rebuild advances draft KV from the last packed prefill. Selection is by
// physical slot, while each joined draft launch works in packed row order.
func (p *packedM7) rebuild(slots []int32) error {
	base, d := p.base, p.draft
	h, seq, stream := base.cfg.HiddenSize, base.opts.MaxSeqLen, base.stream
	kv := base.cfg.NumKeyValueHeads * base.cfg.HeadDim
	total, longest := 0, 0
	pos := make([]int32, len(slots))
	for row, id := range slots {
		seed := p.seed[id]
		pos[row] = int32(len(seed.tokens))
		total = max(total, seed.offset+len(seed.tokens))
		longest = max(longest, len(seed.tokens))
		start := int(id) * seq * kv
		for _, cache := range []cuda.Slice[uint16]{d.decoder.dKCache, d.decoder.dVCache} {
			if err := cache.Slice(start, start+seq*kv).MemsetAsync(0, stream); err != nil {
				return err
			}
		}
	}
	if err := base.k.rmsnormGemma.Grid(uint32(total), 1, 1).Block(256, 1, 1).On(stream).Launch(
		base.dPrefillHidden.Ptr(), base.weights.FinalNorm.Ptr(), base.dPrefillNormed.Ptr(), int32(h), base.cfg.RMSNormEps); err != nil {
		return err
	}
	for j := 1; j < longest; j++ {
		ts, ps := make([]int32, len(slots)), make([]int32, len(slots))
		for row, slot := range slots {
			seed := p.seed[slot]
			i := seed.offset + min(j-1, len(seed.tokens)-1)
			if err := d.previous.Slice(row*h, (row+1)*h).CopyDeviceToDeviceAsync(base.dPrefillNormed.Slice(i*h, (i+1)*h), stream); err != nil {
				return err
			}
			ps[row] = int32(seq - 1)
			if j < len(seed.tokens) {
				ts[row], ps[row] = seed.tokens[j], int32(j-1)
			}
		}
		if err := d.advance(ts, slots, ps, false); err != nil {
			return err
		}
	}
	for row, id := range slots {
		seed := p.seed[id]
		i := seed.offset + len(seed.tokens) - 1
		if err := d.previous.Slice(row*h, (row+1)*h).CopyDeviceToDeviceAsync(base.dPrefillNormed.Slice(i*h, (i+1)*h), stream); err != nil {
			return err
		}
		if err := p.clearPadding(id); err != nil {
			return err
		}
	}
	if err := d.remember(slots); err != nil {
		return err
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		return err
	}
	if !p.ready.seed(slots, pos) {
		return errors.New("qwen35: invalid rebuilt packed draft positions")
	}
	for _, id := range slots {
		p.seed[id] = packedSeedPrompt{}
	}
	return nil
}

func (p *packedM7) clearPadding(slot int32) error {
	d := p.draft.decoder
	seq, kv := d.opts.MaxSeqLen, d.cfg.NumKeyValueHeads*d.cfg.HeadDim
	last := (int(slot)*seq + seq - 1) * kv
	if err := d.dKCache.Slice(last, last+kv).MemsetAsync(0, d.stream); err != nil {
		return err
	}
	return d.dVCache.Slice(last, last+kv).MemsetAsync(0, d.stream)
}

func (p *packedM7) finish(slots, positions, proposal []int32, out packedPairDecision) error {
	d, base := p.draft, p.base
	h, stream := base.cfg.HiddenSize, base.stream
	appendPos := make([]int32, len(slots))
	pair := false
	for row := range slots {
		lo, hi := row*h, (row+1)*h
		if err := d.previous.Slice(lo, hi).CopyDeviceToDeviceAsync(base.dNormed.Slice(lo, hi), stream); err != nil {
			return err
		}
		appendPos[row] = int32(base.opts.MaxSeqLen - 1)
		if out.extra[row] {
			appendPos[row] = positions[row]
			pair = true
		}
	}
	if pair {
		if err := d.advance(proposal, slots, appendPos, false); err != nil {
			return err
		}
		for row, slot := range slots {
			if out.extra[row] {
				lo, hi := row*h, (row+1)*h
				if err := d.previous.Slice(lo, hi).CopyDeviceToDeviceAsync(p.second.dNormed.Slice(lo, hi), stream); err != nil {
					return err
				}
			} else if err := p.clearPadding(slot); err != nil {
				return err
			}
		}
	}
	if err := d.remember(slots); err != nil {
		return err
	}
	return stream.Synchronize(context.Background())
}

func (p *packedM7) ForwardPair(tokens, slots, positions []int32, stopOnEOS []bool, permitSecond func() bool) ([]PackedPairOutput, bool, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.failed != nil {
		return nil, true, p.failed
	}
	if len(slots) != packedPairWidth || len(tokens) != packedPairWidth || len(stopOnEOS) != packedPairWidth ||
		!validPackedDraftSlots(slots, positions) {
		return nil, false, nil
	}
	draftPos := make([]int32, len(slots))
	var stale []int32
	for row, slot := range slots {
		pos := positions[row]
		if int(pos)+2 >= p.base.opts.MaxSeqLen-1 || tokens[row] < 0 || int(tokens[row]) >= p.base.cfg.VocabSize {
			return nil, false, nil
		}
		if !p.ready.live[slot] || p.ready.next[slot] != pos {
			if len(p.seed[slot].tokens) != int(pos) {
				return nil, false, nil
			}
			stale = append(stale, slot)
		}
		draftPos[row] = pos - 1
	}
	if len(stale) != 0 {
		if err := p.rebuild(stale); err != nil {
			return nil, true, p.fail(slots, err)
		}
	}
	if !p.ready.ready(slots, positions) {
		return nil, true, p.fail(slots, errors.New("qwen35: stale draft after rebuild"))
	}
	if err := p.draft.advance(tokens, slots, draftPos, true); err != nil {
		return nil, true, p.fail(slots, err)
	}
	if err := p.base.stream.Synchronize(context.Background()); err != nil {
		return nil, true, p.fail(slots, err)
	}
	proposal := make([]int32, len(slots))
	if err := p.draft.decoder.dOutTokens.Slice(0, len(slots)).CopyToHost(proposal); err != nil {
		return nil, true, p.fail(slots, err)
	}
	term := func(row int, token int32) bool {
		return permitSecond != nil && !permitSecond() || stopOnEOS[row] && p.isStop(token)
	}
	out, err := p.save.step(p.base, p.second, p.fp8, p.head, slots, tokens, positions, proposal, term)
	if err != nil {
		return nil, true, p.fail(slots, err)
	}
	if err := p.finish(slots, positions, proposal, out); err != nil {
		return nil, true, p.fail(slots, err)
	}
	if !p.ready.advance(slots, positions, out.extra) {
		return nil, true, p.fail(slots, errors.New("qwen35: packed draft commit left inconsistent positions"))
	}
	result := make([]PackedPairOutput, len(slots))
	for row := range result {
		result[row] = PackedPairOutput{out.first[row], out.tokens[row], out.extra[row]}
	}
	return result, true, nil
}
