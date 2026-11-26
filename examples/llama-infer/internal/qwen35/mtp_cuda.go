//go:build !darwin && !tpu

package qwen35

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

type cudaMTP struct {
	fusion                    GPUWeight
	embeddingNorm, hiddenNorm cuda.Slice[float32]
	finalNorm                 cuda.Slice[float32]
	layer                     GPULayerWeights
	k, v                      cuda.Slice[uint16]
	concat, previous          cuda.Slice[float32]
	savedConv                 cuda.Slice[float32]
	savedSSM                  cuda.Slice[byte]
	savedK, savedV            cuda.Slice[uint16]
	totalBytes                int64
	next                      int32 // absolute target position; -1 until prefilled
}

func validateCUDAOptionsMTP(c *Config, opts EngineOptions) error {
	blockFP8 := c.Quant.Method == "fp8" && c.Quant.WeightBlockSize == [2]int{128, 128}
	nvfp4 := c.Quant.Method == "modelopt" &&
		(c.Quant.Algo == "NVFP4" || c.Quant.Algo == "MIXED_PRECISION")
	if opts.MaxBatch != 1 || opts.ExactReplay || opts.BatchInvariant ||
		c.MTPNumHiddenLayers != 1 || c.IsMoE() || (!blockFP8 && !nvfp4) ||
		!c.AttnOutputGate || c.HeadDim != 256 ||
		c.LinearKeyHeadDim != 128 || c.LinearValueHeadDim != 128 || c.LinearConvKernelDim != 4 ||
		c.NumFullAttnLayers() == 0 || opts.MaxSeqLen > c.MaxPositionEmbeddings {
		return fmt.Errorf("qwen35: MTP requires one slot, a dense block-FP8 or NVFP4 checkpoint with an embedded draft, and exact modes off")
	}
	return nil
}

func (e *Engine) loadCUDAMTP(modelDir string) (_ *cudaMTP, err error) {
	cpu, err := LoadCPUMTP(modelDir)
	if err != nil {
		return nil, err
	}
	m := &cudaMTP{next: -1}
	defer func() {
		if err != nil {
			m.close()
		}
	}()
	for _, p := range []struct {
		src *CPUWeight
		dst *GPUWeight
	}{
		{cpu.fusion, &m.fusion},
		{cpu.layer.QProj, &m.layer.QProj}, {cpu.layer.KProj, &m.layer.KProj},
		{cpu.layer.VProj, &m.layer.VProj}, {cpu.layer.OProj, &m.layer.OProj},
		{cpu.layer.GateProj, &m.layer.GateProj}, {cpu.layer.UpProj, &m.layer.UpProj},
		{cpu.layer.DownProj, &m.layer.DownProj},
	} {
		p.dst.Format, p.dst.Rows, p.dst.Cols = p.src.Format, p.src.Rows, p.src.Cols
		if err := uploadMTPWeight(e.dev, &p.dst.Data, p.src.Data); err != nil {
			return nil, err
		}
		if p.src.Format == QuantFP8Block {
			p.dst.ScaleCols = ceilDiv(p.src.Cols, 128)
			if err := uploadMTPWeight(e.dev, &p.dst.BlockScales, p.src.BlockScales); err != nil {
				return nil, err
			}
		}
		m.totalBytes += p.dst.Bytes()
	}
	for _, norm := range []struct {
		src []float32
		dst *cuda.Slice[float32]
	}{
		{cpu.embedNorm, &m.embeddingNorm}, {cpu.hiddenNorm, &m.hiddenNorm},
		{cpu.finalNorm, &m.finalNorm},
		{cpu.layer.InputNorm, &m.layer.InputNorm}, {cpu.layer.PostNorm, &m.layer.PostNorm},
		{cpu.layer.QNorm, &m.layer.QNorm}, {cpu.layer.KNorm, &m.layer.KNorm},
	} {
		if err := uploadMTPWeight(e.dev, norm.dst, norm.src); err != nil {
			return nil, err
		}
		m.totalBytes += int64(norm.dst.SizeBytes())
	}
	width := e.cfg.NumKeyValueHeads * e.cfg.HeadDim
	for _, dst := range []*cuda.Slice[uint16]{&m.k, &m.v} {
		*dst, err = cuda.Alloc[uint16](e.dev, e.opts.MaxSeqLen*width)
		if err != nil {
			return nil, err
		}
	}
	for _, dst := range []*cuda.Slice[uint16]{&m.savedK, &m.savedV} {
		*dst, err = cuda.Alloc[uint16](e.dev, e.cfg.NumFullAttnLayers()*width)
		if err != nil {
			return nil, err
		}
	}
	if m.concat, err = cuda.Alloc[float32](e.dev, 2*e.cfg.HiddenSize); err != nil {
		return nil, err
	}
	if m.previous, err = cuda.Alloc[float32](e.dev, e.cfg.HiddenSize); err != nil {
		return nil, err
	}
	if m.savedConv, err = cuda.Alloc[float32](e.dev, e.convSlotStride); err != nil {
		return nil, err
	}
	if m.savedSSM, err = cuda.Alloc[byte](e.dev, e.ssmSlotBytes); err != nil {
		return nil, err
	}
	return m, nil
}

func uploadMTPWeight[T byte | float32](dev *cuda.Device, dst *cuda.Slice[T], src []T) error {
	buf, err := cuda.Alloc[T](dev, len(src))
	if err != nil {
		return err
	}
	*dst = buf
	return buf.CopyFromHost(src)
}

func (m *cudaMTP) close() {
	if m == nil {
		return
	}
	for _, w := range []*GPUWeight{
		&m.fusion, &m.layer.QProj, &m.layer.KProj, &m.layer.VProj, &m.layer.OProj,
		&m.layer.GateProj, &m.layer.UpProj, &m.layer.DownProj,
	} {
		w.Close()
	}
	for _, buf := range []cuda.Slice[float32]{
		m.embeddingNorm, m.hiddenNorm, m.finalNorm, m.layer.InputNorm, m.layer.PostNorm,
		m.layer.QNorm, m.layer.KNorm, m.concat, m.previous, m.savedConv,
	} {
		_ = buf.Close()
	}
	for _, buf := range []cuda.Slice[uint16]{m.k, m.v, m.savedK, m.savedV} {
		_ = buf.Close()
	}
	_ = m.savedSSM.Close()
}

func (e *Engine) mtpNorm(in, gains, out cuda.Slice[float32]) error {
	return e.k.rmsnormGemma.Grid(1, 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		in.Ptr(), gains.Ptr(), out.Ptr(), int32(e.cfg.HiddenSize), e.cfg.RMSNormEps,
	)
}

func (e *Engine) saveMTPTargetHidden() error {
	return e.mtp.previous.CopyDeviceToDeviceAsync(e.dNormed.Slice(0, e.cfg.HiddenSize), e.stream)
}

func (e *Engine) seedMTPChunk(tokens []int32, start int) error {
	for i, token := range tokens {
		pos := start + i
		if pos != 0 {
			if _, err := e.runMTPLocked(token, int32(pos-1), false); err != nil {
				return err
			}
		}
		h := e.cfg.HiddenSize
		if err := e.mtpNorm(e.dPrefillHidden.Slice(i*h, (i+1)*h), e.weights.FinalNorm, e.mtp.previous); err != nil {
			return err
		}
	}
	return nil
}

// runMTPLocked appends an aligned embedding/target pair at draftPos. All
// scratch except the draft K/V is borrowed from the target under its lock.
func (e *Engine) runMTPLocked(token, draftPos int32, predict bool) (int32, error) {
	m := e.mtp
	h := e.cfg.HiddenSize
	for _, in := range []struct {
		buf cuda.Slice[int32]
		val int32
	}{
		{e.dTokenIDs, token}, {e.dSlotIDs, 0}, {e.dPosIDs, draftPos},
	} {
		if err := in.buf.CopyFromHostAsync([]int32{in.val}, e.stream); err != nil {
			return 0, err
		}
	}
	if err := e.k.embedGather.Grid(uint32((h+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.weights.EmbedTokens.Ptr(), e.dTokenIDs.Ptr(), e.dHidden.Ptr(), int32(h), int32(1),
	); err != nil {
		return 0, err
	}
	if err := e.mtpNorm(e.dHidden, m.embeddingNorm, m.concat.Slice(0, h)); err != nil {
		return 0, err
	}
	if err := e.mtpNorm(m.previous, m.hiddenNorm, m.concat.Slice(h, 2*h)); err != nil {
		return 0, err
	}
	if err := e.launchLinearB1(&m.fusion, m.concat, e.dHidden); err != nil {
		return 0, err
	}
	if err := e.mtpNorm(e.dHidden, m.layer.InputNorm, e.dNormed); err != nil {
		return 0, err
	}
	// The draft needs only the new KV row when it is seeding or recording
	// an already-verified token.
	if !predict {
		return 0, e.launchDecodeQKV(&m.layer, 1, 1, 0, m.k, m.v)
	}
	if err := e.launchDecodeAttention(&m.layer, 1, 1, 0, m.k, m.v); err != nil {
		return 0, err
	}
	if err := e.k.residualAdd.Grid(uint32((h+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dHidden.Ptr(), e.dMixOut.Ptr(), int32(h),
	); err != nil {
		return 0, err
	}
	if err := e.launchDecodeMLP(&m.layer, 1); err != nil {
		return 0, err
	}
	if err := e.mtpNorm(e.dHidden, m.finalNorm, e.dNormed); err != nil {
		return 0, err
	}
	if err := e.launchDecodeLMHead(1); err != nil {
		return 0, err
	}
	if err := e.k.argmax.Grid(1, 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dLogits.Ptr(), e.dOutTokens.Ptr(), int32(e.cfg.VocabSize),
	); err != nil {
		return 0, err
	}
	var out [1]int32
	if err := e.dOutTokens.CopyToHostAsync(out[:], e.stream); err != nil {
		return 0, err
	}
	if err := e.stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}
	return out[0], nil
}

// mtpTargetState copies only state changed by a target decode at pos. The
// copies and verify step use the same stream.
func (e *Engine) mtpTargetState(pos int, restore bool) error {
	m := e.mtp
	if err := copyMTPState(e.stream, m.savedConv, e.dConvState, restore); err != nil {
		return err
	}
	if err := copyMTPState(e.stream, m.savedSSM, e.dSSMState, restore); err != nil {
		return err
	}
	width := e.cfg.NumKeyValueHeads * e.cfg.HeadDim
	for layer := range e.cfg.NumFullAttnLayers() {
		start := (layer*e.opts.MaxSeqLen + pos) * width
		off := layer * width
		if err := copyMTPState(e.stream, m.savedK.Slice(off, off+width), e.dKCache.Slice(start, start+width), restore); err != nil {
			return err
		}
		if err := copyMTPState(e.stream, m.savedV.Slice(off, off+width), e.dVCache.Slice(start, start+width), restore); err != nil {
			return err
		}
	}
	return nil
}

func copyMTPState[T byte | uint16 | float32](stream *cuda.Stream, saved, state cuda.Slice[T], restore bool) error {
	if state.Len() == 0 {
		return nil
	}
	if restore {
		return state.CopyDeviceToDeviceAsync(saved, stream)
	}
	return saved.CopyDeviceToDeviceAsync(state, stream)
}

// ForwardMTP consumes the previous output token at position and returns
// one or two exact target tokens. When allowPair is false only one token
// is returned. Prefill or ResetSlot invalidates any earlier request state.
func (e *Engine) ForwardMTP(token, slot, position int32, allowPair bool) ([]int32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.mtp == nil || slot != 0 || position <= 0 || int(position) >= e.opts.MaxSeqLen ||
		position != e.mtp.next || token < 0 || int(token) >= e.cfg.VocabSize {
		return nil, fmt.Errorf("qwen35: invalid MTP option, slot, token, or position")
	}
	m := e.mtp
	// The caller must prefill again if any in-flight CUDA step errors.
	m.next = -1
	pair := allowPair && int(position)+1 < e.opts.MaxSeqLen
	guess, err := e.runMTPLocked(token, position-1, pair)
	if err != nil {
		return nil, err
	}
	once, _, err := e.forwardBatchLocked([]int32{token}, []int32{slot}, []int32{position}, false)
	if err != nil {
		return nil, err
	}
	if err := e.saveMTPTargetHidden(); err != nil {
		return nil, err
	}
	var twice []int32
	if pair {
		if err := e.mtpTargetState(int(position+1), false); err != nil {
			return nil, err
		}
		candidate, _, err := e.forwardBatchLocked([]int32{guess}, []int32{slot}, []int32{position + 1}, false)
		if err != nil {
			return nil, err
		}
		if guess == once[0] {
			h := e.cfg.HiddenSize
			// Keep the candidate's hidden row across draft scratch reuse.
			hidden := e.dPrefillNormed.Slice(0, h)
			if err := hidden.CopyDeviceToDeviceAsync(e.dNormed.Slice(0, h), e.stream); err != nil {
				return nil, err
			}
			if _, err := e.runMTPLocked(guess, position, false); err != nil {
				return nil, err
			}
			if err := m.previous.CopyDeviceToDeviceAsync(hidden, e.stream); err != nil {
				return nil, err
			}
			twice = candidate
		} else if err := e.mtpTargetState(int(position+1), true); err != nil {
			return nil, err
		}
	}
	if err := e.stream.Synchronize(context.Background()); err != nil {
		return nil, err
	}
	m.next = position + 1
	if len(twice) != 0 {
		m.next++
		return append(once, twice[0]), nil
	}
	return once, nil
}
