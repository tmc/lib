//go:build linux && !tpu

package qwen35

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// m7DevicePairState holds first-wave state and the KV rows at the tentative
// offsets. Both logical waves use the same live target state.
type m7DevicePairState struct {
	conv   cuda.Slice[float32]
	ssm    cuda.Slice[byte]
	k, v   cuda.Slice[uint16]
	failed error
}

func allocM7DevicePairState(e *Engine) (_ *m7DevicePairState, err error) {
	s := new(m7DevicePairState)
	defer func() {
		if err != nil {
			s.close()
		}
	}()
	kv := e.cfg.NumKeyValueHeads * e.cfg.HeadDim
	n := e.opts.MaxBatch * e.cfg.NumFullAttnLayers() * kv
	if s.conv, err = cuda.Alloc[float32](e.dev, e.dConvState.Len()); err != nil {
		return nil, err
	}
	if s.ssm, err = cuda.Alloc[byte](e.dev, e.dSSMState.Len()); err != nil {
		return nil, err
	}
	if s.k, err = cuda.Alloc[uint16](e.dev, n); err != nil {
		return nil, err
	}
	if s.v, err = cuda.Alloc[uint16](e.dev, n); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *m7DevicePairState) close() {
	_ = s.conv.Close()
	_ = s.ssm.Close()
	_ = s.k.Close()
	_ = s.v.Close()
}

func (s *m7DevicePairState) bytes() int {
	return int(s.conv.SizeBytes() + s.ssm.SizeBytes() + s.k.SizeBytes() + s.v.SizeBytes())
}

// step mutates the live target. An error after validation invalidates the
// caller's cohort. It cannot be followed by ordinary fallback.
func (s *m7DevicePairState) step(e, p1 *Engine, fp8, head *cuda.Kernel, slots, tokens, positions, proposal []int32,
	terminal func(row int, token int32) bool,
) (_ packedPairDecision, err error) {
	if s.failed != nil {
		return packedPairDecision{}, s.failed
	}
	const batch = packedPairWidth
	if len(slots) != batch || !validPackedDraftSlots(slots, positions) || len(tokens) != batch || len(proposal) != batch {
		return packedPairDecision{}, fmt.Errorf("invalid packed target cohort")
	}
	stream := e.stream
	nLin, nFull := e.cfg.NumLinearAttnLayers(), e.cfg.NumFullAttnLayers()
	kv, seq := e.cfg.NumKeyValueHeads*e.cfg.HeadDim, e.opts.MaxSeqLen
	tentative := make([]int32, batch)
	for row, pos := range positions {
		if int(pos) >= seq-1 || tokens[row] < 0 || int(tokens[row]) >= e.cfg.VocabSize ||
			proposal[row] < 0 || int(proposal[row]) >= e.cfg.VocabSize {
			return packedPairDecision{}, fmt.Errorf("invalid packed pair position or token in row %d", row)
		}
		tentative[row] = pos + 1
	}
	copyKV := func(layer, slot int, pos int32, restore bool) error {
		row := (slot*nFull + layer) * kv
		at := (row/kv*seq + int(pos)) * kv
		for _, buffers := range [][2]cuda.Slice[uint16]{{s.k, e.dKCache}, {s.v, e.dVCache}} {
			saved, live := buffers[0].Slice(row, row+kv), buffers[1].Slice(at, at+kv)
			if restore {
				saved, live = live, saved
			}
			if err := saved.CopyDeviceToDeviceAsync(live, stream); err != nil {
				return err
			}
		}
		return nil
	}
	// Fail closed after the first enqueue. Drain before the scheduler may
	// recycle a slot; a failed drain makes this runtime unusable.
	defer func() {
		if err == nil {
			return
		}
		if drainErr := stream.Synchronize(context.Background()); drainErr != nil {
			s.failed = fmt.Errorf("packed target stream cannot be reused: %w", drainErr)
			err = errors.Join(err, s.failed)
		}
	}()
	for _, wave := range []*Engine{e, p1} {
		if err := wave.dSlotIDs.Slice(0, batch).CopyFromHostAsync(slots, stream); err != nil {
			return packedPairDecision{}, err
		}
	}
	if err := launchPackedPair(e, p1, fp8, head, tokens, proposal, positions, tentative,
		func(layer int) error {
			cw, sw := e.convSlotStride/nLin, e.ssmSlotBytes/nLin
			for _, id := range slots {
				at := int(id)*nLin + layer
				a, b := at*cw, at*sw
				if err := s.conv.Slice(a, a+cw).CopyDeviceToDeviceAsync(e.dConvState.Slice(a, a+cw), stream); err != nil {
					return err
				}
				if err := s.ssm.Slice(b, b+sw).CopyDeviceToDeviceAsync(e.dSSMState.Slice(b, b+sw), stream); err != nil {
					return err
				}
			}
			return nil
		},
		func(layer int) error {
			for row, id := range slots {
				if err := copyKV(layer, int(id), tentative[row], false); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
		return packedPairDecision{}, fmt.Errorf("launch packed target: %w", err)
	}
	first, second := make([]int32, batch), make([]int32, batch)
	if err := e.dOutTokens.Slice(0, batch).CopyToHost(first); err != nil {
		return packedPairDecision{}, err
	}
	if err := p1.dOutTokens.Slice(0, batch).CopyToHost(second); err != nil {
		return packedPairDecision{}, err
	}
	out, ok := choosePackedPair(first, second, proposal, positions, terminal)
	if !ok {
		return packedPairDecision{}, fmt.Errorf("invalid paired target result")
	}
	for row, id := range slots {
		if out.extra[row] {
			continue
		}
		slot := int(id)
		lo, hi := slot*e.convSlotStride, (slot+1)*e.convSlotStride
		if err := e.dConvState.Slice(lo, hi).CopyDeviceToDeviceAsync(s.conv.Slice(lo, hi), stream); err != nil {
			return packedPairDecision{}, err
		}
		lo, hi = slot*e.ssmSlotBytes, (slot+1)*e.ssmSlotBytes
		if err := e.dSSMState.Slice(lo, hi).CopyDeviceToDeviceAsync(s.ssm.Slice(lo, hi), stream); err != nil {
			return packedPairDecision{}, err
		}
		for layer := 0; layer < nFull; layer++ {
			if err := copyKV(layer, slot, tentative[row], true); err != nil {
				return packedPairDecision{}, err
			}
		}
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		return packedPairDecision{}, err
	}
	return out, nil
}
