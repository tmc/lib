//go:build !darwin && !tpu

package qwen35

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// mtpPairDeltaState records the state of one slot/layer after the known
// token and before the tentative one. Its buffers are owned by the caller.
type mtpPairDeltaState struct {
	conv, savedConv cuda.Slice[float32]
	ssm, savedSSM   cuda.Slice[byte]
}

func (s mtpPairDeltaState) save(stream *cuda.Stream) error {
	if err := s.savedConv.CopyDeviceToDeviceAsync(s.conv, stream); err != nil {
		return err
	}
	return s.savedSSM.CopyDeviceToDeviceAsync(s.ssm, stream)
}

func (s mtpPairDeltaState) reject(stream *cuda.Stream) error {
	if err := s.conv.CopyDeviceToDeviceAsync(s.savedConv, stream); err != nil {
		return err
	}
	return s.ssm.CopyDeviceToDeviceAsync(s.savedSSM, stream)
}

// launchMTPPairDelta runs one dense DeltaNet target block. The two rows
// share linear weight loads, but execute the ordinary B1 convolution and
// recurrence in token order on the same stream. The caller decides whether
// to restore the known token's state before advancing the request.
func (e *Engine) launchMTPPairDelta(p mtpPairProjections, lw *GPULayerWeights, layer int, slot int32,
	savedConv cuda.Slice[float32], savedSSM cuda.Slice[byte],
) (mtpPairDeltaState, error) {
	var state mtpPairDeltaState
	c := e.cfg
	n := c.NumLinearAttnLayers()
	if lw == nil || !lw.IsLinear || lw.MoE != nil || c.LinearConvKernelDim != 4 ||
		c.LinearKeyHeadDim != 128 || c.LinearValueHeadDim != 128 ||
		e.dTokenIDs.Len() < 2 || layer < 0 || layer >= n || slot < 0 || int(slot) >= e.opts.MaxBatch {
		return state, fmt.Errorf("qwen35: invalid DeltaNet MTP pair")
	}
	convWidth := e.convSlotStride / n
	ssmWidth := e.ssmSlotBytes / n
	if savedConv.Len() != convWidth || savedSSM.Len() != ssmWidth {
		return state, fmt.Errorf("qwen35: invalid DeltaNet MTP state buffers")
	}
	index := int(slot)*n + layer
	state.conv = e.dConvState.Slice(index*convWidth, (index+1)*convWidth)
	state.ssm = e.dSSMState.Slice(index*ssmWidth, (index+1)*ssmWidth)
	state.savedConv, state.savedSSM = savedConv, savedSSM
	if err := e.dSlotIDs.Slice(0, 1).CopyFromHostAsync([]int32{slot}, e.stream); err != nil {
		return mtpPairDeltaState{}, err
	}
	if err := e.launchMTPPairNorm(lw.InputNorm); err != nil {
		return mtpPairDeltaState{}, err
	}
	for _, proj := range []struct {
		weight *GPUWeight
		out    cuda.Slice[float32]
	}{
		{&lw.InProjQKV, e.dQKV}, {&lw.InProjZ, e.dZ}, {&lw.InProjA, e.dA}, {&lw.InProjB, e.dB},
	} {
		if err := p.project(e.stream, proj.weight, e.dNormed, proj.out); err != nil {
			return mtpPairDeltaState{}, err
		}
	}
	vectors, scalars, qkvWidth := c.LinearValueDim(), c.LinearNumValueHeads, c.LinearConvDim()
	step := func(row int) error {
		return e.launchDecodeDeltaState(lw, 1, n, layer, e.dSlotIDs,
			e.dQKV.Slice(row*qkvWidth, (row+1)*qkvWidth),
			e.dZ.Slice(row*vectors, (row+1)*vectors),
			e.dA.Slice(row*scalars, (row+1)*scalars),
			e.dB.Slice(row*scalars, (row+1)*scalars),
			e.dGDNOut.Slice(row*vectors, (row+1)*vectors),
		)
	}
	if err := step(0); err != nil {
		return mtpPairDeltaState{}, err
	}
	if err := state.save(e.stream); err != nil {
		return mtpPairDeltaState{}, err
	}
	if err := step(1); err != nil {
		return state, err
	}
	if err := p.project(e.stream, &lw.OutProj, e.dGDNOut, e.dMixOut); err != nil {
		return state, err
	}
	if err := e.launchMTPPairMLP(p, lw); err != nil {
		return state, err
	}
	return state, nil
}
