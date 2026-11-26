//go:build linux && !tpu

package qwen35

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestM7PairedFP8Checkpoint(t *testing.T) {
	model := os.Getenv("QWEN35_M7_FP8_CHECKPOINT")
	if model == "" {
		t.Skip("set QWEN35_M7_FP8_CHECKPOINT inside the checkpoint GPU lease")
	}
	const slots, seq = 8, 128
	e, err := NewEngine(model, EngineOptions{MaxBatch: slots, MaxSeqLen: seq, PrefillFP8MMA: true})
	invariantCheck(t, err)
	t.Cleanup(e.Close)
	c := e.cfg
	if c.NumHiddenLayers != 64 || c.NumLinearAttnLayers() != 48 || c.NumFullAttnLayers() != 16 ||
		c.HiddenSize != 5120 || c.IntermediateSize != 17408 || c.VocabSize != 248320 ||
		c.IsMoE() || c.Quant.Method != "fp8" || c.Quant.WeightBlockSize != [2]int{128, 128} ||
		!c.AttnOutputGate || e.weights.LMHead.Format != QuantBF16 {
		t.Fatal("expected the pinned dense Qwen3.8-27B block-FP8 checkpoint")
	}
	for i := range e.weights.Layers {
		l := &e.weights.Layers[i]
		matrix := []*GPUWeight{&l.GateProj, &l.UpProj, &l.DownProj}
		if l.IsLinear {
			matrix = append(matrix, &l.InProjQKV, &l.InProjZ, &l.OutProj)
			for _, w := range []*GPUWeight{&l.InProjA, &l.InProjB} {
				if w.Format != QuantBF16 || w.Rows > 64 {
					t.Fatalf("layer %d: unexpected A/B projection format or shape", i)
				}
			}
		} else {
			matrix = append(matrix, &l.QProj, &l.KProj, &l.VProj, &l.OProj)
		}
		for _, w := range matrix {
			if w.Format != QuantFP8Block || w.Cols%128 != 0 || w.ScaleCols != w.Cols/128 {
				t.Fatalf("layer %d: unsupported packed FP8 projection", i)
			}
		}
	}

	code, err := nvrtc.Compile(KernelSourceCUDA+m7DualFP8ProbeCUDA+m7DualBF16HeadProbeCUDA,
		nvrtc.WithName("qwen35_m7_checkpoint.cu"), nvrtc.WithDeviceArch(e.dev),
		nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(e.dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })
	fp8, err := mod.Function("qwen35_m7_dual_fp8_probe")
	invariantCheck(t, err)
	head, err := mod.Function("qwen35_m7_dual_bf16_head_probe")
	invariantCheck(t, err)

	// Known tails make every rejected write and idle slot observable.
	invariantCheck(t, e.dKCache.MemsetAsync(0, e.stream))
	invariantCheck(t, e.dVCache.MemsetAsync(0, e.stream))
	invariantCheck(t, e.stream.Synchronize(context.Background()))
	slotIDs := []int32{5, 3, 0, 7, 6, 1, 2}
	lengths := []int32{37, 42, 39, 40, 36, 41, 42}
	prompts := make([][]int32, len(lengths))
	for row, n := range lengths {
		prompts[row] = make([]int32, n)
		for i := range prompts[row] {
			prompts[row][i] = int32((3137*i + 5219*row + 9271) % c.VocabSize)
		}
	}
	first, err := e.PrefillBatch(slotIDs, prompts)
	invariantCheck(t, err)
	invariantCheck(t, e.dSlotIDs.Slice(0, len(slotIDs)).CopyFromHost(slotIDs))

	// Both phases share the one device state bank. The second logical
	// wave needs its own activations and logits, not duplicated history.
	p1 := &Engine{dev: e.dev, stream: e.stream, cfg: c, opts: e.opts, weights: e.weights, k: e.k,
		convSlotStride: e.convSlotStride, ssmSlotBytes: e.ssmSlotBytes,
		dConvState: e.dConvState, dSSMState: e.dSSMState, dKCache: e.dKCache, dVCache: e.dVCache}
	scratch := m7CheckpointScratch(t, p1, e)
	invariantCheck(t, p1.dSlotIDs.Slice(0, len(slotIDs)).CopyFromHost(slotIDs))
	t.Logf("model weights=%d bytes; second decode scratch=%d bytes; single shared state bank; prefill tokens=277 slots=7; vocab=%d",
		e.GPUWeightBytes(), scratch, c.VocabSize)
	testM7CheckpointBounded(t, e, p1, fp8, head, slotIDs, first, lengths)
}

type m7CheckpointState struct {
	conv []float32
	ssm  []byte
	k, v []uint16
}

func m7ReadCheckpointState(t *testing.T, e *Engine) m7CheckpointState {
	t.Helper()
	return m7CheckpointState{m7HybridRead(t, e.dConvState), m7HybridRead(t, e.dSSMState),
		m7HybridRead(t, e.dKCache), m7HybridRead(t, e.dVCache)}
}

func (s m7CheckpointState) upload(t *testing.T, e *Engine) {
	t.Helper()
	invariantCheck(t, e.dConvState.CopyFromHost(s.conv))
	invariantCheck(t, e.dSSMState.CopyFromHost(s.ssm))
	invariantCheck(t, e.dKCache.CopyFromHost(s.k))
	invariantCheck(t, e.dVCache.CopyFromHost(s.v))
}

func m7CompareCheckpointBits(t *testing.T, phase string, a, b []float32) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%s: length %d, want %d", phase, len(a), len(b))
	}
	for i, v := range a {
		if math.Float32bits(v) != math.Float32bits(b[i]) {
			t.Fatalf("%s[%d]: %08x vs %08x", phase, i, math.Float32bits(v), math.Float32bits(b[i]))
		}
	}
}

func (s m7CheckpointState) require(t *testing.T, phase string, want m7CheckpointState) {
	t.Helper()
	m7CompareCheckpointBits(t, phase+" convolution", s.conv, want.conv)
	if !slices.Equal(s.ssm, want.ssm) || !slices.Equal(s.k, want.k) || !slices.Equal(s.v, want.v) {
		t.Fatalf("%s: BF16 recurrence or KV differs", phase)
	}
}

func testM7CheckpointBounded(t *testing.T, e, p1 *Engine, fp8, head *cuda.Kernel, slots, first, pos0 []int32) {
	runM7CheckpointPair(t, e, p1, fp8, head, slots, first, pos0, nil)
}

type m7CheckpointOutcome struct {
	tokens, positions []int32
	accepted          [7]bool
	attempt, ordinary time.Duration
}

func runM7CheckpointPair(t *testing.T, e, p1 *Engine, fp8, head *cuda.Kernel, slots, first, pos0, proposal []int32) m7CheckpointOutcome {

	t.Helper()
	const batch = 7
	stream := e.stream
	c := e.cfg
	nLin, nFull, kv := c.NumLinearAttnLayers(), c.NumFullAttnLayers(), c.NumKeyValueHeads*c.HeadDim
	seq, h, vocab := e.opts.MaxSeqLen, c.HiddenSize, c.VocabSize
	pos1 := make([]int32, batch)
	for row, pos := range pos0 {
		pos1[row] = pos + 1
	}
	type output struct {
		logits, hidden []float32
		next           []int32
	}
	readOutput := func(k *Engine) output {
		return output{m7HybridRead(t, k.dLogits.Slice(0, batch*vocab)), m7HybridRead(t, k.dNormed.Slice(0, batch*h)),
			m7HybridRead(t, k.dOutTokens.Slice(0, batch))}
	}
	checkOutput := func(phase string, got, want output) {
		t.Helper()
		m7CompareCheckpointBits(t, phase+" logits", got.logits, want.logits)
		m7CompareCheckpointBits(t, phase+" hidden", got.hidden, want.hidden)
		if !slices.Equal(got.next, want.next) {
			t.Fatalf("%s: greedy decisions differ", phase)
		}
	}
	var ordinaryTime time.Duration
	ordinary := func(tokens, positions []int32) output {
		start := time.Now()
		invariantCheck(t, e.dTokenIDs.Slice(0, batch).CopyFromHostAsync(tokens, stream))
		invariantCheck(t, e.dPosIDs.Slice(0, batch).CopyFromHostAsync(positions, stream))
		invariantCheck(t, e.launchForwardGraphBody(batch))
		invariantCheck(t, stream.Synchronize(context.Background()))
		next := m7HybridRead(t, e.dOutTokens.Slice(0, batch))
		ordinaryTime = time.Since(start)
		return output{m7HybridRead(t, e.dLogits.Slice(0, batch*vocab)), m7HybridRead(t, e.dNormed.Slice(0, batch*h)), next}
	}

	initial := m7ReadCheckpointState(t, e)
	wantOut0 := ordinary(first, pos0)
	baseTime := ordinaryTime
	want0 := m7ReadCheckpointState(t, e)
	proposed := proposal
	if proposed == nil {
		proposed = slices.Clone(wantOut0.next)
		for _, row := range []int{1, 2, 4, 5} {
			proposed[row] = (proposed[row] + 1) % int32(vocab)
		}
	}
	var accepted [batch]bool
	for row := range proposed {
		accepted[row] = proposed[row] == wantOut0.next[row]
	}
	wantOut1 := ordinary(proposed, pos1)
	want1 := m7ReadCheckpointState(t, e)
	initial.upload(t, e)

	// The initial host slices become the candidate first-step state.
	// Capture each entire layer before its shared bank advances, including
	// idle slots, cached prefixes and rows the tentative wave may overwrite.
	got0 := initial
	startPair := time.Now()
	pairedM7Hybrid(t, e, p1, fp8, head, first, proposed, pos0, pos1,
		func(layer int) {
			invariantCheck(t, stream.Synchronize(context.Background()))
			cw, sw := e.convSlotStride/nLin, e.ssmSlotBytes/nLin
			for slot := range e.opts.MaxBatch {
				co, so := (slot*nLin+layer)*cw, (slot*nLin+layer)*sw
				invariantCheck(t, e.dConvState.Slice(co, co+cw).CopyToHost(got0.conv[co:co+cw]))
				invariantCheck(t, e.dSSMState.Slice(so, so+sw).CopyToHost(got0.ssm[so:so+sw]))
			}
		},
		func(layer int) {
			invariantCheck(t, stream.Synchronize(context.Background()))
			for slot := range e.opts.MaxBatch {
				i := (slot*nFull + layer) * seq * kv
				j := i + seq*kv
				invariantCheck(t, e.dKCache.Slice(i, j).CopyToHost(got0.k[i:j]))
				invariantCheck(t, e.dVCache.Slice(i, j).CopyToHost(got0.v[i:j]))
			}
		},
	)
	pairTime := time.Since(startPair)
	gotOut0, gotOut1 := readOutput(e), readOutput(p1)
	checkOutput("first wave", gotOut0, wantOut0)
	checkOutput("second wave", gotOut1, wantOut1)
	got0.require(t, "first wave", want0)
	m7ReadCheckpointState(t, e).require(t, "second wave", want1)

	positions, tokens := slices.Clone(pos1), slices.Clone(wantOut0.next)
	var rollbackTime time.Duration
	for row, id := range slots {
		slot := int(id)
		if keep := gotOut0.next[row] == proposed[row]; keep != accepted[row] {
			t.Fatalf("slot %d: unexpected draft match %t", slot, keep)
		}
		cs, ce := slot*e.convSlotStride, (slot+1)*e.convSlotStride
		ss, se := slot*e.ssmSlotBytes, (slot+1)*e.ssmSlotBytes
		if slices.Equal(want0.conv[cs:ce], want1.conv[cs:ce]) || slices.Equal(want0.ssm[ss:se], want1.ssm[ss:se]) {
			t.Fatalf("slot %d: recurrent fixture cannot distinguish second wave", slot)
		}
		if accepted[row] {
			positions[row]++
			tokens[row] = wantOut1.next[row]
			copy(want0.conv[cs:ce], want1.conv[cs:ce])
			copy(want0.ssm[ss:se], want1.ssm[ss:se])
		} else {
			started := time.Now()
			invariantCheck(t, e.dConvState.Slice(cs, ce).CopyFromHost(got0.conv[cs:ce]))
			invariantCheck(t, e.dSSMState.Slice(ss, se).CopyFromHost(got0.ssm[ss:se]))
			rollbackTime += time.Since(started)
		}
		for layer := 0; layer < nFull; layer++ {
			k := ((slot*nFull+layer)*seq + int(pos1[row])) * kv
			if slices.Equal(want0.k[k:k+kv], want1.k[k:k+kv]) || slices.Equal(want0.v[k:k+kv], want1.v[k:k+kv]) {
				t.Fatalf("slot %d layer %d: KV fixture cannot distinguish tentative write", slot, layer)
			}
			if accepted[row] {
				copy(want0.k[k:k+kv], want1.k[k:k+kv])
				copy(want0.v[k:k+kv], want1.v[k:k+kv])
			} else {
				started := time.Now()
				invariantCheck(t, e.dKCache.Slice(k, k+kv).CopyFromHost(got0.k[k:k+kv]))
				invariantCheck(t, e.dVCache.Slice(k, k+kv).CopyFromHost(got0.v[k:k+kv]))
				rollbackTime += time.Since(started)
			}
		}
	}
	m7ReadCheckpointState(t, e).require(t, "mixed commit", want0)
	out := m7CheckpointOutcome{tokens, positions, accepted, pairTime + rollbackTime, baseTime}
	if proposal != nil {
		return out
	}
	gotThird := ordinary(tokens, positions)
	gotThirdState := m7ReadCheckpointState(t, e)
	want0.upload(t, e)
	wantThird := ordinary(tokens, positions)
	checkOutput("mixed continuation", gotThird, wantThird)
	gotThirdState.require(t, "mixed continuation", m7ReadCheckpointState(t, e))
	t.Log("packed M7: bitwise full vocabulary, two target waves, three accepts/four rejects and third continuation")
	return out
}

// m7CheckpointScratch duplicates only transient decode scratch, without model
// weights, KV, recurrent state, or any prefill buffers.
func m7CheckpointScratch(t *testing.T, r, e *Engine) int {
	t.Helper()
	var total int
	for _, p := range []struct{ dst, src *cuda.Slice[float32] }{
		{&r.dHidden, &e.dHidden}, {&r.dNormed, &e.dNormed}, {&r.dMixOut, &e.dMixOut},
		{&r.dQKV, &e.dQKV}, {&r.dZ, &e.dZ}, {&r.dA, &e.dA}, {&r.dB, &e.dB},
		{&r.dGDNOut, &e.dGDNOut}, {&r.dQ, &e.dQ}, {&r.dGate, &e.dGate},
		{&r.dK, &e.dK}, {&r.dV, &e.dV}, {&r.dAttnOut, &e.dAttnOut},
		{&r.dMLPGate, &e.dMLPGate}, {&r.dMLPUp, &e.dMLPUp}, {&r.dLogits, &e.dLogits},
	} {
		*p.dst = invariantAllocation[float32](t, r.dev, p.src.Len())
		total += 4 * p.src.Len()
	}
	for _, p := range []struct{ dst, src *cuda.Slice[int32] }{
		{&r.dTokenIDs, &e.dTokenIDs}, {&r.dSlotIDs, &e.dSlotIDs}, {&r.dPosIDs, &e.dPosIDs}, {&r.dOutTokens, &e.dOutTokens},
	} {
		*p.dst = invariantAllocation[int32](t, r.dev, p.src.Len())
		total += 4 * p.src.Len()
	}
	r.dXF16 = invariantAllocation[uint16](t, r.dev, e.dXF16.Len())
	return total + 2*e.dXF16.Len()
}
