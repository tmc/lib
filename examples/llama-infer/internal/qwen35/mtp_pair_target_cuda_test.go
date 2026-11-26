//go:build linux && !tpu

package qwen35

import (
	"slices"
	"strings"
	"testing"
)

func TestNativeMTPPairTargetBits(t *testing.T) {
	requireNativeMTPPair(t)
	c := mtpPairTestConfig()
	e, p := newMTPPairEngine(t, c, 2)
	testNativeMTPPairTarget(t, e, p, QuantFP8Block, QuantFP8Block, QuantBF16)
}

func TestNativeMTPNVPairTargetBits(t *testing.T) {
	requireNativeMTPPair(t)
	c := mtpPairTestConfig()
	// ModelOpt's packed widths must align with the B1 32-column vectors.
	c.IntermediateSize = 544
	c.Quant = QuantConfig{Method: "modelopt", Algo: "MIXED_PRECISION"}
	e, p := newMTPPairEngineSource(t, c, 4, mtpNVPairKernelSourceCUDA)
	p, err := p.withModelOpt(e.mod)
	invariantCheck(t, err)
	testNativeMTPPairTarget(t, e, p, QuantFP8Tensor, QuantNVFP4, QuantNVFP4)
}

func testNativeMTPPairTarget(t *testing.T, e *Engine, p mtpPairProjections, proj, mlp, head QuantFormat) {
	t.Helper()
	c := e.cfg
	f := newMTPPairBlockFixture(t, e)
	h, v := c.HiddenSize, c.VocabSize
	embedding := make([]uint16, h*v)
	for i, v := range f.values(len(embedding)) {
		embedding[i] = F32ToBF16(v)
	}
	embed := invariantAllocation[uint16](t, e.dev, len(embedding))
	invariantCheck(t, embed.CopyFromHost(embedding))
	e.weights = &GPUModelWeights{
		EmbedTokens: embed,
		Layers: []GPULayerWeights{
			f.delta(c, proj, mlp), f.attention(c, proj, mlp),
		},
		FinalNorm: f.norm(h),
		LMHead:    f.weight(QuantBF16, v, h),
	}
	t.Cleanup(func() { e.weights = nil }) // Individual fixture allocations own weights.
	invariantCheck(t, validateMTPPairWeights(c, e.weights))
	if c.Quant.Method == "modelopt" {
		a := &e.weights.Layers[0].InProjA
		format := a.Format
		a.Format = QuantFP8Tensor
		err := validateMTPPairWeights(c, e.weights)
		a.Format = format
		if err == nil || !strings.Contains(err.Error(), "DeltaNet A projection format") {
			t.Fatalf("wrong ModelOpt format accepted: %v", err)
		}
	}
	w, err := e.allocMTPPairWorkspace()
	invariantCheck(t, err)
	t.Cleanup(w.close)

	type state struct {
		conv []float32
		ssm  []byte
		k, v []uint16
	}
	cache := func() state {
		s := state{
			conv: make([]float32, e.dConvState.Len()),
			ssm:  make([]byte, e.dSSMState.Len()),
			k:    make([]uint16, e.dKCache.Len()), v: make([]uint16, e.dVCache.Len()),
		}
		invariantCheck(t, e.dConvState.CopyToHost(s.conv))
		invariantCheck(t, e.dSSMState.CopyToHost(s.ssm))
		invariantCheck(t, e.dKCache.CopyToHost(s.k))
		invariantCheck(t, e.dVCache.CopyToHost(s.v))
		return s
	}
	restore := func(s state) {
		invariantCheck(t, e.dConvState.CopyFromHost(s.conv))
		invariantCheck(t, e.dSSMState.CopyFromHost(s.ssm))
		invariantCheck(t, e.dKCache.CopyFromHost(s.k))
		invariantCheck(t, e.dVCache.CopyFromHost(s.v))
	}
	requireState := func(name string, want state) {
		t.Helper()
		got := cache()
		compareProjectionRow(t, got.conv, want.conv, 1, 0)
		if !slices.Equal(got.ssm, want.ssm) || !slices.Equal(got.k, want.k) || !slices.Equal(got.v, want.v) {
			t.Fatalf("%s target state differs from B1", name)
		}
	}

	const slot, first, known = 1, 1, 3
	b1 := func(token, pos int32) (int32, []float32, []float32) {
		result, logits, err := e.ForwardBatch([]int32{token}, []int32{slot}, []int32{pos}, true)
		invariantCheck(t, err)
		hidden := make([]float32, h)
		invariantCheck(t, e.dNormed.Slice(0, h).CopyToHost(hidden))
		return result[0], logits[0], hidden
	}
	for _, dst := range []struct {
		data []uint16
		put  func([]uint16) error
	}{
		{make([]uint16, e.dKCache.Len()), e.dKCache.CopyFromHost},
		{make([]uint16, e.dVCache.Len()), e.dVCache.CopyFromHost},
	} {
		// Use initialized, nonzero bytes past the logical cache end to
		// ensure rejection restores the original tentative row verbatim.
		for i := range dst.data {
			dst.data[i] = F32ToBF16(float32(i%17+1) / 32)
		}
		invariantCheck(t, dst.put(dst.data))
	}
	b1(7, 0) // Seed the same slot with a valid prefix and recurrent state.
	initial := cache()
	wantFirst, wantLogits0, wantHidden0 := b1(known, first)
	firstState := cache()
	wantSecond, wantLogits1, wantHidden1 := b1(wantFirst, first+1)
	acceptedState := cache()

	restore(initial)
	got, err := e.verifyMTPPairTargetLocked(p, w, slot, first, [2]int32{known, wantFirst})
	invariantCheck(t, err)
	if !slices.Equal(got, []int32{wantFirst, wantSecond}) {
		t.Fatalf("accepted target tokens %v, want [%d %d]", got, wantFirst, wantSecond)
	}
	for i, want := range []struct{ logits, hidden []float32 }{
		{wantLogits0, wantHidden0}, {wantLogits1, wantHidden1},
	} {
		logits, hidden := make([]float32, v), make([]float32, h)
		invariantCheck(t, e.dLogits.Slice(i*v, (i+1)*v).CopyToHost(logits))
		invariantCheck(t, e.dNormed.Slice(i*h, (i+1)*h).CopyToHost(hidden))
		compareProjectionRow(t, logits, want.logits, 2, i)
		compareProjectionRow(t, hidden, want.hidden, 2, i)
	}
	requireState("accepted", acceptedState)

	restore(initial)
	proposal := (wantFirst + 1) % int32(v)
	got, err = e.verifyMTPPairTargetLocked(p, w, slot, first, [2]int32{known, proposal})
	invariantCheck(t, err)
	if !slices.Equal(got, []int32{wantFirst}) {
		t.Fatalf("rejected target tokens %v, want [%d]", got, wantFirst)
	}
	requireState("rejected", firstState)
	exactLogits, exactHidden := make([]float32, v), make([]float32, h)
	invariantCheck(t, e.dLogits.Slice(0, v).CopyToHost(exactLogits))
	invariantCheck(t, e.dNormed.Slice(0, h).CopyToHost(exactHidden))
	compareProjectionRow(t, exactLogits, wantLogits0, 2, 0)
	compareProjectionRow(t, exactHidden, wantHidden0, 2, 0)
	next, logits, hidden := b1(wantFirst, first+1)
	if next != wantSecond {
		t.Fatalf("replacement token %d, want %d", next, wantSecond)
	}
	compareProjectionRow(t, logits, wantLogits1, 1, 0)
	compareProjectionRow(t, hidden, wantHidden1, 1, 0)
	requireState("replacement", acceptedState)
}
