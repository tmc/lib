//go:build linux && !tpu

package qwen35

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
)

type invariantState struct {
	conv []float32
	ssm  []byte
	k, v []uint16
}

func snapshotInvariantState(t *testing.T, e *Engine, slot, positions int) invariantState {
	t.Helper()
	invariantCheck(t, e.stream.Synchronize(context.Background()))
	s := invariantState{
		conv: make([]float32, e.convSlotStride),
		ssm:  make([]byte, e.ssmSlotBytes),
	}
	invariantCheck(t, e.dConvState.Slice(slot*len(s.conv), (slot+1)*len(s.conv)).CopyToHost(s.conv))
	invariantCheck(t, e.dSSMState.Slice(slot*len(s.ssm), (slot+1)*len(s.ssm)).CopyToHost(s.ssm))
	c := e.cfg
	layers := c.NumFullAttnLayers()
	headWidth := c.NumKeyValueHeads * c.HeadDim
	layerStride := e.opts.MaxSeqLen * headWidth
	live := positions * headWidth
	s.k, s.v = make([]uint16, layers*live), make([]uint16, layers*live)
	for layer := range layers {
		start := (slot*layers + layer) * layerStride
		invariantCheck(t, e.dKCache.Slice(start, start+live).CopyToHost(s.k[layer*live:(layer+1)*live]))
		invariantCheck(t, e.dVCache.Slice(start, start+live).CopyToHost(s.v[layer*live:(layer+1)*live]))
	}
	return s
}

func compareInvariantFloats(t *testing.T, name string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: got %d values, want %d", name, len(got), len(want))
	}
	for i := range want {
		g, w := math.Float32bits(got[i]), math.Float32bits(want[i])
		if g != w {
			t.Fatalf("%s[%d] = %08x, want %08x", name, i, g, w)
		}
	}
}

func compareInvariantState(t *testing.T, name string, got, want invariantState) {
	t.Helper()
	compareInvariantFloats(t, name+" conv", got.conv, want.conv)
	ssm := bytes.Equal(got.ssm, want.ssm)
	k := slices.Equal(got.k, want.k)
	v := slices.Equal(got.v, want.v)
	if !ssm || !k || !v {
		t.Fatalf("%s: state differs (ssm=%t k=%t v=%t)", name, ssm, k, v)
	}
}

type invariantRoute struct {
	logits, weights []float32
	experts         []int32
}

func snapshotInvariantRoute(t *testing.T, e *Engine, row int) invariantRoute {
	t.Helper()
	if !e.cfg.IsMoE() {
		return invariantRoute{}
	}
	invariantCheck(t, e.stream.Synchronize(context.Background()))
	n, top := e.cfg.NumExperts, e.cfg.ExpertsPerToken
	r := invariantRoute{
		logits:  make([]float32, n),
		weights: make([]float32, top),
		experts: make([]int32, top),
	}
	invariantCheck(t, e.moe.router.Slice(row*n, (row+1)*n).CopyToHost(r.logits))
	invariantCheck(t, e.moe.weights.Slice(row*top, (row+1)*top).CopyToHost(r.weights))
	invariantCheck(t, e.moe.experts.Slice(row*top, (row+1)*top).CopyToHost(r.experts))
	return r
}

func compareInvariantRoute(t *testing.T, got, want invariantRoute) {
	t.Helper()
	compareInvariantFloats(t, "router logits", got.logits, want.logits)
	compareInvariantFloats(t, "route weights", got.weights, want.weights)
	if !slices.Equal(got.experts, want.experts) {
		t.Fatalf("route expert IDs %v, want %v", got.experts, want.experts)
	}
}

func prefillInvariantSplit(t *testing.T, e *Engine, prompt, other []int32, cut int) {
	t.Helper()
	e.mu.Lock()
	defer e.mu.Unlock()
	invariantCheck(t, e.resetSlotLocked(1))
	invariantCheck(t, e.resetSlotLocked(2))
	// Put the tested prompt after unrelated rows in the first packed call
	// and before unrelated rows in the second. Leave another live slot.
	first := append(slices.Clone(other[:7]), prompt[:cut]...)
	invariantCheck(t, e.runPrefillSegmentsLocked(first, []prefillSeg{
		{slot: 2, length: 7},
		{slot: 1, offset: 7, length: cut},
	}))
	tail := prompt[cut:]
	second := append(slices.Clone(tail), other[7:]...)
	invariantCheck(t, e.runPrefillSegmentsLocked(second, []prefillSeg{
		{slot: 1, length: len(tail), startPos: cut},
		{slot: 2, offset: len(tail), length: len(other) - 7, startPos: 7},
	}))
}

// TestBatchInvariantContinuationBits compares identical prefix states after
// packed segment cuts and the logits after teacher-forced decode. Set the
// model directory only for an admitted GPU lease.
func TestBatchInvariantContinuationBits(t *testing.T) {
	model := os.Getenv("QWEN35_INVARIANT_MODEL")
	if model == "" {
		t.Skip("set QWEN35_INVARIANT_MODEL inside the GPU lease")
	}
	e, err := NewEngine(model, EngineOptions{
		MaxBatch: 3, MaxSeqLen: 192, BatchInvariant: true, UseCUDAGraph: true,
	})
	invariantCheck(t, err)
	defer e.Close()

	prompt := make([]int32, 131)
	other := make([]int32, 13)
	for i := range prompt {
		prompt[i] = int32((3137*i + 9271) % e.cfg.VocabSize)
	}
	for i := range other {
		other[i] = int32((9967*i + 1973) % e.cfg.VocabSize)
	}
	_, _, err = e.Prefill(0, prompt, false)
	invariantCheck(t, err)
	wantState := snapshotInvariantState(t, e, 0, len(prompt))
	wantRoute := snapshotInvariantRoute(t, e, len(prompt)-1)

	invariantCheck(t, e.ResetSlot(1))
	for pos := range prompt {
		_, _, err := e.ForwardBatch(prompt[pos:pos+1], []int32{1}, []int32{int32(pos)}, false)
		invariantCheck(t, err)
	}
	compareInvariantState(t, "one-token prefix", snapshotInvariantState(t, e, 1, len(prompt)), wantState)
	compareInvariantRoute(t, snapshotInvariantRoute(t, e, 0), wantRoute)

	teachers := []int32{123, 456, 789}
	wantLogits := make([][]float32, len(teachers))
	wantTokens := make([]int32, len(teachers))
	wantRoutes := make([]invariantRoute, len(teachers))
	for i, token := range teachers {
		tokens, logits, err := e.ForwardBatch([]int32{token}, []int32{0}, []int32{int32(len(prompt) + i)}, true)
		invariantCheck(t, err)
		wantLogits[i], wantTokens[i] = logits[0], tokens[0]
		wantRoutes[i] = snapshotInvariantRoute(t, e, 0)
	}

	for _, cut := range []int{1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 127, 128, 129} {
		prefillInvariantSplit(t, e, prompt, other, cut)
		gotState := snapshotInvariantState(t, e, 1, len(prompt))
		compareInvariantState(t, fmt.Sprintf("cut %d", cut), gotState, wantState)
		compareInvariantRoute(t, snapshotInvariantRoute(t, e, len(prompt)-cut-1), wantRoute)
		for i, token := range teachers {
			tokens, logits, err := e.ForwardBatch(
				[]int32{1001, token}, []int32{2, 1},
				[]int32{int32(len(other) + i), int32(len(prompt) + i)}, true,
			)
			invariantCheck(t, err)
			if tokens[1] != wantTokens[i] {
				t.Fatalf("cut %d step %d: token %d, want %d", cut, i, tokens[1], wantTokens[i])
			}
			compareInvariantFloats(t, "continuation logits", logits[1], wantLogits[i])
			compareInvariantRoute(t, snapshotInvariantRoute(t, e, 1), wantRoutes[i])
		}
	}
	t.Logf("one-token prefix and 13 cuts passed, %d bytes SSM, %d live K/V pairs, and %d logits per step",
		len(wantState.ssm), len(wantState.k), len(wantLogits[0]))
	if e.cfg.IsMoE() {
		t.Logf("last-layer MoE route exact, %d router logits and %d ordered expert IDs and weights per checked position",
			len(wantRoute.logits), len(wantRoute.experts))
	}
}
