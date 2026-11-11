package main

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// TestDrafterHostMatchesKernels runs mk_drafter_fuse and then DraftK
// launches of mk_drafter_step from the embedded verify_kernels.cu on the
// host emulator, for every bonus token, and compares the fused state and
// the drafted tokens with SpecDrafter.DraftTokens.
func TestDrafterHostMatchesKernels(t *testing.T) {
	if _, err := cudahostemu.Compiler(); errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	const (
		draftK    = 4
		numTaps   = 3
		hiddenDim = 37 // not a multiple of either block, so the stride loops run a partial pass
		vocabSize = 23
		numRows   = 3
		row       = 2
	)
	sd, err := NewSpecDrafter(draftK, numTaps, hiddenDim, vocabSize)
	if err != nil {
		t.Fatal(err)
	}
	taps := make([]float32, numRows*numTaps*hiddenDim)
	for i := range taps {
		// Spread the sums across both signs so the gate is far from identity.
		taps[i] = float32(3 * math.Sin(float64(i)*0.37))
	}
	tapVector := taps[row*numTaps*hiddenDim : (row+1)*numTaps*hiddenDim]
	var (
		bonus      []byte
		wantFused  []float32
		wantDrafts []int32
	)
	for b := range int32(vocabSize) {
		drafts, fused, err := sd.DraftTokens(tapVector, b, false)
		if err != nil {
			t.Fatal(err)
		}
		bonus = binary.LittleEndian.AppendUint32(bonus, uint32(b))
		wantFused = append(wantFused, fused...)
		wantDrafts = append(wantDrafts, drafts...)
	}

	// verify_kernels.cu defaults MK_WARP_SIZE to 32 and takes FLT_MAX from <float.h>.
	src := "#include <cfloat>\n#define MK_WARP_SIZE 32\n" +
		kernelSource(t, VerifyKernelsCUSource(), "mk_drafter_fuse") + "\n" +
		kernelSource(t, VerifyKernelsCUSource(), "mk_drafter_step")
	launch := fmt.Sprintf(`
	const int C = %d, K = %d, NT = %d, H = %d, V = %d;
	for (int c = 0; c < C; ++c) {
		float* f = fused + (size_t)c * H;
		float* s = state + (size_t)c * H;
		eg_emu_launch(dim3(2), dim3(16), 0, mk_drafter_fuse, taps, row, embed + (size_t)bonus[c] * H, fuse_weights, f, NT, H);
		for (int d = 0; d < H; ++d) s[d] = f[d];
		for (int k = 0; k < K; ++k) {
			eg_emu_launch(dim3(1), dim3(64), 0, mk_drafter_step, s, step_weights, lm_head, embed, drafts + c * K, k, H, V, (const int32_t*)nullptr);
		}
	}`, vocabSize, draftK, numTaps, hiddenDim, vocabSize)
	out, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: launch,
		Buffers: []cudahostemu.Buffer{
			{Name: "taps", CType: "float", Data: f32bytes(taps)},
			{Name: "row", CType: "int32_t", Data: binary.LittleEndian.AppendUint32(nil, row)},
			{Name: "bonus", CType: "int32_t", Data: bonus},
			{Name: "embed", CType: "float", Data: f32bytes(sd.TokenEmbed)},
			{Name: "fuse_weights", CType: "float", Data: f32bytes(sd.FuseWeights)},
			{Name: "step_weights", CType: "float", Data: f32bytes(sd.StepWeights)},
			{Name: "lm_head", CType: "float", Data: f32bytes(sd.LMHead)},
			{Name: "fused", CType: "float", Data: cudahostemu.Poison(4 * len(wantFused))},
			{Name: "state", CType: "float", Data: cudahostemu.Poison(4 * len(wantFused))},
			{Name: "drafts", CType: "int32_t", Data: cudahostemu.Poison(4 * len(wantDrafts))},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, w := range wantFused {
		g := math.Float32frombits(binary.LittleEndian.Uint32(out["fused"][4*i:]))
		if diff := math.Abs(float64(g - w)); !(diff <= 1e-5*(1+math.Abs(float64(w)))) {
			t.Errorf("bonus %d: fused[%d]: kernel %v, host %v", i/hiddenDim, i%hiddenDim, g, w)
		}
	}
	for c := range vocabSize {
		got := make([]int32, draftK)
		for k := range got {
			got[k] = int32(binary.LittleEndian.Uint32(out["drafts"][4*(c*draftK+k):]))
		}
		if want := wantDrafts[c*draftK : (c+1)*draftK]; !slices.Equal(got, want) {
			t.Errorf("bonus %d: kernel drafted %v, host %v", c, got, want)
		}
	}
}

// kernelSource returns the __global__ function name from src, up to its
// closing brace.
func kernelSource(t *testing.T, src, name string) string {
	t.Helper()
	start := strings.Index(src, "__global__ void "+name+"(")
	if start < 0 {
		t.Fatalf("kernel %s not found", name)
	}
	open := strings.Index(src[start:], "{")
	if open < 0 {
		t.Fatalf("kernel %s has no body", name)
	}
	depth := 0
	for i := start + open; i < len(src); i++ {
		switch src[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return src[start : i+1]
			}
		}
	}
	t.Fatalf("kernel %s body not closed", name)
	return ""
}

func f32bytes(x []float32) []byte {
	b := make([]byte, 0, 4*len(x))
	for _, v := range x {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
	}
	return b
}

// TestDraftTokensStochasticGreedyMatchesDraftTokens checks that the two host
// drafters fuse the same state: under greedy sampling they must draft the
// same tokens.
func TestDraftTokensStochasticGreedyMatchesDraftTokens(t *testing.T) {
	const numTaps, hiddenDim, vocabSize = 3, 37, 11
	sd, err := NewSpecDrafter(4, numTaps, hiddenDim, vocabSize)
	if err != nil {
		t.Fatal(err)
	}
	tapVector := make([]float32, numTaps*hiddenDim)
	for i := range tapVector {
		tapVector[i] = float32(3 * math.Sin(float64(i)*0.37))
	}
	for bonus := range int32(vocabSize) {
		want, _, err := sd.DraftTokens(tapVector, bonus, false)
		if err != nil {
			t.Fatal(err)
		}
		got, _, err := DraftTokensStochastic(sd, tapVector, bonus, nil, DefaultSamplingConfig(), 0)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Errorf("bonus %d: DraftTokensStochastic drafted %v, DraftTokens %v", bonus, got, want)
		}
	}
}
