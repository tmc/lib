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

// TestDrafterFuseHostMatchesKernel runs mk_drafter_fuse from the embedded
// verify_kernels.cu on the host emulator and compares its fused state with
// the one SpecDrafter.DraftTokens computes.
func TestDrafterFuseHostMatchesKernel(t *testing.T) {
	if _, err := cudahostemu.Compiler(); errors.Is(err, cudahostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	const (
		draftK    = 2
		numTaps   = 3
		hiddenDim = 37 // not a multiple of the block, so the stride loop runs a partial pass
		vocabSize = 11
		numRows   = 3
		row       = 2
		bonus     = int32(7)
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
	_, want, err := sd.DraftTokens(tapVector, bonus, false)
	if err != nil {
		t.Fatal(err)
	}

	src := kernelSource(t, VerifyKernelsCUSource(), "mk_drafter_fuse")
	out, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: src,
		Launch: fmt.Sprintf("eg_emu_launch(dim3(2), dim3(16), 0, mk_drafter_fuse, taps, row, embed, weights, fused, %d, %d)",
			numTaps, hiddenDim),
		Buffers: []cudahostemu.Buffer{
			{Name: "taps", CType: "float", Data: f32bytes(taps)},
			{Name: "row", CType: "int32_t", Data: binary.LittleEndian.AppendUint32(nil, row)},
			{Name: "embed", CType: "float", Data: f32bytes(sd.TokenEmbed[int(bonus)*hiddenDim : (int(bonus)+1)*hiddenDim])},
			{Name: "weights", CType: "float", Data: f32bytes(sd.FuseWeights)},
			{Name: "fused", CType: "float", Data: cudahostemu.Poison(4 * hiddenDim)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	got := out["fused"]
	for d := range hiddenDim {
		g := math.Float32frombits(binary.LittleEndian.Uint32(got[4*d:]))
		w := want[d]
		if diff := math.Abs(float64(g - w)); !(diff <= 1e-5*(1+math.Abs(float64(w)))) {
			t.Errorf("fused[%d]: kernel %v, host %v", d, g, w)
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
