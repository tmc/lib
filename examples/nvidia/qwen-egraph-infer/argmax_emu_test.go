package main

import (
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// argmaxCase plants the largest logit at each index of at (the first
// is the maximum; later ones tie it) and wants the token want.
type argmaxCase struct {
	name string
	at   []int
	want int
}

// qwenVocab is the vocabulary of Qwen2 and Qwen2.5.
const qwenVocab = 151936

var argmaxCases = []argmaxCase{
	{"first", []int{0}, 0},
	{"hidden", []int{1024}, 1024}, // HiddenSize of DefaultQwenConfig, the first index past it
	{"past-hidden", []int{150000}, 150000},
	{"last", []int{qwenVocab - 1}, qwenVocab - 1},
	{"tie", []int{140000, 2000, qwenVocab - 1}, 2000}, // lowest index, as torch.argmax
}

// argmaxRun runs QwenArgmaxSampling from src on logits of qwenVocab
// entries for every case, as ForwardToken launches it, with length n, and
// returns the tokens.
func argmaxRun(t *testing.T, src string, n int) []int {
	t.Helper()
	r := rand.New(rand.NewPCG(3, 4))
	var bufs []cudahostemu.Buffer
	var launch []string
	for c, tt := range argmaxCases {
		logits := make([]float32, qwenVocab)
		for i := range logits {
			logits[i] = float32(r.NormFloat64())
		}
		for _, i := range tt.at {
			logits[i] = 100
		}
		bufs = append(bufs,
			cudahostemu.Buffer{Name: fmt.Sprint("l", c), CType: "float", Data: f32Bytes(logits)},
			cudahostemu.Buffer{Name: fmt.Sprint("tok", c), CType: "int", Data: cudahostemu.Poison(4)},
		)
		launch = append(launch, fmt.Sprintf("eg_emu_launch(dim3(1), dim3(1), 0, QwenArgmaxSampling, l%d, tok%d, %d)", c, c, n))
	}
	out := emuRun(t, src, strings.Join(launch, ";\n    "), bufs)
	toks := make([]int, len(argmaxCases))
	for c := range argmaxCases {
		toks[c] = int(int32(binary.LittleEndian.Uint32(out[fmt.Sprint("tok", c)])))
	}
	return toks
}

// TestQwenArgmaxHost checks that QwenArgmaxSampling finds the maximum
// over the whole Qwen vocabulary: past HiddenSize, at the last index, and
// at the lowest index of a tie.
func TestQwenArgmaxHost(t *testing.T) {
	for name, src := range qwenSources(t) {
		for c, got := range argmaxRun(t, src, qwenVocab) {
			if tt := argmaxCases[c]; got != tt.want {
				t.Errorf("%s: %s: token %d, want %d", name, tt.name, got, tt.want)
			}
		}
	}
}

// TestQwenArgmaxHostMutants checks that TestQwenArgmaxHost sees a length
// of HiddenSize, as ForwardToken passes: every case whose maximum lies
// at or past HiddenSize must fail.
func TestQwenArgmaxHostMutants(t *testing.T) {
	hidden := DefaultQwenConfig().HiddenSize
	for c, got := range argmaxRun(t, qwenSources(t)["fused"], hidden) {
		if tt := argmaxCases[c]; tt.want >= hidden && got == tt.want {
			t.Errorf("length %d: %s: token %d, want a wrong token", hidden, tt.name, got)
		}
	}
}
