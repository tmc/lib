package main

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// serveArgmaxReference scans left to right, so equal maxima keep the first
// column. It shares no traversal or reduction code with ServeArgmax.
func serveArgmaxReference(logits, scales []float32, vocab int) []int32 {
	out := make([]int32, len(logits)/vocab)
	for r := range out {
		best := float32(math.Inf(-1))
		for c, v := range logits[r*vocab : (r+1)*vocab] {
			if scales != nil {
				v *= scales[c]
			}
			if v > best {
				best, out[r] = v, int32(c)
			}
		}
	}
	return out
}

func serveArgmaxEdges(vocab int) (logits, scales []float32, scaled, unscaled []int32) {
	const rows = 8
	logits, scales = make([]float32, rows*vocab), make([]float32, vocab)
	for i := range logits {
		logits[i] = -1000
	}
	for i := range scales {
		scales[i] = 1
	}
	// Column 131 exercises the fourth component of the scaled vector.
	logits[5], logits[131], scales[5], scales[131] = 10, 4, .1, 3
	logits[vocab+7], logits[vocab+200], scales[200] = 8, 9, .5
	logits[2*vocab+8], logits[2*vocab+11] = 20, 20
	logits[3*vocab+12], logits[3*vocab+240] = 20, 20
	// A tie in successive scalar scan iterations of one thread.
	logits[4*vocab+13] = 20
	if vocab > 1037 {
		logits[4*vocab+1037] = 20
	}
	// The last vector and final scalar each need a winning row.
	lastVector := vocab/4*4 - 1
	logits[5*vocab+lastVector] = 20
	logits[6*vocab+vocab-1] = 20
	// A tie in successive vector scan iterations of one thread.
	logits[7*vocab+12] = 20
	if vocab > 4108 {
		logits[7*vocab+4108] = 20
	}
	scaled = []int32{131, 7, 8, 12, 13, int32(lastVector), int32(vocab - 1), 12}
	unscaled = []int32{5, 200, 8, 12, 13, int32(lastVector), int32(vocab - 1), 12}
	return
}

func serveArgmaxNormal(vocab int) (logits, scales []float32) {
	rng := rand.New(rand.NewPCG(1, 2))
	logits, scales = make([]float32, 8*vocab), make([]float32, vocab)
	for i := range logits {
		logits[i] = float32(3 * rng.NormFloat64())
	}
	for i := range scales {
		scales[i] = float32(.5 + math.Abs(rng.NormFloat64())/2)
	}
	return
}

// TestServeArgmaxFixtures checks the data and independent reference only.
// Source-scan emulation and native tests exercise the implementation.
func TestServeArgmaxFixtures(t *testing.T) {
	for _, vocab := range []int{255, 256, 257, 4099, 4100, 50257} {
		logits, scales, scaled, unscaled := serveArgmaxEdges(vocab)
		if got := serveArgmaxReference(logits, scales, vocab); !slices.Equal(got, scaled) {
			t.Fatalf("vocab %d scaled reference = %v, want %v", vocab, got, scaled)
		}
		if got := serveArgmaxReference(logits, nil, vocab); !slices.Equal(got, unscaled) {
			t.Fatalf("vocab %d unscaled reference = %v, want %v", vocab, got, unscaled)
		}
	}
}

// quantW and adoptFP8 place headScale after four leading scales and each
// layer's qkv, o, gate/up and down scales. Arena bases are 256-byte aligned.
func TestServeArgmaxHeadScaleAlignment(t *testing.T) {
	for _, test := range []struct {
		name   string
		config Config
		want   int
	}{
		{"1B", Llama3_2_1BConfig(""), 376836},
		{"8B", Llama3_8BConfig(""), 1376260},
	} {
		t.Run(test.name, func(t *testing.T) {
			c := test.config
			cfg := ModelConfig{HiddenSize: c.Dim, IntermediateSize: c.HiddenDim, NumHiddenLayers: c.NumLayers,
				NumAttentionHeads: c.NumHeads, NumKeyValueHeads: c.NumKVHeads, ExplicitHeadDim: c.HeadDim, VocabSize: c.VocabSize}
			layout := newFP8Layout(&cfg)
			offset := layout.numScales() - cfg.VocabSize
			if offset != test.want || offset%4 != 0 || cfg.VocabSize%4 != 0 {
				t.Fatalf("headScale offset=%d floats, vocab=%d; want aligned offset %d and row stride", offset, cfg.VocabSize, test.want)
			}
		})
	}
}
