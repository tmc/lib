package servestrategy

import (
	"fmt"
	"hash/fnv"
	"math"
	"strings"
)

// The toy numerics model is a test oracle for rule tolerances that is
// independent of the numerics table (fieldTol). It serves a few fixed
// requests to logits the way the serving step's numbers depend on its
// settings, in miniature:
//
//   - weights are rounded to the storage the strategy asks for (bf16,
//     f16, fp8 e4m3, or f32), and an fp8 KV cache rounds the cached
//     activations;
//   - a prompt is reduced in chunks: cached prefix tokens in 16-token
//     blocks, summed apart and joined last, the rest in prefill chunks;
//     each chunk's sum is split K-wise into partitions whose count
//     depends on every batch-shaping setting, except, on a
//     batch-invariant strategy, slots and the gather timers; all in
//     float32.
//
// The toy has no form changes: tiled and single-row attention both
// accumulate in float32, so in the toy they differ only by reduction
// order, which the batch-variant bound already covers. A form claim is
// checked by the kernel plan (formTol) alone.
//
// It is a model (MODELED), not llama-infer: what it shows is that the
// classes are distinguishable, not their sizes on GB10.
const (
	toyD = 8 // hidden size
	toyV = 4 // logits
)

type toyRequest struct {
	tokens []int // token ids
	shared int   // leading tokens shared with an earlier request
}

var toyRequests = []toyRequest{
	{tokens: toySeq(1, 23), shared: 0},
	{tokens: toySeq(2, 61), shared: 0},
	{tokens: append(toySeq(2, 48), toySeq(3, 13)...), shared: 48},
	{tokens: append(toySeq(2, 61), toySeq(4, 3)...), shared: 61},
}

func toySeq(seed, n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = seed*1000 + i
	}
	return s
}

// toyUnit returns a deterministic value in [-1, 1) for key.
func toyUnit(key ...int) float64 {
	h := fnv.New64a()
	for _, k := range key {
		var b [8]byte
		for i := range b {
			b[i] = byte(uint64(k) >> (8 * i))
		}
		h.Write(b[:])
	}
	return float64(h.Sum64()>>11)/float64(1<<53)*2 - 1
}

// roundMantissa rounds x to bits explicit mantissa bits, to nearest even.
func roundMantissa(x float64, bits int) float64 {
	if x == 0 || math.IsInf(x, 0) || math.IsNaN(x) {
		return x
	}
	frac, exp := math.Frexp(x)
	scale := math.Ldexp(1, bits+1)
	return math.Ldexp(math.RoundToEven(frac*scale)/scale, exp)
}

func toyWeightBits(s Strategy) int {
	switch {
	case s.Precision == "fp8" || s.WeightDType == "fp8":
		return 3 // e4m3
	case s.Precision == "bf16":
		return 7
	case s.Precision == "f16":
		return 10
	}
	return 23
}

// toySplit is the K-split partition count of a chunk: it changes with
// every setting that shapes a step.
func toySplit(s Strategy) int {
	key := strings.Join([]string{
		s.Key(),
	}, "")
	// Drop the numerics fields: they change values, not reduction order.
	drop := []string{"precision=" + s.Precision, "weight_dtype=" + s.WeightDType, "kv=" + s.KV}
	if s.BatchInvariant {
		// A batch-invariant kernel's order does not depend on what
		// shares the step.
		drop = append(drop, fmt.Sprint("slots=", s.Slots), fmt.Sprint("batch_wait_ms=", s.BatchWaitMS), fmt.Sprint("burst_coalesce_ms=", s.BurstCoalesceMS))
	}
	for _, f := range drop {
		key = strings.Replace(key, f+" ", "", 1)
	}
	h := fnv.New32a()
	h.Write([]byte(key))
	return 1 + int(h.Sum32()%3)
}

// toyLogits returns each request's logits and the sum of the absolute
// values of its terms.
func toyLogits(s Strategy) (logits [][toyV]float32, mass []float64) {
	bits := toyWeightBits(s)
	var w [toyD][toyV]float32
	for d := range toyD {
		for v := range toyV {
			w[d][v] = float32(roundMantissa(toyUnit(7, d, v), bits))
		}
	}
	chunk := max(1, min(s.ChunkRows, s.PromptRowsPerStep)/32)
	split := toySplit(s)
	for _, r := range toyRequests {
		cached := 0
		if s.Prefix != "none" {
			cached = r.shared / 16 * 16
		}
		var bounds []int
		for i := 0; i < cached; i += 16 {
			bounds = append(bounds, i)
		}
		for i := cached; i < len(r.tokens); i += chunk {
			bounds = append(bounds, i)
		}
		bounds = append(bounds, len(r.tokens))
		var out [toyV]float32
		var m float64
		for v := range toyV {
			// A cache hit's tokens are reduced apart from the suffix
			// the step prefills, and joined after it.
			var total, prefix float32
			for b := 0; b+1 < len(bounds); b++ {
				var part [3]float32
				for t := bounds[b]; t < bounds[b+1]; t++ {
					for d := range toyD {
						x := toyUnit(11, r.tokens[t], d)
						if s.KV == "fp8" {
							x = roundMantissa(x, 3)
						}
						term := float32(x) * w[d][v]
						part[d%split] += term
						m += math.Abs(float64(term))
					}
				}
				acc := &total
				if bounds[b] < cached {
					acc = &prefix
				}
				for p := split - 1; p >= 0; p-- {
					*acc += part[p]
				}
			}
			out[v] = total + prefix
		}
		logits = append(logits, out)
		mass = append(mass, m)
	}
	return logits, mass
}

// toyClass returns the least tolerance that covers the toy outputs of a
// and b: exact if they are bit-identical, batch-variant if every logit
// differs by at most twice the float32 summation bound gamma_n times its
// terms' absolute mass (any two orders of one sum of n float32 terms
// lie within that of each other), lossy otherwise. The field named is
// "toy": the toy does not know which setting caused it.
func toyClass(a, b Strategy) Tol {
	la, ma := toyLogits(a)
	lb, mb := toyLogits(b)
	exact := true
	const u = 1.0 / (1 << 24)
	for i := range la {
		n := float64(len(toyRequests[i].tokens) * toyD)
		gamma := n * u / (1 - n*u)
		bound := 2 * gamma * max(ma[i], mb[i])
		for v := range toyV {
			diff := math.Abs(float64(la[i][v]) - float64(lb[i][v]))
			if diff != 0 {
				exact = false
			}
			if diff > bound {
				return Lossy("toy")
			}
		}
	}
	if exact {
		return Exact
	}
	return BatchVariant
}

// toyCovers reports whether claimed, for a change from a to b, covers
// the toy's observed class. A batch-shape claim is resolved for a and
// b. The toy cannot name the field, so any lossy claim covers a lossy
// observation.
func toyCovers(claimed Tol, a, b Strategy, observed Tol) bool {
	claimed = claimed.Resolve(a.BatchInvariant && b.BatchInvariant)
	if len(observed.Lossy) > 0 {
		return len(claimed.Lossy) > 0
	}
	return claimed.Covers(observed)
}
