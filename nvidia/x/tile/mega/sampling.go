// SPDX-License-Identifier: Apache-2.0

package mega

import (
	"encoding/binary"
	"fmt"
	"math"

	nnsample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// A SampleRow selects seeded Gumbel-max sampling for one row of the
// decode step. With Temperature > 0 the row's token is
//
//	argmax_v logit[v]/Temperature + g(v)
//
// where g(v) = -log(-log(u)) is Gumbel noise and u is a uniform drawn
// from Philox-4x32-10 keyed by (Seed, Request, position): the Philox key
// is Seed, the counter is the row's decode position, and the subsequence
// is Request<<32 | v>>2, of which word v&3 is used. A replay of the same
// row at the same position draws the same token; the draw does not
// depend on the batch, the row's index in it, or the grid.
//
// With Temperature <= 0 the row is greedy: the lowest-index largest
// logit, as without sampling.
type SampleRow struct {
	Seed        uint64
	Request     uint32
	Temperature float32
}

// sampleRowBytes is the size of the device cudamega_sample_row.
const sampleRowBytes = 16

func (r SampleRow) validate() error {
	t := float64(r.Temperature)
	if math.IsNaN(t) || math.IsInf(t, 0) {
		return fmt.Errorf("cudamega: sample temperature %g: %w", r.Temperature, ErrInvalidConfig)
	}
	return nil
}

// GumbelUniform returns the uniform in (0, 1) that row draws for token
// at position: word token&3 of Philox4x32_10(row.Seed, position,
// row.Request<<32 | token>>2), its top 23 bits mapped to the centre of
// one of 2^23 equal intervals.
func GumbelUniform(row SampleRow, position uint32, token int) float32 {
	v := uint64(uint32(token))
	w := nnsample.Philox4x32_10(row.Seed, uint64(position), uint64(row.Request)<<32|v>>2)
	return (float32(w[v&3]>>9) + 0.5) * (1.0 / 8388608.0)
}

// GumbelScore returns the score stage 9 of the decode megakernel ranks
// token by: logit/row.Temperature + -log(-log(u)), with u from
// [GumbelUniform] and each operation rounded to float32, or logit itself
// when row is greedy.
func GumbelScore(logit float32, row SampleRow, position uint32, token int) float32 {
	if !(row.Temperature > 0) {
		return logit
	}
	u := GumbelUniform(row, position, token)
	l := float32(math.Log(float64(u)))
	g := -float32(math.Log(float64(-l)))
	return logit/row.Temperature + g
}

// SampleGumbelMaxCPU returns the token row draws from logits at
// position: the lowest index of the largest [GumbelScore]. It is the
// reference for the decode megakernel's stage 9.
func SampleGumbelMaxCPU(logits []float32, row SampleRow, position uint32) int32 {
	best, bestV := int32(0), float32(-1e30)
	for v, x := range logits {
		if s := GumbelScore(x, row, position, v); s > bestV {
			best, bestV = int32(v), s
		}
	}
	return best
}

// GumbelHeader is the device side of [SampleRow]: the cudamega_sample_row
// struct, Philox-4x32-10, and cudamega_gumbel_score, the device
// [GumbelScore]. [LlamaDecodeSource] includes it; other kernels may too.
const GumbelHeader = `
#ifndef CUDAMEGA_GUMBEL_H
#define CUDAMEGA_GUMBEL_H
struct cudamega_sample_row {
    unsigned long long seed;
    unsigned int request;
    float temperature;
};

__device__ __forceinline__ void cudamega_philox(unsigned long long seed, unsigned long long offset, unsigned long long subseq, unsigned int out[4]) {
    unsigned int c0 = (unsigned int)offset, c1 = (unsigned int)(offset >> 32);
    unsigned int c2 = (unsigned int)subseq, c3 = (unsigned int)(subseq >> 32);
    unsigned int k0 = (unsigned int)seed, k1 = (unsigned int)(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        unsigned long long p0 = 0xD2511F53ull * (unsigned long long)c0;
        unsigned long long p1 = 0xCD9E8D57ull * (unsigned long long)c2;
        unsigned int hi0 = (unsigned int)(p0 >> 32), lo0 = (unsigned int)p0;
        unsigned int hi1 = (unsigned int)(p1 >> 32), lo1 = (unsigned int)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

// cudamega_gumbel_score is logit/T + -log(-log(u)) for row r at
// position, or logit when r is null or greedy (T <= 0).
__device__ __forceinline__ float cudamega_gumbel_score(float logit, const cudamega_sample_row* r, unsigned int position, int v) {
    if (r == nullptr || !(r->temperature > 0.0f)) return logit;
    unsigned int w[4];
    unsigned int t = (unsigned int)v;
    cudamega_philox(r->seed, (unsigned long long)position, ((unsigned long long)r->request << 32) | (unsigned long long)(t >> 2), w);
    float u = ((float)(w[t & 3u] >> 9) + 0.5f) * (1.0f / 8388608.0f);
    return logit / r->temperature + -logf(-logf(u));
}
#endif
`

// validateSample checks that rows, if non-nil, holds one valid row per
// batch row.
func validateSample(rows []SampleRow, m int) error {
	if rows == nil {
		return nil
	}
	if len(rows) != m {
		return fmt.Errorf("cudamega: %d sample rows for batch of %d: %w", len(rows), m, ErrInvalidConfig)
	}
	for _, r := range rows {
		if err := r.validate(); err != nil {
			return err
		}
	}
	return nil
}

// sampleRowsBytes encodes rows as an array of the device
// cudamega_sample_row.
func sampleRowsBytes(rows []SampleRow) []byte {
	b := make([]byte, 0, len(rows)*sampleRowBytes)
	for _, r := range rows {
		b = binary.LittleEndian.AppendUint64(b, r.Seed)
		b = binary.LittleEndian.AppendUint32(b, r.Request)
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(r.Temperature))
	}
	return b
}
