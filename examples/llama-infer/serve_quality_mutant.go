//go:build !tpu

package main

import (
	"fmt"
	"strings"
)

// Planted quality mutants. Each is a lossy numeric change that keeps the
// serving path running and its outputs plausible, so only a quality gate
// (ais qualitypair) can tell. They rewrite the serve.cu text before NVRTC
// compiles it. No flag, environment variable or setting reaches them: only
// a binary built with the build tag named below applies one, in an init
// function in serve_quality_mutant_*.go, and says so on stderr.
// TestQualityMutantsGated checks this.
//
// A rewrite fails unless each of its anchors occurs in serve.cu exactly as
// often as expected, so an edit of serve.cu cannot silently disarm one;
// TestQualityMutantRewrites checks them against the current file.
//
// The mutants are compiled from the source text, so an AOT build
// (-tags llamaaot), which loads precompiled serve.cu, cannot carry them.

// serveQualityRound is the rounding helper the mutants insert: x rounded
// to nearest even on a grid with mbits mantissa bits, smallest normal
// exponent emin (and subnormals below it), saturating at ±maxv.
const serveQualityRound = `
__device__ __forceinline__ float serve_qm_round(float x, int mbits, int emin, float maxv) {
    float a = fminf(fabsf(x), maxv);
    int e = (int)((__float_as_uint(a) >> 23) & 0xffu) - 127;
    e = e < emin ? emin : e;
    float step = __uint_as_float((unsigned)(e - mbits + 127) << 23);
    return copysignf(rintf(a / step) * step, x);
}
`

// A serveRewrite replaces old, which must occur n times, by new.
type serveRewrite struct {
	old, new string
	n        int
}

func applyServeRewrites(src string, rw []serveRewrite) (string, error) {
	for _, r := range rw {
		if got := strings.Count(src, r.old); got != r.n {
			return "", fmt.Errorf("serve.cu holds %d copies of %q, want %d", got, r.old, r.n)
		}
		src = strings.ReplaceAll(src, r.old, r.new)
	}
	return serveQualityRound + src, nil
}

// qualityMutantFP4Weights (tag qualitymutant_fp4w) stores FP4 weights in
// an FP8 serving binary: ServeQuantRowsBF16ToFP8, when it quantizes a
// weight matrix (its slots argument is null; activations always pass
// slots), first rounds each block of 16 values to float4_e2m1 under the
// block's own scale, the NVFP4 layout with a float32 scale, and then
// stores the result as float8_e4m3fn as usual. The binary still reports
// -precision fp8 and its weight memory is unchanged. The block maximum is
// a 4-lane shuffle, so every weight matrix must have a multiple of 128
// columns (all of Llama 3.2 1B's do).
func qualityMutantFP4Weights(src string) (string, error) {
	return applyServeRewrites(src, []serveRewrite{{
		old: "        out4[i] = pack_fp8x4(a * inv, b * inv, c * inv, d * inv);\n",
		new: `        float qa = a * inv, qb = b * inv, qc = c * inv, qd = d * inv;
        if (!slots) {
            float bm = fmaxf(fmaxf(fabsf(qa), fabsf(qb)), fmaxf(fabsf(qc), fabsf(qd)));
            unsigned live = __activemask();
            bm = fmaxf(bm, __shfl_xor_sync(live, bm, 1));
            bm = fmaxf(bm, __shfl_xor_sync(live, bm, 2));
            float s = fmaxf(bm, 1e-30f) / 6.0f;
            qa = serve_qm_round(qa / s, 1, 0, 6.0f) * s;
            qb = serve_qm_round(qb / s, 1, 0, 6.0f) * s;
            qc = serve_qm_round(qc / s, 1, 0, 6.0f) * s;
            qd = serve_qm_round(qd / s, 1, 0, 6.0f) * s;
        }
        out4[i] = pack_fp8x4(qa, qb, qc, qd);
`,
		n: 1,
	}})
}

// qualityMutantFP8Softmax (tag qualitymutant_fp8softmax) rounds the
// attention probabilities to float8_e4m3fn before they weight the values,
// as an FP8 attention kernel does for its P*V product, in both the decode
// attention (serve_attention) and the prefill tiles
// (ServePrefillAttention). The row sums and the running rescale stay
// float32.
func qualityMutantFP8Softmax(src string) (string, error) {
	const e4m3 = "serve_qm_round(%s, 3, -6, 448.0f)"
	q := func(v string) string { return fmt.Sprintf(e4m3, v) }
	return applyServeRewrites(src, []serveRewrite{
		{
			old: "acc[g][j] = acc[g][j] * c + e * v[j];",
			new: "acc[g][j] = acc[g][j] * c + " + q("e") + " * v[j];",
			n:   1,
		},
		{
			old: "= cvt_bf2(e0, e1);",
			new: "= cvt_bf2(" + q("e0") + ", " + q("e1") + ");",
			n:   1,
		},
		{
			old: "= cvt_bf2(e2, e3);",
			new: "= cvt_bf2(" + q("e2") + ", " + q("e3") + ");",
			n:   1,
		},
	})
}
