package dsv4cpu

import (
	"math"
	"testing"
)

// TestMLAAbsorptionAndCachePrefillVsDecodeParity verifies Row 6 against
// dsv4cpu.Attend and dsv4cpu.Cache:
//   - Prefill-form attention (unabsorbed materialized K/V, float32 causal batch)
//     and decode-form attention (weight-absorbed queries/outputs and half-rounded
//     dsv4cpu.Cache rows) legitimately differ numerically, so bit equality is not
//     expected.
//   - Both agree within explicit stated tolerances.
//   - Planted numerical bugs (missing sink, corrupted absorption, stale row) fail
//     those tolerances, proving detection power.
func TestMLAAbsorptionAndCachePrefillVsDecodeParity(t *testing.T) {
	const (
		seqLen    = 16
		heads     = 4
		headDim   = 32
		latentDim = 16
		modelDim  = 24
	)

	state := uint64(0x4d4c4136)
	next := func(scale float32) float32 {
		state = state*6364136223846793005 + 1442695040888963407
		v := int32(state >> 40)
		return float32(v) / float32(1<<23) * scale
	}
	fill := func(n int, scale float32) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = next(scale)
		}
		return s
	}

	// Shared latent KV sequence c[t] in R^latentDim, per-head Q[t,h] in R^headDim,
	// and MLA up-projection / output matrices W_UK, W_UV, W_O scaled to keep
	// post-norm activations and attention scores O(1).
	latents := make([][]float32, seqLen)
	queries := make([][]float32, seqLen)
	for pos := 0; pos < seqLen; pos++ {
		latents[pos] = fill(latentDim, 0.5)
		queries[pos] = fill(heads*headDim, 0.5)
	}
	// Meaningful sinks (~1.5..2.0) so attention sink carries non-trivial softmax
	// weight and dropping it produces an unmistakable numerical error.
	sinks := make([]float32, heads)
	for h := range sinks {
		sinks[h] = 1.5 + float32(h)*0.2
	}

	// Per-head W_UK [headDim x latentDim], W_UV [headDim x latentDim],
	// W_O [modelDim x headDim].
	wUK := make([][]float32, heads)
	wUV := make([][]float32, heads)
	wO := make([][]float32, heads)
	wAbsO := make([][]float32, heads) // W_O[h] * W_UV[h]: [modelDim x latentDim]
	for h := 0; h < heads; h++ {
		wUK[h] = fill(headDim*latentDim, 0.25)
		wUV[h] = fill(headDim*latentDim, 0.25)
		wO[h] = fill(modelDim*headDim, 0.25)
		abs := make([]float32, modelDim*latentDim)
		for m := 0; m < modelDim; m++ {
			for l := 0; l < latentDim; l++ {
				var sum float32
				for d := 0; d < headDim; d++ {
					sum += wO[h][m*headDim+d] * wUV[h][d*latentDim+l]
				}
				abs[m*latentDim+l] = sum
			}
		}
		wAbsO[h] = abs
	}

	// Prefill (unabsorbed): materialize per-head K = W_UK*c and V = W_UV*c for
	// all sequence positions, then evaluate causal attention in batch form.
	prefillOutputs := make([][]float32, seqLen)
	matK := make([][][]float32, heads)
	matV := make([][][]float32, heads)
	for h := 0; h < heads; h++ {
		matK[h] = make([][]float32, seqLen)
		matV[h] = make([][]float32, seqLen)
		for pos := 0; pos < seqLen; pos++ {
			k := make([]float32, headDim)
			v := make([]float32, headDim)
			for d := 0; d < headDim; d++ {
				var sk, sv float32
				for l := 0; l < latentDim; l++ {
					sk += wUK[h][d*latentDim+l] * latents[pos][l]
					sv += wUV[h][d*latentDim+l] * latents[pos][l]
				}
				k[d], v[d] = sk, sv
			}
			matK[h][pos], matV[h][pos] = k, v
		}
	}
	scale := float32(1) / float32(math.Sqrt(float64(headDim)))
	for pos := 0; pos < seqLen; pos++ {
		out := make([]float32, modelDim)
		for h := 0; h < heads; h++ {
			q := queries[pos][h*headDim : (h+1)*headDim]
			scores := make([]float32, pos+1)
			maxS := sinks[h]
			for j := 0; j <= pos; j++ {
				var dot float32
				for d := 0; d < headDim; d++ {
					dot += q[d] * matK[h][j][d]
				}
				scores[j] = dot * scale
				if scores[j] > maxS {
					maxS = scores[j]
				}
			}
			denom := float32(math.Exp(float64(sinks[h] - maxS)))
			ctx := make([]float32, headDim)
			for j := 0; j <= pos; j++ {
				w := float32(math.Exp(float64(scores[j] - maxS)))
				denom += w
				for d := 0; d < headDim; d++ {
					ctx[d] += w * matV[h][j][d]
				}
			}
			inv := 1 / denom
			for d := range ctx {
				ctx[d] *= inv
			}
			for m := 0; m < modelDim; m++ {
				var sum float32
				for d := 0; d < headDim; d++ {
					sum += wO[h][m*headDim+d] * ctx[d]
				}
				out[m] += sum
			}
		}
		prefillOutputs[pos] = out
	}

	type decodeVariant struct {
		name           string
		useHalfCache   bool
		dropSink       bool
		corruptAbsorbt float32
		dropLastKV     bool
		maxAbsTol      float64
		maxRMSTol      float64
		wantPass       bool
	}

	runDecode := func(t *testing.T, v decodeVariant) (maxAbs, rms float64) {
		t.Helper()
		// Decode (absorbed): absorb W_UK^T into query and W_UV into W_O, then
		// attend directly over cached latents via dsv4cpu.Attend / dsv4cpu.Cache.
		// Compensate Attend's internal 1/sqrt(latentDim) so the effective score
		// scale matches prefill's 1/sqrt(headDim).
		scaleComp := float32(math.Sqrt(float64(latentDim) / float64(headDim)))
		cache, err := NewCache(latentDim, seqLen)
		if err != nil {
			t.Fatal(err)
		}
		var fp32Rows []float32
		var sumSq float64
		count := 0
		for pos := 0; pos < seqLen; pos++ {
			if err := cache.Push(latents[pos]); err != nil {
				t.Fatal(err)
			}
			fp32Rows = append(fp32Rows, latents[pos]...)

			qAbs := make([]float32, heads*latentDim)
			for h := 0; h < heads; h++ {
				q := queries[pos][h*headDim : (h+1)*headDim]
				dst := qAbs[h*latentDim : (h+1)*latentDim]
				for l := 0; l < latentDim; l++ {
					var sum float32
					for d := 0; d < headDim; d++ {
						sum += wUK[h][d*latentDim+l] * q[d]
					}
					dst[l] = sum * scaleComp
				}
			}
			useSinks := append([]float32(nil), sinks...)
			if v.dropSink {
				for i := range useSinks {
					useSinks[i] = -30
				}
			}
			latentCtx := make([]float32, heads*latentDim)
			if v.useHalfCache {
				if v.dropLastKV && pos > 0 {
					rows := cache.rows[:pos*latentDim]
					if err := Attend(latentCtx, qAbs, rows, useSinks, latentDim); err != nil {
						t.Fatal(err)
					}
				} else if err := cache.Attend(latentCtx, qAbs, useSinks); err != nil {
					t.Fatal(err)
				}
			} else {
				rows := fp32Rows
				if v.dropLastKV && pos > 0 {
					rows = fp32Rows[:pos*latentDim]
				}
				if err := Attend(latentCtx, qAbs, rows, useSinks, latentDim); err != nil {
					t.Fatal(err)
				}
			}
			out := make([]float32, modelDim)
			for h := 0; h < heads; h++ {
				ctx := latentCtx[h*latentDim : (h+1)*latentDim]
				for m := 0; m < modelDim; m++ {
					var sum float32
					for l := 0; l < latentDim; l++ {
						sum += (wAbsO[h][m*latentDim+l] + v.corruptAbsorbt) * ctx[l]
					}
					out[m] += sum
				}
			}
			for m := 0; m < modelDim; m++ {
				d := math.Abs(float64(out[m]) - float64(prefillOutputs[pos][m]))
				if d > maxAbs {
					maxAbs = d
				}
				sumSq += d * d
				count++
			}
		}
		return maxAbs, math.Sqrt(sumSq / float64(count))
	}

	variants := []decodeVariant{
		{
			name:         "fp32_absorbed_vs_unabsorbed",
			useHalfCache: false,
			maxAbsTol:    1e-4,
			maxRMSTol:    5e-5,
			wantPass:     true,
		},
		{
			name:         "fp16_cache_absorbed_vs_fp32_prefill",
			useHalfCache: true,
			maxAbsTol:    2e-2,
			maxRMSTol:    1e-2,
			wantPass:     true,
		},
		{
			name:         "mutant_dropped_sink",
			useHalfCache: false,
			dropSink:     true,
			maxAbsTol:    1e-4,
			maxRMSTol:    5e-5,
			wantPass:     false,
		},
		{
			name:           "mutant_corrupt_absorbed_weight",
			useHalfCache:   false,
			corruptAbsorbt: 1e-3,
			maxAbsTol:      1e-4,
			maxRMSTol:      5e-5,
			wantPass:       false,
		},
		{
			name:         "mutant_missing_current_kv_row",
			useHalfCache: true,
			dropLastKV:   true,
			maxAbsTol:    2e-2,
			maxRMSTol:    1e-2,
			wantPass:     false,
		},
	}

	for _, tc := range variants {
		t.Run(tc.name, func(t *testing.T) {
			maxAbs, rms := runDecode(t, tc)
			pass := maxAbs <= tc.maxAbsTol && rms <= tc.maxRMSTol
			if tc.wantPass {
				if maxAbs == 0 {
					t.Fatalf("%s unexpectedly bit-identical; prefill/decode reassociation was not exercised", tc.name)
				}
				if !pass {
					t.Fatalf("%s failed tolerance: maxAbs=%g (limit %g) rms=%g (limit %g)",
						tc.name, maxAbs, tc.maxAbsTol, rms, tc.maxRMSTol)
				}
			} else if pass {
				t.Fatalf("%s mutant passed tolerance: maxAbs=%g (limit %g) rms=%g (limit %g)",
					tc.name, maxAbs, tc.maxAbsTol, rms, tc.maxRMSTol)
			}
			t.Logf("%s: maxAbs=%g (tol %g) rms=%g (tol %g) pass=%v",
				tc.name, maxAbs, tc.maxAbsTol, rms, tc.maxRMSTol, pass)
		})
	}
}
