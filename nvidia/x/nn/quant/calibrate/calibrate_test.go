// SPDX-License-Identifier: Apache-2.0

package calibrate_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/safetensors"
	"github.com/tmc/lib/nvidia/x/nn/ckpt"
	"github.com/tmc/lib/nvidia/x/nn/quant/calibrate"
)

func TestActStats(t *testing.T) {
	stats, err := calibrate.NewActStats(4)
	if err != nil {
		t.Fatal(err)
	}
	if stats.InFeatures() != 4 || stats.Samples() != 0 {
		t.Fatalf("fresh stats = (%d, %d), want (4, 0)", stats.InFeatures(), stats.Samples())
	}

	batch1 := []float32{
		1, -2, 3, -4,
		-3, 6, 0, 2,
	}
	if err := stats.Observe(batch1); err != nil {
		t.Fatal(err)
	}
	batch2 := []float32{
		0, 0, -5, 1,
	}
	if err := stats.Observe(batch2); err != nil {
		t.Fatal(err)
	}
	if stats.Samples() != 3 {
		t.Fatalf("Samples() = %d, want 3", stats.Samples())
	}

	wantMax := []float64{3, 6, 5, 4}
	wantMeanSq := []float64{10.0 / 3.0, 40.0 / 3.0, 34.0 / 3.0, 21.0 / 3.0}
	gotMax := stats.MaxAbs()
	gotMeanSq := stats.MeanSq()
	gotRMS := stats.RMS()
	for i := range wantMax {
		if math.Abs(gotMax[i]-wantMax[i]) > 1e-12 {
			t.Errorf("MaxAbs[%d] = %v, want %v", i, gotMax[i], wantMax[i])
		}
		if math.Abs(gotMeanSq[i]-wantMeanSq[i]) > 1e-12 {
			t.Errorf("MeanSq[%d] = %v, want %v", i, gotMeanSq[i], wantMeanSq[i])
		}
		if math.Abs(gotRMS[i]-math.Sqrt(wantMeanSq[i])) > 1e-12 {
			t.Errorf("RMS[%d] = %v, want %v", i, gotRMS[i], math.Sqrt(wantMeanSq[i]))
		}
	}

	// Mutating returned slices must not mutate ActStats internals.
	gotMax[0] = 999
	if stats.MaxAbs()[0] != 3 {
		t.Fatal("MaxAbs did not return a defensive copy")
	}

	// Failed Observe calls must leave stats unchanged (atomic validation).
	for _, bad := range []struct {
		name string
		vals []float32
	}{
		{"empty", nil},
		{"mismatch", []float32{1, 2, 3}},
		{"nan", []float32{100, float32(math.NaN()), 1, 1}},
		{"pos_inf", []float32{100, float32(math.Inf(1)), 1, 1}},
		{"neg_inf", []float32{100, float32(math.Inf(-1)), 1, 1}},
	} {
		if err := stats.Observe(bad.vals); err == nil {
			t.Errorf("Observe(%s) succeeded, want error", bad.name)
		}
	}
	if stats.Samples() != 3 || stats.MaxAbs()[0] != 3 {
		t.Fatalf("failed Observe corrupted ActStats: samples=%d max0=%v", stats.Samples(), stats.MaxAbs()[0])
	}

	if _, err := calibrate.NewActStats(0); err == nil {
		t.Error("NewActStats(0) succeeded, want error")
	}
	if _, err := calibrate.NewActStats(-8); err == nil {
		t.Error("NewActStats(-8) succeeded, want error")
	}
	var nilStats *calibrate.ActStats
	if err := nilStats.Observe([]float32{1, 2, 3, 4}); err == nil {
		t.Error("nil ActStats.Observe succeeded, want error")
	}
}

// makeOutlierLayer builds a realistic [outFeatures, inFeatures] weight matrix
// and [batch, inFeatures] activations where 4 salient channels carry ~100x
// activation spikes and modest weights mixed into blocks with larger non-salient
// weights.
func makeOutlierLayer(seed uint64, outFeatures, inFeatures, batch int, salient []int) (weights, acts []float32, stats *calibrate.ActStats, err error) {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b9))
	salientMap := make(map[int]bool, len(salient))
	for _, c := range salient {
		salientMap[c] = true
	}

	weights = make([]float32, outFeatures*inFeatures)
	for r := range outFeatures {
		for c := range inFeatures {
			w := float32(rng.NormFloat64() * 0.9)
			if salientMap[c] {
				// Smaller weight magnitude on outlier channels, as in real LLMs
				// where W_salient * X_salient stays O(1).
				w = float32((rng.NormFloat64()*0.18 + 0.12))
			}
			weights[r*inFeatures+c] = w
		}
	}

	stats, err = calibrate.NewActStats(inFeatures)
	if err != nil {
		return nil, nil, nil, err
	}
	acts = make([]float32, batch*inFeatures)
	for b := range batch {
		row := acts[b*inFeatures : (b+1)*inFeatures]
		for c := range inFeatures {
			x := float32(rng.NormFloat64() * 0.8)
			if salientMap[c] {
				sign := float32(1.0)
				if rng.IntN(2) == 0 {
					sign = -1.0
				}
				x = sign * float32(85.0+rng.Float64()*30.0) // ~100x spike
			}
			row[c] = x
		}
	}
	if err := stats.Observe(acts); err != nil {
		return nil, nil, nil, err
	}
	return weights, acts, stats, nil
}

func TestCalibrateLinearMethodsBeatAbsMax(t *testing.T) {
	const (
		outFeatures = 128
		inFeatures  = 128
		batch       = 32
	)
	salient := []int{0, 23, 67, 113}
	weights, acts, stats, err := makeOutlierLayer(7, outFeatures, inFeatures, batch, salient)
	if err != nil {
		t.Fatal(err)
	}

	for _, format := range []calibrate.Format{calibrate.FormatNVFP4, calibrate.FormatINT4} {
		t.Run(string(format), func(t *testing.T) {
			absMax, err := calibrate.CalibrateLinear(weights, outFeatures, inFeatures, stats, acts, calibrate.Config{
				Method:          calibrate.MethodAbsMax,
				Format:          format,
				RequireMMAAlign: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			if absMax.CompressionRatio <= 3.0 {
				t.Errorf("%s CompressionRatio = %.3fx, want > 3.0x", format, absMax.CompressionRatio)
			}
			wantBF16 := int64(outFeatures * inFeatures * 2)
			if absMax.BaseBF16Bytes != wantBF16 {
				t.Errorf("%s BaseBF16Bytes = %d, want %d", format, absMax.BaseBF16Bytes, wantBF16)
			}
			if absMax.QuantPayloadBytes != int64(outFeatures*inFeatures/2) {
				t.Errorf("%s QuantPayloadBytes = %d, want %d", format, absMax.QuantPayloadBytes, outFeatures*inFeatures/2)
			}

			// Verify Forward matches independent float64 dequantized matvec oracle.
			eff, err := absMax.EffectiveWeights()
			if err != nil {
				t.Fatal(err)
			}
			x0 := acts[:inFeatures]
			gotY, err := absMax.Forward(x0)
			if err != nil {
				t.Fatal(err)
			}
			for r := range outFeatures {
				var want float64
				for c := range inFeatures {
					want += float64(eff[r*inFeatures+c]) * float64(x0[c])
				}
				if diff := math.Abs(float64(gotY[r]) - want); diff > 1e-4*math.Max(1, math.Abs(want)) {
					t.Fatalf("%s Forward[%d] = %v, oracle %v (diff %v)", format, r, gotY[r], want, diff)
				}
			}

			// Data-free MSE must strictly beat AbsMax on weight reconstruction RMSE.
			mseNoStats, err := calibrate.CalibrateLinear(weights, outFeatures, inFeatures, nil, nil, calibrate.Config{
				Method:          calibrate.MethodMSE,
				Format:          format,
				RequireMMAAlign: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			if !(mseNoStats.ReconstructionRMSE < absMax.ReconstructionRMSE) {
				t.Errorf("%s data-free MSE ReconstructionRMSE (%.6f) did not strictly beat AbsMax (%.6f)",
					format, mseNoStats.ReconstructionRMSE, absMax.ReconstructionRMSE)
			}

			// All three calibrated methods must strictly beat AbsMax on activation-weighted output RMSE.
			for _, method := range []calibrate.Method{calibrate.MethodMSE, calibrate.MethodAWQ, calibrate.MethodSmoothQuant} {
				got, err := calibrate.CalibrateLinear(weights, outFeatures, inFeatures, stats, acts, calibrate.Config{
					Method:          method,
					Format:          format,
					RequireMMAAlign: true,
				})
				if err != nil {
					t.Fatalf("%s/%s: %v", format, method, err)
				}
				if got.CompressionRatio <= 3.0 {
					t.Errorf("%s/%s CompressionRatio = %.3fx, want > 3.0x", format, method, got.CompressionRatio)
				}
				t.Logf("%s/%s: weight_rmse=%.6f weighted_out_rmse=%.6f (absmax=%.6f) ratio=%.2fx",
					format, method, got.ReconstructionRMSE, got.WeightedOutputRMSE, absMax.WeightedOutputRMSE, got.CompressionRatio)
				if !(got.WeightedOutputRMSE < absMax.WeightedOutputRMSE) {
					t.Errorf("%s/%s WeightedOutputRMSE = %.6f, want strictly < AbsMax %.6f",
						format, method, got.WeightedOutputRMSE, absMax.WeightedOutputRMSE)
				}
			}

			// W4A4: SmoothQuant must strictly beat AbsMax when activations are also quantized.
			absMaxW4A4, err := calibrate.CalibrateLinear(weights, outFeatures, inFeatures, stats, acts, calibrate.Config{
				Method:          calibrate.MethodAbsMax,
				Format:          format,
				RequireMMAAlign: true,
				QuantizeActs:    true,
			})
			if err != nil {
				t.Fatal(err)
			}
			smoothW4A4, err := calibrate.CalibrateLinear(weights, outFeatures, inFeatures, stats, acts, calibrate.Config{
				Method:          calibrate.MethodSmoothQuant,
				Format:          format,
				RequireMMAAlign: true,
				QuantizeActs:    true,
			})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s W4A4: smoothquant_rmse=%.6f vs absmax_rmse=%.6f", format, smoothW4A4.WeightedOutputRMSE, absMaxW4A4.WeightedOutputRMSE)
			if !(smoothW4A4.WeightedOutputRMSE < absMaxW4A4.WeightedOutputRMSE) {
				t.Errorf("%s W4A4 SmoothQuant WeightedOutputRMSE = %.6f, want strictly < AbsMax %.6f",
					format, smoothW4A4.WeightedOutputRMSE, absMaxW4A4.WeightedOutputRMSE)
			}
		})
	}
}

// tinyLM is a deterministic 2-layer causal tiny transformer-style LM with
// salient outlier channels for testing end-to-end calibration, PPL, KL, and
// planted quantization mutants.
type tinyLM struct {
	vocab   int
	dModel  int
	dFF     int
	embed   []float32 // [vocab, dModel]
	salient []int
	layers  [2]tinyLayer
	lmHead  []float32 // [vocab, dModel]
}

type tinyLayer struct {
	upW   []float32 // [dFF, dModel]
	downW []float32 // [dModel, dFF]
	upQ   *calibrate.CalibratedLinear
	downQ *calibrate.CalibratedLinear
}

func newTinyLM(seed uint64) *tinyLM {
	const (
		vocab  = 64
		dModel = 64
		dFF    = 128
	)
	rng := rand.New(rand.NewPCG(seed, seed^0x517cc1b7))
	salient := []int{0, 17, 35, 52}
	salientModel := make(map[int]bool, len(salient))
	for _, c := range salient {
		salientModel[c] = true
	}
	salientFF := map[int]bool{3: true, 35: true, 67: true, 99: true}

	m := &tinyLM{
		vocab:   vocab,
		dModel:  dModel,
		dFF:     dFF,
		embed:   make([]float32, vocab*dModel),
		salient: salient,
		lmHead:  make([]float32, vocab*dModel),
	}
	for t := range vocab {
		for c := range dModel {
			v := float32(rng.NormFloat64() * 0.45)
			if salientModel[c] {
				// Token-dependent outlier magnitude (~60-100x).
				phase := float64((t*7+c*13)%11) - 5.0
				v = float32(phase * 14.0)
			}
			m.embed[t*dModel+c] = v
		}
	}
	for l := range m.layers {
		up := make([]float32, dFF*dModel)
		for r := range dFF {
			for c := range dModel {
				w := float32(rng.NormFloat64() * 0.14)
				if salientModel[c] {
					w = float32(rng.NormFloat64() * 0.008)
				}
				up[r*dModel+c] = w
			}
		}
		down := make([]float32, dModel*dFF)
		for r := range dModel {
			for c := range dFF {
				w := float32(rng.NormFloat64() * 0.12)
				if salientFF[c] {
					w = float32(rng.NormFloat64() * 0.006)
				}
				down[r*dFF+c] = w
			}
		}
		m.layers[l] = tinyLayer{upW: up, downW: down}
	}
	for v := range vocab {
		for c := range dModel {
			w := float32(rng.NormFloat64() * 0.35)
			if salientModel[c] {
				w = float32(rng.NormFloat64() * 0.004)
			}
			m.lmHead[v*dModel+c] = w
		}
	}
	return m
}

func silu(x float32) float32 {
	return float32(float64(x) / (1.0 + math.Exp(-float64(x))))
}

func matvecRef(w, x []float32, rows, cols int) []float32 {
	y := make([]float32, rows)
	for r := range rows {
		var acc float64
		row := w[r*cols : (r+1)*cols]
		for c, v := range row {
			acc += float64(v) * float64(x[c])
		}
		y[r] = float32(acc)
	}
	return y
}

func (m *tinyLM) forward(tokens []int32, collect bool) (logits [][]float32, upActs, downActs [2][]float32, err error) {
	T := len(tokens)
	h := make([][]float32, T)
	for t, tok := range tokens {
		if int(tok) < 0 || int(tok) >= m.vocab {
			return nil, upActs, downActs, errors.New("token out of range")
		}
		row := make([]float32, m.dModel)
		copy(row, m.embed[int(tok)*m.dModel:(int(tok)+1)*m.dModel])
		h[t] = row
	}
	salientFF := [4]int{3, 35, 67, 99}

	for l := range m.layers {
		xBatch := make([]float32, T*m.dModel)
		for t := range T {
			dst := xBatch[t*m.dModel : (t+1)*m.dModel]
			for c := range m.dModel {
				v := 0.65 * h[t][c]
				if t >= 1 {
					v += 0.25 * h[t-1][c]
				}
				if t >= 2 {
					v += 0.10 * h[t-2][c]
				}
				dst[c] = v
			}
		}
		if collect {
			upActs[l] = append(upActs[l], xBatch...)
		}
		var uBatch []float32
		if m.layers[l].upQ != nil {
			uBatch, err = m.layers[l].upQ.ForwardBatch(xBatch)
			if err != nil {
				return nil, upActs, downActs, err
			}
		} else {
			uBatch = make([]float32, T*m.dFF)
			for t := range T {
				copy(uBatch[t*m.dFF:], matvecRef(m.layers[l].upW, xBatch[t*m.dModel:(t+1)*m.dModel], m.dFF, m.dModel))
			}
		}
		for t := range T {
			u := uBatch[t*m.dFF : (t+1)*m.dFF]
			for i := range u {
				u[i] = silu(u[i])
			}
			for _, sc := range salientFF {
				u[sc] *= 40.0
			}
		}
		if collect {
			downActs[l] = append(downActs[l], uBatch...)
		}
		var dBatch []float32
		if m.layers[l].downQ != nil {
			dBatch, err = m.layers[l].downQ.ForwardBatch(uBatch)
			if err != nil {
				return nil, upActs, downActs, err
			}
		} else {
			dBatch = make([]float32, T*m.dModel)
			for t := range T {
				copy(dBatch[t*m.dModel:], matvecRef(m.layers[l].downW, uBatch[t*m.dFF:(t+1)*m.dFF], m.dModel, m.dFF))
			}
		}
		nextH := make([][]float32, T)
		for t := range T {
			out := make([]float32, m.dModel)
			d := dBatch[t*m.dModel : (t+1)*m.dModel]
			for c := range m.dModel {
				out[c] = h[t][c] + 0.5*d[c]
			}
			nextH[t] = out
		}
		h = nextH
	}

	logits = make([][]float32, T)
	for t := range T {
		logits[t] = matvecRef(m.lmHead, h[t], m.vocab, m.dModel)
	}
	return logits, upActs, downActs, nil
}

func (m *tinyLM) Logits(tokens []int32) ([][]float32, error) {
	logits, _, _, err := m.forward(tokens, false)
	return logits, err
}

func (m *tinyLM) sampleSequences(seed uint64, count, seqLen int) [][]int32 {
	rng := rand.New(rand.NewPCG(seed, seed^0xabcdef01))
	seqs := make([][]int32, count)
	for i := range count {
		seq := make([]int32, seqLen)
		seq[0] = int32(rng.IntN(m.vocab))
		for t := 1; t < seqLen; t++ {
			logits, err := m.Logits(seq[:t])
			if err != nil {
				panic(err)
			}
			row := logits[t-1]
			// Sample from softmax(row / 0.8) so baseline perplexity is realistic.
			maxV := math.Inf(-1)
			for _, v := range row {
				if float64(v) > maxV {
					maxV = float64(v)
				}
			}
			probs := make([]float64, len(row))
			var sum float64
			for j, v := range row {
				p := math.Exp((float64(v) - maxV) / 0.8)
				probs[j] = p
				sum += p
			}
			u := rng.Float64() * sum
			var acc float64
			chosen := len(row) - 1
			for j, p := range probs {
				acc += p
				if acc >= u {
					chosen = j
					break
				}
			}
			seq[t] = int32(chosen)
		}
		seqs[i] = seq
	}
	return seqs
}

func (m *tinyLM) calibrate(t *testing.T, calibSeqs [][]int32, cfg calibrate.Config) (*tinyLM, map[string]*calibrate.CalibratedLinear) {
	t.Helper()
	var upStats, downStats [2]*calibrate.ActStats
	var upAll, downAll [2][]float32
	for l := range m.layers {
		var err error
		if upStats[l], err = calibrate.NewActStats(m.dModel); err != nil {
			t.Fatal(err)
		}
		if downStats[l], err = calibrate.NewActStats(m.dFF); err != nil {
			t.Fatal(err)
		}
	}
	for _, seq := range calibSeqs {
		_, uA, dA, err := m.forward(seq, true)
		if err != nil {
			t.Fatal(err)
		}
		for l := range m.layers {
			if err := upStats[l].Observe(uA[l]); err != nil {
				t.Fatal(err)
			}
			if err := downStats[l].Observe(dA[l]); err != nil {
				t.Fatal(err)
			}
			upAll[l] = append(upAll[l], uA[l]...)
			downAll[l] = append(downAll[l], dA[l]...)
		}
	}

	q := *m
	layers := make(map[string]*calibrate.CalibratedLinear, 4)
	names := [2][2]string{
		{"model.layers.0.mlp.up_proj", "model.layers.0.mlp.down_proj"},
		{"model.layers.1.mlp.up_proj", "model.layers.1.mlp.down_proj"},
	}
	for l := range q.layers {
		upQ, err := calibrate.CalibrateLinear(m.layers[l].upW, m.dFF, m.dModel, upStats[l], upAll[l], cfg)
		if err != nil {
			t.Fatal(err)
		}
		downQ, err := calibrate.CalibrateLinear(m.layers[l].downW, m.dModel, m.dFF, downStats[l], downAll[l], cfg)
		if err != nil {
			t.Fatal(err)
		}
		q.layers[l].upQ = upQ
		q.layers[l].downQ = downQ
		layers[names[l][0]] = upQ
		layers[names[l][1]] = downQ
	}
	return &q, layers
}

func TestTinyLMPerplexityAndKL(t *testing.T) {
	base := newTinyLM(11)
	calibSeqs := base.sampleSequences(101, 8, 12)
	evalSeqs := base.sampleSequences(202, 16, 16)

	// Self-evaluation oracle: zero degradation.
	selfRes, err := calibrate.EvalPerplexity(base, base, evalSeqs)
	if err != nil {
		t.Fatal(err)
	}
	if selfRes.TokensScored != 16*15 {
		t.Fatalf("TokensScored = %d, want %d", selfRes.TokensScored, 16*15)
	}
	if selfRes.DeltaPPL != 0 || selfRes.MeanKL != 0 || selfRes.MaxTokenNLLDelta != 0 || selfRes.Top1Agreement != 1.0 {
		t.Fatalf("self eval not exact zero-diff: %+v", selfRes)
	}
	if math.Abs(selfRes.BasePPL-math.Exp(selfRes.BaseNLL)) > 1e-12 {
		t.Fatalf("BasePPL (%v) != exp(BaseNLL) (%v)", selfRes.BasePPL, math.Exp(selfRes.BaseNLL))
	}

	for _, format := range []calibrate.Format{calibrate.FormatNVFP4, calibrate.FormatINT4} {
		t.Run(string(format), func(t *testing.T) {
			absModel, absLayers := base.calibrate(t, calibSeqs, calibrate.Config{
				Method:          calibrate.MethodAbsMax,
				Format:          format,
				RequireMMAAlign: true,
			})
			absEval, err := calibrate.EvalPerplexity(base, absModel, evalSeqs)
			if err != nil {
				t.Fatal(err)
			}
			var absSlice []*calibrate.CalibratedLinear
			for _, l := range absLayers {
				absSlice = append(absSlice, l)
			}
			vram := calibrate.SummarizeVRAM(absSlice)
			if vram.CompressionRatio <= 3.0 {
				t.Errorf("%s VRAM CompressionRatio = %.2fx, want > 3.0x", format, vram.CompressionRatio)
			}
			t.Logf("%s/absmax: base_ppl=%.4f quant_ppl=%.4f delta_ppl=%+.4f mean_kl=%.6f top1=%.2f%% vram=%.2fx",
				format, absEval.BasePPL, absEval.QuantPPL, absEval.DeltaPPL, absEval.MeanKL, 100*absEval.Top1Agreement, vram.CompressionRatio)

			for _, method := range []calibrate.Method{calibrate.MethodMSE, calibrate.MethodAWQ, calibrate.MethodSmoothQuant} {
				qModel, _ := base.calibrate(t, calibSeqs, calibrate.Config{
					Method:          method,
					Format:          format,
					RequireMMAAlign: true,
				})
				ev, err := calibrate.EvalPerplexity(base, qModel, evalSeqs)
				if err != nil {
					t.Fatal(err)
				}
				t.Logf("%s/%s: quant_ppl=%.4f delta_ppl=%+.4f mean_kl=%.6f top1=%.2f%%",
					format, method, ev.QuantPPL, ev.DeltaPPL, ev.MeanKL, 100*ev.Top1Agreement)

				if !(ev.QuantPPL < absEval.QuantPPL) {
					t.Errorf("%s/%s QuantPPL = %.6f, want strictly < AbsMax %.6f", format, method, ev.QuantPPL, absEval.QuantPPL)
				}
				if !(ev.MeanKL < absEval.MeanKL) {
					t.Errorf("%s/%s MeanKL = %.6f, want strictly < AbsMax %.6f", format, method, ev.MeanKL, absEval.MeanKL)
				}
				if math.Abs(ev.DeltaPPL-(ev.QuantPPL-ev.BasePPL)) > 1e-12 {
					t.Errorf("DeltaPPL mismatch: %v vs %v", ev.DeltaPPL, ev.QuantPPL-ev.BasePPL)
				}
				if math.Abs(ev.PPLRatio-(ev.QuantPPL/ev.BasePPL)) > 1e-12 {
					t.Errorf("PPLRatio mismatch: %v vs %v", ev.PPLRatio, ev.QuantPPL/ev.BasePPL)
				}
			}
		})
	}
}

func TestWriteModelOptNVFP4RoundTrip(t *testing.T) {
	base := newTinyLM(19)
	calibSeqs := base.sampleSequences(303, 4, 10)
	_, layers := base.calibrate(t, calibSeqs, calibrate.Config{
		Method:          calibrate.MethodAWQ,
		Format:          calibrate.FormatNVFP4,
		RequireMMAAlign: true,
	})
	// Include an all-zero layer to verify positive finite weight_scale_2 handling.
	zeroLayer, err := calibrate.CalibrateLinear(make([]float32, 16*64), 16, 64, nil, nil, calibrate.Config{
		Method:          calibrate.MethodAbsMax,
		Format:          calibrate.FormatNVFP4,
		RequireMMAAlign: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	layers["model.layers.0.mlp.zero_proj"] = zeroLayer

	dir := t.TempDir()
	if err := calibrate.WriteModelOptNVFP4(dir, layers); err != nil {
		t.Fatal(err)
	}

	cfgBytes, err := os.ReadFile(filepath.Join(dir, ckpt.QuantConfigFile))
	if err != nil {
		t.Fatal(err)
	}
	qc, err := ckpt.ParseQuantConfig(cfgBytes)
	if err != nil {
		t.Fatalf("ckpt.ParseQuantConfig failed: %v", err)
	}
	if qc.Producer.Name != "modelopt" || qc.Quantization.QuantAlgo != "NVFP4" || qc.Quantization.GroupSize != 16 {
		t.Fatalf("parsed QuantConfig = %+v, want modelopt NVFP4 group_size=16", qc)
	}

	sf, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatalf("safetensors.Open failed: %v", err)
	}
	defer sf.Close()

	for prefix, wantLayer := range layers {
		got, err := ckpt.ReadNVFP4Linear(sf, prefix)
		if err != nil {
			t.Fatalf("ckpt.ReadNVFP4Linear(%q) failed: %v", prefix, err)
		}
		if got.Weight.Rows != wantLayer.OutFeatures || got.Weight.Cols != wantLayer.InFeatures {
			t.Errorf("%s shape = %dx%d, want %dx%d", prefix, got.Weight.Rows, got.Weight.Cols, wantLayer.OutFeatures, wantLayer.InFeatures)
		}
		if !bytes.Equal(got.Weight.Packed, wantLayer.NVFP4.Packed) {
			t.Errorf("%s Packed bytes differ after ModelOpt roundtrip", prefix)
		}
		if !bytes.Equal(got.Weight.Scales, wantLayer.NVFP4.Scales) {
			t.Errorf("%s Scales bytes differ after ModelOpt roundtrip", prefix)
		}
		if got.Weight.TensorScale != wantLayer.NVFP4.TensorScale {
			t.Errorf("%s TensorScale = %v, want %v", prefix, got.Weight.TensorScale, wantLayer.NVFP4.TensorScale)
		}
		if !(got.InputScale > 0) || math.IsInf(float64(got.InputScale), 0) {
			t.Errorf("%s InputScale = %v, want positive finite", prefix, got.InputScale)
		}
		gotDeq, err := got.Weight.Dequantize()
		if err != nil {
			t.Fatalf("%s Dequantize: %v", prefix, err)
		}
		wantDeq, err := wantLayer.NVFP4.Dequantize()
		if err != nil {
			t.Fatalf("%s want Dequantize: %v", prefix, err)
		}
		for i := range wantDeq {
			if gotDeq[i] != wantDeq[i] {
				t.Fatalf("%s dequant[%d] = %v, want %v", prefix, i, gotDeq[i], wantDeq[i])
			}
		}
	}
}

func TestWriteQualityPairJSONLCompatibleWithReceipt(t *testing.T) {
	base := newTinyLM(29)
	calibSeqs := base.sampleSequences(404, 6, 10)
	// Generate 100 eval items so receipt.MinQualityN (100) is satisfied!
	evalSeqs := base.sampleSequences(505, receipt.MinQualityN, 8)
	qModel, _ := base.calibrate(t, calibSeqs, calibrate.Config{
		Method:          calibrate.MethodAWQ,
		Format:          calibrate.FormatNVFP4,
		RequireMMAAlign: true,
	})
	evalRes, err := calibrate.EvalPerplexity(base, qModel, evalSeqs)
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		metric        string
		receiptMetric receipt.QualityMetric
		maxDrop       float64
	}{
		{"mean_logprob", receipt.MetricMeanLogprob, 0.5},
		{"kl_mean", receipt.MetricKLMean, 0.5},
	} {
		t.Run(tc.metric, func(t *testing.T) {
			var baseBuf, candBuf bytes.Buffer
			if err := calibrate.WriteQualityPairFiles(&baseBuf, &candBuf, evalRes.PerItem, tc.metric); err != nil {
				t.Fatal(err)
			}

			// Verify every line has only allowed receipt/ais qualitypair keys.
			for _, raw := range [][]byte{baseBuf.Bytes(), candBuf.Bytes()} {
				lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
				if len(lines) != receipt.MinQualityN {
					t.Fatalf("got %d JSONL rows, want %d", len(lines), receipt.MinQualityN)
				}
				for idx, line := range lines {
					dec := json.NewDecoder(strings.NewReader(line))
					dec.DisallowUnknownFields()
					var row struct {
						Item    string   `json:"item"`
						Score   *float64 `json:"score"`
						NTokens *int64   `json:"n_tokens"`
					}
					if err := dec.Decode(&row); err != nil {
						t.Fatalf("line %d decode failed: %v (%s)", idx+1, err, line)
					}
					if row.Item == "" || row.Score == nil || math.IsNaN(*row.Score) || math.IsInf(*row.Score, 0) {
						t.Fatalf("line %d invalid row: %+v", idx+1, row)
					}
				}
			}

			// Feed directly into nvidia/x/host/receipt.ScoreFiles (identical schema to ais qualitypair).
			sf := receipt.ScoreFiles{Base: baseBuf.Bytes(), Cand: candBuf.Bytes()}
			r := &receipt.Receipt{
				Quality: &receipt.Quality{
					Eval:               "tiny-lm-eval",
					EvalSetSHA256:      receipt.DigestBytes([]byte("tiny-lm-eval")),
					Scorer:             "calibrate-test/v1",
					Metric:             tc.receiptMetric,
					MinN:               receipt.MinQualityN,
					Seed:               1,
					BootstrapResamples: 200,
					BaseScoresSHA256:   receipt.DigestBytes(baseBuf.Bytes()),
					CandScoresSHA256:   receipt.DigestBytes(candBuf.Bytes()),
					MaxDrop:            tc.maxDrop,
				},
			}
			qSec, err := sf.RunQuality(context.Background(), r)
			if err != nil {
				t.Fatalf("receipt.ScoreFiles.RunQuality(%s) failed: %v", tc.metric, err)
			}
			if qSec.N != receipt.MinQualityN {
				t.Errorf("receipt N = %d, want %d", qSec.N, receipt.MinQualityN)
			}
			if tc.metric == "kl_mean" {
				if qSec.BaseMean != 0 {
					t.Errorf("kl_mean BaseMean = %v, want 0", qSec.BaseMean)
				}
				if math.Abs(qSec.CandMean-evalRes.MeanKL) > 1e-12 {
					t.Errorf("kl_mean CandMean = %v, want %v", qSec.CandMean, evalRes.MeanKL)
				}
			} else {
				if math.Abs(qSec.BaseMean-(-evalRes.BaseNLL)) > 1e-12 {
					t.Errorf("mean_logprob BaseMean = %v, want %v", qSec.BaseMean, -evalRes.BaseNLL)
				}
				if math.Abs(qSec.CandMean-(-evalRes.QuantNLL)) > 1e-12 {
					t.Errorf("mean_logprob CandMean = %v, want %v", qSec.CandMean, -evalRes.QuantNLL)
				}
			}
		})
	}
}

// TestPlantedMutantsDegradePerplexityAndKL proves that EvalPerplexity sharply
// catches two concrete NVFP4 corruption mutants: corrupted E4M3 block scales
// and swapped E2M1 nibbles.
func TestPlantedMutantsDegradePerplexityAndKL(t *testing.T) {
	base := newTinyLM(37)
	calibSeqs := base.sampleSequences(606, 8, 12)
	evalSeqs := base.sampleSequences(707, 16, 16)

	goodModel, _ := base.calibrate(t, calibSeqs, calibrate.Config{
		Method:          calibrate.MethodAWQ,
		Format:          calibrate.FormatNVFP4,
		RequireMMAAlign: true,
	})
	goodEval, err := calibrate.EvalPerplexity(base, goodModel, evalSeqs)
	if err != nil {
		t.Fatal(err)
	}

	cloneWithMutation := func(mutate func(cl *calibrate.CalibratedLinear)) *tinyLM {
		m := *goodModel
		for l := range m.layers {
			upCopy := *m.layers[l].upQ
			upW := *upCopy.NVFP4
			upW.Packed = append([]byte(nil), upW.Packed...)
			upW.Scales = append([]uint8(nil), upW.Scales...)
			upCopy.NVFP4 = &upW
			mutate(&upCopy)
			m.layers[l].upQ = &upCopy

			downCopy := *m.layers[l].downQ
			downW := *downCopy.NVFP4
			downW.Packed = append([]byte(nil), downW.Packed...)
			downW.Scales = append([]uint8(nil), downW.Scales...)
			downCopy.NVFP4 = &downW
			mutate(&downCopy)
			m.layers[l].downQ = &downCopy
		}
		return &m
	}

	// Mutant 1: corrupt NVFP4 E4M3 block scales (shift exponent down by 2 steps / corrupt).
	corruptScaleModel := cloneWithMutation(func(cl *calibrate.CalibratedLinear) {
		for i, c := range cl.NVFP4.Scales {
			if c >= 24 {
				cl.NVFP4.Scales[i] = c - 16 // 4x smaller scale
			} else if c > 0 {
				cl.NVFP4.Scales[i] = c + 16
			}
		}
	})
	corruptEval, err := calibrate.EvalPerplexity(base, corruptScaleModel, evalSeqs)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("good:    delta_ppl=%+.4f mean_kl=%.6f top1=%.2f%%", goodEval.DeltaPPL, goodEval.MeanKL, 100*goodEval.Top1Agreement)
	t.Logf("mutant1 (corrupt scales): delta_ppl=%+.4f mean_kl=%.6f top1=%.2f%%", corruptEval.DeltaPPL, corruptEval.MeanKL, 100*corruptEval.Top1Agreement)
	if !(corruptEval.MeanKL > goodEval.MeanKL*5.0) {
		t.Errorf("corrupted-scale mutant MeanKL = %.6f, want > 5x good %.6f", corruptEval.MeanKL, goodEval.MeanKL)
	}
	if !(corruptEval.DeltaPPL > goodEval.DeltaPPL*2.0 && corruptEval.QuantPPL > goodEval.QuantPPL) {
		t.Errorf("corrupted-scale mutant did not sharply spike PPL: got QuantPPL=%.4f (Delta=%+.4f), good QuantPPL=%.4f (Delta=%+.4f)",
			corruptEval.QuantPPL, corruptEval.DeltaPPL, goodEval.QuantPPL, goodEval.DeltaPPL)
	}
	if !(corruptEval.Top1Agreement < goodEval.Top1Agreement) {
		t.Errorf("corrupted-scale mutant Top1Agreement = %.4f, want < good %.4f", corruptEval.Top1Agreement, goodEval.Top1Agreement)
	}

	// Mutant 2: swap low/high nibbles in every packed byte.
	swappedModel := cloneWithMutation(func(cl *calibrate.CalibratedLinear) {
		for i, b := range cl.NVFP4.Packed {
			cl.NVFP4.Packed[i] = (b << 4) | (b >> 4)
		}
	})
	swappedEval, err := calibrate.EvalPerplexity(base, swappedModel, evalSeqs)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("mutant2 (swapped nibbles): delta_ppl=%+.4f mean_kl=%.6f top1=%.2f%%", swappedEval.DeltaPPL, swappedEval.MeanKL, 100*swappedEval.Top1Agreement)
	if !(swappedEval.MeanKL > goodEval.MeanKL*5.0) {
		t.Errorf("swapped-nibble mutant MeanKL = %.6f, want > 5x good %.6f", swappedEval.MeanKL, goodEval.MeanKL)
	}
	if !(swappedEval.QuantPPL > goodEval.QuantPPL) {
		t.Errorf("swapped-nibble mutant QuantPPL = %.4f, want > good %.4f", swappedEval.QuantPPL, goodEval.QuantPPL)
	}
	if !(swappedEval.Top1Agreement < goodEval.Top1Agreement) {
		t.Errorf("swapped-nibble mutant Top1Agreement = %.4f, want < good %.4f", swappedEval.Top1Agreement, goodEval.Top1Agreement)
	}
}

// TestPermutedChannelCalibrationMutant proves that misaligned/shuffled ActStats
// strictly degrade AWQ and SmoothQuant output RMSE relative to aligned calibration.
func TestPermutedChannelCalibrationMutant(t *testing.T) {
	const (
		outFeatures = 128
		inFeatures  = 128
		batch       = 32
	)
	salient := []int{0, 23, 67, 113}
	weights, acts, alignedStats, err := makeOutlierLayer(53, outFeatures, inFeatures, batch, salient)
	if err != nil {
		t.Fatal(err)
	}

	// Build permuted activations (rotate channels by +5 so outlier stats land on
	// non-outlier channels).
	permActs := make([]float32, len(acts))
	for b := range batch {
		src := acts[b*inFeatures : (b+1)*inFeatures]
		dst := permActs[b*inFeatures : (b+1)*inFeatures]
		for c := range inFeatures {
			dst[(c+5)%inFeatures] = src[c]
		}
	}
	permStats, err := calibrate.NewActStats(inFeatures)
	if err != nil {
		t.Fatal(err)
	}
	if err := permStats.Observe(permActs); err != nil {
		t.Fatal(err)
	}

	for _, method := range []calibrate.Method{calibrate.MethodAWQ, calibrate.MethodSmoothQuant} {
		t.Run(string(method), func(t *testing.T) {
			aligned, err := calibrate.CalibrateLinear(weights, outFeatures, inFeatures, alignedStats, acts, calibrate.Config{
				Method:          method,
				Format:          calibrate.FormatNVFP4,
				RequireMMAAlign: true,
			})
			if err != nil {
				t.Fatal(err)
			}
			// Pass permuted stats AND permuted calibration samples (so AWQ picks scales
			// for the wrong channels), then evaluate both layers on the REAL activations!
			misaligned, err := calibrate.CalibrateLinear(weights, outFeatures, inFeatures, permStats, permActs, calibrate.Config{
				Method:          method,
				Format:          calibrate.FormatNVFP4,
				RequireMMAAlign: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			refOut := make([]float32, batch*outFeatures)
			for b := range batch {
				copy(refOut[b*outFeatures:], matvecRef(weights, acts[b*inFeatures:(b+1)*inFeatures], outFeatures, inFeatures))
			}
			alignedOut, err := aligned.ForwardBatch(acts)
			if err != nil {
				t.Fatal(err)
			}
			misalignedOut, err := misaligned.ForwardBatch(acts)
			if err != nil {
				t.Fatal(err)
			}
			alignedRMSE := rmseSlices(refOut, alignedOut)
			misalignedRMSE := rmseSlices(refOut, misalignedOut)
			t.Logf("%s: aligned_rmse=%.6f misaligned_rmse=%.6f", method, alignedRMSE, misalignedRMSE)
			if !(misalignedRMSE > alignedRMSE*1.5) {
				t.Errorf("%s permuted-channel mutant RMSE = %.6f, want > 1.5x aligned %.6f", method, misalignedRMSE, alignedRMSE)
			}
		})
	}
}

func rmseSlices(a, b []float32) float64 {
	var sse float64
	for i := range a {
		d := float64(a[i]) - float64(b[i])
		sse += d * d
	}
	return math.Sqrt(sse / float64(len(a)))
}

func TestReportAndHardwarePending(t *testing.T) {
	w := make([]float32, 64*64)
	for i := range w {
		w[i] = float32(math.Cos(float64(i) * 0.13))
	}
	cl, err := calibrate.CalibrateLinear(w, 64, 64, nil, nil, calibrate.Config{
		Method:          calibrate.MethodMSE,
		Format:          calibrate.FormatNVFP4,
		RequireMMAAlign: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	vram := calibrate.SummarizeVRAM([]*calibrate.CalibratedLinear{cl})
	if vram.EvidenceLabel != calibrate.EvidenceDerived {
		t.Errorf("VRAM EvidenceLabel = %q, want %q", vram.EvidenceLabel, calibrate.EvidenceDerived)
	}
	if vram.CompressionRatio <= 3.0 || vram.SavedPct <= 66.0 {
		t.Errorf("unexpected VRAM summary: %+v", vram)
	}

	lat := calibrate.UnmeasuredLatency("nvfp4_gemv_64x64")
	if lat.EvidenceLabel != calibrate.EvidenceUnmeasured {
		t.Errorf("UnmeasuredLatency label = %q, want %q", lat.EvidenceLabel, calibrate.EvidenceUnmeasured)
	}
	if err := calibrate.HardwareLatencyStatus(lat); !errors.Is(err, cuda.ErrHardwarePending) {
		t.Errorf("HardwareLatencyStatus(unmeasured) = %v, want ErrHardwarePending", err)
	}
	measured := calibrate.LatencyBench{
		EvidenceLabel: calibrate.EvidenceMeasured,
		Device:        "GB10",
		Arch:          "sm_121a",
		Driver:        "580.173.02",
		CUDAVersion:   "13.5",
		Workload:      "nvfp4_gemv_64x64",
		BaseMedianUS:  20.0,
		QuantMedianUS: 8.0,
		Speedup:       2.5,
	}
	if err := calibrate.HardwareLatencyStatus(measured); err != nil {
		t.Errorf("HardwareLatencyStatus(measured) = %v, want nil", err)
	}

	rep := &calibrate.PipelineReport{
		Title:         "Test Calibration Report",
		ModelSource:   "synthetic-64x64",
		EvidenceLabel: calibrate.EvidenceGenerated,
		Layers:        1,
		VRAM:          vram,
		Comparisons: []calibrate.MethodComparison{{
			Method:             cl.Method,
			Format:             cl.Format,
			ReconstructionRMSE: cl.ReconstructionRMSE,
			WeightedOutputRMSE: cl.WeightedOutputRMSE,
			VRAM:               vram,
		}},
		Latency: lat,
	}
	var jsonBuf, mdBuf bytes.Buffer
	if err := rep.WriteJSON(&jsonBuf); err != nil {
		t.Fatal(err)
	}
	if err := rep.WriteMarkdown(&mdBuf); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(mdBuf.String(), "UNMEASURED") || !strings.Contains(mdBuf.String(), "DERIVED") {
		t.Errorf("markdown report missing provenance labels:\n%s", mdBuf.String())
	}
	var decoded calibrate.PipelineReport
	if err := json.Unmarshal(jsonBuf.Bytes(), &decoded); err != nil {
		t.Fatalf("report JSON did not unmarshal: %v", err)
	}
	if decoded.Layers != 1 || decoded.Latency.EvidenceLabel != calibrate.EvidenceUnmeasured {
		t.Errorf("decoded report mismatch: %+v", decoded)
	}
}

type stubStepper struct {
	logits [][]float32
}

func (s stubStepper) Logits([]int32) ([][]float32, error) {
	return s.logits, nil
}

func TestFailClosedErrorPaths(t *testing.T) {
	goodW := make([]float32, 16*64)
	for i := range goodW {
		goodW[i] = 0.25
	}
	goodStats, err := calibrate.NewActStats(64)
	if err != nil {
		t.Fatal(err)
	}
	goodAct := make([]float32, 64)
	for i := range goodAct {
		goodAct[i] = 1.0
	}
	if err := goodStats.Observe(goodAct); err != nil {
		t.Fatal(err)
	}

	// Non-finite weights.
	nanW := append([]float32(nil), goodW...)
	nanW[5] = float32(math.NaN())
	infW := append([]float32(nil), goodW...)
	infW[7] = float32(math.Inf(1))

	nanAct := append([]float32(nil), goodAct...)
	nanAct[3] = float32(math.NaN())

	badStats32, err := calibrate.NewActStats(32)
	if err != nil {
		t.Fatal(err)
	}
	emptyStats64, err := calibrate.NewActStats(64)
	if err != nil {
		t.Fatal(err)
	}

	calCases := []struct {
		name  string
		w     []float32
		out   int
		in    int
		stats *calibrate.ActStats
		acts  []float32
		cfg   calibrate.Config
	}{
		{"zero_out", goodW, 0, 64, nil, nil, calibrate.Config{}},
		{"neg_in", goodW, 16, -64, nil, nil, calibrate.Config{}},
		{"not_mult_16", make([]float32, 16*24), 16, 24, nil, nil, calibrate.Config{}},
		{"not_mult_64_mma", make([]float32, 16*32), 16, 32, nil, nil, calibrate.Config{RequireMMAAlign: true}},
		{"len_mismatch", goodW[:10], 16, 64, nil, nil, calibrate.Config{}},
		{"nan_weight", nanW, 16, 64, nil, nil, calibrate.Config{}},
		{"inf_weight", infW, 16, 64, nil, nil, calibrate.Config{}},
		{"nan_sample_act", goodW, 16, 64, goodStats, nanAct, calibrate.Config{Method: calibrate.MethodAWQ}},
		{"bad_method", goodW, 16, 64, nil, nil, calibrate.Config{Method: "bogus"}},
		{"bad_format", goodW, 16, 64, nil, nil, calibrate.Config{Format: "fp3"}},
		{"awq_nil_stats", goodW, 16, 64, nil, nil, calibrate.Config{Method: calibrate.MethodAWQ}},
		{"awq_empty_stats", goodW, 16, 64, emptyStats64, nil, calibrate.Config{Method: calibrate.MethodAWQ}},
		{"smooth_nil_stats", goodW, 16, 64, nil, nil, calibrate.Config{Method: calibrate.MethodSmoothQuant}},
		{"stats_dim_mismatch", goodW, 16, 64, badStats32, nil, calibrate.Config{Method: calibrate.MethodAbsMax}},
		{"bad_smooth_alpha", goodW, 16, 64, goodStats, nil, calibrate.Config{Method: calibrate.MethodSmoothQuant, SmoothAlpha: 1.5}},
		{"bad_int4_group", goodW, 16, 64, nil, nil, calibrate.Config{Format: calibrate.FormatINT4, GroupSize: 24}},
	}
	for _, tc := range calCases {
		t.Run("calibrate/"+tc.name, func(t *testing.T) {
			if _, err := calibrate.CalibrateLinear(tc.w, tc.out, tc.in, tc.stats, tc.acts, tc.cfg); err == nil {
				t.Fatalf("CalibrateLinear(%s) succeeded, want error", tc.name)
			}
		})
	}

	// WriteModelOptNVFP4 rejects INT4 and non-64-aligned layers.
	int4Layer, err := calibrate.CalibrateLinear(goodW, 16, 64, nil, nil, calibrate.Config{Format: calibrate.FormatINT4})
	if err != nil {
		t.Fatal(err)
	}
	if err := calibrate.WriteModelOptNVFP4(t.TempDir(), map[string]*calibrate.CalibratedLinear{"l": int4Layer}); err == nil {
		t.Error("WriteModelOptNVFP4 accepted INT4 layer, want error")
	}
	nvfp4k32, err := calibrate.CalibrateLinear(make([]float32, 16*32), 16, 32, nil, nil, calibrate.Config{Format: calibrate.FormatNVFP4})
	if err != nil {
		t.Fatal(err)
	}
	if err := calibrate.WriteModelOptNVFP4(t.TempDir(), map[string]*calibrate.CalibratedLinear{"l": nvfp4k32}); err == nil {
		t.Error("WriteModelOptNVFP4 accepted K=32 layer, want error")
	}
	if err := calibrate.WriteModelOptNVFP4(t.TempDir(), nil); err == nil {
		t.Error("WriteModelOptNVFP4 accepted empty layers, want error")
	}

	// EvalPerplexity & WriteQualityPairJSONL error paths.
	stub := stubStepper{logits: [][]float32{{1, 2, 3, 4}, {1, 2, 3, 4}}}
	nanStub := stubStepper{logits: [][]float32{{1, float32(math.NaN()), 3, 4}, {1, 2, 3, 4}}}
	if _, err := calibrate.EvalPerplexity(nil, stub, [][]int32{{0, 1}}); err == nil {
		t.Error("EvalPerplexity accepted nil base")
	}
	if _, err := calibrate.EvalPerplexity(stub, stub, nil); err == nil {
		t.Error("EvalPerplexity accepted empty sequences")
	}
	if _, err := calibrate.EvalPerplexity(stub, stub, [][]int32{{0}}); err == nil {
		t.Error("EvalPerplexity accepted length-1 sequence")
	}
	if _, err := calibrate.EvalPerplexity(stub, stub, [][]int32{{0, 999}}); err == nil {
		t.Error("EvalPerplexity accepted out-of-vocab target token")
	}
	if _, err := calibrate.EvalPerplexity(stub, nanStub, [][]int32{{0, 1}}); err == nil {
		t.Error("EvalPerplexity accepted NaN quantized logit")
	}
	var buf bytes.Buffer
	if err := calibrate.WriteQualityPairJSONL(&buf, []calibrate.ItemScore{{ID: "a", TokensScored: 4}}, "unknown_metric"); err == nil {
		t.Error("WriteQualityPairJSONL accepted unknown metric")
	}
	if err := calibrate.WriteQualityPairJSONL(&buf, []calibrate.ItemScore{{ID: "a", MeanKL: -0.1, TokensScored: 4}}, "kl_mean"); err == nil {
		t.Error("WriteQualityPairJSONL accepted negative kl_mean")
	}
	if err := calibrate.WriteQualityPairJSONL(&buf, []calibrate.ItemScore{
		{ID: "dup", TokensScored: 4},
		{ID: "dup", TokensScored: 4},
	}, "mean_logprob"); err == nil {
		t.Error("WriteQualityPairJSONL accepted duplicate IDs")
	}
	if _, err := calibrate.ParseMethod("invalid"); err == nil {
		t.Error("ParseMethod accepted invalid")
	}
	if _, err := calibrate.ParseFormat("invalid"); err == nil {
		t.Error("ParseFormat accepted invalid")
	}
}
