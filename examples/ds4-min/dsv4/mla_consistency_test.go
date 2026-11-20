package dsv4

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"testing"
)

// mlaConsistencyBackend implements a tiny Multi-Head Latent Attention (MLA)
// transformer layer with two distinct evaluation paths:
//   - EvalBatch (prefill): unabsorbed / materialized K = W_UK*c, V = W_UV*c
//   - Eval (decode): weight-absorbed queries q_abs = W_UK^T*q and output
//     projection W_absO = W_O*W_UV against cached latents c
//
// In exact real arithmetic both paths are identical; in float32 (and with
// optional float16 latent caching) they legitimately differ by small rounding
// error, matching Row 6.
type mlaConsistencyBackend struct {
	vocab, modelDim, heads, headDim, latentDim int
	emb                                        []float32 // [vocab x modelDim]
	wDKV                                       []float32 // [latentDim x modelDim]
	wQ                                         [][]float32
	wUK                                        [][]float32
	wUV                                        [][]float32
	wO                                         [][]float32
	wAbsO                                      [][]float32 // W_O[h] * W_UV[h]
	wLM                                        []float32   // [vocab x modelDim]

	// Observability counters confirming both prefill and decode paths ran.
	prefillCalls int
	decodeCalls  int

	// Legitimate precision option and negative-control mutant knobs.
	fp16LatentDecode  bool
	corruptAbsorbedV  float32
	wrongDecodeScale  bool
	dropLastDecodeKV  bool
	decodeLogitOffset float32
	flipTop1ClosePair bool
}

var (
	_ Backend        = (*mlaConsistencyBackend)(nil)
	_ BatchEvaluator = (*mlaConsistencyBackend)(nil)
)

func newMLAConsistencyBackend() *mlaConsistencyBackend {
	const (
		vocab     = 12
		modelDim  = 16
		heads     = 4
		headDim   = 8
		latentDim = 6
	)
	state := uint64(0x6d6c613036)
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
	b := &mlaConsistencyBackend{
		vocab:     vocab,
		modelDim:  modelDim,
		heads:     heads,
		headDim:   headDim,
		latentDim: latentDim,
		emb:       fill(vocab*modelDim, 0.35),
		wDKV:      fill(latentDim*modelDim, 0.25),
		wQ:        make([][]float32, heads),
		wUK:       make([][]float32, heads),
		wUV:       make([][]float32, heads),
		wO:        make([][]float32, heads),
		wAbsO:     make([][]float32, heads),
		wLM:       fill(vocab*modelDim, 0.25),
	}
	for h := 0; h < heads; h++ {
		b.wQ[h] = fill(headDim*modelDim, 0.25)
		b.wUK[h] = fill(headDim*latentDim, 0.25)
		b.wUV[h] = fill(headDim*latentDim, 0.25)
		b.wO[h] = fill(modelDim*headDim, 0.25)
		absO := make([]float32, modelDim*latentDim)
		for m := 0; m < modelDim; m++ {
			for l := 0; l < latentDim; l++ {
				var sum float32
				for d := 0; d < headDim; d++ {
					sum += b.wO[h][m*headDim+d] * b.wUV[h][d*latentDim+l]
				}
				absO[m*latentDim+l] = sum
			}
		}
		b.wAbsO[h] = absO
	}
	return b
}

type mlaConsistencyState struct {
	b       *mlaConsistencyBackend
	latents [][]float32
	logits  []float32
	closed  bool
}

type mlaConsistencySnapshot struct {
	latents [][]float32
	logits  []float32
}

func (*mlaConsistencySnapshot) Close() error { return nil }

func (b *mlaConsistencyBackend) NewState(int) (State, error) {
	return &mlaConsistencyState{b: b}, nil
}

func (b *mlaConsistencyBackend) Close() error { return nil }

func (b *mlaConsistencyBackend) Logits(state State) []float32 {
	s := state.(*mlaConsistencyState)
	return append([]float32(nil), s.logits...)
}

func (b *mlaConsistencyBackend) tokenEmbedding(token, pos int) []float32 {
	out := make([]float32, b.modelDim)
	base := b.emb[token*b.modelDim : (token+1)*b.modelDim]
	for i, v := range base {
		// Position-dependent sinusoidal shift so KV position order matters.
		angle := float64(pos+1) * float64(i+1) * 0.17
		out[i] = v + 0.15*float32(math.Sin(angle))
	}
	return out
}

func (b *mlaConsistencyBackend) projectLatent(x []float32, roundHalf bool) []float32 {
	c := make([]float32, b.latentDim)
	for l := 0; l < b.latentDim; l++ {
		var sum float32
		for m := 0; m < b.modelDim; m++ {
			sum += b.wDKV[l*b.modelDim+m] * x[m]
		}
		if roundHalf {
			sum = mlaRoundHalf(sum)
		}
		c[l] = sum
	}
	return c
}

// EvalBatch implements prefill using unabsorbed / materialized K and V.
func (b *mlaConsistencyBackend) EvalBatch(state State, tokens []int, position int) error {
	s := state.(*mlaConsistencyState)
	if s.closed {
		return ErrClosed
	}
	if position != len(s.latents) {
		return errors.New("mla prefill position mismatch")
	}
	b.prefillCalls++
	var lastX []float32
	for i, tok := range tokens {
		if tok < 0 || tok >= b.vocab {
			return errors.New("mla prefill token out of range")
		}
		x := b.tokenEmbedding(tok, position+i)
		s.latents = append(s.latents, b.projectLatent(x, false))
		lastX = x
	}
	if len(tokens) == 0 {
		return nil
	}
	// Materialize K = W_UK*c and V = W_UV*c over all cached latents.
	seqLen := len(s.latents)
	scale := float32(1) / float32(math.Sqrt(float64(b.headDim)))
	attnOut := make([]float32, b.modelDim)
	for h := 0; h < b.heads; h++ {
		q := matvecF32(b.wQ[h], lastX, b.headDim, b.modelDim)
		scores := make([]float32, seqLen)
		vals := make([][]float32, seqLen)
		maxS := float32(-math.MaxFloat32)
		for j := 0; j < seqLen; j++ {
			k := matvecF32(b.wUK[h], s.latents[j], b.headDim, b.latentDim)
			vals[j] = matvecF32(b.wUV[h], s.latents[j], b.headDim, b.latentDim)
			var dot float32
			for d := 0; d < b.headDim; d++ {
				dot += q[d] * k[d]
			}
			scores[j] = dot * scale
			if scores[j] > maxS {
				maxS = scores[j]
			}
		}
		var denom float32
		ctx := make([]float32, b.headDim)
		for j := 0; j < seqLen; j++ {
			w := float32(math.Exp(float64(scores[j] - maxS)))
			denom += w
			for d := 0; d < b.headDim; d++ {
				ctx[d] += w * vals[j][d]
			}
		}
		inv := 1 / denom
		for d := range ctx {
			ctx[d] *= inv
		}
		proj := matvecF32(b.wO[h], ctx, b.modelDim, b.headDim)
		for m := range attnOut {
			attnOut[m] += proj[m]
		}
	}
	hidden := make([]float32, b.modelDim)
	for m := range hidden {
		hidden[m] = lastX[m] + attnOut[m]
	}
	s.logits = matvecF32(b.wLM, hidden, b.vocab, b.modelDim)
	if b.flipTop1ClosePair {
		// Force a near-tie between tokens 0 and 1 on both paths so a tiny
		// sub-tolerance delta can swap argmax.
		top := argmax(s.logits)
		s.logits[0] = s.logits[top] + 2.0
		s.logits[1] = s.logits[0] - 2e-5
	}
	return nil
}

// Eval implements incremental decode using weight-absorbed queries and output
// projections directly against cached latents.
func (b *mlaConsistencyBackend) Eval(state State, token, position int) error {
	s := state.(*mlaConsistencyState)
	if s.closed {
		return ErrClosed
	}
	if position != len(s.latents) {
		return errors.New("mla decode position mismatch")
	}
	if token < 0 || token >= b.vocab {
		return errors.New("mla decode token out of range")
	}
	b.decodeCalls++
	x := b.tokenEmbedding(token, position)
	s.latents = append(s.latents, b.projectLatent(x, b.fp16LatentDecode))

	kvCount := len(s.latents)
	if b.dropLastDecodeKV && kvCount > 1 {
		kvCount--
	}
	scale := float32(1) / float32(math.Sqrt(float64(b.headDim)))
	if b.wrongDecodeScale {
		scale = 1
	}
	attnOut := make([]float32, b.modelDim)
	for h := 0; h < b.heads; h++ {
		q := matvecF32(b.wQ[h], x, b.headDim, b.modelDim)
		// Absorb W_UK^T into query: qAbs = W_UK^T * q in R^latentDim.
		qAbs := make([]float32, b.latentDim)
		for l := 0; l < b.latentDim; l++ {
			var sum float32
			for d := 0; d < b.headDim; d++ {
				sum += b.wUK[h][d*b.latentDim+l] * q[d]
			}
			qAbs[l] = sum
		}
		scores := make([]float32, kvCount)
		maxS := float32(-math.MaxFloat32)
		for j := 0; j < kvCount; j++ {
			var dot float32
			for l := 0; l < b.latentDim; l++ {
				c := s.latents[j][l]
				if b.fp16LatentDecode {
					c = mlaRoundHalf(c)
				}
				dot += qAbs[l] * c
			}
			scores[j] = dot * scale
			if scores[j] > maxS {
				maxS = scores[j]
			}
		}
		var denom float32
		latentCtx := make([]float32, b.latentDim)
		for j := 0; j < kvCount; j++ {
			w := float32(math.Exp(float64(scores[j] - maxS)))
			denom += w
			for l := 0; l < b.latentDim; l++ {
				c := s.latents[j][l]
				if b.fp16LatentDecode {
					c = mlaRoundHalf(c)
				}
				latentCtx[l] += w * c
			}
		}
		inv := 1 / denom
		for l := range latentCtx {
			latentCtx[l] *= inv
		}
		// Apply pre-absorbed W_O * W_UV directly to latent context.
		for m := 0; m < b.modelDim; m++ {
			var sum float32
			for l := 0; l < b.latentDim; l++ {
				sum += (b.wAbsO[h][m*b.latentDim+l] + b.corruptAbsorbedV) * latentCtx[l]
			}
			attnOut[m] += sum
		}
	}
	hidden := make([]float32, b.modelDim)
	for m := range hidden {
		hidden[m] = x[m] + attnOut[m]
	}
	s.logits = matvecF32(b.wLM, hidden, b.vocab, b.modelDim)
	if b.flipTop1ClosePair {
		top := argmax(s.logits)
		s.logits[0] = s.logits[top] + 2.0
		s.logits[1] = s.logits[0] + 2e-5 // sub-tolerance flip relative to prefill
	}
	if b.decodeLogitOffset != 0 {
		for i := range s.logits {
			s.logits[i] += b.decodeLogitOffset
		}
	}
	return nil
}

func (s *mlaConsistencyState) Reset() error {
	if s.closed {
		return ErrClosed
	}
	s.latents = nil
	s.logits = nil
	return nil
}

func (s *mlaConsistencyState) Snapshot() (Snapshot, error) {
	latents := make([][]float32, len(s.latents))
	for i, row := range s.latents {
		latents[i] = append([]float32(nil), row...)
	}
	return &mlaConsistencySnapshot{latents: latents, logits: append([]float32(nil), s.logits...)}, nil
}

func (s *mlaConsistencyState) Restore(snap Snapshot) error {
	src, ok := snap.(*mlaConsistencySnapshot)
	if !ok {
		return errors.New("foreign mla snapshot")
	}
	s.latents = make([][]float32, len(src.latents))
	for i, row := range src.latents {
		s.latents[i] = append([]float32(nil), row...)
	}
	s.logits = append([]float32(nil), src.logits...)
	return nil
}

func (s *mlaConsistencyState) Save(w io.Writer) error {
	var buf bytes.Buffer
	_ = binary.Write(&buf, binary.LittleEndian, uint32(len(s.latents)))
	_, err := w.Write(buf.Bytes())
	return err
}

func (s *mlaConsistencyState) Load(r io.Reader) error {
	var n uint32
	return binary.Read(r, binary.LittleEndian, &n)
}

func (s *mlaConsistencyState) Close() error { s.closed = true; return nil }

func matvecF32(mat, x []float32, rows, cols int) []float32 {
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float32
		for c := 0; c < cols; c++ {
			sum += mat[r*cols+c] * x[c]
		}
		out[r] = sum
	}
	return out
}

// mlaRoundHalf simulates IEEE-754 float16 round-to-nearest-even quantization
// on normalized values in the test range (avoiding subnormals/overflows).
func mlaRoundHalf(f float32) float32 {
	bits := math.Float32bits(f)
	sign := bits & 0x80000000
	exp := int((bits>>23)&0xff) - 127
	mant := bits & 0x7fffff
	if exp < -14 {
		return math.Float32frombits(sign)
	}
	if exp > 15 {
		return math.Float32frombits(sign | 0x7f800000)
	}
	round := mant & 0x1fff
	q := mant >> 13
	if round > 0x1000 || (round == 0x1000 && q&1 != 0) {
		q++
		if q == 0x400 {
			q = 0
			exp++
		}
	}
	return math.Float32frombits(sign | uint32(exp+127)<<23 | q<<13)
}

// TestMLAPrefillVsDecodeConsistencyWithTolerance verifies Row 6 via
// dsv4.CheckDecodeConsistency: unabsorbed prefill (EvalBatch) and absorbed
// decode (Eval) legitimately differ numerically, fail bit-equality Pass(0, 0),
// and pass explicit stated tolerances.
func TestMLAPrefillVsDecodeConsistencyWithTolerance(t *testing.T) {
	prompt := []int{1, 2, 3, 4, 5, 6}
	generated := []int{7, 8, 9, 10, 11}
	stop := NewStopSet(0)

	t.Run("fp32_absorption_reassociation", func(t *testing.T) {
		const (
			maxAbsTol = 1e-4
			maxRMSTol = 5e-5
		)
		b := newMLAConsistencyBackend()
		report, err := CheckDecodeConsistency(b, 32, stop, prompt, generated)
		if err != nil {
			t.Fatal(err)
		}
		if b.prefillCalls < len(generated)+1 || b.decodeCalls != len(generated) {
			t.Fatalf("expected both prefill and decode paths: prefill=%d decode=%d", b.prefillCalls, b.decodeCalls)
		}
		if report.MaxAbs == 0 || report.Pass(0, 0) {
			t.Fatalf("expected legitimate non-zero float32 absorption difference, got %+v", report)
		}
		if !report.Pass(maxAbsTol, maxRMSTol) {
			t.Fatalf("FP32 MLA absorption exceeded stated tolerance (%g, %g): %+v", maxAbsTol, maxRMSTol, report)
		}
		t.Logf("fp32 MLA absorption: steps=%d maxAbs=%g (tol %g) rms=%g (tol %g) top1Mismatch=%d",
			report.Steps, report.MaxAbs, maxAbsTol, report.RMS, maxRMSTol, report.Top1Mismatches)
	})

	t.Run("fp16_latent_cache_decode", func(t *testing.T) {
		const (
			maxAbsTol = 2e-2
			maxRMSTol = 1e-2
		)
		b := newMLAConsistencyBackend()
		b.fp16LatentDecode = true
		report, err := CheckDecodeConsistency(b, 32, stop, prompt, generated)
		if err != nil {
			t.Fatal(err)
		}
		if report.Pass(1e-4, 5e-5) {
			t.Fatalf("FP16 latent cache unexpectedly passed FP32 tolerance: %+v", report)
		}
		if !report.Pass(maxAbsTol, maxRMSTol) {
			t.Fatalf("FP16 latent cache exceeded stated tolerance (%g, %g): %+v", maxAbsTol, maxRMSTol, report)
		}
		t.Logf("fp16 MLA latent cache: steps=%d maxAbs=%g (tol %g) rms=%g (tol %g) top1Mismatch=%d",
			report.Steps, report.MaxAbs, maxAbsTol, report.RMS, maxRMSTol, report.Top1Mismatches)
	})
}

// TestMLAPrefillVsDecodeConsistencyRejectsMutants verifies detection power
// (Rows 6 and 23): drift exceeding the stated tolerance or flipping top-1 must
// fail DecodeConsistencyReport.Pass.
func TestMLAPrefillVsDecodeConsistencyRejectsMutants(t *testing.T) {
	const (
		maxAbsTol = 1e-4
		maxRMSTol = 5e-5
	)
	prompt := []int{1, 2, 3, 4, 5, 6}
	generated := []int{7, 8, 9, 10, 11}
	stop := NewStopSet(0)

	cases := []struct {
		name      string
		configure func(*mlaConsistencyBackend)
		wantTop1  bool
	}{
		{
			name:      "corrupt_absorbed_output_weight",
			configure: func(b *mlaConsistencyBackend) { b.corruptAbsorbedV = 5e-3 },
		},
		{
			name:      "wrong_decode_attention_scale",
			configure: func(b *mlaConsistencyBackend) { b.wrongDecodeScale = true },
		},
		{
			name:      "missing_current_kv_row",
			configure: func(b *mlaConsistencyBackend) { b.dropLastDecodeKV = true },
		},
		{
			name:      "calibrated_above_tolerance_same_argmax",
			configure: func(b *mlaConsistencyBackend) { b.decodeLogitOffset = float32(maxAbsTol * 1.5) },
		},
		{
			name:      "sub_tolerance_top1_flip",
			configure: func(b *mlaConsistencyBackend) { b.flipTop1ClosePair = true },
			wantTop1:  true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := newMLAConsistencyBackend()
			tc.configure(b)
			report, err := CheckDecodeConsistency(b, 32, stop, prompt, generated)
			if err != nil {
				t.Fatal(err)
			}
			if report.Pass(maxAbsTol, maxRMSTol) {
				t.Fatalf("mutant %s passed tolerance (%g, %g): %+v", tc.name, maxAbsTol, maxRMSTol, report)
			}
			if tc.wantTop1 && report.Top1Mismatches == 0 {
				t.Fatalf("mutant %s did not trigger Top1Mismatches: %+v", tc.name, report)
			}
			t.Logf("mutant %s rejected: maxAbs=%g rms=%g top1Mismatch=%d",
				tc.name, report.MaxAbs, report.RMS, report.Top1Mismatches)
		})
	}
}
