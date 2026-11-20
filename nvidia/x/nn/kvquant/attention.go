// SPDX-License-Identifier: Apache-2.0

package kvquant

import (
	"fmt"
	"math"
)

const (
	// DefaultProbScaleC is the constant factor c = 8 folded into the online
	// softmax exponent (log2(8) = 3) to lift NVFP4 probability block scales
	// above the E4M3 subnormal floor.
	DefaultProbScaleC = 8.0

	// DefaultProbScaleTau is the calibrated threshold (21/1024, E4M3 code 10/11
	// midpoint) below which c*max(p_b) uses scale divisor 2 instead of 6.
	DefaultProbScaleTau = 21.0 / 1024.0
)

// ProbScaleConfig configures underflow-aware NVFP4 probability scaling.
// Zero values for C and Tau select [DefaultProbScaleC] and [DefaultProbScaleTau].
type ProbScaleConfig struct {
	// C is the multiplier folded into the softmax exponent.
	// Values <= 0 default to DefaultProbScaleC (8). Set C = 1 to disable.
	C float32
	// Tau is the c*max(p_b) threshold for selecting divisor 2 instead of 6.
	// Values <= 0 default to DefaultProbScaleTau (21/1024).
	Tau float32
	// DisableAdaptiveKappa disables the divisor-2 rule, always using divisor 6.
	DisableAdaptiveKappa bool
}

func (c ProbScaleConfig) resolved() (scaleC float32, tau float32, adaptive bool) {
	scaleC = c.C
	if scaleC <= 0 {
		scaleC = DefaultProbScaleC
	}
	tau = c.Tau
	if tau <= 0 {
		tau = DefaultProbScaleTau
	}
	return scaleC, tau, !c.DisableAdaptiveKappa
}

// QuantizeProbsNVFP4 quantizes unnormalized softmax probabilities p
// (where p[i] = exp2(S[i] - m) >= 0) into 16-element NVFP4 blocks using
// underflow-aware scaling.
//
// Each probability is scaled by c (default 8) before quantization, and each
// 16-element block uses scale divisor kappa = 2 when c*max(p_b) <= tau
// (default 21/1024), or kappa = 6 otherwise. The returned block represents c*p;
// the constant factor c cancels during softmax normalization o / l.
func QuantizeProbsNVFP4(p []float32, cfg ProbScaleConfig) (Block, error) {
	const blockSize = 16
	if len(p) == 0 || len(p)%blockSize != 0 {
		return Block{}, fmt.Errorf("kvquant: probability length %d must be a positive multiple of %d", len(p), blockSize)
	}
	scaleC, tau, adaptive := cfg.resolved()
	scaled := make([]float32, len(p))
	for i, v := range p {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) || v < 0 {
			return Block{}, fmt.Errorf("kvquant: p[%d] = %v must be finite and non-negative", i, v)
		}
		scaled[i] = v * scaleC
	}
	return quantizeScaledProbsNVFP4(scaled, tau, adaptive), nil
}

// quantizeScaledProbsNVFP4 quantizes pre-scaled probabilities scaledP = c*p
// (already validated non-negative finite, length multiple of 16).
func quantizeScaledProbsNVFP4(scaledP []float32, tau float32, adaptive bool) Block {
	const blockSize = 16
	numBlocks := len(scaledP) / blockSize
	packed := make([]byte, len(scaledP)/2)
	scales := make([]uint8, numBlocks)

	for b := 0; b < numBlocks; b++ {
		grp := scaledP[b*blockSize : (b+1)*blockSize]
		var cPmax float32
		for _, v := range grp {
			if v > cPmax {
				cPmax = v
			}
		}
		if cPmax == 0 {
			scales[b] = 0x00
			continue
		}
		kappa := float32(6.0)
		if adaptive && cPmax <= tau {
			kappa = 2.0
		}
		sCode := EncodeE4M3Scale(cPmax / kappa)
		scales[b] = sCode
		sVal := float32(e4m3PosTable[sCode])
		quantizeBlockWithScale(grp, sVal, packed[b*(blockSize/2):(b+1)*(blockSize/2)])
	}

	return Block{
		Format: NVFP4,
		Len:    len(scaledP),
		Packed: packed,
		Scales: scales,
	}
}

// AttentionConfig configures quantized single-head decode attention.
type AttentionConfig struct {
	Format         Format
	TileSize       int             // key tile size Bk (multiple of Format.BlockSize(); 0 defaults to 64)
	KeyMean        []float32       // optional static per-channel key mean mu_k (len == d)
	Hadamard       bool            // apply normalized Walsh-Hadamard rotation to Q and smoothed K
	KeyScaleSearch bool            // use Four-Over-Six (NVFP4) or adjacent-exponent (MXFP4) on K
	DualQuery      bool            // use dual-residual query quantization
	ProbScale      ProbScaleConfig // NVFP4 underflow-aware probability scaling
	// SinkTokens retains leading positions [0, min(n, SinkTokens)) in BF16
	// instead of FP4, modeling attention-sink retention. 0 disables it.
	SinkTokens int
	// RecentTokens retains trailing positions [max(SinkTokens, n-RecentTokens), n)
	// in BF16 instead of FP4, modeling an unpromoted recent tail window.
	// 0 disables it (all non-sink positions are quantized in FP4).
	RecentTokens int
}

// DefaultAttentionConfig returns the full BitDecoding-FP4 recipe for format.
func DefaultAttentionConfig(format Format) AttentionConfig {
	return AttentionConfig{
		Format:         format,
		TileSize:       64,
		Hadamard:       true,
		KeyScaleSearch: true,
		DualQuery:      true,
		ProbScale: ProbScaleConfig{
			C:   DefaultProbScaleC,
			Tau: DefaultProbScaleTau,
		},
	}
}

// AttentionFP64 computes exact single-query decode attention in float64:
//
//	out = softmax((q @ K^T) / sqrt(d)) @ V
//
// q has length d; k and v are row-major [n, d] slices of length n*d.
func AttentionFP64(q, k, v []float32, n, d int) ([]float64, error) {
	if err := validateAttentionInputs(q, k, v, n, d); err != nil {
		return nil, err
	}
	invSqrtD := 1.0 / math.Sqrt(float64(d))
	logits := make([]float64, n)
	maxLogit := math.Inf(-1)
	for i := 0; i < n; i++ {
		row := k[i*d : (i+1)*d]
		var dot float64
		for j := 0; j < d; j++ {
			dot += float64(q[j]) * float64(row[j])
		}
		s := dot * invSqrtD
		logits[i] = s
		if s > maxLogit {
			maxLogit = s
		}
	}

	weights := make([]float64, n)
	var sumW float64
	for i, s := range logits {
		w := math.Exp(s - maxLogit)
		weights[i] = w
		sumW += w
	}

	out := make([]float64, d)
	invSum := 1.0 / sumW
	for i := 0; i < n; i++ {
		p := weights[i] * invSum
		row := v[i*d : (i+1)*d]
		for j := 0; j < d; j++ {
			out[j] += p * float64(row[j])
		}
	}
	return out, nil
}

// roundBF16 rounds f to bfloat16 (round-to-nearest-even) and returns its
// float32 value, matching BF16 sink/recent storage on device.
func roundBF16(f float32) float32 {
	u := math.Float32bits(f)
	if u&0x7f800000 == 0x7f800000 {
		return f
	}
	u += 0x7fff + ((u >> 16) & 1)
	return math.Float32frombits(u & 0xffff0000)
}

// DecodeAttention runs quantized single-query decode attention on CPU using cfg.
//
// q has length d; k and v are row-major [n, d] slices of length n*d. d must be
// a positive multiple of cfg.Format.BlockSize(); when cfg.Hadamard is true, d
// must also be a power of two. The quantized prefix length qEnd = n - RecentTokens
// (when larger than SinkTokens) must be a multiple of cfg.Format.BlockSize().
func DecodeAttention(q, k, v []float32, n, d int, cfg AttentionConfig) ([]float32, error) {
	if err := validateAttentionInputs(q, k, v, n, d); err != nil {
		return nil, err
	}
	bs := cfg.Format.BlockSize()
	if bs == 0 {
		return nil, fmt.Errorf("kvquant: unknown format %v", cfg.Format)
	}
	if cfg.SinkTokens < 0 {
		return nil, fmt.Errorf("kvquant: SinkTokens %d must be non-negative", cfg.SinkTokens)
	}
	if cfg.RecentTokens < 0 {
		return nil, fmt.Errorf("kvquant: RecentTokens %d must be non-negative", cfg.RecentTokens)
	}
	if d%bs != 0 {
		return nil, fmt.Errorf("kvquant: d=%d must be a multiple of %s block size %d", d, cfg.Format, bs)
	}
	if len(cfg.KeyMean) != 0 && len(cfg.KeyMean) != d {
		return nil, fmt.Errorf("kvquant: KeyMean length %d, want %d", len(cfg.KeyMean), d)
	}
	sinkEnd := min(n, cfg.SinkTokens)
	qEnd := max(0, n-cfg.RecentTokens)
	if qEnd <= sinkEnd {
		qEnd = 0
	}
	if qEnd > 0 && qEnd%bs != 0 {
		return nil, fmt.Errorf("kvquant: quantized prefix length %d (n=%d, recent=%d) must be a multiple of %s block size %d", qEnd, n, cfg.RecentTokens, cfg.Format, bs)
	}
	tileSize := cfg.TileSize
	if tileSize <= 0 {
		tileSize = 64
	}
	if tileSize%bs != 0 {
		return nil, fmt.Errorf("kvquant: TileSize %d must be a multiple of block size %d", tileSize, bs)
	}

	gamma := math.Log2E / math.Sqrt(float64(d))
	scaleC, tau, adaptiveKappa := cfg.ProbScale.resolved()
	log2C := 0.0
	cDiv := 1.0
	if cfg.Format == NVFP4 {
		log2C = math.Log2(float64(scaleC))
		cDiv = float64(scaleC)
	}

	m := math.Inf(-1)
	l := 0.0
	o := make([]float64, d)

	// 1. Quantized FP4 pages over [0, qEnd), masking positions < sinkEnd.
	if qEnd > sinkEnd {
		qTile := tileSize
		if qTile > qEnd {
			qTile = qEnd
		}

		qProc := make([]float32, d)
		copy(qProc, q)
		if cfg.Hadamard {
			var err error
			qProc, err = Hadamard(qProc)
			if err != nil {
				return nil, err
			}
		}

		kQuant := make([]Block, qEnd)
		kRowBuf := make([]float32, d)
		for i := sinkEnd; i < qEnd; i++ {
			copy(kRowBuf, k[i*d:(i+1)*d])
			if len(cfg.KeyMean) > 0 {
				for j := 0; j < d; j++ {
					kRowBuf[j] -= cfg.KeyMean[j]
				}
			}
			src := kRowBuf
			if cfg.Hadamard {
				var err error
				src, err = Hadamard(kRowBuf)
				if err != nil {
					return nil, err
				}
			}
			var err error
			kQuant[i], err = quantizeKeyRow(src, cfg.Format, cfg.KeyScaleSearch)
			if err != nil {
				return nil, fmt.Errorf("kvquant: quantize key[%d]: %w", i, err)
			}
		}

		var qFirst, qSecond Block
		if cfg.DualQuery {
			dq, err := QuantizeDualQuery(qProc, cfg.Format)
			if err != nil {
				return nil, err
			}
			qFirst, qSecond = dq.First, dq.Second
		} else {
			var err error
			qFirst, err = quantizeDefault(qProc, cfg.Format)
			if err != nil {
				return nil, err
			}
		}

		// Quantize V along the sequence dimension over [0, qEnd) in block-size
		// chunks, matching page-aligned V^T quantization on device.
		vQuantCols := make([]Block, d)
		vColBuf := make([]float32, qEnd)
		for c := 0; c < d; c++ {
			for i := 0; i < qEnd; i++ {
				vColBuf[i] = v[i*d+c]
			}
			var err error
			vQuantCols[c], err = quantizeDefault(vColBuf, cfg.Format)
			if err != nil {
				return nil, fmt.Errorf("kvquant: quantize value col %d: %w", c, err)
			}
		}

		for start := 0; start < qEnd; start += qTile {
			end := start + qTile
			if end > qEnd {
				end = qEnd
			}
			if end <= sinkEnd {
				continue
			}
			tLen := end - start

			scores := make([]float64, tLen)
			tileMax := math.Inf(-1)
			for t := 0; t < tLen; t++ {
				pos := start + t
				if pos < sinkEnd {
					scores[t] = math.Inf(-1)
					continue
				}
				dot := fp4BlockDot(qFirst, kQuant[pos])
				if cfg.DualQuery {
					dot += fp4BlockDot(qSecond, kQuant[pos])
				}
				s := gamma * dot
				scores[t] = s
				if s > tileMax {
					tileMax = s
				}
			}

			mNew := math.Max(m, tileMax)
			var alpha float64
			if !math.IsInf(m, -1) && !math.IsInf(mNew, -1) {
				alpha = math.Exp2(m - mNew)
			}
			l *= alpha
			for c := 0; c < d; c++ {
				o[c] *= alpha
			}

			pTile := make([]float32, tLen)
			for t := 0; t < tLen; t++ {
				if math.IsInf(scores[t], -1) || math.IsInf(mNew, -1) {
					continue
				}
				pVal := math.Exp2(scores[t] - mNew + log2C)
				pTile[t] = float32(pVal)
				l += pVal
			}

			var pQuant Block
			if cfg.Format == NVFP4 {
				pQuant = quantizeScaledProbsNVFP4(pTile, tau, adaptiveKappa)
			} else {
				var err error
				pQuant, err = QuantizeMXFP4(pTile)
				if err != nil {
					return nil, fmt.Errorf("kvquant: quantize probabilities tile [%d:%d]: %w", start, end, err)
				}
			}

			for c := 0; c < d; c++ {
				vSlice := sliceBlock(vQuantCols[c], start, end)
				o[c] += fp4BlockDot(pQuant, vSlice)
			}

			m = mNew
		}
	}

	// 2. Fold BF16 attention-sink [0, sinkEnd) and BF16 recent tail [recStart, n).
	recStart := max(sinkEnd, qEnd)
	if sinkEnd > 0 || recStart < n {
		if cDiv != 1.0 && l > 0 {
			invC := 1.0 / cDiv
			l *= invC
			for c := 0; c < d; c++ {
				o[c] *= invC
			}
		}
		foldBF16 := func(lo, hi int) {
			for pos := lo; pos < hi; pos++ {
				var dot float64
				kRow := k[pos*d : (pos+1)*d]
				vRow := v[pos*d : (pos+1)*d]
				for j := 0; j < d; j++ {
					dot += float64(q[j]) * float64(roundBF16(kRow[j]))
				}
				s := gamma * dot
				mNew := math.Max(m, s)
				var alpha float64
				if !math.IsInf(m, -1) {
					alpha = math.Exp2(m - mNew)
				}
				e := math.Exp2(s - mNew)
				l = l*alpha + e
				for c := 0; c < d; c++ {
					o[c] = o[c]*alpha + e*float64(roundBF16(vRow[c]))
				}
				m = mNew
			}
		}
		foldBF16(0, sinkEnd)
		foldBF16(recStart, n)
	}

	out := make([]float32, d)
	if l == 0 {
		return out, nil
	}
	invL := 1.0 / l
	for c := 0; c < d; c++ {
		out[c] = float32(o[c] * invL)
	}
	return out, nil
}

func quantizeKeyRow(src []float32, format Format, search bool) (Block, error) {
	switch format {
	case NVFP4:
		if search {
			return QuantizeNVFP4Search(src)
		}
		return QuantizeNVFP4(src)
	case MXFP4:
		if search {
			return QuantizeMXFP4Search(src)
		}
		return QuantizeMXFP4(src)
	default:
		return Block{}, fmt.Errorf("kvquant: unknown format %v", format)
	}
}

// sliceBlock returns a zero-copy view of b over elements [start, end), where
// start and end are multiples of b.Format.BlockSize().
func sliceBlock(b Block, start, end int) Block {
	bs := b.Format.BlockSize()
	return Block{
		Format: b.Format,
		Len:    end - start,
		Packed: b.Packed[start/2 : end/2],
		Scales: b.Scales[start/bs : end/bs],
	}
}

// fp4BlockDot computes the block-scaled dot product of two quantized blocks
// of equal format and length, accumulating in float64 (matching Tensor Core
// per-block scale multiplication into high-precision accumulators).
func fp4BlockDot(a, b Block) float64 {
	bs := a.Format.BlockSize()
	numBlocks := a.Len / bs
	var total float64
	for blk := 0; blk < numBlocks; blk++ {
		sa, _ := decodeScale(a.Format, a.Scales[blk])
		sb, _ := decodeScale(b.Format, b.Scales[blk])
		if sa == 0 || sb == 0 {
			continue
		}
		pOff := blk * (bs / 2)
		var blkAcc float64
		for i := 0; i < bs/2; i++ {
			pa := a.Packed[pOff+i]
			pb := b.Packed[pOff+i]
			blkAcc += float64(DecodeE2M1(pa&0x0F)) * float64(DecodeE2M1(pb&0x0F))
			blkAcc += float64(DecodeE2M1(pa>>4)) * float64(DecodeE2M1(pb>>4))
		}
		total += blkAcc * float64(sa) * float64(sb)
	}
	return total
}

func validateAttentionInputs(q, k, v []float32, n, d int) error {
	if n <= 0 || d <= 0 {
		return fmt.Errorf("kvquant: invalid attention shape n=%d, d=%d", n, d)
	}
	if len(q) != d {
		return fmt.Errorf("kvquant: query length %d, want %d", len(q), d)
	}
	if len(k) != n*d {
		return fmt.Errorf("kvquant: key length %d, want %d", len(k), n*d)
	}
	if len(v) != n*d {
		return fmt.Errorf("kvquant: value length %d, want %d", len(v), n*d)
	}
	for i, x := range q {
		if f := float64(x); math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("kvquant: q[%d] is %v: non-finite", i, x)
		}
	}
	for i, x := range k {
		if f := float64(x); math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("kvquant: k[%d] is %v: non-finite", i, x)
		}
	}
	for i, x := range v {
		if f := float64(x); math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("kvquant: v[%d] is %v: non-finite", i, x)
		}
	}
	return nil
}
