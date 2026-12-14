// Copyright 2026 The Authors. All rights reserved.

package score

import (
	"math"
)

// CopyCacheConfig configures the strictly causal, window-bounded suffix
// copy-cache TTA blend. When Enabled is true, at each token position t inside
// a sliding window x, the scorer forms a proper probability distribution
// P_cache(v | x[:t]) strictly from past occurrences (0 <= p < t) within x and
// blends it with the base model:
//
//	P_blend(v | x[:t]) = (1 - lambda_t) * P_model(v | x[:t]) + lambda_t * P_cache(v | x[:t])
//
// Both lambda_t and P_cache depend only on x[:t] (never on x[t:] or any token
// outside the sliding window x), so P_blend matches swe_pretrain.bpb's
// M.logits(x) contract, is a normalized distribution over the full vocabulary,
// and preserves strict causality (max_diff == 0.0 under any future perturbation).
type CopyCacheConfig struct {
	Enabled     bool    // enable causal suffix copy-cache blend
	MinMatch    int     // minimum suffix match length in tokens (default 3)
	MaxMatch    int     // maximum suffix match extension length (default 32)
	MaxBucket   int     // max recent positions kept per MinMatch-gram (default 32)
	MaxLambda   float64 // maximum blend weight in (0, 1) (default 0.65)
	LambdaSlope float64 // rate at which lambda approaches MaxLambda with match length (default 0.45)
	RecencyHalf float64 // recency decay half-life in tokens; <=0 disables decay (default 8192)
	leakFuture  bool    // unexported test-only mutation hook to verify CausalCheck catches leaks
}

// DefaultCopyCacheConfig returns the default enabled CopyCacheConfig.
func DefaultCopyCacheConfig() CopyCacheConfig {
	return CopyCacheConfig{
		Enabled:     true,
		MinMatch:    3,
		MaxMatch:    32,
		MaxBucket:   32,
		MaxLambda:   0.65,
		LambdaSlope: 0.45,
		RecencyHalf: 8192,
	}
}

func (c CopyCacheConfig) withDefaults() CopyCacheConfig {
	d := DefaultCopyCacheConfig()
	if c.MinMatch <= 0 {
		c.MinMatch = d.MinMatch
	}
	if c.MaxMatch < c.MinMatch {
		c.MaxMatch = d.MaxMatch
		if c.MaxMatch < c.MinMatch {
			c.MaxMatch = c.MinMatch
		}
	}
	if c.MaxBucket <= 0 {
		c.MaxBucket = d.MaxBucket
	}
	if c.MaxLambda <= 0 || c.MaxLambda >= 1 {
		c.MaxLambda = d.MaxLambda
	}
	if c.LambdaSlope <= 0 {
		c.LambdaSlope = d.LambdaSlope
	}
	if c.RecencyHalf == 0 {
		c.RecencyHalf = d.RecencyHalf
	}
	return c
}

func hashGram(ids []int32, end, n int) uint64 {
	// FNV-1a 64-bit over ids[end-n : end].
	var h uint64 = 14695981039346656037
	for i := end - n; i < end; i++ {
		h ^= uint64(uint32(ids[i]))
		h *= 1099511628211
	}
	return h
}

// copyCacheState holds the causal suffix index for a single sliding window x.
type copyCacheState struct {
	cfg   CopyCacheConfig
	ids   []int32
	index map[uint64][]int
	mass  map[int32]float64
	invHL float64
}

func newCopyCacheState(ids []int32, cfg CopyCacheConfig) *copyCacheState {
	c := cfg.withDefaults()
	invHL := 0.0
	if c.RecencyHalf > 0 {
		invHL = math.Ln2 / c.RecencyHalf
	}
	return &copyCacheState{
		cfg:   c,
		ids:   ids,
		index: make(map[uint64][]int, len(ids)/2+16),
		mass:  make(map[int32]float64, 16),
		invHL: invHL,
	}
}

// predictAt returns (lambda, totalWeight, pCacheMap) for predicting token
// ids[t] given strictly the prefix ids[:t] inside the current window.
// The returned map is owned by s and valid until the next predictAt call.
func (s *copyCacheState) predictAt(t int) (lambda float64, totalWeight float64, dist map[int32]float64) {
	if s.cfg.leakFuture && t < len(s.ids) {
		// Deliberate future-peek mutant used exclusively in RED causality tests.
		clear(s.mass)
		s.mass[s.ids[len(s.ids)-1]] = 1.0
		return 0.5, 1.0, s.mass
	}
	minM := s.cfg.MinMatch
	if t < minM {
		return 0, 0, nil
	}
	h := hashGram(s.ids, t, minM)
	cands := s.index[h]
	if len(cands) == 0 {
		return 0, 0, nil
	}

	clear(s.mass)
	bestLen := 0
	maxM := s.cfg.MaxMatch
	for _, p := range cands {
		ok := true
		for k := 1; k <= minM; k++ {
			if s.ids[p-k] != s.ids[t-k] {
				ok = false
				break
			}
		}
		if !ok {
			continue
		}
		ml := minM
		limit := maxM
		if p < limit {
			limit = p
		}
		if t < limit {
			limit = t
		}
		for ml < limit && s.ids[p-1-ml] == s.ids[t-1-ml] {
			ml++
		}
		if ml > bestLen {
			bestLen = ml
		}
		excess := float64(ml - minM + 1)
		w := excess * excess
		if s.invHL > 0 {
			w *= math.Exp(-s.invHL * float64(t-p))
		}
		// p < t is guaranteed because observe(p) is only called after predictAt(p).
		s.mass[s.ids[p]] += w
		totalWeight += w
	}
	if totalWeight <= 0 || bestLen == 0 {
		return 0, 0, nil
	}
	lambda = s.cfg.MaxLambda * (1.0 - math.Exp(-s.cfg.LambdaSlope*float64(bestLen-minM+1)))
	return lambda, totalWeight, s.mass
}

// observe records position t (whose suffix is ids[t-MinMatch:t] and whose
// realized continuation token is ids[t]) for strictly future positions t' > t.
func (s *copyCacheState) observe(t int) {
	minM := s.cfg.MinMatch
	if t < minM {
		return
	}
	h := hashGram(s.ids, t, minM)
	b := append(s.index[h], t)
	if len(b) > s.cfg.MaxBucket {
		copy(b, b[len(b)-s.cfg.MaxBucket:])
		b = b[:s.cfg.MaxBucket]
	}
	s.index[h] = b
}

// ApplyCopyCacheWindow blends per-token base model surprisals (in bits) for a
// single sliding window x with the strictly causal suffix copy-cache predictor
// scoped exclusively to x. baseBits[j] corresponds to predicting target
// x[posStart+1+j] from prefix x[:posStart+1+j], matching M.logits(x)[posStart+j].
func ApplyCopyCacheWindow(x []int32, posStart int, baseBits []float64, cfg CopyCacheConfig) []float64 {
	out := make([]float64, len(baseBits))
	copy(out, baseBits)
	if !cfg.Enabled || len(x) == 0 || len(baseBits) == 0 {
		return out
	}
	st := newCopyCacheState(x, cfg)
	firstT := posStart + 1
	endT := firstT + len(baseBits)
	if endT > len(x) {
		endT = len(x)
	}
	for t := 0; t < endT; t++ {
		if t >= firstT {
			j := t - firstT
			if !math.IsNaN(baseBits[j]) {
				lam, tot, dist := st.predictAt(t)
				if lam > 0 && tot > 0 {
					pModel := math.Exp2(-baseBits[j])
					pCache := dist[x[t]] / tot
					pBlend := (1.0-lam)*pModel + lam*pCache
					if pBlend > 0 {
						out[j] = -math.Log2(pBlend)
					}
				}
			}
		}
		st.observe(t)
	}
	return out
}

// CopyCacheLogits blends base model logits [len(x), vocab] with the strictly
// causal window-bounded copy-cache distribution, returning log P_blend as
// float32 logits [len(x), vocab]. Logit row pos predicts x[pos+1] given x[:pos+1].
func CopyCacheLogits(x []int32, logits []float32, vocab int, cfg CopyCacheConfig) []float32 {
	out := make([]float32, len(logits))
	copy(out, logits)
	if !cfg.Enabled || len(x) == 0 || vocab <= 0 || len(logits) != len(x)*vocab {
		return out
	}
	st := newCopyCacheState(x, cfg)
	probs := make([]float64, vocab)
	for pos := 0; pos < len(x); pos++ {
		// Logit row pos predicts next token at index t = pos + 1 given prefix x[:pos+1].
		st.observe(pos)
		lam, tot, dist := st.predictAt(pos + 1)
		if lam <= 0 || tot <= 0 {
			continue
		}
		row := logits[pos*vocab : (pos+1)*vocab]
		maxV := float64(row[0])
		for v := 1; v < vocab; v++ {
			if f := float64(row[v]); f > maxV {
				maxV = f
			}
		}
		sumExp := 0.0
		for v := 0; v < vocab; v++ {
			e := math.Exp(float64(row[v]) - maxV)
			probs[v] = e
			sumExp += e
		}
		invSum := 1.0 / sumExp
		dst := out[pos*vocab : (pos+1)*vocab]
		for v := 0; v < vocab; v++ {
			pBlend := (1.0 - lam) * probs[v] * invSum
			if m, ok := dist[int32(v)]; ok {
				pBlend += lam * (m / tot)
			}
			if pBlend < 1e-30 {
				pBlend = 1e-30
			}
			dst[v] = float32(math.Log(pBlend))
		}
	}
	return out
}

// CopyCacheMaxDiff measures the maximum difference between the copy-cache
// distributions predicted on x1 and x2 across all logit positions pos < prefixLen
// (predicting index t = pos + 1 from prefix [:pos+1]). Returns 0.0 for any
// strictly causal configuration when x1[:prefixLen] == x2[:prefixLen].
func CopyCacheMaxDiff(x1, x2 []int32, prefixLen int, cfg CopyCacheConfig) float64 {
	if !cfg.Enabled || prefixLen <= 0 {
		return 0
	}
	s1 := newCopyCacheState(x1, cfg)
	s2 := newCopyCacheState(x2, cfg)
	worst := 0.0
	for pos := 0; pos < prefixLen; pos++ {
		s1.observe(pos)
		s2.observe(pos)
		l1, t1, d1 := s1.predictAt(pos + 1)
		l2, t2, d2 := s2.predictAt(pos + 1)
		if diff := math.Abs(l1 - l2); diff > worst {
			worst = diff
		}
		if t1 == 0 && t2 == 0 {
			continue
		}
		for k, v1 := range d1 {
			p1 := l1 * (v1 / t1)
			p2 := 0.0
			if t2 > 0 {
				p2 = l2 * (d2[k] / t2)
			}
			if diff := math.Abs(p1 - p2); diff > worst {
				worst = diff
			}
		}
		for k, v2 := range d2 {
			if _, seen := d1[k]; seen {
				continue
			}
			p2 := l2 * (v2 / t2)
			if p2 > worst {
				worst = p2
			}
		}
	}
	return worst
}

// CopyCacheModel wraps a Model with the strictly window-bounded causal suffix
// copy-cache predictor so both Logits and CausalCheck operate on the blended
// distribution.
type CopyCacheModel struct {
	base Model
	cfg  CopyCacheConfig
}

// NewCopyCacheModel wraps m with a window-bounded causal copy-cache predictor.
func NewCopyCacheModel(m Model, cfg CopyCacheConfig) Model {
	if !cfg.Enabled {
		return m
	}
	cm := &CopyCacheModel{base: m, cfg: cfg}
	_, hasCC := m.(CausalChecker)
	if hasCC {
		return &copyCacheCausalModel{CopyCacheModel: cm, cc: m.(CausalChecker)}
	}
	return cm
}

func (m *CopyCacheModel) Tokenize(text string) ([]int32, error)  { return m.base.Tokenize(text) }
func (m *CopyCacheModel) Detokenize(ids []int32) (string, error) { return m.base.Detokenize(ids) }
func (m *CopyCacheModel) Context() int                           { return m.base.Context() }
func (m *CopyCacheModel) BOS() (int32, bool)                     { return m.base.BOS() }
func (m *CopyCacheModel) Logits(ids []int32) ([]float32, int, error) {
	logits, vocab, err := m.base.Logits(ids)
	if err != nil {
		return nil, 0, err
	}
	return CopyCacheLogits(ids, logits, vocab, m.cfg), vocab, nil
}

type copyCacheCausalModel struct {
	*CopyCacheModel
	cc CausalChecker
}

func (m *copyCacheCausalModel) MaxLogitDiff(x1, x2 []int32, prefixLen int) (float64, error) {
	baseDiff, err := m.cc.MaxLogitDiff(x1, x2, prefixLen)
	if err != nil {
		return 0, err
	}
	ccDiff := CopyCacheMaxDiff(x1, x2, prefixLen, m.cfg)
	if ccDiff > baseDiff {
		return ccDiff, nil
	}
	return baseDiff, nil
}
