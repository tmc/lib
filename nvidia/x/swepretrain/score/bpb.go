// Copyright 2026 The Authors. All rights reserved.
// Ported from wenhaochai/swe-pretrain (MIT License, commit 5e2639e).

package score

import (
	"fmt"
	"math"
	"math/rand/v2"
)

// DefaultMaxWindow is the default upper bound on sliding-window context length,
// matching SWE_PRETRAIN_MAX_WINDOW in swe_pretrain/bpb.py.
const DefaultMaxWindow = 65536

// DefaultCausalTol is the maximum allowed logit difference in [CausalCheck].
const DefaultCausalTol = 1e-3

const ln2 = math.Ln2

// Window describes one sliding window over a token sequence.
type Window struct {
	Lo         int  // inclusive start index in ids
	Hi         int  // exclusive end index in ids
	ScoreFrom  int  // first index in ids not yet scored by earlier windows
	PrependBOS bool // whether to prepend BOS in front of ids[Lo:Hi]
}

// WindowLen returns the number of sequence tokens L per sliding window,
// matching swe_pretrain.bpb.window_len.
func WindowLen(context int, hasBOS bool, maxWindow int) (int, error) {
	if maxWindow <= 0 {
		maxWindow = DefaultMaxWindow
	}
	ctx := context
	if ctx > maxWindow {
		ctx = maxWindow
	}
	L := ctx
	if hasBOS {
		L--
	}
	if L < 2 {
		return 0, fmt.Errorf("score: model context %d is too small", context)
	}
	return L, nil
}

// Plan partitions a sequence of length n into overlapping sliding windows of
// length L and stride max(1, L/2), matching swe_pretrain.bpb.plan.
func Plan(n, L int, bosID int32, hasBOS bool, firstID int32) []Window {
	if n <= 0 {
		return nil
	}
	S := L / 2
	if S < 1 {
		S = 1
	}
	var out []Window
	lo, prev := 0, 0
	for {
		hi := lo + L
		if hi > n {
			hi = n
		}
		prepend := hasBOS && !(lo == 0 && firstID == bosID)
		out = append(out, Window{
			Lo:         lo,
			Hi:         hi,
			ScoreFrom:  prev,
			PrependBOS: prepend,
		})
		if hi >= n {
			return out
		}
		prev = hi
		lo += S
	}
}

// BitsOf computes per-position cross-entropy bits in float64 from float32
// logits of shape [len(targets), vocab] (row-major). It returns an error if
// any logit is non-finite or if any target is out of range.
func BitsOf(logits []float32, vocab int, targets []int32) ([]float64, error) {
	T := len(targets)
	if T == 0 {
		return nil, nil
	}
	if vocab <= 0 || len(logits) != T*vocab {
		return nil, fmt.Errorf("score: logits len %d does not match [%d, %d]", len(logits), T, vocab)
	}
	out := make([]float64, T)
	for i := 0; i < T; i++ {
		row := logits[i*vocab : (i+1)*vocab]
		tgt := int(targets[i])
		if tgt < 0 || tgt >= vocab {
			return nil, fmt.Errorf("score: target %d out of vocab range [0, %d)", tgt, vocab)
		}
		maxV := float64(math.Inf(-1))
		for _, v := range row {
			f := float64(v)
			if math.IsNaN(f) || math.IsInf(f, 0) {
				return nil, fmt.Errorf("score: non-finite logits at position %d", i)
			}
			if f > maxV {
				maxV = f
			}
		}
		sum := 0.0
		for _, v := range row {
			sum += math.Exp(float64(v) - maxV)
		}
		lse := maxV + math.Log(sum)
		tl := float64(row[tgt])
		out[i] = (lse - tl) / ln2
	}
	return out, nil
}

// TokenBits evaluates per-token bits of m on ids using sliding windows,
// matching swe_pretrain.bpb.token_bits. Positions with no prediction (such as
// ids[0] when window 0 is not BOS-prefixed) are set to math.NaN().
func TokenBits(m Model, ids []int32, maxWindow int) ([]float64, error) {
	base, _, err := tokenBitsWithCopyCache(m, ids, maxWindow, CopyCacheConfig{})
	return base, err
}

func tokenBitsWithCopyCache(m Model, ids []int32, maxWindow int, cc CopyCacheConfig) (baseBits, ccBits []float64, err error) {
	n := len(ids)
	baseBits = make([]float64, n)
	for i := range baseBits {
		baseBits[i] = math.NaN()
	}
	if cc.Enabled {
		ccBits = make([]float64, n)
		for i := range ccBits {
			ccBits[i] = math.NaN()
		}
	}
	if n == 0 {
		return baseBits, ccBits, nil
	}
	bosID, hasBOS := m.BOS()
	L, err := WindowLen(m.Context(), hasBOS, maxWindow)
	if err != nil {
		return nil, nil, err
	}
	bs, hasFastBits := m.(BitsScorer)
	windows := Plan(n, L, bosID, hasBOS, ids[0])
	for _, w := range windows {
		seg := ids[w.Lo:w.Hi]
		off := 0
		var x []int32
		if w.PrependBOS {
			off = 1
			x = make([]int32, 1+len(seg))
			x[0] = bosID
			copy(x[1:], seg)
		} else {
			x = seg
		}
		sEff := w.ScoreFrom
		if minS := w.Lo + 1 - off; minS > sEff {
			sEff = minS
		}
		if sEff >= w.Hi {
			continue
		}
		posStart := sEff - w.Lo + off - 1
		targets := ids[sEff:w.Hi]
		var wb []float64
		if hasFastBits {
			wb, err = bs.WindowBits(x, posStart, targets)
			if err != nil {
				return nil, nil, err
			}
			if len(wb) != len(targets) {
				return nil, nil, fmt.Errorf("score: WindowBits returned %d values, want %d", len(wb), len(targets))
			}
		} else {
			logits, vocab, err := m.Logits(x)
			if err != nil {
				return nil, nil, err
			}
			if vocab <= 0 || len(logits) != len(x)*vocab {
				return nil, nil, fmt.Errorf("score: Logits returned len %d (vocab %d) for input len %d", len(logits), vocab, len(x))
			}
			posEnd := posStart + len(targets)
			sliceLogits := logits[posStart*vocab : posEnd*vocab]
			wb, err = BitsOf(sliceLogits, vocab, targets)
			if err != nil {
				return nil, nil, err
			}
		}
		copy(baseBits[sEff:w.Hi], wb)
		if cc.Enabled {
			ccw := ApplyCopyCacheWindow(x, posStart, wb, cc)
			copy(ccBits[sEff:w.Hi], ccw)
		}
	}
	return baseBits, ccBits, nil
}

// CausalCheckEntry records a single causal perturbation probe.
type CausalCheckEntry struct {
	T       int     `json:"T"`
	P       int     `json:"p"`
	MaxDiff float64 `json:"max_diff"`
}

// CausalResult summarizes [CausalCheck].
type CausalResult struct {
	OK      bool               `json:"ok"`
	MaxDiff float64            `json:"max_diff"`
	Tol     float64            `json:"tol"`
	Checks  []CausalCheckEntry `json:"checks"`
}

// CausalCheck verifies that mutating tokens strictly after position p does not
// change logits at positions 0..p by more than tol. It checks both a full
// window and a shorter window, matching swe_pretrain.bpb.causal_check.
func CausalCheck(m Model, ids []int32, nPos int, tol float64, seed uint64, maxWindow int) (*CausalResult, error) {
	if nPos <= 0 {
		nPos = 4
	}
	if tol <= 0 {
		tol = DefaultCausalTol
	}
	bosID, hasBOS := m.BOS()
	L, err := WindowLen(m.Context(), hasBOS, maxWindow)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	cc, hasFastCausal := m.(CausalChecker)

	tFull := min(L, len(ids))
	tHalf := max(4, tFull/2+1)
	lengths := []int{tFull}
	if tHalf != tFull {
		if tHalf > tFull {
			lengths = []int{tHalf, tFull}
		} else {
			lengths = []int{tFull, tHalf}
		}
	}

	var checks []CausalCheckEntry
	worst := 0.0
	for _, T := range lengths {
		if T > len(ids) || T < 4 {
			continue
		}
		lo := rng.IntN(len(ids) - T + 1)
		seg := ids[lo : lo+T]
		var x []int32
		if hasBOS {
			x = make([]int32, 1+len(seg))
			x[0] = bosID
			copy(x[1:], seg)
		} else {
			x = make([]int32, len(seg))
			copy(x, seg)
		}

		var baseLogits []float32
		var vocab int
		if !hasFastCausal {
			baseLogits, vocab, err = m.Logits(x)
			if err != nil {
				return nil, err
			}
			if vocab <= 0 || len(baseLogits) != len(x)*vocab {
				return nil, fmt.Errorf("score: Logits returned len %d (vocab %d) for input len %d", len(baseLogits), vocab, len(x))
			}
		}

		for j := 0; j < nPos; j++ {
			p := rng.IntN(len(x) - 1)
			x2 := make([]int32, len(x))
			copy(x2, x)
			same := true
			for k := p + 1; k < len(x); k++ {
				x2[k] = ids[rng.IntN(len(ids))]
				if x2[k] != x[k] {
					same = false
				}
			}
			if same {
				forced := false
				for _, tok := range ids {
					if tok != x[p+1] {
						x2[p+1] = tok
						forced = true
						break
					}
				}
				if !forced {
					x2[p+1] = x[p+1] + 1
				}
			}

			var d float64
			if hasFastCausal {
				d, err = cc.MaxLogitDiff(x, x2, p+1)
				if err != nil {
					return nil, err
				}
			} else {
				outLogits, outVocab, err := m.Logits(x2)
				if err != nil {
					return nil, err
				}
				if outVocab != vocab || len(outLogits) != len(x2)*vocab {
					return nil, fmt.Errorf("score: perturbed Logits shape mismatch")
				}
				limit := (p + 1) * vocab
				for idx := 0; idx < limit; idx++ {
					diff := math.Abs(float64(outLogits[idx]) - float64(baseLogits[idx]))
					if math.IsNaN(diff) || math.IsInf(diff, 0) {
						return nil, fmt.Errorf("score: non-finite logit diff in causal check")
					}
					if diff > d {
						d = diff
					}
				}
			}
			if d > worst {
				worst = d
			}
			checks = append(checks, CausalCheckEntry{T: len(x), P: p, MaxDiff: d})
		}
	}

	return &CausalResult{
		OK:      len(checks) > 0 && worst <= tol,
		MaxDiff: worst,
		Tol:     tol,
		Checks:  checks,
	}, nil
}
