//go:build !tpu

package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"time"
)

const (
	ppWavePPBenchEnv       = "CUDA_PP_WAVEPP_BENCH"
	ppBenchSessions        = 4
	ppBenchTurnsPerSession = 4
	// 4 sessions x (768..960 tokens = 60 blocks max) = 240 blocks total,
	// fitting inside both servePrefixPoolBlocks=256 (P=1) and unequal P=2
	// WavePP pools [320, 256] for a fair apples-to-apples comparison.
	ppBenchBasePrefixLen = 768 // 48 blocks of 16 tokens
	ppBenchTurnDeltaLen  = 64  // 4 new blocks per follow-up turn
	ppBenchDecodeTokens  = 32
	ppBenchBlockSize     = servePrefixBlockTokens
	ppBenchMinSpeedup    = 1.02
	ppBenchTPOTTol       = 0.05
	// Preregistered latency SLO for C1 goodput reporting (Llama-3.2-1B BF16 on GB10).
	ppBenchSLOTTFT   = 50 * time.Millisecond
	ppBenchSLOMaxITL = 25 * time.Millisecond
)

// ppBenchRequest is one turn of a deterministic multi-turn shared-prefix
// workload. IdealCached is computed independently from the workload assuming
// an infinite, never-evicting 16-token block cache (never trusting the engine).
type ppBenchRequest struct {
	Key         string
	Session     int
	Turn        int
	Prompt      []int32
	IdealCached int
	Warm        bool
}

// buildPPBenchWorkload builds a deterministic multi-turn shared-prefix workload
// of sessions x turns requests. Each session starts with a distinct 1024-token
// prefix and appends 128 new tokens per follow-up turn (up to 1408 tokens, well
// within maxSeqLen=2048). Within each session, turn t runs strictly after turn
// t-1 completes, so IdealCached is invariant to cross-session scheduling.
func buildPPBenchWorkload(bos int32, vocab, sessions, turns int) [][]ppBenchRequest {
	bySession := make([][]ppBenchRequest, sessions)
	seenBlocks := make(map[[32]byte]struct{})

	blockKey := func(prev [32]byte, block []int32) [32]byte {
		h := sha256.New()
		h.Write(prev[:])
		var buf [4]byte
		for _, tok := range block {
			binary.LittleEndian.PutUint32(buf[:], uint32(tok))
			h.Write(buf[:])
		}
		var out [32]byte
		copy(out[:], h.Sum(nil))
		return out
	}

	for s := range sessions {
		cur := make([]int32, ppBenchBasePrefixLen)
		cur[0] = clampTestToken(bos, vocab)
		for i := 1; i < ppBenchBasePrefixLen; i++ {
			cur[i] = clampTestToken(int32(4000+s*1999+(i*37)%1800), vocab)
		}
		bySession[s] = make([]ppBenchRequest, 0, turns)
		for turn := range turns {
			if turn > 0 {
				delta := make([]int32, ppBenchTurnDeltaLen)
				for j := range ppBenchTurnDeltaLen {
					delta[j] = clampTestToken(int32(12000+s*1301+turn*257+(j*19)%900), vocab)
				}
				cur = append(slices.Clone(cur), delta...)
			}
			prompt := slices.Clone(cur)
			// Compute ideal infinite-cache prefix hit in 16-token blocks.
			var chain [32]byte
			idealBlocks := 0
			wholeBlocks := len(prompt) / ppBenchBlockSize
			for b := range wholeBlocks {
				chain = blockKey(chain, prompt[b*ppBenchBlockSize:(b+1)*ppBenchBlockSize])
				if _, ok := seenBlocks[chain]; ok && idealBlocks == b {
					idealBlocks = b + 1
				}
			}
			// Record all whole blocks as cached for subsequent turns.
			chain = [32]byte{}
			for b := range wholeBlocks {
				chain = blockKey(chain, prompt[b*ppBenchBlockSize:(b+1)*ppBenchBlockSize])
				seenBlocks[chain] = struct{}{}
			}
			idealToks := idealBlocks * ppBenchBlockSize
			bySession[s] = append(bySession[s], ppBenchRequest{
				Key:         fmt.Sprintf("s%d-t%d", s, turn),
				Session:     s,
				Turn:        turn,
				Prompt:      prompt,
				IdealCached: idealToks,
				Warm:        2*idealToks >= len(prompt),
			})
		}
	}
	return bySession
}

func hashTokenIDs(ids []int32) string {
	h := sha256.New()
	var buf [4]byte
	for _, id := range ids {
		binary.LittleEndian.PutUint32(buf[:], uint32(id))
		h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}

// ppBenchObservation records latency and output evidence for one completed request.
type ppBenchObservation struct {
	Key              string
	Warm             bool
	PromptTokens     int
	IdealCached      int
	TTFT             time.Duration
	E2E              time.Duration
	TPOT             time.Duration
	MaxITL           time.Duration
	CompletionTokens int
	OutputSHA256     string
}

// ppBenchRoundMetrics summarizes one full replay of the workload.
type ppBenchRoundMetrics struct {
	Requests          int
	ColdRequests      int
	WarmRequests      int
	TTFTP50MS         float64
	TTFTP99MS         float64
	TTFTMeanMS        float64
	ColdTTFTP99MS     float64
	WarmTTFTP50MS     float64
	WarmTTFTP99MS     float64
	TPOTP50MS         float64
	TPOTP99MS         float64
	E2EP50MS          float64
	E2EP99MS          float64
	MaxITLMS          float64
	WallSec           float64
	GoodputReqPerSec  float64
	SLOAttained       int
	ServerHitTokens   uint64
	ServerTotalTokens uint64
	ServerHitRate     float64
	IdealHitRate      float64
	TruncatedCount    int
	Outputs           map[string]string
}

func ppBenchMedian(v []float64) float64 {
	if len(v) == 0 {
		return math.NaN()
	}
	s := slices.Clone(v)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

func ppBenchPercentile(v []float64, p float64) float64 {
	if len(v) == 0 {
		return math.NaN()
	}
	s := slices.Clone(v)
	slices.Sort(s)
	rank := int(math.Ceil(p*float64(len(s)))) - 1
	rank = max(0, min(rank, len(s)-1))
	return s[rank]
}

func ppBenchMean(v []float64) float64 {
	if len(v) == 0 {
		return math.NaN()
	}
	var sum float64
	for _, x := range v {
		sum += x
	}
	return sum / float64(len(v))
}

// ppBenchBootstrap95 computes a 10,000-resample 95% percentile bootstrap
// confidence interval for the median of v, matching ais/internal/paired.
func ppBenchBootstrap95(v []float64, rng *rand.Rand) [2]float64 {
	if len(v) == 0 {
		return [2]float64{math.NaN(), math.NaN()}
	}
	const resamples = 10000
	meds := make([]float64, resamples)
	sample := make([]float64, len(v))
	for i := range meds {
		for j := range sample {
			sample[j] = v[rng.IntN(len(v))]
		}
		meds[i] = ppBenchMedian(sample)
	}
	slices.Sort(meds)
	return [2]float64{meds[resamples*25/1000], meds[resamples*975/1000]}
}

func summarizePPBenchRound(obs []ppBenchObservation, wall time.Duration, wantDecodeTokens int, srvHits, srvTotal uint64) ppBenchRoundMetrics {
	m := ppBenchRoundMetrics{
		Requests:          len(obs),
		WallSec:           wall.Seconds(),
		ServerHitTokens:   srvHits,
		ServerTotalTokens: srvTotal,
		Outputs:           make(map[string]string, len(obs)),
	}
	if srvTotal > 0 {
		m.ServerHitRate = float64(srvHits) / float64(srvTotal)
	}
	var ttft, coldTTFT, warmTTFT, tpot, e2e []float64
	var idealHitSum, promptSum int64
	for _, o := range obs {
		msTTFT := float64(o.TTFT.Nanoseconds()) / 1e6
		msE2E := float64(o.E2E.Nanoseconds()) / 1e6
		msTPOT := float64(o.TPOT.Nanoseconds()) / 1e6
		msMaxITL := float64(o.MaxITL.Nanoseconds()) / 1e6
		ttft = append(ttft, msTTFT)
		e2e = append(e2e, msE2E)
		if o.CompletionTokens >= 2 {
			tpot = append(tpot, msTPOT)
		}
		if o.CompletionTokens != wantDecodeTokens {
			m.TruncatedCount++
		}
		if msMaxITL > m.MaxITLMS {
			m.MaxITLMS = msMaxITL
		}
		if o.Warm {
			m.WarmRequests++
			warmTTFT = append(warmTTFT, msTTFT)
		} else {
			m.ColdRequests++
			coldTTFT = append(coldTTFT, msTTFT)
		}
		if o.TTFT <= ppBenchSLOTTFT && o.MaxITL <= ppBenchSLOMaxITL && o.CompletionTokens == wantDecodeTokens {
			m.SLOAttained++
		}
		idealHitSum += int64(o.IdealCached)
		promptSum += int64(o.PromptTokens)
		m.Outputs[o.Key] = o.OutputSHA256
	}
	if promptSum > 0 {
		m.IdealHitRate = float64(idealHitSum) / float64(promptSum)
	}
	m.TTFTP50MS = ppBenchPercentile(ttft, 0.50)
	m.TTFTP99MS = ppBenchPercentile(ttft, 0.99)
	m.TTFTMeanMS = ppBenchMean(ttft)
	m.ColdTTFTP99MS = ppBenchPercentile(coldTTFT, 0.99)
	m.WarmTTFTP50MS = ppBenchPercentile(warmTTFT, 0.50)
	m.WarmTTFTP99MS = ppBenchPercentile(warmTTFT, 0.99)
	m.TPOTP50MS = ppBenchPercentile(tpot, 0.50)
	m.TPOTP99MS = ppBenchPercentile(tpot, 0.99)
	m.E2EP50MS = ppBenchPercentile(e2e, 0.50)
	m.E2EP99MS = ppBenchPercentile(e2e, 0.99)
	if wall > 0 {
		m.GoodputReqPerSec = float64(m.SLOAttained) / wall.Seconds()
	}
	return m
}

// ppBenchVerdict holds the paired ABBA comparison summary and pass/fail gates.
type ppBenchVerdict struct {
	Rounds int

	BaseTTFTP50MS     float64
	CandTTFTP50MS     float64
	TTFTP50Speedup    float64
	TTFTP50CI95       [2]float64
	BaseTTFTP99MS     float64
	CandTTFTP99MS     float64
	TTFTP99Speedup    float64
	TTFTP99CI95       [2]float64
	BaseWarmTTFTP50MS float64
	CandWarmTTFTP50MS float64
	WarmTTFTP50Ratio  float64
	WarmTTFTP50CI95   [2]float64
	BaseWarmTTFTP99MS float64
	CandWarmTTFTP99MS float64
	WarmTTFTP99Ratio  float64
	WarmTTFTP99CI95   [2]float64
	BaseE2EP50MS      float64
	CandE2EP50MS      float64
	E2EP50Speedup     float64
	E2EP50CI95        [2]float64
	BaseTPOTP99MS     float64
	CandTPOTP99MS     float64
	TPOTP99Ratio      float64
	TPOTP99CI95       [2]float64
	BaseMaxITLMS      float64
	CandMaxITLMS      float64
	BaseGoodput       float64
	CandGoodput       float64
	BaseSLOAttained   float64
	CandSLOAttained   float64
	CandServerHitRate float64
	IdealHitRate      float64

	BaselineMaxPairwiseDiffs int
	CandSelfMaxPairwiseDiffs int
	CandMaxOutputDiffs       int
	DivergentKeys            []string
	HitRateBoundViolation    bool
	TruncatedViolation       bool

	Pass   bool
	Reason string
}

// ppBenchComparePaired evaluates candidate rounds against paired baseline
// rounds using median-of-ratios + 95% bootstrap CIs, TPOT non-regression,
// baseline-calibrated timed-run output fidelity, completion-length integrity,
// and the infinite-cache hit-rate upper bound.
func ppBenchComparePaired(base, cand []ppBenchRoundMetrics, minSpeedup, tpotTol float64, seed uint64) ppBenchVerdict {
	n := min(len(base), len(cand))
	v := ppBenchVerdict{Rounds: n}
	if n == 0 {
		v.Reason = "no paired rounds"
		return v
	}

	var (
		baseP50, candP50, rP50         []float64
		baseP99, candP99, rP99         []float64
		baseWP50, candWP50, rWP50      []float64
		baseWP99, candWP99, rWP99      []float64
		baseE2E, candE2E, rE2E         []float64
		baseTPOT, candTPOT, rTPOT      []float64
		baseMaxITL, candMaxITL         []float64
		baseGoodput, candGoodput       []float64
		baseSLO, candSLO               []float64
		candHitRate, idealHitRate      []float64
	)

	safeRatio := func(a, b float64) float64 {
		if b <= 0 || math.IsNaN(a) || math.IsNaN(b) {
			return math.NaN()
		}
		return a / b
	}

	for i := range n {
		b, c := base[i], cand[i]
		baseP50, candP50, rP50 = append(baseP50, b.TTFTP50MS), append(candP50, c.TTFTP50MS), append(rP50, safeRatio(b.TTFTP50MS, c.TTFTP50MS))
		baseP99, candP99, rP99 = append(baseP99, b.TTFTP99MS), append(candP99, c.TTFTP99MS), append(rP99, safeRatio(b.TTFTP99MS, c.TTFTP99MS))
		baseWP50, candWP50, rWP50 = append(baseWP50, b.WarmTTFTP50MS), append(candWP50, c.WarmTTFTP50MS), append(rWP50, safeRatio(b.WarmTTFTP50MS, c.WarmTTFTP50MS))
		baseWP99, candWP99, rWP99 = append(baseWP99, b.WarmTTFTP99MS), append(candWP99, c.WarmTTFTP99MS), append(rWP99, safeRatio(b.WarmTTFTP99MS, c.WarmTTFTP99MS))
		baseE2E, candE2E, rE2E = append(baseE2E, b.E2EP50MS), append(candE2E, c.E2EP50MS), append(rE2E, safeRatio(b.E2EP50MS, c.E2EP50MS))
		baseTPOT, candTPOT, rTPOT = append(baseTPOT, b.TPOTP99MS), append(candTPOT, c.TPOTP99MS), append(rTPOT, safeRatio(b.TPOTP99MS, c.TPOTP99MS))
		baseMaxITL, candMaxITL = append(baseMaxITL, b.MaxITLMS), append(candMaxITL, c.MaxITLMS)
		baseGoodput, candGoodput = append(baseGoodput, b.GoodputReqPerSec), append(candGoodput, c.GoodputReqPerSec)
		baseSLO = append(baseSLO, float64(b.SLOAttained)/float64(max(1, b.Requests)))
		candSLO = append(candSLO, float64(c.SLOAttained)/float64(max(1, c.Requests)))
		candHitRate = append(candHitRate, c.ServerHitRate)
		idealHitRate = append(idealHitRate, c.IdealHitRate)
		if c.ServerHitRate > c.IdealHitRate+1e-9 {
			v.HitRateBoundViolation = true
		}
		if b.TruncatedCount > 0 || c.TruncatedCount > 0 {
			v.TruncatedViolation = true
		}
	}

	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	v.BaseTTFTP50MS, v.CandTTFTP50MS = ppBenchMedian(baseP50), ppBenchMedian(candP50)
	v.TTFTP50Speedup, v.TTFTP50CI95 = ppBenchMedian(rP50), ppBenchBootstrap95(rP50, rng)
	v.BaseTTFTP99MS, v.CandTTFTP99MS = ppBenchMedian(baseP99), ppBenchMedian(candP99)
	v.TTFTP99Speedup, v.TTFTP99CI95 = ppBenchMedian(rP99), ppBenchBootstrap95(rP99, rng)
	v.BaseWarmTTFTP50MS, v.CandWarmTTFTP50MS = ppBenchMedian(baseWP50), ppBenchMedian(candWP50)
	v.WarmTTFTP50Ratio, v.WarmTTFTP50CI95 = ppBenchMedian(rWP50), ppBenchBootstrap95(rWP50, rng)
	v.BaseWarmTTFTP99MS, v.CandWarmTTFTP99MS = ppBenchMedian(baseWP99), ppBenchMedian(candWP99)
	v.WarmTTFTP99Ratio, v.WarmTTFTP99CI95 = ppBenchMedian(rWP99), ppBenchBootstrap95(rWP99, rng)
	v.BaseE2EP50MS, v.CandE2EP50MS = ppBenchMedian(baseE2E), ppBenchMedian(candE2E)
	v.E2EP50Speedup, v.E2EP50CI95 = ppBenchMedian(rE2E), ppBenchBootstrap95(rE2E, rng)
	v.BaseTPOTP99MS, v.CandTPOTP99MS = ppBenchMedian(baseTPOT), ppBenchMedian(candTPOT)
	v.TPOTP99Ratio, v.TPOTP99CI95 = ppBenchMedian(rTPOT), ppBenchBootstrap95(rTPOT, rng)
	v.BaseMaxITLMS, v.CandMaxITLMS = ppBenchMedian(baseMaxITL), ppBenchMedian(candMaxITL)
	v.BaseGoodput, v.CandGoodput = ppBenchMedian(baseGoodput), ppBenchMedian(candGoodput)
	v.BaseSLOAttained, v.CandSLOAttained = ppBenchMedian(baseSLO), ppBenchMedian(candSLO)
	v.CandServerHitRate, v.IdealHitRate = ppBenchMedian(candHitRate), ppBenchMedian(idealHitRate)

	// Calibrate allowed timed-run output spread from baseline's own pairwise
	// diffs across rounds (mirroring servepair commit e9cab99).
	countDiffs := func(a, b map[string]string) int {
		diffs := 0
		for k, va := range a {
			if vb, ok := b[k]; !ok || va != vb {
				diffs++
			}
		}
		for k := range b {
			if _, ok := a[k]; !ok {
				diffs++
			}
		}
		return diffs
	}
	for i := range n {
		for j := i + 1; j < n; j++ {
			v.BaselineMaxPairwiseDiffs = max(v.BaselineMaxPairwiseDiffs, countDiffs(base[i].Outputs, base[j].Outputs))
			v.CandSelfMaxPairwiseDiffs = max(v.CandSelfMaxPairwiseDiffs, countDiffs(cand[i].Outputs, cand[j].Outputs))
		}
	}
	divSet := make(map[string]struct{})
	for i := range n {
		v.CandMaxOutputDiffs = max(v.CandMaxOutputDiffs, countDiffs(base[0].Outputs, cand[i].Outputs))
		for k, vb := range base[0].Outputs {
			if vc, ok := cand[i].Outputs[k]; !ok || vb != vc {
				divSet[k] = struct{}{}
			}
		}
	}
	for k := range divSet {
		v.DivergentKeys = append(v.DivergentKeys, k)
	}
	slices.Sort(v.DivergentKeys)

	switch {
	case v.TruncatedViolation:
		v.Reason = "truncated completion detected"
	case v.HitRateBoundViolation:
		v.Reason = fmt.Sprintf("server hit rate %.4f exceeded ideal bound %.4f", v.CandServerHitRate, v.IdealHitRate)
	case v.CandSelfMaxPairwiseDiffs > v.BaselineMaxPairwiseDiffs:
		v.Reason = fmt.Sprintf("candidate self output spread %d exceeded baseline pairwise spread %d", v.CandSelfMaxPairwiseDiffs, v.BaselineMaxPairwiseDiffs)
	case v.CandMaxOutputDiffs > v.BaselineMaxPairwiseDiffs:
		v.Reason = fmt.Sprintf("timed output diffs %d exceeded baseline pairwise spread %d", v.CandMaxOutputDiffs, v.BaselineMaxPairwiseDiffs)
	case !(v.TPOTP99CI95[0] >= 1-tpotTol):
		v.Reason = fmt.Sprintf("TPOT p99 ratio CI95 [%.4f, %.4f] fell below %.4f", v.TPOTP99CI95[0], v.TPOTP99CI95[1], 1-tpotTol)
	case !(v.TTFTP50CI95[0] >= minSpeedup):
		v.Reason = fmt.Sprintf("TTFT p50 speedup CI95 [%.4f, %.4f] below min-speedup %.2f", v.TTFTP50CI95[0], v.TTFTP50CI95[1], minSpeedup)
	default:
		v.Pass = true
		v.Reason = "ok"
	}
	return v
}
