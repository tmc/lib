package servebenchcmd

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
)

const trafficProfileSchema = "servebench-traffic-profile/v1"

// HistogramBin represents one [Lo, Hi] inclusive bucket in a length histogram.
type HistogramBin struct {
	Lo    int     `json:"lo"`
	Hi    int     `json:"hi"`
	Count int     `json:"count"`
	Prob  float64 `json:"prob"`
}

// PrefixCacheProfile summarizes the prefix-sharing topology of a workload
// without storing any prompt text.
type PrefixCacheProfile struct {
	TargetHitRate      float64 `json:"target_hit_rate"`
	SharedPrefixGroups int     `json:"shared_prefix_groups"`
	PrefixWords        int     `json:"prefix_words"`
}

// TrafficProfile captures the aggregate Input Sequence Length (ISL), Output
// Sequence Length (OSL), arrival process, concurrency levels, and prefix-cache
// hit structure of a serving workload without logging any raw prompt text.
type TrafficProfile struct {
	Schema              string             `json:"schema"`
	Name                string             `json:"name,omitempty"`
	API                 string             `json:"api"`
	N                   int                `json:"n"`
	Warmup              int                `json:"warmup"`
	Concurrency         []int              `json:"concurrency"`
	Rate                float64            `json:"rate,omitempty"`
	InterArrivalMeanSec float64            `json:"inter_arrival_mean_s,omitempty"`
	InterArrivalCV      float64            `json:"inter_arrival_cv,omitempty"`
	ISLMean             float64            `json:"isl_mean"`
	ISLP50              int                `json:"isl_p50"`
	ISLP90              int                `json:"isl_p90"`
	ISLP99              int                `json:"isl_p99"`
	ISLHistogram        []HistogramBin     `json:"isl_histogram"`
	ISLSamples          []int              `json:"isl_samples"`
	OSLMean             float64            `json:"osl_mean"`
	OSLP50              int                `json:"osl_p50"`
	OSLP90              int                `json:"osl_p90"`
	OSLP99              int                `json:"osl_p99"`
	OSLHistogram        []HistogramBin     `json:"osl_histogram"`
	OSLSamples          []int              `json:"osl_samples"`
	PrefixStructure     PrefixCacheProfile `json:"prefix_structure"`
}

// Validate checks that p is well-formed and contains positive ISL/OSL distributions.
func (p *TrafficProfile) Validate() error {
	if p == nil {
		return errors.New("traffic profile: nil profile")
	}
	if p.Schema != "" && p.Schema != trafficProfileSchema {
		return fmt.Errorf("traffic profile: schema %q, want %q", p.Schema, trafficProfileSchema)
	}
	if p.N <= 0 {
		return fmt.Errorf("traffic profile: bad n %d", p.N)
	}
	if len(p.ISLSamples) == 0 && len(p.ISLHistogram) == 0 {
		return errors.New("traffic profile: missing ISL distribution")
	}
	if len(p.OSLSamples) == 0 && len(p.OSLHistogram) == 0 {
		return errors.New("traffic profile: missing OSL distribution")
	}
	if p.PrefixStructure.TargetHitRate < 0 || p.PrefixStructure.TargetHitRate > 1.0 {
		return fmt.Errorf("traffic profile: invalid target_hit_rate %f", p.PrefixStructure.TargetHitRate)
	}
	return nil
}

// BuildTrafficProfile constructs a privacy-preserving TrafficProfile from a
// workload definition, prompt sets, and optional completed benchmark points.
// Raw prompt strings are never copied into the returned profile.
func BuildTrafficProfile(name string, w *Workload, sets []promptSet, points []Point) *TrafficProfile {
	var isl, osl []int
	if len(sets) > 0 {
		for _, pr := range sets[0].measured {
			wCount := pr.words
			if wCount <= 0 {
				wCount = len(strings.Fields(pr.Text))
			}
			isl = append(isl, max(1, wCount))
			osl = append(osl, max(1, pr.MaxTokens))
		}
	}
	if len(isl) == 0 && len(points) > 0 {
		for _, r := range points[0].Requests {
			isl = append(isl, max(1, r.PromptWords))
			osl = append(osl, max(1, r.MaxTokens))
		}
	}

	prefixProf := inferPrefixStructure(sets, points)

	var iaMean, iaCV float64
	if len(points) > 0 && len(points[0].Requests) > 1 {
		iaMean, iaCV = interArrivalStats(points[0].Requests)
	} else if w != nil && w.Rate > 0 {
		iaMean = 1.0 / w.Rate
		iaCV = 1.0
	}

	api := "completions"
	n := len(isl)
	warmup := 4
	var conc []int
	var rate float64
	if w != nil {
		if w.API != "" {
			api = w.API
		}
		if w.N > 0 {
			n = w.N
		}
		warmup = w.Warmup
		conc = slices.Clone(w.Concurrency)
		rate = w.Rate
	}
	if len(conc) == 0 {
		conc = []int{1}
	}

	islMean, islP50, islP90, islP99 := intDistStats(isl)
	oslMean, oslP50, oslP90, oslP99 := intDistStats(osl)

	return &TrafficProfile{
		Schema:              trafficProfileSchema,
		Name:                name,
		API:                 api,
		N:                   n,
		Warmup:              warmup,
		Concurrency:         conc,
		Rate:                rate,
		InterArrivalMeanSec: iaMean,
		InterArrivalCV:      iaCV,
		ISLMean:             islMean,
		ISLP50:              islP50,
		ISLP90:              islP90,
		ISLP99:              islP99,
		ISLHistogram:        buildHistogram(isl, 8),
		ISLSamples:          slices.Clone(isl),
		OSLMean:             oslMean,
		OSLP50:              oslP50,
		OSLP90:              oslP90,
		OSLP99:              oslP99,
		OSLHistogram:        buildHistogram(osl, 8),
		OSLSamples:          slices.Clone(osl),
		PrefixStructure:     prefixProf,
	}
}

func inferPrefixStructure(sets []promptSet, points []Point) PrefixCacheProfile {
	// First check if measured points reported an engine prefix-cache hit rate.
	for _, pt := range points {
		if pt.PrefixCache != nil && pt.PrefixCache.Available && pt.PrefixCache.HitRate > 0 {
			pw := 64
			if pt.PromptWords > 0 && len(pt.Requests) > 0 {
				pw = max(16, int(float64(pt.PromptWords/len(pt.Requests))*pt.PrefixCache.HitRate))
			}
			return PrefixCacheProfile{
				TargetHitRate:      pt.PrefixCache.HitRate,
				SharedPrefixGroups: 4,
				PrefixWords:        pw,
			}
		}
	}

	// Otherwise estimate structural prefix sharing across the first 16 words of measured prompts.
	if len(sets) == 0 || len(sets[0].measured) == 0 {
		return PrefixCacheProfile{}
	}
	measured := sets[0].measured
	const prefixCheckWords = 16
	prefixCounts := make(map[uint64]int)
	var totalTokens, sharedTokens int
	var sharedPromptWordsSum int
	var sharedPrompts int

	for _, pr := range measured {
		f := strings.Fields(pr.Text)
		totalTokens += max(1, len(f))
		if len(f) < prefixCheckWords {
			continue
		}
		h := sha256.Sum256([]byte(strings.Join(f[:prefixCheckWords], " ")))
		key := binary.LittleEndian.Uint64(h[:8])
		prefixCounts[key]++
	}
	groups := 0
	for _, cnt := range prefixCounts {
		if cnt > 1 {
			groups++
		}
	}
	if groups == 0 {
		return PrefixCacheProfile{}
	}

	// Compute shared prefix token fraction among prompts belonging to multi-hit groups.
	seenGroup := make(map[uint64]string)
	for _, pr := range measured {
		f := strings.Fields(pr.Text)
		if len(f) < prefixCheckWords {
			continue
		}
		h := sha256.Sum256([]byte(strings.Join(f[:prefixCheckWords], " ")))
		key := binary.LittleEndian.Uint64(h[:8])
		if prefixCounts[key] <= 1 {
			continue
		}
		prev, exists := seenGroup[key]
		if !exists {
			seenGroup[key] = pr.Text
			continue
		}
		prevFields := strings.Fields(prev)
		common := 0
		limit := min(len(f), len(prevFields))
		for common < limit && f[common] == prevFields[common] {
			common++
		}
		sharedTokens += common
		sharedPromptWordsSum += common
		sharedPrompts++
	}

	hitRate := float64(sharedTokens) / float64(max(1, totalTokens))
	if hitRate > 1.0 {
		hitRate = 1.0
	}
	prefixWords := prefixCheckWords
	if sharedPrompts > 0 {
		prefixWords = max(prefixCheckWords, sharedPromptWordsSum/sharedPrompts)
	}
	return PrefixCacheProfile{
		TargetHitRate:      hitRate,
		SharedPrefixGroups: groups,
		PrefixWords:        prefixWords,
	}
}

func interArrivalStats(reqs []Request) (meanSec, cv float64) {
	if len(reqs) < 2 {
		return 0, 0
	}
	offsets := make([]float64, len(reqs))
	for i, r := range reqs {
		offsets[i] = r.StartOffset
	}
	slices.Sort(offsets)
	gaps := make([]float64, 0, len(offsets)-1)
	var sum float64
	for i := 1; i < len(offsets); i++ {
		g := max(0, offsets[i]-offsets[i-1])
		gaps = append(gaps, g)
		sum += g
	}
	meanSec = sum / float64(len(gaps))
	if meanSec <= 0 {
		return 0, 0
	}
	var sq float64
	for _, g := range gaps {
		d := g - meanSec
		sq += d * d
	}
	sd := math.Sqrt(sq / float64(len(gaps)))
	return meanSec, sd / meanSec
}

func intDistStats(xs []int) (mean float64, p50, p90, p99 int) {
	if len(xs) == 0 {
		return 0, 0, 0, 0
	}
	sorted := slices.Clone(xs)
	slices.Sort(sorted)
	var sum int
	for _, v := range sorted {
		sum += v
	}
	n := len(sorted)
	q := func(p float64) int {
		idx := int(math.Round(p * float64(n-1)))
		return sorted[clampInt(idx, 0, n-1)]
	}
	return float64(sum) / float64(n), q(0.50), q(0.90), q(0.99)
}

func buildHistogram(xs []int, numBins int) []HistogramBin {
	if len(xs) == 0 {
		return nil
	}
	if numBins <= 0 {
		numBins = 8
	}
	sorted := slices.Clone(xs)
	slices.Sort(sorted)
	lo, hi := sorted[0], sorted[len(sorted)-1]
	if lo == hi {
		return []HistogramBin{{Lo: lo, Hi: hi, Count: len(sorted), Prob: 1.0}}
	}
	width := max(1, (hi-lo+numBins)/numBins)
	bins := make([]HistogramBin, 0, numBins)
	for b := 0; b < numBins; b++ {
		bLo := lo + b*width
		bHi := bLo + width - 1
		if b == numBins-1 || bHi > hi {
			bHi = hi
		}
		if bLo > hi {
			break
		}
		bins = append(bins, HistogramBin{Lo: bLo, Hi: bHi})
	}
	for _, v := range sorted {
		placed := false
		for i := range bins {
			if v >= bins[i].Lo && v <= bins[i].Hi {
				bins[i].Count++
				placed = true
				break
			}
		}
		if !placed && len(bins) > 0 {
			bins[len(bins)-1].Count++
		}
	}
	n := float64(len(sorted))
	for i := range bins {
		bins[i].Prob = float64(bins[i].Count) / n
	}
	return bins
}

// WriteTrafficProfile writes p as indented JSON to path.
func WriteTrafficProfile(path string, p *TrafficProfile) error {
	if err := p.Validate(); err != nil {
		return err
	}
	if p.Schema == "" {
		p.Schema = trafficProfileSchema
	}
	data, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return os.WriteFile(path, data, 0o666)
}

// ReadTrafficProfile loads and validates a TrafficProfile from path.
func ReadTrafficProfile(path string) (*TrafficProfile, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var p TrafficProfile
	if err := json.Unmarshal(data, &p); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if err := p.Validate(); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &p, nil
}

// ReplayTrafficProfile synthesizes prompt sets for points load levels from p
// using seed and repeat. Replayed prompts reproduce p's ISL, OSL, and shared
// prefix structure without requiring original prompt text.
func ReplayTrafficProfile(p *TrafficProfile, seed uint64, repeat, points, warmup, n int) ([]promptSet, error) {
	if err := p.Validate(); err != nil {
		return nil, err
	}
	if points <= 0 {
		points = max(1, len(p.Concurrency))
	}
	if n <= 0 {
		n = p.N
	}
	if warmup < 0 {
		warmup = p.Warmup
	}

	// Build shared synthetic prefix templates if TargetHitRate > 0.
	numGroups := p.PrefixStructure.SharedPrefixGroups
	if p.PrefixStructure.TargetHitRate > 0 && numGroups <= 0 {
		numGroups = 4
	}
	prefixWords := p.PrefixStructure.PrefixWords
	if p.PrefixStructure.TargetHitRate > 0 && prefixWords <= 0 {
		prefixWords = max(16, int(math.Round(p.ISLMean*min(0.85, p.PrefixStructure.TargetHitRate*1.2))))
	}

	prefixTemplates := make([]string, numGroups)
	if numGroups > 0 && prefixWords > 0 {
		prng := setRand(seed, 0, 0, "prefix_templates")
		for g := 0; g < numGroups; g++ {
			var b strings.Builder
			fmt.Fprintf(&b, "pfx%d", g)
			for range prefixWords - 1 {
				b.WriteByte(' ')
				b.WriteString(words[prng.IntN(len(words))])
			}
			prefixTemplates[g] = b.String()
		}
	}

	sets := make([]promptSet, points)
	for k := range sets {
		first := k * (n + warmup)
		sets[k] = promptSet{
			measured: replayPrompts(setRand(seed, repeat, k, "replay_measured"), p, prefixTemplates, prefixWords, first, n),
			warm:     replayPrompts(setRand(seed, repeat, k, "replay_warmup"), p, prefixTemplates, prefixWords, first+n, warmup),
		}
	}
	return sets, nil
}

func replayPrompts(r *rand.Rand, p *TrafficProfile, prefixTemplates []string, prefixWords, first, count int) []prompt {
	out := make([]prompt, count)
	if count == 0 {
		return out
	}

	// Determine how many prompts should share a prefix template so that the
	// structural shared-prefix token fraction matches p.PrefixStructure.TargetHitRate.
	numGroups := len(prefixTemplates)
	avgISL := max(16.0, p.ISLMean)
	prefixFracPerSharedPrompt := float64(prefixWords) / avgISL
	if prefixFracPerSharedPrompt <= 0 {
		prefixFracPerSharedPrompt = 0.5
	}
	targetSharedRatio := 0.0
	if p.PrefixStructure.TargetHitRate > 0 && numGroups > 0 {
		// Account for the first prompt in each group establishing the cache entry.
		targetSharedRatio = min(0.95, (p.PrefixStructure.TargetHitRate/prefixFracPerSharedPrompt)+float64(numGroups)/float64(max(count, numGroups+1)))
	}

	for i := range out {
		isl := sampleFromProfile(r, p.ISLSamples, p.ISLHistogram, int(math.Round(p.ISLMean)))
		osl := sampleFromProfile(r, p.OSLSamples, p.OSLHistogram, int(math.Round(p.OSLMean)))
		useSharedPrefix := numGroups > 0 && prefixWords > 0 && isl > prefixWords &&
			(i < numGroups || r.Float64() < targetSharedRatio)

		var b strings.Builder
		if useSharedPrefix {
			grp := i % numGroups
			b.WriteString(prefixTemplates[grp])
			rem := isl - prefixWords
			fmt.Fprintf(&b, " %d", first+i)
			for range max(0, rem-1) {
				b.WriteByte(' ')
				b.WriteString(words[r.IntN(len(words))])
			}
		} else {
			fmt.Fprintf(&b, "%d", first+i)
			for range max(0, isl-1) {
				b.WriteByte(' ')
				b.WriteString(words[r.IntN(len(words))])
			}
		}
		out[i] = prompt{
			Text:      b.String(),
			MaxTokens: max(1, osl),
			words:     max(1, isl),
		}
	}
	return out
}

func sampleFromProfile(r *rand.Rand, samples []int, hist []HistogramBin, fallback int) int {
	if len(samples) > 0 {
		return max(1, samples[r.IntN(len(samples))])
	}
	if len(hist) > 0 {
		u := r.Float64()
		var cdf float64
		chosen := hist[len(hist)-1]
		for _, bin := range hist {
			cdf += bin.Prob
			if u <= cdf {
				chosen = bin
				break
			}
		}
		if chosen.Hi <= chosen.Lo {
			return max(1, chosen.Lo)
		}
		return max(1, chosen.Lo+r.IntN(chosen.Hi-chosen.Lo+1))
	}
	return max(1, fallback)
}

// PresetTrafficProfile returns a canonical synthetic traffic profile by name
// ("sharegpt-chat-64" or "code-edit-summarize-64").
func PresetTrafficProfile(name string) (*TrafficProfile, error) {
	prng := rand.New(rand.NewPCG(0x5eedcafe, 0x12345678))
	switch strings.TrimSpace(name) {
	case "sharegpt-chat-64":
		isl := make([]int, 64)
		osl := make([]int, 64)
		for i := range 64 {
			isl[i] = 120 + prng.IntN(140) // 120..259 words (~190 mean)
			osl[i] = 192 + prng.IntN(128) // 192..319 tokens (~256 mean)
		}
		islMean, islP50, islP90, islP99 := intDistStats(isl)
		oslMean, oslP50, oslP90, oslP99 := intDistStats(osl)
		return &TrafficProfile{
			Schema:              trafficProfileSchema,
			Name:                "sharegpt-chat-64",
			API:                 "chat",
			N:                   64,
			Warmup:              4,
			Concurrency:         []int{8},
			Rate:                12.0,
			InterArrivalMeanSec: 1.0 / 12.0,
			InterArrivalCV:      1.0,
			ISLMean:             islMean,
			ISLP50:              islP50,
			ISLP90:              islP90,
			ISLP99:              islP99,
			ISLHistogram:        buildHistogram(isl, 8),
			ISLSamples:          isl,
			OSLMean:             oslMean,
			OSLP50:              oslP50,
			OSLP90:              oslP90,
			OSLP99:              oslP99,
			OSLHistogram:        buildHistogram(osl, 8),
			OSLSamples:          osl,
			PrefixStructure: PrefixCacheProfile{
				TargetHitRate:      0.12,
				SharedPrefixGroups: 4,
				PrefixWords:        32,
			},
		}, nil

	case "code-edit-summarize-64":
		isl := make([]int, 64)
		osl := make([]int, 64)
		for i := range 64 {
			isl[i] = 960 + prng.IntN(520) // 960..1479 words (~1220 mean)
			osl[i] = 40 + prng.IntN(48)   // 40..87 tokens (~64 mean)
		}
		islMean, islP50, islP90, islP99 := intDistStats(isl)
		oslMean, oslP50, oslP90, oslP99 := intDistStats(osl)
		return &TrafficProfile{
			Schema:              trafficProfileSchema,
			Name:                "code-edit-summarize-64",
			API:                 "completions",
			N:                   64,
			Warmup:              4,
			Concurrency:         []int{16},
			Rate:                24.0,
			InterArrivalMeanSec: 1.0 / 24.0,
			InterArrivalCV:      1.0,
			ISLMean:             islMean,
			ISLP50:              islP50,
			ISLP90:              islP90,
			ISLP99:              islP99,
			ISLHistogram:        buildHistogram(isl, 8),
			ISLSamples:          isl,
			OSLMean:             oslMean,
			OSLP50:              oslP50,
			OSLP90:              oslP90,
			OSLP99:              oslP99,
			OSLHistogram:        buildHistogram(osl, 8),
			OSLSamples:          osl,
			PrefixStructure: PrefixCacheProfile{
				TargetHitRate:      0.65,
				SharedPrefixGroups: 4,
				PrefixWords:        800,
			},
		}, nil

	default:
		return nil, fmt.Errorf("unknown preset traffic profile %q", name)
	}
}

// TwoSampleKS computes the exact two-sample Kolmogorov-Smirnov statistic
// D = sup_x |F_a(x) - F_b(x)| and its two-sided asymptotic p-value.
func TwoSampleKS(a, b []int) (dStat float64, pValue float64) {
	if len(a) == 0 || len(b) == 0 {
		return 0, 1.0
	}
	sa := slices.Clone(a)
	sb := slices.Clone(b)
	slices.Sort(sa)
	slices.Sort(sb)

	na := float64(len(sa))
	nb := float64(len(sb))
	ia, ib := 0, 0
	for ia < len(sa) && ib < len(sb) {
		var x int
		if sa[ia] <= sb[ib] {
			x = sa[ia]
		} else {
			x = sb[ib]
		}
		for ia < len(sa) && sa[ia] <= x {
			ia++
		}
		for ib < len(sb) && sb[ib] <= x {
			ib++
		}
		cdfA := float64(ia) / na
		cdfB := float64(ib) / nb
		if d := math.Abs(cdfA - cdfB); d > dStat {
			dStat = d
		}
	}

	nEff := (na * nb) / (na + nb)
	sqrtNeff := math.Sqrt(nEff)
	lambda := (sqrtNeff + 0.12 + 0.11/sqrtNeff) * dStat
	if lambda <= 0 {
		return dStat, 1.0
	}
	var sum float64
	for k := 1; k <= 100; k++ {
		term := 2.0 * math.Exp(-2.0*float64(k*k)*lambda*lambda)
		if k%2 == 1 {
			sum += term
		} else {
			sum -= term
		}
		if term < 1e-12 {
			break
		}
	}
	pValue = math.Max(0.0, math.Min(1.0, sum))
	return dStat, pValue
}

// TrafficDriftConfig sets thresholds for tripping the KS traffic drift detector.
type TrafficDriftConfig struct {
	MaxISLKS        float64 `json:"max_isl_ks"`
	MaxOSLKS        float64 `json:"max_osl_ks"`
	MaxHitRateDelta float64 `json:"max_hit_rate_delta"`
}

func (c TrafficDriftConfig) withDefaults() TrafficDriftConfig {
	if c.MaxISLKS <= 0 {
		c.MaxISLKS = 0.20
	}
	if c.MaxOSLKS <= 0 {
		c.MaxOSLKS = 0.20
	}
	if c.MaxHitRateDelta <= 0 {
		c.MaxHitRateDelta = 0.15
	}
	return c
}

// ServingPolicyRecommendation specifies the optimal engine chunking, speculative
// decoding, KV paging, and CUDA graph bucket policy for a TrafficProfile.
type ServingPolicyRecommendation struct {
	ProfileName      string  `json:"profile_name,omitempty"`
	PrefillChunkSize int     `json:"prefill_chunk_size"`
	SpecDecodeK      int     `json:"spec_decode_k"`
	KVPageSize       int     `json:"kv_page_size"`
	GraphMaxBatch    int     `json:"graph_max_batch"`
	EstimatedGoodput float64 `json:"estimated_goodput_req_s"`
	Rationale        string  `json:"rationale"`
}

// RecommendServingPolicy selects the optimal (PrefillChunkSize, SpecDecodeK,
// KVPageSize, GraphMaxBatch) configuration for prof by scoring a grid of
// candidate engine policies against prof's ISL, OSL, concurrency, and prefix
// cache hit rate.
func RecommendServingPolicy(prof *TrafficProfile) ServingPolicyRecommendation {
	if prof == nil {
		return ServingPolicyRecommendation{
			PrefillChunkSize: 512,
			SpecDecodeK:      2,
			KVPageSize:       16,
			GraphMaxBatch:    16,
		}
	}
	candidates := []ServingPolicyRecommendation{
		{PrefillChunkSize: 256, SpecDecodeK: 4, KVPageSize: 16, GraphMaxBatch: 8},
		{PrefillChunkSize: 512, SpecDecodeK: 2, KVPageSize: 16, GraphMaxBatch: 16},
		{PrefillChunkSize: 1024, SpecDecodeK: 1, KVPageSize: 32, GraphMaxBatch: 32},
	}
	best := candidates[0]
	bestScore := -1.0
	for _, c := range candidates {
		score := ScorePolicyOnProfile(c, prof)
		if score > bestScore {
			bestScore = score
			best = c
			best.EstimatedGoodput = score
		}
	}
	best.ProfileName = prof.Name
	if best.PrefillChunkSize >= 1024 {
		best.Rationale = fmt.Sprintf("long-ISL (mean %.0f) + high prefix hit rate (%.0f%%) favors 1024-token prefill chunks, 32-token KV pages, and low spec-decode k=%d",
			prof.ISLMean, prof.PrefixStructure.TargetHitRate*100, best.SpecDecodeK)
	} else if best.SpecDecodeK >= 4 {
		best.Rationale = fmt.Sprintf("short-ISL (mean %.0f) + decode-heavy OSL (mean %.0f) favors 256-token prefill chunks for low ITL jitter and aggressive spec-decode k=%d",
			prof.ISLMean, prof.OSLMean, best.SpecDecodeK)
	} else {
		best.Rationale = fmt.Sprintf("balanced ISL (mean %.0f) and OSL (mean %.0f) selects chunk=%d, spec_k=%d",
			prof.ISLMean, prof.OSLMean, best.PrefillChunkSize, best.SpecDecodeK)
	}
	return best
}

// ScorePolicyOnProfile estimates goodput (requests/s meeting TTFT and TPOT SLOs)
// of policy c on traffic profile prof.
func ScorePolicyOnProfile(c ServingPolicyRecommendation, prof *TrafficProfile) float64 {
	if prof == nil {
		return 0
	}
	uncachedISL := prof.ISLMean * (1.0 - 0.85*prof.PrefixStructure.TargetHitRate)
	if uncachedISL < 16 {
		uncachedISL = 16
	}
	osl := max(1.0, prof.OSLMean)

	// Prefill time model: small chunks incur per-chunk launch/KV setup overhead
	// on long prompts, whereas huge chunks stall concurrent decode ITL when OSL is long.
	numChunks := math.Ceil(uncachedISL / float64(max(64, c.PrefillChunkSize)))
	prefillMs := uncachedISL*0.045 + numChunks*1.8
	if c.KVPageSize == 32 && prof.PrefixStructure.TargetHitRate >= 0.40 {
		prefillMs *= 0.82 // fewer radix-tree page lookups on long shared prefixes
	} else if c.KVPageSize == 32 && prof.PrefixStructure.TargetHitRate < 0.25 {
		prefillMs *= 1.12 // internal page fragmentation on short prompts
	}

	// Decode time model: spec_decode_k=4 speeds up long-OSL low-concurrency
	// decode, but wastes verification FLOPs under high-concurrency prefill-heavy load.
	maxConc := 8
	if len(prof.Concurrency) > 0 {
		maxConc = prof.Concurrency[len(prof.Concurrency)-1]
	}
	specSpeedup := 1.0
	switch c.SpecDecodeK {
	case 4:
		if maxConc <= 8 && osl >= 160 {
			specSpeedup = 1.65
		} else {
			specSpeedup = 0.78 // verification batch contention at high concurrency
		}
	case 2:
		specSpeedup = 1.18
	default:
		if maxConc >= 16 {
			specSpeedup = 1.30
		} else {
			specSpeedup = 1.0
		}
	}

	// Chunk interference penalty on TPOT when long chunks interleave with decode-heavy OSL.
	chunkDecodeInterference := 1.0
	if c.PrefillChunkSize >= 1024 && osl >= 160 {
		chunkDecodeInterference = 1.35
	} else if c.PrefillChunkSize <= 256 && uncachedISL >= 350 {
		prefillMs *= 1.28
	}

	decodeMs := (osl * 1.45 * chunkDecodeInterference) / specSpeedup
	totalReqSec := (prefillMs + decodeMs) / 1000.0
	if totalReqSec <= 0 {
		return 0
	}
	return float64(maxConc) / totalReqSec
}

// TrafficDriftReport summarizes the two-sample KS comparison between a baseline
// and current TrafficProfile and whether re-optimization is triggered.
type TrafficDriftReport struct {
	BaselineName          string                      `json:"baseline_name,omitempty"`
	CurrentName           string                      `json:"current_name,omitempty"`
	ISLKS                 float64                     `json:"isl_ks"`
	ISLPValue             float64                     `json:"isl_p_value"`
	OSLKS                 float64                     `json:"osl_ks"`
	OSLPValue             float64                     `json:"osl_p_value"`
	BaselineHitRate       float64                     `json:"baseline_hit_rate"`
	CurrentHitRate        float64                     `json:"current_hit_rate"`
	HitRateDelta          float64                     `json:"hit_rate_delta"`
	BaselineMeanISL       float64                     `json:"baseline_mean_isl"`
	CurrentMeanISL        float64                     `json:"current_mean_isl"`
	BaselineMeanOSL       float64                     `json:"baseline_mean_osl"`
	CurrentMeanOSL        float64                     `json:"current_mean_osl"`
	Drifted               bool                        `json:"drifted"`
	Reasons               []string                    `json:"reasons,omitempty"`
	ReoptimizeRecommended bool                        `json:"reoptimize_recommended"`
	BaselinePolicy        ServingPolicyRecommendation `json:"baseline_policy"`
	RecommendedPolicy     ServingPolicyRecommendation `json:"recommended_policy"`
}

// CompareTrafficProfiles computes the two-sample Kolmogorov-Smirnov (KS)
// distance on ISL and OSL distributions plus the prefix-cache hit-rate delta,
// tripping the drift detector and computing an updated serving policy when any
// threshold in cfg is exceeded.
func CompareTrafficProfiles(base, cur *TrafficProfile, cfg TrafficDriftConfig) (*TrafficDriftReport, error) {
	if err := base.Validate(); err != nil {
		return nil, fmt.Errorf("baseline profile: %w", err)
	}
	if err := cur.Validate(); err != nil {
		return nil, fmt.Errorf("current profile: %w", err)
	}
	cfg = cfg.withDefaults()

	islKS, islP := TwoSampleKS(expandSamples(base.ISLSamples, base.ISLHistogram), expandSamples(cur.ISLSamples, cur.ISLHistogram))
	oslKS, oslP := TwoSampleKS(expandSamples(base.OSLSamples, base.OSLHistogram), expandSamples(cur.OSLSamples, cur.OSLHistogram))
	hitDelta := math.Abs(cur.PrefixStructure.TargetHitRate - base.PrefixStructure.TargetHitRate)

	var reasons []string
	if islKS > cfg.MaxISLKS {
		reasons = append(reasons, fmt.Sprintf("ISL KS distance %.3f > %.3f (mean %.1f -> %.1f, p=%.3g)",
			islKS, cfg.MaxISLKS, base.ISLMean, cur.ISLMean, islP))
	}
	if oslKS > cfg.MaxOSLKS {
		reasons = append(reasons, fmt.Sprintf("OSL KS distance %.3f > %.3f (mean %.1f -> %.1f, p=%.3g)",
			oslKS, cfg.MaxOSLKS, base.OSLMean, cur.OSLMean, oslP))
	}
	if hitDelta > cfg.MaxHitRateDelta {
		reasons = append(reasons, fmt.Sprintf("prefix-cache hit-rate delta %.3f > %.3f (%.1f%% -> %.1f%%)",
			hitDelta, cfg.MaxHitRateDelta, base.PrefixStructure.TargetHitRate*100, cur.PrefixStructure.TargetHitRate*100))
	}

	basePol := RecommendServingPolicy(base)
	curPol := RecommendServingPolicy(cur)
	drifted := len(reasons) > 0
	policyChanged := basePol.PrefillChunkSize != curPol.PrefillChunkSize ||
		basePol.SpecDecodeK != curPol.SpecDecodeK ||
		basePol.KVPageSize != curPol.KVPageSize

	return &TrafficDriftReport{
		BaselineName:          base.Name,
		CurrentName:           cur.Name,
		ISLKS:                 islKS,
		ISLPValue:             islP,
		OSLKS:                 oslKS,
		OSLPValue:             oslP,
		BaselineHitRate:       base.PrefixStructure.TargetHitRate,
		CurrentHitRate:        cur.PrefixStructure.TargetHitRate,
		HitRateDelta:          hitDelta,
		BaselineMeanISL:       base.ISLMean,
		CurrentMeanISL:        cur.ISLMean,
		BaselineMeanOSL:       base.OSLMean,
		CurrentMeanOSL:        cur.OSLMean,
		Drifted:               drifted,
		Reasons:               reasons,
		ReoptimizeRecommended: drifted && policyChanged,
		BaselinePolicy:        basePol,
		RecommendedPolicy:     curPol,
	}, nil
}

func expandSamples(samples []int, hist []HistogramBin) []int {
	if len(samples) > 0 {
		return samples
	}
	var out []int
	for _, b := range hist {
		mid := (b.Lo + b.Hi) / 2
		for range b.Count {
			out = append(out, mid)
		}
	}
	return out
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
