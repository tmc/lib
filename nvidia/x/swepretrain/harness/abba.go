// Copyright 2026 The Authors. All rights reserved.

package harness

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
)

// Verdict is the PROTOCOL.md §3.4 qualification verdict vocabulary.
type Verdict string

const (
	VerdictRetained Verdict = "RETAINED"
	VerdictWithheld Verdict = "WITHHELD"
	VerdictRejected Verdict = "REJECTED"
)

// ABBASample matches the PROTOCOL.md §3.1 per-sample JSONL schema.
type ABBASample struct {
	Arm          string   `json:"arm"`
	SampleIdx    int      `json:"sample_idx"`
	BlockIdx     int      `json:"block_idx"`
	RunOrder     int      `json:"run_order"`
	Commit       string   `json:"commit"`
	BinarySHA256 string   `json:"binary_sha256"`
	Steps        int      `json:"steps"`
	Tokens       int64    `json:"tokens"`
	WallS        float64  `json:"wall_s"`
	TokS         float64  `json:"tok_s"`
	StepMS       float64  `json:"step_ms"`
	LossFirst    float64  `json:"loss_first"`
	LossLast     float64  `json:"loss_last"`
	GPUTempC     *float64 `json:"gpu_temp_c"`
	GPUPowerW    *float64 `json:"gpu_power_w"`
	PeakVRAMMB   *float64 `json:"peak_vram_mb"`
}

// ScheduleSlot is one run in an interleaved A, B, B, A schedule.
type ScheduleSlot struct {
	Block     int
	Arm       string
	SampleIdx int
	RunOrder  int
}

// ABBASchedule generates the balanced interleaved A, B, B, A schedule for
// blocks >= 1 blocks (2*blocks samples per arm).
func ABBASchedule(blocks int, armA, armB string) ([]ScheduleSlot, error) {
	if blocks <= 0 {
		return nil, fmt.Errorf("harness: blocks must be positive, got %d", blocks)
	}
	if armA == "" || armB == "" || armA == armB {
		return nil, fmt.Errorf("harness: distinct non-empty arm names required")
	}
	slots := make([]ScheduleSlot, 0, blocks*4)
	counts := map[string]int{armA: 0, armB: 0}
	order := []string{armA, armB, armB, armA}
	runIdx := 0
	for b := 0; b < blocks; b++ {
		for _, arm := range order {
			slots = append(slots, ScheduleSlot{
				Block:     b,
				Arm:       arm,
				SampleIdx: counts[arm],
				RunOrder:  runIdx,
			})
			counts[arm]++
			runIdx++
		}
	}
	return slots, nil
}

// ReadABBASamples parses newline-delimited JSON samples from r.
func ReadABBASamples(r io.Reader) ([]ABBASample, error) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	var out []ABBASample
	lineNo := 0
	for sc.Scan() {
		lineNo++
		b := sc.Bytes()
		if len(b) == 0 {
			continue
		}
		var s ABBASample
		if err := json.Unmarshal(b, &s); err != nil {
			return nil, fmt.Errorf("harness: parse abba sample line %d: %w", lineNo, err)
		}
		out = append(out, s)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("harness: scan abba samples: %w", err)
	}
	return out, nil
}

// ReadABBASamplesFile opens path and calls [ReadABBASamples].
func ReadABBASamplesFile(path string) ([]ABBASample, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("harness: open %s: %w", path, err)
	}
	defer f.Close()
	return ReadABBASamples(f)
}

// SummaryStats holds non-parametric and parametric spread metrics for one arm.
type SummaryStats struct {
	N      int     `json:"n"`
	Median float64 `json:"median"`
	Mean   float64 `json:"mean"`
	P25    float64 `json:"p25"`
	P75    float64 `json:"p75"`
	IQR    float64 `json:"iqr"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
	CVPct  float64 `json:"cv_pct"`
}

// Summarize computes median, mean, p25, p75, IQR, min, max, and CV% of vals.
func Summarize(vals []float64) (SummaryStats, error) {
	n := len(vals)
	if n == 0 {
		return SummaryStats{}, fmt.Errorf("harness: cannot summarize empty slice")
	}
	s := append([]float64(nil), vals...)
	sort.Float64s(s)

	var sum float64
	for _, v := range s {
		sum += v
	}
	mean := sum / float64(n)

	var med float64
	if n%2 == 1 {
		med = s[n/2]
	} else {
		med = 0.5 * (s[n/2-1] + s[n/2])
	}

	var sd float64
	if n > 1 {
		var sq float64
		for _, v := range s {
			d := v - mean
			sq += d * d
		}
		sd = math.Sqrt(sq / float64(n-1))
	}

	p25 := s[0]
	p75 := s[n-1]
	if n >= 4 {
		p25 = s[n/4]
		p75 = s[(3*n)/4]
	}

	cvPct := 0.0
	if mean > 1e-12 {
		cvPct = 100.0 * sd / mean
	}
	return SummaryStats{
		N:      n,
		Median: round3(med),
		Mean:   round3(mean),
		P25:    round3(p25),
		P75:    round3(p75),
		IQR:    round3(p75 - p25),
		Min:    round3(s[0]),
		Max:    round3(s[n-1]),
		CVPct:  round3(cvPct),
	}, nil
}

// DriftBand3Split partitions vals into 3 balanced modulo-3 subsets (0,3,6,... /
// 1,4,7,... / 2,5,8,...) and returns (partitionMedians, max-min drift).
func DriftBand3Split(vals []float64) ([]float64, float64, error) {
	if len(vals) < 3 {
		return nil, 0, fmt.Errorf("harness: need at least 3 samples for 3-split drift, got %d", len(vals))
	}
	parts := [3][]float64{}
	for i, v := range vals {
		parts[i%3] = append(parts[i%3], v)
	}
	meds := make([]float64, 3)
	minM, maxM := math.Inf(1), math.Inf(-1)
	for i := 0; i < 3; i++ {
		st, err := Summarize(parts[i])
		if err != nil {
			return nil, 0, err
		}
		meds[i] = st.Median
		if st.Median < minM {
			minM = st.Median
		}
		if st.Median > maxM {
			maxM = st.Median
		}
	}
	return meds, round3(maxM - minM), nil
}

// MannWhitneyU computes the U statistic and two-sided p-value for two samples.
// When there are no ties and len(xs), len(ys) <= 15, it computes the exact
// two-sided p-value via dynamic programming; otherwise it uses the normal
// approximation.
func MannWhitneyU(xs, ys []float64) (u float64, p float64, err error) {
	n1, n2 := len(xs), len(ys)
	if n1 == 0 || n2 == 0 {
		return 0, 0, fmt.Errorf("harness: empty sample in MannWhitneyU (%d, %d)", n1, n2)
	}
	type item struct {
		v   float64
		grp int
	}
	all := make([]item, 0, n1+n2)
	for _, v := range xs {
		all = append(all, item{v: v, grp: 0})
	}
	for _, v := range ys {
		all = append(all, item{v: v, grp: 1})
	}
	sort.Slice(all, func(i, j int) bool { return all[i].v < all[j].v })

	ranks := make([]float64, len(all))
	hasTies := false
	for i := 0; i < len(all); {
		j := i + 1
		for j < len(all) && all[j].v == all[i].v {
			j++
		}
		if j-i > 1 {
			hasTies = true
		}
		avgR := 0.5 * float64(i+1+j)
		for k := i; k < j; k++ {
			ranks[k] = avgR
		}
		i = j
	}
	var r1 float64
	for i, it := range all {
		if it.grp == 0 {
			r1 += ranks[i]
		}
	}
	u1 := r1 - float64(n1*(n1+1))/2.0
	u2 := float64(n1*n2) - u1
	u = math.Min(u1, u2)

	if !hasTies && n1 <= 15 && n2 <= 15 {
		maxU := int(math.Floor(u + 1e-9))
		// dp[a][b][inv] = ways to interleave a zeros and b ones with inv inversions.
		dp := make([][][]float64, n1+1)
		for a := 0; a <= n1; a++ {
			dp[a] = make([][]float64, n2+1)
			for b := 0; b <= n2; b++ {
				dp[a][b] = make([]float64, maxU+1)
			}
		}
		for a := 0; a <= n1; a++ {
			dp[a][0][0] = 1
		}
		for b := 0; b <= n2; b++ {
			dp[0][b][0] = 1
		}
		for a := 1; a <= n1; a++ {
			for b := 1; b <= n2; b++ {
				for inv := 0; inv <= maxU; inv++ {
					w := dp[a-1][b][inv]
					if inv >= a {
						w += dp[a][b-1][inv-a]
					}
					dp[a][b][inv] = w
				}
			}
		}
		var tail float64
		for k := 0; k <= maxU; k++ {
			tail += dp[n1][n2][k]
		}
		total := binomFloat(n1+n2, n1)
		p = math.Min(1.0, 2.0*tail/total)
		return u, p, nil
	}

	mu := float64(n1*n2) / 2.0
	sigma := math.Sqrt(float64(n1*n2*(n1+n2+1)) / 12.0)
	z := math.Abs(u-mu) / math.Max(sigma, 1e-12)
	p = math.Erfc(z / math.Sqrt2)
	return u, p, nil
}

func binomFloat(n, k int) float64 {
	if k < 0 || k > n {
		return 0
	}
	if k > n-k {
		k = n - k
	}
	res := 1.0
	for i := 1; i <= k; i++ {
		res = res * float64(n-k+i) / float64(i)
	}
	return res
}

// ABBAGateConfig defines the PROTOCOL.md §3.3 statistical qualification thresholds.
type ABBAGateConfig struct {
	ArmA             string  // baseline arm name (e.g. "A_py")
	ArmB             string  // candidate arm name (e.g. "B_go")
	MinSamplesPerArm int     // default 10 (5 ABBA blocks)
	MaxCVPct         float64 // default 10.0
	MaxPValue        float64 // default 0.05
	MinEffectPct     float64 // default 2.0 (isolated kernel tweak) or 5.0 (headline)
}

// DefaultABBAGateConfig returns the PROTOCOL.md §3.3 defaults for comparing
// Arm A ("A_py") against Arm B ("B_go").
func DefaultABBAGateConfig() ABBAGateConfig {
	return ABBAGateConfig{
		ArmA:             "A_py",
		ArmB:             "B_go",
		MinSamplesPerArm: 10,
		MaxCVPct:         10.0,
		MaxPValue:        0.05,
		MinEffectPct:     2.0,
	}
}

// ABBAReport is the evaluated summary and verdict for an ABBA session.
type ABBAReport struct {
	ArmAStepMS       SummaryStats `json:"arm_a_step_ms"`
	ArmBStepMS       SummaryStats `json:"arm_b_step_ms"`
	ArmATokS         SummaryStats `json:"arm_a_tok_s"`
	ArmBTokS         SummaryStats `json:"arm_b_tok_s"`
	MedianDeltaMS    float64      `json:"median_delta_ms"`
	MedianSpeedupPct float64      `json:"median_speedup_pct"`
	MedianSpeedupX   float64      `json:"median_speedup_x"`
	MannWhitneyU     float64      `json:"mann_whitney_u"`
	MannWhitneyP     float64      `json:"mann_whitney_p"`
	ArmA3SplitMeds   []float64    `json:"arm_a_3split_medians_ms"`
	ArmADriftMS      float64      `json:"arm_a_drift_band_ms"`
	ArmADriftPct     float64      `json:"arm_a_drift_band_pct"`
	Verdict          Verdict      `json:"verdict"`
	Reasons          []string     `json:"reasons,omitempty"`
}

// EvaluateABBA computes all PROTOCOL.md §3.2/§3.3 statistics and assigns a
// qualification verdict (RETAINED, WITHHELD, or REJECTED).
func EvaluateABBA(samples []ABBASample, cfg ABBAGateConfig) (*ABBAReport, error) {
	if cfg.ArmA == "" {
		cfg.ArmA = "A_py"
	}
	if cfg.ArmB == "" {
		cfg.ArmB = "B_go"
	}
	if cfg.MaxCVPct <= 0 {
		cfg.MaxCVPct = 10.0
	}
	if cfg.MaxPValue <= 0 {
		cfg.MaxPValue = 0.05
	}
	var aMS, bMS, aTok, bTok []float64
	for _, s := range samples {
		switch s.Arm {
		case cfg.ArmA:
			aMS = append(aMS, s.StepMS)
			aTok = append(aTok, s.TokS)
		case cfg.ArmB:
			bMS = append(bMS, s.StepMS)
			bTok = append(bTok, s.TokS)
		}
	}
	aSum, err := Summarize(aMS)
	if err != nil {
		return nil, fmt.Errorf("harness: arm %q: %w", cfg.ArmA, err)
	}
	bSum, err := Summarize(bMS)
	if err != nil {
		return nil, fmt.Errorf("harness: arm %q: %w", cfg.ArmB, err)
	}
	aTokSum, _ := Summarize(aTok)
	bTokSum, _ := Summarize(bTok)

	u, p, err := MannWhitneyU(aMS, bMS)
	if err != nil {
		return nil, err
	}
	deltaMS := aSum.Median - bSum.Median
	speedupPct := deltaMS / aSum.Median * 100.0
	speedupX := aSum.Median / bSum.Median

	splitMeds, driftMS, err := DriftBand3Split(aMS)
	if err != nil {
		return nil, err
	}
	driftPct := driftMS / aSum.Median * 100.0

	rep := &ABBAReport{
		ArmAStepMS:       aSum,
		ArmBStepMS:       bSum,
		ArmATokS:         aTokSum,
		ArmBTokS:         bTokSum,
		MedianDeltaMS:    round3(deltaMS),
		MedianSpeedupPct: round3(speedupPct),
		MedianSpeedupX:   math.Round(speedupX*10000) / 10000,
		MannWhitneyU:     u,
		MannWhitneyP:     p,
		ArmA3SplitMeds:   splitMeds,
		ArmADriftMS:      driftMS,
		ArmADriftPct:     round3(driftPct),
		Verdict:          VerdictRetained,
	}

	// Check qualification gates (PROTOCOL.md §3.3).
	withhold := false
	reject := false
	if cfg.MinSamplesPerArm > 0 && (aSum.N < cfg.MinSamplesPerArm || bSum.N < cfg.MinSamplesPerArm) {
		withhold = true
		rep.Reasons = append(rep.Reasons, fmt.Sprintf("insufficient samples (%d, %d < %d)", aSum.N, bSum.N, cfg.MinSamplesPerArm))
	}
	if aSum.CVPct > cfg.MaxCVPct || bSum.CVPct > cfg.MaxCVPct {
		withhold = true
		rep.Reasons = append(rep.Reasons, fmt.Sprintf("CV exceeds %.1f%% (A=%.2f%%, B=%.2f%%)", cfg.MaxCVPct, aSum.CVPct, bSum.CVPct))
	}
	if deltaMS <= 0 {
		reject = true
		rep.Reasons = append(rep.Reasons, fmt.Sprintf("no speedup (delta=%.3f ms)", deltaMS))
	} else {
		if speedupPct <= driftPct {
			withhold = true
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("effect %.3f%% <= Arm A 3-split drift %.3f%%", speedupPct, driftPct))
		}
		maxCV := math.Max(aSum.CVPct, bSum.CVPct)
		if speedupPct < 2.0*maxCV {
			withhold = true
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("effect %.3f%% < 2*CV (%.3f%%)", speedupPct, 2.0*maxCV))
		}
		if p >= cfg.MaxPValue {
			reject = true
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("Mann-Whitney p=%.4g >= %.3g", p, cfg.MaxPValue))
		}
		if cfg.MinEffectPct > 0 && speedupPct < cfg.MinEffectPct {
			reject = true
			rep.Reasons = append(rep.Reasons, fmt.Sprintf("effect %.3f%% < min %.1f%%", speedupPct, cfg.MinEffectPct))
		}
	}
	if reject {
		rep.Verdict = VerdictRejected
	} else if withhold {
		rep.Verdict = VerdictWithheld
	}
	return rep, nil
}
