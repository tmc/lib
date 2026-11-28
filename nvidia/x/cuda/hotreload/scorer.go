package hotreload

import (
	"fmt"
	"math"
	"slices"
	"sort"
)

// Outcome classifies the result of a scored candidate attempt.
const (
	OutcomeHelped   = "helped"
	OutcomeNoEffect = "no_effect"
	OutcomeHurt     = "hurt"
	OutcomeInvalid  = "invalid"
)

// Verdict gives the statistical decision of a paired ABBA comparison.
const (
	VerdictSignificantWin        = "significant_win"
	VerdictSignificantRegression = "significant_regression"
	VerdictWithinNoise           = "within_noise"
	VerdictInvalid               = "invalid"
)

// Sample is a single GPU timing measurement paired with NVML telemetry.
// Any sample with a non-zero ThrottleReasons bitmask is rejected by [ScoreABBA].
type Sample struct {
	DurationNS      int64   `json:"duration_ns"`
	ClockMHz        uint32  `json:"clock_mhz,omitempty"`
	PowerW          float64 `json:"power_w,omitempty"`
	ThrottleReasons uint64  `json:"throttle_reasons,omitempty"`
}

// Valid reports whether s has a positive duration and zero NVML throttle flags.
func (s Sample) Valid() bool {
	return s.DurationNS > 0 && s.ThrottleReasons == 0
}

// ABBABlock holds one paired A, B, B, A measurement block where A is the
// current best baseline and B is the candidate kernel.
type ABBABlock struct {
	A1 Sample `json:"a1"`
	B1 Sample `json:"b1"`
	B2 Sample `json:"b2"`
	A2 Sample `json:"a2"`
}

// BuildABBASchedule returns the execution order ("A", "B", "B", "A", ...) for
// blocks paired repeats.
func BuildABBASchedule(blocks int) []string {
	if blocks <= 0 {
		return nil
	}
	sched := make([]string, 0, blocks*4)
	for range blocks {
		sched = append(sched, "A", "B", "B", "A")
	}
	return sched
}

// ShapeMeasurement holds parity status and paired ABBA blocks for one shape.
type ShapeMeasurement struct {
	ShapeName    string      `json:"shape_name"`
	HeldOut      bool        `json:"held_out,omitempty"`
	ParityPassed bool        `json:"parity_passed"`
	MaxErr       float64     `json:"max_err,omitempty"`
	Blocks       []ABBABlock `json:"blocks"`
}

// ScorerConfig configures [ScoreABBA].
//
// The scorer MUST run outside the worker UID and never trust worker-reported
// timings; both ScorerUID and WorkerUID must be positive (> 0) and distinct,
// otherwise [ScoreABBA] rejects the measurement as invalid.
type ScorerConfig struct {
	// ScorerUID and WorkerUID document and enforce process isolation between
	// the trusted scorer and the untrusted worker running candidate code.
	ScorerUID int `json:"scorer_uid,omitempty"`
	WorkerUID int `json:"worker_uid,omitempty"`

	// MinValidBlocks is the minimum number of unthrottled ABBA blocks required
	// across the evaluated shapes. Zero defaults to 4.
	MinValidBlocks int `json:"min_valid_blocks,omitempty"`

	// NoiseFloorPct is the minimum absolute mean and median speedup percentage
	// required to declare a win or regression. Zero defaults to 1.0 (1%).
	NoiseFloorPct float64 `json:"noise_floor_pct,omitempty"`

	// MinZScore is the two-sided significance threshold on the paired t/z
	// statistic. Zero defaults to 2.0.
	MinZScore float64 `json:"min_z_score,omitempty"`

	// MaxThrottleRatio caps the fraction of blocks that may be rejected due to
	// NVML throttling before the run is declared invalid. Zero defaults to 0.5.
	MaxThrottleRatio float64 `json:"max_throttle_ratio,omitempty"`

	// Provenance digests stamped onto every ScoreResult.
	ScorerDigest string `json:"scorer_digest,omitempty"`
	ProbeDigest  string `json:"probe_digest,omitempty"`
}

// ScoreRequest is the input to [ScoreABBA].
type ScoreRequest struct {
	SlotName            string             `json:"slot_name"`
	BaselineDeviceArch  string             `json:"baseline_device_arch"`
	CandidateDeviceArch string             `json:"candidate_device_arch"`
	ReferenceDigest     string             `json:"reference_digest"`
	CandidateDigest     string             `json:"candidate_digest"`
	Train               []ShapeMeasurement `json:"train"`
	HeldOut             []ShapeMeasurement `json:"held_out,omitempty"`
}

// ScoreResult is the immutable, provenance-stamped output of [ScoreABBA].
type ScoreResult struct {
	Verdict          string  `json:"verdict"`
	Outcome          string  `json:"outcome"`
	ParityPassed     bool    `json:"parity_passed"`
	HeldOutPassed    bool    `json:"held_out_passed"`
	MeanSpeedupPct   float64 `json:"mean_speedup_pct"`
	MedianSpeedupPct float64 `json:"median_speedup_pct"`
	MeanDeltaNS      float64 `json:"mean_delta_ns"`
	MedianDeltaNS    float64 `json:"median_delta_ns"`
	StdErrNS         float64 `json:"std_err_ns"`
	TStat            float64 `json:"t_stat"`
	ValidBlocks      int     `json:"valid_blocks"`
	RejectedBlocks   int     `json:"rejected_blocks"`
	ThrottledSamples int     `json:"throttled_samples"`
	ScorerDigest     string  `json:"scorer_digest,omitempty"`
	ProbeDigest      string  `json:"probe_digest,omitempty"`
	ReferenceDigest  string  `json:"reference_digest,omitempty"`
	DeviceArch       string  `json:"device_arch,omitempty"`
	Reason           string  `json:"reason,omitempty"`
}

// ScoreABBA evaluates paired ABBA measurements against parity, NVML throttle
// filtering, device-arch matching, noise floor, and two-sided significance.
func ScoreABBA(cfg ScorerConfig, req ScoreRequest) ScoreResult {
	res := ScoreResult{
		Verdict:         VerdictInvalid,
		Outcome:         OutcomeInvalid,
		ScorerDigest:    cfg.ScorerDigest,
		ProbeDigest:     cfg.ProbeDigest,
		ReferenceDigest: req.ReferenceDigest,
		DeviceArch:      req.CandidateDeviceArch,
	}

	if cfg.ScorerUID <= 0 || cfg.WorkerUID <= 0 {
		res.Reason = "scorer and worker UIDs must be positive non-zero values"
		return res
	}
	if cfg.ScorerUID == cfg.WorkerUID {
		res.Reason = "scorer must run outside worker UID"
		return res
	}
	if req.BaselineDeviceArch == "" || req.CandidateDeviceArch == "" {
		res.Reason = "missing device architecture"
		return res
	}
	if req.BaselineDeviceArch != req.CandidateDeviceArch {
		res.Reason = fmt.Sprintf("cross-device comparison rejected: baseline %q != candidate %q", req.BaselineDeviceArch, req.CandidateDeviceArch)
		return res
	}
	if len(req.Train) == 0 {
		res.Reason = "no training shape measurements"
		return res
	}
	if len(req.HeldOut) == 0 {
		res.HeldOutPassed = false
		res.Reason = "missing held-out shapes"
		return res
	}

	// Hard parity gate across all train and held-out shapes.
	for _, m := range req.Train {
		if !m.ParityPassed {
			res.Reason = fmt.Sprintf("parity failed on train shape %q (max_err=%g)", m.ShapeName, m.MaxErr)
			return res
		}
	}
	for _, m := range req.HeldOut {
		if !m.ParityPassed {
			res.Reason = fmt.Sprintf("parity failed on held-out shape %q (max_err=%g)", m.ShapeName, m.MaxErr)
			return res
		}
	}
	res.ParityPassed = true

	minBlocks := cfg.MinValidBlocks
	if minBlocks <= 0 {
		minBlocks = 4
	}
	noiseFloor := cfg.NoiseFloorPct
	if noiseFloor <= 0 {
		noiseFloor = 1.0
	}
	minZ := cfg.MinZScore
	if minZ <= 0 {
		minZ = 2.0
	}
	maxThrottleRatio := cfg.MaxThrottleRatio
	if maxThrottleRatio <= 0 {
		maxThrottleRatio = 0.5
	}

	var allDeltas []float64
	var allSpeedups []float64
	var heldOutSpeedups []float64
	totalBlocks := 0

	collect := func(shapes []ShapeMeasurement, isHeldOut bool) {
		for _, m := range shapes {
			for _, blk := range m.Blocks {
				totalBlocks++
				samples := [4]Sample{blk.A1, blk.B1, blk.B2, blk.A2}
				throttled := 0
				badDur := false
				for _, s := range samples {
					if s.ThrottleReasons != 0 {
						throttled++
					}
					if s.DurationNS <= 0 {
						badDur = true
					}
				}
				res.ThrottledSamples += throttled
				if throttled > 0 || badDur {
					res.RejectedBlocks++
					continue
				}
				meanA := float64(blk.A1.DurationNS+blk.A2.DurationNS) / 2.0
				meanB := float64(blk.B1.DurationNS+blk.B2.DurationNS) / 2.0
				delta := meanB - meanA // negative means B is faster
				speedupPct := 100.0 * (meanA - meanB) / meanA
				allDeltas = append(allDeltas, delta)
				allSpeedups = append(allSpeedups, speedupPct)
				if isHeldOut || m.HeldOut {
					heldOutSpeedups = append(heldOutSpeedups, speedupPct)
				}
				res.ValidBlocks++
			}
		}
	}

	collect(req.Train, false)
	collect(req.HeldOut, true)

	if totalBlocks == 0 {
		res.Reason = "no ABBA measurement blocks"
		return res
	}
	if float64(res.RejectedBlocks)/float64(totalBlocks) > maxThrottleRatio {
		res.Reason = fmt.Sprintf("rejected %d/%d blocks (throttled samples=%d) exceeds max throttle ratio %.2f",
			res.RejectedBlocks, totalBlocks, res.ThrottledSamples, maxThrottleRatio)
		return res
	}
	if res.ValidBlocks < minBlocks {
		res.Reason = fmt.Sprintf("only %d valid ABBA blocks; need at least %d", res.ValidBlocks, minBlocks)
		return res
	}
	if len(heldOutSpeedups) == 0 {
		res.HeldOutPassed = false
		res.Reason = "missing held-out shapes"
		return res
	}

	res.MeanDeltaNS = meanFloat64(allDeltas)
	res.MedianDeltaNS = medianFloat64(allDeltas)
	res.MeanSpeedupPct = meanFloat64(allSpeedups)
	res.MedianSpeedupPct = medianFloat64(allSpeedups)
	res.StdErrNS = stdErrFloat64(allDeltas, res.MeanDeltaNS)
	stdErrSpeedup := stdErrFloat64(allSpeedups, res.MeanSpeedupPct)

	if stdErrSpeedup == 0 {
		switch {
		case res.MeanSpeedupPct > 0:
			res.TStat = 1e9
		case res.MeanSpeedupPct < 0:
			res.TStat = -1e9
		default:
			res.TStat = 0
		}
	} else {
		// Positive TStat indicates candidate B is faster than baseline A.
		res.TStat = res.MeanSpeedupPct / stdErrSpeedup
	}

	// Held-out shapes pass if parity passed, at least one valid held-out block
	// was scored, and held-out timing did not regress past the noise floor.
	res.HeldOutPassed = meanFloat64(heldOutSpeedups) >= -noiseFloor

	if math.Abs(res.MeanSpeedupPct) < noiseFloor || math.Abs(res.MedianSpeedupPct) < noiseFloor || math.Abs(res.TStat) < minZ {
		res.Verdict = VerdictWithinNoise
		res.Outcome = OutcomeNoEffect
		res.Reason = fmt.Sprintf("speedup mean=%.2f%% median=%.2f%% (t=%.2f) within noise floor %.2f%% / z=%.2f",
			res.MeanSpeedupPct, res.MedianSpeedupPct, res.TStat, noiseFloor, minZ)
		return res
	}

	// Require sign agreement across MeanSpeedupPct, MedianSpeedupPct,
	// MeanDeltaNS (negative delta = faster), and TStat before awarding a
	// significant win or regression.
	winAligned := res.MeanSpeedupPct > 0 && res.MedianSpeedupPct > 0 && res.MeanDeltaNS < 0 && res.TStat > 0
	regAligned := res.MeanSpeedupPct < 0 && res.MedianSpeedupPct < 0 && res.MeanDeltaNS > 0 && res.TStat < 0
	if !winAligned && !regAligned {
		res.Verdict = VerdictWithinNoise
		res.Outcome = OutcomeNoEffect
		res.Reason = fmt.Sprintf("mixed direction across metrics (mean_speedup=%.2f%%, median_speedup=%.2f%%, mean_delta_ns=%.1f, t=%.2f)",
			res.MeanSpeedupPct, res.MedianSpeedupPct, res.MeanDeltaNS, res.TStat)
		return res
	}

	if winAligned {
		if !res.HeldOutPassed {
			res.Verdict = VerdictWithinNoise
			res.Outcome = OutcomeNoEffect
			res.Reason = fmt.Sprintf("train speedup %.2f%% did not generalize to held-out shapes (mean %.2f%%)",
				res.MeanSpeedupPct, meanFloat64(heldOutSpeedups))
			return res
		}
		res.Verdict = VerdictSignificantWin
		res.Outcome = OutcomeHelped
		res.Reason = fmt.Sprintf("significant speedup %.2f%% (median %.2f%%, t=%.2f, n=%d)",
			res.MeanSpeedupPct, res.MedianSpeedupPct, res.TStat, res.ValidBlocks)
		return res
	}

	res.Verdict = VerdictSignificantRegression
	res.Outcome = OutcomeHurt
	res.Reason = fmt.Sprintf("significant regression %.2f%% (median %.2f%%, t=%.2f, n=%d)",
		res.MeanSpeedupPct, res.MedianSpeedupPct, res.TStat, res.ValidBlocks)
	return res
}

func meanFloat64(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	var sum float64
	for _, x := range xs {
		sum += x
	}
	return sum / float64(len(xs))
}

func medianFloat64(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	cp := slices.Clone(xs)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}

func stdErrFloat64(xs []float64, mean float64) float64 {
	n := len(xs)
	if n < 2 {
		return 0
	}
	var ss float64
	for _, x := range xs {
		d := x - mean
		ss += d * d
	}
	variance := ss / float64(n-1)
	return math.Sqrt(variance / float64(n))
}
