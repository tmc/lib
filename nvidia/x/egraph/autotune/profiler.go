package autotune

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"sync"
	"unicode/utf8"
)

// StallProfile models aggregated CUPTI PC-sampling warp-stall reasons
// (cuptisample) collected over a kernel execution window.
type StallProfile struct {
	TotalSamples          uint64 `json:"total_samples"`
	StallMIOThrottle      uint64 `json:"stall_mio_throttle"`
	StallMathPipeThrottle uint64 `json:"stall_math_pipe_throttle"`
	StallLongScoreboard   uint64 `json:"stall_long_scoreboard"`
	StallShortScoreboard  uint64 `json:"stall_short_scoreboard"`
	StallBarrier          uint64 `json:"stall_barrier"`
	StallNotSelected      uint64 `json:"stall_not_selected"`
}

func (s StallProfile) effectiveTotal() uint64 {
	sum := s.StallMIOThrottle +
		s.StallMathPipeThrottle +
		s.StallLongScoreboard +
		s.StallShortScoreboard +
		s.StallBarrier +
		s.StallNotSelected
	if s.TotalSamples >= sum && s.TotalSamples > 0 {
		return s.TotalSamples
	}
	return sum
}

// RangeMetrics models CUPTI range profiler telemetry (cuptirange) and PTXAS/SASS
// resource allocation counters for a kernel launch.
type RangeMetrics struct {
	DurationNS           uint64  `json:"duration_ns"` // 0 means unavailable, not a measured zero
	AchievedTFLOPS       float64 `json:"achieved_tflops"`
	AchievedHBMBWGBps    float64 `json:"achieved_hbm_bw_gbps"`
	AchievedNVLinkBWGBps float64 `json:"achieved_nvlink_bw_gbps"`
	RegisterCount        int     `json:"register_count"`
	LocalSpillLoadBytes  int64   `json:"local_spill_load_bytes"`
	LocalSpillStoreBytes int64   `json:"local_spill_store_bytes"`
}

// BottleneckKind classifies the primary execution bottleneck diagnosed from
// warp-stall PC sampling and range counters.
type BottleneckKind string

const (
	BottleneckRegisterSpill   BottleneckKind = "register_spill"
	BottleneckMemoryLatency   BottleneckKind = "memory_latency"
	BottleneckMIOSMEMConflict BottleneckKind = "mio_smem_conflict"
	BottleneckBarrierSkew     BottleneckKind = "barrier_skew"
	BottleneckMathPipeBound   BottleneckKind = "math_pipe_bound"
	BottleneckBalanced        BottleneckKind = "balanced"
)

// Recommendation describes the e-graph schedule and warp-specialized register
// budget adjustments recommended by [DiagnoseBottleneck].
type Recommendation struct {
	Bottleneck                     BottleneckKind `json:"bottleneck"`
	SuggestedStages                int            `json:"suggested_stages"`
	SuggestedCTAGroup              int            `json:"suggested_cta_group"`
	EnableEarlyReleaseSyncRestrict bool           `json:"enable_early_release_sync_restrict"`
	EnableSparse2to4               bool           `json:"enable_sparse_2to4"`
	PreferSub4BitLUT               bool           `json:"prefer_sub_4bit_lut"`
	ProducerMaxRegs                int            `json:"producer_max_regs"`
	ConsumerMaxRegs                int            `json:"consumer_max_regs"`
	Rationale                      string         `json:"rationale"`
}

// DiagnoseBottleneck classifies the dominant runtime bottleneck for a kernel
// running on twin given PC-sampling stalls and range metrics, returning a
// concrete schedule [Recommendation]. It cannot establish weight sparsity and
// never enables 2:4 sparsity; callers must separately establish eligibility.
func DiagnoseBottleneck(twin HardwareTwin, stalls StallProfile, metrics RangeMetrics) Recommendation {
	if metrics.LocalSpillLoadBytes > 0 || metrics.LocalSpillStoreBytes > 0 || metrics.RegisterCount > 255 {
		return Recommendation{
			Bottleneck:        BottleneckRegisterSpill,
			SuggestedStages:   2,
			SuggestedCTAGroup: 1,
			ProducerMaxRegs:   40,
			ConsumerMaxRegs:   168,
			Rationale: fmt.Sprintf(
				"local memory register spill detected (load=%dB, store=%dB, regs=%d); rebalance setmaxnreg to producer=40 consumer=168",
				metrics.LocalSpillLoadBytes, metrics.LocalSpillStoreBytes, metrics.RegisterCount,
			),
		}
	}

	total := stalls.effectiveTotal()
	if total == 0 {
		return Recommendation{
			Bottleneck:        BottleneckBalanced,
			SuggestedStages:   2,
			SuggestedCTAGroup: 1,
			ProducerMaxRegs:   48,
			ConsumerMaxRegs:   192,
			Rationale:         "no warp stall samples recorded; keep balanced baseline schedule",
		}
	}

	invTotal := 1.0 / float64(total)
	longSBRatio := float64(stalls.StallLongScoreboard) * invTotal
	mathRatio := float64(stalls.StallMathPipeThrottle) * invTotal
	mioRatio := float64(stalls.StallMIOThrottle+stalls.StallShortScoreboard) * invTotal
	barrierRatio := float64(stalls.StallBarrier) * invTotal

	// Find dominant stall category above the 35% significance threshold.
	if longSBRatio > 0.35 && longSBRatio >= mathRatio && longSBRatio >= mioRatio && longSBRatio >= barrierRatio {
		earlyRelease := twin.SupportsSyncRestrictReadA || twin.Target == "sm_107a" || twin.Target == "sm_107f"
		return Recommendation{
			Bottleneck:                     BottleneckMemoryLatency,
			SuggestedStages:                4,
			SuggestedCTAGroup:              1,
			EnableEarlyReleaseSyncRestrict: earlyRelease,
			PreferSub4BitLUT:               true,
			ProducerMaxRegs:                56,
			ConsumerMaxRegs:                184,
			Rationale: fmt.Sprintf(
				"long scoreboard stalls dominate (%.1f%%); deepen TMA pipeline to 4 stages, prefer sub-4-bit LUT weights, early-release sync_restrict=%v",
				longSBRatio*100.0, earlyRelease,
			),
		}
	}

	if mathRatio > 0.35 && mathRatio >= mioRatio && mathRatio >= barrierRatio {
		ctaGroup := 1
		if twin.TMEMColumns >= 512 {
			ctaGroup = 2
		}
		return Recommendation{
			Bottleneck:        BottleneckMathPipeBound,
			SuggestedStages:   3,
			SuggestedCTAGroup: ctaGroup,
			ProducerMaxRegs:   48,
			ConsumerMaxRegs:   208,
			Rationale: fmt.Sprintf(
				"math pipe throttle dominates (%.1f%%); consider cta_group::%d; 2:4 sparsity requires separate weight eligibility",
				mathRatio*100.0, ctaGroup,
			),
		}
	}

	if mioRatio > 0.35 && mioRatio >= barrierRatio {
		return Recommendation{
			Bottleneck:        BottleneckMIOSMEMConflict,
			SuggestedStages:   2,
			SuggestedCTAGroup: 1,
			ProducerMaxRegs:   56,
			ConsumerMaxRegs:   176,
			Rationale: fmt.Sprintf(
				"MIO / short scoreboard stalls dominate (%.1f%%); pad/swizzle shared memory and stage TMEM loads",
				mioRatio*100.0,
			),
		}
	}

	if barrierRatio > 0.35 {
		return Recommendation{
			Bottleneck:        BottleneckBarrierSkew,
			SuggestedStages:   3,
			SuggestedCTAGroup: 1,
			ProducerMaxRegs:   48,
			ConsumerMaxRegs:   168,
			Rationale: fmt.Sprintf(
				"barrier stalls dominate (%.1f%%); decouple producer/consumer mbarrier phases and balance cluster arrival",
				barrierRatio*100.0,
			),
		}
	}

	return Recommendation{
		Bottleneck:        BottleneckBalanced,
		SuggestedStages:   3,
		SuggestedCTAGroup: 1,
		ProducerMaxRegs:   48,
		ConsumerMaxRegs:   192,
		Rationale:         "warp stalls balanced across pipes; no single stall exceeds 35% threshold",
	}
}

// ScheduleCandidate describes a candidate e-graph kernel schedule evaluated by
// [OnlineCostModel]. Every field except AnalyticalCostUS participates in the
// schedule binding. An analytical estimate update is not a new schedule.
type ScheduleCandidate struct {
	Name             string  `json:"name"`
	Target           string  `json:"target"`
	TileM            int     `json:"tile_m"`
	TileN            int     `json:"tile_n"`
	TileK            int     `json:"tile_k"`
	Stages           int     `json:"stages"`
	CTAGroup         int     `json:"cta_group"`
	UseLUTB          bool    `json:"use_lut_b"`
	UseSparse2to4    bool    `json:"use_sparse_2to4"`
	UseEarlyRelease  bool    `json:"use_early_release"`
	AnalyticalCostUS float64 `json:"analytical_cost_us"`           // finite nonnegative estimate; 0 means unavailable
	ProducerMaxRegs  int     `json:"producer_max_regs,omitempty"`  // setmaxnreg.dec target; 0 leaves the allocation
	ConsumerMaxRegs  int     `json:"consumer_max_regs,omitempty"`  // setmaxnreg.inc target; 0 leaves the allocation
	Swizzle128B      bool    `json:"swizzle_128b,omitempty"`       // 128-byte TMA shared memory swizzle
	DoubleBufferTMEM bool    `json:"double_buffer_tmem,omitempty"` // accumulators in TMEM columns [0,256) and [256,512)
}

type candidateRecord struct {
	Candidate           ScheduleCandidate `json:"candidate"`
	ScheduleBinding     string            `json:"schedule_binding"`
	Observations        int               `json:"observations"`
	LatencyObservations int               `json:"latency_observations"`
	EMALatencyUS        float64           `json:"ema_latency_us"`
	LastStalls          StallProfile      `json:"last_stalls"`
	LastMetrics         RangeMetrics      `json:"last_metrics"`
	EMALongSBRate       float64           `json:"ema_long_sb_rate"`
	EMAMathRate         float64           `json:"ema_math_rate"`
	EMAMIORate          float64           `json:"ema_mio_rate"`
	EMABarrierRate      float64           `json:"ema_barrier_rate"`
}

type shapeHistory struct {
	Candidates      map[string]*candidateRecord `json:"candidates"`
	WorstStalls     StallProfile                `json:"worst_stalls"`
	WorstMetrics    RangeMetrics                `json:"worst_metrics"`
	HasObservations bool                        `json:"has_observations"`
}

// OnlineCostModel maintains per-shape online CUPTI telemetry observations.
// Candidates with timing history are scored by their measured latency EMA.
// Analytical estimates and stall-driven adjustments guide unmeasured candidates.
type OnlineCostModel struct {
	mu     sync.RWMutex
	alpha  float64
	shapes map[string]*shapeHistory
}

// ProfileCache is an alias for [OnlineCostModel] used for JSON-serializable
// profile persistence across autotuning sessions.
type ProfileCache = OnlineCostModel

// NewOnlineCostModel returns an initialized [OnlineCostModel] with default EMA
// smoothing factor (0.5).
func NewOnlineCostModel() *OnlineCostModel {
	return &OnlineCostModel{
		alpha:  0.5,
		shapes: make(map[string]*shapeHistory),
	}
}

// NewProfileCache returns an initialized [ProfileCache].
func NewProfileCache() *ProfileCache {
	return NewOnlineCostModel()
}

func (m *OnlineCostModel) ensureInitLocked() {
	if m.alpha <= 0 || m.alpha > 1 {
		m.alpha = 0.5
	}
	if m.shapes == nil {
		m.shapes = make(map[string]*shapeHistory)
	}
}

// RecordObservation records a runtime CUPTI stall profile and range metrics
// observation for cand executing problem shape shapeKey. DurationNS == 0 records
// telemetry only: it never initializes or updates measured latency. Analytical
// cost must be finite and nonnegative; zero means no estimate. Within a shape,
// reusing a name with a different schedule descriptor returns an error: use a
// distinct name instead. Estimate-only updates are allowed. Invalid input or
// conflicting reuse returns an error without changing the model. The binding
// does not authenticate source, device, workload or observation provenance.
func (m *OnlineCostModel) RecordObservation(shapeKey string, cand ScheduleCandidate, stalls StallProfile, metrics RangeMetrics) error {
	if err := validateAnalyticalCost(cand.AnalyticalCostUS); err != nil {
		return fmt.Errorf("record observation: %w", err)
	}
	if err := validateRangeMetrics(metrics); err != nil {
		return fmt.Errorf("record observation: %w", err)
	}
	if err := validateStallCounts(stalls); err != nil {
		return fmt.Errorf("record observation: %w", err)
	}
	binding, err := scheduleBinding(shapeKey, cand)
	if err != nil {
		return fmt.Errorf("record observation: %w", err)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	sh := m.shapes[shapeKey]
	if sh != nil {
		if rec, exists := sh.Candidates[cand.Name]; exists {
			if rec == nil || rec.ScheduleBinding != binding || scheduleDescriptor(rec.Candidate) != scheduleDescriptor(cand) {
				return fmt.Errorf("record observation: schedule name %q conflicts with recorded descriptor", cand.Name)
			}
			if rec.Observations == int(^uint(0)>>1) {
				return fmt.Errorf("record observation: observation count overflows")
			}
		}
	}
	m.ensureInitLocked()
	sh, ok := m.shapes[shapeKey]
	if !ok {
		sh = &shapeHistory{
			Candidates: make(map[string]*candidateRecord),
		}
		m.shapes[shapeKey] = sh
	}

	total := stalls.effectiveTotal()
	var longSB, mathRate, mioRate, barRate float64
	if total > 0 {
		inv := 1.0 / float64(total)
		longSB = float64(stalls.StallLongScoreboard) * inv
		mathRate = float64(stalls.StallMathPipeThrottle) * inv
		mioRate = float64(stalls.StallMIOThrottle+stalls.StallShortScoreboard) * inv
		barRate = float64(stalls.StallBarrier) * inv
	}

	rec, exists := sh.Candidates[cand.Name]
	if !exists {
		rec = &candidateRecord{
			Candidate:       cand,
			ScheduleBinding: binding,
			Observations:    1,
			LastStalls:      stalls,
			LastMetrics:     metrics,
			EMALongSBRate:   longSB,
			EMAMathRate:     mathRate,
			EMAMIORate:      mioRate,
			EMABarrierRate:  barRate,
		}
		sh.Candidates[cand.Name] = rec
	} else {
		a := m.alpha
		rec.Candidate = cand
		rec.Observations++
		rec.LastStalls = stalls
		rec.LastMetrics = metrics
		rec.EMALongSBRate = a*longSB + (1.0-a)*rec.EMALongSBRate
		rec.EMAMathRate = a*mathRate + (1.0-a)*rec.EMAMathRate
		rec.EMAMIORate = a*mioRate + (1.0-a)*rec.EMAMIORate
		rec.EMABarrierRate = a*barRate + (1.0-a)*rec.EMABarrierRate
	}

	if metrics.DurationNS > 0 {
		measuredUS := float64(metrics.DurationNS) / 1000
		if rec.LatencyObservations == 0 {
			rec.EMALatencyUS = measuredUS
		} else {
			rec.EMALatencyUS = m.alpha*measuredUS + (1-m.alpha)*rec.EMALatencyUS
		}
		rec.LatencyObservations++
	}

	if !sh.HasObservations || isMoreSevere(stalls, metrics, sh.WorstStalls, sh.WorstMetrics) {
		sh.WorstStalls = stalls
		sh.WorstMetrics = metrics
		sh.HasObservations = true
	}
	return nil
}

func isMoreSevere(stallsA StallProfile, metricsA RangeMetrics, stallsB StallProfile, metricsB RangeMetrics) bool {
	spillA := metricsA.LocalSpillLoadBytes + metricsA.LocalSpillStoreBytes
	spillB := metricsB.LocalSpillLoadBytes + metricsB.LocalSpillStoreBytes
	if spillA != spillB {
		return spillA > spillB
	}
	if (metricsA.RegisterCount > 255) != (metricsB.RegisterCount > 255) {
		return metricsA.RegisterCount > 255
	}
	return metricsA.DurationNS >= metricsB.DurationNS
}

// SelectBest evaluates candidates for shapeKey on twin using measured latency
// EMA when timing history exists, otherwise analytical estimates and stall-based
// adjustments. Telemetry still guides recommendations independently of timing.
// Invalid analytical costs are excluded. Zero means unavailable: a candidate then
// needs actual timing history. If no candidate has a finite positive score,
// SelectBest returns an error instead of selecting an arbitrary candidate. A
// reused name with a conflicting descriptor also returns an error; no earlier
// timing or candidate-specific telemetry is assigned to the changed schedule.
func (m *OnlineCostModel) SelectBest(shapeKey string, twin HardwareTwin, candidates []ScheduleCandidate) (ScheduleCandidate, Recommendation, error) {
	if len(candidates) == 0 {
		return ScheduleCandidate{}, Recommendation{}, fmt.Errorf("select best: empty schedule candidates")
	}

	m.mu.RLock()
	defer m.mu.RUnlock()

	var sh *shapeHistory
	if m.shapes != nil {
		sh = m.shapes[shapeKey]
	}

	// Validate identity before scoring, including duplicate names in this roster.
	// Invalid analytical costs remain excluded as before.
	seen := make(map[string]ScheduleCandidate)
	for _, cand := range candidates {
		if validateAnalyticalCost(cand.AnalyticalCostUS) != nil {
			continue
		}
		binding, err := scheduleBinding(shapeKey, cand)
		if err != nil {
			return ScheduleCandidate{}, Recommendation{}, fmt.Errorf("select best: %w", err)
		}
		if previous, ok := seen[cand.Name]; ok && previous != scheduleDescriptor(cand) {
			return ScheduleCandidate{}, Recommendation{}, fmt.Errorf("select best: conflicting descriptors for schedule name %q", cand.Name)
		}
		seen[cand.Name] = scheduleDescriptor(cand)
		if sh != nil {
			if rec, ok := sh.Candidates[cand.Name]; ok && (rec == nil || rec.ScheduleBinding != binding || scheduleDescriptor(rec.Candidate) != scheduleDescriptor(cand)) {
				return ScheduleCandidate{}, Recommendation{}, fmt.Errorf("select best: schedule name %q conflicts with recorded descriptor", cand.Name)
			}
		}
	}
	var rec Recommendation
	if sh != nil && sh.HasObservations {
		rec = DiagnoseBottleneck(twin, sh.WorstStalls, sh.WorstMetrics)
	} else {
		rec = DiagnoseBottleneck(twin, StallProfile{}, RangeMetrics{})
	}

	bestIdx := -1
	bestScore := math.Inf(1)

	for i, cand := range candidates {
		score := m.scoreCandidate(shapeKey, cand, twin, sh, rec)
		if score > 0 && !math.IsNaN(score) && score < bestScore {
			bestScore = score
			bestIdx = i
		}
	}

	if bestIdx < 0 {
		return ScheduleCandidate{}, rec, fmt.Errorf("select best: no candidate has a usable cost")
	}
	chosen := candidates[bestIdx]
	if sh != nil {
		if obs, ok := sh.Candidates[chosen.Name]; ok && obs.Observations > 0 {
			chosenDiag := DiagnoseBottleneck(twin, obs.LastStalls, obs.LastMetrics)
			if rec.Bottleneck == BottleneckBalanced && chosenDiag.Bottleneck != BottleneckBalanced {
				rec = chosenDiag
			}
		}
	}
	return chosen, rec, nil
}

func (m *OnlineCostModel) scoreCandidate(shapeKey string, cand ScheduleCandidate, twin HardwareTwin, sh *shapeHistory, shapeRec Recommendation) float64 {
	baseCost := cand.AnalyticalCostUS
	if validateAnalyticalCost(baseCost) != nil {
		return math.Inf(1)
	}
	var observed *candidateRecord
	if sh != nil {
		observed = sh.Candidates[cand.Name]
	}
	if observed != nil {
		binding, err := scheduleBinding(shapeKey, cand)
		if err != nil || observed.ScheduleBinding != binding || scheduleDescriptor(observed.Candidate) != scheduleDescriptor(cand) {
			return math.Inf(1)
		}
	}
	if observed != nil && observed.LatencyObservations > 0 {
		// Elapsed time already includes the effects of the observed stalls and
		// resource allocation. Repricing it with estimates or static penalties
		// can rank a measured slower candidate ahead of a faster one.
		return observed.EMALatencyUS
	}
	if baseCost <= 0 {
		return math.Inf(1)
	}

	var (
		spillPenalty       float64
		longSBAdjustment   float64
		mathPipeAdjustment float64
	)

	if sh != nil {
		if obs, ok := sh.Candidates[cand.Name]; ok && obs.Observations > 0 {
			spillBytes := obs.LastMetrics.LocalSpillLoadBytes + obs.LastMetrics.LocalSpillStoreBytes
			if spillBytes > 0 || obs.LastMetrics.RegisterCount > 255 {
				spillPenalty = 50.0 + float64(spillBytes)*0.05
			}

			if obs.EMALongSBRate > 0.35 {
				longSBAdjustment += baseCost * obs.EMALongSBRate
			}
			if obs.EMAMathRate > 0.35 {
				mathPipeAdjustment += baseCost * obs.EMAMathRate * 0.5
			}
		}
	}

	// Apply bottleneck-guided feature adjustments so schedules addressing the
	// diagnosed bottleneck are promoted when baseline candidates stall.
	switch shapeRec.Bottleneck {
	case BottleneckMemoryLatency:
		if cand.Stages >= shapeRec.SuggestedStages {
			longSBAdjustment -= baseCost * 0.18
		}
		if cand.UseEarlyRelease && (twin.SupportsSyncRestrictReadA || twin.Target == "sm_107a" || twin.Target == "sm_107f") {
			longSBAdjustment -= baseCost * 0.15
		}
		if cand.UseLUTB && twin.SupportsLUTDecompressB {
			longSBAdjustment -= baseCost * 0.15
		} else if cand.UseLUTB {
			longSBAdjustment -= baseCost * 0.08
		}
	case BottleneckMathPipeBound:
		if cand.UseSparse2to4 {
			mathPipeAdjustment -= baseCost * 0.25
		}
		if cand.CTAGroup >= shapeRec.SuggestedCTAGroup && shapeRec.SuggestedCTAGroup > 1 {
			mathPipeAdjustment -= baseCost * 0.15
		}
	case BottleneckRegisterSpill:
		if cand.Stages <= shapeRec.SuggestedStages && cand.Stages > 0 {
			spillPenalty -= baseCost * 0.10
		}
	}

	return baseCost + spillPenalty + longSBAdjustment + mathPipeAdjustment
}

type serializedCostModel struct {
	Alpha  float64                  `json:"alpha"`
	Shapes map[string]*shapeHistory `json:"shapes"`
}

// MarshalJSON serializes the online cost model's accumulated profile telemetry
// to JSON.
func (m *OnlineCostModel) MarshalJSON() ([]byte, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	alpha := m.alpha
	if alpha <= 0 || alpha > 1 {
		alpha = 0.5
	}
	payload := serializedCostModel{
		Alpha:  alpha,
		Shapes: m.shapes,
	}
	if payload.Shapes == nil {
		payload.Shapes = make(map[string]*shapeHistory)
	}
	return json.Marshal(payload)
}

// UnmarshalJSON restores profile telemetry atomically after validation. Legacy
// records without a current schedule_binding are rejected, including telemetry-
// only records: an old name may have described multiple schedules. Never create a
// binding by hashing only an old record's final Candidate. Keep the original cache
// bytes and collect fresh observations into a new model instead. A binding joins
// shape/name/descriptor data; it does not authenticate source, hardware, workload
// or measurement provenance. Records with a binding but no latency_observations
// retain counters and discard their EMA as before.
func (m *OnlineCostModel) UnmarshalJSON(data []byte) error {
	if !utf8.Valid(data) {
		return fmt.Errorf("unmarshal online cost model: UTF-8 JSON required")
	}
	var payload serializedCostModel
	if err := json.Unmarshal(data, &payload); err != nil {
		return fmt.Errorf("unmarshal online cost model: %w", err)
	}
	if payload.Alpha == 0 {
		payload.Alpha = 0.5
	}
	if !finite(payload.Alpha) || payload.Alpha <= 0 || payload.Alpha > 1 {
		return fmt.Errorf("unmarshal online cost model: invalid alpha")
	}
	if payload.Shapes == nil {
		payload.Shapes = make(map[string]*shapeHistory)
	}
	for name, sh := range payload.Shapes {
		if sh == nil {
			return fmt.Errorf("unmarshal online cost model: nil shape %q", name)
		}
		if err := validateStallCounts(sh.WorstStalls); err != nil {
			return fmt.Errorf("unmarshal online cost model: shape %q: %w", name, err)
		}
		if err := validateRangeMetrics(sh.WorstMetrics); err != nil {
			return fmt.Errorf("unmarshal online cost model: shape %q: %w", name, err)
		}
		if sh.HasObservations != (len(sh.Candidates) > 0) {
			return fmt.Errorf("unmarshal online cost model: inconsistent observations in shape %q", name)
		}
		if sh.Candidates == nil {
			sh.Candidates = make(map[string]*candidateRecord)
		}
		for key, rec := range sh.Candidates {
			if rec == nil || rec.Candidate.Name != key || rec.Observations <= 0 || rec.LatencyObservations < 0 || rec.LatencyObservations > rec.Observations {
				return fmt.Errorf("unmarshal online cost model: invalid candidate record %q", key)
			}
			if rec.ScheduleBinding == "" {
				return fmt.Errorf("unmarshal online cost model: missing schedule binding for %q; collect fresh observations", key)
			}
			binding, err := scheduleBinding(name, rec.Candidate)
			if err != nil || rec.ScheduleBinding != binding {
				return fmt.Errorf("unmarshal online cost model: schedule binding differs for %q", key)
			}
			// A missing last timing is itself a telemetry-only observation. Even
			// when earlier timings exist, not every observation can then be timed.
			if rec.LastMetrics.DurationNS == 0 && rec.LatencyObservations == rec.Observations {
				return fmt.Errorf("unmarshal online cost model: timing count contradicts last observation for %q", key)
			}
			if err := validateAnalyticalCost(rec.Candidate.AnalyticalCostUS); err != nil {
				return fmt.Errorf("unmarshal online cost model: candidate %q: %w", key, err)
			}
			if err := validateStallCounts(rec.LastStalls); err != nil {
				return fmt.Errorf("unmarshal online cost model: candidate %q: %w", key, err)
			}
			if err := validateRangeMetrics(rec.LastMetrics); err != nil {
				return fmt.Errorf("unmarshal online cost model: candidate %q: %w", key, err)
			}
			if !finite(rec.EMALatencyUS) || rec.LatencyObservations == 0 && rec.EMALatencyUS != 0 || rec.LatencyObservations > 0 && rec.EMALatencyUS <= 0 {
				return fmt.Errorf("unmarshal online cost model: invalid measured latency for %q", key)
			}
			for _, rate := range []float64{rec.EMALongSBRate, rec.EMAMathRate, rec.EMAMIORate, rec.EMABarrierRate} {
				if !finite(rate) || rate < 0 || rate > 1 {
					return fmt.Errorf("unmarshal online cost model: invalid stall rate for %q", key)
				}
			}
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.alpha, m.shapes = payload.Alpha, payload.Shapes
	return nil
}

// UnmarshalJSON distinguishes absent legacy timing counts from an explicit new
// count. Never infer measured history from observations or the last duration.
func (r *candidateRecord) UnmarshalJSON(data []byte) error {
	type plain candidateRecord
	var value plain
	wire := struct {
		*plain
		Timing json.RawMessage `json:"latency_observations"`
	}{plain: &value}
	if err := json.Unmarshal(data, &wire); err != nil {
		return err
	}
	if len(wire.Timing) == 0 {
		value.LatencyObservations, value.EMALatencyUS = 0, 0
	} else {
		if string(wire.Timing) == "null" {
			return fmt.Errorf("null latency observation count")
		}
		if err := json.Unmarshal(wire.Timing, &value.LatencyObservations); err != nil {
			return err
		}
	}
	*r = candidateRecord(value)
	return nil
}

func scheduleDescriptor(c ScheduleCandidate) ScheduleCandidate {
	c.AnalyticalCostUS = 0
	return c
}

func scheduleBinding(shapeKey string, c ScheduleCandidate) (string, error) {
	if !utf8.ValidString(shapeKey) || !utf8.ValidString(c.Name) || !utf8.ValidString(c.Target) {
		return "", fmt.Errorf("schedule binding: UTF-8 shape, name and target required")
	}
	data, err := json.Marshal(struct {
		Version  int               `json:"version"`
		Shape    string            `json:"shape"`
		Schedule ScheduleCandidate `json:"schedule"`
	}{1, shapeKey, scheduleDescriptor(c)})
	if err != nil {
		return "", fmt.Errorf("schedule binding: %w", err)
	}
	return fmt.Sprintf("%x", sha256.Sum256(data)), nil
}

func finite(value float64) bool { return !math.IsNaN(value) && !math.IsInf(value, 0) }

func validateAnalyticalCost(cost float64) error {
	if !finite(cost) || cost < 0 {
		return fmt.Errorf("analytical cost must be finite and nonnegative")
	}
	return nil
}

func validateRangeMetrics(metrics RangeMetrics) error {
	if metrics.RegisterCount < 0 || metrics.LocalSpillLoadBytes < 0 || metrics.LocalSpillStoreBytes < 0 || metrics.LocalSpillStoreBytes > math.MaxInt64-metrics.LocalSpillLoadBytes {
		return fmt.Errorf("invalid resource counters")
	}
	for _, rate := range []float64{metrics.AchievedTFLOPS, metrics.AchievedHBMBWGBps, metrics.AchievedNVLinkBWGBps} {
		if !finite(rate) || rate < 0 {
			return fmt.Errorf("invalid achieved rate")
		}
	}
	return nil
}

func validateStallCounts(stalls StallProfile) error {
	var sum uint64
	for _, n := range []uint64{stalls.StallMIOThrottle, stalls.StallMathPipeThrottle, stalls.StallLongScoreboard, stalls.StallShortScoreboard, stalls.StallBarrier, stalls.StallNotSelected} {
		if n > math.MaxUint64-sum {
			return fmt.Errorf("stall sample sum overflows")
		}
		sum += n
	}
	return nil
}
