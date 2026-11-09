package pdsim

import (
	"fmt"
	"math"
	"sort"
	"time"
)

// OutputLengthPredictor estimates the number of output tokens a request will
// generate. Controllers use it to estimate future decode batch occupancy and
// sequence drain horizons.
type OutputLengthPredictor interface {
	Name() string
	PredictOutputTokens(req RequestSpec) int
}

// FixedMeanPredictor predicts a constant mean output length for every request.
type FixedMeanPredictor struct {
	Mean int
}

// NewFixedMeanPredictor returns a predictor that always returns meanTokens.
func NewFixedMeanPredictor(meanTokens int) *FixedMeanPredictor {
	if meanTokens <= 0 {
		meanTokens = 144
	}
	return &FixedMeanPredictor{Mean: meanTokens}
}

func (p *FixedMeanPredictor) Name() string {
	return fmt.Sprintf("mean(%d)", p.Mean)
}

func (p *FixedMeanPredictor) PredictOutputTokens(req RequestSpec) int {
	return p.Mean
}

// PromptRatioPredictor estimates output tokens as a clamped linear function of
// prompt tokens.
type PromptRatioPredictor struct {
	Ratio float64
	Min   int
	Max   int
}

// NewPromptRatioPredictor returns a heuristic predictor based on prompt length.
func NewPromptRatioPredictor(ratio float64, minTokens, maxTokens int) *PromptRatioPredictor {
	return &PromptRatioPredictor{Ratio: ratio, Min: minTokens, Max: maxTokens}
}

func (p *PromptRatioPredictor) Name() string {
	return fmt.Sprintf("ratio(%.2f)", p.Ratio)
}

func (p *PromptRatioPredictor) PredictOutputTokens(req RequestSpec) int {
	est := int(math.Round(float64(req.PromptTokens) * p.Ratio))
	if p.Min > 0 && est < p.Min {
		est = p.Min
	}
	if p.Max > 0 && est > p.Max {
		est = p.Max
	}
	if est <= 0 {
		est = 1
	}
	return est
}

// NoisyOraclePredictor perturbs the true output token count by deterministic
// relative uniform noise in [-RelNoise, +RelNoise].
type NoisyOraclePredictor struct {
	RelNoise float64
	Seed     uint64
}

// NewNoisyOraclePredictor returns a predictor with relative error bound relNoise.
func NewNoisyOraclePredictor(relNoise float64, seed uint64) *NoisyOraclePredictor {
	return &NoisyOraclePredictor{RelNoise: relNoise, Seed: seed}
}

func (p *NoisyOraclePredictor) Name() string {
	return fmt.Sprintf("noisy-oracle(%.0f%%)", p.RelNoise*100)
}

func (p *NoisyOraclePredictor) PredictOutputTokens(req RequestSpec) int {
	if p.RelNoise <= 0 {
		return req.OutputTokens
	}
	r := setRand(p.Seed, "pred", req.ID)
	u := (r.Float64()*2.0 - 1.0) * p.RelNoise
	est := int(math.Round(float64(req.OutputTokens) * (1.0 + u)))
	if est < 1 {
		est = 1
	}
	return est
}

// OraclePredictor returns the exact output token count of each request, serving
// as an upper bound on output-length prediction value.
type OraclePredictor struct{}

// NewOraclePredictor returns the exact oracle output-length predictor.
func NewOraclePredictor() *OraclePredictor {
	return &OraclePredictor{}
}

func (p *OraclePredictor) Name() string { return "oracle" }

func (p *OraclePredictor) PredictOutputTokens(req RequestSpec) int {
	if req.OutputTokens <= 0 {
		return 1
	}
	return req.OutputTokens
}

// ClusterState captures the instantaneous and windowed state passed to a Policy
// at each decision point.
type ClusterState struct {
	Now   time.Duration
	Level ActuatorLevel

	NumGPUs       int
	TotalSMs      int
	SMGranularity int
	MaxStepRows   int

	// Queue and active decode occupancy.
	QueuedPrompts             int
	QueuedPromptTokens        int
	QueuedPredOutputTokens    int
	ActiveDecodeSeqs          int
	ActiveDecodeRemainingPred int
	MeanActiveRemainingSteps  float64

	// Recent SLO miss fractions over the sliding observation window [0, 1].
	RecentTTFTMissFrac float64
	RecentITLMissFrac  float64
	RecentLastITLMS    float64
	ITLTargetMS        float64
	TTFTTargetMS       float64

	// Arrival rate measurements and lookahead forecasts (requests/s and prefill tokens/s).
	RecentArrivalRate           float64
	ForecastArrivalRate         float64
	ForecastPrefillTokensPerSec float64
	ForecastOutputTokensPerSec  float64

	// Current hardware allocation and last reconfiguration timestamp.
	CurrentAllocation Allocation
	LastReconfigTime  time.Duration
	MinReconfigWait   time.Duration
}

// Allocation specifies how resources are split between prefill and decode.
type Allocation struct {
	// LevelGPU fields:
	// UseGreenSplit is true when the GPU is partitioned into concurrent decode
	// and prefill green contexts, or false when all SMs run unified single-stream
	// steps.
	UseGreenSplit bool
	DecodeSMs     int
	PrefillSMs    int

	// MaxPrefillRowsPerStep optionally caps how many prompt rows a mixed single-stream
	// step admits alongside active decode sequences (0 means CostModel.MaxStepRows).
	MaxPrefillRowsPerStep int

	// ReorderQueueByPredLength enables shortest-predicted-job admission ordering
	// among waiting prompts when queue depth threatens TTFT SLOs.
	ReorderQueueByPredLength bool

	// LevelNode and LevelFleet fields:
	PrefillGPUs int
	DecodeGPUs  int
	MixedGPUs   int
}

// EqualConfig reports whether two allocations represent the same hardware split
// (requiring no reconfiguration stall).
func (a Allocation) EqualConfig(b Allocation, level ActuatorLevel) bool {
	if level == LevelGPU {
		if !a.UseGreenSplit && !b.UseGreenSplit {
			return true
		}
		return a.UseGreenSplit == b.UseGreenSplit && a.DecodeSMs == b.DecodeSMs
	}
	return a.PrefillGPUs == b.PrefillGPUs &&
		a.DecodeGPUs == b.DecodeGPUs &&
		a.MixedGPUs == b.MixedGPUs
}

// Policy decides the prefill/decode resource allocation at each step or
// control interval.
type Policy interface {
	Name() string
	Decide(state ClusterState) Allocation
}

// StaticPolicy maintains a fixed resource split throughout the simulation.
type StaticPolicy struct {
	label      string
	allocation Allocation
}

// NewStaticMixedPolicy returns the baseline policy that runs unified
// single-stream mixed steps on all GPUs (the current llama-infer architecture
// at commit 30701de16).
func NewStaticMixedPolicy() *StaticPolicy {
	return &StaticPolicy{
		label: "static-mixed",
		allocation: Allocation{
			UseGreenSplit: false,
		},
	}
}

// NewStaticGreenSplitPolicy returns a LevelGPU policy that statically reserves
// decodeSMs for the decode green context and the remaining SMs for prefill.
func NewStaticGreenSplitPolicy(decodeSMs int) *StaticPolicy {
	return &StaticPolicy{
		label: fmt.Sprintf("static-green(d=%d)", decodeSMs),
		allocation: Allocation{
			UseGreenSplit: true,
			DecodeSMs:     decodeSMs,
		},
	}
}

// NewStaticRoleSplitPolicy returns a LevelNode or LevelFleet policy with a
// fixed number of dedicated prefill, dedicated decode, and mixed GPUs.
func NewStaticRoleSplitPolicy(prefillGPUs, decodeGPUs, mixedGPUs int) *StaticPolicy {
	return &StaticPolicy{
		label: fmt.Sprintf("static-roles(%dP/%dD/%dM)", prefillGPUs, decodeGPUs, mixedGPUs),
		allocation: Allocation{
			PrefillGPUs: prefillGPUs,
			DecodeGPUs:  decodeGPUs,
			MixedGPUs:   mixedGPUs,
		},
	}
}

func (p *StaticPolicy) Name() string { return p.label }

func (p *StaticPolicy) Decide(state ClusterState) Allocation {
	a := p.allocation
	if state.Level == LevelGPU {
		if a.UseGreenSplit {
			d := alignSMCount(a.DecodeSMs, state.TotalSMs, state.SMGranularity)
			a.DecodeSMs = d
			a.PrefillSMs = state.TotalSMs - d
		} else {
			a.DecodeSMs = state.TotalSMs
			a.PrefillSMs = 0
		}
		return a
	}
	total := a.PrefillGPUs + a.DecodeGPUs + a.MixedGPUs
	if total != state.NumGPUs {
		a.PrefillGPUs = 0
		a.DecodeGPUs = 0
		a.MixedGPUs = state.NumGPUs
	}
	return a
}

// ReactivePolicy adjusts SM partitions or GPU roles reactively based on current
// prompt queue depth, active decode batch size, and recent TTFT/ITL SLO misses.
type ReactivePolicy struct {
	// QueueThreshold is the queued prompt count that triggers dedicated prefill
	// capacity or green-context isolation.
	QueueThreshold int
	// HighDecodeThreshold is the active decode batch size above which decode
	// ITL protection is prioritized once a backlog or ITL spike is observed.
	HighDecodeThreshold int
}

// NewReactivePolicy returns a reactive queue-and-SLO controller with standard
// thresholds.
func NewReactivePolicy() *ReactivePolicy {
	return &ReactivePolicy{
		QueueThreshold:      3,
		HighDecodeThreshold: 14,
	}
}

func (p *ReactivePolicy) Name() string { return "reactive" }

func (p *ReactivePolicy) Decide(state ClusterState) Allocation {
	canReconfig := state.Now == 0 || state.Now-state.LastReconfigTime >= state.MinReconfigWait
	cur := state.CurrentAllocation

	if state.Level == LevelGPU {
		// When either prefill queue or active decode is empty, use 100% of SMs
		// in unified mode so no SMs sit idle in an unused green context.
		if state.QueuedPrompts == 0 || state.ActiveDecodeSeqs == 0 {
			next := Allocation{
				UseGreenSplit: false,
				DecodeSMs:     state.TotalSMs,
			}
			if canReconfig || !cur.UseGreenSplit {
				return next
			}
			return cur
		}
		if !canReconfig {
			return cur
		}
		// Reactive controller only activates Green-Context SM split after observing
		// either a queue buildup (QueuedPrompts >= QueueThreshold), high decode batch,
		// or a recent ITL spike/miss.
		ttftDanger := state.QueuedPrompts >= 12 || state.RecentTTFTMissFrac > 0.05
		itlTriggered := state.ActiveDecodeSeqs >= p.HighDecodeThreshold ||
			state.RecentITLMissFrac > 0.01 ||
			(state.ITLTargetMS > 0 && state.RecentLastITLMS > 0.85*state.ITLTargetMS) ||
			(state.QueuedPrompts >= p.QueueThreshold && state.ActiveDecodeSeqs >= 8)

		if ttftDanger {
			return Allocation{
				UseGreenSplit:         false,
				DecodeSMs:             state.TotalSMs,
				MaxPrefillRowsPerStep: 416,
			}
		}
		if itlTriggered {
			decodeSMs := 16
			if state.ActiveDecodeSeqs >= 32 {
				decodeSMs = 24
			}
			d := alignSMCount(decodeSMs, state.TotalSMs, state.SMGranularity)
			return Allocation{
				UseGreenSplit: true,
				DecodeSMs:     d,
				PrefillSMs:    state.TotalSMs - d,
			}
		}
		return Allocation{
			UseGreenSplit:         false,
			DecodeSMs:             state.TotalSMs,
			MaxPrefillRowsPerStep: 384,
		}
	}

	// LevelNode and LevelFleet reactive role assignment.
	if state.NumGPUs <= 1 {
		return Allocation{MixedGPUs: 1}
	}
	if cur.PrefillGPUs+cur.DecodeGPUs+cur.MixedGPUs != state.NumGPUs {
		// Start in unified mixed mode when load has not yet built up.
		cur = Allocation{MixedGPUs: state.NumGPUs}
	}
	if !canReconfig {
		return cur
	}

	// Reactive controller waits until queue depth or active decode crosses
	// thresholds before splitting roles.
	if state.QueuedPrompts == 0 && state.ActiveDecodeSeqs <= 6 {
		return Allocation{MixedGPUs: state.NumGPUs}
	}

	if state.QueuedPrompts >= state.NumGPUs*4 || state.RecentTTFTMissFrac > 0.05 {
		if state.NumGPUs == 2 {
			return Allocation{PrefillGPUs: 1, DecodeGPUs: 0, MixedGPUs: 1}
		}
		pGPUs := max(1, (state.NumGPUs+1)/2)
		return Allocation{PrefillGPUs: pGPUs, DecodeGPUs: state.NumGPUs - pGPUs}
	}

	if state.QueuedPrompts >= p.QueueThreshold || (state.QueuedPrompts >= 1 && state.ActiveDecodeSeqs >= 10) || state.RecentITLMissFrac > 0 {
		if state.NumGPUs == 2 {
			return Allocation{PrefillGPUs: 1, DecodeGPUs: 1}
		}
		pGPUs := max(1, state.NumGPUs/2)
		return Allocation{PrefillGPUs: pGPUs, DecodeGPUs: state.NumGPUs - pGPUs}
	}

	return cur
}

// PredictivePolicy uses short-horizon arrival-rate forecasts and an
// OutputLengthPredictor to proactively allocate SMs/GPU roles before bursts
// and protect decode ITL and TTFT SLOs.
type PredictivePolicy struct {
	Predictor OutputLengthPredictor
}

// NewPredictivePolicy returns a predictive controller parameterized by pred.
// If pred is nil, NewOraclePredictor() is used.
func NewPredictivePolicy(pred OutputLengthPredictor) *PredictivePolicy {
	if pred == nil {
		pred = NewOraclePredictor()
	}
	return &PredictivePolicy{
		Predictor: pred,
	}
}

func (p *PredictivePolicy) Name() string {
	return fmt.Sprintf("predictive(%s)", p.Predictor.Name())
}

func (p *PredictivePolicy) Decide(state ClusterState) Allocation {
	canReconfig := state.Now == 0 || state.Now-state.LastReconfigTime >= state.MinReconfigWait
	cur := state.CurrentAllocation

	// Reorder waiting requests by predicted work when a deep backlog (>300 ms,
	// >=8 queued prompts) threatens TTFT SLOs.
	backlogMS := float64(state.QueuedPromptTokens) * 0.032
	reorderQueue := backlogMS > 300.0 && state.QueuedPrompts >= 8
	predMeanQueuedOut := 144.0
	if state.QueuedPrompts > 0 && state.QueuedPredOutputTokens > 0 {
		predMeanQueuedOut = float64(state.QueuedPredOutputTokens) / float64(state.QueuedPrompts)
	}

	if state.Level == LevelGPU {
		if state.QueuedPrompts == 0 || state.ActiveDecodeSeqs == 0 {
			return Allocation{
				UseGreenSplit:            false,
				DecodeSMs:                state.TotalSMs,
				ReorderQueueByPredLength: reorderQueue,
			}
		}
		if !canReconfig {
			cur.ReorderQueueByPredLength = reorderQueue
			return cur
		}

		// Under severe TTFT backlog (>550 ms estimated queue drain), use full SMs
		// with bounded prefill rows to clear the backlog before TTFT hits 1.0 s.
		if backlogMS > 550.0 || state.QueuedPrompts >= 14 || state.RecentTTFTMissFrac > 0.02 {
			rowCap := 384
			if predMeanQueuedOut < 120.0 {
				rowCap = 448
			}
			return Allocation{
				UseGreenSplit:            false,
				DecodeSMs:                state.TotalSMs,
				MaxPrefillRowsPerStep:    rowCap,
				ReorderQueueByPredLength: reorderQueue,
			}
		}

		// Proactive Green-Context SM split: if active decode sequences have > 3
		// predicted steps remaining and a mixed step would push decode ITL above
		// ~20 ms (D >= 10, or D >= 6 with heavy prompt tokens), isolate decode on
		// its own green context so decode never suffers a single-stream ITL spike.
		if state.MeanActiveRemainingSteps > 3.0 &&
			(state.ActiveDecodeSeqs >= 10 || (state.ActiveDecodeSeqs >= 6 && state.QueuedPromptTokens >= 320)) {
			decodeSMs := 16
			if state.ActiveDecodeSeqs >= 28 || (state.ActiveDecodeSeqs >= 16 && state.QueuedPrompts >= 3 && predMeanQueuedOut >= 165.0) {
				decodeSMs = 24
			}
			d := alignSMCount(decodeSMs, state.TotalSMs, state.SMGranularity)
			return Allocation{
				UseGreenSplit:            true,
				DecodeSMs:                d,
				PrefillSMs:               state.TotalSMs - d,
				ReorderQueueByPredLength: reorderQueue,
			}
		}

		return Allocation{
			UseGreenSplit:            false,
			DecodeSMs:                state.TotalSMs,
			MaxPrefillRowsPerStep:    384,
			ReorderQueueByPredLength: reorderQueue,
		}
	}

	// LevelNode and LevelFleet predictive controller.
	if state.NumGPUs <= 1 {
		return Allocation{MixedGPUs: 1, ReorderQueueByPredLength: reorderQueue}
	}
	if cur.PrefillGPUs+cur.DecodeGPUs+cur.MixedGPUs != state.NumGPUs {
		if state.QueuedPrompts >= 2 || state.ForecastArrivalRate >= 8.0 {
			cur = defaultMultiGPUAllocation(state.NumGPUs)
		} else {
			cur = Allocation{MixedGPUs: state.NumGPUs}
		}
	}
	if !canReconfig {
		cur.ReorderQueueByPredLength = reorderQueue
		return cur
	}

	// Return to zero-transfer mixed mode during quiet troughs when no burst is
	// forecast in the lookahead window and active decode batch is small.
	if state.QueuedPrompts == 0 && state.ActiveDecodeSeqs <= 4 && state.ForecastArrivalRate < 2.5 {
		return Allocation{MixedGPUs: state.NumGPUs, ReorderQueueByPredLength: reorderQueue}
	}

	if state.NumGPUs == 2 {
		if state.QueuedPrompts >= 12 || state.RecentTTFTMissFrac > 0.03 {
			return Allocation{PrefillGPUs: 1, DecodeGPUs: 0, MixedGPUs: 1, ReorderQueueByPredLength: reorderQueue}
		}
		if state.QueuedPrompts >= 2 || state.ForecastArrivalRate >= 6.0 || (state.QueuedPrompts >= 1 && state.ActiveDecodeSeqs >= 8) {
			return Allocation{PrefillGPUs: 1, DecodeGPUs: 1, ReorderQueueByPredLength: reorderQueue}
		}
		if state.QueuedPrompts <= 1 && state.ForecastArrivalRate < 2.5 && state.ActiveDecodeSeqs <= 7 {
			return Allocation{MixedGPUs: 2, ReorderQueueByPredLength: reorderQueue}
		}
		cur.ReorderQueueByPredLength = reorderQueue
		return cur
	}

	// Fleet (NumGPUs >= 4): balance prefill and decode pools using forecast
	// arrival rate and predicted output tokens per request.
	if state.QueuedPrompts <= 1 && state.ForecastArrivalRate < 6.0 && state.ActiveDecodeSeqs <= state.NumGPUs*2 {
		return Allocation{MixedGPUs: state.NumGPUs, ReorderQueueByPredLength: reorderQueue}
	}
	prefillWorkMS := 0.033 * 300.0
	decodeWorkMS := (13.5 / 32.0) * predMeanQueuedOut
	prefillFrac := prefillWorkMS / math.Max(1.0, prefillWorkMS+decodeWorkMS)
	if state.QueuedPrompts >= state.NumGPUs*2 || state.ForecastArrivalRate > state.RecentArrivalRate*1.25 {
		prefillFrac = math.Min(0.60, prefillFrac+0.15)
	}
	pGPUs := int(math.Round(prefillFrac * float64(state.NumGPUs)))
	if pGPUs < 1 {
		pGPUs = 1
	}
	if pGPUs > state.NumGPUs-1 {
		pGPUs = state.NumGPUs - 1
	}
	return Allocation{
		PrefillGPUs:              pGPUs,
		DecodeGPUs:               state.NumGPUs - pGPUs,
		ReorderQueueByPredLength: reorderQueue,
	}
}

func alignSMCount(sms, totalSMs, gran int) int {
	if gran <= 0 {
		gran = 8
	}
	aligned := ((sms + gran/2) / gran) * gran
	if aligned < gran {
		aligned = gran
	}
	maxSplit := ((totalSMs - gran) / gran) * gran
	if aligned > maxSplit {
		aligned = maxSplit
	}
	return aligned
}

func defaultMultiGPUAllocation(numGPUs int) Allocation {
	if numGPUs <= 1 {
		return Allocation{MixedGPUs: 1}
	}
	p := max(1, numGPUs/2)
	return Allocation{PrefillGPUs: p, DecodeGPUs: numGPUs - p}
}

// SortPendingByPredictedWork sorts pending prompt indices in-place by ascending
// weighted cost (PromptTokens + PredictedOutputTokens/2) while bounding maximum
// wait-time inversion so no request is starved past 55% of the TTFT SLO.
func SortPendingByPredictedWork[T any](items []T, now, ttftSLO time.Duration, pred OutputLengthPredictor, getSpec func(T) RequestSpec, getStarted func(T) bool) {
	if len(items) < 2 || pred == nil {
		return
	}
	firstUnstarted := 0
	for firstUnstarted < len(items) && getStarted(items[firstUnstarted]) {
		firstUnstarted++
	}
	sub := items[firstUnstarted:]
	if len(sub) < 2 {
		return
	}
	maxWait := time.Duration(float64(ttftSLO) * 0.55)
	sort.SliceStable(sub, func(i, j int) bool {
		si := getSpec(sub[i])
		sj := getSpec(sub[j])
		waitI := now - si.ArrivalTime
		waitJ := now - sj.ArrivalTime
		urgentI := maxWait > 0 && waitI >= maxWait
		urgentJ := maxWait > 0 && waitJ >= maxWait
		if urgentI != urgentJ {
			return urgentI
		}
		scoreI := si.PromptTokens + pred.PredictOutputTokens(si)/2
		scoreJ := sj.PromptTokens + pred.PredictOutputTokens(sj)/2
		return scoreI < scoreJ
	})
}
