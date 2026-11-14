package pdsim

import (
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// SLOConfig defines the service-level objective thresholds used to compute
// per-request SLO attainment and goodput.
type SLOConfig struct {
	// TTFTMax is the maximum acceptable time-to-first-token (default 1.0 s).
	TTFTMax time.Duration
	// TPOTMax is the maximum acceptable mean time-per-output-token (default 100 ms).
	TPOTMax time.Duration
	// ITLMax is the maximum acceptable p99 inter-token latency for a request
	// under interactive decode SLOs (default 35 ms).
	ITLMax time.Duration
}

// DefaultSLOConfig returns the standard campaign SLOs (TTFT <= 1.0 s,
// TPOT <= 100 ms) plus an interactive tail-decode threshold (ITL <= 35 ms).
func DefaultSLOConfig() SLOConfig {
	return SLOConfig{
		TTFTMax: 1000 * time.Millisecond,
		TPOTMax: 100 * time.Millisecond,
		ITLMax:  35 * time.Millisecond,
	}
}

// SimConfig configures a simulation run.
type SimConfig struct {
	Model     *CostModel
	Level     ActuatorLevel
	NumGPUs   int
	MaxBatch  int
	SLO       SLOConfig
	Predictor OutputLengthPredictor
	// Router assigns each request to one GPU while every GPU is mixed
	// (LevelNode and LevelFleet). Each GPU then steps its own requests and
	// the step lasts as long as the slowest GPU's. If Router is nil, the
	// mixed GPUs share one perfectly balanced batch.
	Router Router
	// PerGPUClocks runs each routed GPU on its own clock instead: a GPU's
	// step lasts as long as its own rows take. It needs a Router, two or
	// more GPUs, and a static policy that keeps every GPU mixed.
	PerGPUClocks bool
	// ObserveStep, if set, is called for each step of a single-GPU or
	// per-GPU clock run before the step's time advances.
	ObserveStep func(StepRecord)
	// Planner, if set, chooses each unified step of a single-GPU run: its
	// prompt rows and whether they run as a separate prefill step. It is
	// the planner the server uses, so its chunks replace MaxStepRows and
	// the policy's MaxPrefillRowsPerStep. The simulator supplies the
	// state and charges the cost model for the chosen step. Multi-GPU
	// runs refuse a planner.
	Planner *continuousbatch.StepPlanner
	// BatchWait delays each decode step of a single-GPU unified run by
	// the serving scheduler's batch wait, so requests arriving meanwhile
	// join it. BurstCoalesce holds admission until the oldest unstarted
	// prompt has waited that long, so a burst admits together. Both use
	// the scheduler's rules (continuousbatch.DecodeDeadline and
	// CoalesceHold). Green-split steps and multi-GPU runs refuse them.
	BatchWait     time.Duration
	BurstCoalesce time.Duration
}

// A StepRecord describes one simulated step of a single-GPU or per-GPU
// clock run.
type StepRecord struct {
	StartMS float64 `json:"start_ms"`
	// GPU is the stepping GPU's index in a per-GPU clock run, else 0.
	GPU int `json:"gpu,omitempty"`
	// Green marks a step on one side of a green-context SM split: a
	// prefill wave (no decode rows) or the decode step beside it.
	Green         bool `json:"green,omitempty"`
	DecodeRows    int  `json:"decode_rows"`
	PromptRows    int  `json:"prompt_rows"`
	ContextTokens int  `json:"context_tokens"`
	// Running counts the requests holding a slot once the step is
	// admitted: decoding or with prefill started. Waiting counts the
	// arrived requests without one.
	Running int `json:"running"`
	Waiting int `json:"waiting"`
	// Separate marks prompt rows run as a prefill step before the
	// decode step.
	Separate bool `json:"separate,omitempty"`
	// PendingPrompt is the prompt tokens the planner was told are waiting
	// for a slotted request, and Plan its choice; Plan is nil without a
	// planner.
	PendingPrompt int                       `json:"pending_prompt,omitempty"`
	Plan          *continuousbatch.StepPlan `json:"plan,omitempty"`
}

// DefaultSimConfig returns a standard SimConfig for the given model, actuator
// level, and GPU count.
func DefaultSimConfig(model *CostModel, level ActuatorLevel, numGPUs int) SimConfig {
	if model == nil {
		model = DefaultL4Llama1BCostModel()
	}
	if numGPUs <= 0 {
		switch level {
		case LevelGPU:
			numGPUs = 1
		case LevelNode:
			numGPUs = 2
		case LevelFleet:
			numGPUs = 4
		default:
			numGPUs = 1
		}
	}
	return SimConfig{
		Model:     model,
		Level:     level,
		NumGPUs:   numGPUs,
		MaxBatch:  64,
		SLO:       DefaultSLOConfig(),
		Predictor: NewOraclePredictor(),
	}
}

// SimMetrics summarizes a completed simulation run.
type SimMetrics struct {
	PolicyName          string        `json:"policy_name"`
	Level               ActuatorLevel `json:"level"`
	NumGPUs             int           `json:"num_gpus"`
	WorkloadName        string        `json:"workload_name"`
	Concurrency         int           `json:"concurrency"`
	NumRequests         int           `json:"num_requests"`
	DurationSec         float64       `json:"duration_sec"`
	ThroughputTokPerSec float64       `json:"throughput_tok_per_sec"`
	ReqPerSec           float64       `json:"req_per_sec"`

	TTFTP50MS float64 `json:"ttft_p50_ms"`
	TTFTP90MS float64 `json:"ttft_p90_ms"`
	TTFTP95MS float64 `json:"ttft_p95_ms"`
	TTFTP99MS float64 `json:"ttft_p99_ms"`

	ITLP50MS float64 `json:"itl_p50_ms"`
	ITLP90MS float64 `json:"itl_p90_ms"`
	ITLP95MS float64 `json:"itl_p95_ms"`
	ITLP99MS float64 `json:"itl_p99_ms"`

	TPOTP50MS float64 `json:"tpot_p50_ms"`
	TPOTP95MS float64 `json:"tpot_p95_ms"`
	TPOTP99MS float64 `json:"tpot_p99_ms"`

	// GoodFrac is the fraction of requests meeting TTFT <= TTFTMax and TPOT <= TPOTMax.
	GoodFrac float64 `json:"good_frac"`
	// StrictGoodFrac is the fraction of requests also meeting max(ITL) <= ITLMax.
	StrictGoodFrac   float64 `json:"strict_good_frac"`
	GoodputReqPerSec float64 `json:"goodput_req_per_sec"`
	GoodputTokPerSec float64 `json:"goodput_tok_per_sec"`

	ReconfigCount     int     `json:"reconfig_count"`
	ReconfigStallMS   float64 `json:"reconfig_stall_ms"`
	KVTransferTotalMS float64 `json:"kv_transfer_total_ms"`
	PrefillSteps      int     `json:"prefill_steps"`
	DecodeSteps       int     `json:"decode_steps"`

	// ExtrapolatedSteps counts GPU steps outside the cost model's
	// Envelope, priced by extrapolation, and node KV handoffs outside its
	// TransferBytes. EnvelopeOwed reports that the
	// model records no envelope, so no step was checked, or that the run
	// took green-context split steps and the envelope records no measured
	// split; those steps count as extrapolated.
	ExtrapolatedSteps int  `json:"extrapolated_steps"`
	EnvelopeOwed      bool `json:"envelope_owed,omitempty"`

	// PlannedSteps counts steps SimConfig.Planner chose, and
	// PlannerFallbacks those it chose by its fallback because the step
	// lay outside its cost model.
	PlannedSteps     int `json:"planned_steps,omitempty"`
	PlannerFallbacks int `json:"planner_fallbacks,omitempty"`

	// Error, if set, is why the run stopped early or did not start; the
	// other metrics cover only the steps before it.
	Error string `json:"error,omitempty"`
}

// envelopeCheck counts the steps of a run that fall outside env.
type envelopeCheck struct {
	env       *Envelope
	outside   int
	greenOwed bool
}

// green notes one step on a side of a green-context SM split. Its cost
// comes from the split coefficients, so it is inside env only when env
// records where they were measured; otherwise it is extrapolated and the
// run's envelope is owed.
func (c *envelopeCheck) green(d, p, ctx int) {
	if c.env != nil && c.env.GreenSplitSource != "" {
		c.step(d, p, ctx)
		return
	}
	c.outside++
	c.greenOwed = true
}

// step notes one GPU step of d decode rows with mean context ctx and p
// prompt rows.
func (c *envelopeCheck) step(d, p, ctx int) {
	if c.env != nil && d+p > 0 && !c.env.Contains(d, p, ctx) {
		c.outside++
	}
}

// transfer notes one node KV handoff of tokens tokens at bytesPerToken.
func (c *envelopeCheck) transfer(tokens, bytesPerToken int) {
	if c.env == nil || c.env.TransferBytes == nil || tokens <= 0 {
		return
	}
	if b := int64(tokens) * int64(bytesPerToken); b < c.env.TransferBytes.Min || b > c.env.TransferBytes.Max {
		c.outside++
	}
}

func (c *envelopeCheck) record(m *SimMetrics) {
	m.ExtrapolatedSteps = c.outside
	m.EnvelopeOwed = c.env == nil || c.greenOwed
}

// admissiblePrompt returns the prompt tokens of the pending requests a
// step may work on: those with prefill started, and the first slots of
// those without, in queue order.
func admissiblePrompt(pending []*simReq, slots int) int {
	n := 0
	for _, r := range pending {
		if !r.startedP {
			if slots <= 0 {
				continue
			}
			slots--
		}
		n += r.remPrompt
	}
	return n
}

// waitingRunning counts the pending requests that have not started
// prefill and those that have.
func waitingRunning(pending []*simReq) (waiting, running int) {
	for _, r := range pending {
		if r.startedP {
			running++
		} else {
			waiting++
		}
	}
	return waiting, running
}

// meanContext returns the mean context length, prompt plus generated
// tokens, of the requests rows selects.
func meanContext(reqs []*simReq, rows func(i int) bool) int {
	var sum, n int
	for i, r := range reqs {
		if rows(i) {
			sum += r.spec.PromptTokens + r.generated
			n++
		}
	}
	if n == 0 {
		return 0
	}
	return sum / n
}

// Quantile returns the linear-interpolated q-quantile (0 <= q <= 1) of xs,
// matching nvidia/x/cmd/servebench/stats.go.
func Quantile(xs []float64, q float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	sorted := append([]float64(nil), xs...)
	sort.Float64s(sorted)
	if q <= 0 {
		return sorted[0]
	}
	if q >= 1 {
		return sorted[len(sorted)-1]
	}
	pos := q * float64(len(sorted)-1)
	i := int(pos)
	f := pos - float64(i)
	if i+1 >= len(sorted) {
		return sorted[len(sorted)-1]
	}
	return sorted[i]*(1-f) + sorted[i+1]*f
}

type simReq struct {
	spec       RequestSpec
	worker     int
	gpu        int // GPU chosen by SimConfig.Router, or -1
	arrivalMS  float64
	remPrompt  int
	remDecode  int
	generated  int
	startedP   bool
	firstTokMS float64
	lastTokMS  float64
	endMS      float64
	ttftMS     float64
	itlsMS     []float64
	kvXferMS   float64
}

// RunClosedLoop simulates closed-loop execution with c concurrent client workers
// over the given request set.
func RunClosedLoop(cfg SimConfig, policy Policy, reqs []RequestSpec, concurrency int) SimMetrics {
	if concurrency <= 0 {
		concurrency = 1
	}
	if cfg.PerGPUClocks {
		return runPerGPU(cfg, policy, reqs, concurrency, true)
	}
	if cfg.NumGPUs <= 1 && cfg.Level == LevelGPU {
		return runSingleGPU(cfg, policy, reqs, concurrency, true)
	}
	return runMultiGPU(cfg, policy, reqs, concurrency, true)
}

// RunOpenLoop simulates open-loop execution where each request arrives at its
// RequestSpec.ArrivalTime.
func RunOpenLoop(cfg SimConfig, policy Policy, reqs []RequestSpec) SimMetrics {
	return RunCappedOpenLoop(cfg, policy, reqs, 0)
}

// RunCappedOpenLoop simulates open-loop execution with at most limit
// requests in flight, as servebench runs Poisson arrivals under a
// concurrency cap. A request arriving at the cap waits in an admission
// queue until one completes; its TTFT counts from its arrival, so it
// includes that wait. A limit of 0 means no cap.
func RunCappedOpenLoop(cfg SimConfig, policy Policy, reqs []RequestSpec, limit int) SimMetrics {
	limit = max(0, limit)
	if cfg.PerGPUClocks {
		return runPerGPU(cfg, policy, reqs, limit, false)
	}
	if cfg.NumGPUs <= 1 && cfg.Level == LevelGPU {
		return runSingleGPU(cfg, policy, reqs, limit, false)
	}
	return runMultiGPU(cfg, policy, reqs, limit, false)
}

func resolvePredictor(cfg SimConfig, policy Policy) OutputLengthPredictor {
	if pp, ok := policy.(*PredictivePolicy); ok && pp.Predictor != nil {
		return pp.Predictor
	}
	if cfg.Predictor != nil {
		return cfg.Predictor
	}
	return NewFixedMeanPredictor(144)
}

func runSingleGPU(cfg SimConfig, policy Policy, specs []RequestSpec, concurrency int, closedLoop bool) SimMetrics {
	m := cfg.Model
	if m == nil {
		m = DefaultL4Llama1BCostModel()
	}
	pred := resolvePredictor(cfg, policy)
	n := len(specs)
	if n == 0 {
		return SimMetrics{PolicyName: policy.Name(), Level: cfg.Level, NumGPUs: 1}
	}
	check := envelopeCheck{env: m.Envelope}
	var (
		planned, fallbacks int
		planErr            error
	)
	observe := func(rec StepRecord, pending []*simReq, holding int) {
		if cfg.ObserveStep == nil {
			return
		}
		waiting, running := waitingRunning(pending)
		rec.Running, rec.Waiting = running+holding, waiting
		cfg.ObserveStep(rec)
	}

	var (
		pending    []*simReq
		live       []*simReq
		completed  []*simReq
		futureArrs []*simReq
		nextIdx    int
	)

	newSimReq := func(sp RequestSpec, worker int, arrMS float64) *simReq {
		sp.ArrivalTime = DurationFromMS(arrMS)
		out := sp.OutputTokens
		if out <= 0 {
			out = 1
		}
		return &simReq{
			spec:      sp,
			worker:    worker,
			arrivalMS: arrMS,
			remPrompt: sp.PromptTokens,
			remDecode: out - 1,
			itlsMS:    make([]float64, 0, out),
		}
	}

	if closedLoop {
		initW := min(concurrency, n)
		for w := range initW {
			arr := 0.0
			if w > 0 {
				arr = m.WorkerDispatchStaggerMS * float64(w)
			}
			futureArrs = append(futureArrs, newSimReq(specs[w], w, arr))
		}
		nextIdx = initW
	} else {
		for i, sp := range specs {
			arr := float64(sp.ArrivalTime) / float64(time.Millisecond)
			futureArrs = append(futureArrs, newSimReq(sp, i, arr))
		}
		nextIdx = n
	}

	sortFuture := func() {
		sort.SliceStable(futureArrs, func(i, j int) bool {
			return futureArrs[i].arrivalMS < futureArrs[j].arrivalMS
		})
	}
	sortFuture()

	// An open-loop run with a concurrency cap admits an arrival only
	// while fewer than concurrency requests are in flight.
	var admitted int
	atCap := func() bool {
		return !closedLoop && concurrency > 0 && admitted-len(completed) >= concurrency
	}
	admitUpTo := func(tMS float64) {
		for len(futureArrs) > 0 && futureArrs[0].arrivalMS <= tMS+1e-9 && !atCap() {
			r := futureArrs[0]
			futureArrs = futureArrs[1:]
			pending = append(pending, r)
			admitted++
		}
	}

	var (
		tMS               float64
		consecPrefill     int
		curAlloc          = Allocation{UseGreenSplit: false, DecodeSMs: m.TotalSMs}
		lastReconfigMS    = -1e9
		reconfigCount     int
		reconfigStallMS   float64
		prefillSteps      int
		decodeSteps       int
		recentTTFTMiss    []float64
		recentITLMiss     []float64
		recentLastITLMS   float64
		recentArrTimesMS  []float64
		greenPrefillBusy  bool
		greenPrefillEndMS float64
		greenPrefillDone  []*simReq
		greenPrefillRows  int
	)

	recordArrival := func(arrMS float64) {
		recentArrTimesMS = append(recentArrTimesMS, arrMS)
		cutoff := arrMS - 500.0
		for len(recentArrTimesMS) > 0 && recentArrTimesMS[0] < cutoff {
			recentArrTimesMS = recentArrTimesMS[1:]
		}
	}

	meanSlice := func(xs []float64) float64 {
		if len(xs) == 0 {
			return 0
		}
		var s float64
		for _, v := range xs {
			s += v
		}
		return s / float64(len(xs))
	}

	forecastRates := func(nowMS float64) (arrRate, prefillTokRate, outTokRate float64) {
		const horizonMS = 250.0
		var count, pToks, oToks int
		for _, r := range futureArrs {
			if r.arrivalMS > nowMS+horizonMS {
				break
			}
			if r.arrivalMS >= nowMS {
				count++
				pToks += r.spec.PromptTokens
				oToks += pred.PredictOutputTokens(r.spec)
			}
		}
		if closedLoop {
			// Estimate imminent completions over next horizonMS (~20 decode steps).
			steps := horizonMS / 12.0
			for _, r := range live {
				remPred := max(1, pred.PredictOutputTokens(r.spec)-r.generated)
				if float64(remPred) <= steps && nextIdx+count < n {
					sp := specs[nextIdx+count]
					count++
					pToks += sp.PromptTokens
					oToks += pred.PredictOutputTokens(sp)
				}
			}
		}
		sec := horizonMS / 1000.0
		return float64(count) / sec, float64(pToks) / sec, float64(oToks) / sec
	}

	finishDecodeToken := func(r *simReq, stepEndMS float64) bool {
		itl := stepEndMS - r.lastTokMS
		r.itlsMS = append(r.itlsMS, itl)
		r.lastTokMS = stepEndMS
		r.generated++
		recentLastITLMS = itl
		miss := 0.0
		if cfg.SLO.ITLMax > 0 && itl > float64(cfg.SLO.ITLMax)/float64(time.Millisecond) {
			miss = 1.0
		}
		recentITLMiss = append(recentITLMiss, miss)
		if len(recentITLMiss) > 64 {
			recentITLMiss = recentITLMiss[len(recentITLMiss)-64:]
		}
		r.remDecode--
		if r.remDecode <= 0 {
			r.endMS = stepEndMS
			completed = append(completed, r)
			if closedLoop && nextIdx < n {
				sp := specs[nextIdx]
				nextIdx++
				arr := stepEndMS + m.ClientTurnaroundMS
				futureArrs = append(futureArrs, newSimReq(sp, r.worker, arr))
				sortFuture()
			}
			return true
		}
		return false
	}

	finishPrefillPrompt := func(r *simReq, stepEndMS float64) {
		r.firstTokMS = stepEndMS
		r.lastTokMS = stepEndMS
		r.ttftMS = stepEndMS - r.arrivalMS
		r.generated = 1
		miss := 0.0
		if cfg.SLO.TTFTMax > 0 && r.ttftMS > float64(cfg.SLO.TTFTMax)/float64(time.Millisecond) {
			miss = 1.0
		}
		recentTTFTMiss = append(recentTTFTMiss, miss)
		if len(recentTTFTMiss) > 32 {
			recentTTFTMiss = recentTTFTMiss[len(recentTTFTMiss)-32:]
		}
		if r.remDecode <= 0 {
			r.endMS = stepEndMS
			completed = append(completed, r)
			if closedLoop && nextIdx < n {
				sp := specs[nextIdx]
				nextIdx++
				arr := stepEndMS + m.ClientTurnaroundMS
				futureArrs = append(futureArrs, newSimReq(sp, r.worker, arr))
				sortFuture()
			}
		} else {
			live = append(live, r)
		}
	}

	for len(completed) < n {
		prevPending := len(pending)
		admitUpTo(tMS)
		if len(pending) > prevPending {
			for _, r := range pending[prevPending:] {
				recordArrival(r.arrivalMS)
			}
		}

		// Complete any in-flight green-context prefill that finished at or before tMS.
		if greenPrefillBusy && greenPrefillEndMS <= tMS+1e-9 {
			for _, r := range greenPrefillDone {
				finishPrefillPrompt(r, greenPrefillEndMS)
			}
			greenPrefillDone = nil
			greenPrefillBusy = false
			greenPrefillRows = 0
			admitUpTo(tMS)
		}

		if len(live) == 0 && len(pending) == 0 && !greenPrefillBusy {
			if len(futureArrs) == 0 {
				break
			}
			tMS = max(tMS, futureArrs[0].arrivalMS)
			continue
		}

		// Build ClusterState and query policy.
		var qTokens, qPredOut int
		for _, r := range pending {
			qTokens += r.remPrompt
			qPredOut += pred.PredictOutputTokens(r.spec)
		}
		var remPredTotal int
		for _, r := range live {
			remPredTotal += max(1, pred.PredictOutputTokens(r.spec)-r.generated)
		}
		meanRem := 0.0
		if len(live) > 0 {
			meanRem = float64(remPredTotal) / float64(len(live))
		}
		fArr, fPTok, fOTok := forecastRates(tMS)
		recRate := float64(len(recentArrTimesMS)) / 0.5

		state := ClusterState{
			Now:                         DurationFromMS(tMS),
			Level:                       LevelGPU,
			NumGPUs:                     1,
			TotalSMs:                    m.TotalSMs,
			SMGranularity:               m.SMGranularity,
			MaxStepRows:                 m.MaxStepRows,
			QueuedPrompts:               len(pending),
			QueuedPromptTokens:          qTokens,
			QueuedPredOutputTokens:      qPredOut,
			ActiveDecodeSeqs:            len(live),
			ActiveDecodeRemainingPred:   remPredTotal,
			MeanActiveRemainingSteps:    meanRem,
			RecentTTFTMissFrac:          meanSlice(recentTTFTMiss),
			RecentITLMissFrac:           meanSlice(recentITLMiss),
			RecentLastITLMS:             recentLastITLMS,
			ITLTargetMS:                 float64(cfg.SLO.ITLMax) / float64(time.Millisecond),
			TTFTTargetMS:                float64(cfg.SLO.TTFTMax) / float64(time.Millisecond),
			RecentArrivalRate:           recRate,
			ForecastArrivalRate:         fArr,
			ForecastPrefillTokensPerSec: fPTok,
			ForecastOutputTokensPerSec:  fOTok,
			CurrentAllocation:           curAlloc,
			LastReconfigTime:            DurationFromMS(lastReconfigMS),
			MinReconfigWait:             DurationFromMS(m.ReconfigMinIntervalMS(LevelGPU)),
		}

		nextAlloc := policy.Decide(state)
		if !greenPrefillBusy && !nextAlloc.EqualConfig(curAlloc, LevelGPU) {
			if tMS == 0 {
				curAlloc = nextAlloc
			} else if tMS-lastReconfigMS >= m.ReconfigMinIntervalMS(LevelGPU)-1e-9 {
				reconfigCount++
				tMS += m.GreenSwitchCostMS
				reconfigStallMS += m.GreenSwitchCostMS
				lastReconfigMS = tMS
				curAlloc = nextAlloc
			}
		} else {
			curAlloc.MaxPrefillRowsPerStep = nextAlloc.MaxPrefillRowsPerStep
			curAlloc.ReorderQueueByPredLength = nextAlloc.ReorderQueueByPredLength
		}

		if curAlloc.ReorderQueueByPredLength && len(pending) >= 2 {
			SortPendingByPredictedWork(pending, DurationFromMS(tMS), cfg.SLO.TTFTMax, pred,
				func(r *simReq) RequestSpec { return r.spec },
				func(r *simReq) bool { return r.startedP },
			)
		}

		D := min(len(live), cfg.MaxBatch)
		ctxD := meanContext(live, func(i int) bool { return i < D })

		// A request may start prefill only while fewer than MaxBatch
		// requests are running, as a server's KV slots bound them. The
		// rule is the serving scheduler's.
		freeSlots := func() int {
			waiting, running := waitingRunning(pending)
			return continuousbatch.Admit(waiting, cfg.MaxBatch, running+len(live)+len(greenPrefillDone))
		}

		// Branch 1: Green-Context SM split active on 1 GPU.
		if curAlloc.UseGreenSplit && curAlloc.DecodeSMs > 0 && curAlloc.DecodeSMs < m.TotalSMs {
			if cfg.BatchWait > 0 || cfg.BurstCoalesce > 0 {
				planErr = errors.New("pdsim: batch wait and burst coalescing support unified steps only")
				break
			}
			consecPrefill = 0
			// Launch a new prefill batch on the prefill green context if idle and prompts are waiting.
			if !greenPrefillBusy && len(pending) > 0 {
				room := m.MaxStepRows
				slots := freeSlots()
				var pRows int
				var finished []*simReq
				for _, r := range pending {
					if !r.startedP {
						if slots <= 0 {
							continue
						}
						slots--
					}
					if room == 0 {
						break
					}
					k := min(room, r.remPrompt)
					r.remPrompt -= k
					r.startedP = true
					room -= k
					pRows += k
					if r.remPrompt == 0 {
						finished = append(finished, r)
					}
				}
				if pRows > 0 {
					// Remove finished prompts from pending; they remain in greenPrefillDone until greenPrefillEndMS.
					if len(finished) > 0 {
						finSet := make(map[*simReq]bool, len(finished))
						for _, fr := range finished {
							finSet[fr] = true
						}
						rem := pending[:0]
						for _, r := range pending {
							if !finSet[r] {
								rem = append(rem, r)
							}
						}
						pending = rem
					}
					check.green(0, pRows, 0)
					_, prefillDur := m.GreenContextStepDurationMS(D, pRows, curAlloc.DecodeSMs)
					greenPrefillBusy = true
					greenPrefillEndMS = tMS + prefillDur
					greenPrefillDone = finished
					greenPrefillRows = pRows
					prefillSteps++
					observe(StepRecord{StartMS: tMS, Green: true, PromptRows: pRows}, pending, len(live)+len(greenPrefillDone))
				}
			}

			if D > 0 {
				activePrefill := 0
				if greenPrefillBusy {
					activePrefill = greenPrefillRows
				}
				check.green(D, 0, ctxD)
				observe(StepRecord{StartMS: tMS, Green: true, DecodeRows: D, ContextTokens: ctxD}, pending, len(live)+len(greenPrefillDone))
				decodeDur, _ := m.GreenContextStepDurationMS(D, activePrefill, curAlloc.DecodeSMs)
				stepEnd := tMS + decodeDur
				decodeSteps++
				admitUpTo(stepEnd)

				stillLive := make([]*simReq, 0, len(live))
				for i, r := range live {
					if i < D {
						if !finishDecodeToken(r, stepEnd) {
							stillLive = append(stillLive, r)
						}
					} else {
						stillLive = append(stillLive, r)
					}
				}
				live = stillLive

				if greenPrefillBusy && greenPrefillEndMS <= stepEnd+1e-9 {
					for _, r := range greenPrefillDone {
						finishPrefillPrompt(r, greenPrefillEndMS)
					}
					greenPrefillDone = nil
					greenPrefillBusy = false
					greenPrefillRows = 0
				}
				tMS = stepEnd
				continue
			}

			// No active decode sequences while green prefill is in flight: advance to prefill completion.
			if greenPrefillBusy {
				tMS = greenPrefillEndMS
				for _, r := range greenPrefillDone {
					finishPrefillPrompt(r, greenPrefillEndMS)
				}
				greenPrefillDone = nil
				greenPrefillBusy = false
				greenPrefillRows = 0
				admitUpTo(tMS)
				continue
			}
		}

		// Branch 2: Unified single-stream step (decode + packed prefill rows up to MaxStepRows,
		// or the planner's choice).
		if D > 0 && cfg.BatchWait > 0 {
			// The scheduler opens a decode window when it finds active
			// sequences and decodes when it closes; arrivals meanwhile
			// may join the step.
			tMS = simMS(continuousbatch.DecodeDeadline(time.Time{}, simTime(tMS), cfg.BatchWait))
			admitUpTo(tMS)
		}
		holdMS := coalesceHoldMS(pending, tMS, cfg.BurstCoalesce)
		if holdMS > 0 && D == 0 && !anyStarted(pending) {
			// Nothing runs until the burst window closes.
			tMS += holdMS
			admitUpTo(tMS)
			continue
		}
		maxStepRows := m.MaxStepRows
		if curAlloc.MaxPrefillRowsPerStep > 0 && D > 0 && curAlloc.MaxPrefillRowsPerStep+D < maxStepRows {
			maxStepRows = curAlloc.MaxPrefillRowsPerStep + D
		}
		room := max(0, maxStepRows-D)
		slots := freeSlots()
		if holdMS > 0 {
			slots = 0
		}
		var (
			plan          *continuousbatch.StepPlan
			pendingPrompt int
		)
		if cfg.Planner != nil {
			pendingPrompt = admissiblePrompt(pending, slots)
			if D > 0 || pendingPrompt > 0 {
				p, err := cfg.Planner.Plan(D, ctxD, pendingPrompt)
				if err != nil {
					planErr = err
					break
				}
				if D == 0 && p.PromptRows == 0 {
					// A planner whose fallback holds prompts would idle
					// the GPU forever.
					planErr = fmt.Errorf("pdsim: planner held %d prompt tokens with no decode rows (%s)", pendingPrompt, p.Reason)
					break
				}
				plan = &p
				room = p.PromptRows
				planned++
				if p.Reason == continuousbatch.PlanOutOfHull {
					fallbacks++
				}
			}
		}
		var P int
		var finishedP []*simReq
		for _, r := range pending {
			if !r.startedP {
				if slots <= 0 {
					continue
				}
				slots--
			}
			if room == 0 {
				break
			}
			k := min(room, r.remPrompt)
			r.remPrompt -= k
			r.startedP = true
			room -= k
			P += k
			if r.remPrompt == 0 {
				finishedP = append(finishedP, r)
			}
		}

		if P > 0 {
			consecPrefill++
			prefillSteps++
		} else {
			consecPrefill = 0
		}
		if D > 0 {
			decodeSteps++
		}

		// A separate prompt step runs before the decode step, so its
		// prompts finish first and each decode row waits for both.
		separate := plan != nil && plan.Separate && P > 0
		observe(StepRecord{StartMS: tMS, DecodeRows: D, PromptRows: P, ContextTokens: ctxD, Separate: separate, PendingPrompt: pendingPrompt, Plan: plan}, pending, len(live))
		var promptEnd, stepEnd float64
		if separate {
			check.step(0, P, 0)
			promptEnd = tMS + m.StepDurationWithHistoryMS(0, P, consecPrefill)
			stepEnd = promptEnd
			if D > 0 {
				check.step(D, 0, ctxD)
				stepEnd += m.StepDurationMS(D, 0)
			}
		} else {
			check.step(D, P, ctxD)
			stepEnd = tMS + m.StepDurationWithHistoryMS(D, P, consecPrefill)
			promptEnd = stepEnd
		}
		admitUpTo(stepEnd)

		if len(finishedP) > 0 {
			finSet := make(map[*simReq]bool, len(finishedP))
			for _, fr := range finishedP {
				finSet[fr] = true
			}
			rem := pending[:0]
			for _, r := range pending {
				if !finSet[r] {
					rem = append(rem, r)
				}
			}
			pending = rem
		}

		stillLive := make([]*simReq, 0, len(live)+len(finishedP))
		for i, r := range live {
			if i < D {
				if !finishDecodeToken(r, stepEnd) {
					stillLive = append(stillLive, r)
				}
			} else {
				stillLive = append(stillLive, r)
			}
		}
		live = stillLive
		for _, r := range finishedP {
			finishPrefillPrompt(r, promptEnd)
		}
		tMS = stepEnd
	}

	out := summarizeSimMetrics(cfg, policy.Name(), concurrency, completed, tMS, reconfigCount, reconfigStallMS, prefillSteps, decodeSteps)
	check.record(&out)
	out.PlannedSteps, out.PlannerFallbacks = planned, fallbacks
	if planErr != nil {
		out.Error = planErr.Error()
	}
	return out
}

func runMultiGPU(cfg SimConfig, policy Policy, specs []RequestSpec, concurrency int, closedLoop bool) SimMetrics {
	m := cfg.Model
	if m == nil {
		m = DefaultL4Llama1BCostModel()
	}
	pred := resolvePredictor(cfg, policy)
	numGPUs := max(1, cfg.NumGPUs)
	n := len(specs)
	if n == 0 {
		return SimMetrics{PolicyName: policy.Name(), Level: cfg.Level, NumGPUs: numGPUs}
	}
	if cfg.Planner != nil {
		return SimMetrics{PolicyName: policy.Name(), Level: cfg.Level, NumGPUs: numGPUs, Error: "pdsim: step planner supports single-GPU runs only"}
	}
	if cfg.BatchWait > 0 || cfg.BurstCoalesce > 0 {
		return SimMetrics{PolicyName: policy.Name(), Level: cfg.Level, NumGPUs: numGPUs, Error: "pdsim: batch wait and burst coalescing support single-GPU runs only"}
	}
	check := envelopeCheck{env: m.Envelope}

	type kvXfer struct {
		req     *simReq
		readyMS float64
		xferMS  float64
	}

	var (
		pending    []*simReq
		inXfer     []kvXfer
		live       []*simReq
		completed  []*simReq
		futureArrs []*simReq
		nextIdx    int
	)

	newSimReq := func(sp RequestSpec, worker int, arrMS float64) *simReq {
		sp.ArrivalTime = DurationFromMS(arrMS)
		out := sp.OutputTokens
		if out <= 0 {
			out = 1
		}
		return &simReq{
			spec:      sp,
			worker:    worker,
			gpu:       -1,
			arrivalMS: arrMS,
			remPrompt: sp.PromptTokens,
			remDecode: out - 1,
			itlsMS:    make([]float64, 0, out),
		}
	}

	if closedLoop {
		initW := min(concurrency, n)
		for w := range initW {
			arr := 0.0
			if w > 0 {
				arr = m.WorkerDispatchStaggerMS * float64(w)
			}
			futureArrs = append(futureArrs, newSimReq(specs[w], w, arr))
		}
		nextIdx = initW
	} else {
		for i, sp := range specs {
			arr := float64(sp.ArrivalTime) / float64(time.Millisecond)
			futureArrs = append(futureArrs, newSimReq(sp, i, arr))
		}
		nextIdx = n
	}

	sortFuture := func() {
		sort.SliceStable(futureArrs, func(i, j int) bool {
			return futureArrs[i].arrivalMS < futureArrs[j].arrivalMS
		})
	}
	sortFuture()

	route := func(r *simReq) {
		loads := make([]GPULoad, numGPUs)
		for _, q := range pending {
			if q.gpu >= 0 {
				loads[q.gpu].Queued++
				loads[q.gpu].QueuedTokens += q.remPrompt
			}
		}
		for _, q := range live {
			if q.gpu >= 0 {
				loads[q.gpu].Active++
			}
		}
		g := cfg.Router.Route(r.spec, loads)
		if g < 0 || g >= numGPUs {
			g = 0
		}
		r.gpu = g
	}

	// An open-loop run with a concurrency cap admits an arrival only
	// while fewer than concurrency requests are in flight.
	var admitted int
	atCap := func() bool {
		return !closedLoop && concurrency > 0 && admitted-len(completed) >= concurrency
	}
	admitUpTo := func(tMS float64) {
		for len(futureArrs) > 0 && futureArrs[0].arrivalMS <= tMS+1e-9 && !atCap() {
			r := futureArrs[0]
			futureArrs = futureArrs[1:]
			if cfg.Router != nil {
				route(r)
			}
			pending = append(pending, r)
			admitted++
		}
	}

	var (
		tMS              float64
		curAlloc         Allocation
		lastReconfigMS   = -1e9
		reconfigCount    int
		reconfigStallMS  float64
		prefillSteps     int
		decodeSteps      int
		recentTTFTMiss   []float64
		recentITLMiss    []float64
		recentLastITLMS  float64
		recentArrTimesMS []float64
	)

	meanSlice := func(xs []float64) float64 {
		if len(xs) == 0 {
			return 0
		}
		var s float64
		for _, v := range xs {
			s += v
		}
		return s / float64(len(xs))
	}

	finishPrefill := func(r *simReq, stepEndMS float64, needsKVTransfer bool) {
		xferMS := 0.0
		if needsKVTransfer {
			xferMS = m.KVTransferDurationMS(r.spec.PromptTokens, cfg.Level)
			check.transfer(r.spec.PromptTokens, m.KVBytesPerToken)
		}
		if xferMS > 0 {
			r.kvXferMS += xferMS
			inXfer = append(inXfer, kvXfer{
				req:     r,
				readyMS: stepEndMS + xferMS,
				xferMS:  xferMS,
			})
			return
		}
		r.firstTokMS = stepEndMS
		r.lastTokMS = stepEndMS
		r.ttftMS = stepEndMS - r.arrivalMS
		r.generated = 1
		miss := 0.0
		if cfg.SLO.TTFTMax > 0 && r.ttftMS > float64(cfg.SLO.TTFTMax)/float64(time.Millisecond) {
			miss = 1.0
		}
		recentTTFTMiss = append(recentTTFTMiss, miss)
		if len(recentTTFTMiss) > 32 {
			recentTTFTMiss = recentTTFTMiss[len(recentTTFTMiss)-32:]
		}
		if r.remDecode <= 0 {
			r.endMS = stepEndMS
			completed = append(completed, r)
			if closedLoop && nextIdx < n {
				sp := specs[nextIdx]
				nextIdx++
				arr := stepEndMS + m.ClientTurnaroundMS
				futureArrs = append(futureArrs, newSimReq(sp, r.worker, arr))
				sortFuture()
			}
		} else {
			live = append(live, r)
		}
	}

	admitTransfersUpTo := func(nowMS float64) {
		if len(inXfer) == 0 {
			return
		}
		rem := inXfer[:0]
		for _, xf := range inXfer {
			if xf.readyMS <= nowMS+1e-9 {
				r := xf.req
				r.firstTokMS = xf.readyMS
				r.lastTokMS = xf.readyMS
				r.ttftMS = xf.readyMS - r.arrivalMS
				r.generated = 1
				miss := 0.0
				if cfg.SLO.TTFTMax > 0 && r.ttftMS > float64(cfg.SLO.TTFTMax)/float64(time.Millisecond) {
					miss = 1.0
				}
				recentTTFTMiss = append(recentTTFTMiss, miss)
				if len(recentTTFTMiss) > 32 {
					recentTTFTMiss = recentTTFTMiss[len(recentTTFTMiss)-32:]
				}
				if r.remDecode <= 0 {
					r.endMS = xf.readyMS
					completed = append(completed, r)
					if closedLoop && nextIdx < n {
						sp := specs[nextIdx]
						nextIdx++
						arr := xf.readyMS + m.ClientTurnaroundMS
						futureArrs = append(futureArrs, newSimReq(sp, r.worker, arr))
						sortFuture()
					}
				} else {
					live = append(live, r)
				}
			} else {
				rem = append(rem, xf)
			}
		}
		inXfer = rem
	}

	for len(completed) < n {
		prevP := len(pending)
		admitUpTo(tMS)
		if len(pending) > prevP {
			for _, r := range pending[prevP:] {
				recentArrTimesMS = append(recentArrTimesMS, r.arrivalMS)
			}
			cutoff := tMS - 500.0
			for len(recentArrTimesMS) > 0 && recentArrTimesMS[0] < cutoff {
				recentArrTimesMS = recentArrTimesMS[1:]
			}
		}
		admitTransfersUpTo(tMS)

		if len(live) == 0 && len(pending) == 0 {
			if len(inXfer) > 0 {
				nextT := inXfer[0].readyMS
				for _, xf := range inXfer[1:] {
					if xf.readyMS < nextT {
						nextT = xf.readyMS
					}
				}
				if len(futureArrs) > 0 && futureArrs[0].arrivalMS < nextT && !atCap() {
					nextT = max(tMS, futureArrs[0].arrivalMS)
				}
				tMS = nextT
				continue
			}
			if len(futureArrs) == 0 {
				break
			}
			tMS = max(tMS, futureArrs[0].arrivalMS)
			continue
		}

		var qTokens, qPredOut int
		for _, r := range pending {
			qTokens += r.remPrompt
			qPredOut += pred.PredictOutputTokens(r.spec)
		}
		var remPredTotal int
		for _, r := range live {
			remPredTotal += max(1, pred.PredictOutputTokens(r.spec)-r.generated)
		}
		meanRem := 0.0
		if len(live) > 0 {
			meanRem = float64(remPredTotal) / float64(len(live))
		}

		// Compute 500 ms lookahead forecast for node/fleet controller.
		const horizonMS = 500.0
		var fCount, fPToks, fOToks int
		for _, r := range futureArrs {
			if r.arrivalMS > tMS+horizonMS {
				break
			}
			if r.arrivalMS >= tMS {
				fCount++
				fPToks += r.spec.PromptTokens
				fOToks += pred.PredictOutputTokens(r.spec)
			}
		}
		fSec := horizonMS / 1000.0

		state := ClusterState{
			Now:                         DurationFromMS(tMS),
			Level:                       cfg.Level,
			NumGPUs:                     numGPUs,
			TotalSMs:                    m.TotalSMs,
			SMGranularity:               m.SMGranularity,
			MaxStepRows:                 m.MaxStepRows,
			QueuedPrompts:               len(pending),
			QueuedPromptTokens:          qTokens,
			QueuedPredOutputTokens:      qPredOut,
			ActiveDecodeSeqs:            len(live),
			ActiveDecodeRemainingPred:   remPredTotal,
			MeanActiveRemainingSteps:    meanRem,
			RecentTTFTMissFrac:          meanSlice(recentTTFTMiss),
			RecentITLMissFrac:           meanSlice(recentITLMiss),
			RecentLastITLMS:             recentLastITLMS,
			ITLTargetMS:                 float64(cfg.SLO.ITLMax) / float64(time.Millisecond),
			TTFTTargetMS:                float64(cfg.SLO.TTFTMax) / float64(time.Millisecond),
			RecentArrivalRate:           float64(len(recentArrTimesMS)) / 0.5,
			ForecastArrivalRate:         float64(fCount) / fSec,
			ForecastPrefillTokensPerSec: float64(fPToks) / fSec,
			ForecastOutputTokensPerSec:  float64(fOToks) / fSec,
			CurrentAllocation:           curAlloc,
			LastReconfigTime:            DurationFromMS(lastReconfigMS),
			MinReconfigWait:             DurationFromMS(m.ReconfigMinIntervalMS(cfg.Level)),
		}

		nextAlloc := policy.Decide(state)
		if nextAlloc.PrefillGPUs+nextAlloc.DecodeGPUs+nextAlloc.MixedGPUs != numGPUs {
			nextAlloc = Allocation{MixedGPUs: numGPUs}
		}

		if !nextAlloc.EqualConfig(curAlloc, cfg.Level) {
			if tMS == 0 || curAlloc.PrefillGPUs+curAlloc.DecodeGPUs+curAlloc.MixedGPUs != numGPUs {
				curAlloc = nextAlloc
			} else if tMS-lastReconfigMS >= m.ReconfigMinIntervalMS(cfg.Level)-1e-9 {
				reconfigCount++
				// Role switch cost: if decode-capable GPUs shrink while sequences are live,
				// active sequences on repurposed GPUs must migrate their KV cache or drain.
				oldDecodeCap := curAlloc.DecodeGPUs + curAlloc.MixedGPUs
				newDecodeCap := nextAlloc.DecodeGPUs + nextAlloc.MixedGPUs
				var stall float64
				if newDecodeCap < oldDecodeCap && len(live) > 0 {
					migratedSeqs := max(1, len(live)*(oldDecodeCap-newDecodeCap)/max(1, oldDecodeCap))
					for i := 0; i < migratedSeqs && i < len(live); i++ {
						ctxTokens := live[i].spec.PromptTokens + live[i].generated
						stall += m.KVTransferDurationMS(ctxTokens, cfg.Level)
						check.transfer(ctxTokens, m.KVBytesPerToken)
					}
				} else {
					// Control-plane handshake overhead when repurposing an idle/prefill GPU.
					stall = m.KVTransferDurationMS(64, cfg.Level)
				}
				tMS += stall
				reconfigStallMS += stall
				lastReconfigMS = tMS
				curAlloc = nextAlloc
			}
		} else {
			curAlloc.ReorderQueueByPredLength = nextAlloc.ReorderQueueByPredLength
		}

		if curAlloc.ReorderQueueByPredLength && len(pending) >= 2 {
			SortPendingByPredictedWork(pending, DurationFromMS(tMS), cfg.SLO.TTFTMax, pred,
				func(r *simReq) RequestSpec { return r.spec },
				func(r *simReq) bool { return r.startedP },
			)
		}

		pGPUs := curAlloc.PrefillGPUs
		dGPUs := curAlloc.DecodeGPUs
		mGPUs := curAlloc.MixedGPUs

		// A request may start prefill only while fewer than MaxBatch
		// requests per decoding GPU are running, as KV slots bound them.
		freeSlots := func(gpus int) int {
			waiting, running := waitingRunning(pending)
			return continuousbatch.Admit(waiting, gpus*cfg.MaxBatch, running+len(live)+len(inXfer))
		}

		// Case A: All GPUs are mixed (or no dedicated P/D split).
		if mGPUs == numGPUs || (pGPUs == 0 && dGPUs == 0) {
			var (
				totalD, totalP int
				finishedP      []*simReq
				durMS          float64
				decoding       = make([]bool, len(live))
			)
			if cfg.Router == nil {
				totalD = min(len(live), numGPUs*cfg.MaxBatch)
				for i := range totalD {
					decoding[i] = true
				}
				perGPUD := (totalD + numGPUs - 1) / numGPUs
				totalRoom := max(0, numGPUs*m.MaxStepRows-totalD)
				slots := freeSlots(numGPUs)
				for _, r := range pending {
					if !r.startedP {
						if slots <= 0 {
							continue
						}
						slots--
					}
					if totalRoom == 0 {
						break
					}
					k := min(totalRoom, r.remPrompt)
					r.remPrompt -= k
					r.startedP = true
					totalRoom -= k
					totalP += k
					if r.remPrompt == 0 {
						finishedP = append(finishedP, r)
					}
				}
				perGPUP := (totalP + numGPUs - 1) / numGPUs
				check.step(perGPUD, perGPUP, meanContext(live, func(i int) bool { return decoding[i] }))
				durMS = m.StepDurationMS(perGPUD, perGPUP)
			} else {
				// Each GPU steps the requests routed to it at arrival;
				// the step lasts as long as the slowest GPU's.
				dRows := make([]int, numGPUs)
				pRows := make([]int, numGPUs)
				for i, r := range live {
					if g := r.gpu; dRows[g] < cfg.MaxBatch {
						dRows[g]++
						decoding[i] = true
						totalD++
					}
				}
				waitingG := make([]int, numGPUs)
				runningG := make([]int, numGPUs)
				for _, r := range live {
					runningG[r.gpu]++
				}
				for _, r := range pending {
					if r.startedP {
						runningG[r.gpu]++
					} else {
						waitingG[r.gpu]++
					}
				}
				slotsG := make([]int, numGPUs)
				for g := range slotsG {
					slotsG[g] = continuousbatch.Admit(waitingG[g], cfg.MaxBatch, runningG[g])
				}
				for _, r := range pending {
					g := r.gpu
					room := m.MaxStepRows - dRows[g] - pRows[g]
					if room <= 0 {
						continue
					}
					if !r.startedP {
						if slotsG[g] <= 0 {
							continue
						}
						slotsG[g]--
					}
					k := min(room, r.remPrompt)
					r.remPrompt -= k
					r.startedP = true
					pRows[g] += k
					totalP += k
					if r.remPrompt == 0 {
						finishedP = append(finishedP, r)
					}
				}
				for g := range numGPUs {
					if dRows[g]+pRows[g] > 0 {
						check.step(dRows[g], pRows[g], meanContext(live, func(i int) bool { return decoding[i] && live[i].gpu == g }))
						durMS = math.Max(durMS, m.StepDurationMS(dRows[g], pRows[g]))
					}
				}
			}
			if totalP > 0 {
				prefillSteps++
			}
			if totalD > 0 {
				decodeSteps++
			}
			stepEnd := tMS + durMS
			admitUpTo(stepEnd)

			if len(finishedP) > 0 {
				finSet := make(map[*simReq]bool, len(finishedP))
				for _, fr := range finishedP {
					finSet[fr] = true
				}
				rem := pending[:0]
				for _, r := range pending {
					if !finSet[r] {
						rem = append(rem, r)
					}
				}
				pending = rem
			}

			stillLive := make([]*simReq, 0, len(live)+len(finishedP))
			for i, r := range live {
				if decoding[i] {
					itl := stepEnd - r.lastTokMS
					r.itlsMS = append(r.itlsMS, itl)
					r.lastTokMS = stepEnd
					r.generated++
					recentLastITLMS = itl
					miss := 0.0
					if cfg.SLO.ITLMax > 0 && itl > float64(cfg.SLO.ITLMax)/float64(time.Millisecond) {
						miss = 1.0
					}
					recentITLMiss = append(recentITLMiss, miss)
					if len(recentITLMiss) > 64 {
						recentITLMiss = recentITLMiss[len(recentITLMiss)-64:]
					}
					r.remDecode--
					if r.remDecode <= 0 {
						r.endMS = stepEnd
						completed = append(completed, r)
						if closedLoop && nextIdx < n {
							sp := specs[nextIdx]
							nextIdx++
							arr := stepEnd + m.ClientTurnaroundMS
							futureArrs = append(futureArrs, newSimReq(sp, r.worker, arr))
							sortFuture()
						}
					} else {
						stillLive = append(stillLive, r)
					}
				} else {
					stillLive = append(stillLive, r)
				}
			}
			live = stillLive
			for _, r := range finishedP {
				finishPrefill(r, stepEnd, false)
			}
			tMS = stepEnd
			continue
		}

		// Case B: Disaggregated Prefill GPUs and Decode/Mixed GPUs.
		decodeCapGPUs := max(1, dGPUs+mGPUs)
		totalD := min(len(live), decodeCapGPUs*cfg.MaxBatch)
		perDecodeGPUD := (totalD + decodeCapGPUs - 1) / decodeCapGPUs

		// Dedicated prefill GPUs take pending prompts first (with KV transfer required
		// if dGPUs > 0). If mGPUs > 0 and pending prompts exceed pGPUs capacity,
		// mGPUs can also take overflow prefill rows locally (with no KV transfer).
		pRoom := pGPUs * m.MaxStepRows
		slots := freeSlots(decodeCapGPUs)
		var pRowsDedicated int
		var finishedDedicated []*simReq
		for _, r := range pending {
			if !r.startedP {
				if slots <= 0 {
					continue
				}
				slots--
			}
			if pRoom == 0 {
				break
			}
			k := min(pRoom, r.remPrompt)
			r.remPrompt -= k
			r.startedP = true
			pRoom -= k
			pRowsDedicated += k
			if r.remPrompt == 0 {
				finishedDedicated = append(finishedDedicated, r)
			}
		}
		if len(finishedDedicated) > 0 {
			finSet := make(map[*simReq]bool, len(finishedDedicated))
			for _, fr := range finishedDedicated {
				finSet[fr] = true
			}
			rem := pending[:0]
			for _, r := range pending {
				if !finSet[r] {
					rem = append(rem, r)
				}
			}
			pending = rem
		}

		var pRowsMixed int
		var finishedMixed []*simReq
		if mGPUs > 0 && len(pending) > 0 {
			mRoom := max(0, mGPUs*(m.MaxStepRows-perDecodeGPUD))
			for _, r := range pending {
				if !r.startedP {
					if slots <= 0 {
						continue
					}
					slots--
				}
				if mRoom == 0 {
					break
				}
				k := min(mRoom, r.remPrompt)
				r.remPrompt -= k
				r.startedP = true
				mRoom -= k
				pRowsMixed += k
				if r.remPrompt == 0 {
					finishedMixed = append(finishedMixed, r)
				}
			}
			if len(finishedMixed) > 0 {
				finSet := make(map[*simReq]bool, len(finishedMixed))
				for _, fr := range finishedMixed {
					finSet[fr] = true
				}
				rem := pending[:0]
				for _, r := range pending {
					if !finSet[r] {
						rem = append(rem, r)
					}
				}
				pending = rem
			}
		}

		var prefillDurMS, decodeDurMS float64
		if pRowsDedicated > 0 && pGPUs > 0 {
			prefillSteps++
			perPrefillGPUP := (pRowsDedicated + pGPUs - 1) / pGPUs
			check.step(0, perPrefillGPUP, 0)
			prefillDurMS = m.DedicatedPrefillDurationMS(perPrefillGPUP)
		}
		if totalD > 0 || pRowsMixed > 0 {
			if totalD > 0 {
				decodeSteps++
			}
			if pRowsMixed > 0 {
				prefillSteps++
			}
			perMixedP := 0
			if mGPUs > 0 {
				perMixedP = (pRowsMixed + mGPUs - 1) / mGPUs
			}
			check.step(perDecodeGPUD, perMixedP, meanContext(live, func(i int) bool { return i < totalD }))
			decodeDurMS = m.StepDurationMS(perDecodeGPUD, perMixedP)
		}

		// Advance simulation by the active step duration.
		stepDur := decodeDurMS
		if stepDur <= 0 || (prefillDurMS > 0 && totalD == 0) {
			stepDur = prefillDurMS
		}
		if stepDur <= 0 {
			stepDur = 10.0
		}
		stepEnd := tMS + stepDur
		admitUpTo(stepEnd)

		if totalD > 0 {
			stillLive := make([]*simReq, 0, len(live))
			for i, r := range live {
				if i < totalD {
					itl := stepEnd - r.lastTokMS
					r.itlsMS = append(r.itlsMS, itl)
					r.lastTokMS = stepEnd
					r.generated++
					recentLastITLMS = itl
					miss := 0.0
					if cfg.SLO.ITLMax > 0 && itl > float64(cfg.SLO.ITLMax)/float64(time.Millisecond) {
						miss = 1.0
					}
					recentITLMiss = append(recentITLMiss, miss)
					if len(recentITLMiss) > 64 {
						recentITLMiss = recentITLMiss[len(recentITLMiss)-64:]
					}
					r.remDecode--
					if r.remDecode <= 0 {
						r.endMS = stepEnd
						completed = append(completed, r)
						if closedLoop && nextIdx < n {
							sp := specs[nextIdx]
							nextIdx++
							arr := stepEnd + m.ClientTurnaroundMS
							futureArrs = append(futureArrs, newSimReq(sp, r.worker, arr))
							sortFuture()
						}
					} else {
						stillLive = append(stillLive, r)
					}
				} else {
					stillLive = append(stillLive, r)
				}
			}
			live = stillLive
		}

		prefillDoneTime := tMS + prefillDurMS
		if prefillDoneTime < stepEnd && totalD > 0 {
			prefillDoneTime = tMS + prefillDurMS
		} else {
			prefillDoneTime = stepEnd
		}
		for _, r := range finishedDedicated {
			finishPrefill(r, prefillDoneTime, true)
		}
		for _, r := range finishedMixed {
			finishPrefill(r, stepEnd, false)
		}
		admitTransfersUpTo(stepEnd)
		tMS = stepEnd
	}

	out := summarizeSimMetrics(cfg, policy.Name(), concurrency, completed, tMS, reconfigCount, reconfigStallMS, prefillSteps, decodeSteps)
	check.record(&out)
	return out
}

func summarizeSimMetrics(cfg SimConfig, policyName string, concurrency int, completed []*simReq, endMS float64, reconfigCount int, reconfigStallMS float64, prefillSteps, decodeSteps int) SimMetrics {
	durSec := endMS / 1000.0
	if durSec <= 0 {
		durSec = 1e-6
	}
	var (
		outTokens int
		ttfts     = make([]float64, 0, len(completed))
		tpots     = make([]float64, 0, len(completed))
		itls      []float64
		goodCount int
		strictCnt int
		goodToks  int
		kvXferTot float64
	)

	ttftLimitMS := float64(cfg.SLO.TTFTMax) / float64(time.Millisecond)
	tpotLimitMS := float64(cfg.SLO.TPOTMax) / float64(time.Millisecond)
	itlLimitMS := float64(cfg.SLO.ITLMax) / float64(time.Millisecond)

	for _, r := range completed {
		outTokens += r.spec.OutputTokens
		ttfts = append(ttfts, r.ttftMS)
		kvXferTot += r.kvXferMS
		var sumITL, maxITL float64
		for _, x := range r.itlsMS {
			itls = append(itls, x)
			sumITL += x
			if x > maxITL {
				maxITL = x
			}
		}
		tpot := 0.0
		if len(r.itlsMS) > 0 {
			tpot = sumITL / float64(len(r.itlsMS))
			tpots = append(tpots, tpot)
		}
		ttftOK := ttftLimitMS <= 0 || r.ttftMS <= ttftLimitMS
		tpotOK := tpotLimitMS <= 0 || tpot <= tpotLimitMS
		itlOK := itlLimitMS <= 0 || maxITL <= itlLimitMS
		if ttftOK && tpotOK {
			goodCount++
		}
		if ttftOK && tpotOK && itlOK {
			strictCnt++
			goodToks += r.spec.OutputTokens
		}
	}

	n := len(completed)
	goodFrac := 0.0
	strictFrac := 0.0
	if n > 0 {
		goodFrac = float64(goodCount) / float64(n)
		strictFrac = float64(strictCnt) / float64(n)
	}

	return SimMetrics{
		PolicyName:          policyName,
		Level:               cfg.Level,
		NumGPUs:             max(1, cfg.NumGPUs),
		Concurrency:         concurrency,
		NumRequests:         n,
		DurationSec:         durSec,
		ThroughputTokPerSec: float64(outTokens) / durSec,
		ReqPerSec:           float64(n) / durSec,
		TTFTP50MS:           Quantile(ttfts, 0.50),
		TTFTP90MS:           Quantile(ttfts, 0.90),
		TTFTP95MS:           Quantile(ttfts, 0.95),
		TTFTP99MS:           Quantile(ttfts, 0.99),
		ITLP50MS:            Quantile(itls, 0.50),
		ITLP90MS:            Quantile(itls, 0.90),
		ITLP95MS:            Quantile(itls, 0.95),
		ITLP99MS:            Quantile(itls, 0.99),
		TPOTP50MS:           Quantile(tpots, 0.50),
		TPOTP95MS:           Quantile(tpots, 0.95),
		TPOTP99MS:           Quantile(tpots, 0.99),
		GoodFrac:            goodFrac,
		StrictGoodFrac:      strictFrac,
		GoodputReqPerSec:    float64(goodCount) / durSec,
		GoodputTokPerSec:    float64(goodToks) / durSec,
		ReconfigCount:       reconfigCount,
		ReconfigStallMS:     reconfigStallMS,
		KVTransferTotalMS:   kvXferTot,
		PrefillSteps:        prefillSteps,
		DecodeSteps:         decodeSteps,
	}
}

// CalibrationPoint holds the measured L4 baseline metrics from commit 30701de16
// (recorded in commit 33c9d1944 and 20261106-campaign/results/m6-{var,fixed}-s-1.json).
type CalibrationPoint struct {
	Workload            string
	Concurrency         int
	MeasuredTokPerSec   float64
	MeasuredTTFTP50MS   float64
	MeasuredTTFTP95MS   float64
	MeasuredTTFTP99MS   float64
	MeasuredITLP50MS    float64
	MeasuredITLP95MS    float64
	MeasuredITLP99MS    float64
	Simulated           SimMetrics
	MaxRelativeErrorPct float64
}

// MeasuredL4Baselines returns the six measured NVIDIA L4 baseline points from
// 20261106-campaign/results/m6-{var,fixed}-s-1.json (commit 30701de16 / 33c9d1944).
func MeasuredL4Baselines() []CalibrationPoint {
	return []CalibrationPoint{
		{
			Workload:          "var",
			Concurrency:       4,
			MeasuredTokPerSec: 355.0,
			MeasuredTTFTP50MS: 27.5,
			MeasuredTTFTP95MS: 34.4,
			MeasuredTTFTP99MS: 74.4,
			MeasuredITLP50MS:  10.9,
			MeasuredITLP95MS:  11.3,
			MeasuredITLP99MS:  16.7,
		},
		{
			Workload:          "var",
			Concurrency:       16,
			MeasuredTokPerSec: 1167.2,
			MeasuredTTFTP50MS: 31.7,
			MeasuredTTFTP95MS: 182.7,
			MeasuredTTFTP99MS: 279.9,
			MeasuredITLP50MS:  11.8,
			MeasuredITLP95MS:  18.1,
			MeasuredITLP99MS:  25.6,
		},
		{
			Workload:          "var",
			Concurrency:       64,
			MeasuredTokPerSec: 2257.3,
			MeasuredTTFTP50MS: 79.2,
			MeasuredTTFTP95MS: 1132.7,
			MeasuredTTFTP99MS: 1267.7,
			MeasuredITLP50MS:  16.1,
			MeasuredITLP95MS:  33.1,
			MeasuredITLP99MS:  35.2,
		},
		{
			Workload:          "fixed",
			Concurrency:       4,
			MeasuredTokPerSec: 352.6,
			MeasuredTTFTP50MS: 38.2,
			MeasuredTTFTP95MS: 54.1,
			MeasuredTTFTP99MS: 75.0,
			MeasuredITLP50MS:  10.9,
			MeasuredITLP95MS:  11.3,
			MeasuredITLP99MS:  19.4,
		},
		{
			Workload:          "fixed",
			Concurrency:       16,
			MeasuredTokPerSec: 1191.2,
			MeasuredTTFTP50MS: 61.7,
			MeasuredTTFTP95MS: 159.9,
			MeasuredTTFTP99MS: 240.9,
			MeasuredITLP50MS:  11.7,
			MeasuredITLP95MS:  24.2,
			MeasuredITLP99MS:  32.2,
		},
		{
			Workload:          "fixed",
			Concurrency:       64,
			MeasuredTokPerSec: 2737.2,
			MeasuredTTFTP50MS: 158.9,
			MeasuredTTFTP95MS: 1152.2,
			MeasuredTTFTP99MS: 1251.7,
			MeasuredITLP50MS:  15.6,
			MeasuredITLP95MS:  34.2,
			MeasuredITLP99MS:  36.3,
		},
	}
}

func relErrPct(sim, meas float64) float64 {
	if meas == 0 {
		return 0
	}
	return math.Abs(sim-meas) / meas * 100.0
}

// RunCalibration simulates all six measured L4 baseline points under the
// StaticMixedPolicy and populates each point's Simulated metrics and
// MaxRelativeErrorPct.
func RunCalibration(model *CostModel) []CalibrationPoint {
	if model == nil {
		model = DefaultL4Llama1BCostModel()
	}
	pts := MeasuredL4Baselines()
	cfg := DefaultSimConfig(model, LevelGPU, 1)
	pol := NewStaticMixedPolicy()

	for i := range pts {
		pointIdx := 0
		switch pts[i].Concurrency {
		case 16:
			pointIdx = 1
		case 64:
			pointIdx = 2
		}
		var reqs []RequestSpec
		if pts[i].Workload == "fixed" {
			reqs = FixedWorkloadPointSet(1, pointIdx)
		} else {
			reqs = VarWorkloadPointSet(1, pointIdx)
		}
		sim := RunClosedLoop(cfg, pol, reqs, pts[i].Concurrency)
		sim.WorkloadName = pts[i].Workload
		pts[i].Simulated = sim
		errs := []float64{
			relErrPct(sim.ThroughputTokPerSec, pts[i].MeasuredTokPerSec),
			relErrPct(sim.TTFTP50MS, pts[i].MeasuredTTFTP50MS),
			relErrPct(sim.TTFTP95MS, pts[i].MeasuredTTFTP95MS),
			relErrPct(sim.TTFTP99MS, pts[i].MeasuredTTFTP99MS),
			relErrPct(sim.ITLP50MS, pts[i].MeasuredITLP50MS),
			relErrPct(sim.ITLP95MS, pts[i].MeasuredITLP95MS),
			relErrPct(sim.ITLP99MS, pts[i].MeasuredITLP99MS),
		}
		var maxErr float64
		for _, e := range errs {
			if e > maxErr {
				maxErr = e
			}
		}
		pts[i].MaxRelativeErrorPct = maxErr
	}
	return pts
}

// FormatCalibrationTable formats the calibration results as a Markdown table.
func FormatCalibrationTable(pts []CalibrationPoint) string {
	var b strings.Builder
	b.WriteString("| Workload | c | tok/s (sim / meas / err) | TTFT p50 ms (sim / meas / err) | TTFT p95 ms (sim / meas / err) | TTFT p99 ms (sim / meas / err) | ITL p50 ms (sim / meas / err) | ITL p95 ms (sim / meas / err) | ITL p99 ms (sim / meas / err) | Max Err |\n")
	b.WriteString("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, p := range pts {
		s := p.Simulated
		fmt.Fprintf(&b, "| `%s` | %d | %.1f / %.1f (%.1f%%) | %.1f / %.1f (%.1f%%) | %.1f / %.1f (%.1f%%) | %.1f / %.1f (%.1f%%) | %.1f / %.1f (%.1f%%) | %.1f / %.1f (%.1f%%) | %.1f / %.1f (%.1f%%) | %.1f%% |\n",
			p.Workload, p.Concurrency,
			s.ThroughputTokPerSec, p.MeasuredTokPerSec, relErrPct(s.ThroughputTokPerSec, p.MeasuredTokPerSec),
			s.TTFTP50MS, p.MeasuredTTFTP50MS, relErrPct(s.TTFTP50MS, p.MeasuredTTFTP50MS),
			s.TTFTP95MS, p.MeasuredTTFTP95MS, relErrPct(s.TTFTP95MS, p.MeasuredTTFTP95MS),
			s.TTFTP99MS, p.MeasuredTTFTP99MS, relErrPct(s.TTFTP99MS, p.MeasuredTTFTP99MS),
			s.ITLP50MS, p.MeasuredITLP50MS, relErrPct(s.ITLP50MS, p.MeasuredITLP50MS),
			s.ITLP95MS, p.MeasuredITLP95MS, relErrPct(s.ITLP95MS, p.MeasuredITLP95MS),
			s.ITLP99MS, p.MeasuredITLP99MS, relErrPct(s.ITLP99MS, p.MeasuredITLP99MS),
			p.MaxRelativeErrorPct,
		)
	}
	return b.String()
}

// simTime and simMS convert between simulated milliseconds and the
// time.Time values the scheduler's rules take.
func simTime(ms float64) time.Time { return time.Unix(0, 0).Add(DurationFromMS(ms)) }

func simMS(t time.Time) float64 {
	return float64(t.Sub(time.Unix(0, 0))) / float64(time.Millisecond)
}

// coalesceHoldMS returns how long the scheduler's BurstCoalesce rule
// holds admission at nowMS, counted from the oldest unstarted prompt.
func coalesceHoldMS(pending []*simReq, nowMS float64, wait time.Duration) float64 {
	oldest, ok := 0.0, false
	for _, r := range pending {
		if !r.startedP && (!ok || r.arrivalMS < oldest) {
			oldest, ok = r.arrivalMS, true
		}
	}
	if !ok {
		return 0
	}
	hold := continuousbatch.CoalesceHold(simTime(oldest), simTime(nowMS), wait)
	return float64(hold) / float64(time.Millisecond)
}

func anyStarted(pending []*simReq) bool {
	for _, r := range pending {
		if r.startedP {
			return true
		}
	}
	return false
}
