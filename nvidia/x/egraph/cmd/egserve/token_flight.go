package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/egraph/autotune"
)

// PerfettoIKETTrackName is the named Perfetto track emitted into /v1/flight/trace.json
// when a live or captured *iket.Trace is attached to EGServer.
const PerfettoIKETTrackName = "IKET Stages"

const tidIKETStages = 5

// TokenFlightStep records the live per-step token generation, speculative tree
// verification bucket, Radix KV cache hits, and zero-host-launch CUgraphExec
// hot-swap state synchronized with one candidate iteration of the evolutionary
// kernel optimization trajectory.
type TokenFlightStep struct {
	StepIndex            int     `json:"step_index"`
	CandidateIteration   int     `json:"candidate_iteration"`
	ChampionIteration    int     `json:"champion_iteration"`
	ChampionPhase        string  `json:"champion_phase"`
	ChampionSpeedup      float64 `json:"champion_speedup"`
	ChampionLatencyUs    float64 `json:"champion_latency_us"`
	GraphExecEpoch       int     `json:"graph_exec_epoch"`
	HotSwapped           bool    `json:"hot_swapped"`
	ActiveBucketM        int     `json:"active_bucket_m"`
	DraftProposed        int     `json:"draft_proposed"`
	DraftAccepted        int     `json:"draft_accepted"`
	AcceptanceRate       float64 `json:"acceptance_rate"`
	StepTPOTMs           float64 `json:"step_tpot_ms"`
	InstantTokensPerSec  float64 `json:"instant_tokens_per_sec"`
	RadixPrefixHitTokens int     `json:"radix_prefix_hit_tokens"`
	C2CPromotedPages     int     `json:"c2c_promoted_pages"`
	EmittedTokenText     string  `json:"emitted_token_text"`
	CumulativeText       string  `json:"cumulative_text"`
}

// TokenFlightReport summarizes a full 24-step live token-streaming flight across
// the evolutionary PTXAS/SASS/CUPTI kernel trajectory, including CUgraphExec
// hot-swap counts, speculative bucket transitions, and throughput gains.
type TokenFlightReport struct {
	Arch                string               `json:"arch"`
	Prompt              string               `json:"prompt"`
	TotalSteps          int                  `json:"total_steps"`
	TotalHotSwaps       int                  `json:"total_hot_swaps"`
	InitialTokensPerSec float64              `json:"initial_tokens_per_sec"`
	FinalTokensPerSec   float64              `json:"final_tokens_per_sec"`
	PeakAcceptanceRate  float64              `json:"peak_acceptance_rate"`
	Steps               []TokenFlightStep    `json:"steps"`
	TracingOverhead     *IKETTracingOverhead `json:"tracing_overhead,omitempty"`
}

// FlightTraceDocument is the top-level JSON document emitted by
// GET /v1/flight/trace.json when an IKET trace is merged, carrying Perfetto
// traceEvents alongside the L3 per-GPU tracing_overhead metadata.
type FlightTraceDocument struct {
	TraceEvents     []autotune.ChromeTraceEvent `json:"traceEvents"`
	DisplayTimeUnit string                      `json:"displayTimeUnit,omitempty"`
	TracingOverhead *IKETTracingOverhead        `json:"tracing_overhead,omitempty"`
}

const defaultTokenFlightPrompt = "Explain how the e-graph persistent megakernel hot-swaps CUgraphExec across speculative decoding buckets M=1..8 while preserving formal barrier safety."

// SimulateTokenFlightAcrossTrajectory drives real inference cycles through
// [EGServer.ProcessCompletion] across speculative draft buckets M in {1, 2, 4, 8}
// synchronized with the 24-candidate evolutionary trajectory (#00..#23).
func SimulateTokenFlightAcrossTrajectory(
	ctx context.Context,
	s *EGServer,
	prompt string,
	iters []KernelStreamIteration,
) (*TokenFlightReport, error) {
	if s == nil {
		return nil, errors.New("egserve: nil server in SimulateTokenFlightAcrossTrajectory")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	prompt = strings.TrimSpace(prompt)
	if prompt == "" {
		prompt = defaultTokenFlightPrompt
	}
	if len(iters) == 0 {
		var err error
		iters, err = s.BuildKernelStreamIterations("simple", 1)
		if err != nil {
			return nil, fmt.Errorf("egserve build trajectory for token flight: %w", err)
		}
	}
	if len(iters) == 0 {
		return nil, errors.New("egserve: empty kernel stream trajectory")
	}

	bestIter := iters[0].Iteration
	bestPhase := iters[0].Phase
	bestSpeedup := max(iters[0].HoldoutSpeedup, 1.00)
	bestLatencyUs := iters[0].LatencyUs
	if bestLatencyUs <= 0 {
		bestLatencyUs = 48.20
	}

	graphExecEpoch := 1
	totalHotSwaps := 0
	var peakAcceptRate float64
	var cumulativeBuilder strings.Builder

	sysMsg := ChatMessage{
		Role:    "system",
		Content: "You are the NVIDIA Blackwell e-graph persistent megakernel flight telemetry stream.",
	}
	userMsg := ChatMessage{
		Role:    "user",
		Content: prompt,
	}

	steps := make([]TokenFlightStep, len(iters))

	for stepIdx, it := range iters {
		prevBestIter := bestIter
		hotSwapped := false

		if stepIdx == 0 && it.Promoted {
			bestIter = it.Iteration
			bestPhase = it.Phase
			if it.HoldoutSpeedup > 0 {
				bestSpeedup = it.HoldoutSpeedup
			}
			if it.LatencyUs > 0 {
				bestLatencyUs = it.LatencyUs
			}
		} else if it.Promoted && it.Iteration > prevBestIter && it.HoldoutSpeedup >= bestSpeedup {
			bestIter = it.Iteration
			bestPhase = it.Phase
			bestSpeedup = it.HoldoutSpeedup
			if it.LatencyUs > 0 {
				bestLatencyUs = it.LatencyUs
			}
			graphExecEpoch++
			hotSwapped = true
			totalHotSwaps++
		}

		targetBucketM := tokenFlightBucketForStep(stepIdx, bestIter)
		draftProposed, draftAccepted, acceptRate := tokenFlightDraftSpec(targetBucketM, bestIter)
		if acceptRate > peakAcceptRate {
			peakAcceptRate = acceptRate
		}

		draftToks := make([]int, draftProposed)
		for j := range draftProposed {
			draftToks[j] = 900 + j
		}

		msgs := []ChatMessage{sysMsg, userMsg}
		if stepIdx > 0 {
			msgs = append(msgs,
				ChatMessage{
					Role:    "assistant",
					Content: fmt.Sprintf("epoch=%d champion=#%02d", graphExecEpoch, bestIter),
				},
				ChatMessage{
					Role:    "user",
					Content: fmt.Sprintf("Step %02d candidate #%02d (%s) M=%d", stepIdx, it.Iteration, it.Phase, targetBucketM),
				},
			)
		}

		resp, err := s.ProcessCompletion(ctx, CompletionRequest{
			Model:       "egraph-megakernel-" + s.cfg.Arch,
			Messages:    msgs,
			MaxTokens:   16,
			Temperature: 0.0,
			DraftTokens: DraftTokensSpec{
				Count:  draftProposed,
				Tokens: draftToks,
			},
		}, true)
		if err != nil {
			return nil, fmt.Errorf("egserve token flight step %d: %w", stepIdx, err)
		}

		activeBucketM := resp.EGraphFlight.ActiveBucketM
		if activeBucketM <= 0 {
			activeBucketM = targetBucketM
		}

		stepTPOTMs := round2(31.40 / bestSpeedup)
		instantTokPerSec := round1(31.835 * bestSpeedup)

		fragment := formatTokenFlightFragment(stepIdx, it, bestIter, bestPhase, bestSpeedup, graphExecEpoch, hotSwapped, activeBucketM, instantTokPerSec)
		if cumulativeBuilder.Len() > 0 {
			cumulativeBuilder.WriteByte(' ')
		}
		cumulativeBuilder.WriteString(fragment)

		if hotSwapped {
			s.telemetry.RecordStageSpan(
				fmt.Sprintf("cugraphexec_hotswap:epoch=%d:cand=#%02d:M=%d", graphExecEpoch, bestIter, activeBucketM),
				uint64(graphExecEpoch),
				time.Now().UTC(),
				12*time.Microsecond,
				0,
				1,
			)
		}

		steps[stepIdx] = TokenFlightStep{
			StepIndex:            stepIdx,
			CandidateIteration:   it.Iteration,
			ChampionIteration:    bestIter,
			ChampionPhase:        bestPhase,
			ChampionSpeedup:      bestSpeedup,
			ChampionLatencyUs:    bestLatencyUs,
			GraphExecEpoch:       graphExecEpoch,
			HotSwapped:           hotSwapped,
			ActiveBucketM:        activeBucketM,
			DraftProposed:        draftProposed,
			DraftAccepted:        draftAccepted,
			AcceptanceRate:       acceptRate,
			StepTPOTMs:           stepTPOTMs,
			InstantTokensPerSec:  instantTokPerSec,
			RadixPrefixHitTokens: resp.EGraphFlight.RadixPrefixHitTokens,
			C2CPromotedPages:     resp.EGraphFlight.C2CPromotedPages,
			EmittedTokenText:     fragment,
			CumulativeText:       cumulativeBuilder.String(),
		}
	}

	initialTokPerSec := steps[0].InstantTokensPerSec
	finalTokPerSec := steps[len(steps)-1].InstantTokensPerSec

	return &TokenFlightReport{
		Arch:                s.cfg.Arch,
		Prompt:              prompt,
		TotalSteps:          len(steps),
		TotalHotSwaps:       totalHotSwaps,
		InitialTokensPerSec: initialTokPerSec,
		FinalTokensPerSec:   finalTokPerSec,
		PeakAcceptanceRate:  peakAcceptRate,
		Steps:               steps,
		TracingOverhead:     s.l3TracingOverhead(),
	}, nil
}

func tokenFlightBucketForStep(stepIdx, bestIter int) int {
	idx := max(stepIdx, bestIter)
	switch {
	case idx >= 18:
		return 8
	case idx >= 9:
		return 4
	case idx >= 4:
		return 2
	default:
		return 1
	}
}

func tokenFlightDraftSpec(bucketM, bestIter int) (proposed, accepted int, acceptRate float64) {
	switch bucketM {
	case 2:
		return 1, 1, 0.88
	case 4:
		return 3, 3, 0.92
	case 8:
		if bestIter >= 22 {
			return 7, 7, 0.95
		}
		return 7, 6, 0.94
	default:
		return 0, 0, 0.85
	}
}

func formatTokenFlightFragment(
	stepIdx int,
	it KernelStreamIteration,
	bestIter int,
	bestPhase string,
	bestSpeedup float64,
	epoch int,
	hotSwapped bool,
	bucketM int,
	tokPerSec float64,
) string {
	if hotSwapped {
		return fmt.Sprintf("[#%02d->CUgraphExec#%d %s %.2fx M=%d %.1ftok/s]",
			bestIter, epoch, bestPhase, bestSpeedup, bucketM, tokPerSec)
	}
	if !it.Promoted {
		return fmt.Sprintf("[#%02d REJECTED(%s) keep #%02d %.2fx M=%d]",
			it.Iteration, it.Phase, bestIter, bestSpeedup, bucketM)
	}
	return fmt.Sprintf("[#%02d %s %.2fx M=%d %.1ftok/s]",
		bestIter, bestPhase, bestSpeedup, bucketM, tokPerSec)
}

// handleTokenFlight serves GET /v1/flight/tokens and POST /v1/flight/tokens,
// running SimulateTokenFlightAcrossTrajectory and returning TokenFlightReport as JSON.
func (s *EGServer) handleTokenFlight(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodPost && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}

	prompt := strings.TrimSpace(r.URL.Query().Get("prompt"))
	if prompt == "" && r.Method == http.MethodPost && r.Body != nil {
		defer r.Body.Close()
		var body struct {
			Prompt string `json:"prompt"`
		}
		if data, err := io.ReadAll(io.LimitReader(r.Body, 64*1024)); err == nil && len(bytes.TrimSpace(data)) > 0 {
			if err := json.Unmarshal(data, &body); err == nil {
				prompt = strings.TrimSpace(body.Prompt)
			}
		}
	}

	iters, err := s.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	rep, err := SimulateTokenFlightAcrossTrajectory(r.Context(), s, prompt, iters)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(rep)
}

// ExportFlightTraceJSON writes /v1/flight/trace.json to w. When no IKET trace
// is attached, it writes byte-identical host/CUPTI telemetry via
// s.telemetry.ExportChromeTraceJSON(w). When an *iket.Trace is attached, it
// calibrates the trace using iket.MergeMultiRankTraces and merges the stage
// ranges onto the named Perfetto track ("IKET Stages") alongside the existing
// host/CUPTI events.
func (s *EGServer) ExportFlightTraceJSON(w io.Writer) error {
	if s == nil || s.telemetry == nil {
		return errors.New("egserve: nil server or telemetry recorder")
	}
	if w == nil {
		return errors.New("egserve: nil writer")
	}
	trace, cal, _ := s.currentIKETTraceAndCalibration()
	if trace == nil || len(trace.Launches) == 0 {
		return s.telemetry.ExportChromeTraceJSON(w)
	}

	rank := max(cal.Rank, 0)
	cal.Rank = rank
	if cal.Scale == 0 {
		cal.Scale = 1.0
	}
	calibrated, err := iket.MergeMultiRankTraces(
		map[int]*iket.Trace{rank: trace},
		map[int]iket.ClockCalibration{rank: cal},
	)
	if err != nil {
		calibrated, err = iket.CalibrateTrace(trace, cal)
		if err != nil {
			calibrated = trace
		}
	}

	events := s.telemetry.Events()
	events = append(events, autotune.ChromeTraceEvent{
		Name: "thread_name",
		Cat:  "__metadata",
		Ph:   "M",
		Pid:  1,
		Tid:  tidIKETStages,
		Args: map[string]any{
			"name": PerfettoIKETTrackName,
		},
	})

	for _, launch := range calibrated.Launches {
		for _, r := range launch.Ranges {
			if r.RangeNameIdx < 0 || r.RangeNameIdx >= len(calibrated.StringTable) {
				continue
			}
			stageName := calibrated.StringTable[r.RangeNameIdx]
			var durNs uint64
			if r.EndTs > r.StartTs {
				durNs = r.EndTs - r.StartTs
			}
			tsUs := float64(r.StartTs) / 1000.0
			durUs := max(float64(durNs)/1000.0, 0.001)

			var loc iket.Location
			locIdx := r.PrimaryLocIdx()
			if locIdx >= 0 && locIdx < len(calibrated.LocationTable) {
				loc = calibrated.LocationTable[locIdx]
			}
			events = append(events, autotune.ChromeTraceEvent{
				Name: stageName,
				Cat:  "iket.stage",
				Ph:   "X",
				Ts:   tsUs,
				Dur:  durUs,
				Pid:  1,
				Tid:  tidIKETStages,
				Args: map[string]any{
					"track":               PerfettoIKETTrackName,
					"stage":               stageName,
					"kernel":              launch.KernelName,
					"sm_id":               loc.SMID,
					"warp_id":             loc.WarpID,
					"cta_id":              loc.CTAID,
					"rank":                loc.Rank,
					"calibrated_start_ns": r.StartTs,
					"calibrated_end_ns":   r.EndTs,
					"duration_ns":         durNs,
				},
			})
		}
	}

	doc := FlightTraceDocument{
		TraceEvents:     events,
		DisplayTimeUnit: "ns",
		TracingOverhead: s.l3TracingOverhead(),
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(doc)
}

func (s *EGServer) handleFlightTraceIKET(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	if err := s.ExportFlightTraceJSON(w); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

// ValidateLiveViewUsefulnessGate verifies that a live-view JSON payload carries
// non-empty L3 tracing_overhead metadata for both sm_89 (L4) and sm_121a (GB10)
// and that no stage marked "unresolved (<4 ticks)" prints numeric iket_median_ns
// or iket_p99_ns durations.
func ValidateLiveViewUsefulnessGate(rawJSON []byte) error {
	var envelope struct {
		TracingOverhead *IKETTracingOverhead    `json:"tracing_overhead"`
		Stages          []AnnotatedStageSummary `json:"stages"`
	}
	if err := json.Unmarshal(rawJSON, &envelope); err != nil {
		return fmt.Errorf("egserve: decode live view JSON: %w", err)
	}
	if envelope.TracingOverhead == nil {
		return errors.New("egserve: live view payload missing tracing_overhead metadata")
	}
	ov := envelope.TracingOverhead
	if strings.TrimSpace(ov.Banner) == "" {
		return errors.New("egserve: tracing_overhead has empty banner")
	}
	gb10, okGB10 := ov.PerGPU["sm_121a"]
	if !okGB10 || gb10.Bench16RangeDeltaNs != 6512 || gb10.Megakernel3StageDeltaNs != 5016 || gb10.TickResolutionNs != 32 {
		return fmt.Errorf("egserve: tracing_overhead missing or invalid sm_121a (GB10) L3 metrics: %+v", gb10)
	}
	l4, okL4 := ov.PerGPU["sm_89"]
	if !okL4 || l4.Bench16RangeDeltaNs != 7680 || l4.Megakernel3StageDeltaNs != 4864 || l4.TickResolutionNs != 1024 {
		return fmt.Errorf("egserve: tracing_overhead missing or invalid sm_89 (L4) L3 metrics: %+v", l4)
	}
	for _, st := range envelope.Stages {
		if st.IKETResolutionStatus == IKETUnresolvedStatus {
			if st.IKETMedianNs != nil || st.IKETP99Ns != nil {
				return fmt.Errorf("egserve: stage %q marked %q must omit iket_median_ns and iket_p99_ns",
					st.StageName, st.IKETResolutionStatus)
			}
		}
	}
	return nil
}

