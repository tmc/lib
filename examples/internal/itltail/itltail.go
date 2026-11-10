// Package itltail attributes the inter-token latency tail of a llama-infer
// servebench run to causes, step by step.
//
// It joins each ITL sample of a servebench record to the server step that
// produced its token (servebench's token_step_ids against the step log
// written by -serve-step-log) and gives the sample one primary cause:
//
//	H1_burst_admission_prefill     a step with prompt rows from several prompts
//	H2_single_prompt_mixed_cost    a step with one prompt's rows
//	H3_cuda_graph_miss_or_capture  a step that captured its graph
//	H4_host_or_ipc_stall           host time outside the GPU, or nothing else
//	H5_gpu_clock_power_dip         a decode step slower on the GPU than the median
//	H6_client_sse_chunking         a neighbouring gap under 2 ms
//	unjoined                       no step log record for the sample's step
//
// The rules are lane 58's analyze_ours_point. Every joined sample gets a
// cause: H4 is the default, so a run with nothing wrong still has a tail
// attributed to something.
package itltail

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
)

// Causes.
const (
	BurstAdmission = "H1_burst_admission_prefill"
	SinglePrompt   = "H2_single_prompt_mixed_cost"
	GraphCapture   = "H3_cuda_graph_miss_or_capture"
	HostStall      = "H4_host_or_ipc_stall"
	GPUClockDip    = "H5_gpu_clock_power_dip"
	ClientChunking = "H6_client_sse_chunking"
	Unjoined       = "unjoined"
)

// DefaultBaselineMs is the pure-decode step time assumed when a step log
// has no graph-replayed decode step at full concurrency.
const DefaultBaselineMs = 11.0

// A Step is the part of a llama-infer step log record the rules read.
type Step struct {
	ID             uint64   `json:"step_id"`
	WallMs         float64  `json:"wall_ms"`
	GPUMs          float64  `json:"gpu_ms"`
	DecodeRows     int      `json:"decode_rows"`
	PromptRows     int      `json:"prompt_rows"`
	PendingPrompts int      `json:"pending_prompts"`
	PromptIDs      []string `json:"prompt_ids"`
	GraphOrEager   string   `json:"graph_or_eager"`
	HostPhases     struct {
		GraphCaptureUs float64 `json:"graph_capture_us"`
	} `json:"host_phases"`
}

// ReadSteps reads a step log, one JSON record per line. Lines with no
// step_id are skipped; a line that is not JSON is an error.
func ReadSteps(r io.Reader) (map[uint64]Step, error) {
	steps := make(map[uint64]Step)
	sc := bufio.NewScanner(r)
	sc.Buffer(nil, 64<<20)
	for n := 1; sc.Scan(); n++ {
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var s Step
		if err := json.Unmarshal(line, &s); err != nil {
			return nil, fmt.Errorf("step log line %d: %w", n, err)
		}
		if s.ID > 0 {
			steps[s.ID] = s
		}
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read step log: %w", err)
	}
	return steps, nil
}

// Baseline returns the median GPU time of graph-replayed steps with no
// prompt rows and concurrency decode rows, or DefaultBaselineMs when there
// is none.
func Baseline(steps map[uint64]Step, concurrency int) float64 {
	var v []float64
	for _, s := range steps {
		if s.PromptRows == 0 && (concurrency <= 0 || s.DecodeRows == concurrency) && s.GraphOrEager == "graph_hit" && s.GPUMs > 0 {
			v = append(v, s.GPUMs)
		}
	}
	if len(v) == 0 {
		return DefaultBaselineMs
	}
	slices.Sort(v)
	n := len(v)
	if n%2 == 1 {
		return v[n/2]
	}
	return (v[n/2-1] + v[n/2]) / 2
}

// A Sample is one ITL gap, between a request's tokens TokenIdx-1 and
// TokenIdx, and what its step says about it.
type Sample struct {
	ReqIdx     int     `json:"req_idx"`
	ReqID      string  `json:"server_req_id"`
	TokenIdx   int     `json:"token_idx"`
	ITLMs      float64 `json:"itl_ms"`
	PrevStepID uint64  `json:"prev_step_id"`
	CurrStepID uint64  `json:"curr_step_id"`

	// Set by Classify from the step that produced token TokenIdx.
	DecodeRows     int     `json:"decode_rows"`
	PromptRows     int     `json:"prompt_rows"`
	NumPromptIDs   int     `json:"num_prompt_ids"`
	PendingPrompts int     `json:"pending_prompts"`
	GraphOrEager   string  `json:"graph_or_eager"`
	GPUMs          float64 `json:"gpu_ms"`
	WallMs         float64 `json:"wall_ms"`
	GraphCaptureMs float64 `json:"graph_capture_ms"`
	HostNonGPUMs   float64 `json:"host_non_gpu_ms"`
	ClientExcessMs float64 `json:"client_excess_ms"`
	TotalExcessMs  float64 `json:"total_excess_ms"`
	// Excess splits the time above the baseline among the causes that
	// could explain it; Factors says which causes are present at all.
	Excess  map[string]float64 `json:"excess_components,omitempty"`
	Cause   string             `json:"primary_cause"`
	Factors map[string]bool    `json:"factors,omitempty"`
}

// Classify sets every sample's step fields and primary cause from steps,
// with baselineMs the pure-decode step time. A sample's neighbouring gaps
// are the adjacent samples of the same request.
func Classify(samples []Sample, steps map[uint64]Step, baselineMs float64) {
	for i := range samples {
		s := &samples[i]
		prev, next := s.ITLMs, s.ITLMs
		if i > 0 && samples[i-1].ReqID == s.ReqID && samples[i-1].ReqIdx == s.ReqIdx {
			prev = samples[i-1].ITLMs
		}
		if i+1 < len(samples) && samples[i+1].ReqID == s.ReqID && samples[i+1].ReqIdx == s.ReqIdx {
			next = samples[i+1].ITLMs
		}
		st, ok := steps[s.CurrStepID]
		if !ok || s.CurrStepID == 0 {
			s.Cause = Unjoined
			continue
		}
		classify(s, st, baselineMs, prev, next)
	}
}

func classify(s *Sample, st Step, baselineMs, prevITLMs, nextITLMs float64) {
	s.DecodeRows, s.PromptRows = st.DecodeRows, st.PromptRows
	s.NumPromptIDs, s.PendingPrompts = len(st.PromptIDs), st.PendingPrompts
	s.GraphOrEager, s.GPUMs, s.WallMs = st.GraphOrEager, st.GPUMs, st.WallMs
	s.GraphCaptureMs = st.HostPhases.GraphCaptureUs / 1e3
	s.HostNonGPUMs = max(0, st.WallMs-st.GPUMs-s.GraphCaptureMs)
	s.ClientExcessMs = max(0, s.ITLMs-st.WallMs)
	s.TotalExcessMs = max(0, s.ITLMs-baselineMs)

	burst := st.PromptRows > 0 && (len(st.PromptIDs) > 1 || st.PendingPrompts > 1)
	captured := st.GraphOrEager == "graph_capture" || s.GraphCaptureMs >= 1.0
	chunked := prevITLMs < 2.0 || nextITLMs < 2.0
	hostMs := s.HostNonGPUMs + s.ClientExcessMs
	switch {
	case s.HostNonGPUMs >= 4.5:
		s.Cause = HostStall
	case captured && (st.PromptRows == 0 || s.GraphCaptureMs >= st.GPUMs-baselineMs):
		s.Cause = GraphCapture
	case st.PromptRows > 0 && burst:
		s.Cause = BurstAdmission
	case st.PromptRows > 0:
		s.Cause = SinglePrompt
	case chunked:
		s.Cause = ClientChunking
	case hostMs >= 0.8:
		s.Cause = HostStall
	case st.GPUMs >= baselineMs+0.25:
		s.Cause = GPUClockDip
	default:
		s.Cause = HostStall
	}

	gpuExcess := max(0, st.GPUMs-baselineMs)
	pick := func(ok bool, v float64) float64 {
		if ok {
			return v
		}
		return 0
	}
	s.Excess = map[string]float64{
		"H1_burst_prefill_gpu_ms": pick(st.PromptRows > 0 && burst, gpuExcess),
		"H2_single_prompt_gpu_ms": pick(st.PromptRows > 0 && !burst, gpuExcess),
		"H3_graph_capture_ms":     s.GraphCaptureMs,
		"H4_host_and_ipc_ms":      pick(!chunked, hostMs),
		"H5_gpu_clock_dip_ms":     pick(st.PromptRows == 0, gpuExcess),
		"H6_sse_chunking_ms":      pick(chunked, hostMs),
	}
	s.Factors = map[string]bool{
		"any_prompt_rows_H1_H2":      st.PromptRows > 0,
		"H1_burst_or_wave_prefill":   burst,
		"H2_mixed_step_prompt_cost":  st.PromptRows > 0,
		"H3_graph_capture_or_miss":   captured,
		"H4_host_or_sse_stall":       hostMs >= 0.8,
		"H5_gpu_clock_power_scaling": st.PromptRows == 0 && st.GPUMs >= baselineMs+0.25,
		"H6_sse_multi_token_chunk":   chunked,
	}
}

// Quantile returns the q-quantile of v by linear interpolation between
// closest ranks.
func Quantile(v []float64, q float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := slices.Clone(v)
	slices.Sort(s)
	pos := q * float64(len(s)-1)
	lo, hi := int(math.Floor(pos)), int(math.Ceil(pos))
	frac := pos - float64(lo)
	return s[lo]*(1-frac) + s[hi]*frac
}

// tailMs is the ITL a sample's tail membership is decided on: rounded to
// the microsecond, as lane 58's script rounded it before taking
// quantiles. Without the rounding, ties at the threshold move a sample or
// three in or out of a tail.
func tailMs(s Sample) float64 { return math.RoundToEven(s.ITLMs*1e3) / 1e3 }

// Tail returns the q-quantile of the samples' ITLs and the samples at or
// above it.
func Tail(samples []Sample, q float64) (float64, []Sample) {
	v := make([]float64, len(samples))
	for i, s := range samples {
		v[i] = tailMs(s)
	}
	t := Quantile(v, q)
	var tail []Sample
	for _, s := range samples {
		if tailMs(s) >= t {
			tail = append(tail, s)
		}
	}
	return t, tail
}

// A Breakdown attributes one tail. Percentages are of Count, except
// ExcessSharePct, which is of the summed excess components.
type Breakdown struct {
	Count              int                `json:"count"`
	MeanITLMs          float64            `json:"mean_itl_ms"`
	MedianITLMs        float64            `json:"median_itl_ms"`
	PrimaryCounts      map[string]int     `json:"primary_counts"`
	PrimarySharePct    map[string]float64 `json:"primary_share_pct"`
	ExcessSharePct     map[string]float64 `json:"excess_ms_share_pct"`
	FactorIncidencePct map[string]float64 `json:"factor_incidence_pct"`
	Worst              []Sample           `json:"top_5_worst_samples"`
}

// An Attribution is the tail attribution of one servebench point, in the
// schema of lane 58's itl_attribution.json "attribution" objects.
type Attribution struct {
	Concurrency       int       `json:"concurrency"`
	Samples           int       `json:"total_itl_samples"`
	BaselineMs        float64   `json:"baseline_pure_decode_ms"`
	P50               float64   `json:"itl_p50_ms"`
	P95               float64   `json:"itl_p95_ms"`
	P99               float64   `json:"itl_p99_ms"`
	P999              float64   `json:"itl_p999_ms"`
	Max               float64   `json:"itl_max_ms"`
	WithPromptRowsPct float64   `json:"overall_samples_with_prompt_rows_pct"`
	AboveP95          Breakdown `json:"tail_above_p95"`
	AboveP99          Breakdown `json:"tail_above_p99"`
}

// Summarize attributes classified samples.
func Summarize(samples []Sample, baselineMs float64, concurrency int) (*Attribution, error) {
	if len(samples) == 0 {
		return nil, errors.New("no ITL samples")
	}
	v := make([]float64, len(samples))
	prompt := 0
	for i, s := range samples {
		v[i] = tailMs(s)
		if s.Factors["any_prompt_rows_H1_H2"] {
			prompt++
		}
	}
	a := &Attribution{
		Concurrency: concurrency, Samples: len(samples), BaselineMs: baselineMs,
		P50: Quantile(v, 0.50), P95: Quantile(v, 0.95), P99: Quantile(v, 0.99), P999: Quantile(v, 0.999),
		Max:               slices.Max(v),
		WithPromptRowsPct: 100 * float64(prompt) / float64(len(samples)),
	}
	_, p95 := Tail(samples, 0.95)
	_, p99 := Tail(samples, 0.99)
	a.AboveP95, a.AboveP99 = breakdown(p95), breakdown(p99)
	return a, nil
}

func breakdown(tail []Sample) Breakdown {
	b := Breakdown{Count: len(tail), PrimaryCounts: map[string]int{}, PrimarySharePct: map[string]float64{},
		ExcessSharePct: map[string]float64{}, FactorIncidencePct: map[string]float64{}}
	if len(tail) == 0 {
		return b
	}
	n := float64(len(tail))
	v := make([]float64, len(tail))
	excess := map[string]float64{}
	factors := map[string]int{}
	var total float64
	for i, s := range tail {
		v[i] = tailMs(s)
		b.MeanITLMs += tailMs(s) / n
		b.PrimaryCounts[s.Cause]++
		for k, on := range s.Factors {
			if on {
				factors[k]++
			}
		}
		for k, x := range s.Excess {
			excess[k] += x
			total += x
		}
	}
	b.MedianITLMs = Quantile(v, 0.5)
	for c, k := range b.PrimaryCounts {
		b.PrimarySharePct[c] = 100 * float64(k) / n
	}
	for f, k := range factors {
		b.FactorIncidencePct[f] = 100 * float64(k) / n
	}
	for k, x := range excess {
		if total > 0 && x > 0 {
			b.ExcessSharePct[k] = 100 * x / total
		}
	}
	worst := slices.Clone(tail)
	sort.SliceStable(worst, func(i, j int) bool { return worst[i].ITLMs > worst[j].ITLMs })
	for _, s := range worst[:min(5, len(worst))] {
		s.Excess = nil
		b.Worst = append(b.Worst, s)
	}
	return b
}

// A Request is the part of a servebench request the join reads.
type Request struct {
	Error        string    `json:"error"`
	ServerReqID  string    `json:"server_req_id"`
	ITL          []float64 `json:"itl_s"`
	TokenStepIDs []uint64  `json:"token_step_ids"`
}

// Join returns the ITL samples of requests, skipping failed ones. Gap j of
// a request lies between its tokens j and j+1, so it was ended by the
// step of token j+1.
func Join(requests []Request) []Sample {
	var out []Sample
	for i, r := range requests {
		if r.Error != "" {
			continue
		}
		for j, itl := range r.ITL {
			s := Sample{ReqIdx: i, ReqID: r.ServerReqID, TokenIdx: j + 1, ITLMs: itl * 1e3}
			if j < len(r.TokenStepIDs) {
				s.PrevStepID = r.TokenStepIDs[j]
			}
			if j+1 < len(r.TokenStepIDs) {
				s.CurrStepID = r.TokenStepIDs[j+1]
			}
			out = append(out, s)
		}
	}
	return out
}
