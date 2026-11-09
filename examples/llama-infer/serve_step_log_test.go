//go:build !tpu

package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// itlSampleAttribution joins one inter-token latency sample (between token_idx
// m-1 at prevStepID and token_idx m at currStepID) to the server step log.
type itlSampleAttribution struct {
	ReqID          string   `json:"req_id"`
	TokenIdx       int      `json:"token_idx"`
	PrevStepID     uint64   `json:"prev_step_id"`
	CurrStepID     uint64   `json:"curr_step_id"`
	ITLMs          float64  `json:"itl_ms"`
	StepWallMs     float64  `json:"step_wall_ms"`
	StepGPUMs      float64  `json:"step_gpu_ms"`
	DecodeRows     int      `json:"decode_rows"`
	PromptRows     int      `json:"prompt_rows"`
	PendingPrompts int      `json:"pending_prompts"`
	PromptIDs      []string `json:"prompt_ids,omitempty"`
	GraphOrEager   string   `json:"graph_or_eager"`
	GraphCaptureMs float64  `json:"graph_capture_ms"`
	HostNonGPUMs   float64  `json:"host_non_gpu_ms"`
	ClientExcessMs float64  `json:"client_excess_ms"`
	PrimaryCause   string   `json:"primary_cause"`
}

func medianFloat64(xs []float64) float64 {
	if len(xs) == 0 {
		return 11.0
	}
	s := slices.Clone(xs)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return 0.5 * (s[n/2-1] + s[n/2])
}

// attributeITLSamples joins a slice of ITL samples to a map of serveStepRecords
// and summarizes the cause breakdown above a given quantile (e.g. 0.95 or 0.99).
// Its decision rules match the offline analyzer script
// /Users/tmc/tmp/lib-wt-llama-megakernel/20261108-lane-58-itl-attribution/analyze_itl_attribution.py
// (analyze_ours_point).
func attributeITLSamples(samples []itlSampleAttribution, steps map[uint64]serveStepRecord, concurrency int, quantile float64) (thresholdMs float64, tail []itlSampleAttribution, causeShares map[string]float64) {
	causeShares = map[string]float64{}
	if len(samples) == 0 {
		return 0, nil, causeShares
	}

	var pureDecodeGPUMs []float64
	for _, st := range steps {
		if st.PromptRows == 0 && (concurrency <= 0 || st.DecodeRows == concurrency) && st.GraphOrEager == "graph_hit" && st.GPUMs > 0 {
			pureDecodeGPUMs = append(pureDecodeGPUMs, st.GPUMs)
		}
	}
	baselineDecodeMs := medianFloat64(pureDecodeGPUMs)

	vals := make([]float64, len(samples))
	for i := range samples {
		s := &samples[i]
		prevITLMs := s.ITLMs
		if i > 0 && samples[i-1].ReqID == s.ReqID {
			prevITLMs = samples[i-1].ITLMs
		}
		nextITLMs := s.ITLMs
		if i+1 < len(samples) && samples[i+1].ReqID == s.ReqID {
			nextITLMs = samples[i+1].ITLMs
		}

		if st, ok := steps[s.CurrStepID]; ok && s.CurrStepID != 0 {
			s.StepWallMs = st.WallMs
			s.StepGPUMs = st.GPUMs
			s.DecodeRows = st.DecodeRows
			s.PromptRows = st.PromptRows
			s.PendingPrompts = st.PendingPrompts
			s.PromptIDs = st.PromptIDs
			s.GraphOrEager = st.GraphOrEager
			s.GraphCaptureMs = st.HostPhases.GraphCaptureUs / 1e3
			s.HostNonGPUMs = max(0, st.WallMs-st.GPUMs-s.GraphCaptureMs)
			s.ClientExcessMs = max(0, s.ITLMs-st.WallMs)

			isBurstWave := st.PromptRows > 0 && (len(st.PromptIDs) > 1 || st.PendingPrompts > 1)
			switch {
			case s.HostNonGPUMs >= 4.5:
				s.PrimaryCause = "H4_host_or_ipc_stall"
			case (st.GraphOrEager == "graph_capture" || s.GraphCaptureMs >= 1.0) && (st.PromptRows == 0 || s.GraphCaptureMs >= (st.GPUMs-baselineDecodeMs)):
				s.PrimaryCause = "H3_cuda_graph_miss_or_capture"
			case st.PromptRows > 0 && isBurstWave:
				s.PrimaryCause = "H1_burst_admission_prefill"
			case st.PromptRows > 0:
				s.PrimaryCause = "H2_single_prompt_mixed_cost"
			case prevITLMs < 2.0 || nextITLMs < 2.0:
				s.PrimaryCause = "H6_client_sse_chunking"
			case (s.HostNonGPUMs + s.ClientExcessMs) >= 0.8:
				s.PrimaryCause = "H4_host_or_ipc_stall"
			case st.GPUMs >= baselineDecodeMs+0.25:
				s.PrimaryCause = "H5_gpu_clock_power_dip"
			default:
				s.PrimaryCause = "H4_host_or_ipc_stall"
			}
		} else {
			s.PrimaryCause = "unjoined"
		}
		vals[i] = s.ITLMs
	}
	slices.Sort(vals)
	pos := quantile * float64(len(vals)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	frac := pos - float64(lo)
	thresholdMs = vals[lo]*(1-frac) + vals[hi]*frac

	for _, s := range samples {
		if s.ITLMs >= thresholdMs {
			tail = append(tail, s)
			causeShares[s.PrimaryCause]++
		}
	}
	if len(tail) > 0 {
		inv := 1.0 / float64(len(tail))
		for k, v := range causeShares {
			causeShares[k] = v * inv
		}
	}
	return thresholdMs, tail, causeShares
}

func TestServeStepLoggerOffByDefault(t *testing.T) {
	l, err := newServeStepLogger("")
	if err != nil {
		t.Fatalf("newServeStepLogger: %v", err)
	}
	if l != nil {
		t.Fatalf("expected nil logger when path is empty, got %+v", l)
	}
}

func runMeasuredMixedStepSeries(t *testing.T, logFile string, stepHook func(stepID uint64)) ([]itlSampleAttribution, map[uint64]serveStepRecord) {
	t.Helper()
	l, err := newServeStepLogger(logFile)
	if err != nil {
		t.Fatalf("newServeStepLogger: %v", err)
	}
	const simulatedGPUMs = 10.8
	var samples []itlSampleAttribution
	for i := 1; i <= 100; i++ {
		stepID := l.nextStepID()
		t0 := time.Now()
		stepHook(stepID)
		measuredHostDelayMs := float64(time.Since(t0).Nanoseconds()) / 1e6
		wallMs := simulatedGPUMs + 0.1 + measuredHostDelayMs
		startNs := t0.UnixNano()
		endNs := startNs + int64(wallMs*1e6)

		rec := serveStepRecord{
			StepID:          stepID,
			WallStartUnixNs: startNs,
			WallEndUnixNs:   endNs,
			WallMs:          wallMs,
			GPUMs:           simulatedGPUMs,
			DecodeRows:      16,
			PromptRows:      368,
			PaddedRows:      384,
			OutputRows:      17,
			SingleRows:      16,
			HasTiles:        true,
			PromptIDs:       []string{"chatcmpl-1"},
			GraphOrEager:    "graph_hit",
			LaunchCount:     1,
		}
		l.finishStep(&rec)
		if i > 1 {
			samples = append(samples, itlSampleAttribution{
				ReqID:      "req-1",
				TokenIdx:   i - 1,
				PrevStepID: stepID - 1,
				CurrStepID: stepID,
				ITLMs:      rec.WallMs,
			})
		}
	}
	if err := l.close(); err != nil {
		t.Fatalf("close step logger: %v", err)
	}

	f, err := os.Open(logFile)
	if err != nil {
		t.Fatalf("open step log: %v", err)
	}
	defer f.Close()
	diskSteps := map[uint64]serveStepRecord{}
	sc := bufio.NewScanner(f)
	count := 0
	var prevStepID uint64
	for sc.Scan() {
		var r serveStepRecord
		if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
			t.Fatalf("unmarshal line %d: %v", count+1, err)
		}
		if r.StepID <= prevStepID {
			t.Fatalf("out-of-order step_id at line %d: got %d after %d", count+1, r.StepID, prevStepID)
		}
		prevStepID = r.StepID
		diskSteps[r.StepID] = r
		count++
	}
	if count != 100 {
		t.Fatalf("expected 100 JSONL lines on disk, got %d", count)
	}
	return samples, diskSteps
}

func TestServeStepLoggerPositiveAndNegativeControls(t *testing.T) {
	// 1. Positive control: a real 15 ms host sleep on step 50 is measured via
	// time.Since(t0), written to disk, read back, and classified strictly from
	// measured (wall_ms - gpu_ms >= 4.5) without any InjectedSleepMs label.
	posFile := filepath.Join(t.TempDir(), "pos.steps.jsonl")
	samples, diskSteps := runMeasuredMixedStepSeries(t, posFile, func(stepID uint64) {
		if stepID == 50 {
			time.Sleep(15 * time.Millisecond)
		}
	})
	_, tail, shares := attributeITLSamples(samples, diskSteps, 16, 0.99)
	if len(tail) != 1 {
		t.Fatalf("expected 1 sample in p99 tail, got %d (%+v)", len(tail), tail)
	}
	if tail[0].CurrStepID != 50 {
		t.Fatalf("positive control step mismatch: got step %d, want 50", tail[0].CurrStepID)
	}
	if gotStall := tail[0].StepWallMs - tail[0].StepGPUMs; gotStall < 14.0 {
		t.Fatalf("expected measured wall_ms - gpu_ms >= 14.0 ms on step 50, got %.3f ms", gotStall)
	}
	if shares["H4_host_or_ipc_stall"] != 1.0 {
		t.Fatalf("positive control failed: expected p99 tail 100%% attributed to H4_host_or_ipc_stall from measured wall_ms - gpu_ms, got %v", shares)
	}

	// 2. Mutant check: a hook that does NOT actually sleep produces wall_ms - gpu_ms < 2 ms
	// and must NOT be classified as H4_host_or_ipc_stall.
	mutantFile := filepath.Join(t.TempDir(), "mutant.steps.jsonl")
	mutSamples, mutSteps := runMeasuredMixedStepSeries(t, mutantFile, func(stepID uint64) {
		// No-op mutant: does not call time.Sleep.
	})
	_, _, mutShares := attributeITLSamples(mutSamples, mutSteps, 16, 0.99)
	if mutShares["H4_host_or_ipc_stall"] != 0 {
		t.Fatalf("no-sleep mutant should have 0%% H4_host_or_ipc_stall share on mixed steps, got %v", mutShares)
	}

	// 3. Negative control: 100 decode-only steps (prompt_rows == 0) must attribute 0% to prompt rows (H1/H2).
	decodeSteps := map[uint64]serveStepRecord{}
	var decodeSamples []itlSampleAttribution
	for i := 1; i <= 100; i++ {
		id := uint64(i)
		wallMs := 10.8 + float64(i%5)*0.05
		rec := serveStepRecord{
			StepID:          id,
			WallStartUnixNs: int64(i) * 11_000_000,
			WallEndUnixNs:   int64(i)*11_000_000 + int64(wallMs*1e6),
			WallMs:          wallMs,
			GPUMs:           wallMs - 0.1,
			DecodeRows:      16,
			PromptRows:      0,
			PaddedRows:      16,
			OutputRows:      16,
			SingleRows:      16,
			GraphOrEager:    "graph_hit",
			LaunchCount:     1,
		}
		decodeSteps[id] = rec
		if i > 1 {
			decodeSamples = append(decodeSamples, itlSampleAttribution{
				ReqID:      "req-decode",
				TokenIdx:   i - 1,
				PrevStepID: id - 1,
				CurrStepID: id,
				ITLMs:      wallMs,
			})
		}
	}
	_, _, decodeShares := attributeITLSamples(decodeSamples, decodeSteps, 16, 0.99)
	if got := decodeShares["H1_burst_admission_prefill"] + decodeShares["H2_single_prompt_mixed_cost"]; got != 0 {
		t.Fatalf("negative control failed: expected 0%% prompt-row share on decode-only run, got %v", got)
	}
}

// TestAttributeITLSamplesRecordedFixture verifies attributeITLSamples on 51
// full byte-for-byte verbatim JSONL lines from L4 run
// /Users/tmc/tmp/lib-wt-llama-megakernel/20261108-lane-58-itl-attribution/logs/poisson-var-ours-1.steps.jsonl
// (including decode_req_ids, emitted_tokens, and prompt_parts):
// 48 pure-decode steps (step_id 5..47, 362..366, wall_ms 10.86..11.33 ms)
// followed by 3 recorded tail steps:
//   - step_id 68:  graph_capture (wall_ms 14.30 ms, graph_capture_us 3264.4 us) -> H3_cuda_graph_miss_or_capture
//   - step_id 675: single-prompt mixed step (wall_ms 16.07 ms, prompt_rows 261) -> H2_single_prompt_mixed_cost
//   - step_id 4466: multi-prompt burst mixed step (wall_ms 20.94 ms, prompt_rows 463, 2 prompts) -> H1_burst_admission_prefill
//
// The 50 itlSampleAttribution test inputs below are synthesized from each
// step's wall_ms (ITLMs: ordered[i].WallMs), chaining consecutive elements of
// the 51-step slice rather than recorded client-side SSE ITLs.
func TestAttributeITLSamplesRecordedFixture(t *testing.T) {
	const recordedStepsJSONL = `{"step_id":5,"wall_start_unix_ns":1794188879266364267,"wall_end_unix_ns":1794188879277694314,"wall_ms":11.330047,"gpu_ms":11.222047,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":68.542,"pack_us":63.431,"h2d_us":15.895,"launch_us":8.701,"sync_wait_us":6.912,"d2h_us":11191.735,"detok_us":22.695},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":4,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":3,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":2,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":2,"token_id":323,"admission_step_id":3}]}
{"step_id":6,"wall_start_unix_ns":1794188879277744718,"wall_end_unix_ns":1794188879288979742,"wall_ms":11.235024,"gpu_ms":11.142271,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":50.404,"pack_us":63.565,"h2d_us":20.397,"launch_us":12.101,"sync_wait_us":6.826,"d2h_us":11102.795,"detok_us":5.354},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":5,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":4,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":3,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":3,"token_id":279,"admission_step_id":3}]}
{"step_id":7,"wall_start_unix_ns":1794188879289021620,"wall_end_unix_ns":1794188879300206092,"wall_ms":11.184472,"gpu_ms":11.107999,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":41.878,"pack_us":50.64,"h2d_us":15.614,"launch_us":8.5,"sync_wait_us":7.276,"d2h_us":11078.099,"detok_us":6.121},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":6,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":5,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":4,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":4,"token_id":315,"admission_step_id":3}]}
{"step_id":8,"wall_start_unix_ns":1794188879300248535,"wall_end_unix_ns":1794188879311379023,"wall_ms":11.130488,"gpu_ms":11.051808,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":42.443,"pack_us":53.158,"h2d_us":19.354,"launch_us":11.706,"sync_wait_us":6.855,"d2h_us":11013.343,"detok_us":5.484},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":7,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":6,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":5,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":5,"token_id":279,"admission_step_id":3}]}
{"step_id":9,"wall_start_unix_ns":1794188879311429858,"wall_end_unix_ns":1794188879322518156,"wall_ms":11.088298,"gpu_ms":11.002335,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":50.835,"pack_us":58.248,"h2d_us":20.622,"launch_us":10.488,"sync_wait_us":6.806,"d2h_us":10964.843,"detok_us":5.293},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":8,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":7,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":6,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":6,"token_id":323,"admission_step_id":3}]}
{"step_id":10,"wall_start_unix_ns":1794188879322556572,"wall_end_unix_ns":1794188879333574812,"wall_ms":11.01824,"gpu_ms":10.900287,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":38.416,"pack_us":69.596,"h2d_us":21.28,"launch_us":9.637,"sync_wait_us":7.064,"d2h_us":10862.654,"detok_us":6.036},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":9,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":8,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":7,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":7,"token_id":279,"admission_step_id":3}]}
{"step_id":11,"wall_start_unix_ns":1794188879333647827,"wall_end_unix_ns":1794188879344660558,"wall_ms":11.012731,"gpu_ms":10.896672,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":73.015,"pack_us":46.124,"h2d_us":14.583,"launch_us":7.785,"sync_wait_us":45.253,"d2h_us":10866.383,"detok_us":6.552},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":10,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":9,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":8,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":8,"token_id":315,"admission_step_id":3}]}
{"step_id":12,"wall_start_unix_ns":1794188879344702977,"wall_end_unix_ns":1794188879355656994,"wall_ms":10.954017,"gpu_ms":10.882176,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":42.419,"pack_us":44.669,"h2d_us":25.994,"launch_us":9.326,"sync_wait_us":6.922,"d2h_us":10839.815,"detok_us":5.261},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":11,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":10,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":9,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":9,"token_id":279,"admission_step_id":3}]}
{"step_id":13,"wall_start_unix_ns":1794188879355709146,"wall_end_unix_ns":1794188879366651639,"wall_ms":10.942493,"gpu_ms":10.853664,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":52.152,"pack_us":55.764,"h2d_us":16.725,"launch_us":8.611,"sync_wait_us":7.158,"d2h_us":10821.416,"detok_us":4.628},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":12,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":11,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":10,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":10,"token_id":323,"admission_step_id":3}]}
{"step_id":14,"wall_start_unix_ns":1794188879366689472,"wall_end_unix_ns":1794188879377678387,"wall_ms":10.988915,"gpu_ms":10.848128,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":37.833,"pack_us":63.737,"h2d_us":24.273,"launch_us":12.081,"sync_wait_us":6.57,"d2h_us":10803.392,"detok_us":5.785},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":13,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":12,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":11,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":11,"token_id":279,"admission_step_id":3}]}
{"step_id":15,"wall_start_unix_ns":1794188879377719269,"wall_end_unix_ns":1794188879388672595,"wall_ms":10.953326,"gpu_ms":10.847583,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":40.882,"pack_us":64.006,"h2d_us":18.13,"launch_us":10.687,"sync_wait_us":6.862,"d2h_us":10813.546,"detok_us":7.335},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":14,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":13,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":12,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":12,"token_id":315,"admission_step_id":3}]}
{"step_id":16,"wall_start_unix_ns":1794188879388716233,"wall_end_unix_ns":1794188879399626749,"wall_ms":10.910516,"gpu_ms":10.84928,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":43.638,"pack_us":35.967,"h2d_us":29.407,"launch_us":11.27,"sync_wait_us":6.584,"d2h_us":10802.329,"detok_us":4.435},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":15,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":14,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":13,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":13,"token_id":279,"admission_step_id":3}]}
{"step_id":17,"wall_start_unix_ns":1794188879399663745,"wall_end_unix_ns":1794188879410595501,"wall_ms":10.931756,"gpu_ms":10.83952,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":36.996,"pack_us":49.611,"h2d_us":15.555,"launch_us":10.474,"sync_wait_us":6.835,"d2h_us":10806.615,"detok_us":23.705},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":16,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":15,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":14,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":14,"token_id":323,"admission_step_id":3}]}
{"step_id":18,"wall_start_unix_ns":1794188879410639874,"wall_end_unix_ns":1794188879421523652,"wall_ms":10.883778,"gpu_ms":10.823391,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":44.373,"pack_us":37.596,"h2d_us":14.757,"launch_us":7.654,"sync_wait_us":6.09,"d2h_us":10796.253,"detok_us":4.468},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":17,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":16,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":15,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":15,"token_id":279,"admission_step_id":3}]}
{"step_id":19,"wall_start_unix_ns":1794188879421557241,"wall_end_unix_ns":1794188879432457807,"wall_ms":10.900566,"gpu_ms":10.829088,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":33.589,"pack_us":46.684,"h2d_us":14.454,"launch_us":7.217,"sync_wait_us":7.206,"d2h_us":10801.04,"detok_us":5.208},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":18,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":17,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":16,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":16,"token_id":315,"admission_step_id":3}]}
{"step_id":20,"wall_start_unix_ns":1794188879432494889,"wall_end_unix_ns":1794188879443418541,"wall_ms":10.923652,"gpu_ms":10.835359,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":37.082,"pack_us":59.33,"h2d_us":19.493,"launch_us":17.166,"sync_wait_us":6.594,"d2h_us":10789.272,"detok_us":4.901},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":19,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":18,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":17,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":17,"token_id":279,"admission_step_id":3}]}
{"step_id":21,"wall_start_unix_ns":1794188879443466161,"wall_end_unix_ns":1794188879454386048,"wall_ms":10.919887,"gpu_ms":10.831456,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":47.62,"pack_us":59.359,"h2d_us":20.209,"launch_us":10.3,"sync_wait_us":7.017,"d2h_us":10793.844,"detok_us":5.519},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":20,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":19,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":18,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":18,"token_id":323,"admission_step_id":3}]}
{"step_id":22,"wall_start_unix_ns":1794188879454451813,"wall_end_unix_ns":1794188879465331086,"wall_ms":10.879273,"gpu_ms":10.827712,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":65.765,"pack_us":30.125,"h2d_us":15.168,"launch_us":7.613,"sync_wait_us":6.874,"d2h_us":10799.331,"detok_us":3.778},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":21,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":20,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":19,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":19,"token_id":279,"admission_step_id":3}]}
{"step_id":23,"wall_start_unix_ns":1794188879465365591,"wall_end_unix_ns":1794188879476272727,"wall_ms":10.907136,"gpu_ms":10.836416,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":34.505,"pack_us":45.645,"h2d_us":14.125,"launch_us":8.069,"sync_wait_us":7.371,"d2h_us":10807.882,"detok_us":4.712},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":22,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":21,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":20,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":20,"token_id":315,"admission_step_id":3}]}
{"step_id":24,"wall_start_unix_ns":1794188879476312393,"wall_end_unix_ns":1794188879487242908,"wall_ms":10.930515,"gpu_ms":10.844384,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":39.666,"pack_us":60.329,"h2d_us":19.37,"launch_us":10.376,"sync_wait_us":6.45,"d2h_us":10806.149,"detok_us":4.78},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":23,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":22,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":21,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":21,"token_id":279,"admission_step_id":3}]}
{"step_id":25,"wall_start_unix_ns":1794188879487282500,"wall_end_unix_ns":1794188879498258082,"wall_ms":10.975582,"gpu_ms":10.844256,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":39.592,"pack_us":54.993,"h2d_us":20.451,"launch_us":10.269,"sync_wait_us":6.386,"d2h_us":10807.69,"detok_us":4.445},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":24,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":23,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":22,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":22,"token_id":323,"admission_step_id":3}]}
{"step_id":26,"wall_start_unix_ns":1794188879498302164,"wall_end_unix_ns":1794188879509199107,"wall_ms":10.896943,"gpu_ms":10.840255,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":44.082,"pack_us":31.495,"h2d_us":17.579,"launch_us":10.645,"sync_wait_us":6.476,"d2h_us":10806.663,"detok_us":4.549},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":25,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":24,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":23,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":23,"token_id":279,"admission_step_id":3}]}
{"step_id":27,"wall_start_unix_ns":1794188879509234217,"wall_end_unix_ns":1794188879520169871,"wall_ms":10.935654,"gpu_ms":10.840255,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":35.11,"pack_us":55.239,"h2d_us":13.568,"launch_us":7.339,"sync_wait_us":6.773,"d2h_us":10813.93,"detok_us":21.685},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":26,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":25,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":24,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":24,"token_id":315,"admission_step_id":3}]}
{"step_id":28,"wall_start_unix_ns":1794188879520212109,"wall_end_unix_ns":1794188879531116896,"wall_ms":10.904787,"gpu_ms":10.846559,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":42.238,"pack_us":33.995,"h2d_us":18.537,"launch_us":9.698,"sync_wait_us":6.506,"d2h_us":10812.358,"detok_us":3.967},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":27,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":26,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":25,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":25,"token_id":279,"admission_step_id":3}]}
{"step_id":29,"wall_start_unix_ns":1794188879531153854,"wall_end_unix_ns":1794188879542054229,"wall_ms":10.900375,"gpu_ms":10.827679,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":36.958,"pack_us":50.732,"h2d_us":14.652,"launch_us":7.532,"sync_wait_us":6.234,"d2h_us":10801.591,"detok_us":4.187},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":28,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":27,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":26,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":26,"token_id":323,"admission_step_id":3}]}
{"step_id":30,"wall_start_unix_ns":1794188879542096641,"wall_end_unix_ns":1794188879553040346,"wall_ms":10.943705,"gpu_ms":10.841088,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":42.412,"pack_us":60.92,"h2d_us":20.982,"launch_us":9.978,"sync_wait_us":7.352,"d2h_us":10800.377,"detok_us":7.139},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":29,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":28,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":27,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":27,"token_id":279,"admission_step_id":3}]}
{"step_id":31,"wall_start_unix_ns":1794188879553090201,"wall_end_unix_ns":1794188879564097319,"wall_ms":11.007118,"gpu_ms":10.845984,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":49.855,"pack_us":76.848,"h2d_us":16.102,"launch_us":9.55,"sync_wait_us":60.446,"d2h_us":10812.814,"detok_us":5.963},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":30,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":29,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":28,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":28,"token_id":315,"admission_step_id":3}]}
{"step_id":32,"wall_start_unix_ns":1794188879564140997,"wall_end_unix_ns":1794188879575017339,"wall_ms":10.876342,"gpu_ms":10.816736,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":43.678,"pack_us":35.294,"h2d_us":15.997,"launch_us":8.479,"sync_wait_us":5.852,"d2h_us":10787.561,"detok_us":4.643},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":31,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":30,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":29,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":29,"token_id":279,"admission_step_id":3}]}
{"step_id":33,"wall_start_unix_ns":1794188879575053683,"wall_end_unix_ns":1794188879585988538,"wall_ms":10.934855,"gpu_ms":10.82608,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":36.344,"pack_us":68.411,"h2d_us":16.58,"launch_us":8.124,"sync_wait_us":6.414,"d2h_us":10796.762,"detok_us":4.887},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":32,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":31,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":30,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":30,"token_id":323,"admission_step_id":3}]}
{"step_id":34,"wall_start_unix_ns":1794188879586034099,"wall_end_unix_ns":1794188879596906990,"wall_ms":10.872891,"gpu_ms":10.824095,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":45.561,"pack_us":26.553,"h2d_us":11.635,"launch_us":7.296,"sync_wait_us":6.585,"d2h_us":10799.137,"detok_us":4.409},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":33,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":32,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":31,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":31,"token_id":279,"admission_step_id":3}]}
{"step_id":35,"wall_start_unix_ns":1794188879596943419,"wall_end_unix_ns":1794188879607845176,"wall_ms":10.901757,"gpu_ms":10.824576,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":36.429,"pack_us":41.623,"h2d_us":14.885,"launch_us":7.678,"sync_wait_us":6.432,"d2h_us":10797.488,"detok_us":17.627},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":34,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":33,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":32,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":32,"token_id":315,"admission_step_id":3}]}
{"step_id":36,"wall_start_unix_ns":1794188879607882077,"wall_end_unix_ns":1794188879618744567,"wall_ms":10.86249,"gpu_ms":10.813535,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":36.901,"pack_us":27.324,"h2d_us":12.481,"launch_us":7.51,"sync_wait_us":6.735,"d2h_us":10787.799,"detok_us":4.227},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":35,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":34,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":33,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":33,"token_id":279,"admission_step_id":3}]}
{"step_id":37,"wall_start_unix_ns":1794188879618789911,"wall_end_unix_ns":1794188879629708512,"wall_ms":10.918601,"gpu_ms":10.845472,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":45.344,"pack_us":47.068,"h2d_us":14.775,"launch_us":7.615,"sync_wait_us":6.861,"d2h_us":10813.513,"detok_us":5.999},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":36,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":35,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":34,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":34,"token_id":323,"admission_step_id":3}]}
{"step_id":38,"wall_start_unix_ns":1794188879629758794,"wall_end_unix_ns":1794188879640693801,"wall_ms":10.935007,"gpu_ms":10.846559,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":50.282,"pack_us":58.87,"h2d_us":17.857,"launch_us":9.286,"sync_wait_us":7.617,"d2h_us":10808.041,"detok_us":6.43},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":37,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":36,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":35,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":35,"token_id":279,"admission_step_id":3}]}
{"step_id":39,"wall_start_unix_ns":1794188879640741681,"wall_end_unix_ns":1794188879651738885,"wall_ms":10.997204,"gpu_ms":10.850751,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":47.88,"pack_us":69.019,"h2d_us":19.719,"launch_us":10.392,"sync_wait_us":6.686,"d2h_us":10813.761,"detok_us":6.276},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":38,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":37,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":36,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":36,"token_id":315,"admission_step_id":3}]}
{"step_id":40,"wall_start_unix_ns":1794188879651792072,"wall_end_unix_ns":1794188879662699268,"wall_ms":10.907196,"gpu_ms":10.829919,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":53.187,"pack_us":53.941,"h2d_us":17.286,"launch_us":9.513,"sync_wait_us":6.976,"d2h_us":10799.093,"detok_us":4.036},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":39,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":38,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":37,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":37,"token_id":279,"admission_step_id":3}]}
{"step_id":41,"wall_start_unix_ns":1794188879662730959,"wall_end_unix_ns":1794188879673666648,"wall_ms":10.935689,"gpu_ms":10.846143,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":31.691,"pack_us":63.358,"h2d_us":13.066,"launch_us":7.031,"sync_wait_us":6.991,"d2h_us":10819.3,"detok_us":5.604},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":40,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":39,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":38,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":38,"token_id":323,"admission_step_id":3}]}
{"step_id":42,"wall_start_unix_ns":1794188879673718368,"wall_end_unix_ns":1794188879684663121,"wall_ms":10.944753,"gpu_ms":10.841055,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":51.72,"pack_us":74.307,"h2d_us":16.025,"launch_us":8.753,"sync_wait_us":6.886,"d2h_us":10807.251,"detok_us":6.49},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":41,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":40,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":39,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":39,"token_id":279,"admission_step_id":3}]}
{"step_id":43,"wall_start_unix_ns":1794188879684711817,"wall_end_unix_ns":1794188879695679658,"wall_ms":10.967841,"gpu_ms":10.864383,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":48.696,"pack_us":55.913,"h2d_us":19.527,"launch_us":10.653,"sync_wait_us":7.245,"d2h_us":10822.886,"detok_us":8.49},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":42,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":41,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":40,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":40,"token_id":315,"admission_step_id":3}]}
{"step_id":44,"wall_start_unix_ns":1794188879695731056,"wall_end_unix_ns":1794188879706710637,"wall_ms":10.979581,"gpu_ms":10.847904,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":51.398,"pack_us":81.402,"h2d_us":17.817,"launch_us":9.069,"sync_wait_us":6.82,"d2h_us":10812.559,"detok_us":5.627},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":43,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":42,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":41,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":41,"token_id":279,"admission_step_id":3}]}
{"step_id":45,"wall_start_unix_ns":1794188879706753578,"wall_end_unix_ns":1794188879717716259,"wall_ms":10.962681,"gpu_ms":10.83456,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":42.941,"pack_us":60.221,"h2d_us":15.822,"launch_us":8.37,"sync_wait_us":46.2,"d2h_us":10804.84,"detok_us":5.721},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":44,"token_id":279,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":43,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":42,"token_id":539,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":42,"token_id":323,"admission_step_id":3}]}
{"step_id":46,"wall_start_unix_ns":1794188879717765135,"wall_end_unix_ns":1794188879728665244,"wall_ms":10.900109,"gpu_ms":10.836,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":48.876,"pack_us":38.775,"h2d_us":15.702,"launch_us":9.269,"sync_wait_us":6.93,"d2h_us":10803.888,"detok_us":5.12},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":45,"token_id":842,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":44,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":43,"token_id":279,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":43,"token_id":279,"admission_step_id":3}]}
{"step_id":47,"wall_start_unix_ns":1794188879728705114,"wall_end_unix_ns":1794188879739624362,"wall_ms":10.919248,"gpu_ms":10.838368,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879183552678","chatcmpl-1794188879183905173","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":39.87,"pack_us":58.036,"h2d_us":16.17,"launch_us":8.146,"sync_wait_us":6.591,"d2h_us":10801.584,"detok_us":4.713},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":46,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879183552678","token_idx":45,"token_id":323,"admission_step_id":2},{"req_id":"chatcmpl-1794188879183905173","token_idx":44,"token_id":374,"admission_step_id":2},{"req_id":"chatcmpl-1794188879184058216","token_idx":44,"token_id":315,"admission_step_id":3}]}
{"step_id":362,"wall_start_unix_ns":1794188883165711071,"wall_end_unix_ns":1794188883176896054,"wall_ms":11.184983,"gpu_ms":11.070495,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188880932912729","chatcmpl-1794188881831673218","chatcmpl-1794188883027738509","chatcmpl-1794188883136178797"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":50.309,"pack_us":91.393,"h2d_us":13.272,"launch_us":9.168,"sync_wait_us":6.699,"d2h_us":11044.318,"detok_us":4.356},"emitted_tokens":[{"req_id":"chatcmpl-1794188880932912729","token_idx":205,"token_id":1176,"admission_step_id":157},{"req_id":"chatcmpl-1794188881831673218","token_idx":120,"token_id":279,"admission_step_id":242},{"req_id":"chatcmpl-1794188883027738509","token_idx":10,"token_id":279,"admission_step_id":352},{"req_id":"chatcmpl-1794188883136178797","token_idx":1,"token_id":323,"admission_step_id":361}]}
{"step_id":363,"wall_start_unix_ns":1794188883176929219,"wall_end_unix_ns":1794188883188185410,"wall_ms":11.256191,"gpu_ms":11.16512,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188880932912729","chatcmpl-1794188881831673218","chatcmpl-1794188883027738509","chatcmpl-1794188883136178797"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":33.165,"pack_us":53.147,"h2d_us":11.021,"launch_us":7.073,"sync_wait_us":6.661,"d2h_us":11141.193,"detok_us":20.318},"emitted_tokens":[{"req_id":"chatcmpl-1794188880932912729","token_idx":206,"token_id":1716,"admission_step_id":157},{"req_id":"chatcmpl-1794188881831673218","token_idx":121,"token_id":323,"admission_step_id":242},{"req_id":"chatcmpl-1794188883027738509","token_idx":11,"token_id":1716,"admission_step_id":352},{"req_id":"chatcmpl-1794188883136178797","token_idx":2,"token_id":1917,"admission_step_id":361}]}
{"step_id":364,"wall_start_unix_ns":1794188883188224496,"wall_end_unix_ns":1794188883199499638,"wall_ms":11.275142,"gpu_ms":11.169631,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188880932912729","chatcmpl-1794188881831673218","chatcmpl-1794188883027738509","chatcmpl-1794188883136178797"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":39.086,"pack_us":81.62,"h2d_us":14.235,"launch_us":8.278,"sync_wait_us":6.993,"d2h_us":11142.1,"detok_us":4.616},"emitted_tokens":[{"req_id":"chatcmpl-1794188880932912729","token_idx":207,"token_id":1176,"admission_step_id":157},{"req_id":"chatcmpl-1794188881831673218","token_idx":122,"token_id":279,"admission_step_id":242},{"req_id":"chatcmpl-1794188883027738509","token_idx":12,"token_id":279,"admission_step_id":352},{"req_id":"chatcmpl-1794188883136178797","token_idx":3,"token_id":304,"admission_step_id":361}]}
{"step_id":365,"wall_start_unix_ns":1794188883199534300,"wall_end_unix_ns":1794188883210729014,"wall_ms":11.194714,"gpu_ms":11.102208,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188880932912729","chatcmpl-1794188881831673218","chatcmpl-1794188883027738509","chatcmpl-1794188883136178797"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":34.662,"pack_us":51.692,"h2d_us":10.988,"launch_us":7.174,"sync_wait_us":6.694,"d2h_us":11078.138,"detok_us":5.756},"emitted_tokens":[{"req_id":"chatcmpl-1794188880932912729","token_idx":208,"token_id":1716,"admission_step_id":157},{"req_id":"chatcmpl-1794188881831673218","token_idx":123,"token_id":315,"admission_step_id":242},{"req_id":"chatcmpl-1794188883027738509","token_idx":13,"token_id":1716,"admission_step_id":352},{"req_id":"chatcmpl-1794188883136178797","token_idx":4,"token_id":279,"admission_step_id":361}]}
{"step_id":366,"wall_start_unix_ns":1794188883210784520,"wall_end_unix_ns":1794188883221949892,"wall_ms":11.165372,"gpu_ms":11.081695,"decode_rows":4,"prompt_rows":0,"padded_rows":4,"output_rows":4,"single_rows":4,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188880932912729","chatcmpl-1794188881831673218","chatcmpl-1794188883027738509","chatcmpl-1794188883136178797"],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":55.506,"pack_us":59.816,"h2d_us":14.237,"launch_us":8.34,"sync_wait_us":6.79,"d2h_us":11055.198,"detok_us":4.813},"emitted_tokens":[{"req_id":"chatcmpl-1794188880932912729","token_idx":209,"token_id":1176,"admission_step_id":157},{"req_id":"chatcmpl-1794188881831673218","token_idx":124,"token_id":279,"admission_step_id":242},{"req_id":"chatcmpl-1794188883027738509","token_idx":14,"token_id":279,"admission_step_id":352},{"req_id":"chatcmpl-1794188883136178797","token_idx":5,"token_id":1162,"admission_step_id":361}]}
{"step_id":68,"wall_start_unix_ns":1794188879957256507,"wall_end_unix_ns":1794188879971556001,"wall_ms":14.299494,"gpu_ms":10.908991,"decode_rows":2,"prompt_rows":0,"padded_rows":2,"output_rows":2,"single_rows":2,"has_tiles":false,"pending_prompts":0,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188879183484662","chatcmpl-1794188879184058216"],"graph_or_eager":"graph_capture","launch_count":164,"host_phases":{"scheduler_us":44.952,"pack_us":91.411,"graph_capture_us":3264.424,"h2d_us":22.69,"launch_us":256.382,"sync_wait_us":7.101,"d2h_us":10619.467,"detok_us":3.83},"emitted_tokens":[{"req_id":"chatcmpl-1794188879183484662","token_idx":67,"token_id":315,"admission_step_id":1},{"req_id":"chatcmpl-1794188879184058216","token_idx":65,"token_id":279,"admission_step_id":3}]}
{"step_id":675,"wall_start_unix_ns":1794188886702919722,"wall_end_unix_ns":1794188886718986640,"wall_ms":16.066918,"gpu_ms":15.97136,"decode_rows":3,"prompt_rows":261,"padded_rows":288,"output_rows":4,"single_rows":4,"has_tiles":true,"pending_prompts":1,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188884488659611","chatcmpl-1794188885562667596","chatcmpl-1794188886532989634"],"prompt_ids":["chatcmpl-1794188886696839635"],"prompt_parts":[{"req_id":"chatcmpl-1794188886696839635","prompt_len":261,"start_pos":0,"rows":261,"first_chunk":true,"finished":true,"queued_wait_us":4.959}],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":59.911,"pack_us":54.282,"h2d_us":19.373,"launch_us":126.994,"sync_wait_us":7.442,"d2h_us":15818.893,"detok_us":5.23},"emitted_tokens":[{"req_id":"chatcmpl-1794188886696839635","token_idx":0,"token_id":279,"admission_step_id":675},{"req_id":"chatcmpl-1794188884488659611","token_idx":197,"token_id":315,"admission_step_id":478},{"req_id":"chatcmpl-1794188885562667596","token_idx":101,"token_id":311,"admission_step_id":574},{"req_id":"chatcmpl-1794188886532989634","token_idx":14,"token_id":315,"admission_step_id":661}]}
{"step_id":4466,"wall_start_unix_ns":1794188929628589181,"wall_end_unix_ns":1794188929649530914,"wall_ms":20.941733,"gpu_ms":20.756288,"decode_rows":2,"prompt_rows":463,"padded_rows":480,"output_rows":4,"single_rows":2,"has_tiles":true,"pending_prompts":2,"pending_rows_after":0,"decode_req_ids":["chatcmpl-1794188929607997704","chatcmpl-1794188929608023164"],"prompt_ids":["chatcmpl-1794188929608052174","chatcmpl-1794188929608253741"],"prompt_parts":[{"req_id":"chatcmpl-1794188929608052174","prompt_len":213,"start_pos":0,"rows":213,"first_chunk":true,"finished":true,"queued_wait_us":20361.175},{"req_id":"chatcmpl-1794188929608253741","prompt_len":250,"start_pos":0,"rows":250,"first_chunk":true,"finished":true,"queued_wait_us":20283.121}],"graph_or_eager":"graph_hit","launch_count":1,"host_phases":{"scheduler_us":91.226,"pack_us":83.196,"h2d_us":21.273,"launch_us":137.411,"sync_wait_us":58.612,"d2h_us":20590.689,"detok_us":5.8149999999999995},"emitted_tokens":[{"req_id":"chatcmpl-1794188929608052174","token_idx":0,"token_id":832,"admission_step_id":4466},{"req_id":"chatcmpl-1794188929608253741","token_idx":0,"token_id":315,"admission_step_id":4466},{"req_id":"chatcmpl-1794188929607997704","token_idx":1,"token_id":279,"admission_step_id":4465},{"req_id":"chatcmpl-1794188929608023164","token_idx":1,"token_id":1917,"admission_step_id":4465}]}`

	steps := map[uint64]serveStepRecord{}
	var ordered []serveStepRecord
	for line := range strings.SplitSeq(recordedStepsJSONL, "\n") {
		var r serveStepRecord
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatalf("unmarshal fixture step: %v", err)
		}
		steps[r.StepID] = r
		ordered = append(ordered, r)
	}
	if len(ordered) != 51 {
		t.Fatalf("expected 51 recorded steps, got %d", len(ordered))
	}

	var samples []itlSampleAttribution
	for i := 1; i < len(ordered); i++ {
		samples = append(samples, itlSampleAttribution{
			ReqID:      "chatcmpl-active",
			TokenIdx:   i,
			PrevStepID: ordered[i-1].StepID,
			CurrStepID: ordered[i].StepID,
			ITLMs:      ordered[i].WallMs,
		})
	}
	if len(samples) != 50 {
		t.Fatalf("expected 50 ITL samples, got %d", len(samples))
	}

	for _, r := range ordered {
		if len(r.DecodeReqIDs) == 0 || len(r.EmittedTokens) == 0 {
			t.Fatalf("step %d missing verbatim decode_req_ids or emitted_tokens", r.StepID)
		}
	}

	thresh95, tail95, shares95 := attributeITLSamples(samples, steps, 4, 0.95)
	if thresh95 <= 10.91 {
		t.Fatalf("expected non-vacuous p95 threshold > 10.91 ms, got %.4f ms", thresh95)
	}
	if len(tail95) != 3 {
		t.Fatalf("expected len(tail95) == 3, got %d (thresh95=%.4f, tail=%+v)", len(tail95), thresh95, tail95)
	}
	for _, wantCause := range []string{"H3_cuda_graph_miss_or_capture", "H2_single_prompt_mixed_cost", "H1_burst_admission_prefill"} {
		if math.Abs(shares95[wantCause]-1.0/3.0) > 1e-6 {
			t.Fatalf("expected share 1/3 for %s in fixture tail, got %v", wantCause, shares95)
		}
	}

	// Verify an "eager" pure-decode step (PromptRows == 0, GraphCaptureUs == 0,
	// HostNonGPUMs = 3.39 ms < 4.5 ms) is classified as H4_host_or_ipc_stall and
	// NOT misclassified as H3_cuda_graph_miss_or_capture (which would happen if
	// the H3 check tested st.GraphOrEager != "graph_hit" instead of == "graph_capture").
	eagerPureStep := ordered[48] // copy step 68 (PromptRows == 0)
	if eagerPureStep.StepID != 68 || eagerPureStep.PromptRows != 0 {
		t.Fatalf("unexpected ordered[48]: step_id=%d prompt_rows=%d", eagerPureStep.StepID, eagerPureStep.PromptRows)
	}
	eagerPureStep.StepID = 9998
	eagerPureStep.GraphOrEager = "eager"
	eagerPureStep.HostPhases.GraphCaptureUs = 0
	steps[eagerPureStep.StepID] = eagerPureStep
	_, eagerPureTail, _ := attributeITLSamples([]itlSampleAttribution{{
		ReqID:      "chatcmpl-eager-pure",
		TokenIdx:   1,
		PrevStepID: 5,
		CurrStepID: 9998,
		ITLMs:      eagerPureStep.WallMs,
	}}, steps, 4, 0.50)
	if len(eagerPureTail) != 1 || eagerPureTail[0].PrimaryCause != "H4_host_or_ipc_stall" {
		t.Fatalf("eager pure-decode step without graph capture misclassified: got %+v, want H4_host_or_ipc_stall", eagerPureTail)
	}

	// Also verify an unjoined sample (CurrStepID == 0) is classified as "unjoined".
	_, unjoinedTail, _ := attributeITLSamples([]itlSampleAttribution{{
		ReqID:      "chatcmpl-unjoined",
		TokenIdx:   1,
		PrevStepID: 0,
		CurrStepID: 0,
		ITLMs:      25.0,
	}}, steps, 4, 0.50)
	if len(unjoinedTail) != 1 || unjoinedTail[0].PrimaryCause != "unjoined" {
		t.Fatalf("unjoined sample (CurrStepID==0) misclassified: got %+v, want unjoined", unjoinedTail)
	}
}

func TestStopFilterTokenStepIDsAndPartialUTF8(t *testing.T) {
	// 1. Multi-token held stop prefix ("b", "x", "z" against stop="bxy") releases all 3 step IDs on token 3.
	f := newStopFilter([]string{"bxy"})
	if out, steps, adm, stopped := f.writeToken(continuousbatch.Token{ID: 1, Text: "b", StepID: 10, AdmissionStepID: 7}); out != "" || steps != nil || adm != 0 || stopped {
		t.Fatalf("token 1: got out=%q steps=%v adm=%d stopped=%v, want held", out, steps, adm, stopped)
	}
	if out, steps, adm, stopped := f.writeToken(continuousbatch.Token{ID: 2, Text: "x", StepID: 11}); out != "" || steps != nil || adm != 0 || stopped {
		t.Fatalf("token 2: got out=%q steps=%v adm=%d stopped=%v, want held", out, steps, adm, stopped)
	}
	out, steps, adm, stopped := f.writeToken(continuousbatch.Token{ID: 3, Text: "z", StepID: 12})
	if out != "bxz" || !slices.Equal(steps, []uint64{10, 11, 12}) || adm != 7 || stopped {
		t.Fatalf("token 3 release: got out=%q steps=%v adm=%d stopped=%v, want bxz [10 11 12] adm=7", out, steps, adm, stopped)
	}

	// 2. Multi-token held stop prefix flushed at end of generation ("b", "x" against stop="bxy").
	f2 := newStopFilter([]string{"bxy"})
	_, _, _, _ = f2.writeToken(continuousbatch.Token{ID: 1, Text: "b", StepID: 20, AdmissionStepID: 18})
	_, _, _, _ = f2.writeToken(continuousbatch.Token{ID: 2, Text: "x", StepID: 21})
	flushed, flushedSteps, flushedAdm := f2.flushTokens()
	if flushed != "bx" || !slices.Equal(flushedSteps, []uint64{20, 21}) || flushedAdm != 18 {
		t.Fatalf("flushTokens: got out=%q steps=%v adm=%d, want bx [20 21] 18", flushed, flushedSteps, flushedAdm)
	}

	// 3. Partial multi-byte UTF-8 rune split across two tokens ("\xf0\x9f" + "\x98\x80" = "😀").
	f3 := newStopFilter(nil)
	if out, steps, _, _ := f3.writeToken(continuousbatch.Token{ID: 1, Text: "\xf0\x9f", StepID: 30, AdmissionStepID: 29}); out != "" || steps != nil {
		t.Fatalf("partial UTF-8 lead bytes should be held, got out=%q steps=%v", out, steps)
	}
	out, steps, adm, _ = f3.writeToken(continuousbatch.Token{ID: 2, Text: "\x98\x80", StepID: 31})
	if out != "😀" || !slices.Equal(steps, []uint64{30, 31}) || adm != 29 {
		t.Fatalf("completed UTF-8 rune: got out=%q steps=%v adm=%d, want 😀 [30 31] 29", out, steps, adm)
	}

	// 4. End-to-end SSE stream test through handleV1ChatCompletions.
	tb := &tokenSeqBackend{
		tokens: []continuousbatch.Token{
			{ID: 1, Text: "b", StepID: 100, AdmissionStepID: 95},
			{ID: 2, Text: "x", StepID: 101},
			{ID: 3, Text: "z", StepID: 102},
			{ID: 4, Text: "\xf0\x9f", StepID: 103},
			{ID: 5, Text: "\x98\x80", StepID: 104},
		},
	}
	srv := NewTelemetryServer(&ModelEngine{}, Config{Name: "test"})
	sched, err := continuousbatch.New(tb, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = sched.Close() })
	srv.continuous = sched

	reqBody := `{"prompt":"p","max_tokens":5,"stream":true,"stop":["bxy"]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(reqBody))
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, req)
	if w.Code != http.StatusOK {
		t.Fatalf("status %d: %s", w.Code, w.Body.String())
	}

	var gotStepIDs []uint64
	var gotAdm uint64
	var gotText strings.Builder
	sc := bufio.NewScanner(strings.NewReader(w.Body.String()))
	for sc.Scan() {
		data, ok := strings.CutPrefix(sc.Text(), "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var chunk ChatCompletionChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			t.Fatalf("unmarshal chunk %q: %v", data, err)
		}
		if chunk.AdmissionStepID != 0 && gotAdm == 0 {
			gotAdm = chunk.AdmissionStepID
		}
		for _, ch := range chunk.Choices {
			if ch.Text != nil && *ch.Text != "" {
				gotText.WriteString(*ch.Text)
				gotStepIDs = append(gotStepIDs, chunk.TokenStepIDs...)
			}
		}
	}
	if gotText.String() != "bxz😀" {
		t.Fatalf("stream text = %q, want %q", gotText.String(), "bxz😀")
	}
	wantAll := []uint64{100, 101, 102, 103, 104}
	if !slices.Equal(gotStepIDs, wantAll) {
		t.Fatalf("stream TokenStepIDs = %v, want %v", gotStepIDs, wantAll)
	}
	if gotAdm != 95 {
		t.Fatalf("stream AdmissionStepID = %d, want 95", gotAdm)
	}
}

type tokenSeqBackend struct {
	tokens []continuousbatch.Token
}

func (b *tokenSeqBackend) step(state *continuousbatch.State) continuousbatch.Result {
	idx := state.Generated
	if idx >= len(b.tokens) {
		return continuousbatch.Result{Done: true}
	}
	return continuousbatch.Result{
		Token: b.tokens[idx],
		Done:  idx+1 >= len(b.tokens),
	}
}

func (b *tokenSeqBackend) Prefill(_ context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	r := b.step(state)
	return r.Token, r.Err
}

func (b *tokenSeqBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	out := make([]continuousbatch.Result, len(requests))
	for i, req := range requests {
		out[i] = b.step(req.State)
	}
	return out
}

func (b *tokenSeqBackend) DecodeBatch(_ context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	out := make([]continuousbatch.Result, len(states))
	for i, st := range states {
		out[i] = b.step(st)
	}
	return out
}

func (*tokenSeqBackend) Release(*continuousbatch.State) {}
func (*tokenSeqBackend) Close()                         {}

// A staged replacement can name the live file through another spelling. A
// rejected update must preserve both its last-good snapshot and existing data.
func TestStepLogAliasFailedWarmingKeepsRecords(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "step.jsonl")
	original := []byte("existing step record\n")
	if err := os.WriteFile(path, original, 0600); err != nil {
		t.Fatal(err)
	}
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.step_log_path": path}, Transition: func(ctx context.Context, prev, next *servesettings.Snapshot, activate func()) error {
		staged, err := newServeStepLogger(next.Tracing.StepLogPath)
		if err != nil {
			return err
		}
		if staged != nil {
			defer staged.close()
		}
		return errors.New("synthetic graph warming failure")
	}})
	if err != nil {
		t.Fatal(err)
	}
	before := m.Snapshot()
	for _, alias := range []string{" " + path + " ", filepath.Join(dir, "alias.jsonl")} {
		if strings.TrimSpace(alias) != path {
			if err := os.Symlink(path, alias); err != nil {
				t.Fatal(err)
			}
		}
		result := m.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "failed-alias", Values: map[string]any{"serve.step_log_path": alias}})
		if result.ACK || m.Snapshot() != before {
			t.Fatalf("rejected alias activated: %+v", result)
		}
		got, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != string(original) {
			t.Fatalf("failed preparation changed live records: %q", got)
		}
	}
}
