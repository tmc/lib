package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/egraph/autotune"
	"github.com/tmc/lib/nvidia/x/egraph/qualify"
)

func TestTokenFlightTrajectorySimulation(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:            "sm_121a",
		HiddenDim:       256,
		IntermDim:       512,
		Layers:          4,
		PageSize:        4,
		TotalKVPages:    128,
		HBMPageCapacity: 16,
		C2CPageCapacity: 32,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	iters, err := srv.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}
	if len(iters) != 24 {
		t.Fatalf("len(iters) = %d, want 24", len(iters))
	}

	prompt := "Trace live CUgraphExec hot-swaps across speculative buckets M=1..8."
	rep, err := SimulateTokenFlightAcrossTrajectory(context.Background(), srv, prompt, iters)
	if err != nil {
		t.Fatalf("SimulateTokenFlightAcrossTrajectory: %v", err)
	}

	if rep.Arch != "sm_121a" {
		t.Errorf("rep.Arch = %q, want sm_121a", rep.Arch)
	}
	if rep.Prompt != prompt {
		t.Errorf("rep.Prompt = %q, want %q", rep.Prompt, prompt)
	}
	if rep.TotalSteps != 24 || len(rep.Steps) != 24 {
		t.Fatalf("TotalSteps=%d len(Steps)=%d, want 24", rep.TotalSteps, len(rep.Steps))
	}
	if rep.TotalHotSwaps != 14 {
		t.Fatalf("TotalHotSwaps = %d, want 14", rep.TotalHotSwaps)
	}
	if rep.FinalTokensPerSec <= 4.0*rep.InitialTokensPerSec {
		t.Fatalf("FinalTokensPerSec (%.1f) <= 4 * InitialTokensPerSec (%.1f)",
			rep.FinalTokensPerSec, rep.InitialTokensPerSec)
	}
	if rep.Steps[0].StepTPOTMs != 31.4 {
		t.Errorf("step #00 StepTPOTMs = %.2f, want 31.40", rep.Steps[0].StepTPOTMs)
	}
	if rep.Steps[23].StepTPOTMs != 5.19 {
		t.Errorf("step #23 StepTPOTMs = %.2f, want 5.19", rep.Steps[23].StepTPOTMs)
	}
	if rep.Steps[0].InstantTokensPerSec != 31.8 {
		t.Errorf("step #00 InstantTokensPerSec = %.1f, want 31.8", rep.Steps[0].InstantTokensPerSec)
	}
	if rep.Steps[23].InstantTokensPerSec != 192.6 {
		t.Errorf("step #23 InstantTokensPerSec = %.1f, want 192.6", rep.Steps[23].InstantTokensPerSec)
	}

	var observedBucketProgression []int
	var countedHotSwaps int
	prevSpeedup := 0.0
	prevEpoch := 1

	for i, st := range rep.Steps {
		if st.StepIndex != i {
			t.Errorf("step %d: StepIndex = %d, want %d", i, st.StepIndex, i)
		}
		if st.CandidateIteration != i {
			t.Errorf("step %d: CandidateIteration = %d, want %d", i, st.CandidateIteration, i)
		}
		if st.ChampionSpeedup < prevSpeedup {
			t.Fatalf("step %d: non-monotonic ChampionSpeedup %.2f < previous %.2f",
				i, st.ChampionSpeedup, prevSpeedup)
		}
		prevSpeedup = st.ChampionSpeedup

		if st.GraphExecEpoch < prevEpoch {
			t.Fatalf("step %d: non-monotonic GraphExecEpoch %d < previous %d",
				i, st.GraphExecEpoch, prevEpoch)
		}
		prevEpoch = st.GraphExecEpoch

		if st.HotSwapped {
			countedHotSwaps++
		}

		wantBucket := 1
		switch {
		case i >= 18:
			wantBucket = 8
		case i >= 9:
			wantBucket = 4
		case i >= 4:
			wantBucket = 2
		}
		if st.ActiveBucketM != wantBucket {
			t.Fatalf("step %d: ActiveBucketM = %d, want %d", i, st.ActiveBucketM, wantBucket)
		}
		if len(observedBucketProgression) == 0 || observedBucketProgression[len(observedBucketProgression)-1] != st.ActiveBucketM {
			observedBucketProgression = append(observedBucketProgression, st.ActiveBucketM)
		}

		if i > 0 && st.RadixPrefixHitTokens <= 0 {
			t.Errorf("step %d: RadixPrefixHitTokens = %d, want > 0 on shared prefix", i, st.RadixPrefixHitTokens)
		}
		if strings.TrimSpace(st.EmittedTokenText) == "" {
			t.Errorf("step %d: empty EmittedTokenText", i)
		}
		if !strings.HasSuffix(st.CumulativeText, st.EmittedTokenText) {
			t.Errorf("step %d: CumulativeText does not end with EmittedTokenText %q", i, st.EmittedTokenText)
		}
	}

	if countedHotSwaps != 14 {
		t.Fatalf("counted hot swaps in steps = %d, want 14", countedHotSwaps)
	}
	wantProgression := []int{1, 2, 4, 8}
	if !slices.Equal(observedBucketProgression, wantProgression) {
		t.Fatalf("ActiveBucketM progression = %v, want %v", observedBucketProgression, wantProgression)
	}
	if rep.Steps[23].GraphExecEpoch != 15 {
		t.Errorf("final GraphExecEpoch = %d, want 15", rep.Steps[23].GraphExecEpoch)
	}
}

func TestTokenFlightHTTPEndpoint(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	// 1. GET /v1/flight/tokens?prompt=...
	getReq := httptest.NewRequest(http.MethodGet, "/v1/flight/tokens?prompt=Custom+GET+flight+prompt", nil)
	getRec := httptest.NewRecorder()
	srv.handleTokenFlight(getRec, getReq)
	if getRec.Code != http.StatusOK {
		t.Fatalf("GET /v1/flight/tokens status = %d, want 200 (body=%s)", getRec.Code, getRec.Body.String())
	}
	var getRep TokenFlightReport
	if err := json.NewDecoder(getRec.Body).Decode(&getRep); err != nil {
		t.Fatalf("decode GET TokenFlightReport: %v", err)
	}
	if getRep.Prompt != "Custom GET flight prompt" {
		t.Errorf("GET report Prompt = %q, want %q", getRep.Prompt, "Custom GET flight prompt")
	}
	if getRep.TotalSteps != 24 || len(getRep.Steps) != 24 {
		t.Fatalf("GET TotalSteps=%d len(Steps)=%d, want 24", getRep.TotalSteps, len(getRep.Steps))
	}
	if getRep.TotalHotSwaps != 14 {
		t.Fatalf("GET TotalHotSwaps = %d, want 14", getRep.TotalHotSwaps)
	}

	// 2. POST /v1/flight/tokens with JSON body
	postBody, _ := json.Marshal(map[string]string{
		"prompt": "Custom POST JSON flight prompt",
	})
	postReq := httptest.NewRequest(http.MethodPost, "/v1/flight/tokens", bytes.NewReader(postBody))
	postRec := httptest.NewRecorder()
	srv.handleTokenFlight(postRec, postReq)
	if postRec.Code != http.StatusOK {
		t.Fatalf("POST /v1/flight/tokens status = %d, want 200", postRec.Code)
	}
	var postRep TokenFlightReport
	if err := json.NewDecoder(postRec.Body).Decode(&postRep); err != nil {
		t.Fatalf("decode POST TokenFlightReport: %v", err)
	}
	if postRep.Prompt != "Custom POST JSON flight prompt" {
		t.Errorf("POST report Prompt = %q, want %q", postRep.Prompt, "Custom POST JSON flight prompt")
	}
	if postRep.FinalTokensPerSec <= 4.0*postRep.InitialTokensPerSec {
		t.Errorf("POST FinalTokensPerSec (%.1f) <= 4 * InitialTokensPerSec (%.1f)",
			postRep.FinalTokensPerSec, postRep.InitialTokensPerSec)
	}

	// 3. DELETE /v1/flight/tokens -> 405 Method Not Allowed
	delReq := httptest.NewRequest(http.MethodDelete, "/v1/flight/tokens", nil)
	delRec := httptest.NewRecorder()
	srv.handleTokenFlight(delRec, delReq)
	if delRec.Code != http.StatusMethodNotAllowed {
		t.Errorf("DELETE /v1/flight/tokens status = %d, want 405", delRec.Code)
	}
}

func TestFlightTraceJSONMergesIKETTrack(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	ts := httptest.NewServer(srv)
	defer ts.Close()

	// Record a CUPTI PC-sampling stall event on the server's telemetry recorder.
	srv.telemetry.RecordPCStallAttribution("s0_rmsnorm", time.Time{}, 120, 40, 20, 180)
	var wantNoTraceBuf bytes.Buffer
	if err := srv.telemetry.ExportChromeTraceJSON(&wantNoTraceBuf); err != nil {
		t.Fatalf("ExportChromeTraceJSON: %v", err)
	}
	wantNoTraceBytes := wantNoTraceBuf.Bytes()

	// 1. No-trace GET /v1/flight/trace.json must be byte-identical to ExportChromeTraceJSON.
	resp0, err := ts.Client().Get(ts.URL + "/v1/flight/trace.json")
	if err != nil {
		t.Fatalf("GET /v1/flight/trace.json (no trace): %v", err)
	}
	gotNoTraceBytes, err := io.ReadAll(resp0.Body)
	resp0.Body.Close()
	if err != nil {
		t.Fatalf("read no-trace body: %v", err)
	}
	if !bytes.Equal(gotNoTraceBytes, wantNoTraceBytes) {
		t.Fatalf("no-trace /v1/flight/trace.json is not byte-identical to ExportChromeTraceJSON:\ngot:\n%s\nwant:\n%s",
			gotNoTraceBytes, wantNoTraceBytes)
	}

	var baseDoc autotune.ChromeTraceDocument
	if err := json.Unmarshal(wantNoTraceBytes, &baseDoc); err != nil {
		t.Fatalf("unmarshal baseDoc: %v", err)
	}

	// 2. Attach a captured *iket.Trace with ClockCalibration and verify "IKET Stages" track + calibrated timestamps.
	trace := &iket.Trace{
		Meta:        &iket.Meta{Version: iket.Version},
		StringTable: []string{"s0_rmsnorm", "s1_swiglu_gemv"},
		LocationTable: []iket.Location{
			{SMID: 0, TPCID: 0, GPCID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
			{SMID: 0, TPCID: 0, GPCID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 1},
		},
		Launches: []iket.Launch{
			{
				ContextID:  1,
				GridID:     7,
				KernelName: "cross_layer_m1_mega",
				GridDimX:   1,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  64,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{
						RangeID:        0,
						RangeNameIdx:   0,
						RangeScope:     iket.ScopeIntraWarp,
						RangeType:      iket.RangeStartEnd,
						StartTs:        101_000,
						EndTs:          103_000,
						InternalEvents: []iket.InternalEvent{},
						WarpLocIdxs:    []int{0},
					},
					{
						RangeID:        1,
						RangeNameIdx:   1,
						RangeScope:     iket.ScopeIntraWarp,
						RangeType:      iket.RangeStartEnd,
						StartTs:        103_500,
						EndTs:          107_500,
						InternalEvents: []iket.InternalEvent{},
						WarpLocIdxs:    []int{1},
					},
				},
				Markers:       []iket.Marker{},
				WarpLifetimes: []iket.WarpLifetime{},
			},
		},
	}
	cal := iket.ClockCalibration{
		Rank:         0,
		HostBaseNs:   500_000,
		DeviceBaseNs: 100_000,
		Scale:        2.0,
	}
	srv.SetIKETTraceWithCalibration(trace, cal, 0)

	resp1, err := ts.Client().Get(ts.URL + "/v1/flight/trace.json")
	if err != nil {
		t.Fatalf("GET /v1/flight/trace.json (with trace): %v", err)
	}
	mergedBytes, err := io.ReadAll(resp1.Body)
	resp1.Body.Close()
	if err != nil {
		t.Fatalf("read merged trace body: %v", err)
	}
	var mergedDoc autotune.ChromeTraceDocument
	if err := json.Unmarshal(mergedBytes, &mergedDoc); err != nil {
		t.Fatalf("unmarshal mergedDoc: %v", err)
	}

	// Host/CUPTI events prefix must match baseDoc.TraceEvents byte-for-byte when marshaled.
	if len(mergedDoc.TraceEvents) != len(baseDoc.TraceEvents)+3 {
		t.Fatalf("len(mergedDoc.TraceEvents) = %d, want %d (base %d + 1 track meta + 2 IKET slices)",
			len(mergedDoc.TraceEvents), len(baseDoc.TraceEvents)+3, len(baseDoc.TraceEvents))
	}
	gotHostJSON, _ := json.Marshal(mergedDoc.TraceEvents[:len(baseDoc.TraceEvents)])
	wantHostJSON, _ := json.Marshal(baseDoc.TraceEvents)
	if !bytes.Equal(gotHostJSON, wantHostJSON) {
		t.Fatalf("host/CUPTI prefix events mutated after merging IKET track:\ngot:  %s\nwant: %s",
			gotHostJSON, wantHostJSON)
	}

	// Verify the named Perfetto track metadata event ("IKET Stages").
	metaEv := mergedDoc.TraceEvents[len(baseDoc.TraceEvents)]
	if metaEv.Ph != "M" || metaEv.Name != "thread_name" || metaEv.Args["name"] != PerfettoIKETTrackName {
		t.Fatalf("unexpected Perfetto track metadata event: %+v", metaEv)
	}

	// Verify calibrated stage slices:
	// Range 0: StartTs=101,000 -> 500,000 + (1,000 * 2.0) = 502,000 ns (502.0 us),
	//          EndTs=103,000   -> 500,000 + (3,000 * 2.0) = 506,000 ns, dur = 4,000 ns (4.0 us).
	// Range 1: StartTs=103,500 -> 500,000 + (3,500 * 2.0) = 507,000 ns (507.0 us),
	//          EndTs=107,500   -> 500,000 + (7,500 * 2.0) = 515,000 ns, dur = 8,000 ns (8.0 us).
	slice0 := mergedDoc.TraceEvents[len(baseDoc.TraceEvents)+1]
	slice1 := mergedDoc.TraceEvents[len(baseDoc.TraceEvents)+2]

	if slice0.Name != "s0_rmsnorm" || slice0.Cat != "iket.stage" || slice0.Tid != metaEv.Tid || slice0.Args["track"] != PerfettoIKETTrackName {
		t.Fatalf("unexpected slice0: %+v", slice0)
	}
	if math.Abs(slice0.Ts-502.0) > 1e-6 || math.Abs(slice0.Dur-4.0) > 1e-6 {
		t.Fatalf("slice0 Ts=%.3f Dur=%.3f, want Ts=502.000 Dur=4.000", slice0.Ts, slice0.Dur)
	}
	if slice1.Name != "s1_swiglu_gemv" || slice1.Cat != "iket.stage" || slice1.Tid != metaEv.Tid || slice1.Args["track"] != PerfettoIKETTrackName {
		t.Fatalf("unexpected slice1: %+v", slice1)
	}
	if math.Abs(slice1.Ts-507.0) > 1e-6 || math.Abs(slice1.Dur-8.0) > 1e-6 {
		t.Fatalf("slice1 Ts=%.3f Dur=%.3f, want Ts=507.000 Dur=8.000", slice1.Ts, slice1.Dur)
	}

	// 3. Detach IKET trace and verify GET /v1/flight/trace.json is once again byte-identical to wantNoTraceBytes.
	srv.ClearIKETTrace()
	resp2, err := ts.Client().Get(ts.URL + "/v1/flight/trace.json")
	if err != nil {
		t.Fatalf("GET /v1/flight/trace.json (after ClearIKETTrace): %v", err)
	}
	afterClearBytes, err := io.ReadAll(resp2.Body)
	resp2.Body.Close()
	if err != nil {
		t.Fatalf("read after-clear body: %v", err)
	}
	if !bytes.Equal(afterClearBytes, wantNoTraceBytes) {
		t.Fatalf("after ClearIKETTrace, /v1/flight/trace.json is not byte-identical to baseline:\ngot:\n%s\nwant:\n%s",
			afterClearBytes, wantNoTraceBytes)
	}
}

func TestLiveViewUsefulnessGate(t *testing.T) {
	buildSingleStageTrace := func(stageName string, durNs, tickResNs uint64) *iket.Trace {
		return &iket.Trace{
			Meta:              &iket.Meta{Version: iket.Version},
			StringTable:       []string{stageName},
			TimerResolutionNs: tickResNs,
			LocationTable: []iket.Location{
				{SMID: 0, TPCID: 0, GPCID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
				{SMID: 0, TPCID: 0, GPCID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 1},
			},
			Launches: []iket.Launch{
				{
					ContextID:  1,
					GridID:     1,
					KernelName: "mega_kernel",
					GridDimX:   1,
					GridDimY:   1,
					GridDimZ:   1,
					BlockDimX:  64,
					BlockDimY:  1,
					BlockDimZ:  1,
					Ranges: []iket.Range{
						{
							RangeID:        0,
							RangeNameIdx:   0,
							RangeScope:     iket.ScopeIntraWarp,
							RangeType:      iket.RangeStartEnd,
							StartTs:        10_000,
							EndTs:          10_000 + durNs,
							InternalEvents: []iket.InternalEvent{},
							WarpLocIdxs:    []int{0},
						},
						{
							RangeID:        1,
							RangeNameIdx:   0,
							RangeScope:     iket.ScopeIntraWarp,
							RangeType:      iket.RangeStartEnd,
							StartTs:        10_000,
							EndTs:          10_000 + durNs,
							InternalEvents: []iket.InternalEvent{},
							WarpLocIdxs:    []int{1},
						},
					},
					Markers:       []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{},
				},
			},
		}
	}

	// 1. L4 (sm_89, 1,024 ns tick -> 4 ticks = 4,096 ns): a 2,048 ns stage (2 ticks < 4 ticks)
	// must be flagged "unresolved (<4 ticks)" and omit iket_median_ns and iket_p99_ns.
	l4Srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_89",
		Device:    "NVIDIA L4",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer L4: %v", err)
	}
	l4BaseIters, err := l4Srv.BuildKernelStreamIterations("cross_layer", 1)
	if err != nil || len(l4BaseIters) == 0 {
		t.Fatalf("BuildKernelStreamIterations L4: %v", err)
	}
	stage0Region := qualify.IKETStageRegionName(l4BaseIters[0].Stages[0].StageIndex, l4BaseIters[0].Stages[0].StageName)
	l4Srv.SetIKETTrace(buildSingleStageTrace(stage0Region, 2048, 1024), 0)
	defer l4Srv.ClearIKETTrace()

	l4TS := httptest.NewServer(l4Srv)
	defer l4TS.Close()

	l4StreamResp, err := l4TS.Client().Get(l4TS.URL + "/v1/kernels/stream?once=1&mode=cross_layer&bucket=1")
	if err != nil {
		t.Fatalf("GET L4 /v1/kernels/stream: %v", err)
	}
	l4StreamBytes, err := io.ReadAll(l4StreamResp.Body)
	l4StreamResp.Body.Close()
	if err != nil {
		t.Fatalf("read L4 stream: %v", err)
	}

	var (
		sawL4Header bool
		l4FinalIter KernelStreamIteration
		l4FinalRaw  []byte
		curEvent    string
	)
	scanner := bufio.NewScanner(bytes.NewReader(l4StreamBytes))
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if after, ok := strings.CutPrefix(line, "event: "); ok {
			curEvent = strings.TrimSpace(after)
			continue
		}
		if after, ok := strings.CutPrefix(line, "data: "); ok {
			payload := []byte(strings.TrimSpace(after))
			switch curEvent {
			case "stream_header":
				if err := ValidateLiveViewUsefulnessGate(payload); err != nil {
					t.Fatalf("L4 stream_header failed usefulness gate: %v", err)
				}
				sawL4Header = true
			case "kernel_iteration":
				if err := ValidateLiveViewUsefulnessGate(payload); err != nil {
					t.Fatalf("L4 kernel_iteration failed usefulness gate: %v", err)
				}
				l4FinalRaw = payload
				if err := json.Unmarshal(payload, &l4FinalIter); err != nil {
					t.Fatalf("unmarshal L4 kernel_iteration: %v", err)
				}
			}
		}
	}
	if !sawL4Header {
		t.Fatal("expected event: stream_header with tracing_overhead on /v1/kernels/stream")
	}
	l4St0 := l4FinalIter.Stages[0]
	if l4St0.IKETResolutionStatus != IKETUnresolvedStatus {
		t.Fatalf("L4 2,048 ns stage IKETResolutionStatus = %q, want %q", l4St0.IKETResolutionStatus, IKETUnresolvedStatus)
	}
	if l4St0.IKETMedianNs != nil || l4St0.IKETP99Ns != nil {
		t.Fatalf("L4 2,048 ns stage (< 4 ticks) must omit numeric durations, got median=%v p99=%v",
			l4St0.IKETMedianNs, l4St0.IKETP99Ns)
	}
	if strings.Contains(string(l4FinalRaw), `"iket_median_ns"`) || strings.Contains(string(l4FinalRaw), `"iket_p99_ns"`) {
		t.Fatalf("L4 2,048 ns stage raw JSON must not contain iket_median_ns or iket_p99_ns")
	}

	// 2. GB10 (sm_121a, 32 ns tick = 64 ticks >= 4 ticks = 128 ns): a 2,048 ns stage
	// prints its duration normally and carries tracing_overhead on all live view endpoints.
	gb10Srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    4,
	})
	if err != nil {
		t.Fatalf("NewEGServer GB10: %v", err)
	}
	gb10Srv.SetIKETTrace(buildSingleStageTrace(stage0Region, 2048, 32), 0)
	defer gb10Srv.ClearIKETTrace()

	gb10TS := httptest.NewServer(gb10Srv)
	defer gb10TS.Close()

	gb10Iters, err := gb10Srv.BuildKernelStreamIterations("cross_layer", 1)
	if err != nil || len(gb10Iters) == 0 {
		t.Fatalf("BuildKernelStreamIterations GB10: %v", err)
	}
	gb10St0 := gb10Iters[len(gb10Iters)-1].Stages[0]
	if gb10St0.IKETResolutionStatus != "" {
		t.Fatalf("GB10 2,048 ns stage (64 ticks) IKETResolutionStatus = %q, want empty", gb10St0.IKETResolutionStatus)
	}
	if gb10St0.IKETMedianNs == nil || *gb10St0.IKETMedianNs != 2048 {
		t.Fatalf("GB10 2,048 ns stage IKETMedianNs = %v, want 2048", gb10St0.IKETMedianNs)
	}
	if gb10St0.IKETP99Ns == nil || *gb10St0.IKETP99Ns != 2048 {
		t.Fatalf("GB10 2,048 ns stage IKETP99Ns = %v, want 2048", gb10St0.IKETP99Ns)
	}

	// Verify /v1/flight/tokens carries tracing_overhead metadata.
	tokResp, err := gb10TS.Client().Get(gb10TS.URL + "/v1/flight/tokens")
	if err != nil {
		t.Fatalf("GET /v1/flight/tokens: %v", err)
	}
	tokBytes, err := io.ReadAll(tokResp.Body)
	tokResp.Body.Close()
	if err != nil {
		t.Fatalf("read /v1/flight/tokens: %v", err)
	}
	if err := ValidateLiveViewUsefulnessGate(tokBytes); err != nil {
		t.Fatalf("/v1/flight/tokens failed usefulness gate: %v", err)
	}

	// Verify /v1/flight/trace.json carries tracing_overhead metadata when IKET trace is attached.
	traceResp, err := gb10TS.Client().Get(gb10TS.URL + "/v1/flight/trace.json")
	if err != nil {
		t.Fatalf("GET /v1/flight/trace.json: %v", err)
	}
	traceBytes, err := io.ReadAll(traceResp.Body)
	traceResp.Body.Close()
	if err != nil {
		t.Fatalf("read /v1/flight/trace.json: %v", err)
	}
	if err := ValidateLiveViewUsefulnessGate(traceBytes); err != nil {
		t.Fatalf("/v1/flight/trace.json failed usefulness gate: %v", err)
	}
	for _, wantSub := range []string{
		"+6,512.0 ns",
		"+12.67%",
		"407.0 ns/range/CTA",
		"101.8 ns/range/warp",
		"+5,016.0 ns",
		"+56.05%",
		"1,672.0 ns/stage",
		"+7,680.0 ns",
		"+12.10%",
		"480.0 ns/range/CTA",
		"120.0 ns/range/warp",
		"+4,864.0 ns",
		"+46.31%",
		"1,621.3 ns/stage",
	} {
		if !strings.Contains(string(traceBytes), wantSub) {
			t.Fatalf("/v1/flight/trace.json tracing_overhead banner missing %q", wantSub)
		}
	}

	// 3. Negative control: missing tracing_overhead metadata or leaked duration on an
	// unresolved (<4 ticks) stage must fail ValidateLiveViewUsefulnessGate.
	if err := ValidateLiveViewUsefulnessGate([]byte(`{"arch":"sm_121a","stages":[]}`)); err == nil {
		t.Fatal("expected ValidateLiveViewUsefulnessGate to fail when tracing_overhead is missing")
	}
}
