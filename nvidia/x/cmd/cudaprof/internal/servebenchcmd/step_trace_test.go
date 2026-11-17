package servebenchcmd

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestOpenLoopPoissonAndStepTrace(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/version":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"version":"test"}`))
		case "/v1/models":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"data":[{"id":"test-model"}]}`))
		case "/metrics":
			w.WriteHeader(http.StatusNotFound)
		case "/v1/completions":
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			// First chunk: 2 tokens coalesced via token_step_ids (e.g. held stop prefix released).
			chunks := []string{
				`data: {"id":"cmpl-42","step_id":11,"token_step_ids":[10,11],"admission_step_id":9,"choices":[{"text":"ab"}]}`,
				`data: {"id":"cmpl-42","step_id":12,"token_step_ids":[12],"choices":[{"text":"c"}]}`,
				`data: {"id":"cmpl-42","choices":[],"usage":{"prompt_tokens":8,"completion_tokens":3}}`,
				`data: [DONE]`,
			}
			for _, line := range chunks {
				_, _ = fmt.Fprintln(w, line)
				if flusher != nil {
					flusher.Flush()
				}
			}
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	w := &Workload{
		API:         "completions",
		Seed:        7,
		Repeat:      1,
		N:           4,
		Warmup:      0,
		PromptLen:   "8",
		OutputLen:   "3",
		IgnoreEOS:   true,
		Concurrency: []int{2},
		Arrival:     "poisson",
		Rates:       []float64{50.0},
		SLOTTFT:     10,
		SLOTPOT:     10,
	}
	pd, err := parseDist(w.PromptLen)
	if err != nil {
		t.Fatal(err)
	}
	od, err := parseDist(w.OutputLen)
	if err != nil {
		t.Fatal(err)
	}
	sets := syntheticSets(w.Seed, w.Repeat, 1, 0, w.N, pd, od)

	pt := runPoint(context.Background(), srv.Client(), srv.URL+"/v1/completions", w, "test-model", sets[0].measured, 2, 50.0, true, w.Seed, w.Repeat, 0, 5*time.Second)
	if !pt.Valid {
		t.Fatalf("point invalid: %s", pt.Invalid)
	}
	if pt.Concurrency != 2 || pt.EffectiveConcurrency != len(sets[0].measured) {
		t.Fatalf("Concurrency=%d EffectiveConcurrency=%d, want Concurrency=2 EffectiveConcurrency=%d", pt.Concurrency, pt.EffectiveConcurrency, len(sets[0].measured))
	}
	if !pt.OfferedLoadBound || !pt.Summary.OfferedLoadBound {
		t.Fatalf("OfferedLoadBound: point=%v summary=%v, want true", pt.OfferedLoadBound, pt.Summary.OfferedLoadBound)
	}
	if pt.ArrivalStreamID == 0 || pt.ArrivalStreamID == 0xa441a1 {
		t.Fatalf("ArrivalStreamID = %#x, want non-legacy hashed stream", pt.ArrivalStreamID)
	}
	line := pointLine(pt)
	if !strings.Contains(line, "effective_c=4") || !strings.Contains(line, "offered_load_bound=true") {
		t.Fatalf("pointLine = %q, missing effective_c=4 or offered_load_bound=true", line)
	}
	if len(pt.Requests) != 4 {
		t.Fatalf("got %d requests, want 4", len(pt.Requests))
	}
	for i, req := range pt.Requests {
		if req.ServerReqID != "cmpl-42" {
			t.Errorf("req %d: server_req_id = %q, want cmpl-42", i, req.ServerReqID)
		}
		if req.AdmissionStepID != 9 {
			t.Errorf("req %d: admission_step_id = %d, want 9", i, req.AdmissionStepID)
		}
		if req.FirstTokenStepID != 10 {
			t.Errorf("req %d: first_token_step_id = %d, want 10", i, req.FirstTokenStepID)
		}
		if len(req.TokenStepIDs) != 3 || req.TokenStepIDs[0] != 10 || req.TokenStepIDs[1] != 11 || req.TokenStepIDs[2] != 12 {
			t.Errorf("req %d: token_step_ids = %v, want [10 11 12]", i, req.TokenStepIDs)
		}
		if len(req.TokenArrivalUnixNs) != len(req.TokenStepIDs) {
			t.Errorf("req %d: token_arrival_unix_ns len = %d, want %d (matching token_step_ids)", i, len(req.TokenArrivalUnixNs), len(req.TokenStepIDs))
		}
		if i == 0 && req.ArrivalOffsetMs != 0 {
			t.Errorf("req 0: arrival_offset_ms = %v, want 0 (scheduled t=0)", req.ArrivalOffsetMs)
		}
		if i > 0 && req.ArrivalOffsetMs <= pt.Requests[i-1].ArrivalOffsetMs {
			t.Errorf("req %d: arrival_offset_ms = %v <= prev %v", i, req.ArrivalOffsetMs, pt.Requests[i-1].ArrivalOffsetMs)
		}
		if i == 0 && req.ArrivalOffsetMs == req.StartOffset*1e3 && req.StartOffset > 0 {
			t.Errorf("req 0: arrival_offset_ms copied StartOffset*1e3 (%v)", req.ArrivalOffsetMs)
		}
	}

	raw, err := json.Marshal(pt)
	if err != nil {
		t.Fatal(err)
	}
	var decoded Point
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded.Requests[0].FirstTokenStepID != 10 || decoded.Requests[0].AdmissionStepID != 9 {
		t.Fatalf("round-trip lost step IDs: %+v", decoded.Requests[0])
	}
}

func TestArrivalStreamIDBackCompatAndPerStreamHash(t *testing.T) {
	// Outside -arrival poisson, the stream ID must stay at 0xa441a1 across all points and repeats.
	for repeat := range 4 {
		for pointIdx := range 150 {
			got := arrivalStreamID(false, 42, repeat, pointIdx, 12.5)
			if got != 0xa441a1 {
				t.Fatalf("closed-loop arrivalStreamID(repeat=%d, point=%d) = %#x, want 0xa441a1", repeat, pointIdx, got)
			}
		}
	}

	// In -arrival poisson mode, stream IDs must be distinct across 150 points and 4 repeats.
	seen := make(map[uint64]string)
	for repeat := range 4 {
		for pointIdx := range 150 {
			id := arrivalStreamID(true, 42, repeat, pointIdx, 12.5)
			if id == 0xa441a1 {
				t.Fatalf("poisson stream ID matched legacy constant at repeat=%d point=%d", repeat, pointIdx)
			}
			key := fmt.Sprintf("repeat=%d point=%d", repeat, pointIdx)
			if prev, dup := seen[id]; dup {
				t.Fatalf("poisson stream ID duplicate %#x between %s and %s", id, prev, key)
			}
			seen[id] = key
		}
	}
}

func TestRunFlagValidationRejectsQPSWithRate(t *testing.T) {
	baseArgs := []string{
		"-url", "http://127.0.0.1:1",
		"-engine", "test",
		"-model", "m",
		"-dtype", "fp16",
		"-dry-run",
	}
	cases := []struct {
		extra   []string
		wantErr string
	}{
		{[]string{"-qps", "10", "-rate", "10"}, "-qps cannot be combined with -rate or -rates"},
		{[]string{"-qps", "10", "-rates", "10,20"}, "-qps cannot be combined with -rate or -rates"},
		{[]string{"-rate", "10", "-rates", "10,20"}, "-rate cannot be combined with -rates"},
		{[]string{"-rates", "10,20"}, "-rates requires -arrival poisson"},
	}
	for i, tc := range cases {
		args := append(append([]string{}, baseArgs...), tc.extra...)
		var out, errBuf bytes.Buffer
		err := runCmd(args, &out, &errBuf)
		if err == nil {
			t.Fatalf("case %d: runCmd(%v) succeeded, want error containing %q", i, tc.extra, tc.wantErr)
		}
		if !strings.Contains(err.Error(), tc.wantErr) {
			t.Fatalf("case %d: runCmd(%v) error = %q, want substring %q", i, tc.extra, err.Error(), tc.wantErr)
		}
	}
}

func TestTokenStepIDsBackfillsLeadingAndTrailingUnannotatedChunks(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		chunks := []string{
			`data: {"id":"cmpl-99","choices":[{"text":"a"}]}`,
			`data: {"id":"cmpl-99","step_id":12,"token_step_ids":[11,12],"choices":[{"text":"bc"}]}`,
			`data: {"id":"cmpl-99","choices":[{"text":"d"}]}`,
			`data: [DONE]`,
		}
		for _, line := range chunks {
			_, _ = fmt.Fprintln(w, line)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}))
	defer srv.Close()

	var req Request
	do(context.Background(), srv.Client(), srv.URL+"/v1/completions", []byte(`{}`), &req)
	if req.Error != "" {
		t.Fatalf("do error: %s", req.Error)
	}
	wantStepIDs := []uint64{0, 11, 12, 0}
	if len(req.TokenStepIDs) != len(wantStepIDs) {
		t.Fatalf("TokenStepIDs = %v, want %v", req.TokenStepIDs, wantStepIDs)
	}
	for i, want := range wantStepIDs {
		if req.TokenStepIDs[i] != want {
			t.Fatalf("TokenStepIDs[%d] = %d, want %d (full=%v)", i, req.TokenStepIDs[i], want, req.TokenStepIDs)
		}
	}
	if len(req.TokenArrivalUnixNs) != len(req.TokenStepIDs) {
		t.Fatalf("len(TokenArrivalUnixNs)=%d != len(TokenStepIDs)=%d", len(req.TokenArrivalUnixNs), len(req.TokenStepIDs))
	}
}
