package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahotswap"
	"github.com/tmc/lib/nvidia/x/cudahotswap/stage"
)

type timeoutStageService struct {
	fakeService
	pushStageDelay time.Duration
	runStageDelay  time.Duration
}

func (s *timeoutStageService) RegisterStage(ctx context.Context, name string, builder *stage.Builder, source stage.Source, spec cudahotswap.StageSpec, label string) (cudahotswap.State, error) {
	s.mark("RegisterStage")
	return cudahotswap.State{Name: name, Kind: "stage", Generation: 1, Version: 1, Label: label}, nil
}

func (s *timeoutStageService) PushStage(ctx context.Context, name string, source stage.Source, spec cudahotswap.StageSpec, label string) (*cudahotswap.PushResult, error) {
	s.mark("PushStage")
	if s.pushStageDelay > 0 {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(s.pushStageDelay):
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out := cudahotswap.OutcomeOK
	if s.pushErr != nil {
		out = cudahotswap.OutcomeWrongAnswer
	}
	return &cudahotswap.PushResult{
		State:  cudahotswap.State{Name: name, Kind: "stage", Generation: 2, Version: 2, Label: label},
		Report: cudahotswap.Report{Outcome: out, Reason: "stage verification", Generation: 2},
	}, s.pushErr
}

func (s *timeoutStageService) RevertStage(ctx context.Context, name, label string) (cudahotswap.State, error) {
	s.mark("RevertStage")
	return cudahotswap.State{Name: name, Kind: "stage", Generation: 3, Version: 1, Label: label}, nil
}

func (s *timeoutStageService) RunStage(ctx context.Context, name string, launch cudahotswap.StageLaunch) (*cudahotswap.PendingStage, error) {
	s.mark("RunStage")
	if s.runStageDelay > 0 {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(s.runStageDelay):
		}
	}
	return nil, ctx.Err()
}

func (s *timeoutStageService) RecordStageFixture(ctx context.Context, name string, config cudahotswap.FixtureConfig) (*cudahotswap.Fixture, error) {
	s.mark("RecordStageFixture")
	return nil, nil
}

func TestRequestBoundsRefusals(t *testing.T) {
	f := &fakeService{}
	h, err := New(f, Resources{})
	if err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name string
		req  Request
	}{
		{"name_too_long", Request{Name: strings.Repeat("a", 257), Label: "ok"}},
		{"label_too_long", Request{Name: "k", Label: strings.Repeat("b", 257)}},
		{"source_flags_too_many", Request{Name: "k", Label: "ok", Source: cudahotswap.Source{Flags: make([]string, 65)}}},
		{"source_entry_too_long", Request{Name: "k", Label: "ok", Source: cudahotswap.Source{Entry: strings.Repeat("e", 257)}}},
		{"source_filename_too_long", Request{Name: "k", Label: "ok", Source: cudahotswap.Source{Filename: strings.Repeat("f", 4097)}}},
		{"stream_too_long", Request{Name: "k", Label: "ok", Stream: strings.Repeat("s", 257)}},
		{"graph_too_long", Request{Name: "k", Label: "ok", Graph: strings.Repeat("g", 257)}},
		{"checker_too_long", Request{Name: "k", Label: "ok", Checker: strings.Repeat("c", 257)}},
		{"fixture_too_long", Request{Name: "k", Label: "ok", Fixture: strings.Repeat("x", 257)}},
		{"handle_too_long", Request{Name: "k", Label: "ok", Handle: strings.Repeat("h", 257)}},
		{"paths_source_too_long", Request{Name: "k", Label: "ok", Paths: &cudahotswap.WatchPaths{SourceFile: strings.Repeat("p", 4097)}}},
		{"paths_dirs_too_many", Request{Name: "k", Label: "ok", Paths: &cudahotswap.WatchPaths{Directories: make([]string, 65)}}},
		{"args_too_many", Request{Name: "k", Label: "ok", Args: make([]Argument, 257)}},
		{"buffers_too_many", Request{Name: "k", Label: "ok", Buffers: make([]Buffer, 257)}},
		{"outputs_too_many", Request{Name: "k", Label: "ok", Outputs: make([]cudahotswap.FixtureOutput, 257)}},
		{"flags_too_many", Request{Name: "k", Label: "ok", Flags: make([]string, 65)}},
		{"arg_name_too_long", Request{Name: "k", Label: "ok", Args: []Argument{{Name: strings.Repeat("a", 257), Type: "u32", Value: []byte("1")}}}},
		{"arg_type_too_long", Request{Name: "k", Label: "ok", Args: []Argument{{Type: strings.Repeat("t", 65), Value: []byte("1")}}}},
		{"arg_value_too_large", Request{Name: "k", Label: "ok", Args: []Argument{{Type: "u32", Value: bytes.Repeat([]byte("1"), (64<<10)+1)}}}},
		{"buffer_name_too_long", Request{Name: "k", Label: "ok", Buffers: []Buffer{{Name: strings.Repeat("b", 257), Bytes: 4}}}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			b, err := json.Marshal(tc.req)
			if err != nil {
				t.Fatal(err)
			}
			r := httptest.NewRequest(http.MethodPost, "/v1/push", bytes.NewReader(b))
			w := httptest.NewRecorder()
			h.ServeHTTP(w, r)
			if w.Code != http.StatusBadRequest {
				t.Fatalf("status = %d, want %d; body = %s", w.Code, http.StatusBadRequest, w.Body.String())
			}
			var res Response
			if err := json.Unmarshal(w.Body.Bytes(), &res); err != nil {
				t.Fatal(err)
			}
			if res.Failure == nil || !strings.Contains(res.Failure.Message, "field limit exceeded") {
				t.Fatalf("unexpected failure: %+v", res.Failure)
			}
		})
	}
}

func TestTransportTimeoutHandling(t *testing.T) {
	builder := &stage.Builder{}
	stageResources := Resources{
		Stages: map[string]StageBinding{
			"glue": {
				Builder: builder,
				Schema:  cudahotswap.StageSpec{HostOnly: true},
			},
		},
	}

	t.Run("push_stage_timeout", func(t *testing.T) {
		service := &timeoutStageService{pushStageDelay: 200 * time.Millisecond}
		h, err := New(service, stageResources)
		if err != nil {
			t.Fatal(err)
		}
		server := httptest.NewServer(h)
		defer server.Close()
		client := &Client{URL: server.URL, HTTP: server.Client()}

		ctx, cancel := context.WithTimeout(context.Background(), 25*time.Millisecond)
		defer cancel()

		q := Request{
			Name:      "glue",
			Label:     "client",
			StageCode: "int stage(void) { return 0; }",
		}
		res, err := client.Call(ctx, "push_stage", q)
		if err == nil && res.Failure == nil {
			t.Fatal("expected timeout error or failure")
		}
		if res.Failure != nil {
			if res.Failure.Outcome != cudahotswap.OutcomeTimeout {
				t.Fatalf("outcome = %q, want %q", res.Failure.Outcome, cudahotswap.OutcomeTimeout)
			}
		}
	})

	t.Run("push_stage_success", func(t *testing.T) {
		service := &timeoutStageService{}
		h, err := New(service, stageResources)
		if err != nil {
			t.Fatal(err)
		}
		server := httptest.NewServer(h)
		defer server.Close()
		client := &Client{URL: server.URL, HTTP: server.Client()}

		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()

		q := Request{
			Name:      "glue",
			Label:     "client",
			StageCode: "int stage(void) { return 0; }",
		}
		res, err := client.Call(ctx, "push_stage", q)
		if err != nil {
			t.Fatal(err)
		}
		if res.Failure != nil {
			t.Fatalf("unexpected failure: %+v", res.Failure)
		}
		if res.Push == nil || res.Push.Report.Outcome != cudahotswap.OutcomeOK {
			t.Fatalf("unexpected push result: %+v", res.Push)
		}
	})

	t.Run("push_stage_check_failure_200", func(t *testing.T) {
		service := &timeoutStageService{
			fakeService: fakeService{pushErr: errors.New("stage check failed")},
		}
		h, err := New(service, stageResources)
		if err != nil {
			t.Fatal(err)
		}
		server := httptest.NewServer(h)
		defer server.Close()
		client := &Client{URL: server.URL, HTTP: server.Client()}

		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()

		q := Request{
			Name:      "glue",
			Label:     "client",
			StageCode: "int stage(void) { return 1; }",
		}
		res, err := client.Call(ctx, "push_stage", q)
		if err != nil {
			t.Fatalf("expected 200 OK with Failure, got error: %v", err)
		}
		if res.Failure == nil {
			t.Fatal("expected nonnil Failure")
		}
		if res.Failure.Outcome != cudahotswap.OutcomeWrongAnswer {
			t.Fatalf("outcome = %q, want %q", res.Failure.Outcome, cudahotswap.OutcomeWrongAnswer)
		}
	})
}

func TestTransportErrorPropagation(t *testing.T) {
	t.Run("stage_not_supported", func(t *testing.T) {
		plainService := &fakeService{}
		h, err := New(plainService, Resources{})
		if err != nil {
			t.Fatal(err)
		}
		server := httptest.NewServer(h)
		defer server.Close()
		client := &Client{URL: server.URL, HTTP: server.Client()}

		res, err := client.Call(context.Background(), "push_stage", Request{Name: "stage", Label: "caller", StageCode: "code"})
		if err == nil {
			t.Fatal("expected error")
		}
		if res.Failure == nil || !strings.Contains(res.Failure.Message, "application does not support stages") {
			t.Fatalf("unexpected failure: %+v", res.Failure)
		}
	})

	t.Run("unknown_stage_name", func(t *testing.T) {
		service := &timeoutStageService{}
		h, err := New(service, Resources{
			Stages: map[string]StageBinding{
				"known": {Builder: &stage.Builder{}, Schema: cudahotswap.StageSpec{HostOnly: true}},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		server := httptest.NewServer(h)
		defer server.Close()
		client := &Client{URL: server.URL, HTTP: server.Client()}

		res, err := client.Call(context.Background(), "push_stage", Request{Name: "unknown", Label: "caller", StageCode: "code"})
		if err == nil {
			t.Fatal("expected error")
		}
		if res.Failure == nil || !strings.Contains(res.Failure.Message, "unknown application stage binding") {
			t.Fatalf("unexpected failure: %+v", res.Failure)
		}
	})

	t.Run("poisoned_service_propagation", func(t *testing.T) {
		service := &timeoutStageService{}
		service.poison = errors.Join(cudahotswap.ErrPoisoned, errors.New("hardware fault"))
		h, err := New(service, Resources{
			Stages: map[string]StageBinding{
				"glue": {Builder: &stage.Builder{}, Schema: cudahotswap.StageSpec{HostOnly: true}},
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		server := httptest.NewServer(h)
		defer server.Close()
		client := &Client{URL: server.URL, HTTP: server.Client()}

		for _, method := range []string{"push", "push_stage", "revert_stage", "status"} {
			res, err := client.Call(context.Background(), method, Request{Name: "glue", Label: "caller", StageCode: "code"})
			if err == nil {
				t.Fatalf("%s: expected error for poisoned service", method)
			}
			if !strings.Contains(err.Error(), "503") {
				t.Fatalf("%s: expected 503 error, got %v", method, err)
			}
			if res.Failure == nil || !res.Failure.Poisoned {
				t.Fatalf("%s: expected poisoned failure: %+v", method, res.Failure)
			}
		}
	})
}
