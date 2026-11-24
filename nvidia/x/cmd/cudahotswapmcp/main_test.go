package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/hotswap/httpapi"
)

func TestToolsThroughHTTP(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	for _, outcome := range []hotswap.Outcome{hotswap.OutcomeWrongAnswer, hotswap.OutcomeOK} {
		t.Run(string(outcome), func(t *testing.T) {
			called := make(chan string, 10)
			httpServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				called <- r.URL.Path
				if r.URL.Path == "/v1/events" {
					w.Header().Set("Content-Type", "application/x-ndjson")
					json.NewEncoder(w).Encode(httpapi.Frame{Event: &hotswap.Event{Sequence: 3, Name: "kernel", Report: &hotswap.Report{Outcome: outcome}}})
					return
				}
				json.NewEncoder(w).Encode(httpapi.Response{Push: &hotswap.PushResult{Report: hotswap.Report{Outcome: outcome, Reason: "reference reason"}}})
			}))
			defer httpServer.Close()
			p := &httpapi.Client{URL: httpServer.URL, HTTP: httpServer.Client()}
			s := newServer(p)
			left, right := mcp.NewInMemoryTransports()
			ss, err := s.Connect(ctx, left, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer ss.Close()
			client := mcp.NewClient(&mcp.Implementation{Name: "host-control", Version: "1"}, nil)
			session, err := client.Connect(ctx, right, nil)
			if err != nil {
				t.Fatal(err)
			}
			defer session.Close()
			tools, err := session.ListTools(ctx, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(tools.Tools) != 22 {
				t.Fatalf("tools %d, want 22", len(tools.Tools))
			}
			geometry := map[string]any{"Grid": map[string]any{"X": 1, "Y": 1, "Z": 1}, "Block": map[string]any{"X": 32, "Y": 1, "Z": 1}, "SharedMem": 0}
			for _, tc := range []struct {
				name, endpoint string
				args           map[string]any
			}{
				{"push_kernel", "push", map[string]any{"name": "kernel", "label": "agent", "source": map[string]any{"code": "cuda", "entry": "entry"}}},
				{"revert_kernel", "revert", map[string]any{"name": "kernel", "label": "agent"}},
				{"push_stage", "push_stage", map[string]any{"name": "glue", "label": "agent", "stage_code": "int stage(void) { return 0; }"}},
				{"revert_stage", "revert_stage", map[string]any{"name": "glue", "label": "agent"}},
				{"record_stage_fixture", "record_stage_fixture", map[string]any{"name": "glue", "label": "agent", "stream": "main", "args": []any{}, "buffers": []any{}, "outputs": []any{}}},
				{"list_kernels", "list", map[string]any{}},
				{"kernel_status", "status", map[string]any{"name": "kernel", "label": "agent"}},
				{"set_check", "set_check", map[string]any{"name": "kernel", "label": "agent", "checker": "cpu_reference"}},
				{"set_launch", "set_geometry", map[string]any{"name": "kernel", "label": "agent", "geometry": geometry}},
				{"record_fixture", "record_fixture", map[string]any{"name": "kernel", "label": "agent", "stream": "main", "geometry": geometry, "args": []any{}, "buffers": []any{}, "outputs": []any{}}},
				{"close_fixture", "close_fixture", map[string]any{"handle": "1", "label": "agent"}},
				{"select_version", "select", map[string]any{"name": "kernel", "label": "agent", "version": 1}},
				{"wait_for_report", "events", map[string]any{"name": "kernel", "since": 2, "timeout_seconds": 1}},
			} {
				res, err := session.CallTool(ctx, &mcp.CallToolParams{Name: tc.name, Arguments: tc.args})
				if err != nil {
					t.Fatalf("%s: %v", tc.name, err)
				}
				if res.IsError != (outcome != hotswap.OutcomeOK) {
					t.Fatalf("%s outcome %s isError %v", tc.name, outcome, res.IsError)
				}
				select {
				case path := <-called:
					if path != "/v1/"+tc.endpoint {
						t.Fatalf("%s route %s", tc.name, path)
					}
				case <-ctx.Done():
					t.Fatalf("%s HTTP was not called: %+v", tc.name, res)
				}
			}
		})
	}
}

func TestStageToolRequests(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	got := make(chan httpapi.Request, 1)
	httpServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var q httpapi.Request
		if err := json.NewDecoder(r.Body).Decode(&q); err != nil {
			t.Error(err)
		}
		got <- q
		json.NewEncoder(w).Encode(httpapi.Response{State: &hotswap.State{Generation: 1}})
	}))
	defer httpServer.Close()
	s := newServer(&httpapi.Client{URL: httpServer.URL, HTTP: httpServer.Client()})
	left, right := mcp.NewInMemoryTransports()
	ss, err := s.Connect(ctx, left, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ss.Close()
	session, err := mcp.NewClient(&mcp.Implementation{Name: "host-control", Version: "1"}, nil).Connect(ctx, right, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()

	tests := []struct {
		tool string
		args map[string]any
		want httpapi.Request
	}{
		{"push_stage", map[string]any{"name": "glue", "label": "agent", "stage_code": "int stage(void) { return 0; }"},
			httpapi.Request{Name: "glue", Label: "agent", StageCode: "int stage(void) { return 0; }"}},
		{"revert_stage", map[string]any{"name": "glue", "label": "agent"},
			httpapi.Request{Name: "glue", Label: "agent"}},
		{"record_stage_fixture", map[string]any{"name": "glue", "label": "agent", "stream": "main",
			"args":    []any{map[string]any{"name": "x", "type": "buffer"}},
			"buffers": []any{map[string]any{"arg": 0, "name": "x", "bytes": 16, "stable": true}}, "outputs": []any{}},
			httpapi.Request{Name: "glue", Label: "agent", Stream: "main",
				Args:    []httpapi.Argument{{Name: "x", Type: "buffer"}},
				Buffers: []httpapi.Buffer{{Arg: 0, Name: "x", Bytes: 16, Stable: true}}}},
	}
	for _, tt := range tests {
		t.Run(tt.tool, func(t *testing.T) {
			res, err := session.CallTool(ctx, &mcp.CallToolParams{Name: tt.tool, Arguments: tt.args})
			if err != nil {
				t.Fatal(err)
			}
			if res.IsError {
				t.Fatalf("IsError: %s", res.Content[0].(*mcp.TextContent).Text)
			}
			q := <-got
			if !reflect.DeepEqual(q, tt.want) {
				t.Fatalf("request = %+v, want %+v", q, tt.want)
			}
		})
	}
}

func TestSessionNotebookToolsConverged(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	httpServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		json.NewEncoder(w).Encode(httpapi.Response{Push: &hotswap.PushResult{Report: hotswap.Report{Outcome: hotswap.OutcomeOK}}})
	}))
	defer httpServer.Close()

	s := newServer(&httpapi.Client{URL: httpServer.URL, HTTP: httpServer.Client()})
	left, right := mcp.NewInMemoryTransports()
	ss, err := s.Connect(ctx, left, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer ss.Close()
	session, err := mcp.NewClient(&mcp.Implementation{Name: "notebook-test", Version: "1"}, nil).Connect(ctx, right, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer session.Close()

	callJSON := func(tool string, args map[string]any) (map[string]any, bool) {
		t.Helper()
		res, err := session.CallTool(ctx, &mcp.CallToolParams{Name: tool, Arguments: args})
		if err != nil {
			t.Fatalf("%s: %v", tool, err)
		}
		var out map[string]any
		if err := json.Unmarshal([]byte(res.Content[0].(*mcp.TextContent).Text), &out); err != nil {
			t.Fatalf("%s unmarshal: %v", tool, err)
		}
		return out, res.IsError
	}

	started, isErr := callJSON("session_start", map[string]any{
		"run_id":       "nb-1",
		"device":       "GB10 (sm_121a)",
		"slot_name":    "gatherTopK",
		"goal":         "optimize gatherTopK latency",
		"seed_refuted": []string{"old-dead-end"},
	})
	if isErr || started["run_id"] != "nb-1" {
		t.Fatalf("session_start: err=%v out=%+v", isErr, started)
	}

	// Refuted key is rejected on hypothesis_add.
	if _, isErr := callJSON("hypothesis_add", map[string]any{"key": "old-dead-end", "summary": "retry"}); !isErr {
		t.Fatal("expected refuted key to be rejected")
	}

	hyp, isErr := callJSON("hypothesis_add", map[string]any{
		"key":     "vec4-loads",
		"summary": "vectorize float4 loads along cols",
	})
	if isErr || hyp["id"] != "H1" {
		t.Fatalf("hypothesis_add: err=%v out=%+v", isErr, hyp)
	}

	upd, isErr := callJSON("hypothesis_update", map[string]any{
		"id":    "H1",
		"notes": "aligned to 16B",
	})
	if isErr || upd["notes"] != "aligned to 16B" {
		t.Fatalf("hypothesis_update: err=%v out=%+v", isErr, upd)
	}

	beg, isErr := callJSON("attempt_begin", map[string]any{
		"hypothesis_id": "H1",
		"digest":        "abcdef0123456789",
	})
	if isErr || beg["generation_id"].(float64) != 1 {
		t.Fatalf("attempt_begin: err=%v out=%+v", isErr, beg)
	}

	end, isErr := callJSON("attempt_end", map[string]any{
		"generation_id": 1,
		"parity_passed": true,
		"p50_us":        8.1,
		"gbs":           420,
		"outcome":       "helped",
		"summary":       "16% faster on gatherTopK",
	})
	if isErr || end["serving_generation_id"].(float64) != 1 {
		t.Fatalf("attempt_end: err=%v out=%+v", isErr, end)
	}

	// push_kernel also mirrors into the same converged hotreload.Session.
	if _, isErr := callJSON("push_kernel", map[string]any{
		"name":   "gatherTopK",
		"label":  "agent",
		"source": map[string]any{"code": "extern \"C\" __global__ void gatherTopK() {}", "entry": "gatherTopK"},
	}); isErr {
		t.Fatal("push_kernel failed")
	}

	read, isErr := callJSON("session_read", map[string]any{"run_id": "nb-1"})
	if isErr {
		t.Fatalf("session_read error: %+v", read)
	}
	snap := read["snapshot"].(map[string]any)
	if snap["serving_generation_id"].(float64) != 2 {
		t.Fatalf("converged serving_generation_id = %v, want 2 (attempt + mirrored push)", snap["serving_generation_id"])
	}

	exp, isErr := callJSON("session_export_txtar", map[string]any{"run_id": "nb-1"})
	if isErr || !strings.Contains(exp["txtar"].(string), "-- session.json --") || !strings.Contains(exp["txtar"].(string), "old-dead-end") {
		t.Fatalf("session_export_txtar: err=%v out=%+v", isErr, exp)
	}

	conc, isErr := callJSON("session_conclude", map[string]any{
		"run_id":       "nb-1",
		"conclusion":   "vec4-loads promoted",
		"best_summary": "8.1us (-16.5%)",
	})
	if isErr || conc["status"] != "concluded" {
		t.Fatalf("session_conclude: err=%v out=%+v", isErr, conc)
	}

	list, isErr := callJSON("session_list", map[string]any{})
	if isErr || len(list["sessions"].([]any)) != 1 {
		t.Fatalf("session_list: err=%v out=%+v", isErr, list)
	}
}
