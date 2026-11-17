package serve

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// testEngine echoes the prompt one token at a time, up to MaxNewTokens.
// It stops at a stop token unless IgnoreEOS is set. Prompts starting with
// blockToken block until the request is canceled.
type testEngine struct {
	mu      sync.Mutex
	flushes int
	started chan string // receives the ID of each blocking request
}

const blockToken = 999

func (e *testEngine) Generate(ctx context.Context, req *Request, emit func([]int32) error) (Finish, error) {
	if req.Input[0] == blockToken {
		if e.started != nil {
			e.started <- req.ID
		}
		<-ctx.Done()
		return Finish{}, ctx.Err()
	}
	for i, t := range req.Input {
		if i == int(req.Sampling.MaxNewTokens) {
			return Finish{Reason: FinishLength}, nil
		}
		if err := emit([]int32{t}); err != nil {
			return Finish{}, err
		}
		for _, s := range req.Sampling.StopTokenIDs {
			if t == s && !req.Sampling.IgnoreEOS {
				return Finish{Reason: FinishStop, Matched: t, CachedTokens: 1}, nil
			}
		}
	}
	return Finish{Reason: FinishLength}, nil
}

func (e *testEngine) Flush(context.Context) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.flushes++
	return nil
}

func (e *testEngine) Validate(req *Request) error {
	if req.Input[0] == 666 {
		return errors.New("token 666 is not allowed")
	}
	return nil
}

type testProfiler struct {
	dirs []string
	err  error
}

func (p *testProfiler) Start(dir string) error {
	p.dirs = append(p.dirs, dir)
	return p.err
}

func (p *testProfiler) Stop() (string, error) { return "profile written", p.err }

type testServer struct {
	*SGLangServer
	eng  *testEngine
	prof *testProfiler
	grpc *httptest.Server
	http *httptest.Server
	h2c  *http.Client
}

func newTestServer(t *testing.T) *testServer {
	t.Helper()
	ts := &testServer{eng: &testEngine{started: make(chan string, 1)}, prof: &testProfiler{}}
	var err error
	ts.SGLangServer, err = NewSGLangServer(ts.eng, SGLangConfig{
		ModelPath:       "models/m",
		ServedModelName: "served",
		ContextLength:   256,
		MaxTotalTokens:  1024,
		Version:         "test",
		Profiler:        ts.prof,
		ProfileDir:      "default-prof",
	})
	if err != nil {
		t.Fatal(err)
	}
	var protocols http.Protocols
	protocols.SetUnencryptedHTTP2(true)
	ts.grpc = httptest.NewUnstartedServer(ts.GRPC())
	ts.grpc.Config.Protocols = &protocols
	ts.grpc.Start()
	t.Cleanup(ts.grpc.Close)
	ts.h2c = &http.Client{Transport: &http.Transport{Protocols: &protocols}}
	ts.http = httptest.NewServer(ts.HTTP())
	t.Cleanup(ts.http.Close)
	t.Cleanup(func() { ts.abort("", true, errShutdown) }) // runs first, so Close does not wait
	return ts
}

// A grpcResult is the outcome of one gRPC call.
type grpcResult struct {
	msgs    [][]byte
	code    int
	message string
}

// call makes a gRPC call with raw HTTP/2 and returns its messages and status.
func (ts *testServer) call(t *testing.T, method string, msg []byte, hdr ...string) grpcResult {
	t.Helper()
	body := binary.BigEndian.AppendUint32([]byte{0}, uint32(len(msg)))
	body = append(body, msg...)
	req, err := http.NewRequest("POST", ts.grpc.URL+grpcService+method, bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/grpc")
	req.Header.Set("Te", "trailers")
	for i := 0; i+1 < len(hdr); i += 2 {
		req.Header.Set(hdr[i], hdr[i+1])
	}
	resp, err := ts.h2c.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.ProtoMajor != 2 {
		t.Fatalf("response protocol %s, want HTTP/2", resp.Proto)
	}
	var res grpcResult
	for {
		var h [5]byte
		if _, err := io.ReadFull(resp.Body, h[:]); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		m := make([]byte, binary.BigEndian.Uint32(h[1:]))
		if _, err := io.ReadFull(resp.Body, m); err != nil {
			t.Fatal(err)
		}
		res.msgs = append(res.msgs, m)
	}
	status := resp.Trailer.Get("Grpc-Status")
	res.message = resp.Trailer.Get("Grpc-Message")
	if status == "" { // trailers-only response
		status = resp.Header.Get("Grpc-Status")
		res.message = resp.Header.Get("Grpc-Message")
	}
	res.code, err = strconv.Atoi(status)
	if err != nil {
		t.Fatalf("grpc-status %q: %v", status, err)
	}
	return res
}

func (r grpcResult) ok(t *testing.T) grpcResult {
	t.Helper()
	if r.code != codeOK {
		t.Fatalf("status %d %q, want OK", r.code, r.message)
	}
	return r
}

func (r grpcResult) fails(t *testing.T, code int, substr string) {
	t.Helper()
	if r.code != code || !strings.Contains(r.message, substr) {
		t.Fatalf("status %d %q, want %d containing %q", r.code, r.message, code, substr)
	}
}

// generateResponse is a decoded GenerateResponse.
type generateResponse struct {
	ids      []int32
	meta     map[string]string
	finished bool
}

func decodeGenerateResponse(t *testing.T, b []byte) generateResponse {
	t.Helper()
	r := generateResponse{meta: map[string]string{}}
	err := fields(b, func(fd field) error {
		var err error
		switch fd.num {
		case 1:
			r.ids, err = fd.int32s(r.ids)
		case 2:
			var k, v string
			k, v, err = fd.mapEntry()
			r.meta[k] = v
		case 3:
			r.finished, err = fd.bool()
		}
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// stringField returns string field num of message b.
func stringField(t *testing.T, b []byte, num int) string {
	t.Helper()
	var s string
	err := fields(b, func(fd field) error {
		if fd.num == num {
			s = string(fd.b)
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func generateRequest(rid string, stream bool, input []int32, maxNew int32, stop ...int32) []byte {
	var sp encoder
	sp.optInt32(8, maxNew)
	sp.int32s(11, stop)
	var e encoder
	e.int32s(1, input)
	e.bytes(2, sp.buf)
	e.bool(3, stream)
	e.string(7, rid)
	return e.buf
}

func TestGRPCInfo(t *testing.T) {
	ts := newTestServer(t)

	r := ts.call(t, "HealthCheck", nil).ok(t)
	if !bytes.Equal(r.msgs[0], readFixture(t, "health_check_response")) {
		t.Errorf("HealthCheck = %x, want healthy", r.msgs[0])
	}

	r = ts.call(t, "GetModelInfo", nil).ok(t)
	if got := stringField(t, r.msgs[0], 1); got != "models/m" {
		t.Errorf("model_path = %q", got)
	}
	var mi map[string]any
	if err := json.Unmarshal([]byte(stringField(t, r.msgs[0], 2)), &mi); err != nil {
		t.Fatal(err)
	}
	if mi["model_path"] != "models/m" || mi["tokenizer_path"] != "models/m" || mi["is_generation"] != true {
		t.Errorf("model info = %v", mi)
	}

	r = ts.call(t, "GetServerInfo", nil).ok(t)
	var si map[string]any
	if err := json.Unmarshal([]byte(stringField(t, r.msgs[0], 1)), &si); err != nil {
		t.Fatal(err)
	}
	for k, want := range map[string]any{
		"served_model_name":    "served",
		"context_length":       256.0,
		"max_req_input_len":    250.0,
		"max_total_num_tokens": 1024.0,
		"skip_tokenizer_init":  true,
		"version":              "test",
	} {
		if si[k] != want {
			t.Errorf("server_info[%s] = %v, want %v", k, si[k], want)
		}
	}

	r = ts.call(t, "ListModels", nil).ok(t)
	if want := encodeListModelsResponse([]modelCard{{"served", "models/m", 256}}); !bytes.Equal(r.msgs[0], want) {
		t.Errorf("ListModels = %x, want %x", r.msgs[0], want)
	}
}

func TestGRPCGenerate(t *testing.T) {
	ts := newTestServer(t)

	// Unary: one finished response with every token.
	r := ts.call(t, "Generate", generateRequest("a", false, []int32{4, 5, 6, 7}, 8, 6)).ok(t)
	if len(r.msgs) != 1 {
		t.Fatalf("got %d responses, want 1", len(r.msgs))
	}
	g := decodeGenerateResponse(t, r.msgs[0])
	if !g.finished || !slices.Equal(g.ids, []int32{4, 5, 6}) {
		t.Errorf("response = %+v, want finished [4 5 6]", g)
	}
	for k, want := range map[string]string{
		"id":                `"a"`,
		"finish_reason":     `{"type":"stop","matched":6}`,
		"prompt_tokens":     "4",
		"completion_tokens": "3",
		"cached_tokens":     "1",
	} {
		if g.meta[k] != want {
			t.Errorf("meta_info[%s] = %q, want %q", k, g.meta[k], want)
		}
	}
	if _, err := strconv.ParseFloat(g.meta["e2e_latency"], 64); err != nil {
		t.Errorf("e2e_latency: %v", err)
	}

	// Streaming: one response per new token, then a finished one with none.
	r = ts.call(t, "Generate", generateRequest("b", true, []int32{4, 5, 6}, 2)).ok(t)
	if len(r.msgs) != 3 {
		t.Fatalf("got %d responses, want 3", len(r.msgs))
	}
	for i, want := range []int32{4, 5} {
		g := decodeGenerateResponse(t, r.msgs[i])
		if g.finished || !slices.Equal(g.ids, []int32{want}) || g.meta["finish_reason"] != "null" ||
			g.meta["completion_tokens"] != strconv.Itoa(i+1) {
			t.Errorf("response %d = %+v", i, g)
		}
	}
	g = decodeGenerateResponse(t, r.msgs[2])
	if !g.finished || len(g.ids) != 0 || g.meta["finish_reason"] != `{"type":"length","length":2}` {
		t.Errorf("final response = %+v", g)
	}

	// A request ID still running is refused, and IDs are reusable after.
	ts.call(t, "Generate", generateRequest("b", false, []int32{4}, 1)).ok(t)
}

func TestGRPCGenerateErrors(t *testing.T) {
	ts := newTestServer(t)
	tests := []struct {
		name string
		msg  []byte
		hdr  []string
		code int
		want string
	}{
		{"refused", readFixture(t, "generate_refuse_stop"), nil, codeInvalidArgument, "stop strings need the tokenizer"},
		{"empty input", generateRequest("", false, nil, 1), nil, codeInvalidArgument, "input_ids is empty"},
		{"negative token", generateRequest("", false, []int32{-1}, 1), nil, codeInvalidArgument, "is negative"},
		{"context length", generateRequest("", false, []int32{1, 2}, 255), nil, codeInvalidArgument, "exceeds the model's maximum context length of 256 tokens. You requested a total of 257 tokens"},
		{"validator", generateRequest("", false, []int32{666}, 1), nil, codeInvalidArgument, "token 666 is not allowed"},
		{"sampling", generateRequest("", false, []int32{1}, -1), nil, codeInvalidArgument, "max_new_tokens must be non-negative"},
		{"malformed", []byte{0x0a, 0x05}, nil, codeInvalidArgument, "decode GenerateRequest: truncated"},
		{"timeout", generateRequest("", false, []int32{blockToken}, 1), []string{"Grpc-Timeout", "20m"}, codeDeadlineExceeded, "deadline exceeded"},
		{"bad timeout", generateRequest("", false, []int32{1}, 1), []string{"Grpc-Timeout", "5x"}, codeInvalidArgument, "invalid grpc-timeout"},
		{"compressed", nil, []string{"Grpc-Encoding", "gzip"}, codeUnimplemented, "grpc-encoding gzip"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.name == "timeout" {
				go func() { <-ts.eng.started }()
			}
			ts.call(t, "Generate", tt.msg, tt.hdr...).fails(t, tt.code, tt.want)
		})
	}
}

func TestGRPCAbort(t *testing.T) {
	ts := newTestServer(t)
	done := make(chan grpcResult)
	go func() { done <- ts.call(t, "Generate", generateRequest("slow", true, []int32{blockToken}, 4)) }()
	if id := <-ts.eng.started; id != "slow" {
		t.Fatalf("started %q, want slow", id)
	}

	// FlushCache refuses while a request runs, as SGLang does.
	r := ts.call(t, "FlushCache", nil).ok(t)
	if !bytes.Equal(r.msgs[0], readFixture(t, "flush_cache_response_busy")) {
		t.Errorf("FlushCache while busy = %x", r.msgs[0])
	}

	ts.call(t, "Abort", nil).fails(t, codeInvalidArgument, "non-empty rid")
	r = ts.call(t, "Abort", readFixture(t, "abort_request_all")).ok(t)
	if !bytes.Equal(r.msgs[0], readFixture(t, "abort_response")) {
		t.Errorf("Abort = %x", r.msgs[0])
	}
	select {
	case res := <-done:
		res.fails(t, codeCancelled, "request aborted")
	case <-time.After(10 * time.Second):
		t.Fatal("aborted request did not end")
	}

	r = ts.call(t, "FlushCache", nil).ok(t)
	if !bytes.Equal(r.msgs[0], readFixture(t, "flush_cache_response")) {
		t.Errorf("FlushCache = %x", r.msgs[0])
	}
	if ts.eng.flushes != 1 {
		t.Errorf("engine flushed %d times, want 1", ts.eng.flushes)
	}
}

func TestGRPCProfile(t *testing.T) {
	ts := newTestServer(t)
	ts.call(t, "StopProfile", nil).fails(t, codeFailedPrecondition, "not in progress")
	r := ts.call(t, "StartProfile", readFixture(t, "start_profile_request")).ok(t)
	if !bytes.Equal(r.msgs[0], readFixture(t, "start_profile_response")) {
		t.Errorf("StartProfile = %x", r.msgs[0])
	}
	ts.call(t, "StartProfile", nil).fails(t, codeFailedPrecondition, "already in progress")
	r = ts.call(t, "StopProfile", nil).ok(t)
	if got := stringField(t, r.msgs[0], 1); got != "profile written" {
		t.Errorf("StopProfile message = %q", got)
	}
	ts.call(t, "StartProfile", nil).ok(t)
	ts.call(t, "StopProfile", nil).ok(t)
	if want := []string{"prof", "default-prof"}; strings.Join(ts.prof.dirs, ",") != strings.Join(want, ",") {
		t.Errorf("profile dirs = %q, want %q", ts.prof.dirs, want)
	}

	noProf, err := NewSGLangServer(&testEngine{}, SGLangConfig{ModelPath: "m", ContextLength: 8})
	if err != nil {
		t.Fatal(err)
	}
	ts.SGLangServer = noProf
	ts.grpc.Config.Handler = noProf.GRPC()
	ts.call(t, "StartProfile", nil).fails(t, codeUnimplemented, "profiling is not configured")
}

func TestGRPCUnimplemented(t *testing.T) {
	ts := newTestServer(t)
	for _, m := range []string{"TextGenerate", "Tokenize", "ChatComplete"} {
		ts.call(t, m, nil).fails(t, codeUnimplemented, "the frontend owns the tokenizer")
	}
	for _, m := range []string{"Embed", "GetLoad", "UpdateWeightsFromDisk", "NoSuchMethod"} {
		ts.call(t, m, nil).fails(t, codeUnimplemented, "method "+m+" is not implemented")
	}
}

func TestShutdown(t *testing.T) {
	ts := newTestServer(t)
	done := make(chan grpcResult)
	go func() { done <- ts.call(t, "Generate", generateRequest("", false, []int32{blockToken}, 4)) }()
	<-ts.eng.started

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if err := ts.Shutdown(ctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Shutdown = %v, want deadline exceeded", err)
	}
	(<-done).fails(t, codeCancelled, "server shut down")
	if ts.Healthy() {
		t.Error("healthy after shutdown")
	}
	r := ts.call(t, "HealthCheck", nil).ok(t)
	if len(r.msgs[0]) != 0 {
		t.Errorf("HealthCheck after shutdown = %x, want healthy false", r.msgs[0])
	}
	ts.call(t, "Generate", generateRequest("", false, []int32{1}, 1)).fails(t, codeUnavailable, "shutting down")
	if err := ts.Shutdown(context.Background()); err != nil {
		t.Errorf("second Shutdown = %v", err)
	}
}

func httpDo(t *testing.T, method, url, body string) (int, string) {
	t.Helper()
	req, err := http.NewRequest(method, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	return resp.StatusCode, string(b)
}

func TestHTTPGenerate(t *testing.T) {
	ts := newTestServer(t)
	code, body := httpDo(t, "POST", ts.http.URL+"/generate",
		`{"input_ids":[4,5,6],"rid":"h","sampling_params":{"max_new_tokens":8,"stop_token_ids":[5],"temperature":0,"skip_special_tokens":true}}`)
	if code != 200 {
		t.Fatalf("status %d: %s", code, body)
	}
	var resp struct {
		OutputIDs []int32                    `json:"output_ids"`
		MetaInfo  map[string]json.RawMessage `json:"meta_info"`
	}
	if err := json.Unmarshal([]byte(body), &resp); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(resp.OutputIDs, []int32{4, 5}) || string(resp.MetaInfo["finish_reason"]) != `{"type":"stop","matched":5}` ||
		string(resp.MetaInfo["id"]) != `"h"` || string(resp.MetaInfo["completion_tokens"]) != "2" {
		t.Errorf("response = %s", body)
	}

	// Streaming: cumulative output_ids per event, a finished event, then [DONE].
	code, body = httpDo(t, "POST", ts.http.URL+"/generate", `{"input_ids":[4,5,6],"stream":true,"sampling_params":{"max_new_tokens":2}}`)
	if code != 200 {
		t.Fatalf("status %d: %s", code, body)
	}
	var events []string
	sc := bufio.NewScanner(strings.NewReader(body))
	for sc.Scan() {
		if d, ok := strings.CutPrefix(sc.Text(), "data: "); ok {
			events = append(events, d)
		}
	}
	if len(events) != 4 || events[3] != "[DONE]" {
		t.Fatalf("events = %q", events)
	}
	for i, want := range [][]int32{{4}, {4, 5}, {4, 5}} {
		var ev httpGenerateResponse
		if err := json.Unmarshal([]byte(events[i]), &ev); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(ev.OutputIDs, want) {
			t.Errorf("event %d output_ids = %v, want %v", i, ev.OutputIDs, want)
		}
		finished := string(ev.MetaInfo["finish_reason"]) != "null"
		if finished != (i == 2) {
			t.Errorf("event %d finish_reason = %s", i, ev.MetaInfo["finish_reason"])
		}
	}
}

func TestHTTPGenerateRefusals(t *testing.T) {
	ts := newTestServer(t)
	tests := []struct {
		body string
		code int
		want string
	}{
		{`{"text":"hello"}`, 400, "text is not supported: the server takes token IDs"},
		{`{}`, 400, "input_ids is required"},
		{`{"input_ids":[[1],[2]]}`, 400, "batched input_ids is not supported"},
		{`{"input_ids":[1],"sampling_params":{"stop":["x"]}}`, 400, "stop is not supported"},
		{`{"input_ids":[1],"sampling_params":{"stop":[]}}`, 200, ""},
		{`{"input_ids":[1],"sampling_params":{"regex":"a"}}`, 400, "guided decoding is not supported"},
		{`{"input_ids":[1],"sampling_params":{"json_schema":"{}"}}`, 400, "guided decoding is not supported"},
		{`{"input_ids":[1],"sampling_params":{"n":2}}`, 400, "n=2 is not supported"},
		{`{"input_ids":[1],"sampling_params":{"logit_bias":{"1":2}}}`, 400, "logit_bias is not supported"},
		{`{"input_ids":[1],"return_logprob":true}`, 400, "return_logprob is not supported"},
		{`{"input_ids":[1],"return_logprob":false,"lora_path":null}`, 200, ""},
		{`{"input_ids":[1],"image_data":"x"}`, 400, "multimodal input is not supported"},
		{`{"input_ids":[1],"sampling_params":{"top_p":0}}`, 400, "top_p must be in (0, 1]"},
		{`{"input_ids":[1],"rid":["a"]}`, 400, "rid must be a string"},
		{`{"input_ids":[1],"sampling_params":{"max_new_tokens":256}}`, 400, "Requested token count exceeds the model's maximum context length of 256 tokens"},
		{`not json`, 400, "decode request"},
	}
	for _, tt := range tests {
		code, body := httpDo(t, "POST", ts.http.URL+"/generate", tt.body)
		if code != tt.code || !strings.Contains(body, tt.want) {
			t.Errorf("%s: %d %s, want %d containing %q", tt.body, code, body, tt.code, tt.want)
		}
		if code != 200 && !strings.HasPrefix(body, `{"error":{"message":`) {
			t.Errorf("%s: error body %s is not {\"error\":{\"message\":...}}", tt.body, body)
		}
	}
}

// TestHTTPAbort aborts an HTTP request through gRPC: the response finishes
// with reason abort.
func TestHTTPAbort(t *testing.T) {
	ts := newTestServer(t)
	type result struct {
		code int
		body string
	}
	done := make(chan result)
	go func() {
		c, b := httpDo(t, "POST", ts.http.URL+"/generate", `{"input_ids":[999],"rid":"x"}`)
		done <- result{c, b}
	}()
	<-ts.eng.started
	ts.call(t, "Abort", readFixture(t, "abort_request")).ok(t) // rid "req-1" does not match
	var e encoder
	e.string(1, "x")
	ts.call(t, "Abort", e.buf).ok(t)
	var r result
	select {
	case r = <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("aborted request did not end")
	}
	if r.code != 200 || !strings.Contains(r.body, `"finish_reason":{"type":"abort","message":"request aborted"}`) {
		t.Errorf("aborted response: %d %s", r.code, r.body)
	}
}

func TestHTTPEndpoints(t *testing.T) {
	ts := newTestServer(t)
	tests := []struct {
		method, path string
		code         int
		want         []string
	}{
		{"GET", "/health", 200, nil},
		{"GET", "/health_generate", 200, nil},
		{"GET", "/model_info", 200, []string{`"model_path":"models/m"`, `"tokenizer_path":"models/m"`, `"is_generation":true`}},
		{"GET", "/server_info", 200, []string{`"served_model_name":"served"`, `"context_length":256`, `"max_total_num_tokens":1024`}},
		{"GET", "/v1/models", 200, []string{`"object":"list"`, `"id":"served"`, `"root":"models/m"`, `"max_model_len":256`, `"owned_by":"sglang"`}},
		{"POST", "/flush_cache", 200, []string{"Cache flushed."}},
		{"GET", "/flush_cache", 200, []string{"Cache flushed."}},
		{"GET", "/generate", 405, nil},
		{"GET", "/nope", 404, nil},
	}
	for _, tt := range tests {
		code, body := httpDo(t, tt.method, ts.http.URL+tt.path, "")
		if code != tt.code {
			t.Errorf("%s %s: status %d, want %d: %s", tt.method, tt.path, code, tt.code, body)
		}
		for _, w := range tt.want {
			if !strings.Contains(body, w) {
				t.Errorf("%s %s: body %s lacks %s", tt.method, tt.path, body, w)
			}
		}
	}
	ts.Shutdown(context.Background())
	if code, _ := httpDo(t, "GET", ts.http.URL+"/health", ""); code != 503 {
		t.Errorf("/health after shutdown: %d, want 503", code)
	}
	if code, _ := httpDo(t, "GET", ts.http.URL+"/health_generate", ""); code != 503 {
		t.Errorf("/health_generate after shutdown: %d, want 503", code)
	}
}

func TestMetrics(t *testing.T) {
	ts := newTestServer(t)
	httpDo(t, "POST", ts.http.URL+"/generate", `{"input_ids":[1,2,3],"sampling_params":{"max_new_tokens":2}}`)
	httpDo(t, "POST", ts.http.URL+"/generate", `{"input_ids":[1,2,3,4],"stream":true,"sampling_params":{"max_new_tokens":8,"stop_token_ids":[3]}}`)
	ts.call(t, "Generate", generateRequest("", false, []int32{1, 2}, 2)).ok(t)

	code, body := httpDo(t, "GET", ts.http.URL+"/metrics", "")
	if code != 200 {
		t.Fatalf("status %d", code)
	}
	for _, want := range []string{
		"# TYPE sglang:prompt_tokens_total counter",
		`sglang:prompt_tokens_total{model_name="served",is_streaming="false"} 5`,
		`sglang:prompt_tokens_total{model_name="served",is_streaming="true"} 4`,
		`sglang:generation_tokens_total{model_name="served",is_streaming="false"} 4`,
		`sglang:generation_tokens_total{model_name="served",is_streaming="true"} 3`,
		`sglang:num_requests_total{model_name="served",is_streaming="false"} 2`,
		`sglang:num_requests_total{model_name="served",is_streaming="true"} 1`,
		`sglang:cached_tokens_total{model_name="served",cache_source="device"} 1`,
		`sglang:num_aborted_requests_total{model_name="served"} 0`,
		`sglang:num_running_reqs{model_name="served"} 0`,
		"# TYPE sglang:time_to_first_token_seconds histogram",
		`sglang:time_to_first_token_seconds_bucket{le="0.1",model_name="served",is_streaming="false"} 2`,
		`sglang:time_to_first_token_seconds_bucket{le="+Inf",model_name="served",is_streaming="true"} 1`,
		`sglang:time_to_first_token_seconds_count{model_name="served",is_streaming="false"} 2`,
		`sglang:e2e_request_latency_seconds_count{model_name="served",is_streaming="true"} 1`,
		`sglang:inter_token_latency_seconds_count{model_name="served"} 4`,
	} {
		if !strings.Contains(body, want+"\n") {
			t.Errorf("metrics lack %s", want)
		}
	}
}

// TestFitContext follows SGLang's length checks and max_new_tokens cap; see
// Server.fitContext for the upstream code each case exercises.
func TestFitContext(t *testing.T) {
	tests := []struct {
		name           string
		maxTotal       int // KV capacity; 0 for none
		input          int
		maxNew, minNew int32
		explicit       bool // max_new_tokens given by the request
		wantMax        int32
		wantMin        int32
		wantErr        string
	}{
		{"prompt fills context", 0, 64, 128, 0, false, 0, 0,
			"The input (64 tokens) is longer than the model's context length (64 tokens)."},
		{"explicit total over context", 0, 2, 63, 0, true, 0, 0,
			"You requested a total of 65 tokens: 2 tokens from the input messages and 63 tokens for the completion."},
		{"explicit total at context is capped", 0, 2, 62, 0, true, 60, 0, ""},
		{"default is capped", 0, 10, 128, 0, false, 52, 0, ""},
		{"zero stays zero", 0, 10, 0, 0, true, 0, 0, ""},
		{"min_new_tokens follows the cap", 0, 57, 128, 10, false, 5, 5, ""},
		{"prompt at max_req_input_len", 0, 58, 1, 0, true, 0, 0,
			"Input length (58 tokens) exceeds the maximum allowed length (57 tokens). This model's maximum context length is 57 tokens on this server."},
		{"KV capacity caps", 32, 10, 128, 0, false, 20, 0, ""},
		{"KV capacity refuses", 32, 26, 1, 0, true, 0, 0, "exceeds the maximum allowed length (25 tokens)"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s, err := NewSGLangServer(&testEngine{}, SGLangConfig{ModelPath: "m", ContextLength: 64, MaxTotalTokens: tt.maxTotal})
			if err != nil {
				t.Fatal(err)
			}
			req := &Request{Input: make([]int32, tt.input), Sampling: DefaultSampling()}
			req.Sampling.MaxNewTokens, req.Sampling.MinNewTokens, req.Sampling.maxNewTokensSet = tt.maxNew, tt.minNew, tt.explicit
			err = s.check(req)
			if tt.wantErr != "" {
				var se *statusError
				if !errors.As(err, &se) || se.code != codeInvalidArgument || !strings.Contains(se.msg, tt.wantErr) {
					t.Fatalf("err = %v, want INVALID_ARGUMENT containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if req.Sampling.MaxNewTokens != tt.wantMax || req.Sampling.MinNewTokens != tt.wantMin {
				t.Errorf("max_new_tokens, min_new_tokens = %d, %d; want %d, %d",
					req.Sampling.MaxNewTokens, req.Sampling.MinNewTokens, tt.wantMax, tt.wantMin)
			}
		})
	}
}

func TestNew(t *testing.T) {
	tests := []struct {
		eng  SGLangEngine
		cfg  SGLangConfig
		want string
	}{
		{nil, SGLangConfig{ModelPath: "m", ContextLength: 1}, "nil engine"},
		{&testEngine{}, SGLangConfig{ContextLength: 1}, "no model path"},
		{&testEngine{}, SGLangConfig{ModelPath: "m"}, "context length 0 is not positive"},
	}
	for _, tt := range tests {
		if _, err := NewSGLangServer(tt.eng, tt.cfg); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("NewSGLangServer(%+v) = %v, want %q", tt.cfg, err, tt.want)
		}
	}
}

func TestPercentEncode(t *testing.T) {
	if got, want := percentEncode("a%b\ncé"), "a%25b%0Ac%C3%A9"; got != want {
		t.Errorf("percentEncode = %q, want %q", got, want)
	}
}

func TestHTTPProfile(t *testing.T) {
	ts := newTestServer(t)
	tests := []struct {
		method, path, body string
		code               int
		want               string
	}{
		{"POST", "/stop_profile", "", 400, "profiling is not in progress"},
		{"POST", "/start_profile", `{"output_dir":"prof","activities":["CPU","GPU"],"with_stack":true}`, 200, "Start profiling.\n"},
		{"POST", "/start_profile", "", 400, "profiling is already in progress"},
		{"POST", "/stop_profile", "", 200, "profile written\n"},
		{"GET", "/start_profile", "", 200, "Start profiling.\n"},
		{"GET", "/stop_profile", "", 200, "profile written\n"},
		{"POST", "/start_profile", `{"num_steps":5}`, 400, "num_steps is not supported"},
		{"POST", "/start_profile", `{"start_step":1}`, 400, "start_step is not supported"},
		{"POST", "/start_profile", `{"profile_by_stage":true}`, 400, "profile_by_stage is not supported"},
		{"POST", "/start_profile", `{"num_steps":null,"profile_by_stage":false}`, 200, "Start profiling.\n"},
		{"POST", "/stop_profile", "", 200, "profile written\n"},
		{"POST", "/start_profile", `[`, 400, "decode request"},
	}
	for _, tt := range tests {
		code, body := httpDo(t, tt.method, ts.http.URL+tt.path, tt.body)
		if code != tt.code || !strings.Contains(body, tt.want) {
			t.Errorf("%s %s %s: %d %q, want %d containing %q", tt.method, tt.path, tt.body, code, body, tt.code, tt.want)
		}
	}
	if want := "prof,default-prof,default-prof"; strings.Join(ts.prof.dirs, ",") != want {
		t.Errorf("profile dirs = %q, want %s", ts.prof.dirs, want)
	}

	noProf, err := NewSGLangServer(&testEngine{}, SGLangConfig{ModelPath: "m", ContextLength: 8})
	if err != nil {
		t.Fatal(err)
	}
	ts.http.Config.Handler = noProf.HTTP()
	if code, body := httpDo(t, "POST", ts.http.URL+"/start_profile", ""); code != 501 || !strings.Contains(body, "profiling is not configured") {
		t.Errorf("start_profile without a profiler: %d %s", code, body)
	}
}

// TestGenerateCapsMaxNewTokens checks that the engine sees max_new_tokens
// capped to the context, as SGLang's scheduler caps it.
func TestGenerateCapsMaxNewTokens(t *testing.T) {
	ts := newTestServer(t) // context 256, KV capacity 1024: max_req_len 255
	input := make([]int32, 245)
	for i := range input {
		input[i] = int32(i + 1)
	}
	b, err := json.Marshal(map[string]any{"input_ids": input})
	if err != nil {
		t.Fatal(err)
	}
	code, body := httpDo(t, "POST", ts.http.URL+"/generate", string(b))
	if code != 200 {
		t.Fatalf("status %d: %s", code, body)
	}
	// The default max_new_tokens of 128 is capped at 255 - 245 - 1 = 9.
	if !strings.Contains(body, `"completion_tokens":9,`) || !strings.Contains(body, `"finish_reason":{"type":"length","length":9}`) {
		t.Errorf("response = %s, want 9 tokens", body)
	}
}
