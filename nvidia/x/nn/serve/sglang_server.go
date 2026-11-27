package serve

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/host/otlp"
)

// Config describes the model a [Server] serves.
type SGLangConfig struct {
	// ModelPath is reported as model_path. It is required.
	ModelPath string
	// TokenizerPath is reported as tokenizer_path. The default is ModelPath.
	TokenizerPath string
	// ServedModelName is the model ID in /v1/models and ListModels and the
	// model_name metric label. The default is ModelPath.
	ServedModelName string
	// ContextLength bounds prompt plus output tokens. It is required.
	ContextLength int
	// MaxTotalTokens is the engine's KV capacity in tokens, reported as
	// max_total_num_tokens when positive.
	MaxTotalTokens int
	// Version is reported as version in the server info.
	Version string

	// Profiler serves StartProfile and StopProfile. Without one, they fail.
	Profiler Profiler
	// ProfileDir is where a profile goes when StartProfile names no directory.
	ProfileDir string

	// Debug enables optional diagnostic and hot-swap HTTP routes.
	Debug       DebugHandlers
	DebugRoutes DebugRoutes

	// Tracer records a span per generation request. It may be nil.
	Tracer *otlp.Tracer
}

// A Server serves an [Engine] through SGLang's worker interfaces.
// Use [New] to make one.
type SGLangServer struct {
	eng     SGLangEngine
	cfg     SGLangConfig
	metrics *metrics

	mu      sync.Mutex
	running map[string]context.CancelCauseFunc
	closing bool
	idle    chan struct{} // closed when running empties during shutdown

	profMu   sync.Mutex
	profiled bool
}

// New returns a server for eng.
func NewSGLangServer(eng SGLangEngine, cfg SGLangConfig) (*SGLangServer, error) {
	if (cfg.Debug.GPUVis != nil || cfg.Debug.HotSwap != nil) && (cfg.DebugRoutes.GPUVis != nil || cfg.DebugRoutes.Snapshot != nil || cfg.DebugRoutes.Telemetry != nil || cfg.DebugRoutes.Admission != nil || cfg.DebugRoutes.Hotswap != nil) {
		return nil, errors.New("serve: configure one set of debug routes")
	}
	if err := cfg.DebugRoutes.validate(); err != nil {
		return nil, err
	}
	if eng == nil {
		return nil, errors.New("sglangserver: nil engine")
	}
	if cfg.ModelPath == "" {
		return nil, errors.New("sglangserver: no model path")
	}
	if cfg.ContextLength <= 0 {
		return nil, fmt.Errorf("sglangserver: context length %d is not positive", cfg.ContextLength)
	}
	if cfg.TokenizerPath == "" {
		cfg.TokenizerPath = cfg.ModelPath
	}
	if cfg.ServedModelName == "" {
		cfg.ServedModelName = cfg.ModelPath
	}
	return &SGLangServer{
		eng:     eng,
		cfg:     cfg,
		metrics: newMetrics(cfg.ServedModelName),
		running: make(map[string]context.CancelCauseFunc),
	}, nil
}

// Healthy reports whether s accepts new requests.
func (s *SGLangServer) Healthy() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return !s.closing
}

// Shutdown stops accepting requests and waits for running ones to finish.
// If ctx is done first, Shutdown aborts them and returns ctx's error.
func (s *SGLangServer) Shutdown(ctx context.Context) error {
	s.mu.Lock()
	s.closing = true
	if len(s.running) == 0 {
		s.mu.Unlock()
		return nil
	}
	if s.idle == nil {
		s.idle = make(chan struct{})
	}
	idle := s.idle
	s.mu.Unlock()

	select {
	case <-idle:
		return nil
	case <-ctx.Done():
		s.abort("", true, errShutdown)
		return ctx.Err()
	}
}

var (
	errAborted  = errors.New("request aborted")
	errShutdown = errors.New("server shut down")
)

// register records a running request, assigning its ID if it has none.
func (s *SGLangServer) register(req *Request, cancel context.CancelCauseFunc) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closing {
		return &statusError{codeUnavailable, "server is shutting down"}
	}
	if req.ID == "" {
		var b [16]byte
		rand.Read(b[:])
		req.ID = hex.EncodeToString(b[:])
	}
	if _, dup := s.running[req.ID]; dup {
		return invalidf("duplicate request id %q", req.ID)
	}
	s.running[req.ID] = cancel
	s.metrics.running.Store(int64(len(s.running)))
	return nil
}

func (s *SGLangServer) unregister(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.running, id)
	s.metrics.running.Store(int64(len(s.running)))
	if len(s.running) == 0 && s.idle != nil {
		close(s.idle)
		s.idle = nil
	}
}

// abort cancels the request with the given ID, or every request if all is set.
func (s *SGLangServer) abort(id string, all bool, cause error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for rid, cancel := range s.running {
		if all || rid == id {
			cancel(cause)
		}
	}
}

// A generation is the outcome of [Server.generate].
type generation struct {
	Finish
	id         string
	output     []int32
	prompt     int
	completion int
	elapsed    time.Duration
}

// generate checks req and runs it on the engine. It calls emit with each new
// batch of tokens and the tokens so far. An error is a *statusError.
func (s *SGLangServer) generate(ctx context.Context, req *Request, emit func(tokens, all []int32) error) (g *generation, err error) {
	start := time.Now()
	if err := s.check(req); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	if err := s.register(req, cancel); err != nil {
		return nil, err
	}
	defer s.unregister(req.ID)

	var (
		all   []int32
		first time.Time
		last  = start
	)
	ctx, span := s.startSpan(ctx, req)
	defer func() {
		var ttft time.Duration
		if !first.IsZero() {
			ttft = first.Sub(start)
		}
		endSpan(span, g, ttft, err)
	}()
	fin, err := s.eng.Generate(ctx, req, func(tokens []int32) error {
		if len(tokens) == 0 {
			return nil
		}
		now := time.Now()
		if first.IsZero() {
			first = now
		} else {
			s.metrics.itl.observeN(now.Sub(last).Seconds()/float64(len(tokens)), len(tokens))
		}
		last = now
		all = append(all, tokens...)
		return emit(tokens, all)
	})
	g = &generation{Finish: fin, id: req.ID, output: all, prompt: len(req.Input), completion: len(all), elapsed: time.Since(start)}
	if err == nil {
		switch fin.Reason {
		case FinishStop, FinishLength, FinishAbort:
		default:
			err = fmt.Errorf("engine returned finish reason %q", fin.Reason)
		}
	}
	if err != nil {
		s.metrics.aborted.Add(1)
		switch cause := context.Cause(ctx); {
		case errors.Is(cause, errAborted), errors.Is(cause, errShutdown):
			return g, &statusError{codeCancelled, cause.Error()}
		case errors.Is(ctx.Err(), context.DeadlineExceeded):
			return g, &statusError{codeDeadlineExceeded, ctx.Err().Error()}
		case ctx.Err() != nil:
			return g, &statusError{codeCancelled, ctx.Err().Error()}
		}
		var se *statusError
		if errors.As(err, &se) {
			return g, se
		}
		return g, &statusError{codeInternal, "engine: " + err.Error()}
	}
	if fin.Reason == FinishAbort {
		s.metrics.aborted.Add(1)
	}
	m := s.metrics.stream(req.Stream)
	m.requests.Add(1)
	m.prompt.Add(int64(g.prompt))
	m.generation.Add(int64(g.completion))
	s.metrics.cached.Add(int64(fin.CachedTokens))
	if !first.IsZero() {
		m.ttft.observe(first.Sub(start).Seconds())
	}
	m.e2e.observe(g.elapsed.Seconds())
	return g, nil
}

// check validates req before it is admitted.
func (s *SGLangServer) check(req *Request) error {
	if len(req.Input) == 0 {
		return invalidf("input_ids is empty")
	}
	for i, t := range req.Input {
		if t < 0 {
			return invalidf("input_ids[%d] = %d is negative", i, t)
		}
	}
	if err := req.Sampling.Validate(); err != nil {
		return invalidf("sampling_params: %v", err)
	}
	if err := s.fitContext(req); err != nil {
		return err
	}
	if v, ok := s.eng.(RequestValidator); ok {
		if err := v.Validate(req); err != nil {
			return invalidf("%v", err)
		}
	}
	return nil
}

// fitContext checks req's length against the context as SGLang does
// without --allow-auto-truncate, and lowers MaxNewTokens to fit.
// The checks and messages follow sgl-project/sglang at 8550edb467ec:
//
//   - python/sglang/srt/managers/tokenizer_manager.py, _validate_one_request:
//     refuse a prompt of context_len tokens or more, and refuse an explicit
//     max_new_tokens that with the prompt exceeds context_len;
//   - python/sglang/srt/managers/tp_worker.py: max_req_len is
//     min(context_len, KV capacity) - 1, and max_req_input_len is max_req_len - 5;
//   - python/sglang/srt/managers/utils.py, validate_input_length: refuse a
//     prompt of max_req_input_len tokens or more;
//   - python/sglang/srt/managers/scheduler.py, init_req_max_new_tokens:
//     cap max_new_tokens, given or default, at max_req_len - prompt - 1,
//     and min_new_tokens at max_new_tokens.
//
// SGLang reports the third check as an abort with status 400; the server
// reports it as INVALID_ARGUMENT before generation, like the first two.
func (s *SGLangServer) fitContext(req *Request) error {
	n, ctx := len(req.Input), s.cfg.ContextLength
	if n >= ctx {
		return invalidf("The input (%d tokens) is longer than the model's context length (%d tokens).", n, ctx)
	}
	sp := &req.Sampling
	if sp.maxNewTokensSet && int(sp.MaxNewTokens)+n > ctx {
		return invalidf("Requested token count exceeds the model's maximum context length of %d tokens. "+
			"You requested a total of %d tokens: %d tokens from the input messages and %d tokens for the completion. "+
			"Please reduce the number of tokens in the input messages or the completion to fit within the limit.",
			ctx, int(sp.MaxNewTokens)+n, n, sp.MaxNewTokens)
	}
	maxReqLen, maxReqInputLen := s.maxReqLen()
	if n >= maxReqInputLen {
		return invalidf("Input length (%d tokens) exceeds the maximum allowed length (%d tokens). "+
			"This model's maximum context length is %d tokens on this server. "+
			"Use a shorter input or enable --allow-auto-truncate.", n, maxReqInputLen-1, maxReqInputLen-1)
	}
	sp.MaxNewTokens = int32(max(0, min(int(sp.MaxNewTokens), maxReqLen-n-1)))
	sp.MinNewTokens = min(sp.MinNewTokens, sp.MaxNewTokens)
	return nil
}

// maxReqLen returns SGLang's max_req_len and max_req_input_len.
func (s *SGLangServer) maxReqLen() (maxReqLen, maxReqInputLen int) {
	maxReqLen = s.cfg.ContextLength - 1
	if s.cfg.MaxTotalTokens > 0 {
		maxReqLen = min(maxReqLen, s.cfg.MaxTotalTokens-1)
	}
	return maxReqLen, maxReqLen - 5
}

// flush drops the engine's cache. SGLang refuses while requests run.
func (s *SGLangServer) flush(ctx context.Context) error {
	s.mu.Lock()
	n := len(s.running)
	s.mu.Unlock()
	if n > 0 {
		return &statusError{codeFailedPrecondition, fmt.Sprintf("cache not flushed: %d requests running", n)}
	}
	if err := s.eng.Flush(ctx); err != nil {
		return &statusError{codeInternal, "flush cache: " + err.Error()}
	}
	return nil
}

func (s *SGLangServer) startProfile(dir string) (string, error) {
	if s.cfg.Profiler == nil {
		return "", &statusError{codeUnimplemented, "profiling is not configured"}
	}
	if dir == "" {
		dir = s.cfg.ProfileDir
	}
	if dir == "" {
		return "", invalidf("no output_dir and no default profile directory")
	}
	s.profMu.Lock()
	defer s.profMu.Unlock()
	if s.profiled {
		return "", &statusError{codeFailedPrecondition, "profiling is already in progress"}
	}
	if err := s.cfg.Profiler.Start(dir); err != nil {
		return "", &statusError{codeInternal, "start profile: " + err.Error()}
	}
	s.profiled = true
	return "Start profiling.", nil
}

func (s *SGLangServer) stopProfile() (string, error) {
	if s.cfg.Profiler == nil {
		return "", &statusError{codeUnimplemented, "profiling is not configured"}
	}
	s.profMu.Lock()
	defer s.profMu.Unlock()
	if !s.profiled {
		return "", &statusError{codeFailedPrecondition, "profiling is not in progress"}
	}
	s.profiled = false
	summary, err := s.cfg.Profiler.Stop()
	if err != nil {
		return "", &statusError{codeInternal, "stop profile: " + err.Error()}
	}
	if summary == "" {
		summary = "Stop profiling."
	}
	return summary, nil
}

// gRPC status codes, which the HTTP API maps to HTTP status codes.
const (
	codeOK                 = 0
	codeCancelled          = 1
	codeInvalidArgument    = 3
	codeDeadlineExceeded   = 4
	codeResourceExhausted  = 8
	codeFailedPrecondition = 9
	codeUnimplemented      = 12
	codeInternal           = 13
	codeUnavailable        = 14
)

// A statusError is an error with a gRPC status code.
type statusError struct {
	code int
	msg  string
}

func (e *statusError) Error() string { return e.msg }

func invalidf(format string, args ...any) error {
	return &statusError{codeInvalidArgument, fmt.Sprintf(format, args...)}
}

// unsupported is the error for an SGLang feature this package refuses.
func unsupported(feature, why string) error {
	return &statusError{codeInvalidArgument, feature + " is not supported: " + why}
}

const noTokenizer = "the server takes token IDs; the frontend owns the tokenizer"
