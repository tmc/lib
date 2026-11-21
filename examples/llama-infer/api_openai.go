//go:build !tpu

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"runtime"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// ChatMessage represents a single message in the chat history.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ChatCompletionRequest is the incoming payload for /v1/chat/completions.
type ChatCompletionRequest struct {
	Model    string        `json:"model"`
	Messages []ChatMessage `json:"messages"`
	Prompt   string        `json:"prompt,omitempty"`
	User     string        `json:"user,omitempty"`
	// MaxCompletionTokens limits the completion length. It takes
	// precedence over MaxTokens, the older spelling.
	MaxCompletionTokens int `json:"max_completion_tokens,omitempty"`
	MaxTokens           int `json:"max_tokens,omitempty"`
	// Temperature, TopP, TopK, MinP and Seed are the sampling parameters.
	// An absent or zero temperature selects the greedy argmax token; see
	// SamplerConfig for the rest.
	Temperature *float32 `json:"temperature,omitempty"`
	TopP        *float32 `json:"top_p,omitempty"`
	TopK        *int     `json:"top_k,omitempty"`
	MinP        *float32 `json:"min_p,omitempty"`
	Seed        *int64   `json:"seed,omitempty"`
	// PresencePenalty through TopLogprobs are decoded only so that a
	// request using them is refused; see unsupported.
	PresencePenalty   *float32           `json:"presence_penalty,omitempty"`
	FrequencyPenalty  *float32           `json:"frequency_penalty,omitempty"`
	RepetitionPenalty *float32           `json:"repetition_penalty,omitempty"`
	LogitBias         map[string]float32 `json:"logit_bias,omitempty"`
	N                 *int               `json:"n,omitempty"`
	// Logprobs is a bool for chat completions and an int for completions.
	Logprobs    json.RawMessage `json:"logprobs,omitempty"`
	TopLogprobs *int            `json:"top_logprobs,omitempty"`
	// LogprobsMode is "raw" or "processed" (see -serve-logprobs); empty
	// takes the server's mode.
	LogprobsMode string `json:"logprobs_mode,omitempty"`
	Stream       bool   `json:"stream,omitempty"`
	// StreamOptions.IncludeUsage adds a final chunk carrying usage.
	StreamOptions *StreamOptions `json:"stream_options,omitempty"`
	// Stop ends generation at the first occurrence of any of its strings,
	// which are not included in the output.
	Stop StopList `json:"stop,omitempty"`
	// IgnoreEOS generates exactly the completion limit's tokens.
	IgnoreEOS bool `json:"ignore_eos,omitempty"`
	// MinTokens is the number of tokens generated before end of sequence
	// is honored.
	MinTokens int `json:"min_tokens,omitempty"`
	// ExecutionNodeID selects where this request runs. An omitted value or
	// "local" runs on this server; a registered peer ID runs remotely.
	ExecutionNodeID string `json:"execution_node_id,omitempty"`
	// KVSession names the agent branch the request belongs to, for
	// branch-aware prefix cache eviction.
	KVSession *KVSession `json:"kv_session,omitempty"`
}

// StreamOptions configures a streaming response.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// StopList is the OpenAI stop parameter: a string or a list of strings.
type StopList []string

func (l *StopList) UnmarshalJSON(b []byte) error {
	var one string
	if err := json.Unmarshal(b, &one); err == nil {
		*l = StopList{one}
		return nil
	}
	var many []string
	if err := json.Unmarshal(b, &many); err != nil {
		return fmt.Errorf("stop must be a string or a list of strings")
	}
	*l = many
	return nil
}

// Usage counts the tokens of a completion.
type Usage struct {
	PromptTokens        int                  `json:"prompt_tokens"`
	CompletionTokens    int                  `json:"completion_tokens"`
	TotalTokens         int                  `json:"total_tokens"`
	PromptTokensDetails *PromptTokensDetails `json:"prompt_tokens_details,omitempty"`
}

// PromptTokensDetails is OpenAI's usage.prompt_tokens_details.
type PromptTokensDetails struct {
	// CachedTokens is how many prompt tokens the prefix cache served.
	CachedTokens int `json:"cached_tokens"`
}

// newUsage returns the usage of a request. Cached is the number of prompt
// tokens a prefix cache served, or nil when the serving path did not look
// one up; then prompt_tokens_details is omitted, since 0 would claim no
// reuse.
func newUsage(prompt, completion int, cached *int) Usage {
	u := Usage{PromptTokens: prompt, CompletionTokens: completion, TotalTokens: prompt + completion}
	if cached != nil {
		u.PromptTokensDetails = &PromptTokensDetails{CachedTokens: *cached}
	}
	return u
}

// firstTokenCached returns the cached prompt tokens tok reports, or nil
// if its backend did not measure them.
func firstTokenCached(tok continuousbatch.Token) *int {
	if !tok.CachedPromptKnown {
		return nil
	}
	n := tok.CachedPromptTokens
	return &n
}

// ChatCompletionChoice is a single generation candidate.
type ChatCompletionChoice struct {
	Index        int             `json:"index"`
	Message      ChatMessage     `json:"message"`
	Logprobs     *ChoiceLogprobs `json:"logprobs,omitempty"`
	FinishReason string          `json:"finish_reason"`
}

// NodeRouting is a legacy advisory prefill/decode role plan. It does not
// identify where a completion ran; new responses use ExecutionTarget instead.
type NodeRouting struct {
	PrefillNodeID   string  `json:"prefill_node_id"`
	PrefillPlatform string  `json:"prefill_platform"`
	PrefillTFLOPs   float64 `json:"prefill_tflops"`
	DecodeNodeID    string  `json:"decode_node_id"`
	DecodePlatform  string  `json:"decode_platform"`
	DecodeBandwidth float64 `json:"decode_bandwidth_gbs"`
	TotalNodes      int     `json:"total_nodes"`
	Reason          string  `json:"reason"`
}

// ExecutionTarget identifies the node that ran a completion.
// It is distinct from an advisory prefill/decode role plan.
type ExecutionTarget struct {
	NodeID   string `json:"node_id"`
	Platform string `json:"platform"`
	Local    bool   `json:"local"`
}

// ExecutionNode describes one currently registered execution target.
type ExecutionNode struct {
	ExecutionTarget
	Available bool   `json:"available"`
	Reason    string `json:"reason,omitempty"`
}

// ExecutionNodesResponse lists the local server and registered mesh peers.
type ExecutionNodesResponse struct {
	Self  ExecutionNode   `json:"self"`
	Peers []ExecutionNode `json:"peers"`
}

// ChatCompletionResponse is the non-streaming response format.
type ChatCompletionResponse struct {
	ID                  string                 `json:"id"`
	Object              string                 `json:"object"`
	Created             int64                  `json:"created"`
	Model               string                 `json:"model"`
	Choices             []ChatCompletionChoice `json:"choices"`
	Usage               Usage                  `json:"usage"`
	Execution           *ExecutionTarget       `json:"execution_target,omitempty"`
	TokenIDs            []int32                `json:"token_ids,omitempty"`
	NodeRouting         *NodeRouting           `json:"node_routing,omitempty"`
	CandidateGeneration uint64                 `json:"candidate_generation"`
	CandidateLabel      string                 `json:"candidate_label,omitempty"`
}

// A CompletionResponse is a whole /v1/completions response. It carries
// the same extensions as ChatCompletionResponse.
type CompletionResponse struct {
	ID                  string             `json:"id"`
	Object              string             `json:"object"` // "text_completion"
	Created             int64              `json:"created"`
	Model               string             `json:"model"`
	Choices             []CompletionChoice `json:"choices"`
	Usage               Usage              `json:"usage"`
	Execution           *ExecutionTarget   `json:"execution_target,omitempty"`
	TokenIDs            []int32            `json:"token_ids,omitempty"`
	CandidateGeneration uint64             `json:"candidate_generation"`
	CandidateLabel      string             `json:"candidate_label,omitempty"`
}

// A CompletionChoice is one choice of a CompletionResponse. Logprobs is
// null unless the request asked for logprobs.
type CompletionChoice struct {
	Text         string          `json:"text"`
	Index        int             `json:"index"`
	Logprobs     *ChoiceLogprobs `json:"logprobs"`
	FinishReason string          `json:"finish_reason"`
}

// ChatCompletionChunkChoice represents a delta chunk in SSE streaming.
// A /v1/completions stream carries Text instead of Delta.
type ChatCompletionChunkChoice struct {
	Index        int          `json:"index"`
	Delta        *ChatMessage `json:"delta,omitempty"`
	Text         *string      `json:"text,omitempty"`
	FinishReason *string      `json:"finish_reason"`
}

// ChatCompletionChunk is the SSE stream chunk format.
type ChatCompletionChunk struct {
	ID                       string                      `json:"id"`
	Object                   string                      `json:"object"`
	Created                  int64                       `json:"created"`
	Model                    string                      `json:"model"`
	Choices                  []ChatCompletionChunkChoice `json:"choices"`
	Usage                    *Usage                      `json:"usage,omitempty"`
	Execution                *ExecutionTarget            `json:"execution_target,omitempty"`
	NodeRouting              *NodeRouting                `json:"node_routing,omitempty"`
	CandidateGeneration      uint64                      `json:"candidate_generation"`
	CandidateLabel           string                      `json:"candidate_label,omitempty"`
	StepID                   uint64                      `json:"step_id,omitempty"`
	TokenStepIDs             []uint64                    `json:"token_step_ids,omitempty"`
	SettingsGeneration       uint64                      `json:"settings_generation,omitempty"`
	TokenSettingsGenerations []uint64                    `json:"token_settings_generations,omitempty"`
	AdmissionStepID          uint64                      `json:"admission_step_id,omitempty"`
}

// ErrorResponse is an OpenAI-style error: the body of a failed request, or
// the event a stream sends when generation fails after the response has
// begun.
type ErrorResponse struct {
	Error ErrorDetail `json:"error"`
}

// ErrorDetail describes an error. Type is "invalid_request_error" for a
// request the server will never accept and "server_error" otherwise.
// Param names the request field at fault and Code classifies the error;
// as in OpenAI's responses, each is null when it does not apply.
type ErrorDetail struct {
	Message string  `json:"message"`
	Type    string  `json:"type"`
	Param   *string `json:"param"`
	Code    *string `json:"code"`
}

// nullable returns a pointer to s, or nil for the empty string.
func nullable(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

// writeError writes an ErrorResponse with the given status.
func writeError(w http.ResponseWriter, status int, detail ErrorDetail) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(ErrorResponse{Error: detail})
}

// writeInvalidRequest writes a 400 invalid_request_error about param.
func writeInvalidRequest(w http.ResponseWriter, param string, err error) {
	writeError(w, http.StatusBadRequest, ErrorDetail{Message: err.Error(), Type: "invalid_request_error", Param: nullable(param)})
}

// writeGenerationError writes the status for a generation that failed
// before any of its response was written.
func writeGenerationError(w http.ResponseWriter, err error) {
	status := http.StatusInternalServerError
	if errors.Is(err, continuousbatch.ErrQueueFull) {
		status = http.StatusServiceUnavailable
	}
	writeError(w, status, ErrorDetail{Message: err.Error(), Type: "server_error"})
}

// ModelObject represents a model descriptor in /v1/models.
type ModelObject struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

// ModelsResponse is the response payload for /v1/models.
type ModelsResponse struct {
	Object string        `json:"object"`
	Data   []ModelObject `json:"data"`
}

func executionTargetFromTelemetry(node NodeTelemetry, local bool) ExecutionTarget {
	platform := node.OS + "/" + node.Arch
	if node.OS == "" || node.Arch == "" {
		platform = runtime.GOOS + "/" + runtime.GOARCH
	}
	return ExecutionTarget{
		NodeID:   node.NodeID,
		Platform: platform,
		Local:    local,
	}
}

func (s *TelemetryServer) executionNodes() ExecutionNodesResponse {
	local := ExecutionNode{
		ExecutionTarget: ExecutionTarget{
			NodeID:   "local",
			Platform: runtime.GOOS + "/" + runtime.GOARCH,
			Local:    true,
		},
		Available: true,
	}
	if s.clusterNode == nil {
		return ExecutionNodesResponse{Self: local}
	}

	mesh := s.clusterNode.MeshState()
	local.ExecutionTarget = executionTargetFromTelemetry(mesh.SelfNode, true)
	peers := make([]ExecutionNode, 0, len(mesh.Peers))
	for _, peer := range mesh.Peers {
		node := ExecutionNode{ExecutionTarget: executionTargetFromTelemetry(peer, false)}
		if _, err := s.clusterNode.PeerAddr(peer.NodeID); err != nil {
			node.Reason = err.Error()
		} else {
			node.Available = true
		}
		peers = append(peers, node)
	}
	return ExecutionNodesResponse{Self: local, Peers: peers}
}

func (s *TelemetryServer) resolveExecutionTarget(nodeID string) (ExecutionTarget, error) {
	selection := strings.TrimSpace(nodeID)
	nodes := s.executionNodes()
	if selection == "" || selection == "local" {
		return nodes.Self.ExecutionTarget, nil
	}
	if selection == nodes.Self.NodeID {
		return ExecutionTarget{}, fmt.Errorf("execution node %q is this server; use \"local\" or omit execution_node_id", selection)
	}
	for _, peer := range nodes.Peers {
		if peer.NodeID != selection {
			continue
		}
		if !peer.Available {
			return ExecutionTarget{}, fmt.Errorf("execution node %q is unavailable: %s", selection, peer.Reason)
		}
		return peer.ExecutionTarget, nil
	}
	return ExecutionTarget{}, fmt.Errorf("unknown execution node %q", selection)
}

func (s *TelemetryServer) handleExecutionNodes(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	_ = json.NewEncoder(w).Encode(s.executionNodes())
}

func (s *TelemetryServer) handleV1Models(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Access-Control-Allow-Origin", "*")

	var data []ModelObject
	if s.clusterNode != nil {
		for _, m := range s.clusterNode.SelfTelemetry().AvailableModels {
			data = append(data, ModelObject{
				ID:      m.ModelID,
				Object:  "model",
				Created: time.Now().Unix(),
				OwnedBy: "huggingface",
			})
		}
	}
	if len(data) == 0 {
		data = []ModelObject{
			{
				ID:      s.cfg.Name,
				Object:  "model",
				Created: time.Now().Unix(),
				OwnedBy: "tmc/lib",
			},
		}
	}

	resp := ModelsResponse{
		Object: "list",
		Data:   data,
	}
	_ = json.NewEncoder(w).Encode(resp)
}

func (s *TelemetryServer) handleV1ChatCompletions(w http.ResponseWriter, r *http.Request) {
	requestStarted := time.Now()
	w.Header().Set("Access-Control-Allow-Origin", "*")
	w.Header().Set("Access-Control-Expose-Headers", "Traceresponse, X-Trace-Id, X-Llama-Trace-Id, X-Llama-Trace")
	w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, Traceparent, Tracestate, X-Llama-Trace, X-Llama-Trace-Token, Grpc-Metadata-X-Llama-Trace")
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusOK)
		return
	}
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", "POST, OPTIONS")
		writeError(w, http.StatusMethodNotAllowed, ErrorDetail{Message: fmt.Sprintf("method %s not allowed; use POST", r.Method), Type: "invalid_request_error"})
		return
	}
	reqCtx := r.Context()
	traceSnapshot := defaultServeSettingsSnapshot()
	if s.settings != nil {
		traceSnapshot = s.settings.Snapshot()
	}
	traceDefaults, err := traceOptionsFromSettings(traceSnapshot)
	if err != nil {
		writeError(w, http.StatusInternalServerError, ErrorDetail{Message: fmt.Sprintf("invalid tracing defaults: %v", err), Type: "server_error"})
		return
	}
	if traceOpts, present, err := IKETTraceOptionsFromHeadersWithDefaults(r.Header, traceDefaults); err == nil && present {
		reqCtx = WithIKETTraceOptions(reqCtx, traceOpts)
	}

	var req ChatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeInvalidRequest(w, "", fmt.Errorf("invalid JSON payload: %w", err))
		return
	}
	if err := req.KVSession.validate(); err != nil {
		writeInvalidRequest(w, "kv_session", err)
		return
	}
	reqCtx = withKVSession(reqCtx, req.KVSession)
	if e, ok := s.continuousEngine.(kvSessionEnder); ok && req.KVSession != nil && req.KVSession.End {
		// The serving loop releases the branch when it finishes the
		// prompt, but a request refused before that never reaches it.
		defer e.endKVSession(reqCtx)
	}

	prompt, err := s.completionPrompt(req.Messages)
	if err != nil {
		writeInvalidRequest(w, "messages", err)
		return
	}
	if prompt == "" {
		prompt = req.Prompt
	}
	if prompt == "" {
		prompt = "The key to scalable AI architectures is"
	}

	limit, param, err := req.completionLimit()
	if err != nil {
		writeInvalidRequest(w, param, err)
		return
	}
	if req.MinTokens < 0 {
		writeInvalidRequest(w, "min_tokens", fmt.Errorf("min_tokens %d is negative", req.MinTokens))
		return
	}
	maxTokens := s.requestMaxTokens(limit)
	minTokens := req.MinTokens
	if req.IgnoreEOS {
		minTokens = maxTokens
	}

	tokenStart := time.Now()
	promptTokens, promptTokenIDs := s.promptTokens(prompt)
	tokenEnd := time.Now()
	if promptTokenIDs != nil {
		if err := checkContextLength(promptTokens, maxTokens, s.cfg.MaxSeqLen); err != nil {
			param := "messages"
			if r.URL.Path == "/v1/completions" {
				param = "prompt"
			}
			writeError(w, http.StatusBadRequest, ErrorDetail{Message: err.Error(), Type: "invalid_request_error", Param: &param, Code: nullable("context_length_exceeded")})
			return
		}
	}

	target, err := s.resolveExecutionTarget(req.ExecutionNodeID)
	if err != nil {
		writeInvalidRequest(w, "execution_node_id", err)
		return
	}
	err = req.unsupported()
	var sampler any
	if err == nil {
		sampler, err = req.sampler()
	}
	if err == nil {
		err = s.checkSampler(sampler, target)
	}
	var lpc *logprobCollector
	if err == nil {
		var want bool
		if want, err = req.wantLogprobs(); err == nil && want {
			if err = s.checkLogprobs(&req, target); err == nil && promptTokenIDs == nil {
				err = errors.New("logprobs need the server's tokenizer to record prompt token IDs")
			}
			lpc = &logprobCollector{weights: s.cfg.Logprobs.weightsDigest()}
		}
	}
	if err != nil {
		writeInvalidRequest(w, "", err)
		return
	}
	if req.Stream && !target.Local {
		writeInvalidRequest(w, "stream", errors.New("streaming is unavailable for a remote execution node"))
		return
	}

	reqID := newRequestID("chatcmpl")
	created := time.Now().Unix()
	releaseSlot := func() {}
	if !target.Local || s.continuous == nil {
		releaseSlot, err = s.acquireRequestSlot(r.Context(), reqID, strings.TrimSpace(req.User), "chat_completion", req.Stream)
		if err != nil {
			writeError(w, http.StatusRequestTimeout, ErrorDetail{Message: fmt.Sprintf("request canceled while waiting for inference slot: %v", err), Type: "server_error", Code: nullable("timeout")})
			return
		}
	}
	defer releaseSlot()

	trace, traceReason := s.tracer.admit(r.Header, reqID, target.Local && s.continuous != nil)
	trace.httpTiming(r.Method, r.URL.Path, requestStarted, tokenStart, tokenEnd)
	defer trace.finish()
	setTraceHeaders(w.Header(), trace, traceReason)
	phase := s.phases.start(reqID, r.Method, r.URL.Path, requestStarted, r.Header, target.Local && s.continuous != nil)
	phase.tokenized(tokenStart, tokenEnd, len(promptTokenIDs))
	defer phase.finish()
	if trace != nil {
		trace.phase = phase
	}

	completions := r.URL.Path == "/v1/completions"
	if req.Stream {
		flusher, ok := w.(http.Flusher)
		if !ok {
			writeError(w, http.StatusInternalServerError, ErrorDetail{Message: "streaming is unsupported by this connection", Type: "server_error"})
			return
		}
		object := "chat.completion.chunk"
		if completions {
			object = "text_completion"
		}
		// The response commits to 200 with its first event, so a request
		// that fails before then still gets an error status.
		started := false
		send := func(v any) {
			if !started {
				started = true
				w.Header().Set("Content-Type", "text/event-stream")
				w.Header().Set("Cache-Control", "no-cache")
				w.Header().Set("Connection", "keep-alive")
				w.WriteHeader(http.StatusOK)
			}
			b, _ := json.Marshal(v)
			fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()
		}
		generationByStep := make(map[uint64]uint64)
		chunk := func(text string, finish *string, stepIDs []uint64, admissionStepID uint64) ChatCompletionChunk {
			choice := ChatCompletionChunkChoice{FinishReason: finish}
			if completions {
				choice.Text = &text
			} else {
				choice.Delta = &ChatMessage{Role: "assistant", Content: text}
			}
			var stepID uint64
			if len(stepIDs) > 0 {
				stepID = stepIDs[len(stepIDs)-1]
			}
			generations := make([]uint64, len(stepIDs))
			var known bool
			for i, id := range stepIDs {
				generations[i] = generationByStep[id]
				known = known || generations[i] != 0
			}
			for _, id := range stepIDs {
				delete(generationByStep, id)
			}
			var generation uint64
			if known {
				generation = generations[len(generations)-1]
			} else {
				generations = nil
			}
			candGen, candLabel := s.CandidateStamp()
			return ChatCompletionChunk{ID: reqID, Object: object, Created: created, Model: s.cfg.Name, Execution: &target, CandidateGeneration: candGen, CandidateLabel: candLabel, StepID: stepID, TokenStepIDs: stepIDs, SettingsGeneration: generation, TokenSettingsGenerations: generations, AdmissionStepID: admissionStepID, Choices: []ChatCompletionChunkChoice{choice}}
		}
		stop := newStopFilter(req.Stop)
		tokenCount := 0
		var cached *int
		err := s.generateLocal(reqCtx, reqID, prompt, promptTokenIDs, maxTokens, minTokens, sampler, trace, phase, func(tok continuousbatch.Token) bool {
			if tokenCount == 0 {
				cached = firstTokenCached(tok)
			}
			phase.token(time.Now(), true)
			if tok.StepID != 0 {
				generationByStep[tok.StepID] = tok.SettingsGeneration
			}
			tokenCount++
			tok.Text = s.tokenText(tok)
			out, stepIDs, admissionStepID, stopped := stop.writeToken(tok)
			if out != "" {
				send(chunk(out, nil, stepIDs, admissionStepID))
				trace.token(tok.ID, time.Now(), true)
			}
			return !stopped
		})
		phase.fail(err)
		if err != nil && !started {
			writeGenerationError(w, err)
			return
		}
		if err != nil {
			send(ErrorResponse{Error: ErrorDetail{Message: err.Error(), Type: "server_error"}})
			fmt.Fprintf(w, "data: [DONE]\n\n")
			flusher.Flush()
			return
		}
		if out, stepIDs, admissionStepID := stop.flushTokens(); out != "" {
			send(chunk(out, nil, stepIDs, admissionStepID))
		}
		finish := finishReason(stop.stopped, tokenCount, maxTokens)
		send(chunk("", &finish, nil, 0))
		if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
			usage := newUsage(promptTokens, tokenCount, cached)
			candGen, candLabel := s.CandidateStamp()
			send(ChatCompletionChunk{ID: reqID, Object: object, Created: created, Model: s.cfg.Name, CandidateGeneration: candGen, CandidateLabel: candLabel, Choices: []ChatCompletionChunkChoice{}, Usage: &usage})
		}
		fmt.Fprintf(w, "data: [DONE]\n\n")
		flusher.Flush()
		return
	}

	// Non-streaming response
	var fullText strings.Builder
	var tokenIDs []int32
	tokenCount := 0
	var cached *int // nil on the engine and remote paths, which do not measure it
	stopped := false
	if target.Local {
		stop := newStopFilter(req.Stop)
		err := s.generateLocal(reqCtx, reqID, prompt, promptTokenIDs, maxTokens, minTokens, sampler, trace, phase, func(tok continuousbatch.Token) bool {
			if lpc != nil && !lpc.add(tok) {
				return false
			}
			if tokenCount == 0 {
				cached = firstTokenCached(tok)
			}
			tokenCount++
			now := time.Now()
			phase.token(now, false)
			trace.token(tok.ID, now, false)
			tokenIDs = append(tokenIDs, tok.ID)
			out, done := stop.write(s.tokenText(tok))
			fullText.WriteString(out)
			return !done
		})
		if err == nil && lpc != nil {
			err = lpc.err
		}
		phase.fail(err)
		if err != nil {
			writeGenerationError(w, err)
			return
		}
		fullText.WriteString(stop.flush())
		stopped = stop.stopped
	} else {
		result, err := s.clusterNode.GenerateRemote(r.Context(), target.NodeID, prompt, maxTokens)
		if err != nil {
			writeError(w, http.StatusBadGateway, ErrorDetail{Message: fmt.Sprintf("remote generation: %v", err), Type: "server_error"})
			return
		}
		target.NodeID = result.NodeID
		fullText.WriteString(result.Text)
		tokenIDs = result.Tokens
		tokenCount = len(result.Tokens)
	}

	var logprobs *ChoiceLogprobs
	if lpc != nil {
		logprobs = lpc.choice(s.tokenText, completions)
		if err := writeLogprobRecord(lpc.record(reqID, s.cfg.Name, promptTokenIDs, sampler, traceSnapshot)); err != nil {
			writeGenerationError(w, err)
			return
		}
	}

	candGen, candLabel := s.CandidateStamp()
	w.Header().Set("Content-Type", "application/json")
	if completions {
		_ = json.NewEncoder(w).Encode(CompletionResponse{
			ID:                  reqID,
			Object:              "text_completion",
			Created:             created,
			Model:               s.cfg.Name,
			Execution:           &target,
			TokenIDs:            tokenIDs,
			CandidateGeneration: candGen,
			CandidateLabel:      candLabel,
			Choices:             []CompletionChoice{{Text: fullText.String(), Logprobs: logprobs, FinishReason: finishReason(stopped, tokenCount, maxTokens)}},
			Usage:               Usage{PromptTokens: promptTokens, CompletionTokens: tokenCount, TotalTokens: promptTokens + tokenCount},
		})
		return
	}
	resp := ChatCompletionResponse{
		ID:                  reqID,
		Object:              "chat.completion",
		Created:             created,
		Model:               s.cfg.Name,
		Execution:           &target,
		TokenIDs:            tokenIDs,
		CandidateGeneration: candGen,
		CandidateLabel:      candLabel,
		Choices: []ChatCompletionChoice{
			{
				Index: 0,
				Message: ChatMessage{
					Role:    "assistant",
					Content: fullText.String(),
				},
				Logprobs:     logprobs,
				FinishReason: finishReason(stopped, tokenCount, maxTokens),
			},
		},
		Usage: newUsage(promptTokens, tokenCount, cached),
	}
	_ = json.NewEncoder(w).Encode(resp)
}

// checkContextLength returns an error if a prompt of promptTokens tokens and
// a completion of up to maxTokens tokens do not fit a context of maxSeq
// positions. A maxSeq of zero is unknown and fits anything.
func checkContextLength(promptTokens, maxTokens, maxSeq int) error {
	if maxSeq <= 0 || promptTokens+maxTokens <= maxSeq || serveMutant == "overflow" {
		return nil
	}
	return fmt.Errorf("this model's maximum context length is %d tokens, but %d were requested (%d in the messages, %d in the completion)",
		maxSeq, promptTokens+maxTokens, promptTokens, maxTokens)
}

// completionLimit returns the most tokens req asks to generate:
// max_completion_tokens if set, else max_tokens, else 0 for the server's
// default. With an error it also returns the field at fault.
func (req *ChatCompletionRequest) completionLimit() (limit int, param string, err error) {
	switch {
	case req.MaxCompletionTokens < 0:
		return 0, "max_completion_tokens", fmt.Errorf("max_completion_tokens %d is negative", req.MaxCompletionTokens)
	case req.MaxTokens < 0:
		return 0, "max_tokens", fmt.Errorf("max_tokens %d is negative", req.MaxTokens)
	case req.MaxCompletionTokens > 0:
		return req.MaxCompletionTokens, "", nil
	case req.MaxTokens > 0:
		return req.MaxTokens, "", nil
	}
	return 0, "", nil
}

func finishReason(stopped bool, tokens, maxTokens int) string {
	if !stopped && tokens >= maxTokens {
		return "length"
	}
	return "stop"
}

func (s *TelemetryServer) completionPrompt(messages []ChatMessage) (string, error) {
	if len(messages) == 0 {
		return "", nil
	}
	if s.chatPrompt != nil {
		return s.chatPrompt(messages)
	}

	isLlama3 := strings.Contains(strings.ToLower(s.cfg.Name), "llama-3") || strings.Contains(strings.ToLower(s.cfg.Name), "llama3")
	var prompt strings.Builder
	for _, m := range messages {
		if isLlama3 {
			fmt.Fprintf(&prompt, "<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>", m.Role, m.Content)
		} else {
			fmt.Fprintf(&prompt, "%s: %s\n", m.Role, m.Content)
		}
	}
	if isLlama3 {
		prompt.WriteString("<|start_header_id|>assistant<|end_header_id|>\n\n")
	} else {
		prompt.WriteString("assistant: ")
	}
	return prompt.String(), nil
}

// tokenText returns the text a response shows for tok; see visibleText.
func (s *TelemetryServer) tokenText(tok continuousbatch.Token) string {
	return visibleText(s.modelTokenizer(), tok.ID, tok.Text)
}

func (s *TelemetryServer) modelTokenizer() Tokenizer {
	if s.alternateTokenizer != nil {
		return s.alternateTokenizer
	}
	if s.engine != nil {
		return s.engine.tokenizer
	}
	return nil
}

// visibleText returns the text a response shows for token id, decoded as
// text by t. A special token, such as Llama 3's <|eot_id|>, shows none, as
// with skip_special_tokens in Hugging Face, SGLang and vLLM; it still
// counts as a completion token.
func visibleText(t Tokenizer, id int32, text string) string {
	if s, ok := t.(interface{ IsSpecial(int32) bool }); ok && s.IsSpecial(id) {
		return ""
	}
	return text
}

// promptTokens tokenizes prompt as prefill will, with the configured BOS,
// and reports the count. Without a tokenizer it estimates the count and
// returns no IDs, leaving tokenization to the backend.
func (s *TelemetryServer) promptTokens(prompt string) (int, []int32) {
	tok := s.modelTokenizer()
	if tok == nil {
		return len(prompt) / 4, nil
	}
	ids, err := prefillTokens(s.cfg, tok, &continuousbatch.State{Prompt: prompt})
	if err != nil || len(ids) == 0 {
		return len(prompt) / 4, nil
	}
	return len(ids), ids
}

// generateLocal generates a completion on this server, calling yield with
// each token until it returns false or generation ends.
// A non-nil trace traces the steps that serve the request; a non-nil phase
// records its phases.
func (s *TelemetryServer) generateLocal(ctx context.Context, id, prompt string, promptTokenIDs []int32, maxTokens, minTokens int, sampler any, trace *requestTrace, phase *phaseTrace, yield func(continuousbatch.Token) bool) error {
	if s.continuous == nil {
		if sampler != nil {
			return errors.New("the engine path decodes greedily only")
		}
		if s.engine == nil {
			return nil
		}
		return s.engine.Generate(ctx, s.cfg, prompt, maxTokens, func(id int32, text string) bool {
			return yield(continuousbatch.Token{ID: id, Text: text})
		})
	}
	req := continuousbatch.Request{ID: id, Prompt: prompt, PromptTokenIDs: promptTokenIDs, MaxTokens: maxTokens, MinTokens: minTokens, Sampler: sampler}
	switch {
	case trace != nil:
		req.Trace = trace
	case phase != nil:
		req.Trace = phase
	}
	trace.queued()
	phase.queued()
	response, err := s.continuous.Submit(ctx, req)
	if err != nil {
		return err
	}
	for token := range response.Tokens {
		if !yield(token) {
			response.Cancel()
			for range response.Tokens {
			}
			<-response.Done
			return nil
		}
	}
	return <-response.Done
}

// A stopFilter passes generated text through until it contains a stop
// string. It holds back any suffix that could begin one or that ends in an
// incomplete multi-byte UTF-8 rune, carrying each held token's step ID
// until its bytes are emitted.
type stopFilter struct {
	stops              []string
	held               string
	stopped            bool
	unemittedSteps     []uint64
	unemittedAdmission uint64
}

func newStopFilter(stops []string) *stopFilter {
	f := &stopFilter{}
	for _, s := range stops {
		if s != "" {
			f.stops = append(f.stops, s)
		}
	}
	return f
}

// writeToken adds tok to the filter and returns any emitted text along with
// the producer step IDs (in token order) of all tokens whose text was held
// until this emission.
func (f *stopFilter) writeToken(tok continuousbatch.Token) (string, []uint64, uint64, bool) {
	if f.stopped {
		return "", nil, 0, true
	}
	if tok.StepID != 0 {
		f.unemittedSteps = append(f.unemittedSteps, tok.StepID)
	}
	if tok.AdmissionStepID != 0 && f.unemittedAdmission == 0 {
		f.unemittedAdmission = tok.AdmissionStepID
	}
	out, stopped := f.write(tok.Text)
	if out == "" {
		if stopped {
			f.unemittedSteps = nil
			f.unemittedAdmission = 0
		}
		return "", nil, 0, stopped
	}
	steps := f.unemittedSteps
	f.unemittedSteps = nil
	adm := f.unemittedAdmission
	f.unemittedAdmission = 0
	return out, steps, adm, stopped
}

// write adds text and returns what may be emitted, and whether a stop string
// was found. After a stop, write returns nothing.
func (f *stopFilter) write(text string) (string, bool) {
	if f.stopped {
		return "", true
	}
	buf := f.held + text
	cut := -1
	for _, s := range f.stops {
		if i := strings.Index(buf, s); i >= 0 && (cut < 0 || i < cut) {
			cut = i
		}
	}
	if cut >= 0 {
		f.held, f.stopped = "", true
		return buf[:cut], true
	}
	keep := incompleteUTF8Suffix(buf)
	for _, s := range f.stops {
		for n := min(len(s)-1, len(buf)); n > keep; n-- {
			if strings.HasSuffix(buf, s[:n]) {
				keep = n
				break
			}
		}
	}
	f.held = buf[len(buf)-keep:]
	return buf[:len(buf)-keep], false
}

// flush returns the held text at the end of generation.
func (f *stopFilter) flush() string {
	out := f.held
	f.held = ""
	return out
}

// flushTokens returns any held text and unemitted token step IDs at the end of
// generation.
func (f *stopFilter) flushTokens() (string, []uint64, uint64) {
	out := f.flush()
	if out == "" {
		f.unemittedSteps = nil
		f.unemittedAdmission = 0
		return "", nil, 0
	}
	steps := f.unemittedSteps
	f.unemittedSteps = nil
	adm := f.unemittedAdmission
	f.unemittedAdmission = 0
	return out, steps, adm
}

// incompleteUTF8Suffix returns the number of trailing bytes in s (0 to 3) that
// form an incomplete prefix of a multi-byte UTF-8 rune.
func incompleteUTF8Suffix(s string) int {
	n := len(s)
	for k := 1; k < utf8.UTFMax && k <= n; k++ {
		b := s[n-k]
		if b < 0x80 {
			return 0
		}
		if utf8.RuneStart(b) {
			if b >= 0xc2 && b <= 0xf4 && !utf8.FullRuneInString(s[n-k:]) {
				return k
			}
			return 0
		}
	}
	return 0
}
