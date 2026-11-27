package serve

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"
)

// HTTP returns a handler for SGLang's HTTP API:
//
//	POST /generate          generate from input_ids, streaming as server-sent events if asked
//	GET  /health            200 while the server accepts requests, else 503
//	GET  /health_generate   generate one token from input_ids [0]
//	GET  /model_info        model_path, tokenizer_path, is_generation
//	GET  /server_info       the configuration a router reads
//	GET  /v1/models         the served model, in OpenAI's format
//	POST /flush_cache       drop the engine's cache; refused while requests run
//	GET  /metrics           Prometheus metrics with SGLang's names
//	POST /start_profile     start the Profiler, in the body's output_dir if any
//	POST /stop_profile      stop the Profiler and return its summary
//
// A streamed /generate sends the output tokens so far in each event, as SGLang
// does by default, and ends with "data: [DONE]". Errors are JSON objects
// {"error": {"message": ...}}. As in SGLang, /flush_cache, /start_profile
// and /stop_profile also accept GET.
func (s *SGLangServer) HTTP() http.Handler {
	mux := http.NewServeMux()
	s.cfg.Debug.mount(mux)
	s.cfg.DebugRoutes.mount(mux)
	mux.HandleFunc("POST /generate", s.httpGenerate)
	mux.HandleFunc("GET /health", s.httpHealth)
	mux.HandleFunc("GET /health_generate", s.httpHealthGenerate)
	mux.HandleFunc("GET /model_info", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, s.modelInfoJSON())
	})
	mux.HandleFunc("GET /server_info", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, s.serverInfoJSON())
	})
	mux.HandleFunc("GET /v1/models", s.httpModels)
	mux.HandleFunc("POST /flush_cache", s.httpFlush)
	mux.HandleFunc("GET /flush_cache", s.httpFlush)
	mux.HandleFunc("GET /metrics", s.httpMetrics)
	for _, m := range []string{"GET", "POST"} {
		mux.HandleFunc(m+" /start_profile", s.httpStartProfile)
		mux.HandleFunc(m+" /stop_profile", s.httpStopProfile)
	}
	return mux
}

// httpGenerateRequest is the subset of SGLang's GenerateReqInput the server
// reads. Fields it cannot honor are decoded only to refuse them; other
// fields are ignored, as SGLang ignores unknown ones.
type httpGenerateRequest struct {
	InputIDs       json.RawMessage `json:"input_ids"`
	SamplingParams json.RawMessage `json:"sampling_params"`
	Stream         bool            `json:"stream"`
	RID            json.RawMessage `json:"rid"`

	Text                 json.RawMessage `json:"text"`
	InputEmbeds          json.RawMessage `json:"input_embeds"`
	ReturnLogprob        json.RawMessage `json:"return_logprob"`
	TopLogprobsNum       json.RawMessage `json:"top_logprobs_num"`
	TokenIDsLogprob      json.RawMessage `json:"token_ids_logprob"`
	ReturnHiddenStates   json.RawMessage `json:"return_hidden_states"`
	LoraPath             json.RawMessage `json:"lora_path"`
	ImageData            json.RawMessage `json:"image_data"`
	VideoData            json.RawMessage `json:"video_data"`
	AudioData            json.RawMessage `json:"audio_data"`
	SessionParams        json.RawMessage `json:"session_params"`
	CustomLogitProcessor json.RawMessage `json:"custom_logit_processor"`
	BootstrapHost        json.RawMessage `json:"bootstrap_host"`
	BootstrapRoom        json.RawMessage `json:"bootstrap_room"`
}

// httpSamplingParams is the subset of SGLang's SamplingParams the server
// reads. Absent and null fields take SGLang's defaults.
type httpSamplingParams struct {
	Temperature       *float32 `json:"temperature"`
	TopP              *float32 `json:"top_p"`
	TopK              *int32   `json:"top_k"`
	MinP              *float32 `json:"min_p"`
	FrequencyPenalty  *float32 `json:"frequency_penalty"`
	PresencePenalty   *float32 `json:"presence_penalty"`
	RepetitionPenalty *float32 `json:"repetition_penalty"`
	MaxNewTokens      *int32   `json:"max_new_tokens"`
	MinNewTokens      *int32   `json:"min_new_tokens"`
	StopTokenIDs      []int32  `json:"stop_token_ids"`
	IgnoreEOS         bool     `json:"ignore_eos"`
	N                 *int32   `json:"n"`
	SamplingSeed      *int64   `json:"sampling_seed"`

	Stop          json.RawMessage `json:"stop"`
	JSONSchema    json.RawMessage `json:"json_schema"`
	Regex         json.RawMessage `json:"regex"`
	EBNF          json.RawMessage `json:"ebnf"`
	StructuralTag json.RawMessage `json:"structural_tag"`
	LogitBias     json.RawMessage `json:"logit_bias"`
}

// isSet reports whether a JSON value is present and not null, false, 0, "", [] or {}.
func isSet(v json.RawMessage) bool {
	switch string(bytes.TrimSpace(v)) {
	case "", "null", "false", "0", `""`, "[]", "{}":
		return false
	}
	return true
}

// decodeHTTPGenerate decodes a /generate request body.
func decodeHTTPGenerate(body []byte) (*Request, error) {
	var in httpGenerateRequest
	if err := json.Unmarshal(body, &in); err != nil {
		return nil, invalidf("decode request: %v", err)
	}
	refusals := []struct {
		v            json.RawMessage
		feature, why string
	}{
		{in.Text, "text", noTokenizer},
		{in.InputEmbeds, "input_embeds", "the engine takes token IDs only"},
		{in.ReturnLogprob, "return_logprob", "log probabilities are not computed"},
		{in.TopLogprobsNum, "top_logprobs_num", "log probabilities are not computed"},
		{in.TokenIDsLogprob, "token_ids_logprob", "log probabilities are not computed"},
		{in.ReturnHiddenStates, "return_hidden_states", "hidden states are not returned"},
		{in.LoraPath, "lora_path", "LoRA adapters are not served"},
		{in.ImageData, "multimodal input", "the engine takes token IDs only"},
		{in.VideoData, "multimodal input", "the engine takes token IDs only"},
		{in.AudioData, "multimodal input", "the engine takes token IDs only"},
		{in.SessionParams, "session_params", "sessions are not served"},
		{in.CustomLogitProcessor, "custom_logit_processor", "the engine does not run logit processors"},
		{in.BootstrapHost, "bootstrap_host", "prefill/decode disaggregation is not served"},
		{in.BootstrapRoom, "bootstrap_room", "prefill/decode disaggregation is not served"},
	}
	for _, r := range refusals {
		if isSet(r.v) {
			return nil, unsupported(r.feature, r.why)
		}
	}

	req := &Request{Sampling: DefaultSampling(), Stream: in.Stream}
	if !isSet(in.InputIDs) {
		return nil, invalidf("input_ids is required: %s", noTokenizer)
	}
	if err := json.Unmarshal(in.InputIDs, &req.Input); err != nil {
		var batch [][]int32
		if json.Unmarshal(in.InputIDs, &batch) == nil {
			return nil, unsupported("batched input_ids", "send one request per prompt")
		}
		return nil, invalidf("input_ids: %v", err)
	}
	if isSet(in.RID) {
		if err := json.Unmarshal(in.RID, &req.ID); err != nil {
			return nil, invalidf("rid must be a string: %v", err)
		}
	}
	if isSet(in.SamplingParams) {
		if err := decodeHTTPSampling(in.SamplingParams, &req.Sampling); err != nil {
			return nil, err
		}
	}
	return req, nil
}

func decodeHTTPSampling(b []byte, s *Sampling) error {
	var p httpSamplingParams
	if err := json.Unmarshal(b, &p); err != nil {
		return invalidf("decode sampling_params: %v", err)
	}
	if isSet(p.Stop) {
		return unsupported("stop", "stop strings need the tokenizer; use stop_token_ids")
	}
	for _, v := range []json.RawMessage{p.JSONSchema, p.Regex, p.EBNF, p.StructuralTag} {
		if isSet(v) {
			return unsupported("guided decoding", "the engine does not constrain sampling")
		}
	}
	if isSet(p.LogitBias) {
		return unsupported("logit_bias", "the engine does not bias logits")
	}
	if p.N != nil && *p.N != 1 {
		return unsupported(fmt.Sprintf("n=%d", *p.N), "the server returns one sequence per request")
	}
	set := func(dst *float32, v *float32) {
		if v != nil {
			*dst = *v
		}
	}
	set(&s.Temperature, p.Temperature)
	set(&s.TopP, p.TopP)
	set(&s.MinP, p.MinP)
	set(&s.FrequencyPenalty, p.FrequencyPenalty)
	set(&s.PresencePenalty, p.PresencePenalty)
	set(&s.RepetitionPenalty, p.RepetitionPenalty)
	if p.TopK != nil {
		s.TopK = *p.TopK
	}
	if p.MaxNewTokens != nil {
		s.MaxNewTokens, s.maxNewTokensSet = *p.MaxNewTokens, true
	}
	if p.MinNewTokens != nil {
		s.MinNewTokens = *p.MinNewTokens
	}
	if p.SamplingSeed != nil {
		s.Seed, s.HasSeed = *p.SamplingSeed, true
	}
	s.StopTokenIDs = p.StopTokenIDs
	s.IgnoreEOS = p.IgnoreEOS
	return nil
}

// httpGenerateResponse is one /generate response or stream event.
type httpGenerateResponse struct {
	OutputIDs []int32                    `json:"output_ids"`
	MetaInfo  map[string]json.RawMessage `json:"meta_info"`
}

func (s *SGLangServer) httpGenerate(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxMessage))
	if err != nil {
		writeError(w, invalidf("read request: %v", err))
		return
	}
	req, err := decodeHTTPGenerate(body)
	if err != nil {
		writeError(w, err)
		return
	}
	req.TraceHeaders = traceHeaders(r.Header)

	streaming := false
	gen, err := s.generate(r.Context(), req, func(tokens, all []int32) error {
		if !req.Stream {
			return nil
		}
		if !streaming {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			streaming = true
		}
		return writeEvent(w, httpGenerateResponse{all, metaInfo(req.ID, len(req.Input), len(all), nil)})
	})
	if err != nil {
		var se *statusError
		if errors.As(err, &se) && se.code == codeCancelled && gen != nil {
			// An aborted request finishes with reason abort, as in SGLang.
			gen.Reason, gen.Message = FinishAbort, se.msg
			err = nil
		}
	}
	if err != nil {
		if !streaming {
			writeError(w, err)
			return
		}
		writeEvent(w, map[string]any{"error": map[string]string{"message": err.Error()}})
		io.WriteString(w, "data: [DONE]\n\n")
		return
	}
	resp := httpGenerateResponse{gen.output, metaInfo(gen.id, gen.prompt, gen.completion, gen)}
	if resp.OutputIDs == nil {
		resp.OutputIDs = []int32{}
	}
	if !req.Stream {
		writeJSON(w, http.StatusOK, resp)
		return
	}
	if !streaming {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
	}
	writeEvent(w, resp)
	io.WriteString(w, "data: [DONE]\n\n")
}

// traceHeaders returns the W3C trace context headers of h.
func traceHeaders(h http.Header) map[string]string {
	var m map[string]string
	for _, k := range []string{"traceparent", "tracestate"} {
		if v := h.Get(k); v != "" {
			if m == nil {
				m = make(map[string]string)
			}
			m[k] = v
		}
	}
	return m
}

func writeEvent(w http.ResponseWriter, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
		return err
	}
	return http.NewResponseController(w).Flush()
}

func (s *SGLangServer) httpHealth(w http.ResponseWriter, r *http.Request) {
	if !s.Healthy() {
		w.WriteHeader(http.StatusServiceUnavailable)
	}
}

// httpHealthGenerate checks that the engine can generate a token.
func (s *SGLangServer) httpHealthGenerate(w http.ResponseWriter, r *http.Request) {
	req := &Request{Input: []int32{0}, Sampling: DefaultSampling()}
	req.Sampling.Temperature = 0
	req.Sampling.MaxNewTokens, req.Sampling.maxNewTokensSet = 1, true
	if _, err := s.generate(r.Context(), req, func(_, _ []int32) error { return nil }); err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]any{"error": map[string]string{"message": err.Error()}})
	}
}

func (s *SGLangServer) httpModels(w http.ResponseWriter, r *http.Request) {
	type model struct {
		ID          string `json:"id"`
		Object      string `json:"object"`
		Created     int64  `json:"created"`
		OwnedBy     string `json:"owned_by"`
		Root        string `json:"root"`
		MaxModelLen int    `json:"max_model_len"`
	}
	writeJSON(w, http.StatusOK, struct {
		Object string  `json:"object"`
		Data   []model `json:"data"`
	}{"list", []model{{
		ID:          s.cfg.ServedModelName,
		Object:      "model",
		Created:     time.Now().Unix(),
		OwnedBy:     "sglang",
		Root:        s.cfg.ModelPath,
		MaxModelLen: s.cfg.ContextLength,
	}}})
}

func (s *SGLangServer) httpFlush(w http.ResponseWriter, r *http.Request) {
	if err := s.flush(r.Context()); err != nil {
		writeError(w, err)
		return
	}
	io.WriteString(w, "Cache flushed.\n")
}

// httpProfileRequest is the subset of SGLang's ProfileReq the server reads.
// Options of SGLang's torch profiler, such as activities and with_stack,
// are ignored; options that change when profiling stops are refused.
type httpProfileRequest struct {
	OutputDir      string          `json:"output_dir"`
	NumSteps       json.RawMessage `json:"num_steps"`
	StartStep      json.RawMessage `json:"start_step"`
	ProfileByStage json.RawMessage `json:"profile_by_stage"`
}

func (s *SGLangServer) httpStartProfile(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 1<<20))
	if err != nil {
		writeError(w, invalidf("read request: %v", err))
		return
	}
	var in httpProfileRequest
	if len(bytes.TrimSpace(body)) > 0 {
		if err := json.Unmarshal(body, &in); err != nil {
			writeError(w, invalidf("decode request: %v", err))
			return
		}
	}
	for _, f := range []struct {
		v    json.RawMessage
		name string
	}{{in.NumSteps, "num_steps"}, {in.StartStep, "start_step"}, {in.ProfileByStage, "profile_by_stage"}} {
		if isSet(f.v) {
			writeError(w, unsupported(f.name, "the profiler runs from start_profile to stop_profile"))
			return
		}
	}
	msg, err := s.startProfile(in.OutputDir)
	if err != nil {
		writeError(w, err)
		return
	}
	io.WriteString(w, msg+"\n")
}

func (s *SGLangServer) httpStopProfile(w http.ResponseWriter, r *http.Request) {
	msg, err := s.stopProfile()
	if err != nil {
		writeError(w, err)
		return
	}
	io.WriteString(w, msg+"\n")
}

func (s *SGLangServer) httpMetrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	s.metrics.write(w)
}

// modelInfoJSON returns the GetModelInfo and /model_info document.
func (s *SGLangServer) modelInfoJSON() json.RawMessage {
	b, _ := json.Marshal(struct { // cannot fail: strings and bools
		ModelPath             string `json:"model_path"`
		TokenizerPath         string `json:"tokenizer_path"`
		IsGeneration          bool   `json:"is_generation"`
		HasImageUnderstanding bool   `json:"has_image_understanding"`
		HasAudioUnderstanding bool   `json:"has_audio_understanding"`
	}{s.cfg.ModelPath, s.cfg.TokenizerPath, true, false, false})
	return b
}

// serverInfoJSON returns the GetServerInfo and /server_info document,
// with the keys of SGLang's server arguments a router reads.
func (s *SGLangServer) serverInfoJSON() json.RawMessage {
	_, maxReqInputLen := s.maxReqLen()
	b, _ := json.Marshal(struct { // cannot fail: strings, bools and integers
		ModelPath         string `json:"model_path"`
		TokenizerPath     string `json:"tokenizer_path"`
		ServedModelName   string `json:"served_model_name"`
		ContextLength     int    `json:"context_length"`
		MaxReqInputLen    int    `json:"max_req_input_len"`
		MaxTotalNumTokens int    `json:"max_total_num_tokens,omitempty"`
		SkipTokenizerInit bool   `json:"skip_tokenizer_init"`
		DPSize            int    `json:"dp_size"`
		Version           string `json:"version,omitempty"`
	}{
		ModelPath:         s.cfg.ModelPath,
		TokenizerPath:     s.cfg.TokenizerPath,
		ServedModelName:   s.cfg.ServedModelName,
		ContextLength:     s.cfg.ContextLength,
		MaxReqInputLen:    maxReqInputLen,
		MaxTotalNumTokens: s.cfg.MaxTotalTokens,
		SkipTokenizerInit: true,
		DPSize:            1,
		Version:           s.cfg.Version,
	})
	return b
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	b, err := json.Marshal(v)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	w.Write(append(b, '\n'))
}

// writeError writes err with the HTTP status for its gRPC code.
func writeError(w http.ResponseWriter, err error) {
	code := http.StatusInternalServerError
	var se *statusError
	if errors.As(err, &se) {
		switch se.code {
		case codeInvalidArgument, codeFailedPrecondition:
			code = http.StatusBadRequest
		case codeUnimplemented:
			code = http.StatusNotImplemented
		case codeUnavailable:
			code = http.StatusServiceUnavailable
		case codeResourceExhausted:
			code = http.StatusRequestEntityTooLarge
		case codeDeadlineExceeded:
			code = http.StatusGatewayTimeout
		case codeCancelled:
			code = 499 // client closed request
		}
	}
	writeJSON(w, code, map[string]any{"error": map[string]string{"message": err.Error()}})
}
