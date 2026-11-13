package sglangserver

import (
	"context"
	"fmt"
)

// An Engine generates token IDs.
//
// Generate runs one request. It calls emit with each batch of new output
// tokens, in order, and returns how generation finished. If emit returns an
// error, Generate stops and returns that error. Generate must return promptly
// once ctx is done; the server cancels ctx when the request is aborted or its
// client goes away. Generate is called concurrently.
//
// Flush drops any cached prefix state.
type Engine interface {
	Generate(ctx context.Context, req *Request, emit func(tokens []int32) error) (Finish, error)
	Flush(ctx context.Context) error
}

// A RequestValidator is an [Engine] that checks requests before generation.
// An error is reported to the client as an invalid argument.
type RequestValidator interface {
	Validate(*Request) error
}

// A Profiler records a profile of the engine into a directory.
// [github.com/tmc/lib/nvidia/x/cudaprof.Recorder] is one.
type Profiler interface {
	Start(dir string) error
	Stop() (summary string, err error)
}

// A Request is one generation request.
type Request struct {
	ID           string // SGLang rid; assigned by the server when the client sends none
	Input        []int32
	Sampling     Sampling
	Stream       bool
	TraceHeaders map[string]string // W3C trace context and other propagation headers
}

// Sampling is the subset of SGLang's SamplingParams a token-ID engine can honor.
// [DefaultSampling] returns SGLang's defaults. Before generation the server
// lowers MaxNewTokens, and MinNewTokens with it, to fit the context, as
// SGLang's scheduler does.
type Sampling struct {
	Temperature       float32
	TopP              float32
	TopK              int32 // -1 means all tokens
	MinP              float32
	FrequencyPenalty  float32
	PresencePenalty   float32
	RepetitionPenalty float32
	MaxNewTokens      int32
	MinNewTokens      int32
	StopTokenIDs      []int32
	IgnoreEOS         bool
	Seed              int64
	HasSeed           bool

	maxNewTokensSet bool // the request gave max_new_tokens
}

// DefaultSampling returns the values SGLang uses for parameters a request omits.
func DefaultSampling() Sampling {
	return Sampling{
		Temperature:       1,
		TopP:              1,
		TopK:              -1,
		RepetitionPenalty: 1,
		MaxNewTokens:      128,
	}
}

// Validate reports whether s is within the ranges SGLang accepts.
func (s Sampling) Validate() error {
	switch {
	case !(s.Temperature >= 0):
		return fmt.Errorf("temperature must be non-negative, got %v", s.Temperature)
	case !(s.TopP > 0 && s.TopP <= 1):
		return fmt.Errorf("top_p must be in (0, 1], got %v", s.TopP)
	case s.TopK < -1 || s.TopK == 0:
		return fmt.Errorf("top_k must be -1 (disable) or at least 1, got %d", s.TopK)
	case !(s.MinP >= 0 && s.MinP <= 1):
		return fmt.Errorf("min_p must be in [0, 1], got %v", s.MinP)
	case !(s.FrequencyPenalty >= -2 && s.FrequencyPenalty <= 2):
		return fmt.Errorf("frequency_penalty must be in [-2, 2], got %v", s.FrequencyPenalty)
	case !(s.PresencePenalty >= -2 && s.PresencePenalty <= 2):
		return fmt.Errorf("presence_penalty must be in [-2, 2], got %v", s.PresencePenalty)
	case !(s.RepetitionPenalty >= 0 && s.RepetitionPenalty <= 2):
		return fmt.Errorf("repetition_penalty must be in [0, 2], got %v", s.RepetitionPenalty)
	case s.MaxNewTokens < 0:
		return fmt.Errorf("max_new_tokens must be non-negative, got %d", s.MaxNewTokens)
	case s.MinNewTokens < 0 || s.MinNewTokens > s.MaxNewTokens:
		return fmt.Errorf("min_new_tokens must be in [0, max_new_tokens=%d], got %d", s.MaxNewTokens, s.MinNewTokens)
	}
	return nil
}

// Greedy reports whether s always picks the most likely token.
func (s Sampling) Greedy() bool {
	return s.Temperature == 0 || s.TopK == 1
}

// Finish reasons, as SGLang names them in meta_info.finish_reason.type.
const (
	FinishStop   = "stop"   // an EOS or stop token was generated
	FinishLength = "length" // MaxNewTokens or the context length was reached
	FinishAbort  = "abort"  // the engine gave up on the request
)

// A Finish says how a generation ended.
type Finish struct {
	Reason       string // FinishStop, FinishLength or FinishAbort
	Matched      int32  // for FinishStop, the EOS or stop token generated
	Message      string // for FinishAbort, why
	CachedTokens int    // prompt tokens served from a prefix cache
}
