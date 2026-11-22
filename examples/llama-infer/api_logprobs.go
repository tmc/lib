//go:build !tpu

package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strconv"
	"sync"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

// ChoiceLogprobs is a choice's per-token log-probabilities, in the shape
// of OpenAI's chat completions (content) and legacy completions (tokens,
// token_logprobs), plus the mode they were recorded in and the exact bits.
type ChoiceLogprobs struct {
	Mode    logprob.Mode   `json:"logprobs_mode"`
	Content []TokenLogprob `json:"content"`
	// Tokens and TokenLogprobs are the /v1/completions spelling.
	Tokens        []string   `json:"tokens,omitempty"`
	TokenLogprobs []*float64 `json:"token_logprobs,omitempty"`
}

// TokenLogprob is one token's log-probability. Logprob is null for -Inf.
type TokenLogprob struct {
	Token       string       `json:"token"`
	TokenID     int32        `json:"token_id"`
	Logprob     *float64     `json:"logprob"`
	Bits        logprob.Bits `json:"logprob_bits"`
	Bytes       []int        `json:"bytes"`
	TopLogprobs []struct{}   `json:"top_logprobs"`
}

// wantLogprobs reports whether r asks for logprobs: true for chat
// completions, a positive count for completions.
func (r *ChatCompletionRequest) wantLogprobs() (bool, error) {
	switch v := string(bytes.TrimSpace(r.Logprobs)); v {
	case "", "null", "false", "0":
		return false, nil
	case "true":
		return true, nil
	default:
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return true, nil
		}
		return false, fmt.Errorf("logprobs must be a boolean or a non-negative integer, got %s", v)
	}
}

// checkLogprobs reports why r's logprobs cannot be served, or nil. Only
// the chosen token is recorded, so top_logprobs > 0 is refused; the mode
// must be the one the server records in.
func (s *TelemetryServer) checkLogprobs(r *ChatCompletionRequest, target ExecutionTarget) error {
	switch {
	case *serveLogprobMode == "":
		return errors.New("logprobs is not supported by this server without -serve-logprobs raw or processed; omit it")
	case !target.Local:
		return fmt.Errorf("execution node %q: logprobs are recorded only on the local node", target.NodeID)
	case r.Stream:
		return errors.New("logprobs are not supported with stream")
	case r.LogprobsMode != "" && r.LogprobsMode != *serveLogprobMode:
		return fmt.Errorf("logprobs_mode %q: this server records %q", r.LogprobsMode, *serveLogprobMode)
	}
	return nil
}

// logprobCollector gathers the recorded log-probabilities of a
// completion's tokens. A token without one fails the completion: the
// backend did not record it, and a missing value is never filled in.
type logprobCollector struct {
	tokens  []continuousbatch.Token
	err     error
	weights *logprob.WeightsDigest // of the served checkpoint, or nil
}

// add records tok and reports whether generation may go on.
func (c *logprobCollector) add(tok continuousbatch.Token) bool {
	if c.err != nil {
		return false
	}
	switch {
	case tok.LogProb == nil:
		c.err = fmt.Errorf("the serving backend recorded no logprob for completion token %d", len(c.tokens))
	case tok.LogProb.Token != tok.ID:
		c.err = fmt.Errorf("completion token %d is %d but its logprob was recorded for token %d", len(c.tokens), tok.ID, tok.LogProb.Token)
	}
	c.tokens = append(c.tokens, tok)
	return c.err == nil
}

// choice returns the logprobs of the collected tokens; text gives each
// token's text.
func (c *logprobCollector) choice(text func(continuousbatch.Token) string, completions bool) *ChoiceLogprobs {
	out := &ChoiceLogprobs{Mode: logprob.Mode(*serveLogprobMode), Content: []TokenLogprob{}}
	for _, tok := range c.tokens {
		t := text(tok)
		tl := TokenLogprob{Token: t, TokenID: tok.ID, Bits: tok.LogProb.Bits, Bytes: []int{}, TopLogprobs: []struct{}{}}
		for _, b := range []byte(t) {
			tl.Bytes = append(tl.Bytes, int(b))
		}
		if v := tok.LogProb.LogProb; v >= -1e308 {
			tl.Logprob = &v
		}
		out.Content = append(out.Content, tl)
		if completions {
			out.Tokens = append(out.Tokens, t)
			out.TokenLogprobs = append(out.TokenLogprobs, tl.Logprob)
		}
	}
	return out
}

// record returns the evidence record of the completion of prompt, served
// under settings. A token produced under another settings generation is
// marked with a "settings" event at its position.
func (c *logprobCollector) record(id, model string, prompt []int32, sampler any, settings *servesettings.Snapshot) *logprob.Record {
	rec := &logprob.Record{
		Schema:   logprob.Schema,
		Engine:   logprob.Engine{Name: "llama-infer", Path: "cuda-serve"},
		Model:    logprob.Model{ID: model, Weights: c.weights},
		Sequence: logprob.Sequence{ID: id, TokenIDs: append([]int32(nil), prompt...), PromptLen: len(prompt)},
		Mode:     logprob.Mode(*serveLogprobMode),
		DType:    logprob.DType{Logits: "f32", LogSumExp: "f64"},
		Sampling: logprob.Sampling{Method: "argmax"},
		Runtime:  logprobRuntime(),
	}
	if c, ok := sampler.(SamplerConfig); ok && !c.Greedy() {
		rec.Sampling = logprob.Sampling{Method: "sample", Temperature: c.Temperature, TopK: c.TopK, TopP: c.TopP, MinP: c.MinP, Seed: c.Seed}
	}
	gen := uint64(0)
	if settings != nil {
		rec.Config = logprob.Config{PrefixCache: settings.Prefill.PrefixCache, PrefillChunk: settings.Prefill.ChunkRows, SettingsGeneration: settings.Generation}
		gen = settings.Generation
	}
	for _, tok := range c.tokens {
		if tok.SettingsGeneration != gen {
			rec.Events = append(rec.Events, logprob.Event{Pos: tok.LogProb.Pos, Kind: "settings", StepID: tok.StepID})
			gen = tok.SettingsGeneration
		}
		rec.Sequence.TokenIDs = append(rec.Sequence.TokenIDs, tok.ID)
		rec.Pos = append(rec.Pos, *tok.LogProb)
	}
	return rec
}

var serveLogprobRecords struct {
	mu   sync.Mutex
	file *os.File
}

// writeLogprobRecord validates rec and appends it to the
// -serve-logprob-record file, if any. A record that fails validation
// (a position whose token is not the sequence's there) is an error.
func writeLogprobRecord(rec *logprob.Record) error {
	if err := checkLogprobRecord(rec); err != nil {
		return fmt.Errorf("logprob record %s: %w", rec.Sequence.ID, err)
	}
	if *serveLogprobRecord == "" {
		return nil
	}
	o := &serveLogprobRecords
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.file == nil {
		f, err := os.OpenFile(*serveLogprobRecord, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			return err
		}
		o.file = f
	}
	b, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	_, err = o.file.Write(append(b, '\n'))
	return err
}
