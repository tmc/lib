package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/examples/internal/llmbench"
)

// A Line is one line of a /generate event stream and the time it arrived,
// measured from the start of the request.
type Line struct {
	At   time.Duration `json:"at_ns"`
	Text string        `json:"text"`
}

// A Result is one request as the server answered it.
type Result struct {
	Run llmbench.Run
	// Chunks counts the stream events that added tokens. Fewer chunks than
	// tokens means the server sent several tokens in one event, and those
	// tokens share an emission time.
	Chunks       int
	PromptTokens int // the server's count of input tokens
	CachedTokens int // input tokens served from the prefix cache
	FinishReason string
	// Logprobs holds the log-probability of each generated token, when
	// requested; TopLogprobs the top candidates at each position.
	Logprobs    []float64        `json:",omitempty"`
	TopLogprobs [][]TokenLogprob `json:",omitempty"`
}

// A TokenLogprob is one candidate token and its log-probability.
type TokenLogprob struct {
	ID      int     `json:"id"`
	Logprob float64 `json:"logprob"`
}

// chunk is the part of a /generate stream event the adapter reads. With
// SGLang's default (non-incremental) streaming, output_ids and the
// logprob lists are cumulative.
type chunk struct {
	OutputIDs []int `json:"output_ids"`
	MetaInfo  struct {
		PromptTokens        int               `json:"prompt_tokens"`
		CompletionTokens    int               `json:"completion_tokens"`
		CachedTokens        int               `json:"cached_tokens"`
		FinishReason        json.RawMessage   `json:"finish_reason"`
		OutputTokenLogprobs []json.RawMessage `json:"output_token_logprobs"`
		OutputTopLogprobs   []json.RawMessage `json:"output_top_logprobs"`
	} `json:"meta_info"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// ParseStream returns the result of a /generate event stream. A token's
// emission time is the arrival of the first event that contains it.
func ParseStream(lines []Line) (*Result, error) {
	var (
		res  Result
		last *chunk
		done bool
	)
	for _, ln := range lines {
		data, ok := strings.CutPrefix(strings.TrimRight(ln.Text, "\r\n"), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			done = true
			continue
		}
		var c chunk
		if err := json.Unmarshal([]byte(data), &c); err != nil {
			return nil, fmt.Errorf("parse stream: %w", err)
		}
		if c.Error != nil {
			return nil, fmt.Errorf("parse stream: server error: %s", c.Error.Message)
		}
		n := len(res.Run.Tokens)
		if len(c.OutputIDs) < n || !slices.Equal(c.OutputIDs[:n], res.Run.Tokens) {
			return nil, fmt.Errorf("parse stream: event at %v rewrites earlier output", ln.At)
		}
		if len(c.OutputIDs) > n {
			res.Chunks++
			for _, id := range c.OutputIDs[n:] {
				res.Run.Tokens = append(res.Run.Tokens, id)
				res.Run.Emissions = append(res.Run.Emissions, ln.At)
			}
		}
		last = &c
	}
	if !done {
		return nil, errors.New("parse stream: no [DONE] event")
	}
	if last == nil {
		return nil, errors.New("parse stream: no events")
	}
	m := last.MetaInfo
	res.PromptTokens, res.CachedTokens = m.PromptTokens, m.CachedTokens
	res.FinishReason = finishType(m.FinishReason)
	if m.CompletionTokens != len(res.Run.Tokens) {
		return nil, fmt.Errorf("parse stream: %d tokens streamed, server reports %d", len(res.Run.Tokens), m.CompletionTokens)
	}
	if len(m.OutputTokenLogprobs) > 0 {
		lps, ids, err := parseLogprobs(m.OutputTokenLogprobs)
		if err != nil {
			return nil, fmt.Errorf("parse stream: output_token_logprobs: %w", err)
		}
		if !slices.Equal(ids, res.Run.Tokens) {
			return nil, errors.New("parse stream: logprobs are for other tokens than the output")
		}
		res.Logprobs = lps
	}
	for i, raw := range m.OutputTopLogprobs {
		var entries []json.RawMessage
		if err := json.Unmarshal(raw, &entries); err != nil {
			return nil, fmt.Errorf("parse stream: output_top_logprobs %d: %w", i, err)
		}
		lps, ids, err := parseLogprobs(entries)
		if err != nil {
			return nil, fmt.Errorf("parse stream: output_top_logprobs %d: %w", i, err)
		}
		top := make([]TokenLogprob, len(ids))
		for j := range ids {
			top[j] = TokenLogprob{ID: ids[j], Logprob: lps[j]}
		}
		res.TopLogprobs = append(res.TopLogprobs, top)
	}
	if len(res.TopLogprobs) > 0 && len(res.TopLogprobs) != len(res.Run.Tokens) {
		return nil, fmt.Errorf("parse stream: top logprobs for %d of %d tokens", len(res.TopLogprobs), len(res.Run.Tokens))
	}
	return &res, nil
}

// parseLogprobs parses SGLang's [logprob, token_id, text] triples.
func parseLogprobs(entries []json.RawMessage) ([]float64, []int, error) {
	lps := make([]float64, len(entries))
	ids := make([]int, len(entries))
	for i, e := range entries {
		var t []json.RawMessage
		if err := json.Unmarshal(e, &t); err != nil || len(t) < 2 {
			return nil, nil, fmt.Errorf("entry %d: want [logprob, token_id, text]", i)
		}
		if err := json.Unmarshal(t[0], &lps[i]); err != nil {
			return nil, nil, fmt.Errorf("entry %d: logprob: %w", i, err)
		}
		if err := json.Unmarshal(t[1], &ids[i]); err != nil {
			return nil, nil, fmt.Errorf("entry %d: token id: %w", i, err)
		}
	}
	return lps, ids, nil
}

// finishType returns the type of an SGLang finish_reason, which is null
// or an object such as {"type": "length", "length": 128}.
func finishType(raw json.RawMessage) string {
	var f struct {
		Type string `json:"type"`
	}
	if json.Unmarshal(raw, &f) != nil {
		return ""
	}
	return f.Type
}

// Check reports whether res is a complete answer to p: the server saw
// every input token, and generated exactly p.MaxNewTokens tokens, which
// with ignore_eos it must.
func (res *Result) Check(p Prompt) error {
	if res.PromptTokens != len(p.InputIDs) {
		return fmt.Errorf("server saw %d prompt tokens, sent %d", res.PromptTokens, len(p.InputIDs))
	}
	if len(res.Run.Tokens) != p.MaxNewTokens {
		return fmt.Errorf("%d tokens, want %d", len(res.Run.Tokens), p.MaxNewTokens)
	}
	if err := res.Run.Validate(); err != nil {
		return err
	}
	return nil
}

// A Client sends /generate requests to one SGLang server.
type Client struct {
	URL  string // base URL, such as http://127.0.0.1:30000
	HTTP *http.Client
	// TopLogprobs is the number of top candidates to return per
	// position; negative requests no logprobs at all.
	TopLogprobs int
	// now returns the current time; tests replace it.
	now func() time.Time
}

type generateRequest struct {
	InputIDs       []int          `json:"input_ids"`
	Stream         bool           `json:"stream"`
	ReturnLogprob  bool           `json:"return_logprob,omitempty"`
	TopLogprobsNum int            `json:"top_logprobs_num,omitempty"`
	SamplingParams samplingParams `json:"sampling_params"`
}

type samplingParams struct {
	MaxNewTokens int     `json:"max_new_tokens"`
	Temperature  float64 `json:"temperature"`
	IgnoreEOS    bool    `json:"ignore_eos"`
}

// Generate sends p greedily with ignore_eos and returns the event stream,
// each line timed from just before the request is sent.
func (c *Client) Generate(ctx context.Context, p Prompt) ([]Line, error) {
	body, err := json.Marshal(generateRequest{
		InputIDs:       p.InputIDs,
		Stream:         true,
		ReturnLogprob:  c.TopLogprobs >= 0,
		TopLogprobsNum: max(c.TopLogprobs, 0),
		SamplingParams: samplingParams{MaxNewTokens: p.MaxNewTokens, IgnoreEOS: true},
	})
	if err != nil {
		return nil, fmt.Errorf("generate: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, "POST", c.URL+"/generate", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("generate: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	now := c.now
	if now == nil {
		now = time.Now
	}
	hc := c.HTTP
	if hc == nil {
		hc = http.DefaultClient
	}
	start := now()
	resp, err := hc.Do(req)
	if err != nil {
		return nil, fmt.Errorf("generate: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return nil, fmt.Errorf("generate: %s: %s", resp.Status, bytes.TrimSpace(b))
	}
	var lines []Line
	br := bufio.NewReaderSize(resp.Body, 1<<16)
	for {
		s, err := br.ReadString('\n')
		if s != "" {
			lines = append(lines, Line{At: now().Sub(start), Text: s})
		}
		if err == io.EOF {
			return lines, nil
		}
		if err != nil {
			return nil, fmt.Errorf("generate: read stream: %w", err)
		}
	}
}
