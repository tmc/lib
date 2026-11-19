package servebenchcmd

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// A chunk is the part of an OpenAI streaming event servebench reads. It
// covers both chat (delta.content) and completions (text) events.
type chunk struct {
	ID              string   `json:"id"`
	StepID          uint64   `json:"step_id"`
	TokenStepIDs    []uint64 `json:"token_step_ids"`
	AdmissionStepID uint64   `json:"admission_step_id"`
	Choices         []struct {
		Text  string `json:"text"`
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		PromptTokensDetails *struct {
			CachedTokens *int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
	Error json.RawMessage `json:"error"`
}

// text returns the generated text the chunk carries.
func (c *chunk) text() string {
	var b strings.Builder
	for _, ch := range c.Choices {
		b.WriteString(ch.Text)
		b.WriteString(ch.Delta.Content)
		b.WriteString(ch.Delta.ReasoningContent)
	}
	return b.String()
}

// outcomeEmptyVisible is the outcome of a request whose stream reached
// [DONE] with no text but whose usage reports generated tokens.
const outcomeEmptyVisible = "empty_visible_output"

// do sends one streaming request and measures it. Times are measured from
// just before the request is written. r.Error is set on any failure; the
// timings of a failed request are not used.
//
// A text chunk counts as len(token_step_ids) tokens when it carries them,
// as the growth of usage.completion_tokens when it carries a running usage
// count (vLLM's continuous_usage_stats), and as one token otherwise.
//
// A stream with no text is a failure unless its usage reports generated
// tokens; then r.Outcome is outcomeEmptyVisible, r.OutputTokens comes from
// usage, r.OutputSHA256 is the hash of the empty text, and r.TTFT is zero.
func do(ctx context.Context, client *http.Client, url string, body []byte, r *Request) {
	r.UsageOutput, r.UsagePrompt = -1, -1
	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err != nil {
		r.Error = err.Error()
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")

	start := time.Now()
	resp, err := client.Do(req)
	if err != nil {
		r.Error = err.Error()
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		r.Error = fmt.Sprintf("%s: %s", resp.Status, bytes.TrimSpace(msg))
		return
	}

	var (
		ttft      time.Duration
		last      time.Time
		doneAt    time.Time // zero until [DONE]
		usageSeen int       // completion_tokens at the last text chunk
		out       = sha256.New()
	)
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(nil, 16<<20)
	for sc.Scan() {
		line := sc.Bytes()
		data, ok := bytes.CutPrefix(line, []byte("data:"))
		if !ok {
			continue // blank separator, comment, event: or id: line
		}
		data = bytes.TrimSpace(data)
		if string(data) == "[DONE]" {
			doneAt = time.Now()
			break
		}
		now := time.Now()
		var c chunk
		if err := json.Unmarshal(data, &c); err != nil {
			r.Error = fmt.Sprintf("bad event %q: %v", truncate(data, 80), err)
			return
		}
		if len(c.Error) > 0 && string(c.Error) != "null" {
			r.Error = "server error: " + string(truncate(c.Error, 200))
			return
		}
		if c.Usage != nil {
			r.UsagePrompt = c.Usage.PromptTokens
			r.UsageOutput = c.Usage.CompletionTokens
			if d := c.Usage.PromptTokensDetails; d != nil && d.CachedTokens != nil {
				n := *d.CachedTokens
				r.UsageCached = &n
			}
		}
		if r.ServerReqID == "" && c.ID != "" {
			r.ServerReqID = c.ID
		}
		if r.AdmissionStepID == 0 && c.AdmissionStepID != 0 {
			r.AdmissionStepID = c.AdmissionStepID
		}
		text := c.text()
		hasText := text != ""
		if ttft == 0 && hasText {
			ttft = now.Sub(start)
			if len(c.TokenStepIDs) > 0 {
				r.FirstTokenStepID = c.TokenStepIDs[0]
			} else if c.StepID != 0 {
				r.FirstTokenStepID = c.StepID
			}
			if r.AdmissionStepID == 0 {
				r.AdmissionStepID = r.FirstTokenStepID
			}
		}
		if !hasText {
			continue
		}
		if r.Chunks > 0 {
			r.ITL = append(r.ITL, now.Sub(last).Seconds())
		}
		out.Write([]byte(text))
		nTok := 1
		if c.Usage != nil && len(c.TokenStepIDs) == 0 && c.Usage.CompletionTokens > usageSeen {
			nTok = c.Usage.CompletionTokens - usageSeen
		}
		if c.Usage != nil {
			usageSeen = c.Usage.CompletionTokens
		}
		if len(c.TokenStepIDs) > 0 || c.StepID != 0 {
			for len(r.TokenStepIDs) < len(r.TokenArrivalUnixNs) {
				r.TokenStepIDs = append(r.TokenStepIDs, 0)
			}
			if len(c.TokenStepIDs) > 0 {
				r.TokenStepIDs = append(r.TokenStepIDs, c.TokenStepIDs...)
				nTok = len(c.TokenStepIDs)
			} else {
				r.TokenStepIDs = append(r.TokenStepIDs, c.StepID)
			}
		} else if len(r.TokenStepIDs) > 0 {
			r.TokenStepIDs = append(r.TokenStepIDs, 0)
		}
		arrivalNs := now.UnixNano()
		for range nTok {
			r.TokenArrivalUnixNs = append(r.TokenArrivalUnixNs, arrivalNs)
		}
		last = now
		r.Chunks++
		r.StreamTokens += nTok
	}
	if err := sc.Err(); err != nil {
		r.Error = "read stream: " + err.Error()
		return
	}
	if doneAt.IsZero() {
		r.Error = "stream ended without [DONE]"
		return
	}
	r.E2E = doneAt.Sub(start).Seconds()
	if r.Chunks == 0 {
		if r.UsageOutput <= 0 {
			r.Error = "no generated text"
			return
		}
		// The server generated tokens but showed none of them, as when
		// it decodes only special tokens. There is no first token to time.
		// Its output hash is that of the empty text it showed, so that
		// compare pairs it with another server's output.
		r.Outcome = outcomeEmptyVisible
		r.OutputTokens = r.UsageOutput
		r.OutputSHA256 = hex.EncodeToString(out.Sum(nil))
		return
	}
	r.TTFT = ttft.Seconds()
	r.OutputSHA256 = hex.EncodeToString(out.Sum(nil))
	r.OutputTokens = r.StreamTokens
	if r.UsageOutput >= 0 {
		r.OutputTokens = r.UsageOutput
	}
}

func truncate(b []byte, n int) []byte {
	if len(b) > n {
		return append(b[:n:n], "..."...)
	}
	return b
}
