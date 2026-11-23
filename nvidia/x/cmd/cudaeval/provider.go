package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

type object = map[string]any

type httpProvider struct {
	kind, model, key string
}

func (c runConfig) newProvider() (Provider, error) {
	if c.replay != "" {
		raw, err := os.ReadFile(c.replay)
		if err != nil {
			return nil, err
		}
		var p replayProvider
		err = json.Unmarshal(raw, &p)
		return p, err
	}
	keys := map[string]string{"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "gemini": "GEMINI_API_KEY"}
	keyEnv, ok := keys[c.provider]
	if !ok {
		return nil, fmt.Errorf("unknown provider %q", c.provider)
	}
	if c.model == "" || os.Getenv(keyEnv) == "" {
		return nil, fmt.Errorf("provider %s requires -model and %s", c.provider, keyEnv)
	}
	return httpProvider{kind: c.provider, model: c.model, key: os.Getenv(keyEnv)}, nil
}

func (p httpProvider) Next(ctx context.Context, prompt string, tools []*mcp.Tool, history []turn) (reply, error) {
	endpoint, body := p.request(prompt, tools, history)
	data, err := json.Marshal(body)
	if err != nil {
		return reply{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(data))
	if err != nil {
		return reply{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	switch p.kind {
	case "openai":
		req.Header.Set("Authorization", "Bearer "+p.key)
	case "anthropic":
		req.Header.Set("x-api-key", p.key)
		req.Header.Set("anthropic-version", "2023-06-01")
	case "gemini":
		req.Header.Set("x-goog-api-key", p.key)
	}
	// Never follow redirects with a provider credential.
	client := &http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	res, err := client.Do(req)
	if err != nil {
		return reply{}, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return reply{}, fmt.Errorf("%s returned HTTP %d", p.kind, res.StatusCode)
	}
	return p.decode(json.NewDecoder(io.LimitReader(res.Body, 16<<20)))
}

func (p httpProvider) request(prompt string, tools []*mcp.Tool, history []turn) (string, object) {
	var definitions []object
	for _, tool := range tools {
		definition := object{"name": tool.Name, "description": tool.Description}
		switch p.kind {
		case "anthropic":
			definition["input_schema"] = tool.InputSchema
		case "openai":
			definition["parameters"] = tool.InputSchema
			definition = object{"type": "function", "function": definition}
		case "gemini":
			definition["parametersJsonSchema"] = tool.InputSchema
		}
		definitions = append(definitions, definition)
	}
	var messages []object
	switch p.kind {
	case "anthropic":
		messages = append(messages, object{"role": "user", "content": prompt})
		for _, turn := range history {
			var blocks, results []object
			if turn.Text != "" {
				blocks = append(blocks, object{"type": "text", "text": turn.Text})
			}
			for _, result := range turn.Results {
				blocks = append(blocks, object{"type": "tool_use", "id": result.Call.ID,
					"name": result.Call.Name, "input": result.Call.Arguments})
				results = append(results, object{"type": "tool_result", "tool_use_id": result.Call.ID,
					"content": string(result.Raw)})
			}
			messages = append(messages, object{"role": "assistant", "content": blocks},
				object{"role": "user", "content": results})
		}
		return "https://api.anthropic.com/v1/messages", object{
			"model": p.model, "max_tokens": 4096, "tools": definitions, "messages": messages,
		}
	case "gemini":
		messages = append(messages, object{"role": "user", "parts": []object{{"text": prompt}}})
		for _, turn := range history {
			var parts, results []object
			if len(turn.wire) != 0 {
				parts = turn.wire
			}
			for _, result := range turn.Results {
				results = append(results, object{"functionResponse": object{
					"name": result.Call.Name, "response": result.Raw,
				}})
			}
			messages = append(messages, object{"role": "model", "parts": parts},
				object{"role": "user", "parts": results})
		}
		model := strings.TrimPrefix(p.model, "models/")
		return "https://generativelanguage.googleapis.com/v1beta/models/" + url.PathEscape(model) + ":generateContent", object{
			"tools": []object{{"functionDeclarations": definitions}}, "contents": messages,
		}
	default:
		messages = append(messages, object{"role": "user", "content": prompt})
		for _, turn := range history {
			var calls []object
			for _, result := range turn.Results {
				calls = append(calls, object{"id": result.Call.ID, "type": "function", "function": object{
					"name": result.Call.Name, "arguments": string(result.Call.Arguments),
				}})
			}
			messages = append(messages, object{"role": "assistant", "content": turn.Text, "tool_calls": calls})
			for _, result := range turn.Results {
				messages = append(messages, object{"role": "tool", "tool_call_id": result.Call.ID,
					"content": string(result.Raw)})
			}
		}
		return "https://api.openai.com/v1/chat/completions", object{
			"model": p.model, "tools": definitions, "messages": messages,
		}
	}
}

func (p httpProvider) decode(d *json.Decoder) (reply, error) {
	var r reply
	switch p.kind {
	case "anthropic":
		var msg struct {
			Content []struct {
				Type, ID, Name, Text string
				Input                json.RawMessage
			}
			Usage struct {
				Input  *int `json:"input_tokens"`
				Output *int `json:"output_tokens"`
				Cached *int `json:"cache_read_input_tokens"`
			}
		}
		if err := d.Decode(&msg); err != nil {
			return r, err
		}
		for _, b := range msg.Content {
			switch b.Type {
			case "tool_use":
				r.Calls = append(r.Calls, toolCall{ID: b.ID, Name: b.Name, Arguments: b.Input})
			case "text":
				r.Text += b.Text
			}
		}
		r.Usage = &usage{Input: msg.Usage.Input, Output: msg.Usage.Output, Cached: msg.Usage.Cached}
	case "gemini":
		var msg struct {
			Candidates []struct {
				Content struct{ Parts []json.RawMessage }
			}
			Usage struct {
				Input  *int `json:"promptTokenCount"`
				Output *int `json:"candidatesTokenCount"`
				Cached *int `json:"cachedContentTokenCount"`
			} `json:"usageMetadata"`
		}
		if err := d.Decode(&msg); err != nil {
			return r, err
		}
		if len(msg.Candidates) != 1 {
			return r, errors.New("gemini returned no unique candidate")
		}
		for i, raw := range msg.Candidates[0].Content.Parts {
			var part struct {
				Text string
				Call *struct {
					ID, Name string
					Args     json.RawMessage
				} `json:"functionCall"`
			}
			if err := json.Unmarshal(raw, &part); err != nil {
				return r, err
			}
			var wire object
			if err := json.Unmarshal(raw, &wire); err != nil {
				return r, err
			}
			r.wire = append(r.wire, wire)
			r.Text += part.Text
			if part.Call != nil {
				id := part.Call.ID
				if id == "" {
					id = fmt.Sprint(i + 1)
				}
				args := part.Call.Args
				if len(args) == 0 {
					args = json.RawMessage("{}")
				}
				r.Calls = append(r.Calls, toolCall{ID: id, Name: part.Call.Name, Arguments: args})
			}
		}
		r.Usage = &usage{Input: msg.Usage.Input, Output: msg.Usage.Output, Cached: msg.Usage.Cached}
	default:
		var msg struct {
			Choices []struct {
				Message struct {
					Content string
					Calls   []struct {
						ID, Type string
						Function struct{ Name, Arguments string }
					} `json:"tool_calls"`
				}
			}
			Usage struct {
				Input   *int `json:"prompt_tokens"`
				Output  *int `json:"completion_tokens"`
				Details struct {
					Cached *int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			}
		}
		if err := d.Decode(&msg); err != nil {
			return r, err
		}
		if len(msg.Choices) != 1 {
			return r, errors.New("openai returned no unique choice")
		}
		r.Text = msg.Choices[0].Message.Content
		for _, call := range msg.Choices[0].Message.Calls {
			if call.Type != "function" || !json.Valid([]byte(call.Function.Arguments)) {
				return r, errors.New("invalid OpenAI function call")
			}
			r.Calls = append(r.Calls, toolCall{ID: call.ID, Name: call.Function.Name, Arguments: json.RawMessage(call.Function.Arguments)})
		}
		r.Usage = &usage{Input: msg.Usage.Input, Output: msg.Usage.Output, Cached: msg.Usage.Details.Cached}
	}
	if r.Text == "" && len(r.Calls) == 0 {
		return r, errors.New("provider returned an empty reply")
	}
	return r, nil
}
