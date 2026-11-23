// SPDX-License-Identifier: Apache-2.0

package fallback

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
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

const (
	chatCompletionsPath = "/v1/chat/completions"
	healthPath          = "/health"
	defaultCLIWaitDelay = 2 * time.Second
)

// EdgeBackend serves chat completion requests locally when the primary cloud
// endpoint is unavailable or the circuit breaker is open.
type EdgeBackend interface {
	ServeChat(ctx context.Context, reqBody []byte, stream bool) (statusCode int, contentType string, body io.ReadCloser, err error)
	Healthy(ctx context.Context) error
	Name() string
}

// HTTPBackend forwards OpenAI /v1/chat/completions requests to a local
// mlx-lm-serve HTTP server, optionally rewriting the request model to an
// edge-resident model.
// The zero value is not usable; construct one with [NewHTTPBackend].
type HTTPBackend struct {
	chatURL   string
	healthURL string
	edgeModel string
	client    *http.Client
}

// NewHTTPBackend constructs an [HTTPBackend] targeting endpoint (for example,
// "http://127.0.0.1:8080"). If edgeModel is non-empty, each forwarded request's
// "model" field is rewritten to edgeModel. If client is nil, a default
// http.Client is used.
func NewHTTPBackend(endpoint, edgeModel string, client *http.Client) (*HTTPBackend, error) {
	chatURL, healthURL, err := parseEndpointURLs(endpoint)
	if err != nil {
		return nil, fmt.Errorf("fallback: invalid edge endpoint: %w", err)
	}
	if client == nil {
		client = &http.Client{}
	}
	return &HTTPBackend{
		chatURL:   chatURL,
		healthURL: healthURL,
		edgeModel: strings.TrimSpace(edgeModel),
		client:    client,
	}, nil
}

// Name returns the backend identifier.
func (b *HTTPBackend) Name() string {
	return "mlx-lm-serve"
}

// ServeChat forwards reqBody to the configured MLX HTTP server's
// /v1/chat/completions endpoint, rewriting "model" when EdgeModel is set.
func (b *HTTPBackend) ServeChat(ctx context.Context, reqBody []byte, stream bool) (int, string, io.ReadCloser, error) {
	body := reqBody
	if b.edgeModel != "" {
		rewritten, err := rewriteModel(reqBody, b.edgeModel)
		if err != nil {
			return 0, "", nil, err
		}
		body = rewritten
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, b.chatURL, bytes.NewReader(body))
	if err != nil {
		return 0, "", nil, fmt.Errorf("fallback: build edge request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if stream {
		req.Header.Set("Accept", "text/event-stream")
	} else {
		req.Header.Set("Accept", "application/json")
	}

	resp, err := b.client.Do(req)
	if err != nil {
		return 0, "", nil, fmt.Errorf("fallback: http edge request: %w", err)
	}
	return resp.StatusCode, resp.Header.Get("Content-Type"), resp.Body, nil
}

// Healthy probes GET /health on the edge server and returns nil on a 2xx reply.
func (b *HTTPBackend) Healthy(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, b.healthURL, nil)
	if err != nil {
		return fmt.Errorf("fallback: build edge health request: %w", err)
	}
	resp, err := b.client.Do(req)
	if err != nil {
		return fmt.Errorf("fallback: edge health check: %w", err)
	}
	defer func() {
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		_ = resp.Body.Close()
	}()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("fallback: edge health returned status %d", resp.StatusCode)
	}
	return nil
}

// CLIBackend executes mlx-lm-generate (or a custom compatible binary) in its
// own process group and formats its stdout as an OpenAI chat.completion JSON
// response or SSE stream.
// The zero value is not usable; construct one with [NewCLIBackend].
type CLIBackend struct {
	// PromptFlag is the flag name passed before the extracted prompt.
	// Defaults to "-prompt". If empty, the prompt is passed positionally.
	PromptFlag string

	// ModelFlag is the flag name passed before the model identifier.
	// Defaults to "-model". If empty, no model flag is passed.
	ModelFlag string

	// WaitDelay bounds how long cmd.Wait waits for I/O after process
	// cancellation. Defaults to 2s.
	WaitDelay time.Duration

	// Now supplies timestamps for synthesized completion objects.
	// If nil, time.Now is used.
	Now func() time.Time

	binary    string
	edgeModel string
	extraArgs []string
	seq       atomic.Uint64
}

// NewCLIBackend constructs a [CLIBackend] that runs binary with optional
// edgeModel and extraArgs.
func NewCLIBackend(binary, edgeModel string, extraArgs []string) (*CLIBackend, error) {
	binary = strings.TrimSpace(binary)
	if binary == "" {
		return nil, errors.New("fallback: cli backend binary must not be empty")
	}
	argsCopy := make([]string, len(extraArgs))
	copy(argsCopy, extraArgs)
	return &CLIBackend{
		PromptFlag: "-prompt",
		ModelFlag:  "-model",
		WaitDelay:  defaultCLIWaitDelay,
		binary:     binary,
		edgeModel:  strings.TrimSpace(edgeModel),
		extraArgs:  argsCopy,
	}, nil
}

// Name returns the backend identifier.
func (b *CLIBackend) Name() string {
	return "mlx-lm-generate"
}

// Healthy verifies that the configured binary exists and can be resolved.
func (b *CLIBackend) Healthy(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	resolved, err := exec.LookPath(b.binary)
	if err != nil {
		return fmt.Errorf("fallback: cli edge binary %q not found: %w", b.binary, err)
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return fmt.Errorf("fallback: stat cli edge binary %q: %w", resolved, err)
	}
	if info.IsDir() {
		return fmt.Errorf("fallback: cli edge binary %q is a directory", resolved)
	}
	return nil
}

// ServeChat parses the OpenAI chat request in reqBody, runs the configured CLI
// binary in an isolated process group, and returns either an OpenAI
// chat.completion JSON response or an SSE chat.completion.chunk stream.
func (b *CLIBackend) ServeChat(ctx context.Context, reqBody []byte, stream bool) (int, string, io.ReadCloser, error) {
	prompt, reqModel, err := extractPromptAndModel(reqBody)
	if err != nil {
		return 0, "", nil, err
	}
	model := b.edgeModel
	if model == "" {
		model = reqModel
	}

	args := b.buildArgs(model, prompt)
	id := fmt.Sprintf("chatcmpl-edge-%d", b.seq.Add(1))
	created := b.now().Unix()

	if !stream {
		return b.serveBuffered(ctx, args, id, model, created)
	}
	return b.serveStream(ctx, args, id, model, created)
}

func (b *CLIBackend) now() time.Time {
	if b.Now != nil {
		return b.Now()
	}
	return time.Now()
}

func (b *CLIBackend) waitDelay() time.Duration {
	if b.WaitDelay > 0 {
		return b.WaitDelay
	}
	return defaultCLIWaitDelay
}

func (b *CLIBackend) buildArgs(model, prompt string) []string {
	args := make([]string, 0, len(b.extraArgs)+4)
	if model != "" && b.ModelFlag != "" {
		args = append(args, b.ModelFlag, model)
	}
	if b.PromptFlag != "" {
		args = append(args, b.PromptFlag, prompt)
	} else {
		args = append(args, prompt)
	}
	args = append(args, b.extraArgs...)
	return args
}

func (b *CLIBackend) serveBuffered(ctx context.Context, args []string, id, model string, created int64) (int, string, io.ReadCloser, error) {
	cmd := exec.CommandContext(ctx, b.binary, args...)
	configureCmd(cmd, b.waitDelay())

	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return 0, "", nil, fmt.Errorf("fallback: cli edge canceled: %w", ctxErr)
		}
		errMsg := strings.TrimSpace(stderr.String())
		if errMsg != "" {
			return 0, "", nil, fmt.Errorf("fallback: cli edge %q failed: %w: %s", b.binary, err, errMsg)
		}
		return 0, "", nil, fmt.Errorf("fallback: cli edge %q failed: %w", b.binary, err)
	}

	content := strings.TrimRight(stdout.String(), "\r\n")
	resp := chatCompletionResponse{
		ID:      id,
		Object:  "chat.completion",
		Created: created,
		Model:   model,
		Choices: []chatCompletionChoice{
			{
				Index: 0,
				Message: chatCompletionMessage{
					Role:    "assistant",
					Content: content,
				},
				FinishReason: "stop",
			},
		},
	}
	data, err := json.Marshal(resp)
	if err != nil {
		return 0, "", nil, fmt.Errorf("fallback: encode cli edge response: %w", err)
	}
	return http.StatusOK, "application/json", io.NopCloser(bytes.NewReader(data)), nil
}

func (b *CLIBackend) serveStream(ctx context.Context, args []string, id, model string, created int64) (int, string, io.ReadCloser, error) {
	runCtx, cancel := context.WithCancel(ctx)
	cmd := exec.CommandContext(runCtx, b.binary, args...)
	configureCmd(cmd, b.waitDelay())

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		cancel()
		return 0, "", nil, fmt.Errorf("fallback: cli edge stdout pipe: %w", err)
	}
	var stderr bytes.Buffer
	cmd.Stderr = &stderr

	if err := cmd.Start(); err != nil {
		cancel()
		return 0, "", nil, fmt.Errorf("fallback: start cli edge %q: %w", b.binary, err)
	}

	// Read the first chunk before returning HTTP 200 so immediate startup
	// failures or pre-output cancellations surface as ServeChat errors.
	firstBuf := make([]byte, 4096)
	n, firstErr := stdout.Read(firstBuf)
	if n == 0 {
		waitErr := cmd.Wait()
		cancel()
		if ctxErr := ctx.Err(); ctxErr != nil {
			return 0, "", nil, fmt.Errorf("fallback: cli edge canceled: %w", ctxErr)
		}
		if waitErr != nil {
			errMsg := strings.TrimSpace(stderr.String())
			if errMsg != "" {
				return 0, "", nil, fmt.Errorf("fallback: cli edge %q failed: %w: %s", b.binary, waitErr, errMsg)
			}
			return 0, "", nil, fmt.Errorf("fallback: cli edge %q failed: %w", b.binary, waitErr)
		}
		if firstErr != nil && !errors.Is(firstErr, io.EOF) {
			return 0, "", nil, fmt.Errorf("fallback: read cli edge stdout: %w", firstErr)
		}
		var out bytes.Buffer
		_ = writeSSEChunk(&out, id, model, created, "assistant", "", nil)
		stop := "stop"
		_ = writeSSEChunk(&out, id, model, created, "", "", &stop)
		out.WriteString("data: [DONE]\n\n")
		return http.StatusOK, "text/event-stream", io.NopCloser(bytes.NewReader(out.Bytes())), nil
	}

	pr, pw := io.Pipe()
	done := make(chan struct{})
	firstData := append([]byte(nil), firstBuf[:n]...)

	go func() {
		defer close(done)
		defer cancel()

		var carry []byte
		sentRole := false

		emit := func(raw []byte, flushAll bool) error {
			data := raw
			if len(carry) > 0 {
				data = append(carry, raw...)
				carry = nil
			}
			if !flushAll {
				valid, rem := splitCompleteUTF8(data)
				data = valid
				if len(rem) > 0 {
					carry = append([]byte(nil), rem...)
				}
			}
			if len(data) == 0 {
				return nil
			}
			role := ""
			if !sentRole {
				role = "assistant"
				sentRole = true
			}
			return writeSSEChunk(pw, id, model, created, role, string(data), nil)
		}

		writeErr := emit(firstData, errors.Is(firstErr, io.EOF))
		readErr := firstErr
		buf := make([]byte, 4096)
		for writeErr == nil && readErr == nil {
			rn, err := stdout.Read(buf)
			if rn > 0 {
				writeErr = emit(buf[:rn], errors.Is(err, io.EOF))
			}
			readErr = err
		}
		if writeErr == nil && len(carry) > 0 {
			writeErr = emit(nil, true)
		}

		// If the consumer closed early, ensure the child process group is
		// killed before waiting so cmd.Wait cannot hang.
		if writeErr != nil {
			cancel()
		}
		waitErr := cmd.Wait()

		if writeErr != nil {
			_ = pw.CloseWithError(writeErr)
			return
		}
		if readErr != nil && !errors.Is(readErr, io.EOF) {
			_ = pw.CloseWithError(readErr)
			return
		}
		if waitErr != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				_ = pw.CloseWithError(ctxErr)
			} else {
				_ = pw.CloseWithError(waitErr)
			}
			return
		}

		stop := "stop"
		if err := writeSSEChunk(pw, id, model, created, "", "", &stop); err != nil {
			_ = pw.CloseWithError(err)
			return
		}
		if _, err := io.WriteString(pw, "data: [DONE]\n\n"); err != nil {
			_ = pw.CloseWithError(err)
			return
		}
		_ = pw.Close()
	}()

	reader := &cliStreamReader{
		pr:     pr,
		cancel: cancel,
		done:   done,
	}
	return http.StatusOK, "text/event-stream", reader, nil
}

type cliStreamReader struct {
	pr     *io.PipeReader
	cancel context.CancelFunc
	done   chan struct{}
	once   sync.Once
}

func (r *cliStreamReader) Read(p []byte) (int, error) {
	return r.pr.Read(p)
}

func (r *cliStreamReader) Close() error {
	var err error
	r.once.Do(func() {
		r.cancel()
		err = r.pr.Close()
		<-r.done
	})
	return err
}

type chatCompletionResponse struct {
	ID      string                 `json:"id"`
	Object  string                 `json:"object"`
	Created int64                  `json:"created"`
	Model   string                 `json:"model"`
	Choices []chatCompletionChoice `json:"choices"`
}

type chatCompletionChoice struct {
	Index        int                   `json:"index"`
	Message      chatCompletionMessage `json:"message"`
	FinishReason string                `json:"finish_reason"`
}

type chatCompletionMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatCompletionChunk struct {
	ID      string                      `json:"id"`
	Object  string                      `json:"object"`
	Created int64                       `json:"created"`
	Model   string                      `json:"model"`
	Choices []chatCompletionChunkChoice `json:"choices"`
}

type chatCompletionChunkChoice struct {
	Index        int                     `json:"index"`
	Delta        chatCompletionChunkData `json:"delta"`
	FinishReason *string                 `json:"finish_reason"`
}

type chatCompletionChunkData struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`
}

func writeSSEChunk(w io.Writer, id, model string, created int64, role, content string, finishReason *string) error {
	chunk := chatCompletionChunk{
		ID:      id,
		Object:  "chat.completion.chunk",
		Created: created,
		Model:   model,
		Choices: []chatCompletionChunkChoice{
			{
				Index: 0,
				Delta: chatCompletionChunkData{
					Role:    role,
					Content: content,
				},
				FinishReason: finishReason,
			},
		},
	}
	data, err := json.Marshal(chunk)
	if err != nil {
		return err
	}
	var line bytes.Buffer
	line.Grow(len(data) + 8)
	line.WriteString("data: ")
	line.Write(data)
	line.WriteString("\n\n")
	_, err = w.Write(line.Bytes())
	return err
}

func splitCompleteUTF8(b []byte) (valid, rem []byte) {
	if len(b) == 0 {
		return nil, nil
	}
	// Check at most the trailing 3 bytes for an incomplete UTF-8 sequence.
	start := len(b) - 1
	for i := 0; i < 3 && start > 0 && !utf8.RuneStart(b[start]); i++ {
		start--
	}
	if !utf8.FullRune(b[start:]) {
		return b[:start], b[start:]
	}
	return b, nil
}

func parseEndpointURLs(raw string) (chatURL, healthURL string, err error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", "", errors.New("endpoint must not be empty")
	}
	u, err := url.Parse(raw)
	if err != nil {
		return "", "", err
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return "", "", fmt.Errorf("unsupported scheme %q (want http or https)", u.Scheme)
	}
	if u.Host == "" {
		return "", "", errors.New("endpoint must include host")
	}

	base := *u
	base.RawQuery = ""
	base.Fragment = ""
	cleanPath := strings.TrimRight(base.Path, "/")

	chat := base
	health := base
	if strings.HasSuffix(cleanPath, chatCompletionsPath) {
		chat.Path = cleanPath
		prefix := strings.TrimSuffix(cleanPath, chatCompletionsPath)
		health.Path = prefix + healthPath
	} else {
		chat.Path = cleanPath + chatCompletionsPath
		health.Path = cleanPath + healthPath
	}
	return chat.String(), health.String(), nil
}

func rewriteModel(reqBody []byte, edgeModel string) ([]byte, error) {
	if edgeModel == "" {
		return reqBody, nil
	}
	var payload map[string]json.RawMessage
	if err := json.Unmarshal(reqBody, &payload); err != nil {
		return nil, fmt.Errorf("fallback: decode request for model rewrite: %w", err)
	}
	if payload == nil {
		return nil, errors.New("fallback: request body must be a JSON object")
	}
	modelJSON, err := json.Marshal(edgeModel)
	if err != nil {
		return nil, err
	}
	payload["model"] = modelJSON
	return json.Marshal(payload)
}

func extractPromptAndModel(reqBody []byte) (prompt, model string, err error) {
	var req struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(reqBody, &req); err != nil {
		return "", "", fmt.Errorf("fallback: decode chat request: %w", err)
	}
	if len(req.Messages) == 0 {
		return "", "", errors.New("fallback: chat request has no messages")
	}

	if len(req.Messages) == 1 && (req.Messages[0].Role == "" || req.Messages[0].Role == "user") {
		text, err := extractMessageContent(req.Messages[0].Content)
		if err != nil {
			return "", "", err
		}
		return text, req.Model, nil
	}

	var sb strings.Builder
	for i, msg := range req.Messages {
		text, err := extractMessageContent(msg.Content)
		if err != nil {
			return "", "", err
		}
		if i > 0 {
			sb.WriteByte('\n')
		}
		role := msg.Role
		if role == "" {
			role = "user"
		}
		sb.WriteString(role)
		sb.WriteString(": ")
		sb.WriteString(text)
	}
	return sb.String(), req.Model, nil
}

func extractMessageContent(raw json.RawMessage) (string, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return "", nil
	}
	var text string
	if err := json.Unmarshal(trimmed, &text); err == nil {
		return text, nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(trimmed, &parts); err == nil {
		var sb strings.Builder
		for _, p := range parts {
			if p.Text != "" {
				if sb.Len() > 0 {
					sb.WriteByte('\n')
				}
				sb.WriteString(p.Text)
			}
		}
		return sb.String(), nil
	}
	return "", errors.New("fallback: unsupported message content format")
}
