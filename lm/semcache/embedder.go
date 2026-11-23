// SPDX-License-Identifier: Apache-2.0

package semcache

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	defaultEmbedTimeout  = 10 * time.Second
	defaultMaxEmbedBytes = 4 << 20 // 4 MiB
)

// Embedder computes dense float32 embedding vectors for prompt text.
type Embedder interface {
	Embed(ctx context.Context, text string) ([]float32, error)
}

// EmbedderFunc adapts a function to the [Embedder] interface.
type EmbedderFunc func(ctx context.Context, text string) ([]float32, error)

// Embed calls f(ctx, text).
func (f EmbedderFunc) Embed(ctx context.Context, text string) ([]float32, error) {
	return f(ctx, text)
}

// HTTPEmbedderConfig configures an [HTTPEmbedder].
type HTTPEmbedderConfig struct {
	// Endpoint is the base URL (e.g. "http://localhost:8080") or full
	// embeddings URL (e.g. "http://localhost:8080/v1/embeddings").
	Endpoint string

	// Model is the embedding model name sent in the request payload.
	Model string

	// APIKey, if non-empty, is sent as a Bearer token in Authorization.
	APIKey string

	// Client is the HTTP client used for requests. If nil, a client with
	// Timeout (default 10s) is constructed.
	Client *http.Client

	// Timeout is used when Client is nil. Defaults to 10s.
	Timeout time.Duration

	// MaxResponseBytes caps the response body size read from the server.
	// Defaults to 4 MiB.
	MaxResponseBytes int64
}

// HTTPEmbedder calls an OpenAI-compatible POST /v1/embeddings endpoint.
// The zero value is not usable; construct one with [NewHTTPEmbedder].
type HTTPEmbedder struct {
	endpoint         string
	model            string
	apiKey           string
	client           *http.Client
	maxResponseBytes int64
}

// NewHTTPEmbedder validates cfg and returns an [HTTPEmbedder].
func NewHTTPEmbedder(cfg HTTPEmbedderConfig) (*HTTPEmbedder, error) {
	if strings.TrimSpace(cfg.Endpoint) == "" {
		return nil, errors.New("semcache: embedder endpoint must not be empty")
	}
	u, err := url.Parse(cfg.Endpoint)
	if err != nil {
		return nil, fmt.Errorf("semcache: parse embedder endpoint: %w", err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return nil, fmt.Errorf("semcache: embedder endpoint %q must be an http or https URL", cfg.Endpoint)
	}
	if cfg.Timeout < 0 {
		return nil, errors.New("semcache: embedder timeout must be non-negative")
	}
	if cfg.MaxResponseBytes < 0 {
		return nil, errors.New("semcache: embedder max response bytes must be non-negative")
	}

	path := strings.TrimRight(u.Path, "/")
	switch {
	case strings.HasSuffix(path, "/v1/embeddings"):
		u.Path = path
	case strings.HasSuffix(path, "/v1"):
		u.Path = path + "/embeddings"
	default:
		u.Path = path + "/v1/embeddings"
	}

	client := cfg.Client
	if client == nil {
		timeout := cfg.Timeout
		if timeout == 0 {
			timeout = defaultEmbedTimeout
		}
		client = &http.Client{Timeout: timeout}
	}

	maxBytes := cfg.MaxResponseBytes
	if maxBytes == 0 {
		maxBytes = defaultMaxEmbedBytes
	}

	return &HTTPEmbedder{
		endpoint:         u.String(),
		model:            cfg.Model,
		apiKey:           cfg.APIKey,
		client:           client,
		maxResponseBytes: maxBytes,
	}, nil
}

type embedRequest struct {
	Model string `json:"model,omitempty"`
	Input string `json:"input"`
}

type embedResponse struct {
	Data []struct {
		Embedding []float32 `json:"embedding"`
	} `json:"data"`
}

// Embed posts text to the configured OpenAI-compatible embeddings endpoint and
// returns the first embedding vector.
func (e *HTTPEmbedder) Embed(ctx context.Context, text string) ([]float32, error) {
	payload, err := json.Marshal(embedRequest{
		Model: e.model,
		Input: text,
	})
	if err != nil {
		return nil, fmt.Errorf("semcache: marshal embed request: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.endpoint, bytes.NewReader(payload))
	if err != nil {
		return nil, fmt.Errorf("semcache: build embed request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	if e.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+e.apiKey)
	}

	resp, err := e.client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("semcache: embed request failed: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, e.maxResponseBytes+1))
	if err != nil {
		return nil, fmt.Errorf("semcache: read embed response: %w", err)
	}
	if int64(len(body)) > e.maxResponseBytes {
		return nil, fmt.Errorf("semcache: embed response exceeds %d bytes", e.maxResponseBytes)
	}

	if resp.StatusCode != http.StatusOK {
		msg := strings.TrimSpace(string(body))
		if len(msg) > 256 {
			msg = msg[:256]
		}
		return nil, fmt.Errorf("semcache: embed endpoint returned status %d: %s", resp.StatusCode, msg)
	}

	var parsed embedResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("semcache: decode embed response: %w", err)
	}
	if len(parsed.Data) == 0 || len(parsed.Data[0].Embedding) == 0 {
		return nil, fmt.Errorf("semcache: embed response missing vector: %w", ErrEmptyVector)
	}
	return parsed.Data[0].Embedding, nil
}
