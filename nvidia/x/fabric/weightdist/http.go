package weightdist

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

type publishRequest struct {
	Identity SourceIdentity `json:"identity"`
	WorkerID string         `json:"worker_id"`
	Metadata WorkerMetadata `json:"metadata"`
}

type publishResponse struct {
	SourceID string `json:"mx_source_id"`
}

type listResponse struct {
	Sources []SourceInstanceRef `json:"sources"`
}

type updateStatusRequest struct {
	SourceID   string       `json:"mx_source_id"`
	WorkerID   string       `json:"worker_id"`
	WorkerRank uint32       `json:"worker_rank"`
	Status     SourceStatus `json:"status"`
	SourceLoad *float64     `json:"source_load,omitempty"`
}

type donorLeaseRequest struct {
	SourceID   string      `json:"mx_source_id"`
	OwnerToken string      `json:"owner_token"`
	Action     LeaseAction `json:"action"`
	TTLSeconds int64       `json:"ttl_seconds"`
}

type donorLeaseResponse struct {
	Granted bool `json:"granted"`
}

type errorResponse struct {
	Error string `json:"error"`
}

// maxRequestBody bounds the JSON body of every POST the handlers accept.
const maxRequestBody = 1 << 20

// maxLeaseSeconds bounds client-supplied lease durations.
const maxLeaseSeconds = 7 * 24 * 60 * 60

func limitBody(w http.ResponseWriter, r *http.Request) io.Reader {
	return http.MaxBytesReader(w, r.Body, maxRequestBody)
}

// clampSeconds converts a client-supplied seconds count to a Duration without
// overflowing. Negative values are returned as zero.
func clampSeconds(s int64) time.Duration {
	if s < 0 {
		return 0
	}
	if s > maxLeaseSeconds {
		s = maxLeaseSeconds
	}
	return time.Duration(s) * time.Second
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeStoreError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, ErrInvalidArgument):
		writeJSON(w, http.StatusBadRequest, errorResponse{Error: err.Error()})
	case errors.Is(err, ErrNotFound):
		writeJSON(w, http.StatusNotFound, errorResponse{Error: err.Error()})
	case errors.Is(err, ErrDraining):
		writeJSON(w, http.StatusServiceUnavailable, errorResponse{Error: err.Error()})
	default:
		writeJSON(w, http.StatusInternalServerError, errorResponse{Error: err.Error()})
	}
}

// NewHTTPHandler serves a [Store] over stdlib net/http + JSON. If
// heartbeatTimeout > 0, List requests that leave HeartbeatTimeout unset inherit
// it so expired READY sources are filtered automatically.
func NewHTTPHandler(store Store, heartbeatTimeout time.Duration) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/v1/publish", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
			return
		}
		var req publishRequest
		if err := json.NewDecoder(limitBody(w, r)).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, errorResponse{Error: err.Error()})
			return
		}
		id, err := store.Publish(r.Context(), req.Identity, req.WorkerID, req.Metadata)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, publishResponse{SourceID: id})
	})

	mux.HandleFunc("/v1/list", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
			return
		}
		var filter ListFilter
		if err := json.NewDecoder(limitBody(w, r)).Decode(&filter); err != nil && !errors.Is(err, io.EOF) {
			writeJSON(w, http.StatusBadRequest, errorResponse{Error: err.Error()})
			return
		}
		if filter.HeartbeatTimeout == 0 && heartbeatTimeout > 0 {
			filter.HeartbeatTimeout = heartbeatTimeout
		}
		sources, err := store.List(r.Context(), filter)
		if err != nil {
			writeStoreError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, listResponse{Sources: sources})
	})

	mux.HandleFunc("/v1/metadata", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
			return
		}
		q := r.URL.Query()
		rec, err := store.Get(r.Context(), q.Get("source_id"), q.Get("worker_id"))
		if err != nil {
			writeStoreError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, rec)
	})

	mux.HandleFunc("/v1/status", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
			return
		}
		var req updateStatusRequest
		if err := json.NewDecoder(limitBody(w, r)).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, errorResponse{Error: err.Error()})
			return
		}
		if err := store.UpdateStatus(r.Context(), req.SourceID, req.WorkerID, req.WorkerRank, req.Status, req.SourceLoad); err != nil {
			writeStoreError(w, err)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})

	mux.HandleFunc("/v1/worker", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodDelete {
			writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
			return
		}
		q := r.URL.Query()
		if err := store.RemoveWorker(r.Context(), q.Get("source_id"), q.Get("worker_id")); err != nil {
			writeStoreError(w, err)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})

	mux.HandleFunc("/v1/donor-lease", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
			return
		}
		var req donorLeaseRequest
		if err := json.NewDecoder(limitBody(w, r)).Decode(&req); err != nil {
			writeJSON(w, http.StatusBadRequest, errorResponse{Error: err.Error()})
			return
		}
		granted, err := store.DonorLease(r.Context(), req.SourceID, req.OwnerToken, req.Action, clampSeconds(req.TTLSeconds))
		if err != nil {
			writeStoreError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, donorLeaseResponse{Granted: granted})
	})

	return mux
}

// HTTPClient implements [Store] against a server created with [NewHTTPHandler].
type HTTPClient struct {
	baseURL string
	hc      *http.Client
}

// NewHTTPClient constructs an [HTTPClient] targeting baseURL. If hc is nil,
// http.DefaultClient is used.
func NewHTTPClient(baseURL string, hc *http.Client) *HTTPClient {
	if hc == nil {
		hc = http.DefaultClient
	}
	return &HTTPClient{
		baseURL: strings.TrimRight(baseURL, "/"),
		hc:      hc,
	}
}

func (c *HTTPClient) doJSON(ctx context.Context, method, path string, reqBody, respBody any) error {
	var bodyReader io.Reader
	if reqBody != nil {
		data, err := json.Marshal(reqBody)
		if err != nil {
			return fmt.Errorf("marshal request: %w", err)
		}
		bodyReader = bytes.NewReader(data)
	}
	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, bodyReader)
	if err != nil {
		return fmt.Errorf("build request: %w", err)
	}
	if reqBody != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.hc.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		var er errorResponse
		_ = json.NewDecoder(resp.Body).Decode(&er)
		msg := er.Error
		if msg == "" {
			msg = resp.Status
		}
		switch resp.StatusCode {
		case http.StatusNotFound:
			return fmt.Errorf("%s: %w", msg, ErrNotFound)
		case http.StatusBadRequest:
			return fmt.Errorf("%s: %w", msg, ErrInvalidArgument)
		case http.StatusServiceUnavailable:
			return fmt.Errorf("%s: %w", msg, ErrDraining)
		default:
			return fmt.Errorf("http %d: %s", resp.StatusCode, msg)
		}
	}
	if respBody != nil {
		if err := json.NewDecoder(resp.Body).Decode(respBody); err != nil {
			return fmt.Errorf("decode response: %w", err)
		}
	}
	return nil
}

// Publish implements [Store].
func (c *HTTPClient) Publish(ctx context.Context, id SourceIdentity, workerID string, meta WorkerMetadata) (string, error) {
	var resp publishResponse
	err := c.doJSON(ctx, http.MethodPost, "/v1/publish", publishRequest{
		Identity: id,
		WorkerID: workerID,
		Metadata: meta,
	}, &resp)
	return resp.SourceID, err
}

// List implements [Store].
func (c *HTTPClient) List(ctx context.Context, filter ListFilter) ([]SourceInstanceRef, error) {
	var resp listResponse
	err := c.doJSON(ctx, http.MethodPost, "/v1/list", filter, &resp)
	return resp.Sources, err
}

// Get implements [Store].
func (c *HTTPClient) Get(ctx context.Context, sourceID, workerID string) (*WorkerRecord, error) {
	q := url.Values{}
	q.Set("source_id", sourceID)
	q.Set("worker_id", workerID)
	var rec WorkerRecord
	if err := c.doJSON(ctx, http.MethodGet, "/v1/metadata?"+q.Encode(), nil, &rec); err != nil {
		return nil, err
	}
	return &rec, nil
}

// UpdateStatus implements [Store].
func (c *HTTPClient) UpdateStatus(ctx context.Context, sourceID, workerID string, rank uint32, status SourceStatus, load *float64) error {
	return c.doJSON(ctx, http.MethodPost, "/v1/status", updateStatusRequest{
		SourceID:   sourceID,
		WorkerID:   workerID,
		WorkerRank: rank,
		Status:     status,
		SourceLoad: load,
	}, nil)
}

// RemoveWorker implements [Store].
func (c *HTTPClient) RemoveWorker(ctx context.Context, sourceID, workerID string) error {
	q := url.Values{}
	q.Set("source_id", sourceID)
	q.Set("worker_id", workerID)
	return c.doJSON(ctx, http.MethodDelete, "/v1/worker?"+q.Encode(), nil, nil)
}

// DonorLease implements [Store].
func (c *HTTPClient) DonorLease(ctx context.Context, sourceID, ownerToken string, action LeaseAction, ttl time.Duration) (bool, error) {
	var resp donorLeaseResponse
	err := c.doJSON(ctx, http.MethodPost, "/v1/donor-lease", donorLeaseRequest{
		SourceID:   sourceID,
		OwnerToken: ownerToken,
		Action:     action,
		TTLSeconds: int64(ttl / time.Second),
	}, &resp)
	return resp.Granted, err
}
