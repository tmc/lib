package weightdist

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
)

// DefaultWorkerPort is the default base port used by [ResolveK8sServiceEndpoint]
// when a Kubernetes Service pattern does not include an explicit port.
const DefaultWorkerPort = 6555

// TensorReadLease represents an active server-owned lease protecting published
// tensor storage while a peer reads it.
type TensorReadLease struct {
	LeaseID   string    `json:"lease_id"`
	ExpiresAt time.Time `json:"expires_at"`
}

// WorkerManifest is the self-describing response served by [WorkerManifestHandler].
type WorkerManifest struct {
	SourceID         string             `json:"mx_source_id"`
	WorkerID         string             `json:"worker_id"`
	WorkerRank       uint32             `json:"worker_rank"`
	MetadataEndpoint string             `json:"metadata_endpoint,omitempty"`
	AgentName        string             `json:"agent_name,omitempty"`
	Accelerator      string             `json:"accelerator,omitempty"`
	Tensors          []TensorDescriptor `json:"tensors"`
}

// WorkerManifestHandler serves a single worker's tensor manifest and manages
// bounded [TensorReadLease] lifecycles with graceful draining.
type WorkerManifestHandler struct {
	manifest WorkerManifest
	leaseTTL time.Duration
	clock    func() time.Time

	mu        sync.Mutex
	accepting bool
	leases    map[string]time.Time
	changed   chan struct{}
	mux       *http.ServeMux
}

// NewWorkerManifestHandler constructs a [WorkerManifestHandler]. If leaseTTL <= 0,
// a 60s default is used. If clock is nil, time.Now is used.
func NewWorkerManifestHandler(manifest WorkerManifest, leaseTTL time.Duration, clock func() time.Time) *WorkerManifestHandler {
	if leaseTTL <= 0 {
		leaseTTL = 60 * time.Second
	}
	if clock == nil {
		clock = time.Now
	}
	cp := manifest
	if len(manifest.Tensors) > 0 {
		cp.Tensors = make([]TensorDescriptor, len(manifest.Tensors))
		copy(cp.Tensors, manifest.Tensors)
	}
	h := &WorkerManifestHandler{
		manifest:  cp,
		leaseTTL:  leaseTTL,
		clock:     clock,
		accepting: true,
		leases:    make(map[string]time.Time),
		changed:   make(chan struct{}),
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/manifest", h.handleManifest)
	mux.HandleFunc("/v1/leases/prepare", h.handlePrepare)
	mux.HandleFunc("/v1/leases/release", h.handleRelease)
	h.mux = mux
	return h
}

// ServeHTTP implements http.Handler.
func (h *WorkerManifestHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h.mux.ServeHTTP(w, r)
}

func (h *WorkerManifestHandler) notifyLocked() {
	close(h.changed)
	h.changed = make(chan struct{})
}

func (h *WorkerManifestHandler) dropExpiredLocked(now time.Time) {
	dropped := false
	for id, exp := range h.leases {
		if !now.Before(exp) {
			delete(h.leases, id)
			dropped = true
		}
	}
	if dropped {
		h.notifyLocked()
	}
}

// maxActiveLeases caps the number of simultaneously held read leases.
const maxActiveLeases = 4096

func newLeaseID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

// PrepareRead acquires a bounded [TensorReadLease]. If timeout <= 0, the
// handler's default leaseTTL is used. Returns [ErrDraining] while draining.
func (h *WorkerManifestHandler) PrepareRead(timeout time.Duration) (TensorReadLease, error) {
	if timeout <= 0 {
		timeout = h.leaseTTL
	}
	now := h.clock()
	h.mu.Lock()
	defer h.mu.Unlock()

	h.dropExpiredLocked(now)
	if !h.accepting {
		return TensorReadLease{}, ErrDraining
	}
	if len(h.leases) >= maxActiveLeases {
		return TensorReadLease{}, fmt.Errorf("too many active leases: %w", ErrDraining)
	}
	id := newLeaseID()
	exp := now.Add(timeout)
	h.leases[id] = exp
	return TensorReadLease{LeaseID: id, ExpiresAt: exp}, nil
}

// ReleaseRead releases an active lease by ID. Returns [ErrNotFound] if unknown
// or already expired.
func (h *WorkerManifestHandler) ReleaseRead(leaseID string) error {
	now := h.clock()
	h.mu.Lock()
	defer h.mu.Unlock()

	h.dropExpiredLocked(now)
	if _, ok := h.leases[leaseID]; !ok {
		return fmt.Errorf("tensor read lease %q: %w", leaseID, ErrNotFound)
	}
	delete(h.leases, leaseID)
	h.notifyLocked()
	return nil
}

// ActiveLeases returns the count of non-expired tensor read leases.
func (h *WorkerManifestHandler) ActiveLeases() int {
	now := h.clock()
	h.mu.Lock()
	defer h.mu.Unlock()
	h.dropExpiredLocked(now)
	return len(h.leases)
}

// Drain stops accepting new reads and waits until all active leases are
// released or expire, or ctx is canceled. If ctx expires before leases drain,
// accepting is restored to true and ctx.Err() is returned.
func (h *WorkerManifestHandler) Drain(ctx context.Context) error {
	h.mu.Lock()
	h.accepting = false
	for {
		now := h.clock()
		h.dropExpiredLocked(now)
		if len(h.leases) == 0 {
			h.mu.Unlock()
			return nil
		}
		var earliest time.Time
		for _, exp := range h.leases {
			if earliest.IsZero() || exp.Before(earliest) {
				earliest = exp
			}
		}
		waitCh := h.changed
		waitDur := earliest.Sub(now)
		h.mu.Unlock()

		if waitDur <= 0 {
			h.mu.Lock()
			continue
		}
		timer := time.NewTimer(waitDur)
		select {
		case <-ctx.Done():
			timer.Stop()
			h.mu.Lock()
			h.accepting = true
			h.notifyLocked()
			h.mu.Unlock()
			return ctx.Err()
		case <-waitCh:
			timer.Stop()
		case <-timer.C:
		}
		h.mu.Lock()
	}
}

func (h *WorkerManifestHandler) handleManifest(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
		return
	}
	h.mu.Lock()
	accepting := h.accepting
	h.mu.Unlock()
	if !accepting {
		writeStoreError(w, ErrDraining)
		return
	}

	q := r.URL.Query()
	reqSource := q.Get("source_id")
	if reqSource != "" && reqSource != h.manifest.SourceID {
		writeJSON(w, http.StatusNotFound, errorResponse{Error: fmt.Sprintf("source_id mismatch: want %s, got %s", h.manifest.SourceID, reqSource)})
		return
	}
	reqWorker := q.Get("worker_id")
	if reqWorker != "" && h.manifest.WorkerID != "" && reqWorker != h.manifest.WorkerID {
		writeJSON(w, http.StatusNotFound, errorResponse{Error: fmt.Sprintf("worker_id mismatch: want %s, got %s", h.manifest.WorkerID, reqWorker)})
		return
	}
	writeJSON(w, http.StatusOK, h.manifest)
}

type prepareLeaseRequest struct {
	TimeoutSeconds int64 `json:"timeout_seconds"`
}

type releaseLeaseRequest struct {
	LeaseID string `json:"lease_id"`
}

func (h *WorkerManifestHandler) handlePrepare(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
		return
	}
	var req prepareLeaseRequest
	if err := json.NewDecoder(limitBody(w, r)).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
		writeJSON(w, http.StatusBadRequest, errorResponse{Error: err.Error()})
		return
	}
	if req.TimeoutSeconds < 0 {
		writeStoreError(w, fmt.Errorf("timeout_seconds must not be negative: %w", ErrInvalidArgument))
		return
	}
	lease, err := h.PrepareRead(clampSeconds(req.TimeoutSeconds))
	if err != nil {
		writeStoreError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, lease)
}

func (h *WorkerManifestHandler) handleRelease(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, errorResponse{Error: "method not allowed"})
		return
	}
	var req releaseLeaseRequest
	if err := json.NewDecoder(limitBody(w, r)).Decode(&req); err != nil {
		writeJSON(w, http.StatusBadRequest, errorResponse{Error: err.Error()})
		return
	}
	if err := h.ReleaseRead(req.LeaseID); err != nil {
		writeStoreError(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// ResolveK8sServiceEndpoint substitutes "{rank}" into pattern. If the resolved
// string contains ":", it is returned verbatim; otherwise ":{basePort+rank}"
// is appended (defaulting basePort to [DefaultWorkerPort] when <= 0).
func ResolveK8sServiceEndpoint(pattern string, rank uint32, basePort int) (string, error) {
	p := strings.TrimSpace(pattern)
	if p == "" {
		return "", fmt.Errorf("k8s service pattern is required: %w", ErrInvalidArgument)
	}
	if basePort <= 0 {
		basePort = DefaultWorkerPort
	}
	resolved := strings.ReplaceAll(p, "{rank}", strconv.FormatUint(uint64(rank), 10))
	if strings.Contains(resolved, ":") {
		return resolved, nil
	}
	return fmt.Sprintf("%s:%d", resolved, basePort+int(rank)), nil
}
