package disagg

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

const (
	defaultDecodeMaxActive = 16
	defaultReservationTTL  = 30 * time.Second
	maxControlBodyBytes    = 4 << 20
	pathPrefill            = "/v1/disagg/prefill"
	pathDecode             = "/v1/disagg/decode"
	pathReserve            = "/v1/disagg/reserve"
	pathRelease            = "/v1/disagg/release"
	pathStatus             = "/v1/disagg/status"
	pathDrain              = "/v1/disagg/drain"
)

// Role distinguishes compute-heavy prefill workers from memory-bound decode
// workers.
type Role string

const (
	RolePrefill Role = "prefill"
	RoleDecode  Role = "decode"
)

// Request describes a single generation request routed through disaggregated
// prefill and decode workers.
type Request struct {
	ID           string  `json:"id"`
	PromptTokens []int32 `json:"prompt_tokens"`
	MaxTokens    int     `json:"max_tokens"`
}

// PrefillEngine evaluates a prompt to produce its KV cache bundle and first
// output token.
type PrefillEngine interface {
	Prefill(ctx context.Context, req Request) (KVBundle, error)
}

// DecodeEngine generates up to maxTokens continuation tokens from a received
// [KVBundle], invoking emit once per token.
type DecodeEngine interface {
	Decode(ctx context.Context, bundle KVBundle, maxTokens int, emit func(tok int32) error) error
}

// PrefillResult reports transfer and timing metadata returned by a
// [PrefillWorker] after handing off KV bytes directly to the target
// [DecodeWorker].
type PrefillResult struct {
	RequestID        string        `json:"request_id"`
	FirstToken       int32         `json:"first_token"`
	TransferBytes    int64         `json:"transfer_bytes"`
	Checksum         uint32        `json:"checksum"`
	PrefillDuration  time.Duration `json:"prefill_duration_ns"`
	TransferDuration time.Duration `json:"transfer_duration_ns"`
}

// DecodeResult reports continuation tokens produced by a [DecodeWorker] in
// non-streaming JSON mode.
type DecodeResult struct {
	RequestID      string        `json:"request_id"`
	Tokens         []int32       `json:"tokens"`
	Checksum       uint32        `json:"checksum"`
	DecodeDuration time.Duration `json:"decode_duration_ns"`
}

// WorkerStatus summarizes a worker's live capacity and accounting state.
type WorkerStatus struct {
	ID                  string `json:"id"`
	Role                Role   `json:"role"`
	KVAddr              string `json:"kv_addr,omitempty"`
	Active              int    `json:"active"`
	MaxActive           int    `json:"max_active"`
	Draining            bool   `json:"draining"`
	TotalRequests       int64  `json:"total_requests"`
	TotalTransferBytes  int64  `json:"total_transfer_bytes"`
	ExpiredReservations int64  `json:"expired_reservations,omitempty"`
}

type prefillRPCRequest struct {
	Request      Request `json:"request"`
	DecodeKVAddr string  `json:"decode_kv_addr"`
}

type reserveRPCRequest struct {
	RequestID string `json:"request_id"`
}

type decodeRPCRequest struct {
	RequestID string `json:"request_id"`
	MaxTokens int    `json:"max_tokens"`
	Stream    bool   `json:"stream"`
}

type sseTokenEvent struct {
	Token int32 `json:"token"`
}

type rpcError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// PrefillWorkerConfig configures a [PrefillWorker].
type PrefillWorkerConfig struct {
	ID          string
	Engine      PrefillEngine
	Transport   KVTransport // optional; if nil, creates a dial-only LoopbackTransport
	MaxInFlight int         // optional concurrency bound; 0 means unbounded
}

// PrefillWorker serves /v1/disagg/prefill requests, runs [PrefillEngine], and
// streams the resulting [KVBundle] directly to the assigned decode worker's KV
// transport address.
type PrefillWorker struct {
	id            string
	engine        PrefillEngine
	transport     KVTransport
	ownsTransport bool
	maxInFlight   int
	sem           chan struct{}

	mu                 sync.Mutex
	active             int
	draining           bool
	totalRequests      int64
	totalTransferBytes int64
}

// NewPrefillWorker constructs a [PrefillWorker].
func NewPrefillWorker(cfg PrefillWorkerConfig) (*PrefillWorker, error) {
	if cfg.ID == "" {
		return nil, errors.New("disagg: prefill worker ID must be non-empty")
	}
	if cfg.Engine == nil {
		return nil, errors.New("disagg: prefill worker requires PrefillEngine")
	}
	if cfg.MaxInFlight < 0 {
		return nil, fmt.Errorf("disagg: MaxInFlight %d must be >= 0", cfg.MaxInFlight)
	}
	tr := cfg.Transport
	owns := false
	if tr == nil {
		var err error
		tr, err = NewLoopbackTransport(LoopbackTransportConfig{DialOnly: true})
		if err != nil {
			return nil, err
		}
		owns = true
	}
	w := &PrefillWorker{
		id:            cfg.ID,
		engine:        cfg.Engine,
		transport:     tr,
		ownsTransport: owns,
		maxInFlight:   cfg.MaxInFlight,
	}
	if cfg.MaxInFlight > 0 {
		w.sem = make(chan struct{}, cfg.MaxInFlight)
	}
	return w, nil
}

// Drain stops new prefill admissions while allowing in-flight requests to finish.
func (w *PrefillWorker) Drain() {
	w.mu.Lock()
	w.draining = true
	w.mu.Unlock()
}

// Status returns a snapshot of the prefill worker's load and counters.
func (w *PrefillWorker) Status() WorkerStatus {
	w.mu.Lock()
	defer w.mu.Unlock()
	return WorkerStatus{
		ID:                 w.id,
		Role:               RolePrefill,
		Active:             w.active,
		MaxActive:          w.maxInFlight,
		Draining:           w.draining,
		TotalRequests:      w.totalRequests,
		TotalTransferBytes: w.totalTransferBytes,
	}
}

// Close releases resources owned by the prefill worker.
func (w *PrefillWorker) Close() error {
	if w.ownsTransport && w.transport != nil {
		return w.transport.Close()
	}
	return nil
}

// Handler returns the HTTP control-plane handler for the prefill worker.
func (w *PrefillWorker) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc(pathPrefill, w.handlePrefill)
	mux.HandleFunc(pathStatus, w.handleStatus)
	mux.HandleFunc(pathDrain, w.handleDrain)
	// Reject decode-role endpoints explicitly so routing mutants fail loudly.
	mux.HandleFunc(pathReserve, w.handleWrongRole)
	mux.HandleFunc(pathRelease, w.handleWrongRole)
	mux.HandleFunc(pathDecode, w.handleWrongRole)
	return mux
}

func (w *PrefillWorker) handleWrongRole(rw http.ResponseWriter, _ *http.Request) {
	writeRPCError(rw, http.StatusConflict, fmt.Errorf("%w: prefill worker %q cannot handle decode endpoint", ErrRoleMismatch, w.id))
}

func (w *PrefillWorker) handleStatus(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	writeJSON(rw, http.StatusOK, w.Status())
}

func (w *PrefillWorker) handleDrain(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Drain()
	writeJSON(rw, http.StatusOK, w.Status())
}

func (w *PrefillWorker) handlePrefill(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var rpc prefillRPCRequest
	if err := decodeJSONBody(r.Body, &rpc); err != nil {
		writeRPCError(rw, http.StatusBadRequest, fmt.Errorf("disagg: decode prefill request: %w", err))
		return
	}
	if rpc.Request.ID == "" || len(rpc.Request.PromptTokens) == 0 || rpc.DecodeKVAddr == "" {
		writeRPCError(rw, http.StatusBadRequest, errors.New("disagg: prefill request requires id, prompt_tokens, and decode_kv_addr"))
		return
	}

	w.mu.Lock()
	if w.draining {
		w.mu.Unlock()
		writeRPCError(rw, http.StatusServiceUnavailable, fmt.Errorf("%w: prefill worker %q", ErrWorkerDraining, w.id))
		return
	}
	w.active++
	w.mu.Unlock()
	defer func() {
		w.mu.Lock()
		w.active--
		w.mu.Unlock()
	}()

	if w.sem != nil {
		select {
		case w.sem <- struct{}{}:
			defer func() { <-w.sem }()
		case <-r.Context().Done():
			writeRPCError(rw, http.StatusServiceUnavailable, r.Context().Err())
			return
		}
	}

	t0 := time.Now()
	bundle, err := w.engine.Prefill(r.Context(), rpc.Request)
	prefillDur := time.Since(t0)
	if err != nil {
		writeRPCError(rw, httpStatusForError(err), fmt.Errorf("disagg: prefill engine: %w", err))
		return
	}
	if bundle.RequestID == "" {
		bundle.RequestID = rpc.Request.ID
	} else if bundle.RequestID != rpc.Request.ID {
		writeRPCError(rw, http.StatusInternalServerError, fmt.Errorf("disagg: prefill bundle request id %q != %q", bundle.RequestID, rpc.Request.ID))
		return
	}
	if bundle.Checksum == 0 {
		bundle.Checksum = ChecksumKV(bundle.Data)
	}

	t1 := time.Now()
	if err := w.transport.Send(r.Context(), rpc.DecodeKVAddr, bundle); err != nil {
		writeRPCError(rw, httpStatusForError(err), err)
		return
	}
	transferDur := time.Since(t1)

	w.mu.Lock()
	w.totalRequests++
	w.totalTransferBytes += int64(len(bundle.Data))
	w.mu.Unlock()

	writeJSON(rw, http.StatusOK, PrefillResult{
		RequestID:        bundle.RequestID,
		FirstToken:       bundle.FirstToken,
		TransferBytes:    int64(len(bundle.Data)),
		Checksum:         bundle.Checksum,
		PrefillDuration:  prefillDur,
		TransferDuration: transferDur,
	})
}

// DecodeWorkerConfig configures a [DecodeWorker].
type DecodeWorkerConfig struct {
	ID             string
	Engine         DecodeEngine
	Transport      KVTransport   // optional; if nil, creates a loopback TCP listener on 127.0.0.1:0
	MaxActive      int           // bounded active decode slots; 0 uses 16
	ReservationTTL time.Duration // automatic release timeout for unused reservations; 0 uses 30s
}

type decodeSlot struct {
	reqID     string
	ready     chan struct{}
	bundle    KVBundle
	hasBundle bool
	decoding  bool
	released  bool
	timer     *time.Timer
}

// DecodeWorker reserves bounded decode slots before prefill runs, receives
// framed [KVBundle] payloads over [KVTransport], verifies geometry and CRC32C,
// and streams continuation tokens over HTTP JSON or SSE.
type DecodeWorker struct {
	id             string
	engine         DecodeEngine
	transport      KVTransport
	ownsTransport  bool
	maxActive      int
	reservationTTL time.Duration

	mu                  sync.Mutex
	slots               map[string]*decodeSlot
	draining            bool
	totalRequests       int64
	totalTransferBytes  int64
	expiredReservations int64

	serveOnce sync.Once
	serveDone chan struct{}
	serveErr  error
	closeOnce sync.Once
}

// NewDecodeWorker constructs a [DecodeWorker]. Its [DecodeWorker.KVAddr] is
// available immediately. Call [DecodeWorker.Start] (or [DecodeWorker.ServeKV])
// to accept incoming KV transfers.
func NewDecodeWorker(cfg DecodeWorkerConfig) (*DecodeWorker, error) {
	if cfg.ID == "" {
		return nil, errors.New("disagg: decode worker ID must be non-empty")
	}
	if cfg.Engine == nil {
		return nil, errors.New("disagg: decode worker requires DecodeEngine")
	}
	maxActive := cfg.MaxActive
	if maxActive == 0 {
		maxActive = defaultDecodeMaxActive
	}
	if maxActive < 0 {
		return nil, fmt.Errorf("disagg: MaxActive %d must be >= 0", maxActive)
	}
	ttl := cfg.ReservationTTL
	if ttl == 0 {
		ttl = defaultReservationTTL
	}
	if ttl < 0 {
		return nil, fmt.Errorf("disagg: ReservationTTL %v must be >= 0", ttl)
	}
	tr := cfg.Transport
	owns := false
	if tr == nil {
		var err error
		tr, err = NewLoopbackTransport(LoopbackTransportConfig{MaxInFlight: maxActive})
		if err != nil {
			return nil, err
		}
		owns = true
	}
	return &DecodeWorker{
		id:             cfg.ID,
		engine:         cfg.Engine,
		transport:      tr,
		ownsTransport:  owns,
		maxActive:      maxActive,
		reservationTTL: ttl,
		slots:          make(map[string]*decodeSlot),
	}, nil
}

// KVAddr returns the KV transport address prefill workers dial to hand off KV
// bundles to this decode worker.
func (w *DecodeWorker) KVAddr() string {
	return w.transport.Addr()
}

// Start launches the KV transport listener loop in the background. Calling
// [DecodeWorker.Close] stops the loop and waits for it to exit.
func (w *DecodeWorker) Start(ctx context.Context) {
	w.serveOnce.Do(func() {
		done := make(chan struct{})
		w.mu.Lock()
		w.serveDone = done
		w.mu.Unlock()
		go func() {
			defer close(done)
			err := w.ServeKV(ctx)
			w.mu.Lock()
			w.serveErr = err
			w.mu.Unlock()
		}()
	})
}

// ServeKV runs the blocking KV transport receive loop until ctx is canceled or
// [DecodeWorker.Close] is called.
func (w *DecodeWorker) ServeKV(ctx context.Context) error {
	return w.transport.Serve(ctx, w.receiveBundle)
}

// Close closes the KV transport, cancels any pending reservation timers, and
// waits for the background transport loop (if started via [Start]) to exit.
func (w *DecodeWorker) Close() error {
	var err error
	w.closeOnce.Do(func() {
		err = w.transport.Close()
		w.mu.Lock()
		for id, slot := range w.slots {
			if slot.timer != nil {
				slot.timer.Stop()
			}
			if !slot.released && !slot.hasBundle {
				slot.released = true
				close(slot.ready)
			} else {
				slot.released = true
			}
			delete(w.slots, id)
		}
		done := w.serveDone
		w.mu.Unlock()
		if done != nil {
			<-done
		}
	})
	return err
}

// Drain stops new decode reservations while letting active decode streams finish.
func (w *DecodeWorker) Drain() {
	w.mu.Lock()
	w.draining = true
	w.mu.Unlock()
}

// Reserve allocates one bounded active decode slot for reqID before prefill
// starts. It returns [ErrWorkerDraining] if draining or [ErrDecodeCapacity]
// when all MaxActive slots are occupied.
func (w *DecodeWorker) Reserve(reqID string) error {
	if reqID == "" {
		return errors.New("disagg: empty request id")
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.draining {
		return fmt.Errorf("%w: decode worker %q", ErrWorkerDraining, w.id)
	}
	if _, exists := w.slots[reqID]; exists {
		return fmt.Errorf("%w: %s", ErrReservationExists, reqID)
	}
	if len(w.slots) >= w.maxActive {
		return fmt.Errorf("%w: decode worker %q (%d/%d active)", ErrDecodeCapacity, w.id, len(w.slots), w.maxActive)
	}
	slot := &decodeSlot{
		reqID: reqID,
		ready: make(chan struct{}),
	}
	slot.timer = time.AfterFunc(w.reservationTTL, func() {
		w.expireReservation(reqID, slot)
	})
	w.slots[reqID] = slot
	return nil
}

// Release frees the reserved decode slot for reqID, if present.
func (w *DecodeWorker) Release(reqID string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	slot, ok := w.slots[reqID]
	if !ok {
		return
	}
	delete(w.slots, reqID)
	if slot.timer != nil {
		slot.timer.Stop()
	}
	if !slot.released && !slot.hasBundle {
		slot.released = true
		close(slot.ready)
	} else {
		slot.released = true
	}
}

func (w *DecodeWorker) expireReservation(reqID string, target *decodeSlot) {
	w.mu.Lock()
	defer w.mu.Unlock()
	slot, ok := w.slots[reqID]
	if !ok || slot != target || slot.decoding {
		return
	}
	delete(w.slots, reqID)
	w.expiredReservations++
	if !slot.released && !slot.hasBundle {
		slot.released = true
		close(slot.ready)
	} else {
		slot.released = true
	}
}

func (w *DecodeWorker) receiveBundle(_ context.Context, bundle KVBundle) error {
	expected, err := bundle.Geometry.ExpectedBytes()
	if err != nil {
		return err
	}
	if int64(len(bundle.Data)) != expected {
		return fmt.Errorf("%w: got %d bytes, want %d", ErrGeometryMismatch, len(bundle.Data), expected)
	}
	if got := ChecksumKV(bundle.Data); got != bundle.Checksum {
		return fmt.Errorf("%w: got %#08x, want %#08x", ErrCorruptKV, got, bundle.Checksum)
	}

	w.mu.Lock()
	defer w.mu.Unlock()
	slot, ok := w.slots[bundle.RequestID]
	if !ok || slot.released {
		return fmt.Errorf("%w: %s", ErrReservationNotFound, bundle.RequestID)
	}
	if slot.hasBundle {
		return fmt.Errorf("disagg: duplicate kv bundle for request %s", bundle.RequestID)
	}
	slot.bundle = bundle
	slot.hasBundle = true
	w.totalTransferBytes += int64(len(bundle.Data))
	close(slot.ready)
	return nil
}

// Status returns a snapshot of the decode worker's active slots and counters.
func (w *DecodeWorker) Status() WorkerStatus {
	w.mu.Lock()
	defer w.mu.Unlock()
	return WorkerStatus{
		ID:                  w.id,
		Role:                RoleDecode,
		KVAddr:              w.KVAddr(),
		Active:              len(w.slots),
		MaxActive:           w.maxActive,
		Draining:            w.draining,
		TotalRequests:       w.totalRequests,
		TotalTransferBytes:  w.totalTransferBytes,
		ExpiredReservations: w.expiredReservations,
	}
}

// Handler returns the HTTP control-plane handler for the decode worker.
func (w *DecodeWorker) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc(pathReserve, w.handleReserve)
	mux.HandleFunc(pathRelease, w.handleRelease)
	mux.HandleFunc(pathDecode, w.handleDecode)
	mux.HandleFunc(pathStatus, w.handleStatus)
	mux.HandleFunc(pathDrain, w.handleDrain)
	// Reject prefill-role endpoints explicitly so routing mutants fail loudly.
	mux.HandleFunc(pathPrefill, w.handleWrongRole)
	return mux
}

func (w *DecodeWorker) handleWrongRole(rw http.ResponseWriter, _ *http.Request) {
	writeRPCError(rw, http.StatusConflict, fmt.Errorf("%w: decode worker %q cannot handle prefill endpoint", ErrRoleMismatch, w.id))
}

func (w *DecodeWorker) handleStatus(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	writeJSON(rw, http.StatusOK, w.Status())
}

func (w *DecodeWorker) handleDrain(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Drain()
	writeJSON(rw, http.StatusOK, w.Status())
}

func (w *DecodeWorker) handleReserve(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req reserveRPCRequest
	if err := decodeJSONBody(r.Body, &req); err != nil {
		writeRPCError(rw, http.StatusBadRequest, fmt.Errorf("disagg: decode reserve request: %w", err))
		return
	}
	if err := w.Reserve(req.RequestID); err != nil {
		writeRPCError(rw, httpStatusForError(err), err)
		return
	}
	writeJSON(rw, http.StatusOK, map[string]string{"request_id": req.RequestID, "kv_addr": w.KVAddr()})
}

func (w *DecodeWorker) handleRelease(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req reserveRPCRequest
	if err := decodeJSONBody(r.Body, &req); err != nil {
		writeRPCError(rw, http.StatusBadRequest, fmt.Errorf("disagg: decode release request: %w", err))
		return
	}
	w.Release(req.RequestID)
	writeJSON(rw, http.StatusOK, map[string]string{"released": req.RequestID})
}

func (w *DecodeWorker) handleDecode(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req decodeRPCRequest
	if err := decodeJSONBody(r.Body, &req); err != nil {
		writeRPCError(rw, http.StatusBadRequest, fmt.Errorf("disagg: decode request: %w", err))
		return
	}
	if req.RequestID == "" || req.MaxTokens < 0 {
		writeRPCError(rw, http.StatusBadRequest, errors.New("disagg: decode request requires request_id and max_tokens >= 0"))
		return
	}

	w.mu.Lock()
	slot, ok := w.slots[req.RequestID]
	if !ok || slot.released {
		w.mu.Unlock()
		writeRPCError(rw, http.StatusNotFound, fmt.Errorf("%w: %s", ErrReservationNotFound, req.RequestID))
		return
	}
	if slot.decoding {
		w.mu.Unlock()
		writeRPCError(rw, http.StatusConflict, fmt.Errorf("disagg: decode already running for %s", req.RequestID))
		return
	}
	slot.decoding = true
	if slot.timer != nil {
		slot.timer.Stop()
	}
	readyCh := slot.ready
	w.mu.Unlock()

	defer w.Release(req.RequestID)

	select {
	case <-readyCh:
	case <-r.Context().Done():
		writeRPCError(rw, http.StatusRequestTimeout, r.Context().Err())
		return
	}

	w.mu.Lock()
	hasBundle := slot.hasBundle && !slot.released
	bundle := slot.bundle
	w.mu.Unlock()
	if !hasBundle {
		writeRPCError(rw, http.StatusConflict, fmt.Errorf("%w: kv bundle not delivered for %s", ErrReservationNotFound, req.RequestID))
		return
	}

	streamSSE := req.Stream || strings.Contains(r.Header.Get("Accept"), "text/event-stream")
	t0 := time.Now()
	if streamSSE {
		flusher, _ := rw.(http.Flusher)
		rw.Header().Set("Content-Type", "text/event-stream")
		rw.Header().Set("Cache-Control", "no-cache")
		rw.WriteHeader(http.StatusOK)
		if flusher != nil {
			flusher.Flush()
		}
		err := w.engine.Decode(r.Context(), bundle, req.MaxTokens, func(tok int32) error {
			b, err := json.Marshal(sseTokenEvent{Token: tok})
			if err != nil {
				return err
			}
			if _, err := fmt.Fprintf(rw, "data: %s\n\n", b); err != nil {
				return err
			}
			if flusher != nil {
				flusher.Flush()
			}
			return nil
		})
		if err != nil {
			b, _ := json.Marshal(rpcError{Code: rpcErrorCode(err), Message: err.Error()})
			_, _ = fmt.Fprintf(rw, "event: error\ndata: %s\n\n", b)
			if flusher != nil {
				flusher.Flush()
			}
			return
		}
		_, _ = io.WriteString(rw, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		w.mu.Lock()
		w.totalRequests++
		w.mu.Unlock()
		return
	}

	tokens := make([]int32, 0, req.MaxTokens)
	err := w.engine.Decode(r.Context(), bundle, req.MaxTokens, func(tok int32) error {
		tokens = append(tokens, tok)
		return nil
	})
	decodeDur := time.Since(t0)
	if err != nil {
		writeRPCError(rw, httpStatusForError(err), fmt.Errorf("disagg: decode engine: %w", err))
		return
	}

	w.mu.Lock()
	w.totalRequests++
	w.mu.Unlock()

	writeJSON(rw, http.StatusOK, DecodeResult{
		RequestID:      req.RequestID,
		Tokens:         tokens,
		Checksum:       bundle.Checksum,
		DecodeDuration: decodeDur,
	})
}

func decodeJSONBody(r io.Reader, dst any) error {
	lr := io.LimitReader(r, maxControlBodyBytes+1)
	data, err := io.ReadAll(lr)
	if err != nil {
		return err
	}
	if int64(len(data)) > maxControlBodyBytes {
		return ErrFrameTooLarge
	}
	dec := json.NewDecoder(strings.NewReader(string(data)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	return nil
}

func writeJSON(rw http.ResponseWriter, status int, v any) {
	rw.Header().Set("Content-Type", "application/json")
	rw.WriteHeader(status)
	_ = json.NewEncoder(rw).Encode(v)
}

func rpcErrorCode(err error) string {
	switch {
	case errors.Is(err, ErrCorruptKV):
		return "corrupt_kv"
	case errors.Is(err, ErrFrameTooLarge):
		return "frame_too_large"
	case errors.Is(err, ErrGeometryMismatch), errors.Is(err, ErrInvalidGeometry):
		return "geometry_mismatch"
	case errors.Is(err, ErrInvalidFrame):
		return "invalid_frame"
	case errors.Is(err, ErrUnsupportedVersion):
		return "unsupported_version"
	case errors.Is(err, ErrDecodeCapacity):
		return "decode_capacity"
	case errors.Is(err, ErrWorkerDraining):
		return "worker_draining"
	case errors.Is(err, ErrReservationNotFound):
		return "reservation_not_found"
	case errors.Is(err, ErrReservationExists):
		return "reservation_exists"
	case errors.Is(err, ErrRoleMismatch):
		return "role_mismatch"
	default:
		return "error"
	}
}

func httpStatusForError(err error) int {
	switch {
	case errors.Is(err, ErrDecodeCapacity), errors.Is(err, ErrWorkerDraining):
		return http.StatusServiceUnavailable
	case errors.Is(err, ErrCorruptKV), errors.Is(err, ErrGeometryMismatch), errors.Is(err, ErrInvalidGeometry):
		return http.StatusUnprocessableEntity
	case errors.Is(err, ErrFrameTooLarge):
		return http.StatusRequestEntityTooLarge
	case errors.Is(err, ErrReservationNotFound):
		return http.StatusNotFound
	case errors.Is(err, ErrReservationExists), errors.Is(err, ErrRoleMismatch):
		return http.StatusConflict
	case errors.Is(err, context.DeadlineExceeded):
		return http.StatusGatewayTimeout
	default:
		return http.StatusBadGateway
	}
}

func writeRPCError(rw http.ResponseWriter, status int, err error) {
	writeJSON(rw, status, rpcError{
		Code:    rpcErrorCode(err),
		Message: err.Error(),
	})
}

func errorFromRPC(status int, body []byte) error {
	var re rpcError
	if err := json.Unmarshal(body, &re); err == nil && re.Code != "" {
		switch re.Code {
		case "corrupt_kv":
			return fmt.Errorf("%w: %s", ErrCorruptKV, re.Message)
		case "frame_too_large":
			return fmt.Errorf("%w: %s", ErrFrameTooLarge, re.Message)
		case "geometry_mismatch":
			return fmt.Errorf("%w: %s", ErrGeometryMismatch, re.Message)
		case "invalid_frame":
			return fmt.Errorf("%w: %s", ErrInvalidFrame, re.Message)
		case "unsupported_version":
			return fmt.Errorf("%w: %s", ErrUnsupportedVersion, re.Message)
		case "decode_capacity":
			return fmt.Errorf("%w: %s", ErrDecodeCapacity, re.Message)
		case "worker_draining":
			return fmt.Errorf("%w: %s", ErrWorkerDraining, re.Message)
		case "reservation_not_found":
			return fmt.Errorf("%w: %s", ErrReservationNotFound, re.Message)
		case "reservation_exists":
			return fmt.Errorf("%w: %s", ErrReservationExists, re.Message)
		case "role_mismatch":
			return fmt.Errorf("%w: %s", ErrRoleMismatch, re.Message)
		default:
			return fmt.Errorf("disagg: rpc status %d: %s", status, re.Message)
		}
	}
	return fmt.Errorf("disagg: rpc status %d: %s", status, strings.TrimSpace(string(body)))
}
