package disagg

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
	"sync"
	"sync/atomic"
	"time"
)

const (
	defaultPrefixHistory  = 64
	defaultCleanupTimeout = 2 * time.Second
)

// WorkerInfo describes a registered prefill or decode worker.
type WorkerInfo struct {
	ID          string `json:"id"`
	ControlAddr string `json:"control_addr"`
	KVAddr      string `json:"kv_addr,omitempty"`
	Role        Role   `json:"role"`
	MaxActive   int    `json:"max_active"`
	Draining    bool   `json:"draining"`
}

// Stats summarizes [Router] admissions, transfers, backpressure rejections,
// failed handoffs, and live active slot counts.
type Stats struct {
	PrefillRequests int64
	DecodeRequests  int64
	HandoffBytes    int64
	Rejections      int64
	FailedHandoffs  int64
	ActivePrefill   int64
	ActiveDecode    int64
}

// GenerateResult holds the completed token stream and disaggregated handoff
// metadata for one request.
type GenerateResult struct {
	RequestID        string
	PrefillWorkerID  string
	DecodeWorkerID   string
	FirstToken       int32
	Tokens           []int32
	TransferBytes    int64
	Checksum         uint32
	PrefillDuration  time.Duration
	TransferDuration time.Duration
	DecodeDuration   time.Duration
}

// RouterConfig configures a [Router].
type RouterConfig struct {
	HTTPClient        *http.Client
	PrefixHistorySize int // max recent prompt prefixes retained per prefill worker; 0 uses 64
}

type workerState struct {
	info               WorkerInfo
	baseURL            string
	active             int
	queuedPromptTokens int
	prefixes           [][]int32
	prefixNext         int
}

// Router orchestrates disaggregated prefill and decode workers on a single
// host. It reserves a decode slot before dispatching prefill, keeps KV payload
// bytes off the router data path, separates prefill and decode scheduling, and
// supports graceful worker draining.
type Router struct {
	client        *http.Client
	prefixHistory int

	mu       sync.Mutex
	workers  map[string]*workerState
	notifyCh chan struct{}
	seq      atomic.Uint64

	prefillReqs    atomic.Int64
	decodeReqs     atomic.Int64
	handoffBytes   atomic.Int64
	rejections     atomic.Int64
	failedHandoffs atomic.Int64
}

// NewRouter constructs a [Router].
func NewRouter(cfg RouterConfig) *Router {
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{}
	}
	hist := cfg.PrefixHistorySize
	if hist <= 0 {
		hist = defaultPrefixHistory
	}
	return &Router{
		client:        client,
		prefixHistory: hist,
		workers:       make(map[string]*workerState),
		notifyCh:      make(chan struct{}),
	}
}

// RegisterWorker adds or validates a prefill or decode worker in the router.
func (r *Router) RegisterWorker(info WorkerInfo) error {
	if info.ID == "" {
		return errors.New("disagg: worker ID must be non-empty")
	}
	if info.ControlAddr == "" {
		return fmt.Errorf("disagg: worker %q requires ControlAddr", info.ID)
	}
	switch info.Role {
	case RolePrefill:
		if info.MaxActive < 0 {
			return fmt.Errorf("disagg: prefill worker %q MaxActive %d must be >= 0", info.ID, info.MaxActive)
		}
	case RoleDecode:
		if info.KVAddr == "" {
			return fmt.Errorf("disagg: decode worker %q requires KVAddr", info.ID)
		}
		if info.MaxActive <= 0 {
			return fmt.Errorf("disagg: decode worker %q MaxActive %d must be > 0", info.ID, info.MaxActive)
		}
	default:
		return fmt.Errorf("%w: invalid role %q for worker %q", ErrRoleMismatch, info.Role, info.ID)
	}

	baseURL := normalizeControlURL(info.ControlAddr)

	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.workers[info.ID]; exists {
		return fmt.Errorf("disagg: worker %q already registered", info.ID)
	}
	r.workers[info.ID] = &workerState{
		info:    info,
		baseURL: baseURL,
	}
	return nil
}

// RemoveWorker removes a worker from the router registry.
func (r *Router) RemoveWorker(id string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, ok := r.workers[id]; !ok {
		return fmt.Errorf("disagg: unknown worker %q", id)
	}
	delete(r.workers, id)
	r.broadcastLocked()
	return nil
}

// Workers returns a snapshot of registered workers sorted by ID.
func (r *Router) Workers() []WorkerInfo {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]WorkerInfo, 0, len(r.workers))
	for _, ws := range r.workers {
		out = append(out, ws.info)
	}
	slices.SortFunc(out, func(a, b WorkerInfo) int {
		return strings.Compare(a.ID, b.ID)
	})
	return out
}

// DrainWorker marks worker id as draining so it receives no new admissions
// while its in-flight requests finish, and notifies the worker's control plane.
func (r *Router) DrainWorker(id string) error {
	r.mu.Lock()
	ws, ok := r.workers[id]
	if !ok {
		r.mu.Unlock()
		return fmt.Errorf("disagg: unknown worker %q", id)
	}
	ws.info.Draining = true
	baseURL := ws.baseURL
	r.broadcastLocked()
	r.mu.Unlock()

	ctx, cancel := context.WithTimeout(context.Background(), defaultCleanupTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+pathDrain, nil)
	if err == nil {
		if resp, err := r.client.Do(req); err == nil {
			_, _ = io.Copy(io.Discard, resp.Body)
			_ = resp.Body.Close()
		}
	}
	return nil
}

// WaitDrained blocks until worker id has zero active in-flight requests tracked
// by the router, or until ctx ends.
func (r *Router) WaitDrained(ctx context.Context, id string) error {
	for {
		r.mu.Lock()
		ws, ok := r.workers[id]
		if !ok || ws.active == 0 {
			r.mu.Unlock()
			return nil
		}
		ch := r.notifyCh
		r.mu.Unlock()

		select {
		case <-ch:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

// Stats returns a snapshot of router counters and active slot usage.
func (r *Router) Stats() Stats {
	r.mu.Lock()
	var activeP, activeD int64
	for _, ws := range r.workers {
		switch ws.info.Role {
		case RolePrefill:
			activeP += int64(ws.active)
		case RoleDecode:
			activeD += int64(ws.active)
		}
	}
	r.mu.Unlock()

	return Stats{
		PrefillRequests: r.prefillReqs.Load(),
		DecodeRequests:  r.decodeReqs.Load(),
		HandoffBytes:    r.handoffBytes.Load(),
		Rejections:      r.rejections.Load(),
		FailedHandoffs:  r.failedHandoffs.Load(),
		ActivePrefill:   activeP,
		ActiveDecode:    activeD,
	}
}

// Generate runs a full disaggregated prefill + KV handoff + decode cycle and
// returns the complete generated token sequence (FirstToken followed by
// MaxTokens-1 continuation tokens).
func (r *Router) Generate(ctx context.Context, req Request) (GenerateResult, error) {
	return r.execute(ctx, req, false, nil)
}

// GenerateStream runs a disaggregated prefill + KV handoff + SSE decode stream,
// invoking emit for FirstToken and each subsequent decoded token as it arrives.
func (r *Router) GenerateStream(ctx context.Context, req Request, emit func(tok int32) error) (GenerateResult, error) {
	if emit == nil {
		return GenerateResult{}, errors.New("disagg: GenerateStream requires non-nil emit callback")
	}
	return r.execute(ctx, req, true, emit)
}

func (r *Router) execute(ctx context.Context, req Request, stream bool, emit func(int32) error) (GenerateResult, error) {
	if len(req.PromptTokens) == 0 {
		return GenerateResult{}, errors.New("disagg: prompt_tokens must be non-empty")
	}
	if req.MaxTokens < 1 {
		return GenerateResult{}, fmt.Errorf("disagg: max_tokens %d must be >= 1", req.MaxTokens)
	}
	if req.ID == "" {
		req.ID = fmt.Sprintf("req-%d", r.seq.Add(1))
	}

	// Step 1: Reserve a decode slot BEFORE dispatching prefill so a saturated
	// decode pool applies backpressure without wasting prefill compute or KV
	// transfer bandwidth.
	dw, err := r.reserveDecodeSlot(ctx, req.ID)
	if err != nil {
		r.rejections.Add(1)
		return GenerateResult{}, err
	}
	decodeReleased := false
	releaseDecode := func() {
		if decodeReleased {
			return
		}
		decodeReleased = true
		r.remoteReleaseDecode(dw.baseURL, req.ID)
		r.finishWorker(dw.info.ID, 0)
	}
	defer releaseDecode()

	// Step 2: Select a compute-bound prefill worker by prefix affinity and
	// lowest queued prompt tokens.
	pw, err := r.acquirePrefillWorker(req.PromptTokens)
	if err != nil {
		r.rejections.Add(1)
		return GenerateResult{}, err
	}

	// Step 3: Dispatch prefill; the prefill worker streams KV directly to
	// dw.info.KVAddr without copying KV bytes through the router.
	prefillRes, err := r.callPrefill(ctx, pw.baseURL, prefillRPCRequest{
		Request:      req,
		DecodeKVAddr: dw.info.KVAddr,
	})
	r.finishWorker(pw.info.ID, len(req.PromptTokens))
	if err != nil {
		r.failedHandoffs.Add(1)
		return GenerateResult{}, err
	}

	r.recordPrefix(pw.info.ID, req.PromptTokens)
	r.prefillReqs.Add(1)
	r.handoffBytes.Add(prefillRes.TransferBytes)

	tokens := make([]int32, 0, req.MaxTokens)
	tokens = append(tokens, prefillRes.FirstToken)
	if stream {
		if err := emit(prefillRes.FirstToken); err != nil {
			return GenerateResult{}, err
		}
	}

	// Step 4: Stream or fetch continuation tokens from the reserved decode worker.
	continuationMax := req.MaxTokens - 1
	var decodeDur time.Duration
	if stream {
		t0 := time.Now()
		err = r.callDecodeStream(ctx, dw.baseURL, decodeRPCRequest{
			RequestID: req.ID,
			MaxTokens: continuationMax,
			Stream:    true,
		}, func(tok int32) error {
			tokens = append(tokens, tok)
			return emit(tok)
		})
		decodeDur = time.Since(t0)
		if err != nil {
			return GenerateResult{}, err
		}
	} else {
		decRes, err := r.callDecodeJSON(ctx, dw.baseURL, decodeRPCRequest{
			RequestID: req.ID,
			MaxTokens: continuationMax,
			Stream:    false,
		})
		if err != nil {
			return GenerateResult{}, err
		}
		tokens = append(tokens, decRes.Tokens...)
		decodeDur = decRes.DecodeDuration
	}

	// Decode completed cleanly; the decode worker already released its own slot.
	decodeReleased = true
	r.finishWorker(dw.info.ID, 0)
	r.decodeReqs.Add(1)

	return GenerateResult{
		RequestID:        req.ID,
		PrefillWorkerID:  pw.info.ID,
		DecodeWorkerID:   dw.info.ID,
		FirstToken:       prefillRes.FirstToken,
		Tokens:           tokens,
		TransferBytes:    prefillRes.TransferBytes,
		Checksum:         prefillRes.Checksum,
		PrefillDuration:  prefillRes.PrefillDuration,
		TransferDuration: prefillRes.TransferDuration,
		DecodeDuration:   decodeDur,
	}, nil
}

func (r *Router) reserveDecodeSlot(ctx context.Context, reqID string) (*workerState, error) {
	tried := make(map[string]bool)
	sawCapacity := false
	for {
		ws, atCap := r.acquireDecodeCandidate(tried)
		if ws == nil {
			if sawCapacity || atCap {
				return nil, ErrDecodeCapacity
			}
			return nil, fmt.Errorf("%w: no decode worker available", ErrNoWorker)
		}
		tried[ws.info.ID] = true

		err := r.callReserve(ctx, ws.baseURL, reqID)
		if err == nil {
			return ws, nil
		}
		r.finishWorker(ws.info.ID, 0)
		if errors.Is(err, ErrDecodeCapacity) {
			sawCapacity = true
			continue
		}
		if errors.Is(err, ErrWorkerDraining) {
			continue
		}
		return nil, err
	}
}

func (r *Router) acquireDecodeCandidate(tried map[string]bool) (*workerState, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()

	var best *workerState
	bestFree := -1
	sawFull := false

	for _, ws := range r.workers {
		if ws.info.Role != RoleDecode || ws.info.Draining || tried[ws.info.ID] {
			continue
		}
		free := ws.info.MaxActive - ws.active
		if free <= 0 {
			sawFull = true
			continue
		}
		if best == nil ||
			free > bestFree ||
			(free == bestFree && ws.active < best.active) ||
			(free == bestFree && ws.active == best.active && ws.info.ID < best.info.ID) {
			best = ws
			bestFree = free
		}
	}
	if best == nil {
		return nil, sawFull
	}
	best.active++
	return best, false
}

func (r *Router) acquirePrefillWorker(prompt []int32) (*workerState, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	var best *workerState
	bestScore := 0
	bestMatch := -1
	sawFull := false

	promptLen := len(prompt)
	for _, ws := range r.workers {
		if ws.info.Role != RolePrefill || ws.info.Draining {
			continue
		}
		if ws.info.MaxActive > 0 && ws.active >= ws.info.MaxActive {
			sawFull = true
			continue
		}
		match := longestPrefixMatch(ws.prefixes, prompt)
		// Effective prefill work combines queued prompt tokens with uncached
		// tokens for this request: rewards prefix hits without hot-spotting a
		// heavily queued worker.
		score := ws.queuedPromptTokens + (promptLen - match)
		better := best == nil ||
			score < bestScore ||
			(score == bestScore && match > bestMatch) ||
			(score == bestScore && match == bestMatch && ws.active < best.active) ||
			(score == bestScore && match == bestMatch && ws.active == best.active && ws.info.ID < best.info.ID)
		if better {
			best = ws
			bestScore = score
			bestMatch = match
		}
	}
	if best == nil {
		if sawFull {
			return nil, fmt.Errorf("%w: all prefill workers at capacity", ErrNoWorker)
		}
		return nil, fmt.Errorf("%w: no prefill worker available", ErrNoWorker)
	}
	best.active++
	best.queuedPromptTokens += promptLen
	return best, nil
}

func (r *Router) finishWorker(id string, promptTokens int) {
	r.mu.Lock()
	if ws, ok := r.workers[id]; ok {
		if ws.active > 0 {
			ws.active--
		}
		if promptTokens > 0 {
			ws.queuedPromptTokens -= promptTokens
			if ws.queuedPromptTokens < 0 {
				ws.queuedPromptTokens = 0
			}
		}
		if ws.active == 0 {
			r.broadcastLocked()
		}
	}
	r.mu.Unlock()
}

func (r *Router) recordPrefix(workerID string, prompt []int32) {
	cp := slices.Clone(prompt)
	r.mu.Lock()
	defer r.mu.Unlock()
	ws, ok := r.workers[workerID]
	if !ok {
		return
	}
	if len(ws.prefixes) < r.prefixHistory {
		ws.prefixes = append(ws.prefixes, cp)
		return
	}
	ws.prefixes[ws.prefixNext] = cp
	ws.prefixNext = (ws.prefixNext + 1) % r.prefixHistory
}

func (r *Router) broadcastLocked() {
	close(r.notifyCh)
	r.notifyCh = make(chan struct{})
}

func longestPrefixMatch(history [][]int32, prompt []int32) int {
	best := 0
	for _, h := range history {
		n := min(len(h), len(prompt))
		i := 0
		for i < n && h[i] == prompt[i] {
			i++
		}
		if i > best {
			best = i
		}
	}
	return best
}

func (r *Router) callReserve(ctx context.Context, baseURL, reqID string) error {
	return r.postJSON(ctx, baseURL+pathReserve, reserveRPCRequest{RequestID: reqID}, nil)
}

func (r *Router) remoteReleaseDecode(baseURL, reqID string) {
	ctx, cancel := context.WithTimeout(context.Background(), defaultCleanupTimeout)
	defer cancel()
	_ = r.postJSON(ctx, baseURL+pathRelease, reserveRPCRequest{RequestID: reqID}, nil)
}

func (r *Router) callPrefill(ctx context.Context, baseURL string, req prefillRPCRequest) (PrefillResult, error) {
	var out PrefillResult
	err := r.postJSON(ctx, baseURL+pathPrefill, req, &out)
	return out, err
}

func (r *Router) callDecodeJSON(ctx context.Context, baseURL string, req decodeRPCRequest) (DecodeResult, error) {
	var out DecodeResult
	err := r.postJSON(ctx, baseURL+pathDecode, req, &out)
	return out, err
}

func (r *Router) callDecodeStream(ctx context.Context, baseURL string, req decodeRPCRequest, emit func(int32) error) error {
	payload, err := json.Marshal(req)
	if err != nil {
		return err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+pathDecode, bytes.NewReader(payload))
	if err != nil {
		return err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")

	resp, err := r.client.Do(httpReq)
	if err != nil {
		return fmt.Errorf("disagg: decode stream rpc: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		return errorFromRPC(resp.StatusCode, body)
	}

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 4096), 64<<10)
	var eventType string
	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			eventType = ""
			continue
		}
		if ev, ok := strings.CutPrefix(line, "event:"); ok {
			eventType = strings.TrimSpace(ev)
			continue
		}
		data, ok := strings.CutPrefix(line, "data:")
		if !ok {
			continue
		}
		data = strings.TrimSpace(data)
		if eventType == "error" {
			return errorFromRPC(http.StatusInternalServerError, []byte(data))
		}
		if data == "[DONE]" {
			return nil
		}
		var ev sseTokenEvent
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			return fmt.Errorf("disagg: decode sse token: %w", err)
		}
		if err := emit(ev.Token); err != nil {
			return err
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("disagg: read sse stream: %w", err)
	}
	return errors.New("disagg: decode sse stream ended before [DONE]")
}

func (r *Router) postJSON(ctx context.Context, url string, reqBody, dst any) error {
	payload, err := json.Marshal(reqBody)
	if err != nil {
		return err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(payload))
	if err != nil {
		return err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := r.client.Do(httpReq)
	if err != nil {
		return fmt.Errorf("disagg: rpc %s: %w", url, err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, maxControlBodyBytes))
	if err != nil {
		return fmt.Errorf("disagg: read rpc response %s: %w", url, err)
	}
	if resp.StatusCode != http.StatusOK {
		return errorFromRPC(resp.StatusCode, body)
	}
	if dst != nil {
		if err := json.Unmarshal(body, dst); err != nil {
			return fmt.Errorf("disagg: decode rpc response %s: %w", url, err)
		}
	}
	return nil
}

func normalizeControlURL(addr string) string {
	addr = strings.TrimRight(addr, "/")
	if strings.HasPrefix(addr, "http://") || strings.HasPrefix(addr, "https://") {
		return addr
	}
	return "http://" + addr
}
