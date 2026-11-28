package traysup

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultWatchdogTimeout is the default launch readiness/watchdog budget.
	DefaultWatchdogTimeout = 30 * time.Second
	// DefaultStopGracePeriod is the SIGTERM-to-SIGKILL grace window.
	DefaultStopGracePeriod = 5 * time.Second
)

// LaunchProfile defines an allowlisted worker command and optional flag allowlist
// used at [TierKernel] and [TierConfig].
type LaunchProfile struct {
	Argv         []string          `json:"argv"`
	Env          map[string]string `json:"env,omitempty"`
	AllowedFlags []string          `json:"allowed_flags,omitempty"`
	CUDACompat   string            `json:"cuda_compat,omitempty"`
}

// Config configures a [Supervisor]. All security-critical settings (Tier,
// ListenAddr, AllowPullDirs, WorkerUID/GID) are fixed at construction time.
type Config struct {
	// Tier is the fixed capability tier (defaults to TierKernel).
	Tier Tier
	// ListenAddr is the HTTP bind address (defaults to 127.0.0.1:8080).
	ListenAddr string
	// AllowNonLoopback must be explicitly true to bind a non-loopback address.
	AllowNonLoopback bool
	// Token is the bearer token; if empty, a 32-byte random hex token is generated.
	Token string
	// TokenFile, if non-empty, is atomically written with mode 0600 at startup.
	TokenFile string
	// StateDir, if non-empty, receives generation.json stamps on start/restart/patch.
	StateDir string
	// AllowPullDirs lists the allowlisted destination roots for /pull.
	AllowPullDirs []string
	// MaxPullBytes caps the maximum size of a single /pull artifact.
	MaxPullBytes int64
	// MaxRequestBodyBytes caps HTTP request bodies on mutating endpoints.
	MaxRequestBodyBytes int64
	// MaxLogBytes caps the in-memory worker log ring buffer.
	MaxLogBytes int64
	// CUDACompatRoots lists directories searched for forward-compat libcuda.so.1.
	CUDACompatRoots []string
	// DefaultCUDACompat is the default cuda_compat mode ("base", "13.4", "13.5").
	DefaultCUDACompat string
	// Profiles defines allowlisted launch profiles keyed by name.
	Profiles map[string]LaunchProfile
	// DefaultProfile names the profile used when requests omit a profile.
	DefaultProfile string
	// BaseEnv overrides os.Environ() as the base worker environment when non-nil.
	BaseEnv []string
	// WorkerUID and WorkerGID optionally drop worker privileges on Unix.
	WorkerUID *uint32
	WorkerGID *uint32
	// WatchdogTimeout bounds worker startup readiness and parity checks.
	WatchdogTimeout time.Duration
	// StopGracePeriod bounds the SIGTERM wait before SIGKILL.
	StopGracePeriod time.Duration
	// ReadinessCheck, if non-nil, verifies the worker is ready after launch.
	ReadinessCheck func(ctx context.Context, gen int64) error
	// ParityCheck, if non-nil, verifies numerical/output parity after launch or patch.
	ParityCheck func(ctx context.Context, gen int64) error
	// PatchHook, if non-nil, applies a hot-patch for /patch requests.
	PatchHook func(ctx context.Context, gen int64, req PatchRequest) error
	// CubinVetter validates KernelPath before ApplyPatch stages or books a tray.
	// When nil, [ExecCubinVetter] runs "cudavet cubin -checks features,headroom,resources -json".
	CubinVetter CubinVetter
	// SkipCubinVet opts out of automatic cubin vetting for synthetic test payloads.
	SkipCubinVet bool
	// MapsPathFunc overrides /proc/<pid>/maps lookup (primarily for testing).
	MapsPathFunc func(pid int) string
	// HTTPClient is used by /pull for http(s) URLs.
	HTTPClient *http.Client
	// Exporter exports receipts and probe cell events from the supervisor UID.
	Exporter Exporter
	// Transport identifies the control transport recorded in receipts.
	Transport string
}

// WorkerRequest is the JSON payload for POST /start and POST /restart.
type WorkerRequest struct {
	Who        string            `json:"who,omitempty"`
	Tier       string            `json:"tier,omitempty"` // Always rejected with 403 if non-empty.
	Profile    string            `json:"profile,omitempty"`
	Flags      []string          `json:"flags,omitempty"`
	Argv       []string          `json:"argv,omitempty"`
	Env        map[string]string `json:"env,omitempty"`
	CUDACompat string            `json:"cuda_compat,omitempty"`
	OverlayDir string            `json:"overlay_dir,omitempty"`
	Digests    Digests           `json:"digests,omitempty"`
}

// PatchRequest is the JSON payload for POST /patch.
type PatchRequest struct {
	Kind       string            `json:"kind,omitempty"` // Empty and "kernel" require KernelPath. "generation" only advances the generation.
	Who        string            `json:"who,omitempty"`
	Tier       string            `json:"tier,omitempty"` // Always rejected with 403 if non-empty.
	Argv       []string          `json:"argv,omitempty"` // Rejected below TierCode.
	Env        map[string]string `json:"env,omitempty"`  // Rejected below TierCode.
	OverlayDir string            `json:"overlay_dir,omitempty"`
	KernelPath string            `json:"kernel_path,omitempty"`
	Digests    Digests           `json:"digests,omitempty"`
}

// StopRequest is the JSON payload for POST /stop.
type StopRequest struct {
	Who  string `json:"who,omitempty"`
	Tier string `json:"tier,omitempty"` // Always rejected with 403 if non-empty.
}

// StatusSnapshot is returned by GET /status. It never contains secrets.
type StatusSnapshot struct {
	RunID               string          `json:"run_id"`
	Tier                Tier            `json:"tier"`
	State               string          `json:"state"`
	PID                 int             `json:"pid,omitempty"`
	GenerationID        int64           `json:"generation_id"`
	ServingGenerationID int64           `json:"serving_generation_id"`
	CUDACompat          string          `json:"cuda_compat"`
	CUDAProvenance      *CUDAProvenance `json:"cuda_provenance,omitempty"`
	DroppedSpans        int64           `json:"dropped_spans"`
	DroppedBytes        int64           `json:"dropped_bytes"`
	ReceiptCount        int             `json:"receipt_count"`
	ProbeCellCount      int             `json:"probe_cell_count"`
}

type resolvedSpec struct {
	argv       []string
	env        map[string]string
	cudaCompat string
	compatDir  string
	digests    Digests
	digestHex  string
}

type runningWorker struct {
	cmd  *exec.Cmd
	pid  int
	done chan error
}

// Supervisor manages a single worker process behind a hardened loopback HTTP
// control API.
type Supervisor struct {
	cfg   Config
	tier  Tier
	runID string
	token string

	logs *LogBuffer

	mu                  sync.Mutex
	worker              *runningWorker
	state               string
	generationID        int64
	servingGenerationID int64
	cudaCompat          string
	cudaProvenance      *CUDAProvenance
	lastGood            *resolvedSpec
	lastGoodGen         int64
	receipts            []Receipt
	probeCells          []ProbeCellEvent
	seenEventIDs        map[string]struct{}
}

// New validates cfg and constructs a [Supervisor]. The tier and listen address
// policy are fixed at construction time.
func New(cfg Config) (*Supervisor, error) {
	if cfg.Tier == 0 {
		cfg.Tier = TierKernel
	}
	if !cfg.Tier.Valid() {
		return nil, fmt.Errorf("invalid tier %d", int(cfg.Tier))
	}
	if strings.TrimSpace(cfg.ListenAddr) == "" {
		cfg.ListenAddr = DefaultListenAddr
	}
	if err := ValidateListenAddr(cfg.ListenAddr, cfg.AllowNonLoopback); err != nil {
		return nil, err
	}
	compat, err := NormalizeCUDACompat(cfg.DefaultCUDACompat)
	if err != nil {
		return nil, err
	}
	cfg.DefaultCUDACompat = compat

	if cfg.MaxPullBytes <= 0 {
		cfg.MaxPullBytes = DefaultMaxPullBytes
	}
	if cfg.MaxRequestBodyBytes <= 0 {
		cfg.MaxRequestBodyBytes = DefaultMaxRequestBodyBytes
	}
	if cfg.MaxLogBytes <= 0 {
		cfg.MaxLogBytes = DefaultMaxLogBytes
	}
	if cfg.WatchdogTimeout <= 0 {
		cfg.WatchdogTimeout = DefaultWatchdogTimeout
	}
	if cfg.StopGracePeriod <= 0 {
		cfg.StopGracePeriod = DefaultStopGracePeriod
	}
	if strings.TrimSpace(cfg.Transport) == "" {
		cfg.Transport = "loopback-http"
	}

	token := strings.TrimSpace(cfg.Token)
	if token == "" {
		token, err = GenerateToken()
		if err != nil {
			return nil, err
		}
	}
	if cfg.TokenFile != "" {
		if err := WriteTokenFile(cfg.TokenFile, token); err != nil {
			return nil, err
		}
	}

	var runBytes [16]byte
	if _, err := rand.Read(runBytes[:]); err != nil {
		return nil, fmt.Errorf("generate run_id: %w", err)
	}
	runID := hex.EncodeToString(runBytes[:])

	return &Supervisor{
		cfg:          cfg,
		tier:         cfg.Tier,
		runID:        runID,
		token:        token,
		logs:         NewLogBuffer(cfg.MaxLogBytes),
		state:        "stopped",
		cudaCompat:   compat,
		seenEventIDs: make(map[string]struct{}),
	}, nil
}

// RunID returns the immutable session identifier for this supervisor.
func (s *Supervisor) RunID() string { return s.runID }

// Tier returns the immutable startup tier of this supervisor.
func (s *Supervisor) Tier() Tier { return s.tier }

// Token returns the session bearer token (intended for in-process callers and tests).
// The token is never logged or returned by any HTTP endpoint.
func (s *Supervisor) Token() string { return s.token }

// Status returns a point-in-time snapshot of the supervisor state.
func (s *Supervisor) Status() StatusSnapshot {
	s.mu.Lock()
	defer s.mu.Unlock()

	var pid int
	if s.worker != nil {
		pid = s.worker.pid
	}
	var provCopy *CUDAProvenance
	if s.cudaProvenance != nil {
		cp := *s.cudaProvenance
		provCopy = &cp
	}
	stats := s.logs.Stats()
	return StatusSnapshot{
		RunID:               s.runID,
		Tier:                s.tier,
		State:               s.state,
		PID:                 pid,
		GenerationID:        s.generationID,
		ServingGenerationID: s.servingGenerationID,
		CUDACompat:          s.cudaCompat,
		CUDAProvenance:      provCopy,
		DroppedSpans:        stats.DroppedSpans,
		DroppedBytes:        stats.DroppedBytes,
		ReceiptCount:        len(s.receipts),
		ProbeCellCount:      len(s.probeCells),
	}
}

// Receipts returns a copy of all unsampled terminal receipts emitted so far.
func (s *Supervisor) Receipts() []Receipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Receipt, len(s.receipts))
	copy(out, s.receipts)
	return out
}

// ProbeCellEvents returns a copy of all deduplicated probe cell events recorded so far.
func (s *Supervisor) ProbeCellEvents() []ProbeCellEvent {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]ProbeCellEvent, len(s.probeCells))
	copy(out, s.probeCells)
	return out
}

// RecordProbeCellEvent evaluates comparability, deduplicates by EventID, stores
// the event, and exports it via the configured [Exporter]. It returns true if
// the event was newly recorded, or false if it was a duplicate EventID.
func (s *Supervisor) RecordProbeCellEvent(ctx context.Context, ev ProbeCellEvent) (ProbeCellEvent, bool, error) {
	if ev.RunID == "" {
		ev.RunID = s.runID
	}
	ev.EvaluateComparability()
	if ev.EventID == "" {
		return ev, false, errors.New("probe cell event missing event_id or test_step")
	}

	s.mu.Lock()
	if _, dup := s.seenEventIDs[ev.EventID]; dup {
		s.mu.Unlock()
		return ev, false, nil
	}
	s.seenEventIDs[ev.EventID] = struct{}{}
	s.probeCells = append(s.probeCells, ev)
	s.mu.Unlock()

	if s.cfg.Exporter != nil {
		if err := s.cfg.Exporter.ExportProbeCell(ctx, ev); err != nil {
			return ev, true, fmt.Errorf("export probe cell: %w", err)
		}
	}
	return ev, true, nil
}

// Handler returns the hardened HTTP control handler. Every endpoint—including
// read-only endpoints—is wrapped in the L3 authentication and header-hardening
// middleware.
func (s *Supervisor) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/status", s.handleStatus)
	mux.HandleFunc("/logs", s.handleLogs)
	mux.HandleFunc("/receipts", s.handleReceipts)
	mux.HandleFunc("/events", s.handleEvents)
	mux.HandleFunc("/provenance", s.handleProvenance)
	mux.HandleFunc("/start", s.handleStartOrRestart("start"))
	mux.HandleFunc("/restart", s.handleStartOrRestart("restart"))
	mux.HandleFunc("/patch", s.handlePatch)
	mux.HandleFunc("/stop", s.handleStop)
	mux.HandleFunc("/pull", s.handlePull)
	mux.HandleFunc("/probe-cell", s.handleProbeCell)
	mux.HandleFunc("/tier", s.handleTierRejected)
	return s.authMiddleware(mux)
}

// ListenAndServe starts the loopback HTTP control server and blocks until ctx
// is cancelled or the server returns an error.
func (s *Supervisor) ListenAndServe(ctx context.Context) error {
	ln, err := net.Listen("tcp", s.cfg.ListenAddr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", s.cfg.ListenAddr, err)
	}
	srv := &http.Server{
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}
	errCh := make(chan error, 1)
	go func() {
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
		s.Shutdown()
		return nil
	case err := <-errCh:
		s.Shutdown()
		return err
	}
}

// Shutdown terminates any running worker process group.
func (s *Supervisor) Shutdown() {
	s.mu.Lock()
	w := s.worker
	s.worker = nil
	s.state = "stopped"
	s.mu.Unlock()
	if w != nil {
		s.stopWorkerProcess(w)
	}
}

func (s *Supervisor) handleStatus(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
		return
	}
	writeJSON(w, http.StatusOK, s.Status(), s.token)
}

func (s *Supervisor) handleLogs(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
		return
	}
	stats := s.logs.Stats()
	writeJSON(w, http.StatusOK, map[string]any{
		"run_id":        s.runID,
		"lines":         s.logs.Lines(),
		"dropped_spans": stats.DroppedSpans,
		"dropped_bytes": stats.DroppedBytes,
	}, s.token)
}

func (s *Supervisor) handleReceipts(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"run_id":   s.runID,
		"receipts": s.Receipts(),
	}, s.token)
}

func (s *Supervisor) handleEvents(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"run_id": s.runID,
		"events": s.ProbeCellEvents(),
	}, s.token)
}

func (s *Supervisor) handleProvenance(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
		return
	}
	st := s.Status()
	if st.CUDAProvenance == nil {
		writeJSON(w, http.StatusOK, CUDAProvenance{
			Requested: st.CUDACompat,
			Verified:  st.CUDACompat == CUDACompatBase,
		}, s.token)
		return
	}
	code := http.StatusOK
	if !st.CUDAProvenance.Verified {
		code = http.StatusConflict
	}
	writeJSON(w, code, st.CUDAProvenance, s.token)
}

func (s *Supervisor) handleTierRejected(w http.ResponseWriter, r *http.Request) {
	s.emitReceipt(r.Context(), Receipt{
		Who:           "api",
		Transport:     s.cfg.Transport,
		EffectiveTier: s.tier,
		Op:            "tier",
		Result:        "rejected",
		Error:         "tier is immutable after startup",
		RunID:         s.runID,
		StageTimings:  NewStageTimings(),
	})
	writeJSONError(w, http.StatusForbidden, "tier is immutable after startup", s.token)
}

func (s *Supervisor) handleStartOrRestart(op string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
			return
		}
		if !s.tier.Allows(TierKernel) {
			writeJSONError(w, http.StatusForbidden, "tier observe does not allow "+op, s.token)
			return
		}
		var req WorkerRequest
		if err := decodeJSONBody(r.Body, &req); err != nil {
			writeJSONError(w, http.StatusBadRequest, err.Error(), s.token)
			return
		}
		if strings.TrimSpace(req.Tier) != "" {
			writeJSONError(w, http.StatusForbidden, "tier is immutable after startup", s.token)
			return
		}

		rcpt, code, err := s.applyWorkerLifecycle(r.Context(), op, req)
		if err != nil {
			writeJSON(w, code, map[string]any{
				"error":   Redact(err.Error(), s.token),
				"receipt": rcpt,
			}, s.token)
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"status":  s.Status(),
			"receipt": rcpt,
		}, s.token)
	}
}

func (s *Supervisor) handlePatch(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
		return
	}
	if !s.tier.Allows(TierKernel) {
		writeJSONError(w, http.StatusForbidden, "tier observe does not allow patch", s.token)
		return
	}
	var req PatchRequest
	if err := decodeJSONBody(r.Body, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error(), s.token)
		return
	}
	if strings.TrimSpace(req.Tier) != "" {
		writeJSONError(w, http.StatusForbidden, "tier is immutable after startup", s.token)
		return
	}
	if err := ValidateArgv(s.tier, req.Argv); err != nil {
		writeJSONError(w, http.StatusForbidden, err.Error(), s.token)
		return
	}
	if err := ValidateEnv(s.tier, req.Env); err != nil {
		writeJSONError(w, http.StatusForbidden, err.Error(), s.token)
		return
	}

	rcpt, code, err := s.ApplyPatch(r.Context(), req)
	if err != nil {
		writeJSON(w, code, map[string]any{
			"error":   Redact(err.Error(), s.token),
			"receipt": rcpt,
		}, s.token)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status":  s.Status(),
		"receipt": rcpt,
	}, s.token)
}

func (s *Supervisor) handleStop(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
		return
	}
	if !s.tier.Allows(TierKernel) {
		writeJSONError(w, http.StatusForbidden, "tier observe does not allow stop", s.token)
		return
	}
	var req StopRequest
	if err := decodeJSONBody(r.Body, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error(), s.token)
		return
	}
	if strings.TrimSpace(req.Tier) != "" {
		writeJSONError(w, http.StatusForbidden, "tier is immutable after startup", s.token)
		return
	}

	timings := NewStageTimings()
	t0 := time.Now()
	s.mu.Lock()
	gen := s.generationID
	serving := s.servingGenerationID
	wkr := s.worker
	s.worker = nil
	s.state = "stopped"
	s.mu.Unlock()

	if wkr != nil {
		tStop := time.Now()
		s.stopWorkerProcess(wkr)
		timings.StopMS = DurationMS(time.Since(tStop))
	}
	timings.TotalMS = DurationMS(time.Since(t0))

	who := req.Who
	if who == "" {
		who = "api"
	}
	rcpt := Receipt{
		Who:                 who,
		Transport:           s.cfg.Transport,
		EffectiveTier:       s.tier,
		Op:                  "stop",
		Result:              "ok",
		RunID:               s.runID,
		GenerationID:        gen,
		ServingGenerationID: serving,
		StageTimings:        timings,
	}
	s.emitReceipt(r.Context(), rcpt)
	writeJSON(w, http.StatusOK, map[string]any{
		"status":  s.Status(),
		"receipt": rcpt,
	}, s.token)
}

func (s *Supervisor) handlePull(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
		return
	}
	if !s.tier.Allows(TierKernel) {
		writeJSONError(w, http.StatusForbidden, "tier observe does not allow pull", s.token)
		return
	}
	var req PullRequest
	if err := decodeJSONBody(r.Body, &req); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error(), s.token)
		return
	}

	timings := NewStageTimings()
	t0 := time.Now()
	res, err := s.Pull(r.Context(), req)
	timings.PullMS = DurationMS(time.Since(t0))
	timings.TotalMS = DurationMS(time.Since(t0))

	s.mu.Lock()
	gen := s.generationID
	serving := s.servingGenerationID
	s.mu.Unlock()

	rcpt := Receipt{
		Who:                 "api",
		Transport:           s.cfg.Transport,
		EffectiveTier:       s.tier,
		Op:                  "pull",
		RunID:               s.runID,
		GenerationID:        gen,
		ServingGenerationID: serving,
		StageTimings:        timings,
	}
	if err != nil {
		rcpt.Result = "failed"
		rcpt.Error = Redact(err.Error(), s.token)
		s.emitReceipt(r.Context(), rcpt)
		code := http.StatusBadRequest
		switch {
		case errors.Is(err, ErrPullPathDenied):
			code = http.StatusForbidden
		case errors.Is(err, ErrPullTooLarge):
			code = http.StatusRequestEntityTooLarge
		case errors.Is(err, ErrDigestMismatch):
			code = http.StatusUnprocessableEntity
		}
		writeJSONError(w, code, err.Error(), s.token)
		return
	}
	rcpt.Result = "ok"
	rcpt.Digests.Overlay = res.SHA256
	s.emitReceipt(r.Context(), rcpt)
	writeJSON(w, http.StatusOK, map[string]any{
		"pull":    res,
		"receipt": rcpt,
	}, s.token)
}

func (s *Supervisor) handleProbeCell(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed", s.token)
		return
	}
	if !s.tier.Allows(TierKernel) {
		writeJSONError(w, http.StatusForbidden, "tier observe does not allow probe-cell", s.token)
		return
	}
	var ev ProbeCellEvent
	if err := decodeJSONBody(r.Body, &ev); err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error(), s.token)
		return
	}
	recorded, isNew, err := s.RecordProbeCellEvent(r.Context(), ev)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error(), s.token)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"event":        recorded,
		"deduplicated": !isNew,
	}, s.token)
}

// Start launches the worker according to req and returns the terminal receipt.
func (s *Supervisor) Start(ctx context.Context, req WorkerRequest) (Receipt, error) {
	rcpt, _, err := s.applyWorkerLifecycle(ctx, "start", req)
	return rcpt, err
}

// Restart restarts the worker according to req and returns the terminal receipt.
func (s *Supervisor) Restart(ctx context.Context, req WorkerRequest) (Receipt, error) {
	rcpt, _, err := s.applyWorkerLifecycle(ctx, "restart", req)
	return rcpt, err
}

// ApplyPatch applies a hot-patch, increments generation_id monotonically,
// stamps the generation into StateDir, verifies parity, and emits a receipt.
func (s *Supervisor) ApplyPatch(ctx context.Context, req PatchRequest) (Receipt, int, error) {
	if !s.tier.Allows(TierKernel) {
		return Receipt{}, http.StatusForbidden, fmt.Errorf("%w: patch requires tier %s", ErrTierDenied, TierKernel)
	}
	if strings.TrimSpace(req.Tier) != "" {
		return Receipt{}, http.StatusForbidden, fmt.Errorf("%w: tier is immutable after startup", ErrTierDenied)
	}
	if err := ValidateArgv(s.tier, req.Argv); err != nil {
		return Receipt{}, http.StatusForbidden, err
	}
	if err := ValidateEnv(s.tier, req.Env); err != nil {
		return Receipt{}, http.StatusForbidden, err
	}

	kernelPath := strings.TrimSpace(req.KernelPath)
	switch req.Kind {
	case "", "kernel":
		if kernelPath == "" {
			return Receipt{}, http.StatusBadRequest, errors.New("kernel patch requires kernel_path")
		}
		req.KernelPath = kernelPath
	case "generation":
		if kernelPath != "" || req.OverlayDir != "" || len(req.Env) != 0 || len(req.Argv) != 0 {
			return Receipt{}, http.StatusBadRequest, errors.New("generation patch cannot include kernel_path, overlay_dir, env, or argv")
		}
	default:
		return Receipt{}, http.StatusBadRequest, fmt.Errorf("unknown patch kind %q", req.Kind)
	}

	timings := NewStageTimings()
	t0 := time.Now()

	var vetReceipt *CubinVetReceipt
	if !s.cfg.SkipCubinVet && kernelPath != "" {
		vetter := s.cfg.CubinVetter
		if vetter == nil {
			vetter = ExecCubinVetter{}
		}
		checks := append([]string(nil), DefaultCubinVetChecks...)
		var vetErr error
		vetReceipt, vetErr = vetter.VetCubin(ctx, kernelPath, checks)
		if vetReceipt != nil && len(vetReceipt.Checks) == 0 {
			vetReceipt.Checks = checks
		}
		if vetErr == nil && vetReceipt != nil && len(vetReceipt.BlockingFindings()) > 0 {
			vetReceipt.Status = "failed"
			vetErr = &CubinVetError{
				Receipt: vetReceipt,
				Err:     fmt.Errorf("%d blocking finding(s)", len(vetReceipt.BlockingFindings())),
			}
		}
		if vetErr != nil {
			if vetReceipt == nil {
				vetReceipt = &CubinVetReceipt{Status: "failed", Checks: checks}
			} else if vetReceipt.Status == "" {
				vetReceipt.Status = "failed"
			}
			s.mu.Lock()
			gen := s.generationID
			serving := s.servingGenerationID
			s.mu.Unlock()
			timings.TotalMS = DurationMS(time.Since(t0))
			rcpt := s.buildReceipt(req.Who, "patch", "rejected", vetErr.Error(), gen, serving, nil, nil, timings, req.Digests)
			rcpt.CubinVet = vetReceipt
			s.emitReceipt(ctx, rcpt)
			return rcpt, http.StatusUnprocessableEntity, vetErr
		}
		if vetReceipt == nil {
			vetReceipt = &CubinVetReceipt{Status: "passed", Checks: checks}
		} else if vetReceipt.Status == "" {
			vetReceipt.Status = "passed"
		}
	}

	s.mu.Lock()
	s.generationID++
	gen := s.generationID
	prevServing := s.servingGenerationID
	lastDigest := ""
	if s.lastGood != nil {
		lastDigest = s.lastGood.digestHex
	}
	s.mu.Unlock()

	if err := s.writeGenerationStamp(gen); err != nil {
		timings.TotalMS = DurationMS(time.Since(t0))
		rcpt := s.buildReceipt(req.Who, "patch", "failed", err.Error(), gen, prevServing, nil, nil, timings, req.Digests)
		rcpt.CubinVet = vetReceipt
		s.emitReceipt(ctx, rcpt)
		return rcpt, http.StatusInternalServerError, err
	}

	tPatch := time.Now()
	if req.Kind != "generation" && s.cfg.PatchHook != nil {
		if err := s.cfg.PatchHook(ctx, gen, req); err != nil {
			timings.PatchMS = DurationMS(time.Since(tPatch))
			timings.TotalMS = DurationMS(time.Since(t0))
			rb := &RollbackInfo{Attempted: prevServing > 0, Restored: prevServing, Digest: lastDigest}
			rcpt := s.buildReceipt(req.Who, "patch", "rolled_back", err.Error(), gen, prevServing, rb, nil, timings, req.Digests)
			rcpt.CubinVet = vetReceipt
			s.emitReceipt(ctx, rcpt)
			return rcpt, http.StatusInternalServerError, err
		}
	}
	timings.PatchMS = DurationMS(time.Since(tPatch))

	if s.cfg.ParityCheck != nil {
		tParity := time.Now()
		pCtx, cancel := context.WithTimeout(ctx, s.cfg.WatchdogTimeout)
		err := s.cfg.ParityCheck(pCtx, gen)
		cancel()
		timings.ParityMS = DurationMS(time.Since(tParity))
		if err != nil {
			rb := &RollbackInfo{Attempted: prevServing > 0, Restored: prevServing, Digest: lastDigest}
			_ = s.writeGenerationStamp(prevServing)
			timings.TotalMS = DurationMS(time.Since(t0))
			rcpt := s.buildReceipt(req.Who, "patch", "rolled_back", err.Error(), gen, prevServing, rb, nil, timings, req.Digests)
			rcpt.CubinVet = vetReceipt
			s.emitReceipt(ctx, rcpt)
			return rcpt, http.StatusConflict, err
		}
	}

	s.mu.Lock()
	s.servingGenerationID = gen
	s.mu.Unlock()

	timings.TotalMS = DurationMS(time.Since(t0))
	rcpt := s.buildReceipt(req.Who, "patch", "ok", "", gen, gen, nil, nil, timings, req.Digests)
	rcpt.CubinVet = vetReceipt
	s.emitReceipt(ctx, rcpt)
	return rcpt, http.StatusOK, nil
}

func (s *Supervisor) resolveSpec(req WorkerRequest) (*resolvedSpec, int, error) {
	if strings.TrimSpace(req.Tier) != "" {
		return nil, http.StatusForbidden, fmt.Errorf("%w: tier is immutable after startup", ErrTierDenied)
	}
	if err := ValidateArgv(s.tier, req.Argv); err != nil {
		return nil, http.StatusForbidden, err
	}
	if err := ValidateEnv(s.tier, req.Env); err != nil {
		return nil, http.StatusForbidden, err
	}

	// Profile and flag overrides require TierConfig.
	if (req.Profile != "" && req.Profile != s.cfg.DefaultProfile) || len(req.Flags) > 0 {
		if !s.tier.Allows(TierConfig) {
			return nil, http.StatusForbidden, fmt.Errorf("%w: profile/flag overrides require tier %s (current %s)", ErrTierDenied, TierConfig, s.tier)
		}
	}

	compatMode := req.CUDACompat
	var argv []string
	env := make(map[string]string)

	if len(req.Argv) > 0 {
		// TierCode already validated above.
		argv = append([]string(nil), req.Argv...)
		for k, v := range req.Env {
			env[k] = v
		}
	} else {
		profName := req.Profile
		if profName == "" {
			profName = s.cfg.DefaultProfile
		}
		prof, ok := s.cfg.Profiles[profName]
		if !ok {
			return nil, http.StatusBadRequest, fmt.Errorf("launch profile %q not configured", profName)
		}
		if len(prof.Argv) == 0 || strings.TrimSpace(prof.Argv[0]) == "" {
			return nil, http.StatusBadRequest, fmt.Errorf("launch profile %q has empty argv", profName)
		}
		argv = append([]string(nil), prof.Argv...)
		for k, v := range prof.Env {
			env[k] = v
		}
		if compatMode == "" {
			compatMode = prof.CUDACompat
		}
		if len(req.Flags) > 0 {
			allowed := make(map[string]struct{}, len(prof.AllowedFlags))
			for _, f := range prof.AllowedFlags {
				allowed[f] = struct{}{}
			}
			for _, flagArg := range req.Flags {
				flagName := flagArg
				if idx := strings.IndexByte(flagArg, '='); idx >= 0 {
					flagName = flagArg[:idx]
				}
				if _, ok := allowed[flagName]; !ok {
					return nil, http.StatusForbidden, fmt.Errorf("%w: flag %q is not allowlisted for profile %q", ErrTierDenied, flagName, profName)
				}
				argv = append(argv, flagArg)
			}
		}
	}

	if compatMode == "" {
		compatMode = s.cfg.DefaultCUDACompat
	}
	normCompat, err := NormalizeCUDACompat(compatMode)
	if err != nil {
		return nil, http.StatusBadRequest, err
	}
	compatDir, err := ResolveCUDACompatDir(normCompat, s.cfg.CUDACompatRoots)
	if err != nil {
		return nil, http.StatusBadRequest, err
	}

	h := sha256.New()
	for _, a := range argv {
		_, _ = io.WriteString(h, a)
		_, _ = h.Write([]byte{0})
	}
	_, _ = io.WriteString(h, normCompat)
	digestHex := hex.EncodeToString(h.Sum(nil))

	digests := req.Digests
	if digests.LaunchProfile == "" {
		digests.LaunchProfile = digestHex
	}

	return &resolvedSpec{
		argv:       argv,
		env:        env,
		cudaCompat: normCompat,
		compatDir:  compatDir,
		digests:    digests,
		digestHex:  digestHex,
	}, http.StatusOK, nil
}

func (s *Supervisor) applyWorkerLifecycle(ctx context.Context, op string, req WorkerRequest) (Receipt, int, error) {
	timings := NewStageTimings()
	t0 := time.Now()

	spec, code, err := s.resolveSpec(req)
	if err != nil {
		s.mu.Lock()
		gen := s.generationID
		serving := s.servingGenerationID
		s.mu.Unlock()
		timings.TotalMS = DurationMS(time.Since(t0))
		rcpt := s.buildReceipt(req.Who, op, "rejected", err.Error(), gen, serving, nil, nil, timings, req.Digests)
		s.emitReceipt(ctx, rcpt)
		return rcpt, code, err
	}

	s.mu.Lock()
	s.generationID++
	gen := s.generationID
	prevWorker := s.worker
	s.worker = nil
	lastGood := s.lastGood
	lastGoodGen := s.lastGoodGen
	s.mu.Unlock()

	if prevWorker != nil {
		tStop := time.Now()
		s.stopWorkerProcess(prevWorker)
		timings.StopMS = DurationMS(time.Since(tStop))
	}

	tStart := time.Now()
	wkr, err := s.spawnWorker(spec, gen)
	timings.StartMS = DurationMS(time.Since(tStart))
	if err != nil {
		rb, restoredGen := s.rollbackToLastGood(ctx, lastGood, lastGoodGen, &timings)
		timings.TotalMS = DurationMS(time.Since(t0))
		result := "failed"
		if rb != nil && rb.Attempted {
			result = "rolled_back"
		}
		rcpt := s.buildReceipt(req.Who, op, result, err.Error(), gen, restoredGen, rb, nil, timings, spec.digests)
		s.emitReceipt(ctx, rcpt)
		return rcpt, http.StatusInternalServerError, err
	}

	// Launch watchdog: readiness check, early exit detection, cuda_compat verification, and parity check.
	var prov *CUDAProvenance
	verifyErr := s.verifyLaunchedWorker(ctx, wkr, spec, gen, &timings, &prov)
	if verifyErr != nil {
		s.stopWorkerProcess(wkr)
		rb, restoredGen := s.rollbackToLastGood(ctx, lastGood, lastGoodGen, &timings)
		timings.TotalMS = DurationMS(time.Since(t0))
		result := "failed"
		if rb != nil && rb.Attempted {
			result = "rolled_back"
		}
		s.mu.Lock()
		s.cudaProvenance = prov
		s.mu.Unlock()
		rcpt := s.buildReceipt(req.Who, op, result, verifyErr.Error(), gen, restoredGen, rb, prov, timings, spec.digests)
		s.emitReceipt(ctx, rcpt)
		return rcpt, http.StatusConflict, verifyErr
	}

	s.mu.Lock()
	s.worker = wkr
	s.state = "running"
	s.servingGenerationID = gen
	s.cudaCompat = spec.cudaCompat
	s.cudaProvenance = prov
	s.lastGood = spec
	s.lastGoodGen = gen
	s.mu.Unlock()

	timings.TotalMS = DurationMS(time.Since(t0))
	rcpt := s.buildReceipt(req.Who, op, "ok", "", gen, gen, nil, prov, timings, spec.digests)
	s.emitReceipt(ctx, rcpt)
	return rcpt, http.StatusOK, nil
}

func (s *Supervisor) verifyLaunchedWorker(
	ctx context.Context,
	wkr *runningWorker,
	spec *resolvedSpec,
	gen int64,
	timings *StageTimings,
	provOut **CUDAProvenance,
) error {
	wCtx, cancel := context.WithTimeout(ctx, s.cfg.WatchdogTimeout)
	defer cancel()

	// Check readiness (with watchdog timeout and early-crash detection).
	if s.cfg.ReadinessCheck != nil {
		tReady := time.Now()
		readyCh := make(chan error, 1)
		go func() {
			readyCh <- s.cfg.ReadinessCheck(wCtx, gen)
		}()
		select {
		case err := <-readyCh:
			timings.ReadyMS = DurationMS(time.Since(tReady))
			if err != nil {
				return fmt.Errorf("readiness check failed: %w", err)
			}
		case exitErr := <-wkr.done:
			timings.ReadyMS = DurationMS(time.Since(tReady))
			return fmt.Errorf("worker exited during startup: %v", exitErr)
		case <-wCtx.Done():
			timings.ReadyMS = DurationMS(time.Since(tReady))
			return fmt.Errorf("launch watchdog timeout after %s: %w", s.cfg.WatchdogTimeout, wCtx.Err())
		}
	} else {
		// Brief non-blocking check for immediate startup crash.
		select {
		case exitErr := <-wkr.done:
			return fmt.Errorf("worker exited immediately: %v", exitErr)
		default:
		}
	}

	// Verify /proc/<pid>/maps libcuda.so when MapsPathFunc is configured or
	// when a non-base cuda_compat mode was requested.
	mapsPath := ""
	if s.cfg.MapsPathFunc != nil {
		mapsPath = s.cfg.MapsPathFunc(wkr.pid)
	} else if spec.cudaCompat != CUDACompatBase {
		mapsPath = fmt.Sprintf("/proc/%d/maps", wkr.pid)
	}
	if mapsPath != "" {
		prov, err := CheckLoadedLibCUDA(mapsPath, spec.cudaCompat, spec.compatDir)
		*provOut = &prov
		if err != nil {
			return err
		}
	} else {
		*provOut = &CUDAProvenance{
			Requested: spec.cudaCompat,
			Verified:  true,
			CheckedAt: time.Now().UTC().Format(time.RFC3339Nano),
		}
	}

	// Optional parity check under watchdog timeout.
	if s.cfg.ParityCheck != nil {
		tParity := time.Now()
		parityCh := make(chan error, 1)
		go func() {
			parityCh <- s.cfg.ParityCheck(wCtx, gen)
		}()
		select {
		case err := <-parityCh:
			timings.ParityMS = DurationMS(time.Since(tParity))
			if err != nil {
				return fmt.Errorf("parity check failed: %w", err)
			}
		case exitErr := <-wkr.done:
			timings.ParityMS = DurationMS(time.Since(tParity))
			return fmt.Errorf("worker exited during parity check: %v", exitErr)
		case <-wCtx.Done():
			timings.ParityMS = DurationMS(time.Since(tParity))
			return fmt.Errorf("parity watchdog timeout: %w", wCtx.Err())
		}
	}

	return nil
}

func (s *Supervisor) rollbackToLastGood(ctx context.Context, lastGood *resolvedSpec, lastGoodGen int64, timings *StageTimings) (*RollbackInfo, int64) {
	if lastGood == nil || lastGoodGen <= 0 {
		s.mu.Lock()
		s.state = "stopped"
		s.servingGenerationID = 0
		s.mu.Unlock()
		return nil, 0
	}
	tRB := time.Now()
	wkr, err := s.spawnWorker(lastGood, lastGoodGen)
	timings.RollbackMS = DurationMS(time.Since(tRB))
	if err != nil {
		s.mu.Lock()
		s.state = "stopped"
		s.servingGenerationID = 0
		s.mu.Unlock()
		return &RollbackInfo{Attempted: true, Restored: 0, Digest: lastGood.digestHex}, 0
	}
	s.mu.Lock()
	s.worker = wkr
	s.state = "running"
	s.servingGenerationID = lastGoodGen
	s.cudaCompat = lastGood.cudaCompat
	s.mu.Unlock()
	_ = ctx
	return &RollbackInfo{
		Attempted: true,
		Restored:  lastGoodGen,
		Digest:    lastGood.digestHex,
	}, lastGoodGen
}

func (s *Supervisor) spawnWorker(spec *resolvedSpec, gen int64) (*runningWorker, error) {
	if err := s.writeGenerationStamp(gen); err != nil {
		return nil, err
	}
	cmd := exec.Command(spec.argv[0], spec.argv[1:]...)
	cmd.Env = s.buildWorkerEnv(spec, gen)
	configureWorkerProc(cmd, s.cfg.WorkerUID, s.cfg.WorkerGID)

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("worker stdout pipe: %w", err)
	}
	stderr, err := cmd.StderrPipe()
	if err != nil {
		return nil, fmt.Errorf("worker stderr pipe: %w", err)
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start worker %q: %w", spec.argv[0], err)
	}

	go s.drainLogs(stdout)
	go s.drainLogs(stderr)

	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
	}()

	return &runningWorker{
		cmd:  cmd,
		pid:  cmd.Process.Pid,
		done: done,
	}, nil
}

func (s *Supervisor) stopWorkerProcess(w *runningWorker) {
	if w == nil || w.pid <= 0 {
		return
	}
	_ = terminateProcessGroup(w.pid)
	select {
	case <-w.done:
		return
	case <-time.After(s.cfg.StopGracePeriod):
		_ = killProcessGroup(w.pid)
		select {
		case <-w.done:
		case <-time.After(2 * time.Second):
		}
	}
}

func (s *Supervisor) drainLogs(r io.Reader) {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for sc.Scan() {
		s.logs.Append(Redact(sc.Text(), s.token))
	}
}

// buildWorkerEnv constructs an isolated worker environment with cuda_compat
// scoped to the worker only, generation stamps applied, and all supervisor
// token and exporter credential variables stripped.
func (s *Supervisor) buildWorkerEnv(spec *resolvedSpec, gen int64) []string {
	base := s.cfg.BaseEnv
	if base == nil {
		base = os.Environ()
	}
	filtered := make([]string, 0, len(base)+len(spec.env)+3)
	for _, kv := range base {
		k, v, ok := strings.Cut(kv, "=")
		if !ok {
			continue
		}
		if isSupervisorSecretEnvKey(k) {
			continue
		}
		if s.token != "" && strings.Contains(v, s.token) {
			continue
		}
		if k == "TRAYSUP_RUN_ID" || k == "TRAYSUP_GENERATION_ID" {
			continue
		}
		filtered = append(filtered, kv)
	}
	for k, v := range spec.env {
		if isSupervisorSecretEnvKey(k) {
			continue
		}
		filtered = append(filtered, k+"="+v)
	}
	filtered = ApplyCUDACompatEnv(filtered, spec.compatDir)
	filtered = append(filtered,
		"TRAYSUP_RUN_ID="+s.runID,
		"TRAYSUP_GENERATION_ID="+strconv.FormatInt(gen, 10),
	)
	return filtered
}

func isSupervisorSecretEnvKey(k string) bool {
	u := strings.ToUpper(strings.TrimSpace(k))
	return strings.HasPrefix(u, "TRAYSUP_TOKEN") ||
		strings.HasPrefix(u, "TRAYSUP_EXPORTER_") ||
		strings.HasPrefix(u, "OTEL_EXPORTER_")
}

func (s *Supervisor) writeGenerationStamp(gen int64) error {
	if strings.TrimSpace(s.cfg.StateDir) == "" {
		return nil
	}
	if err := os.MkdirAll(s.cfg.StateDir, 0o755); err != nil {
		return fmt.Errorf("mkdir state dir: %w", err)
	}
	payload, err := json.Marshal(map[string]any{
		"run_id":        s.runID,
		"generation_id": gen,
		"stamped_at":    time.Now().UTC().Format(time.RFC3339Nano),
	})
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(s.cfg.StateDir, ".gen-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	if _, err := tmp.Write(append(payload, '\n')); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpPath)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return err
	}
	return os.Rename(tmpPath, filepath.Join(s.cfg.StateDir, "generation.json"))
}

func (s *Supervisor) buildReceipt(
	who, op, result, errMsg string,
	gen, serving int64,
	rb *RollbackInfo,
	prov *CUDAProvenance,
	timings StageTimings,
	digests Digests,
) Receipt {
	if strings.TrimSpace(who) == "" {
		who = "api"
	}
	return Receipt{
		Who:                 who,
		Transport:           s.cfg.Transport,
		EffectiveTier:       s.tier,
		Op:                  op,
		Result:              result,
		Error:               Redact(errMsg, s.token),
		RunID:               s.runID,
		GenerationID:        gen,
		ServingGenerationID: serving,
		Rollback:            rb,
		CUDAProvenance:      prov,
		StageTimings:        timings,
		Digests:             digests,
		TimestampRFC3339:    time.Now().UTC().Format(time.RFC3339Nano),
	}
}

func (s *Supervisor) emitReceipt(ctx context.Context, r Receipt) {
	if r.TimestampRFC3339 == "" {
		r.TimestampRFC3339 = time.Now().UTC().Format(time.RFC3339Nano)
	}
	r.Error = Redact(r.Error, s.token)
	s.mu.Lock()
	s.receipts = append(s.receipts, r)
	s.mu.Unlock()
	if s.cfg.Exporter != nil {
		_ = s.cfg.Exporter.ExportReceipt(ctx, r)
	}
}

func decodeJSONBody(r io.Reader, dst any) error {
	if r == nil {
		return nil
	}
	b, err := io.ReadAll(r)
	if err != nil {
		return fmt.Errorf("read request body: %w", err)
	}
	if len(strings.TrimSpace(string(b))) == 0 {
		return nil
	}
	dec := json.NewDecoder(strings.NewReader(string(b)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return fmt.Errorf("decode json: %w", err)
	}
	return nil
}
