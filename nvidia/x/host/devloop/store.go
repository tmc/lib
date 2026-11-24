package devloop

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Status is a bounded enum representing the outcome of a generation or audit receipt.
type Status string

const (
	StatusPending      Status = "pending"
	StatusCompiling    Status = "compiling"
	StatusOK           Status = "ok"
	StatusCompileError Status = "compile_error"
	StatusParityFailed Status = "parity_failed"
	StatusReverted     Status = "reverted"
	StatusConflict     Status = "conflict"
)

// Operation is a bounded enum for dev-loop audit receipts.
type Operation string

const (
	OpSubmitKernel Operation = "submit_kernel"
	OpCompile      Operation = "compile"
	OpPatch        Operation = "patch"
	OpParity       Operation = "parity"
	OpProfile      Operation = "profile"
	OpRevert       Operation = "revert"
	OpConflict     Operation = "conflict"
)

// EventType identifies a live SSE event emitted on the EventBus.
type EventType string

const (
	EventEditSubmitted     EventType = "edit_submitted"
	EventCompileOK         EventType = "compile_ok"
	EventCompileError      EventType = "compile_error"
	EventPatched           EventType = "patched"
	EventReverted          EventType = "reverted"
	EventParity            EventType = "parity"
	EventProfile           EventType = "profile"
	EventConflict          EventType = "conflict"
	EventAgentConnected    EventType = "agent_connected"
	EventAgentDisconnected EventType = "agent_disconnected"
	EventSessionEvent      EventType = "session_event"
)

var (
	ErrSlotNotFound       = errors.New("devloop: kernel slot not found")
	ErrGenerationNotFound = errors.New("devloop: generation not found")
	ErrConflict           = errors.New("devloop: compare-and-swap generation conflict")
)

// NoCAS disables compare-and-swap generation checking when passed as ExpectedGeneration.
// ExpectedGeneration == 0 is a real CAS check expecting generation 0 (baseline), never a wildcard.
const NoCAS int64 = -1

// ConflictError is returned when SubmitEdit or Revert fails compare-and-swap on ExpectedGeneration.
type ConflictError struct {
	Slot               string `json:"slot"`
	Actor              string `json:"actor"`
	ExpectedGeneration int64  `json:"expected_generation"`
	CurrentGeneration  int64  `json:"current_generation"`
	GenerationID       int64  `json:"generation_id"`
	ReceiptID          string `json:"receipt_id"`
}

func (e *ConflictError) Error() string {
	return fmt.Sprintf("devloop: CAS conflict on slot %q for actor %q: expected generation %d, current is %d (attempt gen=%d)",
		e.Slot, e.Actor, e.ExpectedGeneration, e.CurrentGeneration, e.GenerationID)
}

func (e *ConflictError) Is(target error) bool {
	return target == ErrConflict
}

// ---------------------------------------------------------------------------
// Live SSE EventBus
// ---------------------------------------------------------------------------

// Event is a single event distributed on the SSE EventBus.
type Event struct {
	Seq          uint64         `json:"seq"`
	At           time.Time      `json:"at"`
	Type         EventType      `json:"type"`
	Actor        string         `json:"actor,omitempty"`
	Slot         string         `json:"slot,omitempty"`
	GenerationID int64          `json:"generation_id,omitempty"`
	Data         map[string]any `json:"data,omitempty"`
}

// AgentInfo tracks a connected agent on the live dev-loop.
type AgentInfo struct {
	Actor       string         `json:"actor"`
	Transport   Transport      `json:"transport"`
	ConnectedAt time.Time      `json:"connected_at"`
	Meta        map[string]any `json:"meta,omitempty"`
}

// EventBus is a thread-safe SSE-ready pub/sub bus with a bounded ring buffer and agent tracking.
type EventBus struct {
	mu      sync.RWMutex
	nextSeq uint64
	bufCap  int
	ring    []Event
	subs    map[uint64]chan Event
	nextSub uint64
	agents  map[string]AgentInfo
}

// NewEventBus creates an EventBus retaining the last bufCap events (default 512).
func NewEventBus(bufCap int) *EventBus {
	if bufCap <= 0 {
		bufCap = 512
	}
	return &EventBus{
		bufCap: bufCap,
		ring:   make([]Event, 0, bufCap),
		subs:   make(map[uint64]chan Event),
		agents: make(map[string]AgentInfo),
	}
}

// Publish assigns a monotonic Seq and UTC timestamp, appends a deep-cloned event to
// the ring buffer, and delivers independent deep-cloned copies non-blockingly to all
// active subscribers so callers and subscribers can never race on Event.Data.
func (b *EventBus) Publish(ev Event) Event {
	b.mu.Lock()
	b.nextSeq++
	ev.Seq = b.nextSeq
	if ev.At.IsZero() {
		ev.At = time.Now().UTC()
	} else {
		ev.At = ev.At.UTC()
	}
	stored := cloneEvent(ev)
	if len(b.ring) < b.bufCap {
		b.ring = append(b.ring, stored)
	} else {
		copy(b.ring, b.ring[1:])
		b.ring[len(b.ring)-1] = stored
	}
	for _, ch := range b.subs {
		subEv := cloneEvent(stored)
		select {
		case ch <- subEv:
		default:
			// Slow subscriber: drop rather than stall hot-reload publishers.
		}
	}
	ret := cloneEvent(stored)
	b.mu.Unlock()
	return ret
}

// Subscribe returns deep-cloned buffered events with Seq > sinceSeq, a live event channel,
// and an idempotent cancel function.
func (b *EventBus) Subscribe(sinceSeq uint64) (replay []Event, ch <-chan Event, cancel func()) {
	b.mu.Lock()
	for _, ev := range b.ring {
		if ev.Seq > sinceSeq {
			replay = append(replay, cloneEvent(ev))
		}
	}
	b.nextSub++
	subID := b.nextSub
	subCh := make(chan Event, 64)
	b.subs[subID] = subCh
	b.mu.Unlock()

	var once sync.Once
	cancel = func() {
		once.Do(func() {
			b.mu.Lock()
			if c, ok := b.subs[subID]; ok {
				delete(b.subs, subID)
				close(c)
			}
			b.mu.Unlock()
		})
	}
	return replay, subCh, cancel
}

// Recent returns up to limit deep-cloned most recent events in chronological order.
func (b *EventBus) Recent(limit int) []Event {
	b.mu.RLock()
	defer b.mu.RUnlock()
	start := 0
	if limit > 0 && limit < len(b.ring) {
		start = len(b.ring) - limit
	}
	out := make([]Event, len(b.ring)-start)
	for i, ev := range b.ring[start:] {
		out[i] = cloneEvent(ev)
	}
	return out
}

// ConnectAgent registers an active agent and publishes an agent_connected event.
func (b *EventBus) ConnectAgent(actor string, transport Transport, meta map[string]any) Event {
	info := AgentInfo{
		Actor:       actor,
		Transport:   transport,
		ConnectedAt: time.Now().UTC(),
		Meta:        cloneMap(meta),
	}
	b.mu.Lock()
	b.agents[actor] = info
	b.mu.Unlock()

	data := map[string]any{"transport": string(transport)}
	if len(meta) > 0 {
		data["meta"] = cloneMap(meta)
	}
	return b.Publish(Event{
		Type:  EventAgentConnected,
		Actor: actor,
		Data:  data,
	})
}

// DisconnectAgent unregisters an agent and publishes an agent_disconnected event.
func (b *EventBus) DisconnectAgent(actor string) Event {
	b.mu.Lock()
	delete(b.agents, actor)
	b.mu.Unlock()

	return b.Publish(Event{
		Type:  EventAgentDisconnected,
		Actor: actor,
	})
}

// ActiveAgents returns a sorted snapshot of currently connected agents.
func (b *EventBus) ActiveAgents() []AgentInfo {
	b.mu.RLock()
	defer b.mu.RUnlock()
	out := make([]AgentInfo, 0, len(b.agents))
	for _, a := range b.agents {
		cp := a
		cp.Meta = cloneMap(a.Meta)
		out = append(out, cp)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].Actor < out[j].Actor
	})
	return out
}

// ---------------------------------------------------------------------------
// Store: Hot-Reload State, CAS, Audit Receipts
// ---------------------------------------------------------------------------

// StoreConfig configures a devloop Store.
type StoreConfig struct {
	RunID           string
	WatchDir        string
	StateDir        string
	PodTier         Tier
	AllowedIncludes []string
	MaxSourceBytes  int
	MaxLogBytes     int
	Tokens          *TokenStore
	EventBufferSize int
}

// GenerationSummary is a compact per-slot history item for UI sparklines and slot listings.
type GenerationSummary struct {
	GenerationID int64     `json:"generation_id"`
	Status       Status    `json:"status"`
	Actor        string    `json:"actor"`
	SourceSHA256 string    `json:"source_sha256"`
	StartedAt    time.Time `json:"started_at"`
	EndedAt      time.Time `json:"ended_at,omitempty"`
	DurationMS   int64     `json:"duration_ms,omitempty"`
	P50MS        *float64  `json:"p50_ms,omitempty"`
	ParityPass   *bool     `json:"parity_pass,omitempty"`
}

// SlotInfo describes a registered hot-reloadable CUDA kernel slot.
type SlotInfo struct {
	Name              string              `json:"name"`
	Path              string              `json:"path,omitempty"`
	Signatures        []KernelSignature   `json:"signatures"`
	CurrentGeneration int64               `json:"current_generation"`
	ServingGeneration int64               `json:"serving_generation"`
	SourceSHA256      string              `json:"source_sha256"`
	History           []GenerationSummary `json:"history"`
	BaselineSource    string              `json:"baseline_source"`
	CurrentSource     string              `json:"current_source"`
}

// AgentView returns a sanitized read-only copy of SlotInfo safe for agent consumption,
// stripping internal host filesystem paths.
func (s SlotInfo) AgentView() SlotInfo {
	cp := cloneSlotInfo(&s)
	cp.Path = ""
	return *cp
}

// ParityResult records correctness verification for a generation.
type ParityResult struct {
	Passed      bool    `json:"passed"`
	MaxError    float64 `json:"max_error"`
	Matched     int     `json:"matched"`
	Attempted   int     `json:"attempted"`
	SuiteDigest string  `json:"suite_digest,omitempty"`
	Details     string  `json:"details,omitempty"`
}

// ProfileResult records cudaprof / benchmark metrics for a generation.
type ProfileResult struct {
	P50MS      float64  `json:"p50_ms"`
	GBS        float64  `json:"gb_s"`
	Regs       int      `json:"regs"`
	DiffPrevMS *float64 `json:"diff_prev_ms,omitempty"`
	Summary    string   `json:"summary,omitempty"`
}

// GenerationRecord holds the full state of a single monotonic generation attempt.
type GenerationRecord struct {
	GenerationID       int64          `json:"generation_id"`
	Slot               string         `json:"slot"`
	Actor              string         `json:"actor"`
	Transport          Transport      `json:"transport"`
	Tier               Tier           `json:"tier"`
	Operation          Operation      `json:"operation"`
	Status             Status         `json:"status"`
	Source             string         `json:"source,omitempty"`
	SourceSHA256       string         `json:"source_sha256,omitempty"`
	ParentGeneration   int64          `json:"parent_generation,omitempty"`
	RestoredGeneration int64          `json:"restored_generation,omitempty"`
	UnifiedDiff        string         `json:"unified_diff,omitempty"`
	PTXDiff            string         `json:"ptx_diff,omitempty"`
	SASSDiff           string         `json:"sass_diff,omitempty"`
	CompilerLog        string         `json:"compiler_log,omitempty"`
	Parity             *ParityResult  `json:"parity,omitempty"`
	Profile            *ProfileResult `json:"profile,omitempty"`
	ReceiptID          string         `json:"receipt_id"`
	StartedAt          time.Time      `json:"started_at"`
	EndedAt            time.Time      `json:"ended_at,omitempty"`
	DurationMS         int64          `json:"duration_ms,omitempty"`
}

// Receipt is a Layer 7 terminal audit receipt appended to receipts.jsonl.
// It never contains tokens, raw source, or secrets.
type Receipt struct {
	RunID                string    `json:"run_id"`
	GenerationID         int64     `json:"generation_id"`
	ServingGenerationID  int64     `json:"serving_generation_id"`
	ReceiptID            string    `json:"receipt_id"`
	Actor                string    `json:"actor"`
	Transport            Transport `json:"transport"`
	Tier                 Tier      `json:"tier"`
	Operation            Operation `json:"operation"`
	Slot                 string    `json:"slot"`
	SourceSHA256         string    `json:"source_sha256,omitempty"`
	RestoredGenerationID int64     `json:"restored_generation_id,omitempty"`
	Status               Status    `json:"status"`
	StartedAt            time.Time `json:"started_at"`
	EndedAt              time.Time `json:"ended_at"`
	DurationMS           int64     `json:"duration_ms"`
}

// SubmitRequest requests a compare-and-swap kernel edit on a registered slot.
type SubmitRequest struct {
	Slot               string    `json:"slot"`
	Source             string    `json:"source"`
	ExpectedGeneration int64     `json:"expected_generation,omitempty"`
	Actor              string    `json:"actor"`
	Transport          Transport `json:"transport"`
	Flags              []string  `json:"flags,omitempty"`
	Intent             string    `json:"intent,omitempty"`
}

// RevertRequest requests reverting a registered slot to TargetGeneration (0 = baseline).
type RevertRequest struct {
	Slot               string    `json:"slot"`
	TargetGeneration   int64     `json:"target_generation"`
	ExpectedGeneration int64     `json:"expected_generation,omitempty"`
	Actor              string    `json:"actor"`
	Transport          Transport `json:"transport"`
}

// StoreStatus is a read-only overview of the Store for observe-tier endpoints.
type StoreStatus struct {
	RunID            string      `json:"run_id"`
	PodTier          Tier        `json:"pod_tier"`
	LatestGeneration int64       `json:"latest_generation"`
	SlotCount        int         `json:"slot_count"`
	ReceiptCount     int         `json:"receipt_count"`
	ActiveAgents     []AgentInfo `json:"active_agents"`
}

// Store coordinates registered kernel slots, monotonic generations, CAS edits,
// audit receipts, the live SSE EventBus, and append-only session notebooks.
type Store struct {
	mu              sync.Mutex
	runID           string
	watchDir        string
	stateDir        string
	tierPolicy      *TierPolicy
	allowedIncludes []string
	maxSourceBytes  int
	maxLogBytes     int
	tokens          *TokenStore
	bus             *EventBus

	nextGen      int64
	nextReceipt  int64
	slots        map[string]*SlotInfo
	slotAliases  map[string]string // source_file -> canonical slot name
	registries   []*SlotRegistry   // attached registries synchronized under s.mu
	generations  map[int64]*GenerationRecord
	genOrder     []int64
	receipts     []Receipt
	sessions     map[string]*sessionState
	sessionOrder []string
	activeAtt    map[string]activeAttemptRef // actor -> currently open attempt
	genAttempt   map[int64]activeAttemptRef  // generation_id -> linked attempt
}

type activeAttemptRef struct {
	sessionID string
	attemptID string
}

// NewStore creates a Store, validating its PodTier and scanning WatchDir if configured.
func NewStore(cfg StoreConfig) (*Store, error) {
	return newStoreWithOptions(cfg, true)
}

func newStoreWithOptions(cfg StoreConfig, scanWatchDir bool) (*Store, error) {
	policy, err := NewTierPolicy(cfg.PodTier)
	if err != nil {
		return nil, err
	}
	runID := strings.TrimSpace(cfg.RunID)
	if runID == "" {
		runID = generateID("run")
	}
	allowedInc := cfg.AllowedIncludes
	if allowedInc == nil {
		allowedInc = append([]string(nil), DefaultAllowedIncludes...)
	}
	maxSrc := cfg.MaxSourceBytes
	if maxSrc <= 0 {
		maxSrc = DefaultMaxKernelSourceBytes
	}
	maxLog := cfg.MaxLogBytes
	if maxLog <= 0 {
		maxLog = DefaultMaxLogBytes
	}
	if cfg.StateDir != "" {
		if err := os.MkdirAll(cfg.StateDir, 0o700); err != nil {
			return nil, fmt.Errorf("devloop: create state dir: %w", err)
		}
	}

	s := &Store{
		runID:           runID,
		watchDir:        cfg.WatchDir,
		stateDir:        cfg.StateDir,
		tierPolicy:      policy,
		allowedIncludes: allowedInc,
		maxSourceBytes:  maxSrc,
		maxLogBytes:     maxLog,
		tokens:          cfg.Tokens,
		bus:             NewEventBus(cfg.EventBufferSize),
		slots:           make(map[string]*SlotInfo),
		slotAliases:     make(map[string]string),
		generations:     make(map[int64]*GenerationRecord),
		sessions:        make(map[string]*sessionState),
		activeAtt:       make(map[string]activeAttemptRef),
		genAttempt:      make(map[int64]activeAttemptRef),
	}

	if scanWatchDir && cfg.WatchDir != "" {
		if err := s.ScanWatchDir(); err != nil {
			return nil, err
		}
	}
	return s, nil
}

// RunID returns the immutable run_id for this Store.
func (s *Store) RunID() string { return s.runID }

// PodTier returns the immutable capability tier.
func (s *Store) PodTier() Tier { return s.tierPolicy.Tier() }

// TryRaiseTier always fails per Layer 4.
func (s *Store) TryRaiseTier(target Tier) error { return s.tierPolicy.TryRaiseTier(target) }

// Bus returns the Store's live SSE EventBus.
func (s *Store) Bus() *EventBus { return s.bus }

// ScanWatchDir registers any .cu and .cuh files found directly inside WatchDir,
// automatically allowlisting sibling .cuh headers for kernel #include validation.
func (s *Store) ScanWatchDir() error {
	if s.watchDir == "" {
		return nil
	}
	entries, err := os.ReadDir(s.watchDir)
	if err != nil {
		return fmt.Errorf("devloop: scan watchDir: %w", err)
	}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		ext := strings.ToLower(filepath.Ext(name))
		if ext != ".cu" && ext != ".cuh" {
			continue
		}
		if err := ValidateSlotName(name); err != nil {
			continue
		}
		fullPath := filepath.Join(s.watchDir, name)
		data, err := os.ReadFile(fullPath)
		if err != nil {
			return fmt.Errorf("devloop: read slot %q: %w", name, err)
		}
		if _, err := s.RegisterSlot(name, fullPath, string(data)); err != nil {
			return err
		}
		if ext == ".cuh" {
			s.mu.Lock()
			found := false
			for _, inc := range s.allowedIncludes {
				if inc == name {
					found = true
					break
				}
			}
			if !found {
				s.allowedIncludes = append(s.allowedIncludes, name)
			}
			s.mu.Unlock()
		}
	}
	return nil
}

// RegisterSlot registers a kernel slot with its baseline source and locked CUDA signatures.
func (s *Store) RegisterSlot(name, path, source string) (*SlotInfo, error) {
	if err := ValidateSlotName(name); err != nil {
		return nil, err
	}
	sigs, err := ExtractCUDASignatures(source)
	if err != nil {
		return nil, fmt.Errorf("devloop: parse signatures for slot %q: %w", name, err)
	}
	sha := sha256Hex(source)

	s.mu.Lock()
	defer s.mu.Unlock()
	slot := &SlotInfo{
		Name:           name,
		Path:           path,
		Signatures:     sigs,
		SourceSHA256:   sha,
		BaselineSource: source,
		CurrentSource:  source,
	}
	s.slots[name] = slot
	return cloneSlotInfo(slot), nil
}

// ListSlots returns a sorted snapshot of all registered kernel slots.
func (s *Store) ListSlots() []SlotInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	names := make([]string, 0, len(s.slots))
	for name := range s.slots {
		names = append(names, name)
	}
	sort.Strings(names)
	out := make([]SlotInfo, 0, len(names))
	for _, name := range names {
		out = append(out, *cloneSlotInfo(s.slots[name]))
	}
	return out
}

// GetSlot returns a snapshot of a single registered slot (by canonical name or source file alias).
func (s *Store) GetSlot(name string) (*SlotInfo, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	slot, _, ok := s.resolveSlotLocked(name)
	if !ok {
		return nil, false
	}
	return cloneSlotInfo(slot), true
}

func (s *Store) resolveSlotLocked(name string) (*SlotInfo, string, bool) {
	if slot, ok := s.slots[name]; ok {
		return slot, name, true
	}
	if canonical, ok := s.slotAliases[name]; ok {
		if slot, exists := s.slots[canonical]; exists {
			return slot, canonical, true
		}
	}
	return nil, "", false
}

func (s *Store) syncRegistriesLocked(slot *SlotInfo) {
	if slot == nil {
		return
	}
	for _, reg := range s.registries {
		reg.syncSlotFromStoreLocked(slot)
	}
}

func (s *Store) markRegistriesCompiledLocked(slotName, sourceSHA string, at time.Time) {
	for _, reg := range s.registries {
		reg.markCompiledLocked(slotName, sourceSHA, at)
	}
}

// StatusSnapshot returns an observe-tier overview of the Store.
func (s *Store) StatusSnapshot() StoreStatus {
	s.mu.Lock()
	latestGen := s.nextGen
	slotCount := len(s.slots)
	receiptCount := len(s.receipts)
	s.mu.Unlock()

	return StoreStatus{
		RunID:            s.runID,
		PodTier:          s.tierPolicy.Tier(),
		LatestGeneration: latestGen,
		SlotCount:        slotCount,
		ReceiptCount:     receiptCount,
		ActiveAgents:     s.bus.ActiveAgents(),
	}
}

// SubmitEdit enforces Layer 4/5 guards and compare-and-swap on ExpectedGeneration,
// writes the source atomically to WatchDir (when configured), records a monotonic
// generation and audit receipt, emits an SSE event, and auto-attaches to any open
// session attempt for req.Actor.
func (s *Store) SubmitEdit(ctx context.Context, req SubmitRequest) (*GenerationRecord, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	transport := req.Transport
	if transport == "" {
		transport = TransportLoopback
	}
	effTier := EffectiveTier(s.tierPolicy.Tier(), transport)
	if !effTier.Valid() || effTier.Rank() < TierKernel.Rank() {
		return nil, fmt.Errorf("%w: need %q, have %q (transport=%q)", ErrTierInsufficient, TierKernel, effTier, transport)
	}
	if err := ValidateCompilerFlags(req.Flags); err != nil {
		return nil, err
	}
	if req.ExpectedGeneration < NoCAS {
		return nil, fmt.Errorf("%w: expected_generation %d must be >= %d", ErrConflict, req.ExpectedGeneration, NoCAS)
	}

	actor := strings.TrimSpace(req.Actor)
	if actor == "" {
		actor = "anonymous"
	}

	s.mu.Lock()
	allowedInc := append([]string(nil), s.allowedIncludes...)
	slot, resolvedName, ok := s.resolveSlotLocked(req.Slot)
	if !ok {
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: %q", ErrSlotNotFound, req.Slot)
	}
	baseline := slot.BaselineSource
	s.mu.Unlock()

	if err := ValidateKernelSource(req.Slot, req.Source, allowedInc, s.maxSourceBytes); err != nil {
		return nil, err
	}
	if err := VerifySignatureLock(baseline, req.Source); err != nil {
		return nil, err
	}

	startTime := time.Now().UTC()

	s.mu.Lock()
	slot, resolvedName, ok = s.resolveSlotLocked(resolvedName)
	if !ok {
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: %q", ErrSlotNotFound, req.Slot)
	}

	// Compare-and-swap check (ExpectedGeneration == 0 checks baseline gen 0; use NoCAS for unconditional).
	if req.ExpectedGeneration != NoCAS && req.ExpectedGeneration != slot.CurrentGeneration {
		genID := s.allocGenLocked()
		recID := s.allocReceiptIDLocked()
		now := time.Now().UTC()
		sha := sha256Hex(req.Source)
		dur := now.Sub(startTime).Milliseconds()

		gen := &GenerationRecord{
			GenerationID:     genID,
			Slot:             resolvedName,
			Actor:            actor,
			Transport:        transport,
			Tier:             effTier,
			Operation:        OpConflict,
			Status:           StatusConflict,
			SourceSHA256:     sha,
			ParentGeneration: slot.CurrentGeneration,
			ReceiptID:        recID,
			StartedAt:        startTime,
			EndedAt:          now,
			DurationMS:       dur,
		}
		s.generations[genID] = gen
		s.genOrder = append(s.genOrder, genID)

		receipt := Receipt{
			RunID:               s.runID,
			GenerationID:        genID,
			ServingGenerationID: slot.ServingGeneration,
			ReceiptID:           recID,
			Actor:               actor,
			Transport:           transport,
			Tier:                effTier,
			Operation:           OpConflict,
			Slot:                resolvedName,
			SourceSHA256:        sha,
			Status:              StatusConflict,
			StartedAt:           startTime,
			EndedAt:             now,
			DurationMS:          dur,
		}
		recErr := s.appendReceiptLocked(receipt)
		currentGen := slot.CurrentGeneration
		s.mu.Unlock()

		s.bus.Publish(Event{
			Type:         EventConflict,
			Actor:        actor,
			Slot:         resolvedName,
			GenerationID: genID,
			Data: map[string]any{
				"expected_generation": req.ExpectedGeneration,
				"current_generation":  currentGen,
				"receipt_id":          recID,
			},
		})
		ce := &ConflictError{
			Slot:               resolvedName,
			Actor:              actor,
			ExpectedGeneration: req.ExpectedGeneration,
			CurrentGeneration:  currentGen,
			GenerationID:       genID,
			ReceiptID:          recID,
		}
		if recErr != nil {
			return nil, errors.Join(ce, fmt.Errorf("devloop: persist conflict receipt: %w", recErr))
		}
		return nil, ce
	}

	genID := s.allocGenLocked()
	recID := s.allocReceiptIDLocked()
	prevGen := slot.CurrentGeneration
	prevSource := slot.CurrentSource
	diff := UnifiedDiff(prevSource, req.Source, resolvedName)
	sha := sha256Hex(req.Source)
	now := time.Now().UTC()
	dur := now.Sub(startTime).Milliseconds()

	receipt := Receipt{
		RunID:               s.runID,
		GenerationID:        genID,
		ServingGenerationID: slot.ServingGeneration,
		ReceiptID:           recID,
		Actor:               actor,
		Transport:           transport,
		Tier:                effTier,
		Operation:           OpSubmitKernel,
		Slot:                resolvedName,
		SourceSHA256:        sha,
		Status:              StatusPending,
		StartedAt:           startTime,
		EndedAt:             now,
		DurationMS:          dur,
	}

	// CAS succeeded: write atomically to watchDir if configured.
	var targetPath string
	if s.watchDir != "" {
		targetPath = filepath.Join(s.watchDir, resolvedName)
		if err := atomicWriteFile(targetPath, []byte(req.Source), 0o644); err != nil {
			s.mu.Unlock()
			return nil, fmt.Errorf("devloop: write slot %q: %w", resolvedName, err)
		}
	}
	if err := s.appendReceiptLocked(receipt); err != nil {
		if targetPath != "" {
			_ = atomicWriteFile(targetPath, []byte(prevSource), 0o644)
		}
		s.mu.Unlock()
		return nil, fmt.Errorf("devloop: persist audit receipt: %w", err)
	}
	if targetPath != "" {
		slot.Path = targetPath
	}

	gen := &GenerationRecord{
		GenerationID:     genID,
		Slot:             resolvedName,
		Actor:            actor,
		Transport:        transport,
		Tier:             effTier,
		Operation:        OpSubmitKernel,
		Status:           StatusPending,
		Source:           req.Source,
		SourceSHA256:     sha,
		ParentGeneration: prevGen,
		UnifiedDiff:      diff,
		ReceiptID:        recID,
		StartedAt:        startTime,
		EndedAt:          now,
		DurationMS:       dur,
	}
	s.generations[genID] = gen
	s.genOrder = append(s.genOrder, genID)

	slot.CurrentGeneration = genID
	slot.CurrentSource = req.Source
	slot.SourceSHA256 = sha
	slot.History = append(slot.History, GenerationSummary{
		GenerationID: genID,
		Status:       StatusPending,
		Actor:        actor,
		SourceSHA256: sha,
		StartedAt:    startTime,
		EndedAt:      now,
		DurationMS:   dur,
	})
	s.syncRegistriesLocked(slot)

	sessEv := s.attachGenerationToOpenAttemptLocked(actor, gen)
	genCopy := cloneGenerationRecord(gen)
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:         EventEditSubmitted,
		Actor:        actor,
		Slot:         resolvedName,
		GenerationID: genID,
		Data: map[string]any{
			"source_sha256":     sha,
			"parent_generation": prevGen,
			"receipt_id":        recID,
			"intent":            s.sanitize(req.Intent),
		},
	})
	if sessEv != nil {
		s.bus.Publish(*sessEv)
	}
	return genCopy, nil
}

// RecordCompileResult updates a generation with compilation results, emits compile_ok or
// compile_error on the SSE bus, appends a terminal receipt, and updates any linked session attempt.
// A compile error never alters the slot's serving_generation_id.
func (s *Store) RecordCompileResult(genID int64, ok bool, compilerLog, ptxDiff, sassDiff string, durationMS int64) (*GenerationRecord, error) {
	sanitizedLog := s.sanitize(compilerLog)
	sanitizedPTX := s.sanitize(ptxDiff)
	sanitizedSASS := s.sanitize(sassDiff)

	s.mu.Lock()
	gen, exists := s.generations[genID]
	if !exists {
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: %d", ErrGenerationNotFound, genID)
	}
	slot := s.slots[gen.Slot]
	now := time.Now().UTC()
	status := StatusOK
	evType := EventCompileOK
	if !ok {
		status = StatusCompileError
		evType = EventCompileError
	}
	recID := s.allocReceiptIDLocked()
	dur := durationMS
	if dur <= 0 {
		dur = now.Sub(gen.StartedAt).Milliseconds()
	}
	servingGen := int64(0)
	if slot != nil {
		servingGen = slot.ServingGeneration
	}
	receipt := Receipt{
		RunID:               s.runID,
		GenerationID:        genID,
		ServingGenerationID: servingGen,
		ReceiptID:           recID,
		Actor:               gen.Actor,
		Transport:           gen.Transport,
		Tier:                gen.Tier,
		Operation:           OpCompile,
		Slot:                gen.Slot,
		SourceSHA256:        gen.SourceSHA256,
		Status:              status,
		StartedAt:           gen.StartedAt,
		EndedAt:             now,
		DurationMS:          dur,
	}
	if err := s.appendReceiptLocked(receipt); err != nil {
		s.mu.Unlock()
		return nil, fmt.Errorf("devloop: persist compile receipt: %w", err)
	}

	gen.Status = status
	gen.CompilerLog = sanitizedLog
	if sanitizedPTX != "" {
		gen.PTXDiff = sanitizedPTX
	}
	if sanitizedSASS != "" {
		gen.SASSDiff = sanitizedSASS
	}
	gen.EndedAt = now
	gen.DurationMS = dur
	gen.ReceiptID = recID

	s.updateSlotHistoryLocked(slot, gen)
	if ok && gen.SourceSHA256 != "" {
		s.markRegistriesCompiledLocked(gen.Slot, gen.SourceSHA256, now)
	}
	sessEv := s.syncLinkedAttemptLocked(gen)
	genCopy := cloneGenerationRecord(gen)
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:         evType,
		Actor:        genCopy.Actor,
		Slot:         genCopy.Slot,
		GenerationID: genID,
		Data: map[string]any{
			"status":       string(status),
			"compiler_log": sanitizedLog,
			"duration_ms":  genCopy.DurationMS,
			"receipt_id":   recID,
		},
	})
	if sessEv != nil {
		s.bus.Publish(*sessEv)
	}
	return genCopy, nil
}

// RecordPatched marks genID as actively serving on its slot, appends a receipt, and emits patched.
func (s *Store) RecordPatched(genID int64, durationMS int64) (*GenerationRecord, error) {
	s.mu.Lock()
	gen, exists := s.generations[genID]
	if !exists {
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: %d", ErrGenerationNotFound, genID)
	}
	slot := s.slots[gen.Slot]
	now := time.Now().UTC()
	recID := s.allocReceiptIDLocked()
	dur := gen.DurationMS
	if durationMS > 0 {
		dur = durationMS
	}
	receipt := Receipt{
		RunID:               s.runID,
		GenerationID:        genID,
		ServingGenerationID: genID,
		ReceiptID:           recID,
		Actor:               gen.Actor,
		Transport:           gen.Transport,
		Tier:                gen.Tier,
		Operation:           OpPatch,
		Slot:                gen.Slot,
		SourceSHA256:        gen.SourceSHA256,
		Status:              StatusOK,
		StartedAt:           gen.StartedAt,
		EndedAt:             now,
		DurationMS:          dur,
	}
	if err := s.appendReceiptLocked(receipt); err != nil {
		s.mu.Unlock()
		return nil, fmt.Errorf("devloop: persist patch receipt: %w", err)
	}

	gen.Status = StatusOK
	gen.EndedAt = now
	gen.DurationMS = dur
	gen.ReceiptID = recID
	if slot != nil {
		slot.ServingGeneration = genID
		s.updateSlotHistoryLocked(slot, gen)
		s.syncRegistriesLocked(slot)
	}
	sessEv := s.syncLinkedAttemptLocked(gen)
	genCopy := cloneGenerationRecord(gen)
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:         EventPatched,
		Actor:        genCopy.Actor,
		Slot:         genCopy.Slot,
		GenerationID: genID,
		Data: map[string]any{
			"serving_generation_id": genID,
			"source_sha256":         genCopy.SourceSHA256,
			"duration_ms":           genCopy.DurationMS,
			"receipt_id":            recID,
		},
	})
	if sessEv != nil {
		s.bus.Publish(*sessEv)
	}
	return genCopy, nil
}

// RecordParity records correctness gate results for genID, appends a receipt, and emits parity.
func (s *Store) RecordParity(genID int64, parity ParityResult, durationMS int64) (*GenerationRecord, error) {
	parity.Details = s.sanitize(parity.Details)

	s.mu.Lock()
	gen, exists := s.generations[genID]
	if !exists {
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: %d", ErrGenerationNotFound, genID)
	}
	slot := s.slots[gen.Slot]
	now := time.Now().UTC()
	recID := s.allocReceiptIDLocked()
	nextStatus := gen.Status
	if !parity.Passed {
		nextStatus = StatusParityFailed
	} else if gen.Status == StatusPending || gen.Status == StatusCompiling {
		nextStatus = StatusOK
	}
	dur := gen.DurationMS
	if durationMS > 0 {
		dur = durationMS
	}
	servingGen := int64(0)
	if slot != nil {
		servingGen = slot.ServingGeneration
	}
	receipt := Receipt{
		RunID:               s.runID,
		GenerationID:        genID,
		ServingGenerationID: servingGen,
		ReceiptID:           recID,
		Actor:               gen.Actor,
		Transport:           gen.Transport,
		Tier:                gen.Tier,
		Operation:           OpParity,
		Slot:                gen.Slot,
		SourceSHA256:        gen.SourceSHA256,
		Status:              nextStatus,
		StartedAt:           gen.StartedAt,
		EndedAt:             now,
		DurationMS:          dur,
	}
	if err := s.appendReceiptLocked(receipt); err != nil {
		s.mu.Unlock()
		return nil, fmt.Errorf("devloop: persist parity receipt: %w", err)
	}

	pCopy := parity
	gen.Parity = &pCopy
	gen.Status = nextStatus
	gen.EndedAt = now
	gen.DurationMS = dur
	gen.ReceiptID = recID
	s.updateSlotHistoryLocked(slot, gen)

	sessEv := s.syncLinkedAttemptLocked(gen)
	genCopy := cloneGenerationRecord(gen)
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:         EventParity,
		Actor:        genCopy.Actor,
		Slot:         genCopy.Slot,
		GenerationID: genID,
		Data: map[string]any{
			"passed":     parity.Passed,
			"max_error":  parity.MaxError,
			"matched":    parity.Matched,
			"attempted":  parity.Attempted,
			"receipt_id": recID,
		},
	})
	if sessEv != nil {
		s.bus.Publish(*sessEv)
	}
	return genCopy, nil
}

// RecordProfile records performance metrics for genID, computing diff_prev_ms against the
// previous profiled generation on the same slot if not already supplied.
func (s *Store) RecordProfile(genID int64, profile ProfileResult, durationMS int64) (*GenerationRecord, error) {
	profile.Summary = s.sanitize(profile.Summary)

	s.mu.Lock()
	gen, exists := s.generations[genID]
	if !exists {
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: %d", ErrGenerationNotFound, genID)
	}
	slot := s.slots[gen.Slot]

	if profile.DiffPrevMS == nil {
		for i := len(s.genOrder) - 1; i >= 0; i-- {
			prevID := s.genOrder[i]
			if prevID >= genID {
				continue
			}
			prev := s.generations[prevID]
			if prev != nil && prev.Slot == gen.Slot && prev.Profile != nil {
				diff := profile.P50MS - prev.Profile.P50MS
				profile.DiffPrevMS = &diff
				break
			}
		}
	}

	now := time.Now().UTC()
	recID := s.allocReceiptIDLocked()
	dur := gen.DurationMS
	if durationMS > 0 {
		dur = durationMS
	}
	servingGen := int64(0)
	if slot != nil {
		servingGen = slot.ServingGeneration
	}
	receipt := Receipt{
		RunID:               s.runID,
		GenerationID:        genID,
		ServingGenerationID: servingGen,
		ReceiptID:           recID,
		Actor:               gen.Actor,
		Transport:           gen.Transport,
		Tier:                gen.Tier,
		Operation:           OpProfile,
		Slot:                gen.Slot,
		SourceSHA256:        gen.SourceSHA256,
		Status:              gen.Status,
		StartedAt:           gen.StartedAt,
		EndedAt:             now,
		DurationMS:          dur,
	}
	if err := s.appendReceiptLocked(receipt); err != nil {
		s.mu.Unlock()
		return nil, fmt.Errorf("devloop: persist profile receipt: %w", err)
	}

	profCopy := profile
	gen.Profile = &profCopy
	gen.EndedAt = now
	gen.DurationMS = dur
	gen.ReceiptID = recID
	s.updateSlotHistoryLocked(slot, gen)

	sessEv := s.syncLinkedAttemptLocked(gen)
	genCopy := cloneGenerationRecord(gen)
	s.mu.Unlock()

	data := map[string]any{
		"p50_ms":     profile.P50MS,
		"gb_s":       profile.GBS,
		"regs":       profile.Regs,
		"receipt_id": recID,
	}
	if profile.DiffPrevMS != nil {
		data["diff_prev_ms"] = *profile.DiffPrevMS
	}
	s.bus.Publish(Event{
		Type:         EventProfile,
		Actor:        genCopy.Actor,
		Slot:         genCopy.Slot,
		GenerationID: genID,
		Data:         data,
	})
	if sessEv != nil {
		s.bus.Publish(*sessEv)
	}
	return genCopy, nil
}

// Revert restores a kernel slot to TargetGeneration (0 = baseline), allocating a new monotonic
// generation_id, writing a receipt with restored_generation_id, and emitting a reverted SSE event.
func (s *Store) Revert(ctx context.Context, req RevertRequest) (*GenerationRecord, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	transport := req.Transport
	if transport == "" {
		transport = TransportLoopback
	}
	effTier := EffectiveTier(s.tierPolicy.Tier(), transport)
	if !effTier.Valid() || effTier.Rank() < TierKernel.Rank() {
		return nil, fmt.Errorf("%w: need %q, have %q", ErrTierInsufficient, TierKernel, effTier)
	}
	if req.ExpectedGeneration < NoCAS {
		return nil, fmt.Errorf("%w: expected_generation %d must be >= %d", ErrConflict, req.ExpectedGeneration, NoCAS)
	}
	actor := strings.TrimSpace(req.Actor)
	if actor == "" {
		actor = "anonymous"
	}
	startTime := time.Now().UTC()

	s.mu.Lock()
	slot, resolvedName, ok := s.resolveSlotLocked(req.Slot)
	if !ok {
		s.mu.Unlock()
		return nil, fmt.Errorf("%w: %q", ErrSlotNotFound, req.Slot)
	}

	if req.ExpectedGeneration != NoCAS && req.ExpectedGeneration != slot.CurrentGeneration {
		genID := s.allocGenLocked()
		recID := s.allocReceiptIDLocked()
		now := time.Now().UTC()
		cur := slot.CurrentGeneration
		receipt := Receipt{
			RunID:               s.runID,
			GenerationID:        genID,
			ServingGenerationID: slot.ServingGeneration,
			ReceiptID:           recID,
			Actor:               actor,
			Transport:           transport,
			Tier:                effTier,
			Operation:           OpConflict,
			Slot:                resolvedName,
			Status:              StatusConflict,
			StartedAt:           startTime,
			EndedAt:             now,
			DurationMS:          now.Sub(startTime).Milliseconds(),
		}
		recErr := s.appendReceiptLocked(receipt)
		s.mu.Unlock()

		s.bus.Publish(Event{
			Type:         EventConflict,
			Actor:        actor,
			Slot:         resolvedName,
			GenerationID: genID,
			Data: map[string]any{
				"expected_generation": req.ExpectedGeneration,
				"current_generation":  cur,
				"receipt_id":          recID,
			},
		})
		ce := &ConflictError{
			Slot:               resolvedName,
			Actor:              actor,
			ExpectedGeneration: req.ExpectedGeneration,
			CurrentGeneration:  cur,
			GenerationID:       genID,
			ReceiptID:          recID,
		}
		if recErr != nil {
			return nil, errors.Join(ce, fmt.Errorf("devloop: persist conflict receipt: %w", recErr))
		}
		return nil, ce
	}

	var restoredSource string
	if req.TargetGeneration == 0 {
		restoredSource = slot.BaselineSource
	} else {
		targetGen, exists := s.generations[req.TargetGeneration]
		if !exists || targetGen.Slot != resolvedName || targetGen.Source == "" {
			s.mu.Unlock()
			return nil, fmt.Errorf("%w: target generation %d for slot %q", ErrGenerationNotFound, req.TargetGeneration, resolvedName)
		}
		restoredSource = targetGen.Source
	}

	genID := s.allocGenLocked()
	recID := s.allocReceiptIDLocked()
	prevGen := slot.CurrentGeneration
	prevSource := slot.CurrentSource
	diff := UnifiedDiff(prevSource, restoredSource, resolvedName)
	sha := sha256Hex(restoredSource)
	now := time.Now().UTC()
	dur := now.Sub(startTime).Milliseconds()

	receipt := Receipt{
		RunID:                s.runID,
		GenerationID:         genID,
		ServingGenerationID:  genID,
		ReceiptID:            recID,
		Actor:                actor,
		Transport:            transport,
		Tier:                 effTier,
		Operation:            OpRevert,
		Slot:                 resolvedName,
		SourceSHA256:         sha,
		RestoredGenerationID: req.TargetGeneration,
		Status:               StatusReverted,
		StartedAt:            startTime,
		EndedAt:              now,
		DurationMS:           dur,
	}

	var targetPath string
	if s.watchDir != "" {
		targetPath = filepath.Join(s.watchDir, resolvedName)
		if err := atomicWriteFile(targetPath, []byte(restoredSource), 0o644); err != nil {
			s.mu.Unlock()
			return nil, fmt.Errorf("devloop: write reverted slot %q: %w", resolvedName, err)
		}
	}
	if err := s.appendReceiptLocked(receipt); err != nil {
		if targetPath != "" {
			_ = atomicWriteFile(targetPath, []byte(prevSource), 0o644)
		}
		s.mu.Unlock()
		return nil, fmt.Errorf("devloop: persist revert receipt: %w", err)
	}
	if targetPath != "" {
		slot.Path = targetPath
	}

	gen := &GenerationRecord{
		GenerationID:       genID,
		Slot:               resolvedName,
		Actor:              actor,
		Transport:          transport,
		Tier:               effTier,
		Operation:          OpRevert,
		Status:             StatusReverted,
		Source:             restoredSource,
		SourceSHA256:       sha,
		ParentGeneration:   prevGen,
		RestoredGeneration: req.TargetGeneration,
		UnifiedDiff:        diff,
		ReceiptID:          recID,
		StartedAt:          startTime,
		EndedAt:            now,
		DurationMS:         dur,
	}
	s.generations[genID] = gen
	s.genOrder = append(s.genOrder, genID)

	slot.CurrentGeneration = genID
	slot.ServingGeneration = genID
	slot.CurrentSource = restoredSource
	slot.SourceSHA256 = sha
	slot.History = append(slot.History, GenerationSummary{
		GenerationID: genID,
		Status:       StatusReverted,
		Actor:        actor,
		SourceSHA256: sha,
		StartedAt:    startTime,
		EndedAt:      now,
		DurationMS:   dur,
	})
	s.syncRegistriesLocked(slot)

	sessEv := s.attachGenerationToOpenAttemptLocked(actor, gen)
	genCopy := cloneGenerationRecord(gen)
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:         EventReverted,
		Actor:        actor,
		Slot:         resolvedName,
		GenerationID: genID,
		Data: map[string]any{
			"restored_generation_id": req.TargetGeneration,
			"serving_generation_id":  genID,
			"source_sha256":          sha,
			"receipt_id":             recID,
		},
	})
	if sessEv != nil {
		s.bus.Publish(*sessEv)
	}
	return genCopy, nil
}

// GetGeneration returns a copy of the GenerationRecord for id.
func (s *Store) GetGeneration(id int64) (*GenerationRecord, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	gen, ok := s.generations[id]
	if !ok {
		return nil, false
	}
	return cloneGenerationRecord(gen), true
}

// ListGenerations returns recent generations (optionally filtered by slot).
func (s *Store) ListGenerations(slot string, limit int) []GenerationRecord {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []GenerationRecord
	for _, id := range s.genOrder {
		gen := s.generations[id]
		if slot != "" && gen.Slot != slot {
			continue
		}
		out = append(out, *cloneGenerationRecord(gen))
	}
	if limit > 0 && len(out) > limit {
		out = out[len(out)-limit:]
	}
	return out
}

// Receipts returns up to limit most recent audit receipts.
func (s *Store) Receipts(limit int) []Receipt {
	s.mu.Lock()
	defer s.mu.Unlock()
	if limit <= 0 || limit >= len(s.receipts) {
		out := make([]Receipt, len(s.receipts))
		copy(out, s.receipts)
		return out
	}
	start := len(s.receipts) - limit
	out := make([]Receipt, limit)
	copy(out, s.receipts[start:])
	return out
}

func (s *Store) allocGenLocked() int64 {
	s.nextGen++
	return s.nextGen
}

func (s *Store) allocReceiptIDLocked() string {
	s.nextReceipt++
	return fmt.Sprintf("rcpt-%s-%06d", s.runID, s.nextReceipt)
}

func (s *Store) sanitize(raw string) string {
	if s.tokens != nil {
		raw = s.tokens.Redact(raw)
	}
	return SanitizeLog(raw, s.maxLogBytes)
}

func (s *Store) appendReceiptLocked(r Receipt) error {
	// Defense-in-depth: scrub token from actor/slot strings if somehow present.
	if s.tokens != nil {
		r.Actor = s.tokens.Redact(r.Actor)
		r.Slot = s.tokens.Redact(r.Slot)
	}
	if s.stateDir != "" {
		line, err := json.Marshal(r)
		if err != nil {
			return err
		}
		if s.tokens != nil {
			line = []byte(s.tokens.Redact(string(line)))
		}
		line = append(line, '\n')
		receiptPath := filepath.Join(s.stateDir, "receipts.jsonl")
		f, err := os.OpenFile(receiptPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
		if err != nil {
			return err
		}
		_, writeErr := f.Write(line)
		closeErr := f.Close()
		if writeErr != nil {
			return writeErr
		}
		if closeErr != nil {
			return closeErr
		}
	}
	s.receipts = append(s.receipts, r)
	return nil
}

func (s *Store) updateSlotHistoryLocked(slot *SlotInfo, gen *GenerationRecord) {
	if slot == nil || gen == nil {
		return
	}
	for i := len(slot.History) - 1; i >= 0; i-- {
		if slot.History[i].GenerationID == gen.GenerationID {
			slot.History[i].Status = gen.Status
			slot.History[i].EndedAt = gen.EndedAt
			slot.History[i].DurationMS = gen.DurationMS
			if gen.Profile != nil {
				v := gen.Profile.P50MS
				slot.History[i].P50MS = &v
			}
			if gen.Parity != nil {
				v := gen.Parity.Passed
				slot.History[i].ParityPass = &v
			}
			return
		}
	}
}

func sha256Hex(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func generateID(prefix string) string {
	b := make([]byte, 4)
	_, _ = rand.Read(b)
	return fmt.Sprintf("%s-%s-%s", prefix, time.Now().UTC().Format("20060102-150405"), hex.EncodeToString(b))
}

func atomicWriteFile(path string, data []byte, perm os.FileMode) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".devloop-tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Chmod(perm); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

func cloneEvent(ev Event) Event {
	cp := ev
	cp.Data = cloneMap(ev.Data)
	return cp
}

func cloneMap(m map[string]any) map[string]any {
	if len(m) == 0 {
		return nil
	}
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = cloneValue(v)
	}
	return out
}

func cloneValue(v any) any {
	switch tv := v.(type) {
	case map[string]any:
		return cloneMap(tv)
	case map[string]string:
		if tv == nil {
			return nil
		}
		cp := make(map[string]string, len(tv))
		for k, val := range tv {
			cp[k] = val
		}
		return cp
	case []string:
		if tv == nil {
			return nil
		}
		cp := make([]string, len(tv))
		copy(cp, tv)
		return cp
	case []any:
		if tv == nil {
			return nil
		}
		cp := make([]any, len(tv))
		for i, elem := range tv {
			cp[i] = cloneValue(elem)
		}
		return cp
	default:
		return v
	}
}

func cloneSlotInfo(slot *SlotInfo) *SlotInfo {
	if slot == nil {
		return nil
	}
	cp := *slot
	if len(slot.Signatures) > 0 {
		cp.Signatures = make([]KernelSignature, len(slot.Signatures))
		for i, sig := range slot.Signatures {
			sigCopy := sig
			if len(sig.Params) > 0 {
				sigCopy.Params = append([]KernelParam(nil), sig.Params...)
			}
			cp.Signatures[i] = sigCopy
		}
	}
	if len(slot.History) > 0 {
		cp.History = append([]GenerationSummary(nil), slot.History...)
	}
	return &cp
}

func cloneGenerationRecord(g *GenerationRecord) *GenerationRecord {
	if g == nil {
		return nil
	}
	cp := *g
	if g.Parity != nil {
		p := *g.Parity
		cp.Parity = &p
	}
	if g.Profile != nil {
		p := *g.Profile
		if g.Profile.DiffPrevMS != nil {
			d := *g.Profile.DiffPrevMS
			p.DiffPrevMS = &d
		}
		cp.Profile = &p
	}
	return &cp
}

// ---------------------------------------------------------------------------
// Pure-Go Unified Diff Generation & Application
// ---------------------------------------------------------------------------

// UnifiedDiff produces a standard unified diff between oldText and newText for name.
func UnifiedDiff(oldText, newText, name string) string {
	if oldText == newText {
		return ""
	}
	a := splitLinesKeep(oldText)
	b := splitLinesKeep(newText)

	ops := diffLines(a, b)
	const ctxLines = 3
	type hunk struct {
		oldStart, oldCount int
		newStart, newCount int
		lines              []string
	}

	var hunks []hunk
	n := len(ops)
	oldLine, newLine := 1, 1
	oldPos := make([]int, n+1)
	newPos := make([]int, n+1)
	for i, op := range ops {
		oldPos[i] = oldLine
		newPos[i] = newLine
		switch op.kind {
		case ' ':
			oldLine++
			newLine++
		case '-':
			oldLine++
		case '+':
			newLine++
		}
	}
	oldPos[n] = oldLine
	newPos[n] = newLine

	i := 0
	for i < n {
		if ops[i].kind == ' ' {
			i++
			continue
		}
		start := max(0, i-ctxLines)
		end := i
		for end < n {
			if ops[end].kind != ' ' {
				end++
				continue
			}
			run := end
			for run < n && ops[run].kind == ' ' {
				run++
			}
			if run == n || run-end > 2*ctxLines {
				end = min(n, end+ctxLines)
				break
			}
			end = run
		}

		h := hunk{
			oldStart: oldPos[start],
			newStart: newPos[start],
		}
		for k := start; k < end; k++ {
			op := ops[k]
			switch op.kind {
			case ' ':
				h.oldCount++
				h.newCount++
			case '-':
				h.oldCount++
			case '+':
				h.newCount++
			}
			h.lines = append(h.lines, string(op.kind)+strings.TrimSuffix(op.line, "\n"))
		}
		if h.oldCount == 0 {
			h.oldStart = max(0, h.oldStart-1)
		}
		if h.newCount == 0 {
			h.newStart = max(0, h.newStart-1)
		}
		hunks = append(hunks, h)
		i = end
	}

	if len(hunks) == 0 {
		return ""
	}
	var out strings.Builder
	fmt.Fprintf(&out, "--- a/%s\n+++ b/%s\n", name, name)
	for _, h := range hunks {
		fmt.Fprintf(&out, "@@ -%d,%d +%d,%d @@\n", h.oldStart, h.oldCount, h.newStart, h.newCount)
		for _, l := range h.lines {
			out.WriteString(l)
			out.WriteByte('\n')
		}
	}
	return out.String()
}

type diffOp struct {
	kind byte
	line string
}

func diffLines(a, b []string) []diffOp {
	prefix := 0
	for prefix < len(a) && prefix < len(b) && a[prefix] == b[prefix] {
		prefix++
	}
	suffix := 0
	for suffix < len(a)-prefix && suffix < len(b)-prefix && a[len(a)-1-suffix] == b[len(b)-1-suffix] {
		suffix++
	}

	var ops []diffOp
	for i := 0; i < prefix; i++ {
		ops = append(ops, diffOp{kind: ' ', line: a[i]})
	}

	am := a[prefix : len(a)-suffix]
	bm := b[prefix : len(b)-suffix]

	if len(am)*len(bm) > 4_000_000 {
		for _, l := range am {
			ops = append(ops, diffOp{kind: '-', line: l})
		}
		for _, l := range bm {
			ops = append(ops, diffOp{kind: '+', line: l})
		}
	} else {
		m, n := len(am), len(bm)
		dp := make([][]int, m+1)
		for i := range dp {
			dp[i] = make([]int, n+1)
		}
		for i := m - 1; i >= 0; i-- {
			for j := n - 1; j >= 0; j-- {
				if am[i] == bm[j] {
					dp[i][j] = dp[i+1][j+1] + 1
				} else if dp[i+1][j] >= dp[i][j+1] {
					dp[i][j] = dp[i+1][j]
				} else {
					dp[i][j] = dp[i][j+1]
				}
			}
		}
		i, j := 0, 0
		for i < m && j < n {
			if am[i] == bm[j] {
				ops = append(ops, diffOp{kind: ' ', line: am[i]})
				i++
				j++
			} else if dp[i+1][j] >= dp[i][j+1] {
				ops = append(ops, diffOp{kind: '-', line: am[i]})
				i++
			} else {
				ops = append(ops, diffOp{kind: '+', line: bm[j]})
				j++
			}
		}
		for i < m {
			ops = append(ops, diffOp{kind: '-', line: am[i]})
			i++
		}
		for j < n {
			ops = append(ops, diffOp{kind: '+', line: bm[j]})
			j++
		}
	}

	for i := len(a) - suffix; i < len(a); i++ {
		ops = append(ops, diffOp{kind: ' ', line: a[i]})
	}
	return ops
}

func splitLinesKeep(s string) []string {
	if s == "" {
		return nil
	}
	parts := strings.Split(s, "\n")
	if len(parts) > 0 && parts[len(parts)-1] == "" {
		parts = parts[:len(parts)-1]
	}
	out := make([]string, len(parts))
	for i, p := range parts {
		out[i] = p + "\n"
	}
	return out
}

// ApplyUnifiedDiff applies a unified diff produced by UnifiedDiff onto baseText.
func ApplyUnifiedDiff(baseText, diffText string) (string, error) {
	if strings.TrimSpace(diffText) == "" {
		return baseText, nil
	}
	baseLines := splitLinesNoNL(baseText)
	diffLines := strings.Split(strings.ReplaceAll(diffText, "\r\n", "\n"), "\n")

	var out []string
	srcIdx := 0

	for i := 0; i < len(diffLines); {
		line := diffLines[i]
		if strings.HasPrefix(line, "--- ") || strings.HasPrefix(line, "+++ ") || line == "" {
			i++
			continue
		}
		if !strings.HasPrefix(line, "@@ ") {
			return "", fmt.Errorf("devloop: unexpected diff header line %q", line)
		}
		oldStart, _, err := parseHunkHeader(line)
		if err != nil {
			return "", err
		}
		targetIdx := max(0, oldStart-1)
		if targetIdx < srcIdx || targetIdx > len(baseLines) {
			return "", fmt.Errorf("devloop: hunk start %d out of range (cursor=%d, len=%d)", oldStart, srcIdx, len(baseLines))
		}
		out = append(out, baseLines[srcIdx:targetIdx]...)
		srcIdx = targetIdx
		i++

		for i < len(diffLines) {
			hl := diffLines[i]
			if strings.HasPrefix(hl, "@@ ") || strings.HasPrefix(hl, "--- ") || strings.HasPrefix(hl, "+++ ") {
				break
			}
			if hl == "" {
				i++
				continue
			}
			prefix := hl[0]
			body := hl[1:]
			switch prefix {
			case ' ':
				if srcIdx >= len(baseLines) || baseLines[srcIdx] != body {
					return "", fmt.Errorf("devloop: context mismatch at line %d", srcIdx+1)
				}
				out = append(out, baseLines[srcIdx])
				srcIdx++
			case '-':
				if srcIdx >= len(baseLines) || baseLines[srcIdx] != body {
					return "", fmt.Errorf("devloop: delete mismatch at line %d", srcIdx+1)
				}
				srcIdx++
			case '+':
				out = append(out, body)
			case '\\':
				// "\ No newline at end of file"
			default:
				return "", fmt.Errorf("devloop: invalid hunk line %q", hl)
			}
			i++
		}
	}

	out = append(out, baseLines[srcIdx:]...)
	if len(out) == 0 {
		return "", nil
	}
	res := strings.Join(out, "\n")
	if strings.HasSuffix(baseText, "\n") || baseText == "" {
		res += "\n"
	}
	return res, nil
}

func splitLinesNoNL(s string) []string {
	if s == "" {
		return nil
	}
	s = strings.TrimSuffix(s, "\n")
	return strings.Split(s, "\n")
}

func parseHunkHeader(header string) (int, int, error) {
	fields := strings.Fields(header)
	if len(fields) < 3 || !strings.HasPrefix(fields[1], "-") {
		return 0, 0, fmt.Errorf("devloop: malformed hunk header %q", header)
	}
	oldSpec := strings.TrimPrefix(fields[1], "-")
	parts := strings.Split(oldSpec, ",")
	start, err := strconv.Atoi(parts[0])
	if err != nil {
		return 0, 0, fmt.Errorf("devloop: malformed hunk start in %q: %w", header, err)
	}
	count := 1
	if len(parts) == 2 {
		count, err = strconv.Atoi(parts[1])
		if err != nil {
			return 0, 0, fmt.Errorf("devloop: malformed hunk count in %q: %w", header, err)
		}
	}
	return start, count, nil
}
