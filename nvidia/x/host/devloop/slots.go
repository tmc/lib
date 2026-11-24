package devloop

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	// DefaultMaxSharedMemBytes is the default dynamic shared memory per block cap (228 KiB).
	DefaultMaxSharedMemBytes uint32 = 228 * 1024

	// DefaultMaxBlockThreads is the CUDA architectural cap on threads per block.
	DefaultMaxBlockThreads uint32 = 1024

	// DefaultWarpSize is the CUDA warp width.
	DefaultWarpSize uint32 = 32

	// DefaultMinRegsPerThread is the minimum explicit NVRTC/PTX register cap when non-zero.
	DefaultMinRegsPerThread = 16

	// DefaultMaxRegsPerThread is the architectural maximum registers per thread.
	DefaultMaxRegsPerThread = 255
)

var (
	// ErrInvalidLaunchConfig is returned when a SlotLaunchConfig violates geometry or hardware bounds.
	ErrInvalidLaunchConfig = errors.New("devloop: invalid slot launch config")

	// ErrInvalidSlotSpec is returned when a SlotSpec or SlotEditRequest is malformed.
	ErrInvalidSlotSpec = errors.New("devloop: invalid kernel slot spec")
)

// SlotLaunchConfig holds editable CUDA kernel launch geometry and execution knobs.
// Caller-supplied compiler flags are never part of SlotLaunchConfig (enforced by Layer 5).
type SlotLaunchConfig struct {
	Grid          [3]uint32 `json:"grid"`
	Block         [3]uint32 `json:"block"`
	SharedMem     uint32    `json:"shared_mem"`
	PDL           bool      `json:"pdl"`
	MaxRegs       int       `json:"max_regs"`
	WarpsPerBlock int       `json:"warps_per_block"`
}

// Digest returns the deterministic SHA-256 hex digest of the launch configuration.
func (c SlotLaunchConfig) Digest() string {
	b, _ := json.Marshal(c)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// SlotLaunchBounds defines strict hardware and per-slot safety bounds for SlotLaunchConfig.
type SlotLaunchBounds struct {
	MaxGrid             [3]uint32 `json:"max_grid"`
	MinBlockThreads     uint32    `json:"min_block_threads"`
	MaxBlockThreads     uint32    `json:"max_block_threads"`
	MaxBlockDims        [3]uint32 `json:"max_block_dims"`
	RequireWarpMultiple bool      `json:"require_warp_multiple"`
	MaxSharedMemBytes   uint32    `json:"max_shared_mem_bytes"`
	MinRegs             int       `json:"min_regs"`
	MaxRegs             int       `json:"max_regs"`
	AllowPDL            *bool     `json:"allow_pdl,omitempty"`
}

// DefaultLaunchBounds returns architectural launch configuration bounds.
func DefaultLaunchBounds() SlotLaunchBounds {
	allowPDL := true
	return SlotLaunchBounds{
		MaxGrid:             [3]uint32{2147483647, 65535, 65535},
		MinBlockThreads:     1,
		MaxBlockThreads:     DefaultMaxBlockThreads,
		MaxBlockDims:        [3]uint32{1024, 1024, 64},
		RequireWarpMultiple: true,
		MaxSharedMemBytes:   DefaultMaxSharedMemBytes,
		MinRegs:             DefaultMinRegsPerThread,
		MaxRegs:             DefaultMaxRegsPerThread,
		AllowPDL:            &allowPDL,
	}
}

func normalizeLaunchBounds(b SlotLaunchBounds) SlotLaunchBounds {
	def := DefaultLaunchBounds()
	for i := 0; i < 3; i++ {
		if b.MaxGrid[i] == 0 {
			b.MaxGrid[i] = def.MaxGrid[i]
		}
		if b.MaxBlockDims[i] == 0 {
			b.MaxBlockDims[i] = def.MaxBlockDims[i]
		}
	}
	if b.MinBlockThreads == 0 {
		b.MinBlockThreads = 1
	}
	if b.MaxBlockThreads == 0 || b.MaxBlockThreads > DefaultMaxBlockThreads {
		b.MaxBlockThreads = DefaultMaxBlockThreads
	}
	if b.MaxSharedMemBytes == 0 {
		b.MaxSharedMemBytes = DefaultMaxSharedMemBytes
	}
	if b.MinRegs == 0 {
		b.MinRegs = DefaultMinRegsPerThread
	}
	if b.MaxRegs == 0 || b.MaxRegs > DefaultMaxRegsPerThread {
		b.MaxRegs = DefaultMaxRegsPerThread
	}
	return b
}

// ValidateLaunchConfig enforces strict geometry, warp-multiple, shared-memory,
// register-cap, and PDL bounds on cfg.
func ValidateLaunchConfig(cfg SlotLaunchConfig, bounds SlotLaunchBounds) error {
	b := normalizeLaunchBounds(bounds)
	if b.MinBlockThreads > b.MaxBlockThreads {
		return fmt.Errorf("%w: invalid bounds min_block_threads %d > max_block_threads %d",
			ErrInvalidLaunchConfig, b.MinBlockThreads, b.MaxBlockThreads)
	}
	if b.MinRegs < 1 || b.MinRegs > b.MaxRegs {
		return fmt.Errorf("%w: invalid register bounds [%d..%d]", ErrInvalidLaunchConfig, b.MinRegs, b.MaxRegs)
	}

	axes := [3]string{"x", "y", "z"}
	for i := 0; i < 3; i++ {
		if cfg.Grid[i] == 0 {
			return fmt.Errorf("%w: grid.%s must be > 0", ErrInvalidLaunchConfig, axes[i])
		}
		if cfg.Grid[i] > b.MaxGrid[i] {
			return fmt.Errorf("%w: grid.%s=%d exceeds max %d", ErrInvalidLaunchConfig, axes[i], cfg.Grid[i], b.MaxGrid[i])
		}
		if cfg.Block[i] == 0 {
			return fmt.Errorf("%w: block.%s must be > 0", ErrInvalidLaunchConfig, axes[i])
		}
		if cfg.Block[i] > b.MaxBlockDims[i] {
			return fmt.Errorf("%w: block.%s=%d exceeds max %d", ErrInvalidLaunchConfig, axes[i], cfg.Block[i], b.MaxBlockDims[i])
		}
	}

	totalThreads := uint64(cfg.Block[0]) * uint64(cfg.Block[1]) * uint64(cfg.Block[2])
	if totalThreads < uint64(b.MinBlockThreads) || totalThreads > uint64(b.MaxBlockThreads) {
		return fmt.Errorf("%w: total block threads %d outside [%d..%d]",
			ErrInvalidLaunchConfig, totalThreads, b.MinBlockThreads, b.MaxBlockThreads)
	}
	if b.RequireWarpMultiple && totalThreads%uint64(DefaultWarpSize) != 0 {
		return fmt.Errorf("%w: total block threads %d must be a multiple of warp size %d",
			ErrInvalidLaunchConfig, totalThreads, DefaultWarpSize)
	}

	if cfg.WarpsPerBlock < 0 {
		return fmt.Errorf("%w: warps_per_block=%d must be >= 0", ErrInvalidLaunchConfig, cfg.WarpsPerBlock)
	}
	if cfg.WarpsPerBlock > 0 {
		if uint64(cfg.WarpsPerBlock)*uint64(DefaultWarpSize) != totalThreads {
			return fmt.Errorf("%w: warps_per_block=%d (%d threads) does not match block threads %d",
				ErrInvalidLaunchConfig, cfg.WarpsPerBlock, uint64(cfg.WarpsPerBlock)*uint64(DefaultWarpSize), totalThreads)
		}
	}

	if cfg.SharedMem > b.MaxSharedMemBytes {
		return fmt.Errorf("%w: shared_mem=%d exceeds max %d bytes",
			ErrInvalidLaunchConfig, cfg.SharedMem, b.MaxSharedMemBytes)
	}

	if cfg.MaxRegs < 0 {
		return fmt.Errorf("%w: max_regs=%d must be 0 or in [%d..%d]",
			ErrInvalidLaunchConfig, cfg.MaxRegs, b.MinRegs, b.MaxRegs)
	}
	if cfg.MaxRegs != 0 && (cfg.MaxRegs < b.MinRegs || cfg.MaxRegs > b.MaxRegs) {
		return fmt.Errorf("%w: max_regs=%d outside 0 or [%d..%d]",
			ErrInvalidLaunchConfig, cfg.MaxRegs, b.MinRegs, b.MaxRegs)
	}

	if b.AllowPDL != nil && !*b.AllowPDL && cfg.PDL {
		return fmt.Errorf("%w: pdl is disabled for this slot", ErrInvalidLaunchConfig)
	}

	return nil
}

// CaptureShape records a workload shape extracted from a profiler capture.
// HeldOut distinguishes scorer-only held-out shapes from dev iteration shapes.
type CaptureShape struct {
	Name          string  `json:"name"`
	Batch         int     `json:"batch"`
	SeqLen        int     `json:"seq_len"`
	Hidden        int     `json:"hidden"`
	Intermediate  int     `json:"intermediate,omitempty"`
	TopK          int     `json:"top_k,omitempty"`
	Experts       int     `json:"experts,omitempty"`
	HeadDim       int     `json:"head_dim,omitempty"`
	CapturedUS    float64 `json:"captured_us,omitempty"`
	CaptureDigest string  `json:"capture_digest,omitempty"`
	HeldOut       bool    `json:"held_out"`
}

// ReferenceSpec binds a kernel slot to its golden reference implementation and parity tolerances.
type ReferenceSpec struct {
	Script       string  `json:"script"`
	OpName       string  `json:"op_name"`
	GoldenPath   string  `json:"golden_path,omitempty"`
	GoldenSHA256 string  `json:"golden_sha256,omitempty"`
	MaxAbsTol    float64 `json:"max_abs_tol"`
	RMSTol       float64 `json:"rms_tol,omitempty"`
	ExactIndices bool    `json:"exact_indices"`
}

// SlotSpec is the canonical model-agnostic kernel slot descriptor for fast GPU hot-reload iteration.
type SlotSpec struct {
	Name               string           `json:"name"`
	Model              string           `json:"model"`
	KernelClass        string           `json:"kernel_class"`
	SourceFile         string           `json:"source_file"`
	Entry              string           `json:"entry"`
	FixedSignature     string           `json:"fixed_signature"`
	LaunchConfig       SlotLaunchConfig `json:"launch_config"`
	LaunchBounds       SlotLaunchBounds `json:"launch_bounds"`
	Reference          ReferenceSpec    `json:"reference"`
	Shapes             []CaptureShape   `json:"shapes"`
	CurrentGeneration  int64            `json:"current_generation"`
	ServingGeneration  int64            `json:"serving_generation"`
	SourceSHA256       string           `json:"source_sha256"`
	LaunchConfigSHA256 string           `json:"launch_config_sha256"`
	BaselineSource     string           `json:"baseline_source,omitempty"`
	CurrentSource      string           `json:"current_source,omitempty"`
	UpdatedAt          time.Time        `json:"updated_at"`
}

// DevShapes returns a copy of non-held-out capture shapes for fast iteration.
func (s SlotSpec) DevShapes() []CaptureShape {
	var out []CaptureShape
	for _, sh := range s.Shapes {
		if !sh.HeldOut {
			out = append(out, sh)
		}
	}
	return out
}

// HeldOutShapes returns a copy of held-out capture shapes reserved for scorer parity.
func (s SlotSpec) HeldOutShapes() []CaptureShape {
	var out []CaptureShape
	for _, sh := range s.Shapes {
		if sh.HeldOut {
			out = append(out, sh)
		}
	}
	return out
}

// SlotEditRequest submits a source and/or launch-config edit to a registered kernel slot.
type SlotEditRequest struct {
	Slot               string            `json:"slot"`
	Source             string            `json:"source,omitempty"`
	LaunchConfig       *SlotLaunchConfig `json:"launch_config,omitempty"`
	ExpectedGeneration int64             `json:"expected_generation,omitempty"`
	Actor              string            `json:"actor,omitempty"`
	Transport          Transport         `json:"transport,omitempty"`
	Flags              []string          `json:"flags,omitempty"`
	Intent             string            `json:"intent,omitempty"`
	ActsOn             []string          `json:"acts_on,omitempty"`
}

// SlotEditResult reports the outcome of a validated SubmitSlotEdit call.
type SlotEditResult struct {
	GenerationID       int64            `json:"generation_id"`
	Slot               string           `json:"slot"`
	Model              string           `json:"model"`
	KernelClass        string           `json:"kernel_class"`
	SourceFile         string           `json:"source_file"`
	Actor              string           `json:"actor"`
	Status             Status           `json:"status"`
	SourceSHA256       string           `json:"source_sha256"`
	LaunchConfig       SlotLaunchConfig `json:"launch_config"`
	LaunchConfigSHA256 string           `json:"launch_config_sha256"`
	RecompileSkipped   bool             `json:"recompile_skipped"`
	GraphPatchOnly     bool             `json:"graph_patch_only"`
	CacheHit           bool             `json:"cache_hit"`
	UnifiedDiff        string           `json:"unified_diff,omitempty"`
	ReceiptID          string           `json:"receipt_id"`
	ActsOn             []string         `json:"acts_on,omitempty"`
	CurrentGeneration  int64            `json:"current_generation"`
	ServingGeneration  int64            `json:"serving_generation"`
	StartedAt          time.Time        `json:"started_at"`
	EndedAt            time.Time        `json:"ended_at"`
	DurationMS         int64            `json:"duration_ms"`
}

// SlotEditReceipt is the Layer 7 audit receipt recorded for every slot edit or CAS conflict.
// It never contains tokens, raw CUDA source, or secrets.
type SlotEditReceipt struct {
	RunID               string    `json:"run_id"`
	GenerationID        int64     `json:"generation_id"`
	ServingGenerationID int64     `json:"serving_generation_id"`
	ReceiptID           string    `json:"receipt_id"`
	Actor               string    `json:"actor"`
	Transport           Transport `json:"transport"`
	Tier                Tier      `json:"tier"`
	Operation           Operation `json:"operation"`
	Slot                string    `json:"slot"`
	Model               string    `json:"model"`
	KernelClass         string    `json:"kernel_class"`
	SourceSHA256        string    `json:"source_sha256"`
	LaunchConfigSHA256  string    `json:"launch_config_sha256"`
	RecompileSkipped    bool      `json:"recompile_skipped"`
	GraphPatchOnly      bool      `json:"graph_patch_only"`
	ActsOn              []string  `json:"acts_on,omitempty"`
	Status              Status    `json:"status"`
	StartedAt           time.Time `json:"started_at"`
	EndedAt             time.Time `json:"ended_at"`
	DurationMS          int64     `json:"duration_ms"`
}

// slotLaunchDiskPayload is written atomically to <watchDir>/<slot>.launch.json for the
// warm NVRTC recompile / CUDA graph-node patch loop.
type slotLaunchDiskPayload struct {
	Slot               string           `json:"slot"`
	Model              string           `json:"model"`
	KernelClass        string           `json:"kernel_class"`
	SourceFile         string           `json:"source_file"`
	Entry              string           `json:"entry"`
	GenerationID       int64            `json:"generation_id"`
	SourceSHA256       string           `json:"source_sha256"`
	LaunchConfigSHA256 string           `json:"launch_config_sha256"`
	RecompileSkipped   bool             `json:"recompile_skipped"`
	GraphPatchOnly     bool             `json:"graph_patch_only"`
	LaunchConfig       SlotLaunchConfig `json:"launch_config"`
	UpdatedAt          time.Time        `json:"updated_at"`
}

// SlotRegistryConfig configures a model-agnostic kernel SlotRegistry.
type SlotRegistryConfig struct {
	Store           *Store
	SlotsDir        string
	WatchDir        string
	StateDir        string
	PodTier         Tier
	AllowedIncludes []string
	MaxSourceBytes  int
	Tokens          *TokenStore
}

type slotCompileCacheEntry struct {
	SourceSHA256 string
	CachedAt     time.Time
}

// SlotRegistry manages kernel slots loaded from *.slot.json + .cu descriptors or
// registered programmatically via RegisterSlot, validates source & launch edits,
// maintains a warm source/launch-config hash cache so launch-config-only tweaks skip
// NVRTC recompilation, and integrates with Store for CAS, receipts, SSE, and sessions.
type SlotRegistry struct {
	mu              sync.Mutex
	store           *Store
	runID           string
	slotsDir        string
	watchDir        string
	stateDir        string
	tierPolicy      *TierPolicy
	allowedIncludes []string
	maxSourceBytes  int
	tokens          *TokenStore
	bus             *EventBus

	nextGen      int64
	nextReceipt  int64
	slots        map[string]*SlotSpec
	bySourceFile map[string]string
	compileCache map[string]slotCompileCacheEntry // "slot:source_sha256" -> compiled artifact marker
	launchCache  map[string]time.Time             // "slot:source_sha256:launch_sha256" -> cached config
	receipts     []SlotEditReceipt
}

// NewSlotRegistry constructs a SlotRegistry and loads any <SlotsDir>/*.slot.json
// descriptors paired with sibling .cu files. Additional slots may be registered
// programmatically with RegisterSlot.
func NewSlotRegistry(cfg SlotRegistryConfig) (*SlotRegistry, error) {
	podTier := cfg.PodTier
	if podTier == "" && cfg.Store != nil {
		podTier = cfg.Store.PodTier()
	}
	policy, err := NewTierPolicy(podTier)
	if err != nil {
		return nil, err
	}

	watchDir := strings.TrimSpace(cfg.WatchDir)
	stateDir := strings.TrimSpace(cfg.StateDir)
	tokens := cfg.Tokens
	var bus *EventBus
	var runID string
	allowedInc := cfg.AllowedIncludes
	maxSrc := cfg.MaxSourceBytes

	if cfg.Store != nil {
		if watchDir == "" {
			watchDir = cfg.Store.watchDir
		}
		if stateDir == "" {
			stateDir = cfg.Store.stateDir
		}
		if tokens == nil {
			tokens = cfg.Store.tokens
		}
		bus = cfg.Store.Bus()
		runID = cfg.Store.RunID()
		if allowedInc == nil {
			cfg.Store.mu.Lock()
			allowedInc = append([]string(nil), cfg.Store.allowedIncludes...)
			if maxSrc <= 0 {
				maxSrc = cfg.Store.maxSourceBytes
			}
			cfg.Store.mu.Unlock()
		}
	}
	if bus == nil {
		bus = NewEventBus(512)
	}
	if runID == "" {
		runID = generateID("run")
	}
	if allowedInc == nil {
		allowedInc = append([]string(nil), DefaultAllowedIncludes...)
	}
	if maxSrc <= 0 {
		maxSrc = DefaultMaxKernelSourceBytes
	}
	if stateDir != "" {
		if err := os.MkdirAll(stateDir, 0o700); err != nil {
			return nil, fmt.Errorf("devloop: create slot state dir: %w", err)
		}
	}

	reg := &SlotRegistry{
		store:           cfg.Store,
		runID:           runID,
		slotsDir:        strings.TrimSpace(cfg.SlotsDir),
		watchDir:        watchDir,
		stateDir:        stateDir,
		tierPolicy:      policy,
		allowedIncludes: allowedInc,
		maxSourceBytes:  maxSrc,
		tokens:          tokens,
		bus:             bus,
		slots:           make(map[string]*SlotSpec),
		bySourceFile:    make(map[string]string),
		compileCache:    make(map[string]slotCompileCacheEntry),
		launchCache:     make(map[string]time.Time),
	}

	if reg.slotsDir != "" {
		if err := reg.loadDir(reg.slotsDir); err != nil {
			return nil, err
		}
	}
	return reg, nil
}

// Bus returns the EventBus used for slot SSE notifications.
func (r *SlotRegistry) Bus() *EventBus { return r.bus }

// RunID returns the immutable run_id associated with this SlotRegistry.
func (r *SlotRegistry) RunID() string { return r.runID }

// loadDir scans dir for *.slot.json descriptors paired with sibling .cu files.
func (r *SlotRegistry) loadDir(dir string) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("devloop: scan slots dir %q: %w", dir, err)
	}
	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Name() < entries[j].Name()
	})
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".slot.json") {
			continue
		}
		metaPath := filepath.Join(dir, entry.Name())
		raw, err := os.ReadFile(metaPath)
		if err != nil {
			return fmt.Errorf("devloop: read slot spec %q: %w", entry.Name(), err)
		}
		var spec SlotSpec
		if err := json.Unmarshal(raw, &spec); err != nil {
			return fmt.Errorf("devloop: decode slot spec %q: %w", entry.Name(), err)
		}
		if spec.Name == "" {
			spec.Name = strings.TrimSuffix(entry.Name(), ".slot.json")
		}
		if spec.SourceFile == "" {
			spec.SourceFile = spec.Name + ".cu"
		}
		if err := ValidateSlotName(spec.SourceFile); err != nil {
			return fmt.Errorf("devloop: invalid source_file in %q: %w", entry.Name(), err)
		}
		if spec.BaselineSource == "" && spec.CurrentSource == "" {
			cuPath := filepath.Join(dir, spec.SourceFile)
			cuBytes, err := os.ReadFile(cuPath)
			if err != nil {
				return fmt.Errorf("devloop: read slot source %q for %q: %w", spec.SourceFile, spec.Name, err)
			}
			spec.BaselineSource = string(cuBytes)
			spec.CurrentSource = string(cuBytes)
		}
		if err := r.RegisterSlot(spec); err != nil {
			return fmt.Errorf("devloop: load slot %q: %w", spec.Name, err)
		}
	}
	return nil
}

// RegisterSlot validates and registers a canonical SlotSpec in the registry.
func (r *SlotRegistry) RegisterSlot(spec SlotSpec) error {
	if err := ValidateSlotName(spec.Name); err != nil {
		return fmt.Errorf("%w: %v", ErrInvalidSlotSpec, err)
	}
	spec.Model = strings.TrimSpace(spec.Model)
	spec.KernelClass = strings.TrimSpace(spec.KernelClass)
	spec.Entry = strings.TrimSpace(spec.Entry)
	if spec.Model == "" {
		return fmt.Errorf("%w: slot %q missing model", ErrInvalidSlotSpec, spec.Name)
	}
	if spec.KernelClass == "" {
		return fmt.Errorf("%w: slot %q missing kernel_class", ErrInvalidSlotSpec, spec.Name)
	}
	if spec.SourceFile == "" {
		spec.SourceFile = spec.Name + ".cu"
	}
	if err := ValidateSlotName(spec.SourceFile); err != nil {
		return fmt.Errorf("%w: slot %q invalid source_file: %v", ErrInvalidSlotSpec, spec.Name, err)
	}
	if spec.Entry == "" {
		return fmt.Errorf("%w: slot %q missing entry kernel name", ErrInvalidSlotSpec, spec.Name)
	}
	if spec.Reference.Script != "" {
		if err := ValidateSafeRelPath(spec.Reference.Script); err != nil {
			return fmt.Errorf("%w: slot %q invalid reference script: %v", ErrInvalidSlotSpec, spec.Name, err)
		}
	}
	if spec.Reference.GoldenPath != "" {
		if err := ValidateSafeRelPath(spec.Reference.GoldenPath); err != nil {
			return fmt.Errorf("%w: slot %q invalid golden path: %v", ErrInvalidSlotSpec, spec.Name, err)
		}
	}

	if spec.BaselineSource == "" {
		spec.BaselineSource = spec.CurrentSource
	}
	if spec.CurrentSource == "" {
		spec.CurrentSource = spec.BaselineSource
	}
	if err := ValidateKernelSource(spec.SourceFile, spec.BaselineSource, r.allowedIncludes, r.maxSourceBytes); err != nil {
		return err
	}
	if spec.CurrentSource != spec.BaselineSource {
		if err := ValidateKernelSource(spec.SourceFile, spec.CurrentSource, r.allowedIncludes, r.maxSourceBytes); err != nil {
			return err
		}
		if err := VerifySignatureLock(spec.BaselineSource, spec.CurrentSource); err != nil {
			return err
		}
	}

	sigs, err := ExtractCUDASignatures(spec.BaselineSource)
	if err != nil {
		return fmt.Errorf("devloop: extract signatures for slot %q: %w", spec.Name, err)
	}
	entrySig, ok := findKernelSignature(sigs, spec.Entry)
	if !ok {
		return fmt.Errorf("%w: entry kernel %q not found in slot %q", ErrSignatureMismatch, spec.Entry, spec.Name)
	}
	if strings.TrimSpace(spec.FixedSignature) == "" {
		spec.FixedSignature = entrySig.Canonical
	} else {
		expectedCanonical := strings.TrimSpace(spec.FixedSignature)
		if expectedCanonical != entrySig.Canonical {
			parsedFixed, parseErr := ExtractCUDASignatures(expectedCanonical + " {}")
			if parseErr != nil || len(parsedFixed) != 1 || parsedFixed[0].Canonical != entrySig.Canonical {
				return fmt.Errorf("%w: slot %q fixed_signature %q does not match source signature %q",
					ErrSignatureMismatch, spec.Name, expectedCanonical, entrySig.Canonical)
			}
			spec.FixedSignature = entrySig.Canonical
		}
	}

	spec.LaunchBounds = normalizeLaunchBounds(spec.LaunchBounds)
	if err := ValidateLaunchConfig(spec.LaunchConfig, spec.LaunchBounds); err != nil {
		return err
	}

	now := time.Now().UTC()
	if spec.UpdatedAt.IsZero() {
		spec.UpdatedAt = now
	} else {
		spec.UpdatedAt = spec.UpdatedAt.UTC()
	}
	spec.SourceSHA256 = sha256Hex(spec.CurrentSource)
	spec.LaunchConfigSHA256 = spec.LaunchConfig.Digest()

	cp := cloneSlotSpec(&spec)

	r.mu.Lock()
	r.slots[cp.Name] = cp
	r.bySourceFile[cp.SourceFile] = cp.Name
	// Seed warm cache with baseline source & launch config so launch-config-only tweaks
	// immediately skip NVRTC recompilation.
	r.compileCache[compileCacheKey(cp.Name, cp.SourceSHA256)] = slotCompileCacheEntry{
		SourceSHA256: cp.SourceSHA256,
		CachedAt:     now,
	}
	r.launchCache[launchCacheKey(cp.Name, cp.SourceSHA256, cp.LaunchConfigSHA256)] = now
	r.mu.Unlock()

	return nil
}

// ListSlots returns sorted deep copies of all registered slots, optionally filtered by model.
func (r *SlotRegistry) ListSlots(model string) []SlotSpec {
	filter := strings.ToLower(strings.TrimSpace(model))
	r.mu.Lock()
	defer r.mu.Unlock()

	names := make([]string, 0, len(r.slots))
	for name, spec := range r.slots {
		if filter != "" && strings.ToLower(spec.Model) != filter {
			continue
		}
		names = append(names, name)
	}
	sort.Strings(names)
	out := make([]SlotSpec, 0, len(names))
	for _, name := range names {
		out = append(out, *cloneSlotSpec(r.slots[name]))
	}
	return out
}

// GetSlot returns a deep copy of a registered slot by canonical slot name (or unique source_file).
func (r *SlotRegistry) GetSlot(name string) (*SlotSpec, bool) {
	name = strings.TrimSpace(name)
	if name == "" {
		return nil, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if spec, ok := r.slots[name]; ok {
		return cloneSlotSpec(spec), true
	}
	if canonical, ok := r.bySourceFile[name]; ok {
		if spec, exists := r.slots[canonical]; exists {
			return cloneSlotSpec(spec), true
		}
	}
	return nil, false
}

// Models returns the sorted unique list of model identifiers registered in the registry.
func (r *SlotRegistry) Models() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	seen := make(map[string]struct{}, len(r.slots))
	for _, spec := range r.slots {
		seen[spec.Model] = struct{}{}
	}
	out := make([]string, 0, len(seen))
	for m := range seen {
		out = append(out, m)
	}
	sort.Strings(out)
	return out
}

// Receipts returns up to limit most recent slot edit receipts.
func (r *SlotRegistry) Receipts(limit int) []SlotEditReceipt {
	r.mu.Lock()
	defer r.mu.Unlock()
	if limit <= 0 || limit >= len(r.receipts) {
		out := make([]SlotEditReceipt, len(r.receipts))
		for i, rc := range r.receipts {
			out[i] = cloneSlotEditReceipt(rc)
		}
		return out
	}
	start := len(r.receipts) - limit
	out := make([]SlotEditReceipt, limit)
	for i, rc := range r.receipts[start:] {
		out[i] = cloneSlotEditReceipt(rc)
	}
	return out
}

// SubmitSlotEdit validates and applies a source and/or launch_config edit to a registered slot.
// It enforces:
//   - Layer 2/4 effective tier >= kernel
//   - ValidateCompilerFlags (zero caller compiler flags)
//   - ValidateLaunchConfig (geometry, warp-multiple, shared memory, register bounds, PDL)
//   - ValidateKernelSource (#include allowlist, size cap, null-byte guard)
//   - VerifySignatureLock (exact CUDA signature lock against baseline & fixed entry)
//   - Compare-and-swap on ExpectedGeneration (emitting conflict SSE event on mismatch)
//   - Warm source/launch-config hash cache (launch-config-only tweaks skip NVRTC recompile)
//   - Atomic writes into watchDir, monotonic generation allocation, receipt recording,
//     edit_submitted SSE publication, and attachment to any open session attempt.
func (r *SlotRegistry) SubmitSlotEdit(ctx context.Context, req SlotEditRequest) (*SlotEditResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	transport := req.Transport
	if transport == "" {
		transport = TransportLoopback
	}
	effTier := EffectiveTier(r.tierPolicy.Tier(), transport)
	if !effTier.Valid() || effTier.Rank() < TierKernel.Rank() {
		return nil, fmt.Errorf("%w: need %q, have %q (transport=%q)", ErrTierInsufficient, TierKernel, effTier, transport)
	}
	if err := ValidateCompilerFlags(req.Flags); err != nil {
		return nil, err
	}
	if req.ExpectedGeneration < 0 {
		return nil, fmt.Errorf("%w: expected_generation must be >= 0", ErrInvalidSlotSpec)
	}

	slotName := strings.TrimSpace(req.Slot)
	if err := ValidateSlotName(slotName); err != nil {
		return nil, err
	}
	if req.Source == "" && req.LaunchConfig == nil {
		return nil, fmt.Errorf("%w: edit must provide source and/or launch_config", ErrInvalidSlotSpec)
	}

	actor := strings.TrimSpace(req.Actor)
	if actor == "" {
		actor = "anonymous"
	}
	var cleanActsOn []string
	for _, fid := range req.ActsOn {
		fid = strings.TrimSpace(fid)
		if fid != "" {
			cleanActsOn = append(cleanActsOn, r.sanitize(fid))
		}
	}

	// Snapshot baseline metadata for validation outside the lock.
	r.mu.Lock()
	resolvedName := slotName
	spec, ok := r.slots[resolvedName]
	if !ok {
		if canonical, mapped := r.bySourceFile[resolvedName]; mapped {
			resolvedName = canonical
			spec, ok = r.slots[resolvedName]
		}
	}
	if !ok {
		r.mu.Unlock()
		return nil, fmt.Errorf("%w: %q", ErrSlotNotFound, slotName)
	}
	baselineSource := spec.BaselineSource
	sourceFile := spec.SourceFile
	entryName := spec.Entry
	fixedSig := spec.FixedSignature
	bounds := spec.LaunchBounds
	r.mu.Unlock()

	if req.LaunchConfig != nil {
		if err := ValidateLaunchConfig(*req.LaunchConfig, bounds); err != nil {
			return nil, err
		}
	}
	if req.Source != "" {
		if err := ValidateKernelSource(sourceFile, req.Source, r.allowedIncludes, r.maxSourceBytes); err != nil {
			return nil, err
		}
		if err := VerifySignatureLock(baselineSource, req.Source); err != nil {
			return nil, err
		}
		candSigs, err := ExtractCUDASignatures(req.Source)
		if err != nil {
			return nil, fmt.Errorf("%w: %v", ErrSignatureMismatch, err)
		}
		entrySig, found := findKernelSignature(candSigs, entryName)
		if !found || entrySig.Canonical != fixedSig {
			return nil, fmt.Errorf("%w: entry %q signature mismatch (locked=%q)", ErrSignatureMismatch, entryName, fixedSig)
		}
	}

	startTime := time.Now().UTC()

	r.mu.Lock()
	spec, ok = r.slots[resolvedName]
	if !ok {
		r.mu.Unlock()
		return nil, fmt.Errorf("%w: %q", ErrSlotNotFound, slotName)
	}

	nextSource := spec.CurrentSource
	if req.Source != "" {
		nextSource = req.Source
	}
	nextLaunch := spec.LaunchConfig
	if req.LaunchConfig != nil {
		nextLaunch = *req.LaunchConfig
	}
	if err := ValidateLaunchConfig(nextLaunch, spec.LaunchBounds); err != nil {
		r.mu.Unlock()
		return nil, err
	}

	nextSourceSHA := sha256Hex(nextSource)
	nextLaunchSHA := nextLaunch.Digest()

	// Compare-and-swap check on ExpectedGeneration.
	if req.ExpectedGeneration > 0 && req.ExpectedGeneration != spec.CurrentGeneration {
		now := time.Now().UTC()
		dur := now.Sub(startTime).Milliseconds()
		currentGen := spec.CurrentGeneration
		servingGen := spec.ServingGeneration
		model := spec.Model
		kernelClass := spec.KernelClass

		genID, recID := r.allocIDsLocked()
		slotReceipt := SlotEditReceipt{
			RunID:               r.runID,
			GenerationID:        genID,
			ServingGenerationID: servingGen,
			ReceiptID:           recID,
			Actor:               actor,
			Transport:           transport,
			Tier:                effTier,
			Operation:           OpConflict,
			Slot:                spec.Name,
			Model:               model,
			KernelClass:         kernelClass,
			SourceSHA256:        nextSourceSHA,
			LaunchConfigSHA256:  nextLaunchSHA,
			ActsOn:              append([]string(nil), cleanActsOn...),
			Status:              StatusConflict,
			StartedAt:           startTime,
			EndedAt:             now,
			DurationMS:          dur,
		}
		_ = r.appendSlotReceiptLocked(slotReceipt)
		if r.store != nil {
			r.recordConflictInStoreLocked(genID, recID, spec.Name, actor, transport, effTier, nextSourceSHA, currentGen, servingGen, startTime, now, dur)
		}
		r.mu.Unlock()

		r.bus.Publish(Event{
			Type:         EventConflict,
			Actor:        actor,
			Slot:         spec.Name,
			GenerationID: genID,
			Data: map[string]any{
				"model":               model,
				"kernel_class":        kernelClass,
				"expected_generation": req.ExpectedGeneration,
				"current_generation":  currentGen,
				"receipt_id":          recID,
			},
		})
		return nil, &ConflictError{
			Slot:               spec.Name,
			Actor:              actor,
			ExpectedGeneration: req.ExpectedGeneration,
			CurrentGeneration:  currentGen,
			GenerationID:       genID,
			ReceiptID:          recID,
		}
	}

	// Warm NVRTC compile / CUDA graph-patch cache check.
	// If source_sha256 is already compiled for this slot, launch-config-only tweaks
	// (or reverts to a previously compiled source) skip NVRTC recompilation entirely.
	_, sourceCached := r.compileCache[compileCacheKey(spec.Name, nextSourceSHA)]
	_, fullCached := r.launchCache[launchCacheKey(spec.Name, nextSourceSHA, nextLaunchSHA)]
	sourceChanged := nextSourceSHA != spec.SourceSHA256
	launchChanged := nextLaunchSHA != spec.LaunchConfigSHA256
	recompileSkipped := sourceCached
	graphPatchOnly := recompileSkipped && (launchChanged || !sourceChanged)

	prevGen := spec.CurrentGeneration
	prevSource := spec.CurrentSource
	diff := UnifiedDiff(prevSource, nextSource, spec.SourceFile)

	genID, recID := r.allocIDsLocked()
	now := time.Now().UTC()

	// Write source and launch_config atomically into watchDir when configured.
	if r.watchDir != "" {
		cuPath := filepath.Join(r.watchDir, spec.SourceFile)
		needWriteCU := sourceChanged
		if !needWriteCU {
			if _, statErr := os.Stat(cuPath); errors.Is(statErr, os.ErrNotExist) {
				needWriteCU = true
			}
		}
		if needWriteCU {
			if err := atomicWriteFile(cuPath, []byte(nextSource), 0o644); err != nil {
				r.mu.Unlock()
				return nil, fmt.Errorf("devloop: write slot source %q: %w", spec.SourceFile, err)
			}
		}
		launchPath := filepath.Join(r.watchDir, spec.Name+".launch.json")
		launchBytes, err := json.MarshalIndent(slotLaunchDiskPayload{
			Slot:               spec.Name,
			Model:              spec.Model,
			KernelClass:        spec.KernelClass,
			SourceFile:         spec.SourceFile,
			Entry:              spec.Entry,
			GenerationID:       genID,
			SourceSHA256:       nextSourceSHA,
			LaunchConfigSHA256: nextLaunchSHA,
			RecompileSkipped:   recompileSkipped,
			GraphPatchOnly:     graphPatchOnly,
			LaunchConfig:       nextLaunch,
			UpdatedAt:          now,
		}, "", "  ")
		if err != nil {
			r.mu.Unlock()
			return nil, fmt.Errorf("devloop: marshal slot launch config %q: %w", spec.Name, err)
		}
		launchBytes = append(launchBytes, '\n')
		if err := atomicWriteFile(launchPath, launchBytes, 0o644); err != nil {
			r.mu.Unlock()
			return nil, fmt.Errorf("devloop: write slot launch config %q: %w", spec.Name, err)
		}
	}

	dur := now.Sub(startTime).Milliseconds()

	spec.CurrentGeneration = genID
	spec.CurrentSource = nextSource
	spec.SourceSHA256 = nextSourceSHA
	spec.LaunchConfig = nextLaunch
	spec.LaunchConfigSHA256 = nextLaunchSHA
	spec.UpdatedAt = now

	r.compileCache[compileCacheKey(spec.Name, nextSourceSHA)] = slotCompileCacheEntry{
		SourceSHA256: nextSourceSHA,
		CachedAt:     now,
	}
	r.launchCache[launchCacheKey(spec.Name, nextSourceSHA, nextLaunchSHA)] = now

	slotReceipt := SlotEditReceipt{
		RunID:               r.runID,
		GenerationID:        genID,
		ServingGenerationID: spec.ServingGeneration,
		ReceiptID:           recID,
		Actor:               actor,
		Transport:           transport,
		Tier:                effTier,
		Operation:           OpSubmitKernel,
		Slot:                spec.Name,
		Model:               spec.Model,
		KernelClass:         spec.KernelClass,
		SourceSHA256:        nextSourceSHA,
		LaunchConfigSHA256:  nextLaunchSHA,
		RecompileSkipped:    recompileSkipped,
		GraphPatchOnly:      graphPatchOnly,
		ActsOn:              append([]string(nil), cleanActsOn...),
		Status:              StatusPending,
		StartedAt:           startTime,
		EndedAt:             now,
		DurationMS:          dur,
	}
	_ = r.appendSlotReceiptLocked(slotReceipt)

	var sessEv *Event
	if r.store != nil {
		sessEv = r.recordEditInStoreLocked(genID, recID, spec, actor, transport, effTier, prevGen, diff, recompileSkipped, graphPatchOnly, cleanActsOn, startTime, now, dur)
	}

	res := &SlotEditResult{
		GenerationID:       genID,
		Slot:               spec.Name,
		Model:              spec.Model,
		KernelClass:        spec.KernelClass,
		SourceFile:         spec.SourceFile,
		Actor:              actor,
		Status:             StatusPending,
		SourceSHA256:       nextSourceSHA,
		LaunchConfig:       nextLaunch,
		LaunchConfigSHA256: nextLaunchSHA,
		RecompileSkipped:   recompileSkipped,
		GraphPatchOnly:     graphPatchOnly,
		CacheHit:           fullCached,
		UnifiedDiff:        diff,
		ReceiptID:          recID,
		ActsOn:             append([]string(nil), cleanActsOn...),
		CurrentGeneration:  spec.CurrentGeneration,
		ServingGeneration:  spec.ServingGeneration,
		StartedAt:          startTime,
		EndedAt:            now,
		DurationMS:         dur,
	}
	r.mu.Unlock()

	evData := map[string]any{
		"model":                res.Model,
		"kernel_class":         res.KernelClass,
		"source_file":          res.SourceFile,
		"source_sha256":        res.SourceSHA256,
		"launch_config":        res.LaunchConfig,
		"launch_config_sha256": res.LaunchConfigSHA256,
		"recompile_skipped":    res.RecompileSkipped,
		"graph_patch_only":     res.GraphPatchOnly,
		"cache_hit":            res.CacheHit,
		"parent_generation":    prevGen,
		"receipt_id":           res.ReceiptID,
		"intent":               r.sanitize(req.Intent),
	}
	if len(res.ActsOn) > 0 {
		evData["acts_on"] = append([]string(nil), res.ActsOn...)
	}
	r.bus.Publish(Event{
		Type:         EventEditSubmitted,
		Actor:        actor,
		Slot:         res.Slot,
		GenerationID: res.GenerationID,
		Data:         evData,
	})
	if sessEv != nil {
		r.bus.Publish(*sessEv)
	}
	return res, nil
}

// allocIDsLocked allocates a monotonic generation_id and receipt_id.
// Caller holds r.mu. Lock order is strictly r.mu -> r.store.mu.
func (r *SlotRegistry) allocIDsLocked() (int64, string) {
	if r.store != nil {
		r.store.mu.Lock()
		genID := r.store.allocGenLocked()
		recID := r.store.allocReceiptIDLocked()
		r.store.mu.Unlock()
		return genID, recID
	}
	r.nextGen++
	r.nextReceipt++
	return r.nextGen, fmt.Sprintf("rcpt-%s-%06d", r.runID, r.nextReceipt)
}

func (r *SlotRegistry) recordConflictInStoreLocked(
	genID int64,
	recID, slotName, actor string,
	transport Transport,
	effTier Tier,
	sourceSHA string,
	currentGen, servingGen int64,
	startTime, endTime time.Time,
	durMS int64,
) {
	r.store.mu.Lock()
	defer r.store.mu.Unlock()
	gen := &GenerationRecord{
		GenerationID:     genID,
		Slot:             slotName,
		Actor:            actor,
		Transport:        transport,
		Tier:             effTier,
		Operation:        OpConflict,
		Status:           StatusConflict,
		SourceSHA256:     sourceSHA,
		ParentGeneration: currentGen,
		ReceiptID:        recID,
		StartedAt:        startTime,
		EndedAt:          endTime,
		DurationMS:       durMS,
	}
	r.store.generations[genID] = gen
	r.store.genOrder = append(r.store.genOrder, genID)
	_ = r.store.appendReceiptLocked(Receipt{
		RunID:               r.store.runID,
		GenerationID:        genID,
		ServingGenerationID: servingGen,
		ReceiptID:           recID,
		Actor:               actor,
		Transport:           transport,
		Tier:                effTier,
		Operation:           OpConflict,
		Slot:                slotName,
		SourceSHA256:        sourceSHA,
		Status:              StatusConflict,
		StartedAt:           startTime,
		EndedAt:             endTime,
		DurationMS:          durMS,
	})
}

func (r *SlotRegistry) recordEditInStoreLocked(
	genID int64,
	recID string,
	spec *SlotSpec,
	actor string,
	transport Transport,
	effTier Tier,
	prevGen int64,
	diff string,
	recompileSkipped, graphPatchOnly bool,
	actsOn []string,
	startTime, endTime time.Time,
	durMS int64,
) *Event {
	r.store.mu.Lock()
	defer r.store.mu.Unlock()

	gen := &GenerationRecord{
		GenerationID:     genID,
		Slot:             spec.Name,
		Actor:            actor,
		Transport:        transport,
		Tier:             effTier,
		Operation:        OpSubmitKernel,
		Status:           StatusPending,
		Source:           spec.CurrentSource,
		SourceSHA256:     spec.SourceSHA256,
		ParentGeneration: prevGen,
		UnifiedDiff:      diff,
		ReceiptID:        recID,
		StartedAt:        startTime,
		EndedAt:          endTime,
		DurationMS:       durMS,
	}
	r.store.generations[genID] = gen
	r.store.genOrder = append(r.store.genOrder, genID)

	_ = r.store.appendReceiptLocked(Receipt{
		RunID:               r.store.runID,
		GenerationID:        genID,
		ServingGenerationID: spec.ServingGeneration,
		ReceiptID:           recID,
		Actor:               actor,
		Transport:           transport,
		Tier:                effTier,
		Operation:           OpSubmitKernel,
		Slot:                spec.Name,
		SourceSHA256:        spec.SourceSHA256,
		Status:              StatusPending,
		StartedAt:           startTime,
		EndedAt:             endTime,
		DurationMS:          durMS,
	})

	sessEv := r.store.attachGenerationToOpenAttemptLocked(actor, gen)
	if ref, ok := r.store.genAttempt[genID]; ok {
		if st, ok := r.store.sessions[ref.sessionID]; ok {
			if att, ok := st.attIndex[ref.attemptID]; ok && att.Result != nil {
				if att.Result.Stages == nil {
					att.Result.Stages = make(map[string]any)
				}
				att.Result.Stages["model"] = spec.Model
				att.Result.Stages["kernel_class"] = spec.KernelClass
				att.Result.Stages["launch_config_sha256"] = spec.LaunchConfigSHA256
				att.Result.Stages["recompile_skipped"] = recompileSkipped
				att.Result.Stages["graph_patch_only"] = graphPatchOnly
				if len(att.Result.ActsOn) == 0 && len(actsOn) > 0 {
					att.Result.ActsOn = append([]string(nil), actsOn...)
				}
			}
		}
	}
	return sessEv
}

func (r *SlotRegistry) appendSlotReceiptLocked(rc SlotEditReceipt) error {
	if r.tokens != nil {
		rc.Actor = r.tokens.Redact(rc.Actor)
		rc.Slot = r.tokens.Redact(rc.Slot)
		rc.Model = r.tokens.Redact(rc.Model)
		rc.KernelClass = r.tokens.Redact(rc.KernelClass)
	}
	r.receipts = append(r.receipts, rc)
	if r.stateDir == "" {
		return nil
	}
	line, err := json.Marshal(rc)
	if err != nil {
		return err
	}
	if r.tokens != nil {
		line = []byte(r.tokens.Redact(string(line)))
	}
	line = append(line, '\n')
	receiptPath := filepath.Join(r.stateDir, "slot_receipts.jsonl")
	f, err := os.OpenFile(receiptPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(line)
	return err
}

func (r *SlotRegistry) sanitize(raw string) string {
	if r.tokens != nil {
		raw = r.tokens.Redact(raw)
	}
	return SanitizeLog(raw, DefaultMaxLogBytes)
}

func compileCacheKey(slot, sourceSHA string) string {
	return slot + ":" + sourceSHA
}

func launchCacheKey(slot, sourceSHA, launchSHA string) string {
	return slot + ":" + sourceSHA + ":" + launchSHA
}

func findKernelSignature(sigs []KernelSignature, entry string) (KernelSignature, bool) {
	for _, s := range sigs {
		if s.Name == entry {
			return s, true
		}
	}
	return KernelSignature{}, false
}

func cloneSlotSpec(s *SlotSpec) *SlotSpec {
	if s == nil {
		return nil
	}
	cp := *s
	if s.LaunchBounds.AllowPDL != nil {
		v := *s.LaunchBounds.AllowPDL
		cp.LaunchBounds.AllowPDL = &v
	}
	if len(s.Shapes) > 0 {
		cp.Shapes = append([]CaptureShape(nil), s.Shapes...)
	}
	return &cp
}

func cloneSlotEditReceipt(rc SlotEditReceipt) SlotEditReceipt {
	cp := rc
	if len(rc.ActsOn) > 0 {
		cp.ActsOn = append([]string(nil), rc.ActsOn...)
	}
	return cp
}
