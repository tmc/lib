package hotreload

import (
	"fmt"
	"slices"
	"sort"
	"strings"
	"sync"
)

// FidelityLevel identifies the profiling and verification tier for a kernel
// slot evaluation.
type FidelityLevel string

const (
	// FidelityTimingCUPTI ("a") runs CUDA event timing and lightweight CUPTI
	// activity tracing for fast inner-loop iterations.
	FidelityTimingCUPTI FidelityLevel = "a"

	// FidelityPromotion ("b") adds CUPTI PC sampling, PM/IKET metrics, and
	// compute-sanitizer checks before promoting a candidate.
	FidelityPromotion FidelityLevel = "b"

	// FidelityDeepTrace ("c") adds full Perfetto trace capture and HTML
	// overview/compare artifacts for deep post-hoc analysis.
	FidelityDeepTrace FidelityLevel = "c"
)

// Valid reports whether f is one of the defined fidelity levels.
func (f FidelityLevel) Valid() bool {
	switch f {
	case FidelityTimingCUPTI, FidelityPromotion, FidelityDeepTrace:
		return true
	default:
		return false
	}
}

// Description returns a short factual summary of the fidelity level.
func (f FidelityLevel) Description() string {
	switch f {
	case FidelityTimingCUPTI:
		return "CUDA events + light CUPTI activity"
	case FidelityPromotion:
		return "CUDA events + CUPTI PC sampling + PM/IKET + compute-sanitizer"
	case FidelityDeepTrace:
		return "Perfetto trace + overview/compare HTML"
	default:
		return "unknown fidelity level"
	}
}

// Shape describes one concrete problem geometry used for training or held-out
// verification of a [KernelSlot].
type Shape struct {
	Name  string `json:"name"`
	Dims  []int  `json:"dims"`
	Elems int    `json:"elems,omitempty"`
	Note  string `json:"note,omitempty"`
}

// LaunchBounds constrains editable [LaunchConfig] parameters for a [KernelSlot].
type LaunchBounds struct {
	MaxGridDim         [3]uint32 `json:"max_grid_dim"`
	MaxBlockDim        [3]uint32 `json:"max_block_dim"`
	MaxThreadsPerBlock uint32    `json:"max_threads_per_block"`
	MaxSharedMem       uint32    `json:"max_shared_mem"`
}

// DefaultLaunchBounds returns conservative CUDA launch bounds suitable for
// sm_80+ GPUs when a slot does not specify tighter limits.
func DefaultLaunchBounds() LaunchBounds {
	return LaunchBounds{
		MaxGridDim:         [3]uint32{2147483647, 65535, 65535},
		MaxBlockDim:        [3]uint32{1024, 1024, 64},
		MaxThreadsPerBlock: 1024,
		MaxSharedMem:       48 << 10,
	}
}

// Validate checks cfg against b, rejecting zero dimensions, out-of-range grid
// or block sizes, excess threads per block, or excess dynamic shared memory.
func (b LaunchBounds) Validate(cfg LaunchConfig) error {
	for axis, dim := range cfg.GridDim {
		if dim == 0 {
			return fmt.Errorf("hotreload: grid_dim[%d] must be positive", axis)
		}
		if b.MaxGridDim[axis] > 0 && dim > b.MaxGridDim[axis] {
			return fmt.Errorf("hotreload: grid_dim[%d]=%d exceeds max %d", axis, dim, b.MaxGridDim[axis])
		}
	}
	for axis, dim := range cfg.BlockDim {
		if dim == 0 {
			return fmt.Errorf("hotreload: block_dim[%d] must be positive", axis)
		}
		if b.MaxBlockDim[axis] > 0 && dim > b.MaxBlockDim[axis] {
			return fmt.Errorf("hotreload: block_dim[%d]=%d exceeds max %d", axis, dim, b.MaxBlockDim[axis])
		}
	}
	threads := uint64(cfg.BlockDim[0]) * uint64(cfg.BlockDim[1]) * uint64(cfg.BlockDim[2])
	maxThreads := uint64(b.MaxThreadsPerBlock)
	if maxThreads == 0 {
		maxThreads = 1024
	}
	if threads > maxThreads {
		return fmt.Errorf("hotreload: block threads %d exceeds max %d", threads, maxThreads)
	}
	if b.MaxSharedMem > 0 && cfg.SharedMem > b.MaxSharedMem {
		return fmt.Errorf("hotreload: shared_mem %d exceeds max %d", cfg.SharedMem, b.MaxSharedMem)
	}
	return nil
}

// KernelSlot defines one registered optimization target with a locked kernel
// signature, editable bounded launch geometry, real training shapes, unseen
// held-out verification shapes, and a device-specific baseline.
type KernelSlot struct {
	Name                string          `json:"name"`
	Entry               string          `json:"entry"`
	Signature           string          `json:"signature"`
	ParamSizes          []uint          `json:"param_sizes,omitempty"`
	Source              string          `json:"source"`
	CompileOpts         CompileOptions  `json:"compile_opts,omitempty"`
	Launch              LaunchConfig    `json:"launch"`
	Bounds              LaunchBounds    `json:"bounds"`
	TrainShapes         []Shape         `json:"train_shapes,omitempty"`
	HeldOutShapes       []Shape         `json:"held_out_shapes,omitempty"`
	SupportedFidelities []FidelityLevel `json:"supported_fidelities,omitempty"`
	DefaultFidelity     FidelityLevel   `json:"default_fidelity,omitempty"`
	ReferenceDigest     string          `json:"reference_digest"`
	DeviceArch          string          `json:"device_arch"`
	BaselineUS          float64         `json:"baseline_us,omitempty"`
}

// AgentView returns a copy of s with HeldOutShapes cleared so autonomous agents
// cannot inspect or overfit to held-out verification shapes.
func (s KernelSlot) AgentView() KernelSlot {
	cp := cloneSlot(s)
	cp.HeldOutShapes = nil
	return cp
}

// SupportsFidelity reports whether level is enabled for this slot.
func (s KernelSlot) SupportsFidelity(level FidelityLevel) bool {
	return slices.Contains(s.SupportedFidelities, level)
}

func cloneSlot(s KernelSlot) KernelSlot {
	cp := s
	cp.ParamSizes = slices.Clone(s.ParamSizes)
	cp.Launch.ParamSizes = slices.Clone(s.Launch.ParamSizes)
	cp.CompileOpts.AllowedIncludes = slices.Clone(s.CompileOpts.AllowedIncludes)
	cp.CompileOpts.Flags = slices.Clone(s.CompileOpts.Flags)
	if len(s.TrainShapes) > 0 {
		cp.TrainShapes = make([]Shape, len(s.TrainShapes))
		for i, sh := range s.TrainShapes {
			sh.Dims = slices.Clone(sh.Dims)
			cp.TrainShapes[i] = sh
		}
	}
	if len(s.HeldOutShapes) > 0 {
		cp.HeldOutShapes = make([]Shape, len(s.HeldOutShapes))
		for i, sh := range s.HeldOutShapes {
			sh.Dims = slices.Clone(sh.Dims)
			cp.HeldOutShapes[i] = sh
		}
	}
	cp.SupportedFidelities = slices.Clone(s.SupportedFidelities)
	return cp
}

// SlotRegistry stores registered [KernelSlot] targets and validates candidate
// edits against L5 source validation, signature lock, and launch bounds.
type SlotRegistry struct {
	mu    sync.RWMutex
	slots map[string]KernelSlot
}

// NewSlotRegistry creates an empty [SlotRegistry].
func NewSlotRegistry() *SlotRegistry {
	return &SlotRegistry{
		slots: make(map[string]KernelSlot),
	}
}

// Register adds or replaces a [KernelSlot] after validating its metadata,
// bounds, fidelities, and baseline source.
func (r *SlotRegistry) Register(slot KernelSlot) error {
	if slot.Name == "" {
		return fmt.Errorf("hotreload: slot name is required")
	}
	if slot.Entry == "" {
		return fmt.Errorf("hotreload: slot %q entry is required", slot.Name)
	}
	if strings.TrimSpace(slot.Signature) == "" {
		return fmt.Errorf("hotreload: slot %q locked signature is required", slot.Name)
	}
	if slot.DeviceArch == "" {
		return fmt.Errorf("hotreload: slot %q device_arch is required", slot.Name)
	}
	for _, f := range slot.SupportedFidelities {
		if !f.Valid() {
			return fmt.Errorf("hotreload: slot %q has invalid fidelity %q", slot.Name, f)
		}
	}
	if slot.DefaultFidelity != "" {
		if !slot.DefaultFidelity.Valid() {
			return fmt.Errorf("hotreload: slot %q has invalid default fidelity %q", slot.Name, slot.DefaultFidelity)
		}
		if len(slot.SupportedFidelities) > 0 && !slices.Contains(slot.SupportedFidelities, slot.DefaultFidelity) {
			return fmt.Errorf("hotreload: slot %q default fidelity %q not in supported_fidelities", slot.Name, slot.DefaultFidelity)
		}
	}
	if err := slot.Bounds.Validate(slot.Launch); err != nil {
		return fmt.Errorf("hotreload: slot %q initial launch: %w", slot.Name, err)
	}
	if len(slot.ParamSizes) > 0 && len(slot.Launch.ParamSizes) > 0 && !slices.Equal(slot.ParamSizes, slot.Launch.ParamSizes) {
		return fmt.Errorf("hotreload: slot %q launch param_sizes do not match locked param_sizes", slot.Name)
	}
	if slot.Source != "" {
		digest, err := ValidateSource(slot.Source, slot.CompileOpts)
		if err != nil {
			return fmt.Errorf("hotreload: slot %q baseline source: %w", slot.Name, err)
		}
		if err := checkSignatureLock(slot.Source, slot.Signature); err != nil {
			return fmt.Errorf("hotreload: slot %q baseline source: %w", slot.Name, err)
		}
		if slot.ReferenceDigest == "" {
			slot.ReferenceDigest = digest
		}
	}
	r.mu.Lock()
	r.slots[slot.Name] = cloneSlot(slot)
	r.mu.Unlock()
	return nil
}

// Get returns a copy of the named slot.
func (r *SlotRegistry) Get(name string) (KernelSlot, bool) {
	r.mu.RLock()
	slot, ok := r.slots[name]
	r.mu.RUnlock()
	if !ok {
		return KernelSlot{}, false
	}
	return cloneSlot(slot), true
}

// List returns copies of all registered slots sorted by name.
func (r *SlotRegistry) List() []KernelSlot {
	r.mu.RLock()
	names := make([]string, 0, len(r.slots))
	for name := range r.slots {
		names = append(names, name)
	}
	sort.Strings(names)
	out := make([]KernelSlot, len(names))
	for i, name := range names {
		out[i] = cloneSlot(r.slots[name])
	}
	r.mu.RUnlock()
	return out
}

// ValidateCandidate enforces L5 [ValidateSource], locked kernel signature and
// ABI parameter sizes, and [LaunchBounds] for a candidate edit against slotName.
// On success it returns the candidate source SHA-256 hex digest.
func (r *SlotRegistry) ValidateCandidate(slotName, source string, launch LaunchConfig) (string, error) {
	slot, ok := r.Get(slotName)
	if !ok {
		return "", fmt.Errorf("hotreload: unknown kernel slot %q", slotName)
	}
	digest, err := ValidateSource(source, slot.CompileOpts)
	if err != nil {
		return "", err
	}
	if err := checkSignatureLock(source, slot.Signature); err != nil {
		return "", fmt.Errorf("hotreload: slot %q signature lock: %w", slotName, err)
	}
	if len(slot.ParamSizes) > 0 && !slices.Equal(launch.ParamSizes, slot.ParamSizes) {
		return "", fmt.Errorf("hotreload: slot %q launch param_sizes %v do not match locked %v", slotName, launch.ParamSizes, slot.ParamSizes)
	}
	if err := slot.Bounds.Validate(launch); err != nil {
		return "", fmt.Errorf("hotreload: slot %q launch bounds: %w", slotName, err)
	}
	return digest, nil
}

func checkSignatureLock(source, lockedSig string) error {
	want := normalizeSpaces(lockedSig)
	got := normalizeSpaces(source)
	if !strings.Contains(got, want) {
		return fmt.Errorf("candidate source does not preserve locked signature %q", lockedSig)
	}
	return nil
}

func normalizeSpaces(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

const gatherTopKBaselineSource = `extern "C" __global__ void gatherTopK(const float* __restrict__ in, const int* __restrict__ indices, float* __restrict__ out, int rows, int k, int cols) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	int total = rows * k * cols;
	for (int linear = idx; linear < total; linear += gridDim.x * blockDim.x) {
		int c = linear % cols;
		int tmp = linear / cols;
		int j = tmp % k;
		int r = tmp / k;
		int src_row = indices[r * k + j];
		out[linear] = in[src_row * cols + c];
	}
}
`

// GatherTopKSlot returns the built-in first autonomous optimization target:
// gatherTopK (portable sm_80+ baseline), defaulting to fidelity "a" with
// validated editable launch bounds and distinct real training and unseen
// held-out shapes.
func GatherTopKSlot() KernelSlot {
	return GatherTopKSlotForArch("sm_80")
}

// GatherTopKSlotForArch returns the built-in gatherTopK [KernelSlot] targeting
// arch (defaulting to "sm_80" when arch is empty).
func GatherTopKSlotForArch(arch string) KernelSlot {
	if strings.TrimSpace(arch) == "" {
		arch = "sm_80"
	}
	sig := `extern "C" __global__ void gatherTopK(const float* __restrict__ in, const int* __restrict__ indices, float* __restrict__ out, int rows, int k, int cols)`
	paramSizes := []uint{8, 8, 8, 4, 4, 4}
	return KernelSlot{
		Name:       "gatherTopK",
		Entry:      "gatherTopK",
		Signature:  sig,
		ParamSizes: paramSizes,
		Source:     gatherTopKBaselineSource,
		CompileOpts: CompileOptions{
			Flags: []string{"--std=c++17"},
		},
		Launch: LaunchConfig{
			GridDim:    [3]uint32{64, 1, 1},
			BlockDim:   [3]uint32{128, 1, 1},
			SharedMem:  0,
			ParamSizes: slices.Clone(paramSizes),
		},
		Bounds: LaunchBounds{
			MaxGridDim:         [3]uint32{65535, 65535, 65535},
			MaxBlockDim:        [3]uint32{1024, 1024, 64},
			MaxThreadsPerBlock: 1024,
			MaxSharedMem:       48 << 10,
		},
		TrainShapes: []Shape{
			{Name: "decode_bs1_k8", Dims: []int{1, 8, 4096}, Elems: 32768, Note: "single-token decode capture"},
			{Name: "decode_bs8_k8", Dims: []int{8, 8, 4096}, Elems: 262144, Note: "small-batch decode capture"},
			{Name: "prefill_bs32_k8", Dims: []int{32, 8, 4096}, Elems: 1048576, Note: "prefill capture"},
		},
		HeldOutShapes: []Shape{
			{Name: "heldout_bs16_k8", Dims: []int{16, 8, 4096}, Elems: 524288, Note: "unseen mid-batch"},
			{Name: "heldout_bs64_k16", Dims: []int{64, 16, 4096}, Elems: 4194304, Note: "unseen large-k"},
			{Name: "heldout_odd_rows", Dims: []int{37, 8, 4096}, Elems: 1212416, Note: "unseen non-power-of-two rows"},
		},
		SupportedFidelities: []FidelityLevel{
			FidelityTimingCUPTI,
			FidelityPromotion,
			FidelityDeepTrace,
		},
		DefaultFidelity: FidelityTimingCUPTI,
		ReferenceDigest: SourceSHA256(gatherTopKBaselineSource),
		DeviceArch:      arch,
		BaselineUS:      9.7,
	}
}
