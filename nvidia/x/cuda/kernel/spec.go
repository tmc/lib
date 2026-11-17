package kernel

import (
	"errors"
	"fmt"
	"strings"
	"sync"
)

// LaunchGeometry describes grid, block, cluster, and dynamic shared-memory
// dimensions for a specialized kernel launch. Zero Cluster means non-clustered.
type LaunchGeometry struct {
	Grid      [3]uint32
	Block     [3]uint32
	Cluster   [3]uint32
	SharedMem uint32
}

// SpecBudget declares static hardware resource ceilings and admission clauses
// for a [KernelSpec], connecting source registration to [Registry] admission
// and compile-time resource verification.
type SpecBudget struct {
	MinSM             int      // minimum SM version (e.g. 90 for sm_90a, 100 for sm_100a, 120 for sm_120a)
	ArchFamilyOnly    bool     // true when an accelerated 'a' or 'f' target suffix is required
	MaxRegisters      uint32   // 0 leaves unconstrained beyond architecture ceiling
	MaxSpillBytes     uint32   // 0 enforces zero register spills
	MaxStackBytes     uint32   // 0 enforces zero stack frame unless budgeted
	StaticSharedBytes uint32   // expected static shared memory footprint
	Clauses           []Clause // optional admission clauses
}

// ReferenceFunc evaluates the float64 host specification of a kernel for cfg
// and positional input slices (typically backed by nvidia/x/nn/ref).
type ReferenceFunc func(cfg any, inputs ...[]float64) ([]float64, error)

// KernelSpec declares a reusable CUDA C++ or PTX kernel family for both direct
// NVRTC compilation (Source + Geometry) and automatic candidate discovery in
// nvidia/x/ir/lower.
//
// Zero values are invalid; Name, Op, and Source are required.
type KernelSpec struct {
	// Name uniquely identifies this kernel implementation (e.g. "attn/paged_decode").
	Name string

	// Op names the canonical IR operator or e-graph pattern root this kernel
	// implements (e.g. "paged_attention", "rmsnorm_q8_1", "moe_topk", "tcgen05_mma").
	Op string

	// Pattern optionally holds an s-expression pattern string matched during
	// e-graph extraction (e.g. "(rmsnorm_gemv ?x ?w ?eps ?proj)").
	// When empty, Op is matched as a leaf or operator name.
	Pattern string

	// Entry returns the compiled kernel entry symbol for cfg. When nil,
	// EntryName replaces '/' and '-' with '_' in Name.
	Entry func(cfg any) (string, error)

	// Schema returns the typed parameter ABI for cfg. May be nil for variadic
	// template families whose schema depends on runtime arity.
	Schema func(cfg any) (Schema, error)

	// Source emits complete, self-contained CUDA C++ or PTX source for cfg.
	Source func(cfg any) (string, error)

	// Geometry computes the launch geometry and dynamic shared memory for cfg.
	Geometry func(cfg any) (LaunchGeometry, error)

	// Budget returns the hardware resource and target admission contract for cfg.
	Budget func(cfg any) SpecBudget

	// Reference optionally evaluates the float64 CPU oracle for cfg.
	Reference ReferenceFunc
}

// Validate checks that s has a non-empty Name, non-empty Op, and non-nil Source.
func (s KernelSpec) Validate() error {
	if strings.TrimSpace(s.Name) == "" {
		return errors.New("kernel: empty KernelSpec.Name")
	}
	if strings.TrimSpace(s.Op) == "" {
		return fmt.Errorf("kernel: KernelSpec %q has empty Op", s.Name)
	}
	if s.Source == nil {
		return fmt.Errorf("kernel: KernelSpec %q has nil Source", s.Name)
	}
	return nil
}

// EntryName returns the entry symbol for cfg, falling back to a sanitized form
// of s.Name when s.Entry is nil.
func (s KernelSpec) EntryName(cfg any) (string, error) {
	if s.Entry != nil {
		return s.Entry(cfg)
	}
	r := strings.NewReplacer("/", "_", "-", "_", ".", "_")
	return r.Replace(s.Name), nil
}

// SupportsTarget reports whether s's [SpecBudget] for cfg admits target (such as
// "sm_90a", "sm_100a", or "sm_121a").
func (s KernelSpec) SupportsTarget(cfg any, target string) bool {
	major, minor, suffix, err := ParseArch(target)
	if err != nil {
		return false
	}
	sm := major*10 + minor
	if s.Budget == nil {
		return true
	}
	b := s.Budget(cfg)
	if b.MinSM > 0 && sm < b.MinSM {
		return false
	}
	if b.ArchFamilyOnly && suffix != "a" && suffix != "f" {
		return false
	}
	return true
}

// SpecRegistry is a concurrency-safe registry of [KernelSpec] declarations.
// Zero values are not usable; call [NewSpecRegistry].
type SpecRegistry struct {
	mu     sync.RWMutex
	byName map[string]KernelSpec
	byOp   map[string][]string
	order  []string
}

// NewSpecRegistry returns an empty [SpecRegistry].
func NewSpecRegistry() *SpecRegistry {
	return &SpecRegistry{
		byName: make(map[string]KernelSpec),
		byOp:   make(map[string][]string),
	}
}

// Register validates and adds s to r. Registering a duplicate Name returns an error.
func (r *SpecRegistry) Register(s KernelSpec) error {
	if err := s.Validate(); err != nil {
		return err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.byName[s.Name]; exists {
		return fmt.Errorf("kernel: duplicate KernelSpec %q", s.Name)
	}
	r.byName[s.Name] = s
	r.byOp[s.Op] = append(r.byOp[s.Op], s.Name)
	r.order = append(r.order, s.Name)
	return nil
}

// Lookup returns the [KernelSpec] registered under name, if any.
func (r *SpecRegistry) Lookup(name string) (KernelSpec, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	s, ok := r.byName[name]
	return s, ok
}

// Candidates returns all specs registered for op in deterministic registration order.
func (r *SpecRegistry) Candidates(op string) []KernelSpec {
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := r.byOp[op]
	if len(names) == 0 {
		return nil
	}
	out := make([]KernelSpec, 0, len(names))
	for _, name := range names {
		out = append(out, r.byName[name])
	}
	return out
}

// All returns every registered [KernelSpec] in deterministic registration order.
func (r *SpecRegistry) All() []KernelSpec {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]KernelSpec, 0, len(r.order))
	for _, name := range r.order {
		out = append(out, r.byName[name])
	}
	return out
}

var defaultSpecRegistry = NewSpecRegistry()

// RegisterSpec registers s in the process-wide default [SpecRegistry].
func RegisterSpec(s KernelSpec) error {
	return defaultSpecRegistry.Register(s)
}

// LookupSpec looks up name in the process-wide default [SpecRegistry].
func LookupSpec(name string) (KernelSpec, bool) {
	return defaultSpecRegistry.Lookup(name)
}

// CandidateSpecs returns all specs registered for op in the process-wide default [SpecRegistry].
func CandidateSpecs(op string) []KernelSpec {
	return defaultSpecRegistry.Candidates(op)
}

// AllSpecs returns every [KernelSpec] registered in the process-wide default [SpecRegistry].
func AllSpecs() []KernelSpec {
	return defaultSpecRegistry.All()
}
