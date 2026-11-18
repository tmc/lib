package iket

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"sync"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

const flightCfgModeOffset = 8

var (
	// ErrModuleNotFound is returned when an operation references a module
	// handle not registered with the hook.
	ErrModuleNotFound = errors.New("cudaflightrecorder: module not found")

	// ErrInvalidFlightMode is returned when a requested FlightMode is outside
	// [cudasass.FlightModeOff, cudasass.FlightModeFull].
	ErrInvalidFlightMode = errors.New("cudaflightrecorder: invalid flight mode")
)

// ModuleHandle is an opaque handle to a loaded CUDA module.
type ModuleHandle uintptr

// ModuleDriver abstracts the CUDA driver operations required by [ModuleHook]
// to load patched cubin images, resolve __iket_flight_cfg, and update device
// memory without reloading the module.
type ModuleDriver interface {
	LoadModuleData(image []byte) (ModuleHandle, error)
	GetGlobal(mod ModuleHandle, name string) (addr uint64, size uint64, err error)
	MemcpyHtoD(dst uint64, src []byte) error
}

type moduleUnloader interface {
	UnloadModule(mod ModuleHandle) error
}

// PatchFunc patches a cubin for a single kernel with an initial [cudasass.PatchConfig].
type PatchFunc func(cubin []byte, kernelName string, cfg cudasass.PatchConfig) ([]byte, error)

// ModuleHookConfig configures a [ModuleHook].
type ModuleHookConfig struct {
	// InitialConfig is the initial __iket_flight_cfg embedded into patched cubins.
	InitialConfig cudasass.PatchConfig

	// KernelName optionally restricts LoadModuleData to patching a single kernel.
	// When empty, LoadModuleData discovers and patches all kernels in the cubin.
	KernelName string

	// Patcher optionally overrides the cubin patcher.
	// Defaults to [cudasass.PatchCubinEntryExitWithConfig].
	Patcher PatchFunc
}

// ModuleHookStats reports cache and mode-flip counters for a [ModuleHook].
type ModuleHookStats struct {
	CacheHits     uint64
	CacheMisses   uint64
	ModulesLoaded uint64
	ModeFlips     uint64
}

// LoadedModule describes a CUDA module loaded and tracked by a [ModuleHook].
type LoadedModule struct {
	Handle      ModuleHandle
	InputSHA256 [32]byte
	KernelNames []string
	CfgAddr     uint64
	CfgSize     uint64
	Config      cudasass.PatchConfig
}

type patchCacheKey struct {
	inputSHA256 [32]byte
	kernelName  string
	initialCfg  cudasass.PatchConfig
}

type patchCacheEntry struct {
	patched     []byte
	kernelNames []string
}

// ModuleHook intercepts CUDA module loads, patches cubins with entry/exit
// flight-recorder trampolines (cached by SHA-256), resolves __iket_flight_cfg,
// and flips FlightMode in device memory without reloading the module.
type ModuleHook struct {
	driver  ModuleDriver
	cfg     ModuleHookConfig
	patcher PatchFunc

	mu      sync.Mutex
	cache   map[patchCacheKey]patchCacheEntry
	modules map[ModuleHandle]*LoadedModule
	stats   ModuleHookStats
}

// NewModuleHook creates a [ModuleHook] backed by driver.
func NewModuleHook(driver ModuleDriver, cfg ModuleHookConfig) (*ModuleHook, error) {
	if driver == nil {
		return nil, errors.New("cudaflightrecorder: nil module driver")
	}
	if err := validateFlightMode(cfg.InitialConfig.Mode); err != nil {
		return nil, err
	}
	patcher := cfg.Patcher
	if patcher == nil {
		patcher = cudasass.PatchCubinEntryExitWithConfig
	}
	return &ModuleHook{
		driver:  driver,
		cfg:     cfg,
		patcher: patcher,
		cache:   make(map[patchCacheKey]patchCacheEntry),
		modules: make(map[ModuleHandle]*LoadedModule),
	}, nil
}

// LoadModuleData intercepts raw module bytes, patches the cubin (reusing any
// SHA-256 cached patched image), loads it via the driver, and resolves
// __iket_flight_cfg in device memory.
func (h *ModuleHook) LoadModuleData(image []byte) (*LoadedModule, error) {
	return h.loadModule(image, h.cfg.KernelName)
}

// LoadModule intercepts raw module bytes for an explicit kernelName, patches
// the cubin with SHA-256 caching, loads it via the driver, and resolves
// __iket_flight_cfg in device memory.
func (h *ModuleHook) LoadModule(image []byte, kernelName string) (*LoadedModule, error) {
	if kernelName == "" {
		return nil, errors.New("cudaflightrecorder: empty kernel name")
	}
	return h.loadModule(image, kernelName)
}

func (h *ModuleHook) loadModule(image []byte, kernelName string) (*LoadedModule, error) {
	if len(image) == 0 {
		return nil, errors.New("cudaflightrecorder: empty module image")
	}

	sum := sha256.Sum256(image)
	key := patchCacheKey{
		inputSHA256: sum,
		kernelName:  kernelName,
		initialCfg:  h.cfg.InitialConfig,
	}

	h.mu.Lock()
	entry, hit := h.cache[key]
	if hit {
		h.stats.CacheHits++
	}
	h.mu.Unlock()

	if !hit {
		patched, kernels, err := h.patchImage(image, kernelName)
		if err != nil {
			return nil, err
		}
		entry = patchCacheEntry{
			patched:     patched,
			kernelNames: kernels,
		}
		h.mu.Lock()
		if existing, ok := h.cache[key]; ok {
			entry = existing
			h.stats.CacheHits++
		} else {
			h.cache[key] = entry
			h.stats.CacheMisses++
		}
		h.mu.Unlock()
	}

	handle, err := h.driver.LoadModuleData(entry.patched)
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: load module: %w", err)
	}

	cfgAddr, cfgSize, err := h.driver.GetGlobal(handle, cudasass.FlightCfgSymbol)
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: resolve %s: %w", cudasass.FlightCfgSymbol, err)
	}
	if cfgSize < cudasass.FlightCfgSize {
		return nil, fmt.Errorf("cudaflightrecorder: %s size %d < %d", cudasass.FlightCfgSymbol, cfgSize, cudasass.FlightCfgSize)
	}

	rec := &LoadedModule{
		Handle:      handle,
		InputSHA256: sum,
		KernelNames: append([]string(nil), entry.kernelNames...),
		CfgAddr:     cfgAddr,
		CfgSize:     cfgSize,
		Config:      h.cfg.InitialConfig,
	}

	h.mu.Lock()
	h.modules[handle] = rec
	h.stats.ModulesLoaded++
	h.mu.Unlock()

	out := *rec
	out.KernelNames = append([]string(nil), rec.KernelNames...)
	return &out, nil
}

func (h *ModuleHook) patchImage(image []byte, kernelName string) ([]byte, []string, error) {
	var kernels []string
	if kernelName != "" {
		kernels = []string{kernelName}
	} else {
		f, err := elfinspect.OpenCubin(bytes.NewReader(image))
		if err != nil {
			return nil, nil, fmt.Errorf("cudaflightrecorder: open cubin: %w", err)
		}
		defer f.Close()

		discovered, err := elfinspect.Kernels(f)
		if err != nil {
			return nil, nil, fmt.Errorf("cudaflightrecorder: inspect kernels: %w", err)
		}
		if len(discovered) == 0 {
			return nil, nil, errors.New("cudaflightrecorder: no kernels found in module image")
		}
		kernels = make([]string, len(discovered))
		for i, k := range discovered {
			kernels[i] = k.Name
		}
	}

	patched := image
	for _, k := range kernels {
		var err error
		patched, err = h.patcher(patched, k, h.cfg.InitialConfig)
		if err != nil {
			return nil, nil, fmt.Errorf("cudaflightrecorder: patch kernel %s: %w", k, err)
		}
	}
	return patched, kernels, nil
}

// SetMode updates FlightMode in device memory for mod without reloading it.
func (h *ModuleHook) SetMode(mod ModuleHandle, mode uint32) error {
	if err := validateFlightMode(mode); err != nil {
		return err
	}

	h.mu.Lock()
	rec, ok := h.modules[mod]
	if !ok {
		h.mu.Unlock()
		return fmt.Errorf("%w: %#x", ErrModuleNotFound, uintptr(mod))
	}
	cfgAddr := rec.CfgAddr
	h.mu.Unlock()

	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], mode)
	if err := h.driver.MemcpyHtoD(cfgAddr+flightCfgModeOffset, buf[:]); err != nil {
		return fmt.Errorf("cudaflightrecorder: write flight mode: %w", err)
	}

	h.mu.Lock()
	if cur, exists := h.modules[mod]; exists {
		cur.Config.Mode = mode
		h.stats.ModeFlips++
	}
	h.mu.Unlock()
	return nil
}

// SetConfig writes a full 16-byte [cudasass.PatchConfig] to __iket_flight_cfg
// in device memory for mod without reloading the module.
func (h *ModuleHook) SetConfig(mod ModuleHandle, cfg cudasass.PatchConfig) error {
	if err := validateFlightMode(cfg.Mode); err != nil {
		return err
	}

	h.mu.Lock()
	rec, ok := h.modules[mod]
	if !ok {
		h.mu.Unlock()
		return fmt.Errorf("%w: %#x", ErrModuleNotFound, uintptr(mod))
	}
	cfgAddr := rec.CfgAddr
	h.mu.Unlock()

	if err := h.driver.MemcpyHtoD(cfgAddr, cfg.Bytes()); err != nil {
		return fmt.Errorf("cudaflightrecorder: write flight config: %w", err)
	}

	h.mu.Lock()
	if cur, exists := h.modules[mod]; exists {
		if cur.Config.Mode != cfg.Mode {
			h.stats.ModeFlips++
		}
		cur.Config = cfg
	}
	h.mu.Unlock()
	return nil
}

// SetModeAll updates FlightMode in device memory across all currently loaded
// modules without reloading them.
func (h *ModuleHook) SetModeAll(mode uint32) error {
	if err := validateFlightMode(mode); err != nil {
		return err
	}

	h.mu.Lock()
	handles := make([]ModuleHandle, 0, len(h.modules))
	for handle := range h.modules {
		handles = append(handles, handle)
	}
	h.mu.Unlock()

	var errs []error
	for _, handle := range handles {
		if err := h.SetMode(handle, mode); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// UnloadModule removes mod from the hook's tracked modules and calls the
// driver's UnloadModule method if implemented.
func (h *ModuleHook) UnloadModule(mod ModuleHandle) error {
	h.mu.Lock()
	_, ok := h.modules[mod]
	if ok {
		delete(h.modules, mod)
	}
	h.mu.Unlock()

	if !ok {
		return fmt.Errorf("%w: %#x", ErrModuleNotFound, uintptr(mod))
	}
	if u, ok := h.driver.(moduleUnloader); ok {
		if err := u.UnloadModule(mod); err != nil {
			return fmt.Errorf("cudaflightrecorder: unload module: %w", err)
		}
	}
	return nil
}

// Module returns a snapshot of the tracked [LoadedModule] for mod.
func (h *ModuleHook) Module(mod ModuleHandle) (LoadedModule, bool) {
	h.mu.Lock()
	defer h.mu.Unlock()
	rec, ok := h.modules[mod]
	if !ok {
		return LoadedModule{}, false
	}
	out := *rec
	out.KernelNames = append([]string(nil), rec.KernelNames...)
	return out, true
}

// Stats returns a snapshot of cache and mode-flip counters.
func (h *ModuleHook) Stats() ModuleHookStats {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.stats
}

func validateFlightMode(mode uint32) error {
	switch mode {
	case cudasass.FlightModeOff, cudasass.FlightModeEntryExit, cudasass.FlightModeFull:
		return nil
	default:
		return fmt.Errorf("%w: %d", ErrInvalidFlightMode, mode)
	}
}
