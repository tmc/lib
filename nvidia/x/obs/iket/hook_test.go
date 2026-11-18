package iket_test

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/hex"
	"errors"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
	cudaflightrecorder "github.com/tmc/lib/nvidia/x/obs/iket"
)

type fakeModule struct {
	handle  cudaflightrecorder.ModuleHandle
	cfgAddr uint64
	cfgSize uint64
}

type fakeModuleDriver struct {
	mu             sync.Mutex
	nextHandle     uintptr
	nextAddr       uint64
	modules        map[cudaflightrecorder.ModuleHandle]*fakeModule
	mem            map[uint64][]byte
	loadCalls      int
	getGlobalCalls int
	memcpyCalls    int
	unloadCalls    int

	loadErr       error
	getGlobalErr  error
	getGlobalSize uint64
	memcpyErr     error
	unloadErr     error
}

func newFakeModuleDriver() *fakeModuleDriver {
	return &fakeModuleDriver{
		nextHandle: 1,
		nextAddr:   0x10000000,
		modules:    make(map[cudaflightrecorder.ModuleHandle]*fakeModule),
		mem:        make(map[uint64][]byte),
	}
}

func (d *fakeModuleDriver) LoadModuleData(image []byte) (cudaflightrecorder.ModuleHandle, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.loadCalls++
	if d.loadErr != nil {
		return 0, d.loadErr
	}

	// Parse the patched cubin and copy its .nv.global __iket_flight_cfg into
	// simulated device memory.
	f, err := elfinspect.OpenCubin(bytes.NewReader(image))
	if err != nil {
		return 0, err
	}
	defer f.Close()

	var cfgBytes []byte
	if sec := f.Section(cudasass.GlobalSection); sec != nil {
		data, err := sec.Data()
		if err != nil {
			return 0, err
		}
		if syms, err := f.Symbols(); err == nil {
			for _, s := range syms {
				if s.Name == cudasass.FlightCfgSymbol && s.Value+uint64(cudasass.FlightCfgSize) <= uint64(len(data)) {
					cfgBytes = append([]byte(nil), data[s.Value:s.Value+uint64(cudasass.FlightCfgSize)]...)
					break
				}
			}
		}
		if cfgBytes == nil && len(data) >= cudasass.FlightCfgSize {
			cfgBytes = append([]byte(nil), data[:cudasass.FlightCfgSize]...)
		}
	}
	if cfgBytes == nil {
		cfgBytes = make([]byte, cudasass.FlightCfgSize)
	}

	h := cudaflightrecorder.ModuleHandle(d.nextHandle)
	d.nextHandle++

	addr := d.nextAddr
	d.nextAddr += 0x1000

	d.mem[addr] = cfgBytes
	d.modules[h] = &fakeModule{
		handle:  h,
		cfgAddr: addr,
		cfgSize: uint64(len(cfgBytes)),
	}
	return h, nil
}

func (d *fakeModuleDriver) GetGlobal(mod cudaflightrecorder.ModuleHandle, name string) (uint64, uint64, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.getGlobalCalls++
	if d.getGlobalErr != nil {
		return 0, 0, d.getGlobalErr
	}
	m, ok := d.modules[mod]
	if !ok {
		return 0, 0, errors.New("fake driver: unknown module")
	}
	if name != cudasass.FlightCfgSymbol {
		return 0, 0, errors.New("fake driver: symbol not found")
	}
	size := m.cfgSize
	if d.getGlobalSize > 0 {
		size = d.getGlobalSize
	}
	return m.cfgAddr, size, nil
}

func (d *fakeModuleDriver) MemcpyHtoD(dst uint64, src []byte) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.memcpyCalls++
	if d.memcpyErr != nil {
		return d.memcpyErr
	}
	for base, buf := range d.mem {
		if dst >= base && dst+uint64(len(src)) <= base+uint64(len(buf)) {
			copy(buf[dst-base:], src)
			return nil
		}
	}
	return errors.New("fake driver: invalid device address")
}

func (d *fakeModuleDriver) UnloadModule(mod cudaflightrecorder.ModuleHandle) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.unloadCalls++
	if d.unloadErr != nil {
		return d.unloadErr
	}
	m, ok := d.modules[mod]
	if !ok {
		return errors.New("fake driver: unknown module")
	}
	delete(d.mem, m.cfgAddr)
	delete(d.modules, mod)
	return nil
}

func (d *fakeModuleDriver) readDeviceConfig(t *testing.T, addr uint64) cudasass.PatchConfig {
	t.Helper()
	d.mu.Lock()
	defer d.mu.Unlock()
	buf, ok := d.mem[addr]
	if !ok {
		t.Fatalf("no device allocation at %#x", addr)
	}
	cfg, err := cudasass.ParsePatchConfig(buf)
	if err != nil {
		t.Fatalf("ParsePatchConfig(%#x): %v", addr, err)
	}
	return cfg
}

func readTestCubin(t *testing.T) []byte {
	t.Helper()
	text, err := os.ReadFile("../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	b, err := hex.DecodeString(strings.Join(strings.Fields(string(text)), ""))
	if err != nil {
		t.Fatalf("decode cubin hex: %v", err)
	}
	return b
}

func TestModuleHook_LoadAndFlipModesWithoutReload(t *testing.T) {
	cubin := readTestCubin(t)
	drv := newFakeModuleDriver()
	initial := cudasass.PatchConfig{
		RingPtr: 0x00007fff12345678,
		Mode:    cudasass.FlightModeOff,
		Mask:    0xfeedface,
	}

	hook, err := cudaflightrecorder.NewModuleHook(drv, cudaflightrecorder.ModuleHookConfig{
		InitialConfig: initial,
		KernelName:    "intmix",
	})
	if err != nil {
		t.Fatalf("NewModuleHook: %v", err)
	}

	mod, err := hook.LoadModuleData(cubin)
	if err != nil {
		t.Fatalf("LoadModuleData: %v", err)
	}
	if mod.InputSHA256 != sha256.Sum256(cubin) {
		t.Errorf("InputSHA256 mismatch")
	}
	if mod.CfgSize != cudasass.FlightCfgSize {
		t.Errorf("CfgSize = %d, want %d", mod.CfgSize, cudasass.FlightCfgSize)
	}
	if got := drv.readDeviceConfig(t, mod.CfgAddr); got != initial {
		t.Fatalf("initial device config = %+v, want %+v", got, initial)
	}

	// Flip 0 -> 1 -> 2 -> 0 without reloading the module.
	for _, wantMode := range []uint32{
		cudasass.FlightModeEntryExit,
		cudasass.FlightModeFull,
		cudasass.FlightModeOff,
	} {
		if err := hook.SetMode(mod.Handle, wantMode); err != nil {
			t.Fatalf("SetMode(%d): %v", wantMode, err)
		}
		got := drv.readDeviceConfig(t, mod.CfgAddr)
		if got.Mode != wantMode {
			t.Errorf("device Mode = %d, want %d", got.Mode, wantMode)
		}
		if got.RingPtr != initial.RingPtr || got.Mask != initial.Mask {
			t.Errorf("device RingPtr/Mask mutated: got (%#x, %#x), want (%#x, %#x)",
				got.RingPtr, got.Mask, initial.RingPtr, initial.Mask)
		}
		tracked, ok := hook.Module(mod.Handle)
		if !ok || tracked.Config.Mode != wantMode {
			t.Errorf("tracked Mode = %d (ok=%v), want %d", tracked.Config.Mode, ok, wantMode)
		}
	}

	if drv.loadCalls != 1 {
		t.Errorf("LoadModuleData called %d times, want 1 (no reload on mode flip)", drv.loadCalls)
	}
	if stats := hook.Stats(); stats.ModeFlips != 3 || stats.ModulesLoaded != 1 {
		t.Errorf("unexpected stats: %+v", stats)
	}

	// Full config update in device memory.
	updated := cudasass.PatchConfig{
		RingPtr: 0x00008000cafebabe,
		Mode:    cudasass.FlightModeFull,
		Mask:    0x000000ff,
	}
	if err := hook.SetConfig(mod.Handle, updated); err != nil {
		t.Fatalf("SetConfig: %v", err)
	}
	if got := drv.readDeviceConfig(t, mod.CfgAddr); got != updated {
		t.Errorf("updated device config = %+v, want %+v", got, updated)
	}
	if drv.loadCalls != 1 {
		t.Errorf("LoadModuleData called %d times after SetConfig, want 1", drv.loadCalls)
	}
}

func TestModuleHook_SHA256CacheAndMultiKernelDiscovery(t *testing.T) {
	cubin := readTestCubin(t)
	drv := newFakeModuleDriver()

	var patchCalls atomic.Int32
	hook, err := cudaflightrecorder.NewModuleHook(drv, cudaflightrecorder.ModuleHookConfig{
		InitialConfig: cudasass.PatchConfig{
			RingPtr: 0x1000,
			Mode:    cudasass.FlightModeOff,
			Mask:    0x1,
		},
		Patcher: func(in []byte, kernelName string, cfg cudasass.PatchConfig) ([]byte, error) {
			patchCalls.Add(1)
			return cudasass.PatchCubinEntryExitWithConfig(in, kernelName, cfg)
		},
	})
	if err != nil {
		t.Fatalf("NewModuleHook: %v", err)
	}

	// First load: cache miss, discovers all kernels in cubin.
	m1, err := hook.LoadModuleData(cubin)
	if err != nil {
		t.Fatalf("first LoadModuleData: %v", err)
	}
	if len(m1.KernelNames) == 0 {
		t.Fatal("expected discovered kernel names")
	}
	firstPatchCalls := patchCalls.Load()
	if firstPatchCalls != int32(len(m1.KernelNames)) {
		t.Errorf("patchCalls = %d, want %d", firstPatchCalls, len(m1.KernelNames))
	}

	// Second load of identical cubin bytes: cache hit, zero new patcher calls.
	m2, err := hook.LoadModuleData(cubin)
	if err != nil {
		t.Fatalf("second LoadModuleData: %v", err)
	}
	if patchCalls.Load() != firstPatchCalls {
		t.Errorf("expected cache hit with no new patcher calls: got %d, want %d", patchCalls.Load(), firstPatchCalls)
	}
	if m1.Handle == m2.Handle {
		t.Errorf("expected distinct module handles for two loads, both %v", m1.Handle)
	}

	// Explicit kernelName load uses a distinct cache key.
	m3, err := hook.LoadModule(cubin, "intmix")
	if err != nil {
		t.Fatalf("LoadModule(intmix): %v", err)
	}
	if patchCalls.Load() != firstPatchCalls+1 {
		t.Errorf("expected cache miss for explicit kernelName: got %d, want %d", patchCalls.Load(), firstPatchCalls+1)
	}

	stats := hook.Stats()
	if stats.CacheMisses != 2 || stats.CacheHits != 1 || stats.ModulesLoaded != 3 {
		t.Errorf("unexpected stats: %+v", stats)
	}

	// SetModeAll updates every loaded module in device memory without reloading.
	if err := hook.SetModeAll(cudasass.FlightModeEntryExit); err != nil {
		t.Fatalf("SetModeAll: %v", err)
	}
	for _, m := range []*cudaflightrecorder.LoadedModule{m1, m2, m3} {
		if got := drv.readDeviceConfig(t, m.CfgAddr); got.Mode != cudasass.FlightModeEntryExit {
			t.Errorf("module %v Mode = %d, want %d", m.Handle, got.Mode, cudasass.FlightModeEntryExit)
		}
	}
	if drv.loadCalls != 3 {
		t.Errorf("loadCalls = %d, want 3", drv.loadCalls)
	}
}

func TestModuleHook_ErrorPropagation(t *testing.T) {
	cubin := readTestCubin(t)

	if _, err := cudaflightrecorder.NewModuleHook(nil, cudaflightrecorder.ModuleHookConfig{}); err == nil {
		t.Error("NewModuleHook(nil) succeeded, want error")
	}
	if _, err := cudaflightrecorder.NewModuleHook(newFakeModuleDriver(), cudaflightrecorder.ModuleHookConfig{
		InitialConfig: cudasass.PatchConfig{Mode: 99},
	}); !errors.Is(err, cudaflightrecorder.ErrInvalidFlightMode) {
		t.Errorf("NewModuleHook(invalid mode) = %v, want ErrInvalidFlightMode", err)
	}

	t.Run("invalid_inputs", func(t *testing.T) {
		hook, err := cudaflightrecorder.NewModuleHook(newFakeModuleDriver(), cudaflightrecorder.ModuleHookConfig{})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := hook.LoadModuleData(nil); err == nil {
			t.Error("LoadModuleData(nil) succeeded")
		}
		if _, err := hook.LoadModuleData([]byte("not an elf")); err == nil {
			t.Error("LoadModuleData(invalid elf) succeeded")
		}
		if _, err := hook.LoadModule(cubin, ""); err == nil {
			t.Error("LoadModule(empty kernel) succeeded")
		}
		if _, err := hook.LoadModule(cubin, "nonexistent_kernel"); !errors.Is(err, cudasass.ErrTextSectionAbsent) {
			t.Errorf("LoadModule(nonexistent) = %v, want ErrTextSectionAbsent", err)
		}
	})

	t.Run("driver_load_error", func(t *testing.T) {
		drv := newFakeModuleDriver()
		wantErr := errors.New("cuda error: invalid image")
		drv.loadErr = wantErr
		hook, _ := cudaflightrecorder.NewModuleHook(drv, cudaflightrecorder.ModuleHookConfig{KernelName: "intmix"})
		if _, err := hook.LoadModuleData(cubin); !errors.Is(err, wantErr) {
			t.Errorf("LoadModuleData = %v, want %v", err, wantErr)
		}
		if stats := hook.Stats(); stats.ModulesLoaded != 0 {
			t.Errorf("ModulesLoaded = %d, want 0", stats.ModulesLoaded)
		}
	})

	t.Run("driver_get_global_error_and_short_size", func(t *testing.T) {
		drv := newFakeModuleDriver()
		wantErr := errors.New("cuda error: symbol not found")
		drv.getGlobalErr = wantErr
		hook, _ := cudaflightrecorder.NewModuleHook(drv, cudaflightrecorder.ModuleHookConfig{KernelName: "intmix"})
		if _, err := hook.LoadModuleData(cubin); !errors.Is(err, wantErr) {
			t.Errorf("LoadModuleData = %v, want %v", err, wantErr)
		}

		drv.getGlobalErr = nil
		drv.getGlobalSize = 8 // < 16
		if _, err := hook.LoadModuleData(cubin); err == nil {
			t.Error("expected error when __iket_flight_cfg size < 16")
		}
	})

	t.Run("memcpy_error_preserves_state", func(t *testing.T) {
		drv := newFakeModuleDriver()
		hook, _ := cudaflightrecorder.NewModuleHook(drv, cudaflightrecorder.ModuleHookConfig{
			InitialConfig: cudasass.PatchConfig{Mode: cudasass.FlightModeOff},
			KernelName:    "intmix",
		})
		mod, err := hook.LoadModuleData(cubin)
		if err != nil {
			t.Fatal(err)
		}

		wantErr := errors.New("cuda error: illegal address")
		drv.memcpyErr = wantErr
		if err := hook.SetMode(mod.Handle, cudasass.FlightModeFull); !errors.Is(err, wantErr) {
			t.Errorf("SetMode = %v, want %v", err, wantErr)
		}
		if err := hook.SetConfig(mod.Handle, cudasass.PatchConfig{Mode: cudasass.FlightModeEntryExit}); !errors.Is(err, wantErr) {
			t.Errorf("SetConfig = %v, want %v", err, wantErr)
		}

		tracked, ok := hook.Module(mod.Handle)
		if !ok || tracked.Config.Mode != cudasass.FlightModeOff {
			t.Errorf("tracked Mode mutated on failed MemcpyHtoD: %+v", tracked)
		}
		if stats := hook.Stats(); stats.ModeFlips != 0 {
			t.Errorf("ModeFlips = %d, want 0", stats.ModeFlips)
		}

		if err := hook.SetMode(mod.Handle, 42); !errors.Is(err, cudaflightrecorder.ErrInvalidFlightMode) {
			t.Errorf("SetMode(42) = %v, want ErrInvalidFlightMode", err)
		}
		if err := hook.SetMode(cudaflightrecorder.ModuleHandle(9999), cudasass.FlightModeEntryExit); !errors.Is(err, cudaflightrecorder.ErrModuleNotFound) {
			t.Errorf("SetMode(unknown) = %v, want ErrModuleNotFound", err)
		}
	})

	t.Run("unload_module", func(t *testing.T) {
		drv := newFakeModuleDriver()
		hook, _ := cudaflightrecorder.NewModuleHook(drv, cudaflightrecorder.ModuleHookConfig{KernelName: "intmix"})
		mod, err := hook.LoadModuleData(cubin)
		if err != nil {
			t.Fatal(err)
		}
		if err := hook.UnloadModule(mod.Handle); err != nil {
			t.Fatalf("UnloadModule: %v", err)
		}
		if drv.unloadCalls != 1 {
			t.Errorf("unloadCalls = %d, want 1", drv.unloadCalls)
		}
		if err := hook.SetMode(mod.Handle, cudasass.FlightModeEntryExit); !errors.Is(err, cudaflightrecorder.ErrModuleNotFound) {
			t.Errorf("SetMode after unload = %v, want ErrModuleNotFound", err)
		}
		if err := hook.UnloadModule(mod.Handle); !errors.Is(err, cudaflightrecorder.ErrModuleNotFound) {
			t.Errorf("second UnloadModule = %v, want ErrModuleNotFound", err)
		}

		// Driver unload error propagation.
		mod2, err := hook.LoadModuleData(cubin)
		if err != nil {
			t.Fatal(err)
		}
		wantErr := errors.New("unload failed")
		drv.unloadErr = wantErr
		if err := hook.UnloadModule(mod2.Handle); !errors.Is(err, wantErr) {
			t.Errorf("UnloadModule error = %v, want %v", err, wantErr)
		}
	})

	t.Run("empty_elf_no_kernels", func(t *testing.T) {
		// Minimal valid 64-bit ELF header with no kernels.
		var hdr [64]byte
		copy(hdr[:4], elf.ELFMAG)
		hdr[elf.EI_CLASS] = byte(elf.ELFCLASS64)
		hdr[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
		hdr[elf.EI_VERSION] = byte(elf.EV_CURRENT)
		hdr[16] = byte(elf.ET_REL)
		hdr[18] = byte(elf.EM_CUDA)
		hdr[20] = byte(elf.EV_CURRENT)
		hdr[52] = 64 // e_ehsize

		hook, _ := cudaflightrecorder.NewModuleHook(newFakeModuleDriver(), cudaflightrecorder.ModuleHookConfig{})
		if _, err := hook.LoadModuleData(hdr[:]); err == nil {
			t.Error("LoadModuleData(no kernels) succeeded, want error")
		}
	})
}

func TestModuleHook_Concurrent(t *testing.T) {
	cubin := readTestCubin(t)
	drv := newFakeModuleDriver()
	hook, err := cudaflightrecorder.NewModuleHook(drv, cudaflightrecorder.ModuleHookConfig{
		KernelName: "intmix",
	})
	if err != nil {
		t.Fatal(err)
	}

	const workers = 8
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(id int) {
			defer wg.Done()
			mod, err := hook.LoadModuleData(cubin)
			if err != nil {
				t.Errorf("worker %d LoadModuleData: %v", id, err)
				return
			}
			mode := uint32(id % 3)
			if err := hook.SetMode(mod.Handle, mode); err != nil {
				t.Errorf("worker %d SetMode: %v", id, err)
			}
		}(i)
	}
	wg.Wait()

	stats := hook.Stats()
	if stats.ModulesLoaded != workers {
		t.Errorf("ModulesLoaded = %d, want %d", stats.ModulesLoaded, workers)
	}
	if stats.ModeFlips != workers {
		t.Errorf("ModeFlips = %d, want %d", stats.ModeFlips, workers)
	}
	if stats.CacheMisses+stats.CacheHits != workers {
		t.Errorf("CacheMisses(%d)+CacheHits(%d) != %d", stats.CacheMisses, stats.CacheHits, workers)
	}
}
