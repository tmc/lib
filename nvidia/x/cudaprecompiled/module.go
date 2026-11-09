package cudaprecompiled

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"slices"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/internal/precompile"
	"github.com/tmc/lib/nvidia/x/nvfatbinx"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// A Module is CUDA C++ device code with an optional precompiled image.
// The fields must not change after the first call to Load.
type Module struct {
	// Image is the precompiled code, or nil.
	Image []byte
	// Sum identifies the sources and options Image was built from.
	Sum string
	// ImageSum is the SHA-256 of Image, as "sha256:<hex>". Load uses an
	// image only if it matches, so an image copied from another build, or
	// left by a generate run that failed partway, is never paired with
	// another image's Sum.
	ImageSum string
	// Compiler identifies the compilers that built Image, such as
	// "nvrtc 13.0 nvfatbin 13.0". It is informational: Load does not
	// compare it with the installed compiler, which would mean loading
	// NVRTC.
	Compiler string
	// Exact restricts Image to machine code built for exactly the
	// device's target, as [nvrtcx.NativeTarget] names it: an sm_90a
	// cubin for compute capability 9.0, an sm_89 cubin for 8.9. Without
	// Exact the driver may run other compatible code in Image, such as
	// sm_80 machine code on an sm_86 device or PTX it compiles. With
	// Exact, the code that runs from Image is the code compiling the
	// sources for the device would produce with the same compiler.
	Exact bool

	// Files holds the sources and headers.
	Files fs.FS
	// Sources are the translation units, as paths in Files.
	Sources []string
	// Headers are the headers the sources may include, as paths in Files.
	Headers []string
	// Include are include directories, as paths in Files.
	Include []string
	// Options are other NVRTC options, such as -DN=4 or -std=c++17.
	Options []string
	// NoLTO links several sources without link-time optimization.
	NoLTO bool
	// Names maps name expressions, such as "scale<float>", to the lowered
	// names in Image.
	Names map[string]string

	mu       sync.Mutex
	compiled map[string]string // lowered names from the last compile
}

func (m *Module) config() *precompile.Config {
	names := slices.Sorted(maps.Keys(m.Names))
	return &precompile.Config{
		Files:   m.Files,
		Sources: m.Sources,
		Headers: m.Headers,
		Include: m.Include,
		Options: m.Options,
		Names:   names,
		NoLTO:   m.NoLTO,
	}
}

// SourceHash returns the digest of the sources, headers, options and name
// expressions. It uses the same format as Sum. It excludes target
// architectures, which Load checks against Image itself, and compiler
// versions, which Compiler records. Callers can compare it with a generated
// binding's expected inputs before loading an image. It does not
// authenticate Image.
func (m *Module) SourceHash() (string, error) {
	if m == nil || m.Files == nil {
		return "", fmt.Errorf("cudaprecompiled: missing source files")
	}
	sum, err := m.config().Sum()
	if err != nil {
		return "", fmt.Errorf("cudaprecompiled: %w", err)
	}
	return sum, nil
}

// Stale reports whether Image was built from different sources or options
// than the ones in m. A Module without an image is not stale.
func (m *Module) Stale() (bool, error) {
	if m.Image == nil {
		return false, nil
	}
	sum, err := m.SourceHash()
	if err != nil {
		return false, err
	}
	return sum != m.Sum, nil
}

// ErrUnusable reports that a Module's image cannot run on a device: there
// is no image, it is stale, it has no code the device runs, or, with Exact,
// it has no machine code for the device's target.
var ErrUnusable = errors.New("image unusable")

// Load loads the module on dev. It uses Image if [Module.LoadImage] can;
// otherwise it compiles the sources with NVRTC for dev's target, as
// [nvrtcx.NativeTarget] names it.
func (m *Module) Load(dev *cuda.Device) (*cuda.Module, error) {
	mod, err := m.LoadImage(dev)
	if err == nil || !errors.Is(err, ErrUnusable) {
		return mod, err
	}
	return m.compile(dev)
}

// LoadImage loads Image on dev without compiling. If Image cannot be used,
// it returns an error wrapping [ErrUnusable] that says why, and the caller
// may compile the sources instead.
func (m *Module) LoadImage(dev *cuda.Device) (*cuda.Module, error) {
	if m.Image == nil {
		return nil, fmt.Errorf("cudaprecompiled: %w: no image", ErrUnusable)
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("cudaprecompiled: %w", err)
	}
	target := nvrtcx.NativeTarget(major, minor)
	if err := m.usable(target); err != nil {
		return nil, err
	}
	mod, err := cuda.LoadModule(dev, m.Image)
	if err != nil {
		if unusable(err) {
			return nil, fmt.Errorf("cudaprecompiled: %w: no code for %s: %w", ErrUnusable, target, err)
		}
		return nil, fmt.Errorf("cudaprecompiled: %w", err)
	}
	return mod, nil
}

// usable reports whether Image may be loaded on a device whose native
// target is target, such as sm_90a, short of asking the driver.
func (m *Module) usable(target string) error {
	if m.Image == nil {
		return fmt.Errorf("cudaprecompiled: %w: no image", ErrUnusable)
	}
	stale, err := m.Stale()
	if err != nil {
		return err
	}
	if stale {
		return fmt.Errorf("cudaprecompiled: %w: stale: sources or options changed since it was built", ErrUnusable)
	}
	if m.ImageSum == "" {
		return fmt.Errorf("cudaprecompiled: %w: no image digest", ErrUnusable)
	}
	if sum := ImageSum(m.Image); sum != m.ImageSum {
		return fmt.Errorf("cudaprecompiled: %w: image is %s, built as %s", ErrUnusable, sum, m.ImageSum)
	}
	if !m.Exact {
		return nil
	}
	entries, err := nvfatbinx.Inspect(m.Image)
	if err != nil {
		return fmt.Errorf("cudaprecompiled: %w: %w", ErrUnusable, err)
	}
	arch := strings.TrimPrefix(target, "sm_")
	var have []string
	for _, e := range entries {
		if e.Kind != nvfatbinx.CUBIN {
			continue
		}
		if e.Arch == arch {
			return nil
		}
		have = append(have, "sm_"+e.Arch)
	}
	if have == nil {
		have = []string{"none"}
	}
	return fmt.Errorf("cudaprecompiled: %w: no %s machine code (have %s)", ErrUnusable, target, strings.Join(have, ","))
}

// ImageSum returns the digest of image in the format of [Module.ImageSum].
func ImageSum(image []byte) string {
	h := sha256.Sum256(image)
	return "sha256:" + hex.EncodeToString(h[:])
}

// unusable reports whether err means the image has no code this device and
// driver can run, so compiling from source may still succeed. A driver
// older than the toolkit that built the image may report an invalid image
// or PTX version, or lack a PTX JIT compiler; a driver may also have PTX
// JIT compilation disabled.
func unusable(err error) bool {
	return errors.Is(err, driver.ErrNoBinaryForGpu) ||
		errors.Is(err, driver.ErrInvalidImage) ||
		errors.Is(err, driver.ErrUnsupportedPtxVersion) ||
		errors.Is(err, driver.ErrInvalidPtx) ||
		errors.Is(err, driver.ErrJitCompilerNotFound) ||
		errors.Is(err, driver.ErrJitCompilationDisabled)
}

func (m *Module) compile(dev *cuda.Device) (*cuda.Module, error) {
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("cudaprecompiled: %w", err)
	}
	code, names, err := m.config().Native(nvrtcx.NativeTarget(major, minor))
	if err != nil {
		return nil, fmt.Errorf("cudaprecompiled: %w", err)
	}
	mod, err := cuda.LoadModule(dev, code)
	if err != nil {
		return nil, fmt.Errorf("cudaprecompiled: %w", err)
	}
	m.mu.Lock()
	m.compiled = names
	m.mu.Unlock()
	return mod, nil
}

// LoweredName returns the lowered name of a name expression, for use with
// [cuda.Module.Function]. After Load compiles the sources, it returns the
// name from that compile.
func (m *Module) LoweredName(expr string) (string, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.compiled != nil {
		name, ok := m.compiled[expr]
		return name, ok
	}
	name, ok := m.Names[expr]
	return name, ok
}
