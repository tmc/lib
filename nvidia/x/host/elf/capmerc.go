package elf

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
)

const (
	// CapmercPrefix is the ELF section name prefix for CUDA capmerc sections.
	CapmercPrefix = ".nv.capmerc."

	// CapmercTextPrefix is the ELF section name prefix for per-kernel capmerc
	// text mirror sections.
	CapmercTextPrefix = ".nv.capmerc.text."

	// MinDriverCapmercCompatBug is the minimum CUDA driver version (13.5 = 13050)
	// whose Mercury/CapMerc finalizer rejects pre-13.5 cubins with nulled
	// .nv.capmerc.* sections ("Finalization failed 'unsupported elf type'") and
	// poisons the immediately following module load with CUDA_ERROR_UNKNOWN.
	MinDriverCapmercCompatBug = 13050
)

// ErrStaleCapmerc is wrapped by [*CapmercError] when a cubin contains
// .nv.capmerc.* sections that would become stale after patching .text.<kernel>.
var ErrStaleCapmerc = errors.New("elfinspect: stale .nv.capmerc section")

// ErrCapmercStripUnsupported is returned when refusing to strip .nv.capmerc.*
// sections from a pre-13.5 cubin targeting a CUDA >= 13.5 driver (version >= 13050).
var ErrCapmercStripUnsupported = errors.New("elfinspect: cannot strip .nv.capmerc from pre-13.5 cubin on CUDA >= 13.5 driver")

var activeDriverVersionFn atomic.Pointer[func() int]

// SetDriverVersionFunc registers a callback returning the active CUDA driver
// version (as reported by cuDriverGetVersion, e.g. 13050 for CUDA 13.5, or 0
// when no driver is loaded). Package cuda registers this at init time so host
// packages stay free of a driver import while still guarding live processes.
func SetDriverVersionFunc(fn func() int) {
	if fn == nil {
		activeDriverVersionFn.Store(nil)
		return
	}
	activeDriverVersionFn.Store(&fn)
}

// ActiveDriverVersion returns the active CUDA driver version reported by the
// registered callback, or 0 if no driver is loaded.
func ActiveDriverVersion() int {
	if p := activeDriverVersionFn.Load(); p != nil && *p != nil {
		return (*p)()
	}
	return 0
}

// CubinToolkitVersion returns the CUDA toolkit (major, minor) recorded in cubin
// r, checking .note.nv.tkinfo, .note.nv.cuinfo, and legacy ABI v7 e_version.
func CubinToolkitVersion(r io.ReaderAt) (major, minor int, ok bool) {
	if r == nil {
		return 0, 0, false
	}
	f, err := OpenCubin(r)
	if err != nil {
		return 0, 0, false
	}
	defer f.Close()
	for _, s := range f.Sections {
		if s.Type != elf.SHT_NOTE {
			continue
		}
		if s.Name == ".note.nv.tkinfo" {
			data, err := s.Data()
			if err == nil {
				if maj, min, found := ParseTkinfoVersion(data); found {
					return maj, min, true
				}
			}
		}
	}
	for _, s := range f.Sections {
		if s.Type != elf.SHT_NOTE || s.Name != ".note.nv.cuinfo" {
			continue
		}
		data, err := s.Data()
		if err == nil {
			if maj, min, found := ParseCuinfoVersion(data); found {
				return maj, min, true
			}
		}
	}
	if v, legacy := legacyVersion(r); legacy && v >= 70 && v < 1000 {
		return int(v / 10), int(v % 10), true
	}
	return 0, 0, false
}

// ParseTkinfoVersion extracts the CUDA toolkit major.minor from a .note.nv.tkinfo
// section payload (e.g. "Cuda compilation tools, release 13.0, V13.0.88").
func ParseTkinfoVersion(data []byte) (major, minor int, ok bool) {
	const marker = "release "
	idx := bytes.Index(data, []byte(marker))
	if idx < 0 {
		return 0, 0, false
	}
	rest := string(data[idx+len(marker):])
	end := strings.IndexAny(rest, ", \x00\r\n")
	if end >= 0 {
		rest = rest[:end]
	}
	majStr, minStr, found := strings.Cut(rest, ".")
	if !found {
		return 0, 0, false
	}
	maj, err1 := strconv.Atoi(majStr)
	min, err2 := strconv.Atoi(minStr)
	if err1 != nil || err2 != nil || maj <= 0 || min < 0 {
		return 0, 0, false
	}
	return maj, min, true
}

// ParseCuinfoVersion extracts the CUDA toolkit major.minor from a .note.nv.cuinfo
// ELF note payload (desc uint16 at offset 4 encodes major*10+minor, e.g. 130 -> 13.0).
func ParseCuinfoVersion(data []byte) (major, minor int, ok bool) {
	// Standard 32-bit ELF note header: namesz(4), descsz(4), type(4), name, desc.
	for off := 0; off+12 <= len(data); {
		namesz := int(binary.LittleEndian.Uint32(data[off : off+4]))
		descsz := int(binary.LittleEndian.Uint32(data[off+4 : off+8]))
		nameOff := off + 12
		descOff := nameOff + ((namesz + 3) &^ 3)
		nextOff := descOff + ((descsz + 3) &^ 3)
		if descOff > len(data) || descOff+descsz > len(data) || nextOff <= off {
			break
		}
		if descsz >= 6 {
			v := binary.LittleEndian.Uint16(data[descOff+4 : descOff+6])
			if v >= 100 && v < 1000 {
				return int(v / 10), int(v % 10), true
			}
		}
		off = nextOff
	}
	return 0, 0, false
}

// CheckStripCapmercToolkit reports an error wrapping [ErrCapmercStripUnsupported]
// when driverVersion >= 13050 and a cubin built with a pre-13.5 toolkit has
// active .nv.capmerc.* sections to strip.
func CheckStripCapmercToolkit(major, minor int, hasToolkit bool, driverVersion int) error {
	if driverVersion < MinDriverCapmercCompatBug || !hasToolkit {
		return nil
	}
	if major < 13 || (major == 13 && minor < 5) {
		return fmt.Errorf("%w: cubin built with CUDA %d.%d toolkit cannot have .nv.capmerc.* stripped on CUDA %d.%d driver (%d) without triggering a finalizer error that poisons subsequent module loads; rebuild the cubin with the CUDA 13.5 toolchain",
			ErrCapmercStripUnsupported, major, minor, driverVersion/1000, (driverVersion%1000)/10, driverVersion)
	}
	return nil
}

// CapmercSection describes one .nv.capmerc.* section in a cubin.
type CapmercSection struct {
	Index  elf.SectionIndex
	Name   string
	Kernel string // kernel name after ".nv.capmerc.text.", if any
	Type   elf.SectionType
	Flags  elf.SectionFlag
	Offset uint64
	Size   uint64
}

// CapmercError reports .nv.capmerc.* sections that cannot be left stale
// when patching a cubin.
type CapmercError struct {
	Sections []CapmercSection
}

func (e *CapmercError) Error() string {
	if len(e.Sections) == 0 {
		return ErrStaleCapmerc.Error()
	}
	names := make([]string, len(e.Sections))
	for i, s := range e.Sections {
		names[i] = s.Name
	}
	return fmt.Sprintf("elfinspect: stale .nv.capmerc section: %s", strings.Join(names, ", "))
}

func (e *CapmercError) Unwrap() error { return ErrStaleCapmerc }

// CapmercMode controls how [HandleCapmerc] treats .nv.capmerc.* sections.
type CapmercMode uint8

const (
	// CapmercReject fails with [*CapmercError] if matching .nv.capmerc.* sections exist.
	CapmercReject CapmercMode = iota
	// CapmercStrip neutralizes matching .nv.capmerc.* sections to SHT_NULL and zeros their bytes.
	CapmercStrip
	// CapmercKeep leaves matching .nv.capmerc.* sections untouched.
	CapmercKeep
)

// DetectCapmerc returns all active .nv.capmerc.* sections in the cubin r.
// Stripped SHT_NULL sections are ignored.
func DetectCapmerc(r io.ReaderAt) ([]CapmercSection, error) {
	if r == nil {
		return nil, errors.New("elfinspect: nil reader")
	}
	f, err := OpenCubin(r)
	if err != nil {
		return nil, fmt.Errorf("elfinspect: open cubin: %w", err)
	}
	defer f.Close()

	var out []CapmercSection
	for i, s := range f.Sections {
		if s.Type == elf.SHT_NULL || !strings.HasPrefix(s.Name, CapmercPrefix) {
			continue
		}
		out = append(out, CapmercSection{
			Index:  elf.SectionIndex(i),
			Name:   s.Name,
			Kernel: strings.TrimPrefix(s.Name, CapmercTextPrefix),
			Type:   s.Type,
			Flags:  s.Flags,
			Offset: s.Offset,
			Size:   s.Size,
		})
		if !strings.HasPrefix(s.Name, CapmercTextPrefix) {
			out[len(out)-1].Kernel = ""
		}
	}
	return out, nil
}

// RejectCapmerc returns [*CapmercError] if r contains any active .nv.capmerc.*
// section. When kernels is non-empty, only .nv.capmerc.text.<kernel> sections
// matching one of kernels are rejected.
func RejectCapmerc(r io.ReaderAt, kernels ...string) error {
	secs, err := DetectCapmerc(r)
	if err != nil {
		return err
	}
	matched := filterCapmerc(secs, kernels)
	if len(matched) > 0 {
		return &CapmercError{Sections: matched}
	}
	return nil
}

// StripCapmerc returns a copy of cubin with matching .nv.capmerc.* sections
// neutralized: their file bytes are zeroed and their section header entries are
// cleared to SHT_NULL, preserving all other section indices and offsets.
// When kernels is non-empty, only .nv.capmerc.text.<kernel> sections matching
// one of kernels are stripped.
//
// When a CUDA >= 13.5 driver (version >= 13050) is active in this process,
// StripCapmerc refuses to strip pre-13.5 cubins (see [StripCapmercForDriver]).
func StripCapmerc(cubin []byte, kernels ...string) ([]byte, []CapmercSection, error) {
	return StripCapmercForDriver(cubin, ActiveDriverVersion(), kernels...)
}

// StripCapmercForDriver behaves like [StripCapmerc], validating compatibility
// against driverVersion (as reported by cuDriverGetVersion, or 0 to skip the
// driver check). When driverVersion >= 13050 and cubin was built with a
// pre-13.5 toolkit (such as CUDA 13.0), StripCapmercForDriver returns an error
// wrapping [ErrCapmercStripUnsupported] instead of emitting a cubin whose
// finalization failure poisons subsequent module loads.
func StripCapmercForDriver(cubin []byte, driverVersion int, kernels ...string) ([]byte, []CapmercSection, error) {
	if len(cubin) == 0 {
		return nil, nil, errors.New("elfinspect: empty cubin")
	}
	secs, err := DetectCapmerc(bytes.NewReader(cubin))
	if err != nil {
		return nil, nil, err
	}
	matched := filterCapmerc(secs, kernels)
	if len(matched) == 0 {
		return bytes.Clone(cubin), nil, nil
	}
	if driverVersion >= MinDriverCapmercCompatBug {
		maj, min, ok := CubinToolkitVersion(bytes.NewReader(cubin))
		if err := CheckStripCapmercToolkit(maj, min, ok, driverVersion); err != nil {
			return nil, nil, err
		}
	}

	if len(cubin) < 64 || cubin[elf.EI_CLASS] != byte(elf.ELFCLASS64) || cubin[elf.EI_DATA] != byte(elf.ELFDATA2LSB) {
		return nil, nil, errors.New("elfinspect: strip capmerc requires 64-bit little-endian ELF")
	}
	shoff := binary.LittleEndian.Uint64(cubin[40:48])
	shentsize := binary.LittleEndian.Uint16(cubin[58:60])
	shnum := binary.LittleEndian.Uint16(cubin[60:62])
	if shentsize < 64 || overflow(shoff, uint64(shentsize)*uint64(shnum)) || shoff+uint64(shentsize)*uint64(shnum) > uint64(len(cubin)) {
		return nil, nil, errors.New("elfinspect: section header table out of bounds")
	}

	out := bytes.Clone(cubin)
	for _, s := range matched {
		if uint16(s.Index) >= shnum {
			return nil, nil, fmt.Errorf("elfinspect: section %d out of bounds", s.Index)
		}
		if s.Type != elf.SHT_NOBITS && s.Size > 0 {
			if overflow(s.Offset, s.Size) || s.Offset+s.Size > uint64(len(out)) {
				return nil, nil, fmt.Errorf("elfinspect: section %q range [%d, +%d) out of bounds", s.Name, s.Offset, s.Size)
			}
			clear(out[s.Offset : s.Offset+s.Size])
		}
		hdrOff := shoff + uint64(s.Index)*uint64(shentsize)
		clear(out[hdrOff : hdrOff+uint64(shentsize)])
	}

	f, err := OpenCubin(bytes.NewReader(out))
	if err != nil {
		return nil, nil, fmt.Errorf("elfinspect: verify stripped cubin: %w", err)
	}
	f.Close()
	return out, matched, nil
}

// HandleCapmerc applies mode to matching .nv.capmerc.* sections in cubin.
// It never mutates the input slice.
func HandleCapmerc(cubin []byte, mode CapmercMode, kernels ...string) ([]byte, []CapmercSection, error) {
	switch mode {
	case CapmercReject:
		secs, err := DetectCapmerc(bytes.NewReader(cubin))
		if err != nil {
			return nil, nil, err
		}
		matched := filterCapmerc(secs, kernels)
		if len(matched) > 0 {
			return nil, matched, &CapmercError{Sections: matched}
		}
		return bytes.Clone(cubin), nil, nil
	case CapmercStrip:
		return StripCapmerc(cubin, kernels...)
	case CapmercKeep:
		secs, err := DetectCapmerc(bytes.NewReader(cubin))
		if err != nil {
			return nil, nil, err
		}
		return bytes.Clone(cubin), filterCapmerc(secs, kernels), nil
	default:
		return nil, nil, fmt.Errorf("elfinspect: unknown capmerc mode %d", mode)
	}
}

func filterCapmerc(secs []CapmercSection, kernels []string) []CapmercSection {
	if len(kernels) == 0 {
		return secs
	}
	var out []CapmercSection
	for _, s := range secs {
		if s.Kernel != "" && slices.Contains(kernels, s.Kernel) {
			out = append(out, s)
		}
	}
	return out
}
