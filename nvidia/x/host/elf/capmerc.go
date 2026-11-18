package elf

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
)

const (
	// CapmercPrefix is the ELF section name prefix for CUDA capmerc sections.
	CapmercPrefix = ".nv.capmerc."

	// CapmercTextPrefix is the ELF section name prefix for per-kernel capmerc
	// text mirror sections.
	CapmercTextPrefix = ".nv.capmerc.text."
)

// ErrStaleCapmerc is wrapped by [*CapmercError] when a cubin contains
// .nv.capmerc.* sections that would become stale after patching .text.<kernel>.
var ErrStaleCapmerc = errors.New("elfinspect: stale .nv.capmerc section")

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
func StripCapmerc(cubin []byte, kernels ...string) ([]byte, []CapmercSection, error) {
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
