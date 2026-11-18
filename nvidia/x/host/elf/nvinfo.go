package elf

import (
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// EIATTR record formats. Only FormatSVal records carry a 16-bit size and a
// payload of that many bytes. FormatNVal, FormatBVal and FormatHVal records
// are four bytes in all: the format, the attribute and a 16-bit value.
const (
	FormatNVal = 0x01
	FormatBVal = 0x02
	FormatHVal = 0x03
	FormatSVal = 0x04
)

// EIATTR attributes that [Kernels] decodes.
const (
	AttrMaxThreads     = 0x05 // EIATTR_MAX_THREADS: maximum CTA shape, three uint32
	AttrParamCBank     = 0x0a // EIATTR_PARAM_CBANK: where the parameters sit in constant bank 0
	AttrReqNTID        = 0x10 // EIATTR_REQNTID: required CTA shape, three uint32
	AttrFrameSize      = 0x11 // EIATTR_FRAME_SIZE: per-thread stack frame bytes, in .nv.info
	AttrKParamInfo     = 0x17 // EIATTR_KPARAM_INFO: one kernel parameter
	AttrCBankParamSize = 0x19 // EIATTR_CBANK_PARAM_SIZE: parameter bytes
	AttrMaxRegCount    = 0x1b // EIATTR_MAXREG_COUNT: register ceiling
	AttrRegCount       = 0x2f // EIATTR_REGCOUNT: registers per thread, in .nv.info
)

// An NVInfoRecord is one EIATTR record of a .nv.info section. For a
// FormatSVal record Value is its payload; for the others it is the 16-bit
// value, little-endian.
type NVInfoRecord struct {
	Format, Attr byte
	Value        []byte
}

// ErrNVInfo reports a malformed .nv.info section.
var ErrNVInfo = errors.New("malformed .nv.info")

// NVInfoRecords splits a .nv.info section into its records. At a record of
// unknown format, or one that runs past the section, it returns the records
// before it and an error wrapping [ErrNVInfo].
func NVInfoRecords(data []byte) ([]NVInfoRecord, error) {
	var recs []NVInfoRecord
	for i := 0; i < len(data); {
		if i+4 > len(data) {
			return recs, fmt.Errorf("%w: %d trailing bytes at offset %d", ErrNVInfo, len(data)-i, i)
		}
		r := NVInfoRecord{Format: data[i], Attr: data[i+1]}
		switch r.Format {
		case FormatNVal, FormatBVal, FormatHVal:
			r.Value = data[i+2 : i+4]
			i += 4
		case FormatSVal:
			n := int(binary.LittleEndian.Uint16(data[i+2 : i+4]))
			if i+4+n > len(data) {
				return recs, fmt.Errorf("%w: record at offset %d needs %d bytes, has %d", ErrNVInfo, i, n, len(data)-i-4)
			}
			r.Value = data[i+4 : i+4+n]
			i += 4 + n
		default:
			return recs, fmt.Errorf("%w: unknown record format %#x at offset %d", ErrNVInfo, r.Format, i)
		}
		recs = append(recs, r)
	}
	return recs, nil
}

// A Kernel is what a cubin records about one entry point.
type Kernel struct {
	Name string

	// ReqNTID is the CTA shape the kernel was compiled for
	// (.reqntid, or fixed by a compiler such as tileiras); a launch
	// with any other block shape fails. It is all zero when the
	// cubin requires none.
	ReqNTID [3]int

	// MaxNTID is the largest CTA shape (.maxntid); all zero when absent.
	MaxNTID [3]int

	MaxReg      int // register ceiling (EIATTR_MAXREG_COUNT); 0 when absent
	Registers   int // registers per thread (EIATTR_REGCOUNT); 0 when absent
	FrameBytes  int // per-thread stack frame (EIATTR_FRAME_SIZE); -1 when absent
	SharedBytes int // static shared memory: the size of .nv.shared.<name>
	ParamBytes  int // parameter bytes (EIATTR_CBANK_PARAM_SIZE); 0 when absent

	// ParamBank is the offset of the parameters in constant bank 0
	// (EIATTR_PARAM_CBANK), so parameter Offset o is read as
	// c[0x0][ParamBank+o]. It is 0x160 through Hopper and 0x380 on
	// sm_100 and later, and 0 when the attribute is absent.
	ParamBank int

	Params []Param // parameters (EIATTR_KPARAM_INFO), in ordinal order
}

// A Param is one kernel parameter's place in the parameter buffer.
type Param struct {
	Ordinal, Offset, Size int
}

// Kernels reads the entry points of a cubin opened with [OpenCubin]: one
// per .text.<name> section, with the facts of its .nv.info.<name> section
// and of the module-wide .nv.info. A malformed .nv.info section is an
// error naming it; an attribute Kernels does not decode is skipped.
func Kernels(f *elf.File) ([]Kernel, error) {
	var ks []Kernel
	byName := make(map[string]*Kernel)
	for _, s := range f.Sections {
		if name, ok := strings.CutPrefix(s.Name, ".text."); ok && name != "" && !strings.HasPrefix(name, "$__internal_") {
			ks = append(ks, Kernel{Name: name, FrameBytes: -1})
		}
	}
	for i := range ks {
		byName[ks[i].Name] = &ks[i]
	}
	for _, s := range f.Sections {
		if name, ok := strings.CutPrefix(s.Name, ".nv.shared."); ok {
			if k := byName[name]; k != nil {
				k.SharedBytes = int(s.Size)
			}
		}
	}
	for _, s := range f.Sections {
		name, ok := strings.CutPrefix(s.Name, ".nv.info.")
		k := byName[name]
		if !ok || k == nil {
			continue
		}
		recs, err := sectionRecords(s)
		if err != nil {
			return nil, err
		}
		if err := k.decode(recs); err != nil {
			return nil, fmt.Errorf("elfinspect: %s: %w", s.Name, err)
		}
	}
	if s := f.Section(".nv.info"); s != nil {
		recs, err := sectionRecords(s)
		if err != nil {
			return nil, err
		}
		syms, err := f.Symbols()
		if err != nil && !errors.Is(err, elf.ErrNoSymbols) {
			return nil, fmt.Errorf("elfinspect: read symbols: %w", err)
		}
		for _, r := range recs {
			attr := ""
			switch {
			case r.Format != FormatSVal:
				continue
			case r.Attr == AttrRegCount:
				attr = "EIATTR_REGCOUNT"
			case r.Attr == AttrFrameSize:
				attr = "EIATTR_FRAME_SIZE"
			default:
				continue
			}
			if len(r.Value) != 8 {
				return nil, fmt.Errorf("elfinspect: .nv.info: %w: %s of %d bytes", ErrNVInfo, attr, len(r.Value))
			}
			// debug/elf omits the null symbol, so ELF index n is syms[n-1].
			idx := binary.LittleEndian.Uint32(r.Value)
			if idx == 0 || int(idx) > len(syms) {
				return nil, fmt.Errorf("elfinspect: .nv.info: %w: %s symbol %d of %d", ErrNVInfo, attr, idx, len(syms))
			}
			k := byName[syms[idx-1].Name]
			if k == nil {
				continue
			}
			v := int(binary.LittleEndian.Uint32(r.Value[4:]))
			if r.Attr == AttrRegCount {
				k.Registers = v
			} else {
				k.FrameBytes = v
			}
		}
	}
	return ks, nil
}

func sectionRecords(s *elf.Section) ([]NVInfoRecord, error) {
	data, err := s.Data()
	if err != nil {
		return nil, fmt.Errorf("elfinspect: read %s: %w", s.Name, err)
	}
	recs, err := NVInfoRecords(data)
	if err != nil {
		return nil, fmt.Errorf("elfinspect: %s: %w", s.Name, err)
	}
	return recs, nil
}

// decode sets k's fields from the records of its .nv.info.<name> section.
func (k *Kernel) decode(recs []NVInfoRecord) error {
	for _, r := range recs {
		v := r.Value
		switch r.Attr {
		case AttrReqNTID, AttrMaxThreads:
			if r.Format != FormatSVal || len(v) != 12 {
				return fmt.Errorf("%w: attribute %#x: want 12 bytes, have %d", ErrNVInfo, r.Attr, len(v))
			}
			dim := [3]int{int(le32(v)), int(le32(v[4:])), int(le32(v[8:]))}
			if r.Attr == AttrReqNTID {
				k.ReqNTID = dim
			} else {
				k.MaxNTID = dim
			}
		case AttrMaxRegCount, AttrCBankParamSize:
			if r.Format != FormatHVal {
				return fmt.Errorf("%w: attribute %#x: format %#x, want HVAL", ErrNVInfo, r.Attr, r.Format)
			}
			if r.Attr == AttrMaxRegCount {
				k.MaxReg = int(binary.LittleEndian.Uint16(v))
			} else {
				k.ParamBytes = int(binary.LittleEndian.Uint16(v))
			}
		case AttrParamCBank:
			// Section symbol index (4 bytes), then the offset (2) and the
			// size (2) of the parameters in the bank.
			if r.Format != FormatSVal || len(v) != 8 {
				return fmt.Errorf("%w: EIATTR_PARAM_CBANK: want 8 bytes, have %d", ErrNVInfo, len(v))
			}
			k.ParamBank = int(binary.LittleEndian.Uint16(v[4:]))
		case AttrKParamInfo:
			// Index (4 bytes), ordinal (2), offset (2), then a word whose
			// top 14 bits are the size in bytes.
			if r.Format != FormatSVal || len(v) != 12 {
				return fmt.Errorf("%w: EIATTR_KPARAM_INFO: want 12 bytes, have %d", ErrNVInfo, len(v))
			}
			k.Params = append(k.Params, Param{
				Ordinal: int(binary.LittleEndian.Uint16(v[4:])),
				Offset:  int(binary.LittleEndian.Uint16(v[6:])),
				Size:    int(le32(v[8:]) >> 18),
			})
		}
	}
	slices.SortFunc(k.Params, func(a, b Param) int { return a.Ordinal - b.Ordinal })
	return nil
}

func le32(b []byte) uint32 { return binary.LittleEndian.Uint32(b) }
