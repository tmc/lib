package elf

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
)

const (
	// FatbinMagic is the 32-bit little-endian magic number at the start of an
	// NVIDIA fatbinary container.
	FatbinMagic uint32 = 0xBA55ED50

	fatbinHeaderSize = 16
	fatbinEntrySize  = 64

	fatbinFlagCompressLZ4  uint64 = 0x2000
	fatbinFlagCompressZstd uint64 = 0x8000
	fatbinFlagArchSpecific uint64 = 0x100000
)

// FatbinKind identifies the payload kind of a fatbinary entry.
type FatbinKind uint16

const (
	FatbinKindPTX   FatbinKind = 1
	FatbinKindCUBIN FatbinKind = 2
)

func (k FatbinKind) String() string {
	switch k {
	case FatbinKindPTX:
		return "PTX"
	case FatbinKindCUBIN:
		return "CUBIN"
	default:
		return fmt.Sprintf("kind(%d)", uint16(k))
	}
}

var (
	// ErrNotFatbin is wrapped by [*FatbinError] when input lacks [FatbinMagic].
	ErrNotFatbin = errors.New("elfinspect: not a fatbin container")

	// ErrCompressedFatbinEntry is wrapped by [*FatbinError] when a cubin entry
	// is compressed (LZ4 or Zstd) and cannot be unwrapped without decompression.
	ErrCompressedFatbinEntry = errors.New("elfinspect: compressed fatbin entry")
)

// FatbinError describes a fatbinary container or entry error.
type FatbinError struct {
	Offset int
	Kind   FatbinKind
	Arch   int
	Err    error
}

func (e *FatbinError) Error() string {
	if e.Arch != 0 {
		return fmt.Sprintf("elfinspect: fatbin %s sm_%d at offset %d: %v", e.Kind, e.Arch, e.Offset, e.Err)
	}
	return fmt.Sprintf("elfinspect: fatbin at offset %d: %v", e.Offset, e.Err)
}

func (e *FatbinError) Unwrap() error { return e.Err }

// FatbinEntry describes one device image inside a fatbinary container.
// Header and Data alias the slice passed to [UnwrapFatbin].
type FatbinEntry struct {
	ContainerIndex   int
	EntryIndex       int
	Offset           int // byte offset of the entry header in the fatbin
	Kind             FatbinKind
	Arch             int  // numerical SM, e.g. 121
	ArchSpecific     bool // true for sm_XYa
	Major, Minor     int
	Flags            uint64
	Compressed       bool
	UncompressedSize uint64
	Header           []byte
	Data             []byte
}

// IsFatbin reports whether data begins with [FatbinMagic].
func IsFatbin(data []byte) bool {
	return len(data) >= 4 && binary.LittleEndian.Uint32(data[:4]) == FatbinMagic
}

// UnwrapFatbin parses one or more concatenated fatbinary containers in data.
// It returns [*FatbinError] wrapping [ErrNotFatbin] if data does not start
// with [FatbinMagic].
func UnwrapFatbin(data []byte) ([]FatbinEntry, error) {
	if len(data) < 4 || binary.LittleEndian.Uint32(data[:4]) != FatbinMagic {
		return nil, &FatbinError{Offset: 0, Err: ErrNotFatbin}
	}
	var entries []FatbinEntry
	containerIdx := 0
	for pos := 0; pos < len(data); {
		if len(data)-pos < fatbinHeaderSize {
			return nil, &FatbinError{Offset: pos, Err: errors.New("truncated container header")}
		}
		if m := binary.LittleEndian.Uint32(data[pos:]); m != FatbinMagic {
			return nil, &FatbinError{Offset: pos, Err: fmt.Errorf("bad magic %#x", m)}
		}
		hsize := int(binary.LittleEndian.Uint16(data[pos+6:]))
		size := binary.LittleEndian.Uint64(data[pos+8:])
		if hsize < fatbinHeaderSize || hsize > len(data)-pos || size > uint64(len(data)-pos-hsize) {
			return nil, &FatbinError{Offset: pos, Err: errors.New("container overruns data")}
		}
		start := pos + hsize
		end := start + int(size)
		entryIdx := 0
		for p := start; p < end; {
			if end-p < fatbinEntrySize {
				return nil, &FatbinError{Offset: p, Err: errors.New("truncated entry header")}
			}
			kind := FatbinKind(binary.LittleEndian.Uint16(data[p:]))
			ehsize := int(binary.LittleEndian.Uint32(data[p+4:]))
			psize := binary.LittleEndian.Uint64(data[p+8:])
			if ehsize < fatbinEntrySize || ehsize > end-p || psize > uint64(end-p-ehsize) {
				return nil, &FatbinError{Offset: p, Kind: kind, Err: errors.New("entry overruns container")}
			}
			flags := binary.LittleEndian.Uint64(data[p+40:])
			sm := int(binary.LittleEndian.Uint32(data[p+28:]))
			compressed := flags&(fatbinFlagCompressLZ4|fatbinFlagCompressZstd) != 0
			var usize uint64
			if compressed {
				csize := binary.LittleEndian.Uint32(data[p+16:])
				if uint64(csize) > psize {
					return nil, &FatbinError{
						Offset: p,
						Kind:   kind,
						Arch:   sm,
						Err:    fmt.Errorf("compressed size %d exceeds payload %d", csize, psize),
					}
				}
				usize = binary.LittleEndian.Uint64(data[p+56:])
			}
			entries = append(entries, FatbinEntry{
				ContainerIndex:   containerIdx,
				EntryIndex:       entryIdx,
				Offset:           p,
				Kind:             kind,
				Arch:             sm,
				ArchSpecific:     flags&fatbinFlagArchSpecific != 0,
				Minor:            int(binary.LittleEndian.Uint16(data[p+24:])),
				Major:            int(binary.LittleEndian.Uint16(data[p+26:])),
				Flags:            flags,
				Compressed:       compressed,
				UncompressedSize: usize,
				Header:           data[p : p+ehsize],
				Data:             data[p+ehsize : p+ehsize+int(psize)],
			})
			p += ehsize + int(psize)
			entryIdx++
		}
		pos = end
		containerIdx++
	}
	if len(entries) == 0 {
		return nil, &FatbinError{Offset: 0, Err: errors.New("no entries")}
	}
	return entries, nil
}

// UnwrapCubins returns all uncompressed [FatbinKindCUBIN] entries in data.
// It returns [*FatbinError] wrapping [ErrCompressedFatbinEntry] if any cubin
// entry is compressed.
func UnwrapCubins(data []byte) ([]FatbinEntry, error) {
	entries, err := UnwrapFatbin(data)
	if err != nil {
		return nil, err
	}
	var cubins []FatbinEntry
	for _, e := range entries {
		if e.Kind != FatbinKindCUBIN {
			continue
		}
		if e.Compressed {
			return nil, &FatbinError{
				Offset: e.Offset,
				Kind:   e.Kind,
				Arch:   e.Arch,
				Err:    ErrCompressedFatbinEntry,
			}
		}
		cubins = append(cubins, e)
	}
	return cubins, nil
}

// RewrapFatbin rebuilds orig, calling replace for each entry.
// If replace is nil or returns nil, nil for an entry, that entry is preserved
// verbatim. Otherwise the returned bytes replace the entry payload, compression
// flags are cleared, and entry/container sizes are updated.
func RewrapFatbin(orig []byte, replace func(FatbinEntry) ([]byte, error)) ([]byte, error) {
	entries, err := UnwrapFatbin(orig)
	if err != nil {
		return nil, err
	}

	// Group entries by ContainerIndex to rebuild each container header.
	var out bytes.Buffer
	pos := 0
	entryCursor := 0
	for containerIdx := 0; pos < len(orig); containerIdx++ {
		hsize := int(binary.LittleEndian.Uint16(orig[pos+6:]))
		oldSize := int(binary.LittleEndian.Uint64(orig[pos+8:]))
		containerEnd := pos + hsize + oldSize

		chdr := bytes.Clone(orig[pos : pos+hsize])
		var body bytes.Buffer
		for entryCursor < len(entries) && entries[entryCursor].ContainerIndex == containerIdx {
			e := entries[entryCursor]
			entryCursor++

			var replacement []byte
			if replace != nil {
				replacement, err = replace(e)
				if err != nil {
					return nil, err
				}
			}
			if replacement == nil {
				body.Write(e.Header)
				body.Write(e.Data)
				continue
			}

			ehdr := bytes.Clone(e.Header)
			binary.LittleEndian.PutUint64(ehdr[8:], uint64(len(replacement)))
			binary.LittleEndian.PutUint32(ehdr[16:], 0)
			flags := binary.LittleEndian.Uint64(ehdr[40:])
			flags &^= fatbinFlagCompressLZ4 | fatbinFlagCompressZstd
			binary.LittleEndian.PutUint64(ehdr[40:], flags)
			binary.LittleEndian.PutUint64(ehdr[56:], 0)
			body.Write(ehdr)
			body.Write(replacement)
		}

		binary.LittleEndian.PutUint64(chdr[8:], uint64(body.Len()))
		out.Write(chdr)
		out.Write(body.Bytes())
		pos = containerEnd
	}
	return out.Bytes(), nil
}

// WrapCubinFatbin wraps a single ELF cubin image into a valid fatbinary container.
func WrapCubinFatbin(cubin []byte, archSpecific bool) ([]byte, error) {
	sm, err := Arch(bytes.NewReader(cubin))
	if err != nil {
		return nil, err
	}
	f, err := OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		return nil, fmt.Errorf("elfinspect: open cubin: %w", err)
	}
	abi := f.ABIVersion
	f.Close()

	var ehdr [fatbinEntrySize]byte
	binary.LittleEndian.PutUint16(ehdr[0:], uint16(FatbinKindCUBIN))
	binary.LittleEndian.PutUint16(ehdr[2:], 0x0101)
	binary.LittleEndian.PutUint32(ehdr[4:], fatbinEntrySize)
	binary.LittleEndian.PutUint64(ehdr[8:], uint64(len(cubin)))
	binary.LittleEndian.PutUint16(ehdr[24:], uint16(abi))
	binary.LittleEndian.PutUint16(ehdr[26:], 1)
	binary.LittleEndian.PutUint32(ehdr[28:], uint32(sm))
	if archSpecific {
		binary.LittleEndian.PutUint64(ehdr[40:], fatbinFlagArchSpecific)
	}

	var chdr [fatbinHeaderSize]byte
	binary.LittleEndian.PutUint32(chdr[0:], FatbinMagic)
	binary.LittleEndian.PutUint16(chdr[4:], 1)
	binary.LittleEndian.PutUint16(chdr[6:], fatbinHeaderSize)
	binary.LittleEndian.PutUint64(chdr[8:], uint64(fatbinEntrySize+len(cubin)))

	out := make([]byte, 0, fatbinHeaderSize+fatbinEntrySize+len(cubin))
	out = append(out, chdr[:]...)
	out = append(out, ehdr[:]...)
	out = append(out, cubin...)
	return out, nil
}

// PatchFatbinCubins unwraps a fatbinary (or accepts a raw cubin directly),
// applies mode to any .nv.capmerc.* sections, invokes patch on each cubin,
// and re-wraps patched cubins back into a fatbinary if data was a fatbinary.
func PatchFatbinCubins(data []byte, mode CapmercMode, patch func(entry FatbinEntry, cubin []byte) ([]byte, error)) ([]byte, error) {
	if !IsFatbin(data) {
		clean, _, err := HandleCapmerc(data, mode)
		if err != nil {
			return nil, err
		}
		if patch == nil {
			return clean, nil
		}
		return patch(FatbinEntry{Kind: FatbinKindCUBIN}, clean)
	}
	return RewrapFatbin(data, func(e FatbinEntry) ([]byte, error) {
		if e.Kind != FatbinKindCUBIN {
			return nil, nil
		}
		if e.Compressed {
			return nil, &FatbinError{
				Offset: e.Offset,
				Kind:   e.Kind,
				Arch:   e.Arch,
				Err:    ErrCompressedFatbinEntry,
			}
		}
		clean, _, err := HandleCapmerc(e.Data, mode)
		if err != nil {
			return nil, err
		}
		if patch == nil {
			return clean, nil
		}
		return patch(e, clean)
	})
}
