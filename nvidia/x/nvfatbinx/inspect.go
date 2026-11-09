package nvfatbinx

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"strconv"
)

// An Entry is one image in a fatbinary, as listed by [Inspect].
type Entry struct {
	Kind Kind // CUBIN or PTX
	// Arch is the numerical architecture, as in [Input]: "121a" for an
	// sm_121a image, which runs only on compute capability 12.1. Inspect
	// does not recognize family-specific images: sm_100f reads as "100".
	Arch string
	// Major and Minor are the image's code version: the PTX ISA version
	// for PTX, the ELF format version for a cubin.
	Major, Minor int
	Compressed   bool
	// UncompressedSize is the image size before compression, or 0 for an
	// uncompressed entry.
	UncompressedSize int
	// Data is the image, without the trailing NULs of PTX. It is nil for a
	// compressed entry; Inspect does not decompress. It aliases the data
	// passed to Inspect.
	Data []byte
}

// The container layout is a 16-byte header {magic u32, version u16,
// header size u16, entries size u64} followed by entries, each a header
// {kind u16, u16, header size u32, payload size u64, compressed size u32,
// option block offset u32, minor u16, major u16, sm u32, u32, u32,
// flags u64, u64, uncompressed size u64} of at least 64 bytes and its
// payload. The field offsets are checked against nvcc 13.4 output in
// testdata/nvcc-fill. Several containers may be concatenated.
const (
	fatbinMagic      = 0xBA55ED50
	fatbinHeaderSize = 16
	fatbinEntrySize  = 64

	fatbinKindPTX   = 1
	fatbinKindCubin = 2

	fatbinFlagCompressLZ4  = 0x2000   // older toolkits
	fatbinFlagCompressZstd = 0x8000   // nvcc 13.4 default for PTX
	fatbinFlagArchSpecific = 0x100000 // sm_XYa image
)

// Inspect lists the entries of one or more concatenated fatbinary
// containers, such as [Build] or nvcc -fatbin produces. It reads only the
// container headers and needs no CUDA library. Errors carry the byte offset
// of the bad header.
func Inspect(data []byte) ([]Entry, error) {
	var entries []Entry
	for pos := 0; pos < len(data); {
		if len(data)-pos < fatbinHeaderSize {
			return nil, fmt.Errorf("nvfatbinx: truncated container header at offset %d", pos)
		}
		if m := binary.LittleEndian.Uint32(data[pos:]); m != fatbinMagic {
			return nil, fmt.Errorf("nvfatbinx: bad magic %#x at offset %d", m, pos)
		}
		hsize := int(binary.LittleEndian.Uint16(data[pos+6:]))
		size := binary.LittleEndian.Uint64(data[pos+8:])
		if hsize < fatbinHeaderSize || hsize > len(data)-pos || uint64(len(data)-pos-hsize) < size {
			return nil, fmt.Errorf("nvfatbinx: container at offset %d overruns the data", pos)
		}
		start := pos + hsize
		end := start + int(size)
		for p := start; p < end; {
			if end-p < fatbinEntrySize {
				return nil, fmt.Errorf("nvfatbinx: truncated entry header at offset %d", p)
			}
			kind := binary.LittleEndian.Uint16(data[p:])
			ehsize := int(binary.LittleEndian.Uint32(data[p+4:]))
			psize := binary.LittleEndian.Uint64(data[p+8:])
			if ehsize < fatbinEntrySize || ehsize > end-p || uint64(end-p-ehsize) < psize {
				return nil, fmt.Errorf("nvfatbinx: entry at offset %d overruns its container", p)
			}
			e := Entry{
				Minor: int(binary.LittleEndian.Uint16(data[p+24:])),
				Major: int(binary.LittleEndian.Uint16(data[p+26:])),
			}
			switch kind {
			case fatbinKindPTX:
				e.Kind = PTX
			case fatbinKindCubin:
				e.Kind = CUBIN
			default:
				return nil, fmt.Errorf("nvfatbinx: entry at offset %d has kind %d", p, kind)
			}
			flags := binary.LittleEndian.Uint64(data[p+40:])
			e.Arch = strconv.FormatUint(uint64(binary.LittleEndian.Uint32(data[p+28:])), 10)
			if flags&fatbinFlagArchSpecific != 0 {
				e.Arch += "a"
			}
			e.Compressed = flags&(fatbinFlagCompressLZ4|fatbinFlagCompressZstd) != 0
			if e.Compressed {
				if csize := binary.LittleEndian.Uint32(data[p+16:]); uint64(csize) > psize {
					return nil, fmt.Errorf("nvfatbinx: entry at offset %d has compressed size %d beyond its payload %d", p, csize, psize)
				}
				e.UncompressedSize = int(binary.LittleEndian.Uint64(data[p+56:]))
			} else {
				payload := data[p+ehsize : p+ehsize+int(psize)]
				if e.Kind == PTX {
					payload = bytes.TrimRight(payload, "\x00")
				}
				e.Data = payload
			}
			entries = append(entries, e)
			p += ehsize + int(psize)
		}
		pos = end
	}
	if len(entries) == 0 {
		return nil, fmt.Errorf("nvfatbinx: no entries")
	}
	return entries, nil
}
