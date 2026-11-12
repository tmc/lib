package tileiras

import "fmt"

// checkFrame reports whether bytecode is a whole Tile IR module as far as
// its framing says: the 12-byte header, then sections that each lie
// inside bytecode, then the end marker as the last byte. It does not look
// inside a section. Every error it returns matches [ErrMalformedBytecode].
//
// cuModuleLoadDataEx takes an image without a length, and the driver
// finds the end of a Tile IR module by walking these sections. Given a
// module cut short it walks into the memory after it.
func checkFrame(bytecode []byte) error {
	if !IsBytecode(bytecode) {
		return fmt.Errorf("%w: no magic number", ErrMalformedBytecode)
	}
	const header = 12 // magic, major, minor, 16-bit tag
	if len(bytecode) < header {
		return fmt.Errorf("%w: ends in its header", ErrMalformedBytecode)
	}
	off := header
	for off < len(bytecode) {
		start := off
		id := bytecode[off] &^ sectionAligned
		aligned := bytecode[off]&sectionAligned != 0
		off++
		if id == 0 {
			if aligned {
				return fmt.Errorf("%w: bad end marker at offset %d", ErrMalformedBytecode, start)
			}
			if off != len(bytecode) {
				return fmt.Errorf("%w: %d bytes after the end marker at offset %d", ErrMalformedBytecode, len(bytecode)-off, start)
			}
			return nil
		}
		size, n := uvarint(bytecode[off:])
		if n == 0 {
			return fmt.Errorf("%w: section %d at offset %d: bad length", ErrMalformedBytecode, id, start)
		}
		off += n
		if aligned {
			align, n := uvarint(bytecode[off:])
			if n == 0 || align == 0 || align&(align-1) != 0 || align > uint64(len(bytecode)) {
				return fmt.Errorf("%w: section %d at offset %d: bad alignment", ErrMalformedBytecode, id, start)
			}
			off += n
			off += int(-uint64(off) & (align - 1))
		}
		if off > len(bytecode) || size > uint64(len(bytecode)-off) {
			return fmt.Errorf("%w: section %d at offset %d ends after the bytecode", ErrMalformedBytecode, id, start)
		}
		off += int(size)
	}
	return fmt.Errorf("%w: ends without an end marker", ErrMalformedBytecode)
}

// sectionAligned is the bit of a section's first byte that says an
// alignment follows its length.
const sectionAligned = 0x80

// uvarint decodes a little-endian base-128 integer from the start of b
// and returns it with the number of bytes read, or 0 if b holds none.
func uvarint(b []byte) (v uint64, n int) {
	for i, c := range b {
		if i == 10 {
			break
		}
		v |= uint64(c&0x7f) << (7 * i)
		if c&0x80 == 0 {
			return v, i + 1
		}
	}
	return 0, 0
}
