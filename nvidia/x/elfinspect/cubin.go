package elfinspect

import (
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
)

// Header offsets of the legacy CUDA fields. e_machine and e_version sit at
// the same offsets in both ELF classes.
const (
	osabiCUDA   = 0x33
	abiLegacy   = 7
	versionOff  = 20
	versionSize = 4
)

// OpenCubin opens the CUDA ELF image in r, as [elf.NewFile] does.
//
// Legacy NVIDIA ELF (OS ABI 0x33, ABI version 7) stores the toolkit version
// in the header's e_version: nvcc 12.6 writes 126 and 12.9 writes 129.
// [elf.NewFile] accepts only EV_CURRENT there and rejects every such image
// with "mismatched ELF version". OpenCubin reads that field as EV_CURRENT
// while parsing; it never writes to r, so a checksum of the image (such as
// cuptiGetCubinCrc) still sees the original bytes. Any other image,
// including a non-CUDA one, is opened unchanged.
func OpenCubin(r io.ReaderAt) (*elf.File, error) {
	if v, ok := legacyVersion(r); ok && v > uint32(elf.EV_CURRENT) {
		r = &currentVersion{r}
	}
	return elf.NewFile(r)
}

// legacyVersion returns the e_version of a little-endian legacy CUDA header.
func legacyVersion(r io.ReaderAt) (uint32, bool) {
	var hdr [versionOff + versionSize]byte
	if _, err := r.ReadAt(hdr[:], 0); err != nil {
		return 0, false
	}
	if string(hdr[:len(elf.ELFMAG)]) != elf.ELFMAG ||
		hdr[elf.EI_DATA] != byte(elf.ELFDATA2LSB) ||
		hdr[elf.EI_OSABI] != osabiCUDA || hdr[elf.EI_ABIVERSION] != abiLegacy ||
		elf.Machine(binary.LittleEndian.Uint16(hdr[18:20])) != elf.EM_CUDA {
		return 0, false
	}
	return binary.LittleEndian.Uint32(hdr[versionOff:]), true
}

// currentVersion is an [io.ReaderAt] that reads e_version as EV_CURRENT.
type currentVersion struct {
	r io.ReaderAt
}

func (c *currentVersion) ReadAt(p []byte, off int64) (int, error) {
	n, err := c.r.ReadAt(p, off)
	var v [versionSize]byte
	binary.LittleEndian.PutUint32(v[:], uint32(elf.EV_CURRENT))
	for i := range v {
		if j := versionOff + int64(i) - off; j >= 0 && j < int64(n) {
			p[j] = v[i]
		}
	}
	return n, err
}

// Arch returns the SM number the CUDA ELF header in r records, such as 90
// for sm_90a or 121 for sm_121a. From ELF ABI version 8 (CUDA 13) the
// number is bits 8-15 of e_flags, and before it bits 0-7. The feature
// suffix is not decoded. Arch returns an error for an image that is not
// a little-endian CUDA ELF or records no SM.
func Arch(r io.ReaderAt) (int, error) {
	var hdr [52]byte
	if _, err := r.ReadAt(hdr[:], 0); err != nil {
		return 0, fmt.Errorf("elfinspect: read header: %w", err)
	}
	if string(hdr[:len(elf.ELFMAG)]) != elf.ELFMAG || hdr[elf.EI_DATA] != byte(elf.ELFDATA2LSB) ||
		elf.Machine(binary.LittleEndian.Uint16(hdr[18:20])) != elf.EM_CUDA {
		return 0, errors.New("elfinspect: not a little-endian CUDA ELF image")
	}
	off := 48 // e_flags in a 64-bit header
	if hdr[elf.EI_CLASS] == byte(elf.ELFCLASS32) {
		off = 36
	}
	flags := binary.LittleEndian.Uint32(hdr[off:])
	sm := flags & 0xff
	if hdr[elf.EI_ABIVERSION] >= 8 {
		sm = flags >> 8 & 0xff
	}
	if sm == 0 {
		return 0, fmt.Errorf("elfinspect: e_flags %#x records no SM", flags)
	}
	return int(sm), nil
}
