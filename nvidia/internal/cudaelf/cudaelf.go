// Package cudaelf opens CUDA ELF images with [debug/elf].
//
// Legacy NVIDIA ELF (OS ABI 0x33, ABI version 7) stores the toolkit version
// in the header's e_version: nvcc 12.6 writes 126 and 12.9 writes 129.
// [elf.NewFile] accepts only EV_CURRENT there and rejects every such image
// with "mismatched ELF version". [NewFile] reads those images as if
// e_version were EV_CURRENT, without modifying the underlying data.
package cudaelf

import (
	"debug/elf"
	"encoding/binary"
	"io"
)

// Header offsets of the legacy CUDA fields; e_machine and e_version sit at
// the same offsets in both ELF classes.
const (
	osabiCUDA   = 0x33
	abiLegacy   = 7
	versionOff  = 20
	versionSize = 4
)

// NewFile opens the ELF image in r, as [elf.NewFile] does, reading a legacy
// CUDA header's e_version as EV_CURRENT.
func NewFile(r io.ReaderAt) (*elf.File, error) {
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
