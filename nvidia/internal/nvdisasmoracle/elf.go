package nvdisasmoracle

import (
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"strings"
)

// CUDA ELF64 header constants accepted by nvdisasm.
const (
	OSABICUDA    uint8  = 0x41
	ABIVersion1  uint8  = 1
	EFlagsSM121a uint32 = 0x7908
)

// EFlags maps CUDA SM targets (Turing through Blackwell) to the ELF e_flags
// value used with [OSABICUDA] and [ABIVersion1] in [WrapCUBIN]. Bits 8-15
// encode the SM number and bit 3 (0x08) marks architecture-accelerated ("a")
// targets.
var EFlags = map[string]uint32{
	"sm_75":   0x4b00,
	"sm_80":   0x5000,
	"sm_86":   0x5600,
	"sm_89":   0x5900,
	"sm_90":   0x5a00,
	"sm_90a":  0x5a08,
	"sm_100":  0x6400,
	"sm_100a": 0x6408,
	"sm_103":  0x6700,
	"sm_103a": 0x6708,
	"sm_120":  0x7800,
	"sm_120a": 0x7808,
	"sm_121":  0x7900,
	"sm_121a": EFlagsSM121a,
}

// EFlagsFor returns the ELF e_flags value for a CUDA SM target name such as
// "sm_90a" or "SM121a".
func EFlagsFor(target string) (uint32, bool) {
	key := strings.ToLower(strings.TrimSpace(target))
	if strings.HasPrefix(key, "sm") && !strings.HasPrefix(key, "sm_") {
		key = "sm_" + key[2:]
	}
	flags, ok := EFlags[key]
	return flags, ok
}

const stoCUDAEntry = 0x10

// WrapCUBIN wraps 16-byte-aligned raw SASS instruction bytes into a minimal
// 64-bit little-endian EM_CUDA ELF image (OSABI 0x41, ABI 1, e_flags eflags)
// containing a single global STT_FUNC kernel section ".text.<kernel>".
func WrapCUBIN(eflags uint32, kernel string, code []byte) ([]byte, error) {
	kernel = strings.TrimSpace(kernel)
	if kernel == "" {
		return nil, errors.New("wrap cubin: empty kernel name")
	}
	if strings.ContainsRune(kernel, 0) {
		return nil, errors.New("wrap cubin: kernel name contains nul")
	}
	if len(code) == 0 {
		return nil, errors.New("wrap cubin: empty instruction stream")
	}
	if len(code)%16 != 0 {
		return nil, fmt.Errorf("wrap cubin: code length %d is not a multiple of 16 bytes", len(code))
	}

	textName := ".text." + kernel
	var shstr []byte
	addShStr := func(s string) uint32 {
		off := uint32(len(shstr))
		shstr = append(shstr, s...)
		shstr = append(shstr, 0)
		return off
	}
	addShStr("")
	shNameShstr := addShStr(".shstrtab")
	shNameStr := addShStr(".strtab")
	shNameSym := addShStr(".symtab")
	shNameText := addShStr(textName)

	var strtab []byte
	strtab = append(strtab, 0)
	symNameOff := uint32(len(strtab))
	strtab = append(strtab, kernel...)
	strtab = append(strtab, 0)

	symtab := make([]byte, 2*24)
	ent1 := symtab[24:48]
	binary.LittleEndian.PutUint32(ent1[0:4], symNameOff)
	ent1[4] = byte(elf.STB_GLOBAL)<<4 | byte(elf.STT_FUNC)
	ent1[5] = stoCUDAEntry
	binary.LittleEndian.PutUint16(ent1[6:8], 4)
	binary.LittleEndian.PutUint64(ent1[8:16], 0)
	binary.LittleEndian.PutUint64(ent1[16:24], uint64(len(code)))

	alignUp := func(n, a int) int {
		if rem := n % a; rem != 0 {
			return n + (a - rem)
		}
		return n
	}

	const (
		ehdrSize = 64
		shdrSize = 64
		numSecs  = 5
	)

	off := ehdrSize
	shstrOff := off
	off += len(shstr)

	strOff := off
	off += len(strtab)

	off = alignUp(off, 8)
	symOff := off
	off += len(symtab)

	off = alignUp(off, 16)
	textOff := off
	off += len(code)

	off = alignUp(off, 8)
	shdrOff := off
	totalSize := shdrOff + numSecs*shdrSize

	buf := make([]byte, totalSize)

	copy(buf[0:4], elf.ELFMAG)
	buf[elf.EI_CLASS] = byte(elf.ELFCLASS64)
	buf[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
	buf[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	buf[elf.EI_OSABI] = OSABICUDA
	buf[elf.EI_ABIVERSION] = ABIVersion1
	binary.LittleEndian.PutUint16(buf[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(buf[18:20], uint16(elf.EM_CUDA))
	binary.LittleEndian.PutUint32(buf[20:24], uint32(elf.EV_CURRENT))
	binary.LittleEndian.PutUint64(buf[40:48], uint64(shdrOff))
	binary.LittleEndian.PutUint32(buf[48:52], eflags)
	binary.LittleEndian.PutUint16(buf[52:54], ehdrSize)
	binary.LittleEndian.PutUint16(buf[58:60], shdrSize)
	binary.LittleEndian.PutUint16(buf[60:62], numSecs)
	binary.LittleEndian.PutUint16(buf[62:64], 1)

	copy(buf[shstrOff:], shstr)
	copy(buf[strOff:], strtab)
	copy(buf[symOff:], symtab)
	copy(buf[textOff:], code)

	putShdr := func(idx int, name, typ uint32, flags, addr, soff, size uint64, link, info uint32, align, entsize uint64) {
		s := buf[shdrOff+idx*shdrSize : shdrOff+(idx+1)*shdrSize]
		binary.LittleEndian.PutUint32(s[0:4], name)
		binary.LittleEndian.PutUint32(s[4:8], typ)
		binary.LittleEndian.PutUint64(s[8:16], flags)
		binary.LittleEndian.PutUint64(s[16:24], addr)
		binary.LittleEndian.PutUint64(s[24:32], soff)
		binary.LittleEndian.PutUint64(s[32:40], size)
		binary.LittleEndian.PutUint32(s[40:44], link)
		binary.LittleEndian.PutUint32(s[44:48], info)
		binary.LittleEndian.PutUint64(s[48:56], align)
		binary.LittleEndian.PutUint64(s[56:64], entsize)
	}

	putShdr(0, 0, uint32(elf.SHT_NULL), 0, 0, 0, 0, 0, 0, 0, 0)
	putShdr(1, shNameShstr, uint32(elf.SHT_STRTAB), 0, 0, uint64(shstrOff), uint64(len(shstr)), 0, 0, 1, 0)
	putShdr(2, shNameStr, uint32(elf.SHT_STRTAB), 0, 0, uint64(strOff), uint64(len(strtab)), 0, 0, 1, 0)
	putShdr(3, shNameSym, uint32(elf.SHT_SYMTAB), 0, 0, uint64(symOff), uint64(len(symtab)), 2, 1, 8, 24)
	putShdr(4, shNameText, uint32(elf.SHT_PROGBITS), uint64(elf.SHF_ALLOC|elf.SHF_EXECINSTR), 0, uint64(textOff), uint64(len(code)), 0, 1, 16, 0)

	return buf, nil
}
