package tilebuild_test

import (
	"debug/elf"
	"encoding/binary"

	cudaelf "github.com/tmc/lib/nvidia/x/host/elf"
)

// generatedCUBINFixture constructs an ELF with an executable entry section
// and its associated defined function symbol.
func generatedCUBINFixture(machine elf.Machine, sm uint16, entry string, nvInfo []byte) []byte {
	order := binary.LittleEndian
	names := "\x00.shstrtab\x00.text." + entry + "\x00.strtab\x00.symtab\x00"
	if nvInfo != nil {
		names += ".nv.info." + entry + "\x00"
	}
	symbols := make([]byte, 48)
	order.PutUint32(symbols[24:], 1)
	symbols[28] = byte(elf.STB_GLOBAL)<<4 | byte(elf.STT_FUNC)
	order.PutUint16(symbols[30:], 2)
	order.PutUint64(symbols[40:], 16)
	image := make([]byte, 64)
	copy(image, elf.ELFMAG)
	image[4], image[5], image[6], image[7], image[8] = 2, 1, 1, 0x33, 8
	order.PutUint16(image[16:], uint16(elf.ET_EXEC))
	order.PutUint16(image[18:], uint16(machine))
	order.PutUint32(image[20:], 1)
	order.PutUint32(image[48:], uint32(sm)<<8)
	order.PutUint16(image[52:], 64)
	order.PutUint16(image[58:], 64)
	order.PutUint16(image[62:], 1)
	type fixtureSection struct {
		name string
		typ  elf.SectionType
		body []byte
	}
	table := []fixtureSection{
		{".shstrtab", elf.SHT_STRTAB, []byte(names)},
		{".text." + entry, elf.SHT_PROGBITS, make([]byte, 16)},
		{".strtab", elf.SHT_STRTAB, []byte("\x00" + entry + "\x00")},
		{".symtab", elf.SHT_SYMTAB, symbols},
	}
	if nvInfo != nil {
		table = append(table, fixtureSection{".nv.info." + entry, elf.SHT_PROGBITS, nvInfo})
	}
	sections := make([][64]byte, len(table)+1)
	order.PutUint16(image[60:], uint16(len(sections)))
	name := 1
	for i, section := range table {
		h := sections[i+1][:]
		order.PutUint32(h, uint32(name))
		name += len(section.name) + 1
		order.PutUint32(h[4:], uint32(section.typ))
		order.PutUint64(h[24:], uint64(len(image)))
		order.PutUint64(h[32:], uint64(len(section.body)))
		order.PutUint64(h[48:], 1)
		image = append(image, section.body...)
	}
	order.PutUint64(sections[2][8:], uint64(elf.SHF_ALLOC|elf.SHF_EXECINSTR))
	order.PutUint32(sections[4][40:], 3)
	order.PutUint32(sections[4][44:], 1)
	order.PutUint64(sections[4][56:], 24)
	order.PutUint64(image[40:], uint64(len(image)))
	for _, h := range sections {
		image = append(image, h[:]...)
	}
	return image
}

func brokenGeneratedCUBIN(entry string, field string) []byte {
	image := generatedCUBINFixture(elf.EM_CUDA, 103, entry, nil)
	order := binary.LittleEndian
	sections := order.Uint64(image[40:])
	if field == "section" {
		order.PutUint64(image[sections+2*64+24:], uint64(len(image)))
	} else {
		symtab := order.Uint64(image[sections+4*64+24:])
		order.PutUint16(image[symtab+24+6:], uint16(elf.SHN_UNDEF))
	}
	return image
}

// generatedLaunchMetadata encodes the entry's required block and pointer ABI.
func generatedLaunchMetadata(block [3]int, params, paramSize int) []byte {
	var info []byte
	if block != [3]int{} {
		info = append(info, cudaelf.FormatSVal, cudaelf.AttrReqNTID, 12, 0)
		for _, extent := range block {
			info = binary.LittleEndian.AppendUint32(info, uint32(extent))
		}
	}
	for i := 0; i < params; i++ {
		info = append(info, cudaelf.FormatSVal, cudaelf.AttrKParamInfo, 12, 0)
		info = binary.LittleEndian.AppendUint32(info, 0)
		info = binary.LittleEndian.AppendUint16(info, uint16(i))
		info = binary.LittleEndian.AppendUint16(info, uint16(i*paramSize))
		info = binary.LittleEndian.AppendUint32(info, uint32(paramSize)<<18)
	}
	return info
}
