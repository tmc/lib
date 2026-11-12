package cudacompilecheck

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"maps"
	"testing"
)

// fakeCubin returns a little-endian ELF64 file with a section header
// string table and one section per entry of sections, each of the given
// type and size, with no section data beyond the string table.
func fakeCubin(sections []fakeSection) []byte {
	shstr := []byte{0}
	names := make([]uint32, len(sections))
	for i, s := range sections {
		names[i] = uint32(len(shstr))
		shstr = append(append(shstr, s.name...), 0)
	}
	shstrName := uint32(len(shstr))
	shstr = append(append(shstr, ".shstrtab"...), 0)

	const ehsize, shentsize = 64, 64
	shoff := uint64(ehsize + len(shstr))
	shnum := uint16(len(sections) + 2) // null, the sections, .shstrtab

	var b bytes.Buffer
	w := func(v any) { binary.Write(&b, binary.LittleEndian, v) }
	b.Write([]byte{0x7f, 'E', 'L', 'F', byte(elf.ELFCLASS64), byte(elf.ELFDATA2LSB), byte(elf.EV_CURRENT)})
	b.Write(make([]byte, 9))
	w(uint16(elf.ET_EXEC))
	w(uint16(190)) // EM_CUDA
	w(uint32(elf.EV_CURRENT))
	w(uint64(0)) // entry
	w(uint64(0)) // phoff
	w(shoff)     // shoff
	w(uint32(0)) // flags
	w(uint16(ehsize))
	w(uint16(0)) // phentsize
	w(uint16(0)) // phnum
	w(uint16(shentsize))
	w(shnum)
	w(shnum - 1) // shstrndx
	b.Write(shstr)

	header := func(name uint32, typ elf.SectionType, off, size uint64) {
		w(name)
		w(uint32(typ))
		w(uint64(0)) // flags
		w(uint64(0)) // addr
		w(off)
		w(size)
		w(uint32(0)) // link
		w(uint32(0)) // info
		w(uint64(1)) // addralign
		w(uint64(0)) // entsize
	}
	header(0, elf.SHT_NULL, 0, 0)
	for i, s := range sections {
		header(names[i], s.typ, 0, s.size)
	}
	header(shstrName, elf.SHT_STRTAB, ehsize, uint64(len(shstr)))
	return b.Bytes()
}

type fakeSection struct {
	name string
	typ  elf.SectionType
	size uint64
}

func TestTextBytes(t *testing.T) {
	cubin := fakeCubin([]fakeSection{
		{".text.kernel", elf.SHT_PROGBITS, 131200},
		{".text._Z6helperv", elf.SHT_PROGBITS, 384},
		{".nv.info.kernel", elf.SHT_PROGBITS, 64},
		{".nv.shared.kernel", elf.SHT_NOBITS, 4096},
		{".text", elf.SHT_PROGBITS, 16},
	})
	got, err := TextBytes(cubin)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]int{"kernel": 131200, "_Z6helperv": 384}
	if !maps.Equal(got, want) {
		t.Errorf("TextBytes = %v, want %v", got, want)
	}

	if _, err := TextBytes(fakeCubin([]fakeSection{{".nv.info", elf.SHT_PROGBITS, 8}})); err == nil {
		t.Error("TextBytes of a cubin with no .text sections: no error")
	}
	if _, err := TextBytes([]byte("not an ELF file")); err == nil {
		t.Error("TextBytes of a non-ELF file: no error")
	}
}
