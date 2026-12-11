package ptxast_test

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func litmusCUBINFixture(t *testing.T, target, entry string) []byte {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("../../sass/testdata", "target-13.5-"+target+".cubin.hex"))
	if err != nil {
		t.Fatal(err)
	}
	image, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		t.Fatal(err)
	}
	// Give the real ptxas fixture a test-specific section and symbol name.
	f, err := elfinspect.OpenCubin(bytes.NewReader(image))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	text := f.Section(".text.k")
	shoff := binary.LittleEndian.Uint64(image[40:])
	sectionHeader := func(section *elf.Section) []byte {
		for i, got := range f.Sections {
			if got == section {
				return image[shoff+uint64(i)*64:]
			}
		}
		t.Fatal("missing fixture section")
		return nil
	}
	extendStringTable := func(section *elf.Section, value string) uint32 {
		table, err := section.Data()
		if err != nil {
			t.Fatal(err)
		}
		hdr := sectionHeader(section)
		binary.LittleEndian.PutUint64(hdr[24:], uint64(len(image)))
		binary.LittleEndian.PutUint64(hdr[32:], uint64(len(table)+len(value)+1))
		image = append(image, table...)
		image = append(image, value+"\x00"...)
		return uint32(len(table))
	}
	sectionName := extendStringTable(f.Section(".shstrtab"), ".text."+entry)
	binary.LittleEndian.PutUint32(sectionHeader(text), sectionName)

	symtab := f.Section(".symtab")
	symbols, err := f.Symbols()
	if err != nil {
		t.Fatal(err)
	}
	symbolName := extendStringTable(f.Sections[symtab.Link], entry)
	for i, symbol := range symbols {
		if symbol.Name == "k" && elf.ST_TYPE(symbol.Info) == elf.STT_FUNC {
			// debug/elf excludes the first, null ELF symbol.
			binary.LittleEndian.PutUint32(image[symtab.Offset+uint64(i+1)*symtab.Entsize:], symbolName)
			return image
		}
	}
	t.Fatal("fixture lacks kernel function symbol")
	return nil
}

func brokenLitmusCUBIN(t *testing.T, field string) []byte {
	t.Helper()
	image := litmusCUBINFixture(t, "sm_103a", "litmus")
	f, err := elfinspect.OpenCubin(bytes.NewReader(image))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if field == "section" {
		for i, section := range f.Sections {
			if section.Name == ".text.litmus" {
				header := binary.LittleEndian.Uint64(image[40:]) + uint64(i)*64
				binary.LittleEndian.PutUint64(image[header+24:], uint64(len(image)))
				return image
			}
		}
	} else {
		symbols, err := f.Symbols()
		if err != nil {
			t.Fatal(err)
		}
		table := f.Section(".symtab")
		for i, symbol := range symbols {
			if symbol.Name == "litmus" {
				binary.LittleEndian.PutUint16(image[table.Offset+uint64(i+1)*table.Entsize+6:], uint16(elf.SHN_UNDEF))
				return image
			}
		}
	}
	t.Fatal("missing fixture entry")
	return nil
}
