package elfinspect

import (
	"bytes"
	"debug/elf"
	"fmt"
	"strings"
)

// Function is a literal file range selected by a unique STT_FUNC entry.
// Data is an independent copy. Symbol preserves the original entry and section;
// TableSection identifies its symbol table. No relocation is applied.
type Function struct {
	TableSection elf.SectionIndex
	Symbol       Symbol
	FileOffset   uint64
	Data         []byte
}

// ReadFunction reads the unique function named name in table (SHT_SYMTAB or
// SHT_DYNSYM). It reuses Read's metadata validation, accepts ET_REL, ET_EXEC and
// ET_DYN, and requires a nonempty range in an uncompressed executable PROGBITS
// section fully backed by data. ET_REL values are section offsets; ET_EXEC and
// ET_DYN values are reduced by the section address. Architecture-specific symbol
// tags, function descriptors, aliases, relocations and vendor metadata are not
// interpreted. This is a literal file-byte selection, not proof of callable code,
// ABI equivalence, loaded instructions or runtime behavior. Call Read separately
// to disclose relocation and other section metadata. The caller must not mutate
// data concurrently with this call.
func ReadFunction(data []byte, table elf.SectionType, name string) (*Function, error) {
	if name == "" || table != elf.SHT_SYMTAB && table != elf.SHT_DYNSYM {
		return nil, fmt.Errorf("elfinspect: invalid function selector")
	}
	im, err := Read(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	switch im.Header.Type {
	case elf.ET_REL, elf.ET_EXEC, elf.ET_DYN:
	default:
		return nil, fmt.Errorf("elfinspect: unsupported file type %s", im.Header.Type)
	}
	var result *Function
	for _, t := range im.Tables {
		if t.Type != table {
			continue
		}
		for _, s := range t.Symbols {
			if s.Name != name {
				continue
			}
			if result != nil {
				return nil, fmt.Errorf("elfinspect: ambiguous function %q", name)
			}
			result = &Function{TableSection: t.Section, Symbol: s}
		}
	}
	if result == nil {
		return nil, fmt.Errorf("elfinspect: function %q not found in %s", name, table)
	}
	s := result.Symbol
	if s.Type != elf.STT_FUNC || s.Section == nil || s.Size == 0 {
		return nil, fmt.Errorf("elfinspect: function %q has no defined nonempty STT_FUNC range", name)
	}
	sec := s.Section
	if sec.Type != elf.SHT_PROGBITS || sec.Flags&elf.SHF_EXECINSTR == 0 || sec.Flags&elf.SHF_COMPRESSED != 0 || strings.HasPrefix(sec.Name, ".zdebug") || sec.Size != sec.FileSize {
		return nil, fmt.Errorf("elfinspect: function %q section unsupported", name)
	}
	offset := s.Value
	if im.Header.Type != elf.ET_REL {
		if offset < sec.Addr {
			return nil, fmt.Errorf("elfinspect: function %q precedes section", name)
		}
		offset -= sec.Addr
	}
	// Subtraction checks avoid overflow and also bound the entire backing section.
	size := uint64(len(data))
	if sec.Offset > size || sec.FileSize > size-sec.Offset || offset > sec.Size || s.Size > sec.Size-offset {
		return nil, fmt.Errorf("elfinspect: function %q range out of bounds", name)
	}
	result.FileOffset = sec.Offset + offset
	result.Data = bytes.Clone(data[result.FileOffset : result.FileOffset+s.Size])
	return result, nil
}
