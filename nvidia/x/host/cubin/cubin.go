package cubin

import (
	"bytes"
	"cmp"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// ELF64 structure sizes.
const (
	ehdrSize = 64
	shdrSize = 64
	phdrSize = 56
	symSize  = 24
	relSize  = 16
	relaSize = 24
)

// Section types the CUDA toolchain writes.
const (
	// SHT_CUDA_INFO is the type of .nv.info and .nv.info.<kernel>.
	SHT_CUDA_INFO elf.SectionType = 0x70000000

	// shtMercShared is the type of .nv.merc.nv.shared.* sections, and
	// shtRelGlobal and shtRelShared the types of .nv.global and
	// .nv.shared.<kernel> in a relocatable object. nvcc gives them a
	// size but no file bytes: the recorded range may run into later
	// sections or past the end of the file.
	shtMercShared elf.SectionType = 0x70000015
	shtRelGlobal  elf.SectionType = 0x70000007
	shtRelShared  elf.SectionType = 0x7000000a
)

// A File is a cubin. Sections[i] and Symbols[i] are ELF section i and
// symbol i, including the null entries at index 0.
//
// Make a File with [Parse]. The zero File has no ELF header, and its
// Bytes method returns an error.
type File struct {
	Header   Header
	Sections []*Section
	Progs    []*Prog

	// Symbols is the .symtab table. It is nil when the file has none.
	Symbols []Symbol

	ehsize, phentsize uint16
	phoff             uint64 // e_phoff, kept when there are no program headers
	shpad, phpad      gap    // bytes before the header tables
	trail             []byte // nonzero bytes after the last table, if any
	shrank, phrank    int    // places of the header tables in the layout order
}

// A Header holds the ELF header fields that the layout does not fix.
type Header struct {
	Ident   [elf.EI_NIDENT]byte
	Type    elf.Type
	Machine elf.Machine

	// Version is e_version. Legacy CUDA images (ABI version 7) record
	// the toolkit version here, such as 129 for CUDA 12.9.
	Version  uint32
	Entry    uint64
	Flags    uint32
	Shstrndx uint16
}

// A Section is one ELF section.
//
// The contents of most sections are Data. Three kinds are decoded
// instead and written from their decoded form: the .symtab section
// (from [File.Symbols]), SHT_REL and SHT_RELA sections (from Relocs)
// and SHT_CUDA_INFO sections (from Attrs). A section that fails to
// decode keeps its bytes in Data, and edits that need its decoded form
// return an error.
type Section struct {
	Name  string
	Type  elf.SectionType
	Flags elf.SectionFlag
	Addr  uint64
	Link  uint32
	Info  uint32
	Align uint64

	// Entsize is sh_entsize.
	Entsize uint64

	// Data is the section's file bytes. It is nil for a section without
	// file bytes, such as SHT_NOBITS, and for a decoded section.
	//
	// A section of a decoded kind (SHT_REL, SHT_RELA, SHT_CUDA_INFO or
	// SHT_SYMTAB) with nil Data is written from Relocs, Attrs or the
	// file's Symbols; with Data, from Data, and Relocs and Attrs must
	// then be empty.
	Data []byte

	// Size is the size of a section without file bytes, such as
	// .nv.shared.<kernel>. It is ignored for other sections.
	Size uint64

	// Relocs are the entries of a decoded SHT_REL or SHT_RELA section.
	Relocs []Reloc

	// Attrs are the records of a decoded SHT_CUDA_INFO section.
	Attrs []elfinspect.NVInfoRecord

	nameOff uint32   // sh_name as read; reused while it still names Name
	off     uint64   // sh_offset as read
	alias   *Section // section whose bytes this one shares, or nil
	aliasAt uint64   // offset of the shared bytes in alias
	pad     gap      // bytes before the section beyond its alignment
	rank    int      // place in the file's layout order, from 1; 0 places it last
}

// decoded reports whether s is written from its decoded form: Relocs,
// Attrs or the file's Symbols.
func (s *Section) decoded() bool {
	switch s.Type {
	case elf.SHT_REL, elf.SHT_RELA, SHT_CUDA_INFO, elf.SHT_SYMTAB:
		return s.Data == nil
	}
	return false
}

// A Symbol is one entry of the symbol table.
type Symbol struct {
	Name  string
	Info  byte
	Other byte

	// Shndx is st_shndx: a section index, or a reserved index such as
	// [elf.SHN_UNDEF] or [elf.SHN_ABS].
	Shndx elf.SectionIndex
	Value uint64
	Size  uint64

	nameOff uint32
}

// Bind returns the symbol's binding.
func (s Symbol) Bind() elf.SymBind { return elf.ST_BIND(s.Info) }

// Type returns the symbol's type.
func (s Symbol) Type() elf.SymType { return elf.ST_TYPE(s.Info) }

// A Reloc is one relocation entry. Addend is zero in an SHT_REL section.
type Reloc struct {
	Offset uint64
	Sym    uint32
	Type   uint32
	Addend int64
}

// A Prog is one program header. The writer derives its offset and sizes
// from the sections it covers, which [Parse] records; a Prog that covers
// no section keeps the values it was read with.
type Prog struct {
	Type  elf.ProgType
	Flags elf.ProgFlag
	Vaddr uint64
	Paddr uint64
	Align uint64

	// Off, Filesz and Memsz are the values read. The writer replaces
	// them unless the Prog covers nothing.
	Off, Filesz, Memsz uint64

	files  []*Section // sections whose file bytes the segment covers
	nobits []*Section // sections without file bytes counted in Memsz
	phdrs  bool       // the segment covers the program header table
	anchor *Section   // for a segment covering nothing, the section at its offset
}

// ErrFormat reports a malformed or unsupported image.
var ErrFormat = errors.New("cubin: malformed image")

// Parse decodes a cubin. It accepts any 64-bit little-endian ELF image
// and keeps a legacy e_version as it is. The returned File does not
// alias data.
func Parse(data []byte) (*File, error) {
	if len(data) < ehdrSize || string(data[:4]) != elf.ELFMAG {
		return nil, fmt.Errorf("%w: not an ELF image", ErrFormat)
	}
	if data[elf.EI_CLASS] != byte(elf.ELFCLASS64) || data[elf.EI_DATA] != byte(elf.ELFDATA2LSB) {
		return nil, fmt.Errorf("%w: not a 64-bit little-endian ELF image", ErrFormat)
	}
	le := binary.LittleEndian
	f := &File{}
	copy(f.Header.Ident[:], data)
	f.Header.Type = elf.Type(le.Uint16(data[16:]))
	f.Header.Machine = elf.Machine(le.Uint16(data[18:]))
	f.Header.Version = le.Uint32(data[20:])
	f.Header.Entry = le.Uint64(data[24:])
	f.phoff = le.Uint64(data[32:])
	shoff := le.Uint64(data[40:])
	f.Header.Flags = le.Uint32(data[48:])
	f.ehsize = le.Uint16(data[52:])
	f.phentsize = le.Uint16(data[54:])
	phnum := int(le.Uint16(data[56:]))
	shentsize := le.Uint16(data[58:])
	shnum := int(le.Uint16(data[60:]))
	f.Header.Shstrndx = le.Uint16(data[62:])
	if f.ehsize != ehdrSize {
		return nil, fmt.Errorf("%w: e_ehsize %d", ErrFormat, f.ehsize)
	}
	if shnum > int(elf.SHN_LORESERVE) {
		// The writer cannot number more; see File.Bytes.
		return nil, fmt.Errorf("%w: %d sections", ErrFormat, shnum)
	}
	if shnum > 0 && shentsize != shdrSize || phnum > 0 && f.phentsize != phdrSize {
		return nil, fmt.Errorf("%w: header entry sizes %d and %d", ErrFormat, shentsize, f.phentsize)
	}
	if !inside(data, shoff, uint64(shnum)*shdrSize) {
		return nil, fmt.Errorf("%w: section header table truncated", ErrFormat)
	}
	if !inside(data, f.phoff, uint64(phnum)*phdrSize) {
		return nil, fmt.Errorf("%w: program header table truncated", ErrFormat)
	}

	for i := range shnum {
		h := data[shoff+uint64(i)*shdrSize:]
		s := &Section{
			nameOff: le.Uint32(h[0:]),
			Type:    elf.SectionType(le.Uint32(h[4:])),
			Flags:   elf.SectionFlag(le.Uint64(h[8:])),
			Addr:    le.Uint64(h[16:]),
			off:     le.Uint64(h[24:]),
			Size:    le.Uint64(h[32:]),
			Link:    le.Uint32(h[40:]),
			Info:    le.Uint32(h[44:]),
			Align:   le.Uint64(h[48:]),
			Entsize: le.Uint64(h[56:]),
		}
		if s.Align > maxAlign {
			return nil, fmt.Errorf("%w: section %d alignment %#x exceeds %#x", ErrFormat, i, s.Align, uint64(maxAlign))
		}
		if hasFileBytes(s.Type) {
			if !inside(data, s.off, s.Size) {
				return nil, fmt.Errorf("%w: section %d range out of file", ErrFormat, i)
			}
			s.Data = data[s.off : s.off+s.Size]
			s.Size = 0
		}
		f.Sections = append(f.Sections, s)
	}
	if shnum > 0 {
		if int(f.Header.Shstrndx) >= shnum || f.Sections[f.Header.Shstrndx].Type != elf.SHT_STRTAB {
			return nil, fmt.Errorf("%w: invalid section header string table index %d", ErrFormat, f.Header.Shstrndx)
		}
		names := f.Sections[f.Header.Shstrndx].Data
		for i, s := range f.Sections {
			name, ok := cstring(names, s.nameOff)
			if !ok {
				return nil, fmt.Errorf("%w: section %d name offset %d", ErrFormat, i, s.nameOff)
			}
			s.Name = name
		}
	}
	if err := f.findPadding(data, shoff, uint64(phnum)); err != nil {
		return nil, err
	}

	for i := range phnum {
		h := data[f.phoff+uint64(i)*phdrSize:]
		p := &Prog{
			Type:   elf.ProgType(le.Uint32(h[0:])),
			Flags:  elf.ProgFlag(le.Uint32(h[4:])),
			Off:    le.Uint64(h[8:]),
			Vaddr:  le.Uint64(h[16:]),
			Paddr:  le.Uint64(h[24:]),
			Filesz: le.Uint64(h[32:]),
			Memsz:  le.Uint64(h[40:]),
			Align:  le.Uint64(h[48:]),
		}
		f.cover(p, uint64(phnum))
		f.Progs = append(f.Progs, p)
	}

	if err := f.decodeSymbols(); err != nil {
		return nil, err
	}
	for _, s := range f.Sections {
		f.decodeSection(s)
	}
	// Detach every section from the input so edits never alias.
	for _, s := range f.Sections {
		if s.Data != nil {
			s.Data = bytes.Clone(s.Data)
		}
	}
	return f, nil
}

// hasFileBytes reports whether sections of type t occupy file bytes.
func hasFileBytes(t elf.SectionType) bool {
	switch t {
	case elf.SHT_NULL, elf.SHT_NOBITS, shtMercShared, shtRelGlobal, shtRelShared:
		return false
	}
	return true
}

func inside(data []byte, off, n uint64) bool {
	return off <= uint64(len(data)) && n <= uint64(len(data))-off
}

func cstring(b []byte, off uint32) (string, bool) {
	if uint64(off) >= uint64(len(b)) {
		return "", len(b) == 0 && off == 0
	}
	n := bytes.IndexByte(b[off:], 0)
	if n < 0 {
		return "", false
	}
	return string(b[off : off+uint32(n)]), true
}

// findPadding records the order of the file's contents and the bytes it
// holds beyond what alignment requires, before each section and before
// the header tables, so that the writer keeps both. nvcc leaves zero
// gaps, for example after .shstrtab; gaps holding other bytes are kept
// too, while the layout around them is unchanged.
func (f *File) findPadding(data []byte, shoff, phnum uint64) error {
	const (
		shTable = -1
		phTable = -2
	)
	type item struct {
		off uint64
		i   int
	}
	var items []item
	for i, s := range f.Sections[min(1, len(f.Sections)):] {
		items = append(items, item{s.off, i + 1})
	}
	if len(f.Sections) > 0 {
		items = append(items, item{shoff, shTable})
	}
	if phnum > 0 {
		items = append(items, item{f.phoff, phTable})
	}
	// Sections sort before tables at the same offset, as nvcc places a
	// zero-size section at the offset of the header table after it.
	slices.SortStableFunc(items, func(a, b item) int {
		if a.off != b.off {
			return cmp.Compare(a.off, b.off)
		}
		return cmp.Compare(min(0, a.i), min(0, b.i)) * -1
	})
	// pos is the next free offset, and end the end of the last bytes
	// placed; they differ after a section without file bytes moves pos
	// to its alignment.
	pos, end := uint64(ehdrSize), uint64(ehdrSize)
	lead := func(off, align uint64, what string) (gap, error) {
		exp := alignUp(pos, align)
		if off < exp {
			return gap{}, fmt.Errorf("%w: %s at %#x overlaps the bytes before it (next free offset %#x)", ErrFormat, what, off, exp)
		}
		g := gap{n: off - exp}
		if !allZero(data[end:off]) {
			g.fill = bytes.Clone(data[end:off])
		}
		return g, nil
	}
	for rank, it := range items {
		var err error
		switch it.i {
		case shTable:
			f.shrank = rank + 1
			if f.shpad, err = lead(shoff, 1, "section header table"); err != nil {
				return err
			}
			pos = shoff + uint64(len(f.Sections))*shdrSize
		case phTable:
			f.phrank = rank + 1
			if f.phpad, err = lead(f.phoff, 1, "program header table"); err != nil {
				return err
			}
			pos = f.phoff + phnum*phdrSize
		default:
			s := f.Sections[it.i]
			s.rank = rank + 1
			if s.Data == nil {
				if s.Type != elf.SHT_NULL {
					pos = alignUp(pos, s.Align)
				}
				continue
			}
			if s.off < alignUp(pos, s.Align) && f.findAlias(it.i) {
				continue
			}
			if s.pad, err = lead(s.off, s.Align, fmt.Sprintf("section %d", it.i)); err != nil {
				return err
			}
			pos = s.off + uint64(len(s.Data))
		}
		end = pos
	}
	// A section without file bytes may align pos past the end.
	end = min(end, uint64(len(data)))
	if !allZero(data[end:]) {
		f.trail = bytes.Clone(data[end:])
	}
	return nil
}

// A gap is the space before a section or header table beyond what its
// alignment requires: n bytes, and the bytes from the end of the
// previous contents when they are not all zero.
type gap struct {
	n    uint64
	fill []byte
}

// findAlias records that section i lies inside the file bytes of an
// earlier section, as nvcc writes for the .nv.merc copies of debug
// sections, and reports whether it found one. The writer keeps such a
// section sharing those bytes while they are unchanged.
func (f *File) findAlias(i int) bool {
	s := f.Sections[i]
	n := uint64(len(s.Data))
	for _, t := range f.Sections[1:i] {
		if t.Data == nil || t.alias != nil || s.off < t.off {
			continue
		}
		if m := uint64(len(t.Data)); s.off+n <= t.off+m && (n > 0 || s.off < t.off+m || s.off == t.off) {
			s.alias, s.aliasAt = t, s.off-t.off
			return true
		}
	}
	return false
}

func allZero(b []byte) bool {
	for _, c := range b {
		if c != 0 {
			return false
		}
	}
	return true
}

// cover records which sections p covers.
func (f *File) cover(p *Prog, phnum uint64) {
	if p.Off <= f.phoff && f.phoff+phnum*phdrSize <= p.Off+p.Filesz && phnum > 0 {
		p.phdrs = true
	}
	for _, s := range f.Sections {
		switch {
		case s.Data != nil:
			if len(s.Data) > 0 && s.alias == nil && s.off >= p.Off && s.off+uint64(len(s.Data)) <= p.Off+p.Filesz {
				p.files = append(p.files, s)
			}
		case s.Type != elf.SHT_NULL:
			if p.Filesz < p.Memsz && s.Size > 0 && s.off >= p.Off && s.off <= p.Off+p.Filesz {
				p.nobits = append(p.nobits, s)
			}
		}
	}
	// nvcc writes empty segments at the offset of an empty section,
	// such as .nv.shared.reserved.0; such a segment moves with it.
	if len(p.files) == 0 && len(p.nobits) == 0 && !p.phdrs {
		for _, s := range f.Sections[min(1, len(f.Sections)):] {
			if s.Type != elf.SHT_NULL && s.off == p.Off {
				p.anchor = s
				break
			}
		}
	}
}

func (f *File) decodeSymbols() error {
	idx := slices.IndexFunc(f.Sections, func(s *Section) bool { return s.Type == elf.SHT_SYMTAB })
	if idx < 0 {
		return nil
	}
	s := f.Sections[idx]
	if s.Entsize != symSize || len(s.Data)%symSize != 0 || int(s.Link) >= len(f.Sections) || f.Sections[s.Link].Type != elf.SHT_STRTAB {
		return fmt.Errorf("%w: .symtab entry size %d, link %d", ErrFormat, s.Entsize, s.Link)
	}
	if slices.ContainsFunc(f.Sections[idx+1:], func(s *Section) bool { return s.Type == elf.SHT_SYMTAB }) {
		return fmt.Errorf("%w: more than one SHT_SYMTAB section", ErrFormat)
	}
	names := f.Sections[s.Link].Data
	le := binary.LittleEndian
	syms := make([]Symbol, 0, len(s.Data)/symSize)
	for i := 0; i < len(s.Data); i += symSize {
		e := s.Data[i:]
		sym := Symbol{
			nameOff: le.Uint32(e[0:]),
			Info:    e[4],
			Other:   e[5],
			Shndx:   elf.SectionIndex(le.Uint16(e[6:])),
			Value:   le.Uint64(e[8:]),
			Size:    le.Uint64(e[16:]),
		}
		name, ok := cstring(names, sym.nameOff)
		if !ok {
			return fmt.Errorf("%w: symbol %d name offset %d", ErrFormat, i/symSize, sym.nameOff)
		}
		sym.Name = name
		syms = append(syms, sym)
	}
	f.Symbols = syms
	s.Data = nil
	return nil
}

// decodeSection decodes the relocations or attributes of s. A section
// that does not decode cleanly keeps its bytes.
func (f *File) decodeSection(s *Section) {
	le := binary.LittleEndian
	switch s.Type {
	case elf.SHT_REL, elf.SHT_RELA:
		n := uint64(relSize)
		if s.Type == elf.SHT_RELA {
			n = relaSize
		}
		if s.Entsize != n || uint64(len(s.Data))%n != 0 {
			return
		}
		rs := []Reloc{}
		for i := uint64(0); i < uint64(len(s.Data)); i += n {
			e := s.Data[i:]
			info := le.Uint64(e[8:])
			r := Reloc{Offset: le.Uint64(e), Sym: uint32(info >> 32), Type: uint32(info)}
			if s.Type == elf.SHT_RELA {
				r.Addend = int64(le.Uint64(e[16:]))
			}
			rs = append(rs, r)
		}
		s.Relocs, s.Data = rs, nil
	case SHT_CUDA_INFO:
		recs, err := elfinspect.NVInfoRecords(s.Data)
		if err != nil {
			return
		}
		for i := range recs {
			recs[i].Value = bytes.Clone(recs[i].Value)
		}
		if recs == nil {
			recs = []elfinspect.NVInfoRecord{}
		}
		s.Attrs, s.Data = recs, nil
	}
}

// Section returns the section named name, or nil.
func (f *File) Section(name string) *Section {
	if i := f.SectionIndex(name); i >= 0 {
		return f.Sections[i]
	}
	return nil
}

// SectionIndex returns the index of the section named name, or -1.
func (f *File) SectionIndex(name string) int {
	return slices.IndexFunc(f.Sections, func(s *Section) bool { return s.Name == name })
}

// Symbol returns the first symbol named name, or nil.
func (f *File) Symbol(name string) *Symbol {
	if i := f.SymbolIndex(name); i >= 0 {
		return &f.Symbols[i]
	}
	return nil
}

// SymbolIndex returns the index of the first symbol named name, or -1.
func (f *File) SymbolIndex(name string) int {
	if name == "" {
		return -1
	}
	return slices.IndexFunc(f.Symbols, func(s Symbol) bool { return s.Name == name })
}
