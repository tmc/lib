package cubin

import (
	"bytes"
	"cmp"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// Bytes serializes f.
//
// Sections are placed in index order, each at the next offset that meets
// its alignment; a section without file bytes is placed at the current
// offset and takes no space. The section header table follows the last
// section, unaligned, and the program header table follows it. A segment
// starts at the first section it covers and spans the sections it
// covers. These are the rules nvcc, ptxas and nvJitLink follow, so a
// parsed file that is written unchanged is byte for byte the input.
//
// Names missing from .shstrtab or .strtab are appended to them; names
// that are no longer used stay.
func (f *File) Bytes() ([]byte, error) {
	if err := f.check(); err != nil {
		return nil, err
	}
	w := &writer{f: f, nameOffs: make([]uint32, len(f.Sections))}
	if err := w.names(); err != nil {
		return nil, err
	}
	w.contents = make([][]byte, len(f.Sections))
	for i, s := range f.Sections {
		b, err := w.content(i, s)
		if err != nil {
			return nil, fmt.Errorf("cubin: section %d %s: %w", i, s.Name, err)
		}
		w.contents[i] = b
	}
	if err := w.layout(); err != nil {
		return nil, err
	}
	return w.emit(), nil
}

// check reports model errors the writer cannot represent.
func (f *File) check() error {
	if len(f.Sections) > int(elf.SHN_LORESERVE) {
		return fmt.Errorf("cubin: %d sections", len(f.Sections))
	}
	if len(f.Progs) > 0xffff {
		return fmt.Errorf("cubin: %d program headers", len(f.Progs))
	}
	if string(f.Header.Ident[:4]) != elf.ELFMAG {
		return errors.New("cubin: file has no ELF header")
	}
	for i, s := range f.Sections {
		if s.Data != nil && (len(s.Relocs) > 0 || len(s.Attrs) > 0) {
			return fmt.Errorf("cubin: section %d %s has both Data and decoded contents", i, s.Name)
		}
	}
	if len(f.Sections) > 0 && int(f.Header.Shstrndx) >= len(f.Sections) {
		return fmt.Errorf("cubin: e_shstrndx %d of %d sections", f.Header.Shstrndx, len(f.Sections))
	}
	return nil
}

type writer struct {
	f        *File
	strtab   []byte   // .strtab contents, with any appended names
	shstrtab []byte   // .shstrtab contents, with any appended names
	nameOffs []uint32 // sh_name of each section
	symOffs  []uint32 // st_name of each symbol
	contents [][]byte
	offs     []uint64
	index    map[*Section]int
	shoff    uint64
	phoff    uint64
	fills    []filler
	end      uint64 // end of the last contents
}

// A filler is nonzero gap bytes the writer keeps at off.
type filler struct {
	off  uint64
	data []byte
}

// names assigns name offsets, appending names that the string tables
// do not hold at the offsets read.
func (w *writer) names() error {
	f := w.f
	if len(f.Sections) == 0 {
		return nil
	}
	shstr := f.Sections[f.Header.Shstrndx]
	w.shstrtab = bytes.Clone(shstr.Data)
	for i, s := range f.Sections {
		w.nameOffs[i] = intern(&w.shstrtab, s.Name, s.nameOff)
	}
	sym := f.symtab()
	if sym < 0 {
		return nil
	}
	link := int(f.Sections[sym].Link)
	if link >= len(f.Sections) || f.Sections[link].Type != elf.SHT_STRTAB {
		return fmt.Errorf("cubin: .symtab links to section %d, not a string table", link)
	}
	if link == int(f.Header.Shstrndx) {
		w.strtab = w.shstrtab
	} else {
		w.strtab = bytes.Clone(f.Sections[link].Data)
	}
	w.symOffs = make([]uint32, len(f.Symbols))
	for i, s := range f.Symbols {
		w.symOffs[i] = intern(&w.strtab, s.Name, s.nameOff)
	}
	if link == int(f.Header.Shstrndx) {
		w.shstrtab = w.strtab
	}
	return nil
}

// intern returns the offset of name in *tab: off when it still names
// name there, else the offset of a copy appended to *tab.
func intern(tab *[]byte, name string, off uint32) uint32 {
	if got, ok := cstring(*tab, off); ok && got == name && (name != "" || uint64(off) < uint64(len(*tab))) {
		return off
	}
	if name == "" && len(*tab) > 0 && (*tab)[0] == 0 {
		return 0
	}
	if len(*tab) == 0 {
		*tab = append(*tab, 0)
	}
	n := uint32(len(*tab))
	*tab = append(*tab, name...)
	*tab = append(*tab, 0)
	return n
}

// symtab returns the index of the .symtab section, or -1.
func (f *File) symtab() int {
	return slices.IndexFunc(f.Sections, func(s *Section) bool { return s.Type == elf.SHT_SYMTAB })
}

// content returns the file bytes of section i.
func (w *writer) content(i int, s *Section) ([]byte, error) {
	f := w.f
	le := binary.LittleEndian
	switch {
	case !hasFileBytes(s.Type):
		return nil, nil
	case i == int(f.Header.Shstrndx):
		return w.shstrtab, nil
	case s.Type == elf.SHT_STRTAB && w.symOffs != nil && i == int(f.Sections[f.symtab()].Link):
		return w.strtab, nil
	case s.Type == elf.SHT_SYMTAB && s.decoded():
		b := make([]byte, len(f.Symbols)*symSize)
		for j, sym := range f.Symbols {
			e := b[j*symSize:]
			le.PutUint32(e[0:], w.symOffs[j])
			e[4], e[5] = sym.Info, sym.Other
			le.PutUint16(e[6:], uint16(sym.Shndx))
			le.PutUint64(e[8:], sym.Value)
			le.PutUint64(e[16:], sym.Size)
		}
		return b, nil
	case (s.Type == elf.SHT_REL || s.Type == elf.SHT_RELA) && s.decoded():
		n := relSize
		if s.Type == elf.SHT_RELA {
			n = relaSize
		}
		b := make([]byte, len(s.Relocs)*n)
		for j, r := range s.Relocs {
			e := b[j*n:]
			le.PutUint64(e[0:], r.Offset)
			le.PutUint64(e[8:], uint64(r.Sym)<<32|uint64(r.Type))
			if n == relaSize {
				le.PutUint64(e[16:], uint64(r.Addend))
			} else if r.Addend != 0 {
				return nil, fmt.Errorf("relocation %d: addend %d in SHT_REL", j, r.Addend)
			}
		}
		return b, nil
	case s.Type == SHT_CUDA_INFO && s.decoded():
		return encodeAttrs(s.Attrs)
	}
	return s.Data, nil
}

func encodeAttrs(recs []elfinspect.NVInfoRecord) ([]byte, error) {
	var b []byte
	for j, r := range recs {
		switch r.Format {
		case elfinspect.FormatNVal, elfinspect.FormatBVal, elfinspect.FormatHVal:
			if len(r.Value) != 2 {
				return nil, fmt.Errorf("attribute %d (%#x): %d-byte value in a 4-byte record", j, r.Attr, len(r.Value))
			}
			b = append(b, r.Format, r.Attr, r.Value[0], r.Value[1])
		case elfinspect.FormatSVal:
			if len(r.Value) > 0xffff {
				return nil, fmt.Errorf("attribute %d (%#x): %d-byte value", j, r.Attr, len(r.Value))
			}
			b = append(b, r.Format, r.Attr)
			b = binary.LittleEndian.AppendUint16(b, uint16(len(r.Value)))
			b = append(b, r.Value...)
		default:
			return nil, fmt.Errorf("attribute %d (%#x): unknown format %#x", j, r.Attr, r.Format)
		}
	}
	return b, nil
}

func alignUp(x, a uint64) uint64 {
	if a <= 1 {
		return x
	}
	return (x + a - 1) / a * a
}

// maxFile bounds the size of a written image, and maxAlign the alignment
// of a section in it.
const (
	maxFile  = 1 << 31
	maxAlign = 1 << 16
)

// layout assigns file offsets, visiting the sections and header tables
// in the order the file was read with.
func (w *writer) layout() error {
	f := w.f
	const (
		shTable = -1
		phTable = -2
	)
	order := make([]int, 0, len(f.Sections)+2)
	for i := range f.Sections[min(1, len(f.Sections)):] {
		order = append(order, i+1)
	}
	if len(f.Sections) > 0 {
		order = append(order, shTable)
	}
	if len(f.Progs) > 0 {
		order = append(order, phTable)
	}
	rank := func(i int) int {
		switch i {
		case shTable:
			return f.shrank
		case phTable:
			return f.phrank
		}
		if r := f.Sections[i].rank; r > 0 {
			return r
		}
		return math.MaxInt // a section the caller appended
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(rank(a), rank(b)) })

	w.offs = make([]uint64, len(f.Sections))
	w.index = make(map[*Section]int, len(f.Sections))
	for i, s := range f.Sections {
		w.index[s] = i
	}
	pos, end := uint64(ehdrSize), uint64(ehdrSize)
	w.fills = w.fills[:0]
	fill := func(off uint64, g gap) {
		if g.fill != nil && off-end == uint64(len(g.fill)) {
			w.fills = append(w.fills, filler{end, g.fill})
		}
	}
	for _, i := range order {
		switch i {
		case shTable:
			w.shoff = pos + f.shpad.n
			fill(w.shoff, f.shpad)
			pos = w.shoff + uint64(len(f.Sections))*shdrSize
			end = pos
			continue
		case phTable:
			w.phoff = pos + f.phpad.n
			fill(w.phoff, f.phpad)
			pos = w.phoff + uint64(len(f.Progs))*phdrSize
			end = pos
			continue
		}
		s := f.Sections[i]
		if s.Align > maxAlign {
			return fmt.Errorf("cubin: section %d %s: alignment %#x exceeds %#x", i, s.Name, s.Align, maxAlign)
		}
		switch {
		case !hasFileBytes(s.Type):
			pos = alignUp(pos, s.Align)
			w.offs[i] = pos
		case w.shares(i):
			w.offs[i] = w.offs[w.index[s.alias]] + s.aliasAt
		default:
			w.offs[i] = alignUp(pos, s.Align) + s.pad.n
			fill(w.offs[i], s.pad)
			pos = w.offs[i] + uint64(len(w.contents[i]))
			end = pos
		}
	}
	if len(f.Sections) > 0 {
		w.offs[0] = f.Sections[0].off
	}
	if len(f.Progs) == 0 {
		w.phoff = f.phoff
	}
	w.end = end
	if pos > maxFile || w.phoff > maxFile {
		return fmt.Errorf("cubin: image exceeds %d bytes", uint64(maxFile))
	}
	return nil
}

// shares reports whether section i still shares the bytes it shared
// when read.
func (w *writer) shares(i int) bool {
	s := w.f.Sections[i]
	j, ok := w.index[s.alias]
	if s.alias == nil || !ok || s.alias.rank > s.rank {
		return false
	}
	t, b := w.contents[j], w.contents[i]
	return s.aliasAt+uint64(len(b)) <= uint64(len(t)) && bytes.Equal(t[s.aliasAt:s.aliasAt+uint64(len(b))], b)
}

// segment returns the offset, file size and memory size of p.
func (w *writer) segment(p *Prog) (off, filesz, memsz uint64) {
	nprog := uint64(len(w.f.Progs))
	if len(p.files) == 0 && len(p.nobits) == 0 && !p.phdrs {
		if i, ok := w.index[p.anchor]; ok {
			return w.offs[i], p.Filesz, p.Memsz
		}
		return p.Off, p.Filesz, p.Memsz
	}
	start, end := ^uint64(0), uint64(0)
	if p.phdrs {
		start, end = w.phoff, w.phoff+nprog*phdrSize
	}
	for _, s := range p.files {
		i := w.index[s]
		start = min(start, w.offs[i])
		end = max(end, w.offs[i]+uint64(len(w.contents[i])))
	}
	if len(p.nobits) > 0 {
		// The file part runs to the first section without file bytes,
		// which may sit past the last file byte for alignment.
		n := w.offs[w.index[p.nobits[0]]]
		start, end = min(start, n), max(end, n)
	}
	filesz = end - start
	memsz = filesz
	for _, s := range p.nobits {
		memsz = alignUp(memsz, s.Align) + s.Size
	}
	return start, filesz, memsz
}

func (w *writer) emit() []byte {
	f := w.f
	le := binary.LittleEndian
	size := max(uint64(ehdrSize), w.phoff+uint64(len(f.Progs))*phdrSize)
	size = max(size, w.shoff+uint64(len(f.Sections))*shdrSize)
	for i, b := range w.contents {
		size = max(size, w.offs[i]+uint64(len(b)))
	}
	if w.f.trail != nil && size == w.end {
		size += uint64(len(w.f.trail))
	}
	out := make([]byte, size)
	if w.f.trail != nil && size == w.end+uint64(len(w.f.trail)) {
		copy(out[w.end:], w.f.trail)
	}
	for _, x := range w.fills {
		copy(out[x.off:], x.data)
	}

	h := out[:ehdrSize]
	copy(h, f.Header.Ident[:])
	le.PutUint16(h[16:], uint16(f.Header.Type))
	le.PutUint16(h[18:], uint16(f.Header.Machine))
	le.PutUint32(h[20:], f.Header.Version)
	le.PutUint64(h[24:], f.Header.Entry)
	le.PutUint64(h[32:], w.phoff)
	le.PutUint64(h[40:], w.shoff)
	le.PutUint32(h[48:], f.Header.Flags)
	le.PutUint16(h[52:], f.ehsize)
	le.PutUint16(h[54:], f.phentsize)
	le.PutUint16(h[56:], uint16(len(f.Progs)))
	le.PutUint16(h[58:], shdrSize)
	if len(f.Sections) == 0 {
		le.PutUint16(h[58:], 0)
	}
	le.PutUint16(h[60:], uint16(len(f.Sections)))
	le.PutUint16(h[62:], f.Header.Shstrndx)

	for i, s := range f.Sections {
		b := w.contents[i]
		copy(out[w.offs[i]:], b)
		e := out[w.shoff+uint64(i)*shdrSize:]
		size := uint64(len(b))
		if !hasFileBytes(s.Type) {
			size = s.Size
		}
		le.PutUint32(e[0:], w.nameOffs[i])
		le.PutUint32(e[4:], uint32(s.Type))
		le.PutUint64(e[8:], uint64(s.Flags))
		le.PutUint64(e[16:], s.Addr)
		le.PutUint64(e[24:], w.offs[i])
		le.PutUint64(e[32:], size)
		le.PutUint32(e[40:], s.Link)
		le.PutUint32(e[44:], s.Info)
		le.PutUint64(e[48:], s.Align)
		le.PutUint64(e[56:], s.Entsize)
	}
	for i, p := range f.Progs {
		off, filesz, memsz := w.segment(p)
		e := out[w.phoff+uint64(i)*phdrSize:]
		le.PutUint32(e[0:], uint32(p.Type))
		le.PutUint32(e[4:], uint32(p.Flags))
		le.PutUint64(e[8:], off)
		le.PutUint64(e[16:], p.Vaddr)
		le.PutUint64(e[24:], p.Paddr)
		le.PutUint64(e[32:], filesz)
		le.PutUint64(e[40:], memsz)
		le.PutUint64(e[48:], p.Align)
	}
	return out
}
