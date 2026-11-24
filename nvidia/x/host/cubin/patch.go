package cubin

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// EIATTR attributes the patch API treats specially, identified by
// observing the cubins nvcc and ptxas write.
const (
	AttrFrameSize     = elfinspect.AttrFrameSize // module-wide, per function
	AttrMinStackSize  = 0x12                     // EIATTR_MIN_STACK_SIZE: module-wide, per function
	AttrMaxStackSize  = 0x23                     // EIATTR_MAX_STACK_SIZE: module-wide, per function
	AttrRegCount      = elfinspect.AttrRegCount  // module-wide, per function
	AttrParamCBank    = elfinspect.AttrParamCBank
	AttrMaxThreads    = elfinspect.AttrMaxThreads
	AttrReqNTID       = elfinspect.AttrReqNTID
	AttrMaxRegCount   = elfinspect.AttrMaxRegCount
	AttrExitOffsets   = 0x1c // EIATTR_EXIT_INSTR_OFFSETS: offsets of EXIT instructions
	AttrCoopOffsets   = 0x28 // EIATTR_COOP_GROUP_INSTR_OFFSETS: offsets, one per mask
	AttrCoopMasks     = 0x29 // EIATTR_COOP_GROUP_MASK_REGIDS: one word per coop offset
	AttrWarpOffsets   = 0x31 // EIATTR_INT_WARP_WIDE_INSTR_OFFSETS
	AttrBranchTargets = 0x34 // EIATTR_INDIRECT_BRANCH_TARGETS
	AttrMbarOffsets   = 0x39 // EIATTR_MBARRIER_INSTR_OFFSETS
	AttrLoadOffsets   = 0x44 // EIATTR_UNUSED_LOAD_BYTE_OFFSET
	AttrAnnotations   = 0x55 // EIATTR_ANNOTATIONS: records holding code offsets
	AttrExterns       = 0x0f // EIATTR_EXTERNS: symbol indices of external functions
)

// moduleSymAttrs are the module-wide .nv.info attributes whose payload
// is a function symbol index and a 32-bit value.
var moduleSymAttrs = map[byte]bool{
	AttrFrameSize:    true,
	AttrMinStackSize: true,
	AttrMaxStackSize: true,
	AttrRegCount:     true,
}

// moduleOtherAttrs are module-wide attributes that hold no symbol index.
var moduleOtherAttrs = map[byte]bool{0x53: true, 0x5f: true}

// codeFreeAttrs are the per-kernel attributes observed to hold neither
// code offsets nor symbol indices; symAttrs those that hold a symbol
// index. Every other per-kernel attribute is treated as referring to
// offsets in the kernel's code.
var (
	codeFreeAttrs = map[byte]bool{
		0x04: true, AttrMaxThreads: true, AttrReqNTID: true, elfinspect.AttrKParamInfo: true,
		elfinspect.AttrCBankParamSize: true, AttrMaxRegCount: true, 0x1e: true,
		0x35: true, 0x36: true, 0x37: true, 0x38: true, 0x3d: true, 0x3e: true, 0x41: true,
		0x4a: true, 0x4c: true, 0x50: true, 0x51: true, 0x54: true, 0x5f: true, 0x66: true,
		0x6b: true, 0x6d: true,
	}
	kernelSymAttrs = map[byte]bool{AttrParamCBank: true, AttrExterns: true}
)

// codeNoSymAttrs are per-kernel attributes that refer to code offsets
// in ways other than a plain offset list, and hold no symbol indices.
var codeNoSymAttrs = map[byte]bool{
	AttrCoopMasks: true, AttrBranchTargets: true, AttrMbarOffsets: true,
	AttrLoadOffsets: true, AttrAnnotations: true,
}

// offsetListAttrs hold a list of 32-bit code offsets, each the offset of
// an instruction.
var offsetListAttrs = map[byte]bool{AttrExitOffsets: true, AttrCoopOffsets: true, AttrWarpOffsets: true}

// codeInfoSym masks the symbol index in a code section's sh_info.
const codeInfoSym = 1<<24 - 1

// Section types and names the patch API knows.
const (
	shtCallgraph   elf.SectionType = 0x70000001
	shtCapmercText elf.SectionType = 0x70000016
)

// A Text is the code of one kernel and the facts that refer to offsets
// in it.
type Text struct {
	Code []byte

	// Relocs are the relocations that apply to Code.
	Relocs []Reloc

	// CodeAttrs holds the payloads of the kernel's .nv.info.<kernel>
	// attributes that refer to offsets in Code, such as the EXIT
	// offsets (AttrExitOffsets), keyed by attribute. Attributes not
	// known to be free of code offsets are included.
	CodeAttrs map[byte][]byte
}

// kernelText returns the function symbol and text section of kernel.
func (f *File) kernelText(kernel string) (sym, sec int, err error) {
	sym = f.SymbolIndex(kernel)
	if sym < 0 {
		return 0, 0, fmt.Errorf("cubin: kernel %s: no such symbol", kernel)
	}
	s := f.Symbols[sym]
	if s.Type() != elf.STT_FUNC || s.Shndx == elf.SHN_UNDEF || s.Shndx >= elf.SHN_LORESERVE || int(s.Shndx) >= len(f.Sections) {
		return 0, 0, fmt.Errorf("cubin: kernel %s: not a defined function", kernel)
	}
	sec = int(s.Shndx)
	t := f.Sections[sec]
	if t.Flags&elf.SHF_EXECINSTR == 0 || t.Data == nil {
		return 0, 0, fmt.Errorf("cubin: kernel %s: section %s is not code", kernel, t.Name)
	}
	return sym, sec, nil
}

// relocSection returns the index of the SHT_REL or SHT_RELA section that
// applies to section sec, or -1.
func (f *File) relocSection(sec int) (int, error) {
	idx := -1
	for i, s := range f.Sections {
		if (s.Type == elf.SHT_REL || s.Type == elf.SHT_RELA) && int(s.Info) == sec {
			if idx >= 0 {
				return 0, fmt.Errorf("cubin: section %s has two relocation sections", f.Sections[sec].Name)
			}
			if !s.decoded() {
				return 0, fmt.Errorf("cubin: relocation section %s did not decode", s.Name)
			}
			idx = i
		}
	}
	return idx, nil
}

// infoSection returns the .nv.info.<kernel> section for the text section
// sec, or nil.
func (f *File) infoSection(sec int) (*Section, error) {
	for _, s := range f.Sections {
		if s.Type == SHT_CUDA_INFO && s.Flags&elf.SHF_INFO_LINK != 0 && int(s.Info) == sec {
			if !s.decoded() {
				return nil, fmt.Errorf("cubin: %s did not decode", s.Name)
			}
			return s, nil
		}
	}
	return nil, nil
}

// Text returns a copy of kernel's code, relocations and code attributes.
func (f *File) Text(kernel string) (Text, error) {
	_, sec, err := f.kernelText(kernel)
	if err != nil {
		return Text{}, err
	}
	t := Text{Code: bytes.Clone(f.Sections[sec].Data), CodeAttrs: make(map[byte][]byte)}
	ri, err := f.relocSection(sec)
	if err != nil {
		return Text{}, err
	}
	if ri >= 0 {
		t.Relocs = slices.Clone(f.Sections[ri].Relocs)
	}
	info, err := f.infoSection(sec)
	if err != nil {
		return Text{}, err
	}
	if info != nil {
		for _, r := range info.Attrs {
			if !codeFreeAttrs[r.Attr] && !kernelSymAttrs[r.Attr] {
				if _, dup := t.CodeAttrs[r.Attr]; dup {
					return Text{}, fmt.Errorf("cubin: %s: attribute %#x appears twice", info.Name, r.Attr)
				}
				t.CodeAttrs[r.Attr] = bytes.Clone(r.Value)
			}
		}
	}
	return t, nil
}

// ReplaceText gives kernel the code, relocations and code attributes in
// t. It sets the size of the text section, of the kernel's symbol and of
// its .debug_frame entry, replaces the section's relocations and the
// kernel's code attributes, and lays out the sections after it anew.
//
// t.CodeAttrs must hold every code attribute the kernel has, as [File.Text]
// returns them; a payload of nil removes the attribute, and an attribute
// the kernel lacks is added. The offsets in EXIT, cooperative-group and
// warp-wide offset lists must name instructions inside t.Code.
//
// ReplaceText refuses a kernel with a .nv.capmerc.text.<kernel> section,
// which would go stale (see [File.StripCapmerc]), and a symbol inside the
// section that the new code no longer reaches. Line tables
// (.debug_line, .nv_debug_line_sass) are left as they are.
func (f *File) ReplaceText(kernel string, t Text) error {
	sym, sec, err := f.kernelText(kernel)
	if err != nil {
		return err
	}
	text := f.Sections[sec]
	for _, s := range f.Sections {
		if s.Type == shtCapmercText && s.Name == elfinspect.CapmercTextPrefix+kernel {
			return fmt.Errorf("cubin: kernel %s: %w", kernel, &elfinspect.CapmercError{Sections: []elfinspect.CapmercSection{{Name: s.Name}}})
		}
	}
	n := uint64(len(t.Code))
	if n == 0 || n%instructionAlign(f) != 0 {
		return fmt.Errorf("cubin: kernel %s: code of %d bytes is not whole instructions", kernel, n)
	}
	for i, s := range f.Symbols {
		if int(s.Shndx) == sec && i != sym && s.Value > n {
			return fmt.Errorf("cubin: kernel %s: symbol %s at %#x lies past the new code", kernel, s.Name, s.Value)
		}
	}
	for i, r := range t.Relocs {
		if r.Offset >= n || int(r.Sym) >= len(f.Symbols) {
			return fmt.Errorf("cubin: kernel %s: relocation %d at %#x against symbol %d out of range", kernel, i, r.Offset, r.Sym)
		}
	}
	info, err := f.infoSection(sec)
	if err != nil {
		return err
	}
	if err := checkCodeAttrs(info, t.CodeAttrs, n); err != nil {
		return fmt.Errorf("cubin: kernel %s: %w", kernel, err)
	}
	ri, err := f.relocSection(sec)
	if err != nil {
		return err
	}

	old := uint64(len(text.Data))
	text.Data = bytes.Clone(t.Code)
	if s := &f.Symbols[sym]; s.Value == 0 && s.Size == old {
		s.Size = n
	}
	switch {
	case ri >= 0:
		f.Sections[ri].Relocs = slices.Clone(t.Relocs)
	case len(t.Relocs) > 0:
		f.AddSection(&Section{
			Name:    ".rela" + text.Name,
			Type:    elf.SHT_RELA,
			Flags:   elf.SHF_INFO_LINK,
			Link:    uint32(f.symtab()),
			Info:    uint32(sec),
			Align:   8,
			Entsize: relaSize,
			Relocs:  slices.Clone(t.Relocs),
		})
	}
	if info == nil && len(t.CodeAttrs) > 0 {
		info = f.Sections[f.addInfoSection(kernel, sec)]
	}
	if info != nil {
		setCodeAttrs(info, t.CodeAttrs)
	}
	f.setFrameRange(sym, old, n)
	return nil
}

// instructionAlign returns the size of one instruction for f's SM.
func instructionAlign(f *File) uint64 {
	if f.Header.Machine == elf.EM_CUDA && f.sm() >= 70 {
		return 16
	}
	return 8
}

// sm returns the SM number the header records, or 0.
func (f *File) sm() int {
	flags := f.Header.Flags
	if f.Header.Ident[elf.EI_ABIVERSION] >= 8 {
		return int(flags >> 8 & 0xff)
	}
	return int(flags & 0xff)
}

func checkCodeAttrs(info *Section, attrs map[byte][]byte, n uint64) error {
	if info != nil {
		for _, r := range info.Attrs {
			if codeFreeAttrs[r.Attr] || kernelSymAttrs[r.Attr] {
				continue
			}
			if _, ok := attrs[r.Attr]; !ok {
				return fmt.Errorf("attribute %#x refers to code offsets; Text.CodeAttrs must give it", r.Attr)
			}
		}
	}
	for a, v := range attrs {
		if codeFreeAttrs[a] || kernelSymAttrs[a] {
			return fmt.Errorf("attribute %#x holds no code offsets; set it with SetKernelAttr", a)
		}
		if len(v) > 0xffff {
			return fmt.Errorf("attribute %#x: %d-byte payload", a, len(v))
		}
		if !offsetListAttrs[a] || v == nil {
			continue
		}
		if len(v)%4 != 0 {
			return fmt.Errorf("attribute %#x: %d bytes is not a list of offsets", a, len(v))
		}
		for i := 0; i < len(v); i += 4 {
			if off := uint64(binary.LittleEndian.Uint32(v[i:])); off%16 != 0 || off >= n {
				return fmt.Errorf("attribute %#x: offset %#x is not an instruction of %d-byte code", a, off, n)
			}
		}
	}
	if offs, masks := attrs[AttrCoopOffsets], attrs[AttrCoopMasks]; masks != nil && len(offs) != len(masks) {
		return fmt.Errorf("attribute %#x lists %d offsets but %#x %d masks", AttrCoopOffsets, len(offs)/4, AttrCoopMasks, len(masks)/4)
	}
	return nil
}

// setCodeAttrs replaces, removes or appends info's code attributes.
func setCodeAttrs(info *Section, attrs map[byte][]byte) {
	done := make(map[byte]bool)
	recs := info.Attrs[:0:0]
	for _, r := range info.Attrs {
		v, ok := attrs[r.Attr]
		switch {
		case !ok:
			recs = append(recs, r)
		case v != nil:
			recs = append(recs, elfinspect.NVInfoRecord{Format: elfinspect.FormatSVal, Attr: r.Attr, Value: bytes.Clone(v)})
		}
		done[r.Attr] = true
	}
	for _, a := range slices.Sorted(maps.Keys(attrs)) {
		if !done[a] && attrs[a] != nil {
			recs = append(recs, elfinspect.NVInfoRecord{Format: elfinspect.FormatSVal, Attr: a, Value: bytes.Clone(attrs[a])})
		}
	}
	info.Attrs = recs
}

// setFrameRange sets the address range of the .debug_frame entry whose
// start relocates against symbol sym from old to n. An entry holding
// another range is left alone.
func (f *File) setFrameRange(sym int, old, n uint64) {
	frame := f.SectionIndex(".debug_frame")
	if frame < 0 || f.Sections[frame].Data == nil {
		return
	}
	ri, err := f.relocSection(frame)
	if err != nil || ri < 0 {
		return
	}
	data := f.Sections[frame].Data
	for _, r := range f.Sections[ri].Relocs {
		// A 64-bit FDE holds the initial location, which the relocation
		// fills, followed by the 8-byte address range.
		if int(r.Sym) == sym && r.Offset+16 <= uint64(len(data)) && binary.LittleEndian.Uint64(data[r.Offset+8:]) == old {
			binary.LittleEndian.PutUint64(data[r.Offset+8:], n)
		}
	}
}

// addInfoSection adds an empty .nv.info.<kernel> section for the text
// section sec and returns its index.
func (f *File) addInfoSection(kernel string, sec int) int {
	return f.AddSection(&Section{
		Name:  ".nv.info." + kernel,
		Type:  SHT_CUDA_INFO,
		Flags: elf.SHF_INFO_LINK,
		Link:  uint32(f.symtab()),
		Info:  uint32(sec),
		Align: 4,
		Attrs: []elfinspect.NVInfoRecord{},
	})
}

// SVal returns an EIFMT_SVAL attribute record whose payload is words,
// little-endian.
func SVal(attr byte, words ...uint32) elfinspect.NVInfoRecord {
	v := make([]byte, 0, 4*len(words))
	for _, w := range words {
		v = binary.LittleEndian.AppendUint32(v, w)
	}
	return elfinspect.NVInfoRecord{Format: elfinspect.FormatSVal, Attr: attr, Value: v}
}

// HVal returns an EIFMT_HVAL attribute record holding v.
func HVal(attr byte, v uint16) elfinspect.NVInfoRecord {
	return elfinspect.NVInfoRecord{Format: elfinspect.FormatHVal, Attr: attr, Value: binary.LittleEndian.AppendUint16(nil, v)}
}

// SetKernelAttr sets an attribute of kernel's .nv.info.<kernel>
// section: it replaces the first record with the same attribute, or
// appends r. It creates the section when the kernel has none.
// Attributes that refer to code offsets are set with [File.ReplaceText].
func (f *File) SetKernelAttr(kernel string, r elfinspect.NVInfoRecord) error {
	_, sec, err := f.kernelText(kernel)
	if err != nil {
		return err
	}
	if !codeFreeAttrs[r.Attr] && !kernelSymAttrs[r.Attr] {
		return fmt.Errorf("cubin: kernel %s: attribute %#x may refer to code offsets; set it with ReplaceText", kernel, r.Attr)
	}
	if _, err := encodeAttrs([]elfinspect.NVInfoRecord{r}); err != nil {
		return fmt.Errorf("cubin: kernel %s: %w", kernel, err)
	}
	info, err := f.infoSection(sec)
	if err != nil {
		return err
	}
	if info == nil {
		info = f.Sections[f.addInfoSection(kernel, sec)]
	}
	r.Value = bytes.Clone(r.Value)
	if i := slices.IndexFunc(info.Attrs, func(x elfinspect.NVInfoRecord) bool { return x.Attr == r.Attr }); i >= 0 {
		info.Attrs[i] = r
	} else {
		info.Attrs = append(info.Attrs, r)
	}
	return nil
}

// SetModuleAttr sets a module-wide per-function attribute of kernel in
// .nv.info, such as its register count (AttrRegCount) or stack frame
// (AttrFrameSize), to v. It replaces the record for kernel's symbol, or
// appends one.
func (f *File) SetModuleAttr(kernel string, attr byte, v uint32) error {
	sym, _, err := f.kernelText(kernel)
	if err != nil {
		return err
	}
	if !moduleSymAttrs[attr] {
		return fmt.Errorf("cubin: attribute %#x is not a module-wide per-function attribute", attr)
	}
	info := f.Section(".nv.info")
	if info == nil {
		f.AddSection(&Section{Name: ".nv.info", Type: SHT_CUDA_INFO, Link: uint32(f.symtab()), Align: 4, Attrs: []elfinspect.NVInfoRecord{}})
		info = f.Section(".nv.info")
	}
	if !info.decoded() {
		return errors.New("cubin: .nv.info did not decode")
	}
	for i, r := range info.Attrs {
		if r.Attr == attr && r.Format == elfinspect.FormatSVal && len(r.Value) == 8 && binary.LittleEndian.Uint32(r.Value) == uint32(sym) {
			info.Attrs[i] = SVal(attr, uint32(sym), v)
			return nil
		}
	}
	info.Attrs = append(info.Attrs, SVal(attr, uint32(sym), v))
	return nil
}

// AddSection appends s to f's sections and returns its index. The writer
// places it after the sections read; no segment covers it unless one is
// added with [File.AddSegment]. A decoded kind of section (SHT_REL,
// SHT_RELA or SHT_CUDA_INFO) without Data is written from s.Relocs or
// s.Attrs. A section appended to Sections directly is placed the same
// way.
func (f *File) AddSection(s *Section) int {
	r := maxSectionRank(f) + 1
	// Header tables that follow the last section stay after it.
	if f.shrank >= r {
		f.shrank++
	}
	if f.phrank >= r {
		f.phrank++
	}
	s.rank = r
	f.Sections = append(f.Sections, s)
	return len(f.Sections) - 1
}

func maxSectionRank(f *File) int {
	r := 0
	for _, s := range f.Sections {
		r = max(r, s.rank)
	}
	return r
}

// AddSegment adds a program header covering the given sections and
// returns it. The sections must have been added in file order after the
// last section the file was read with, as [File.AddSection] places them.
func (f *File) AddSegment(typ elf.ProgType, flags elf.ProgFlag, sections ...int) (*Prog, error) {
	p := &Prog{Type: typ, Flags: flags, Align: 8}
	for _, i := range sections {
		if i <= 0 || i >= len(f.Sections) {
			return nil, fmt.Errorf("cubin: segment: no section %d", i)
		}
		s := f.Sections[i]
		if hasFileBytes(s.Type) {
			p.files = append(p.files, s)
		} else {
			p.nobits = append(p.nobits, s)
		}
	}
	if len(f.Progs) == 0 {
		f.phentsize = phdrSize
		f.phrank = max(maxSectionRank(f), f.shrank) + 1
	}
	f.Progs = append(f.Progs, p)
	return p, nil
}

// AddSymbol appends sym to the symbol table and returns its index. A
// local symbol is inserted after the existing locals instead, and the
// references to the symbols after it are renumbered.
func (f *File) AddSymbol(sym Symbol) (int, error) {
	st := f.symtab()
	if st < 0 {
		return 0, errors.New("cubin: no symbol table")
	}
	if sym.Name != "" && f.SymbolIndex(sym.Name) >= 0 {
		return 0, fmt.Errorf("cubin: symbol %s already defined", sym.Name)
	}
	if sym.Bind() != elf.STB_LOCAL {
		f.Symbols = append(f.Symbols, sym)
		return len(f.Symbols) - 1, nil
	}
	at := int(f.Sections[st].Info)
	if err := f.renumber(func(i int) int {
		if i >= at {
			return i + 1
		}
		return i
	}); err != nil {
		return 0, err
	}
	f.Symbols = slices.Insert(f.Symbols, at, sym)
	f.Sections[st].Info++
	return at, nil
}

// RenameSymbol renames the symbol old to new.
func (f *File) RenameSymbol(old, new string) error {
	i := f.SymbolIndex(old)
	if i < 0 {
		return fmt.Errorf("cubin: no symbol %s", old)
	}
	if new == "" || f.SymbolIndex(new) >= 0 {
		return fmt.Errorf("cubin: cannot rename %s to %q", old, new)
	}
	f.Symbols[i].Name = new
	return nil
}

// RenameKernel renames kernel to new: its symbol and the sections named
// after it, such as .text.<kernel>, .nv.info.<kernel> and
// .nv.constant0.<kernel>. The copies in .nv.merc sections are left alone;
// a cubin that has them should have its capmerc sections stripped.
func (f *File) RenameKernel(kernel, new string) error {
	if _, _, err := f.kernelText(kernel); err != nil {
		return err
	}
	if err := f.RenameSymbol(kernel, new); err != nil {
		return err
	}
	for _, s := range f.Sections {
		if strings.HasPrefix(s.Name, ".nv.merc.") {
			continue
		}
		for _, p := range []string{".text.", ".rel.text.", ".rela.text.", ".nv.info.", ".nv.constant0.", ".nv.shared.", elfinspect.CapmercTextPrefix} {
			if s.Name == p+kernel {
				s.Name = p + new
			}
		}
	}
	return nil
}

// RemoveSymbol removes the symbol named name and renumbers the
// references to the symbols after it. It refuses a symbol that a
// relocation, an attribute, the call graph or a section refers to.
func (f *File) RemoveSymbol(name string) error {
	idx := f.SymbolIndex(name)
	if idx < 0 {
		return fmt.Errorf("cubin: no symbol %s", name)
	}
	used := false
	if err := f.visitSymbolRefs(func(i int) int {
		used = used || i == idx
		return i
	}); err != nil {
		return err
	}
	if used {
		return fmt.Errorf("cubin: symbol %s is referenced", name)
	}
	if err := f.renumber(func(i int) int {
		if i > idx {
			return i - 1
		}
		return i
	}); err != nil {
		return err
	}
	st := f.symtab()
	if int(f.Sections[st].Info) > idx {
		f.Sections[st].Info--
	}
	if x := f.SectionIndex(".symtab_shndx"); x >= 0 {
		s := f.Sections[x]
		if uint64(len(s.Data)) == uint64(len(f.Symbols))*4 {
			s.Data = slices.Delete(s.Data, 4*idx, 4*idx+4)
		}
	}
	f.Symbols = slices.Delete(f.Symbols, idx, idx+1)
	return nil
}

// renumber applies m to every reference to a symbol index.
func (f *File) renumber(m func(int) int) error {
	if err := f.visitSymbolRefs(func(int) int { return -1 }); err != nil {
		return err
	}
	return f.visitSymbolRefs(m)
}

// visitSymbolRefs calls visit for each reference to a .symtab index
// and stores what it returns, unless it returns -1. It returns an error,
// changing nothing, when f has a reference it cannot account for.
func (f *File) visitSymbolRefs(visit func(int) int) error {
	st := f.symtab()
	if st < 0 {
		return errors.New("cubin: no symbol table")
	}
	set := func(p *uint32) {
		if v := visit(int(*p)); v >= 0 {
			*p = uint32(v)
		}
	}
	for _, s := range f.Sections {
		if int(s.Link) != st || s.Type == elf.SHT_NULL {
			continue
		}
		switch {
		case s.Type == elf.SHT_REL || s.Type == elf.SHT_RELA:
			if !s.decoded() {
				return fmt.Errorf("cubin: %s did not decode", s.Name)
			}
			for i := range s.Relocs {
				set(&s.Relocs[i].Sym)
			}
		case s.Type == SHT_CUDA_INFO:
			if !s.decoded() {
				return fmt.Errorf("cubin: %s did not decode", s.Name)
			}
			module := s.Flags&elf.SHF_INFO_LINK == 0
			for i, r := range s.Attrs {
				known, sym := moduleOtherAttrs[r.Attr], moduleSymAttrs[r.Attr]
				if !module {
					known, sym = codeFreeAttrs[r.Attr] || offsetListAttrs[r.Attr] || codeNoSymAttrs[r.Attr], kernelSymAttrs[r.Attr]
				}
				switch {
				case sym && r.Attr == AttrExterns && r.Format == elfinspect.FormatSVal && len(r.Value)%4 == 0:
					v := bytes.Clone(r.Value)
					for j := 0; j < len(v); j += 4 {
						x := binary.LittleEndian.Uint32(v[j:])
						set(&x)
						binary.LittleEndian.PutUint32(v[j:], x)
					}
					s.Attrs[i].Value = v
				case sym && r.Format == elfinspect.FormatSVal && len(r.Value) >= 4:
					v := binary.LittleEndian.Uint32(r.Value)
					set(&v)
					s.Attrs[i].Value = binary.LittleEndian.AppendUint32(nil, v)
					s.Attrs[i].Value = append(s.Attrs[i].Value, r.Value[4:]...)
				case !known && !sym:
					return fmt.Errorf("cubin: %s: attribute %#x may hold symbol indices", s.Name, r.Attr)
				}
			}
		case s.Type == shtCallgraph:
			if len(s.Data)%4 != 0 {
				return fmt.Errorf("cubin: %s: %d bytes", s.Name, len(s.Data))
			}
			for i := 0; i < len(s.Data); i += 4 {
				// Values from 0xffff0000 up are markers, not symbols.
				if v := binary.LittleEndian.Uint32(s.Data[i:]); v != 0 && v < 0xffff0000 {
					set(&v)
					binary.LittleEndian.PutUint32(s.Data[i:], v)
				}
			}
		case s.Flags&elf.SHF_EXECINSTR != 0:
			// The low 24 bits of a code section's sh_info are its
			// function's symbol index; older toolkits keep the
			// register count in the top 8.
			v := s.Info & codeInfoSym
			set(&v)
			s.Info = s.Info&^codeInfoSym | v&codeInfoSym
		case s.Type == elf.SHT_SYMTAB_SHNDX:
		default:
			return fmt.Errorf("cubin: section %s (type %#x) links to the symbol table", s.Name, uint32(s.Type))
		}
	}
	return nil
}

// ToolkitVersion returns the CUDA toolkit (major, minor) recorded in f's
// .note.nv.tkinfo, .note.nv.cuinfo, or legacy ABI v7 e_version.
func (f *File) ToolkitVersion() (major, minor int, ok bool) {
	for _, s := range f.Sections {
		if s.Type == elf.SHT_NOTE && s.Name == ".note.nv.tkinfo" {
			if maj, min, found := elfinspect.ParseTkinfoVersion(s.Data); found {
				return maj, min, true
			}
		}
	}
	for _, s := range f.Sections {
		if s.Type == elf.SHT_NOTE && s.Name == ".note.nv.cuinfo" {
			if maj, min, found := elfinspect.ParseCuinfoVersion(s.Data); found {
				return maj, min, true
			}
		}
	}
	if f.Header.Ident[elf.EI_ABIVERSION] == 7 && f.Header.Version >= 70 && f.Header.Version < 1000 {
		return int(f.Header.Version / 10), int(f.Header.Version % 10), true
	}
	return 0, 0, false
}

// StripCapmercForDriver neutralizes matching .nv.capmerc.* sections like
// [File.StripCapmerc], but refuses pre-13.5 cubins when driverVersion >= 13050
// (returning an error wrapping [elfinspect.ErrCapmercStripUnsupported]) without
// mutating f.
func (f *File) StripCapmercForDriver(driverVersion int, kernels ...string) ([]string, error) {
	hasMatch := false
	for _, s := range f.Sections {
		if !strings.HasPrefix(s.Name, elfinspect.CapmercPrefix) {
			continue
		}
		if len(kernels) > 0 && !slices.ContainsFunc(kernels, func(k string) bool { return s.Name == elfinspect.CapmercTextPrefix+k }) {
			continue
		}
		hasMatch = true
		break
	}
	if !hasMatch {
		return nil, nil
	}
	if driverVersion >= elfinspect.MinDriverCapmercCompatBug {
		maj, min, ok := f.ToolkitVersion()
		if err := elfinspect.CheckStripCapmercToolkit(maj, min, ok, driverVersion); err != nil {
			return nil, err
		}
	}
	return f.StripCapmerc(kernels...), nil
}

// StripCapmerc neutralizes the .nv.capmerc.* sections of the given
// kernels, or of every kernel when none is given, as
// [elfinspect.StripCapmerc] does: each becomes an SHT_NULL section with
// no name or contents, so section indices are kept.
func (f *File) StripCapmerc(kernels ...string) []string {
	var names []string
	for _, s := range f.Sections {
		if !strings.HasPrefix(s.Name, elfinspect.CapmercPrefix) {
			continue
		}
		if len(kernels) > 0 && !slices.ContainsFunc(kernels, func(k string) bool { return s.Name == elfinspect.CapmercTextPrefix+k }) {
			continue
		}
		names = append(names, s.Name)
		*s = Section{rank: s.rank}
	}
	return names
}

// Kernels returns the entry points of f, as [elfinspect.Kernels] reads
// them from f's serialized form.
func (f *File) Kernels() ([]elfinspect.Kernel, error) {
	b, err := f.Bytes()
	if err != nil {
		return nil, err
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("cubin: reopen: %w", err)
	}
	return elfinspect.Kernels(ef)
}
