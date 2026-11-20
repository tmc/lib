package cubin

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// An UnsupportedError reports input that [Link] does not handle. Such
// input may be valid; a caller can link it with nvJitLink instead.
type UnsupportedError struct {
	Object int    // index of the object in the call to Link
	What   string // the unsupported section, symbol, relocation or attribute
}

func (e *UnsupportedError) Error() string {
	return fmt.Sprintf("cubin: link: object %d: unsupported %s", e.Object, e.What)
}

// Relocation types Link handles. The names describe the observed
// effect, not NVIDIA's names.
const (
	relAbs64      = 0x02 // 64-bit symbol address
	relAbs32Lo    = 0x38 // low 32 bits of an address, in an immediate
	relAbs32Hi    = 0x39 // high 32 bits of an address, in an immediate
	relImm32      = 0x3b // 32-bit offset in a constant bank, in an immediate
	relConstLDC   = 0x42 // 16-bit offset in a constant bank, at bit 38
	relFuncSize   = 0x49 // 64-bit size of a function
	relCallAbs    = 0x4b // absolute call target
	relConstULDC  = 0x73 // 16-bit offset in a constant bank, at bit 37
	shtRelConst0  = elf.SectionType(0x70000064)
	shtRelConst2  = elf.SectionType(0x70000066)
	shtRelConst3  = elf.SectionType(0x70000067)
	shtRelGInit   = elf.SectionType(0x70000008)
	shtPrototype  = elf.SectionType(0x70000002)
	shtCompat     = elf.SectionType(0x70000086)
	stoCUDAEntry  = 0x10 // st_other bit of a kernel
	stoShared     = 0x40 // st_other bit of a shared memory variable
	callgraphHead = 0xffffffff
)

// Link links relocatable cubins, as nvcc -rdc writes them, into an
// executable cubin.
//
// Link resolves global symbols across the objects, merges their
// .nv.constant3 banks, .nv.global data and call graphs, applies the
// relocations into constant banks and shared memory, and keeps the
// relocations the driver applies at load time. A function defined weak
// in several objects, such as a template instance, keeps its first
// definition. It recomputes
// each kernel's register count and minimum stack size over the call
// graph, as nvJitLink does. The .nv.merc and .nv.capmerc sections,
// which the driver does not need to load SASS for the objects' own
// architecture, are dropped.
//
// Link handles only the sections, relocations and attributes whose
// meaning has been checked against nvJitLink; for anything else, such
// as a jump table in a function that is not a kernel, or a function's
// global definition after a weak one, it returns an
// [*UnsupportedError]. Shared memory is laid out differently from
// nvJitLink: each kernel's variables get offsets of Link's choosing,
// which nvJitLink's may not equal.
func Link(objs ...*File) (*File, error) {
	if len(objs) == 0 {
		return nil, errors.New("cubin: link: no objects")
	}
	l := &linker{objs: objs}
	if err := l.classify(); err != nil {
		return nil, err
	}
	if err := l.prune(); err != nil {
		return nil, err
	}
	if err := l.shared(); err != nil {
		return nil, err
	}
	l.sections()
	if err := l.symbols(); err != nil {
		return nil, err
	}
	if err := l.contents(); err != nil {
		return nil, err
	}
	if err := l.info(); err != nil {
		return nil, err
	}
	l.segments()
	return l.out, nil
}

type linker struct {
	objs []*File
	out  *File

	kinds  [][]secKind     // kind of each input section
	dead   []map[int]bool  // input function symbols left out
	frames []frame         // each object's .debug_frame, without dead records
	place  []map[int]place // input section → place in the output
	syms   [][]int         // input symbol → output symbol, or -1
	edges  [][2]int        // call graph, in output symbols

	funcs map[string]fnRef // global and weak function definitions chosen
	lost  map[fnRef]bool   // weak function definitions passed over

	// Shared memory; see shared.
	sharedOff    map[fnRef]map[fnRef]uint64 // window offset of each shared variable, by kernel
	reachedBy    map[fnRef][]fnRef          // the kernels reaching each function
	sharedDefs   map[string]fnRef           // global shared variable definitions
	windows      map[fnRef]*window
	reserve      uint64
	hasDynShared bool
	windowOf     []*window    // parallel to shareds
	keepRela     map[int]bool // output relocation sections kept though empty

	texts, infos, const0s, relaTexts, shareds []int // output sections, parallel
	const2s, relaConst2s                      []int // output sections, parallel
	symtab, debugFrame, relaFrame             int
	const3, global, ginit, callgraph          int
	proto, modinfo, debugShared               int
}

// A place is where an input section's bytes land in the output.
type place struct {
	sec int
	off uint64
}

type secKind int

const (
	kDrop secKind = iota
	kSkip         // rebuilt from the objects' models
	kText
	kInfo
	kRelaText
	kConst0
	kConst3
	kGlobal
	kGlobalInit
	kDebugFrame
	kRelaFrame
	kNote
	kCompat
	kModInfo
	kCallgraph
	kPrototype
	kShared      // a kernel's .nv.shared
	kDebugShared // .nv_debug.shared
	kConst2      // a kernel's .nv.constant2, such as its jump tables
	kRelaConst2  // relocations of a kernel's .nv.constant2
)

func (l *linker) unsupported(obj int, format string, args ...any) error {
	return &UnsupportedError{Object: obj, What: fmt.Sprintf(format, args...)}
}

// classify finds the kind of every input section, refusing objects and
// sections Link does not handle.
func (l *linker) classify() error {
	first := l.objs[0]
	l.kinds = make([][]secKind, len(l.objs))
	texts := map[string]bool{}
	for o, f := range l.objs {
		h := f.Header
		switch {
		case h.Type != elf.ET_REL:
			return l.unsupported(o, "ELF type %v", h.Type)
		case h.Machine != first.Header.Machine || h.Flags != first.Header.Flags || h.Ident != first.Header.Ident:
			return l.unsupported(o, "target: e_flags %#x, object 0 has %#x", h.Flags, first.Header.Flags)
		case f.symtab() < 0:
			return l.unsupported(o, "object without a symbol table")
		}
		ks := make([]secKind, len(f.Sections))
		for i, s := range f.Sections {
			k, err := l.kind(o, i, s)
			if err != nil {
				return err
			}
			if k == kText {
				// Each function's sections keep their names, so two
				// objects cannot both define a local function of one
				// name. Two global definitions are a link error,
				// reported with the symbols.
				sym := int(s.Info & codeInfoSym)
				local := sym < len(f.Symbols) && f.Symbols[sym].Bind() == elf.STB_LOCAL
				if texts[s.Name] && local {
					return l.unsupported(o, "second section %s", s.Name)
				}
				texts[s.Name] = true
			}
			ks[i] = k
		}
		l.kinds[o] = ks
	}
	return nil
}

func (l *linker) kind(o, i int, s *Section) (secKind, error) {
	f := l.objs[o]
	name := s.Name
	switch {
	case i == 0, i == int(f.Header.Shstrndx), s.Type == elf.SHT_SYMTAB:
		return kSkip, nil
	case s.Type == elf.SHT_STRTAB && i == int(f.Sections[f.symtab()].Link):
		return kSkip, nil
	case strings.HasPrefix(name, ".nv.merc.") || strings.HasPrefix(name, ".nv.capmerc."):
		return kDrop, nil
	case s.Flags&elf.SHF_EXECINSTR != 0 && strings.HasPrefix(name, ".text."):
		return kText, nil
	case s.Type == SHT_CUDA_INFO && name == ".nv.info":
		return kModInfo, nil
	case s.Type == SHT_CUDA_INFO && strings.HasPrefix(name, ".nv.info."):
		return kInfo, nil
	case s.Type == elf.SHT_RELA && strings.HasPrefix(name, ".rela.text."):
		return kRelaText, nil
	case s.Type == elf.SHT_RELA && name == ".rela.debug_frame":
		return kRelaFrame, nil
	case s.Type == shtRelConst0 && strings.HasPrefix(name, ".nv.constant0."):
		return kConst0, nil
	case s.Type == shtRelConst3 && name == ".nv.constant3":
		return kConst3, nil
	case s.Type == shtRelGlobal && name == ".nv.global":
		return kGlobal, nil
	case s.Type == shtRelGInit && name == ".nv.global.init":
		return kGlobalInit, nil
	case s.Type == elf.SHT_PROGBITS && name == ".debug_frame":
		return kDebugFrame, nil
	case s.Type == elf.SHT_NOTE && (name == ".note.nv.tkinfo" || name == ".note.nv.cuinfo" || name == ".note.nv.cuver"):
		return kNote, nil
	case s.Type == shtCompat && name == ".nv.compat":
		return kCompat, nil
	case s.Type == shtCallgraph && name == ".nv.callgraph":
		return kCallgraph, nil
	case s.Type == shtPrototype && name == ".nv.prototype":
		return kPrototype, nil
	case s.Type == shtRelShared && strings.HasPrefix(name, ".nv.shared.") && s.Flags&elf.SHF_INFO_LINK != 0:
		return kShared, nil
	case s.Type == shtRelShared && name == ".nv_debug.shared":
		return kDebugShared, nil
	case s.Type == shtRelConst2 && strings.HasPrefix(name, ".nv.constant2.") && int(s.Info) < len(f.Sections):
		return kConst2, nil
	case s.Type == elf.SHT_RELA && strings.HasPrefix(name, ".rela.nv.constant2.") && int(s.Info) < len(f.Sections):
		// The tables seen hold offsets from the start of the
		// function, which need no relocation.
		if len(s.Relocs) > 0 {
			return 0, l.unsupported(o, "relocations in %s", name)
		}
		return kRelaConst2, nil
	}
	return 0, l.unsupported(o, "section %s (type %#x)", name, uint32(s.Type))
}

// add appends an output section.
func (l *linker) add(s *Section) int {
	s.rank = len(l.out.Sections)
	switch s.Type {
	case elf.SHT_REL, elf.SHT_RELA, SHT_CUDA_INFO, elf.SHT_SYMTAB:
		s.Data = nil // written from the decoded form
	}
	l.out.Sections = append(l.out.Sections, s)
	return len(l.out.Sections) - 1
}

// each calls fn for each input section of kind k, in object order.
func (l *linker) each(k secKind, fn func(o, i int, s *Section)) {
	for o, f := range l.objs {
		for i, s := range f.Sections {
			if l.kinds[o][i] == k {
				fn(o, i, s)
			}
		}
	}
}

// sections creates the output sections, in the order nvJitLink writes
// them, and places the input sections in them.
func (l *linker) sections() {
	h := l.objs[0].Header
	h.Type, h.Entry, h.Shstrndx = elf.ET_EXEC, 0, 1
	l.out = &File{Header: h, ehsize: ehdrSize, phentsize: phdrSize}
	l.place = make([]map[int]place, len(l.objs))
	for o := range l.objs {
		l.place[o] = map[int]place{}
	}
	none := -1
	l.debugFrame, l.relaFrame, l.const3, l.global, l.ginit, l.callgraph, l.proto, l.debugShared = none, none, none, none, none, none, none, none

	l.add(&Section{})
	l.add(&Section{Name: ".shstrtab", Type: elf.SHT_STRTAB, Align: 1, Data: []byte{0}})
	strtab := l.add(&Section{Name: ".strtab", Type: elf.SHT_STRTAB, Align: 1, Data: []byte{0}})
	l.symtab = l.add(&Section{Name: ".symtab", Type: elf.SHT_SYMTAB, Align: 8, Entsize: symSize, Link: uint32(strtab)})

	// merge places the input sections of kind k one after another in a
	// new output section like proto, each at its alignment.
	merge := func(k secKind, proto Section) int {
		idx := none
		var size uint64
		l.each(k, func(o, i int, s *Section) {
			if idx < 0 {
				p := proto
				p.Flags, p.Align = s.Flags, 1
				idx = l.add(&p)
			}
			out := l.out.Sections[idx]
			out.Align = max(out.Align, s.Align)
			if hasFileBytes(proto.Type) {
				data := s.Data
				if k == kDebugFrame {
					data = l.frames[o].data
				}
				off := alignUp(uint64(len(out.Data)), s.Align)
				out.Data = append(out.Data, make([]byte, off-uint64(len(out.Data)))...)
				out.Data = append(out.Data, data...)
				l.place[o][i] = place{idx, off}
			} else {
				off := alignUp(size, s.Align)
				size = off + s.Size
				out.Size = size
				l.place[o][i] = place{idx, off}
			}
		})
		return idx
	}
	l.debugFrame = merge(kDebugFrame, Section{Name: ".debug_frame", Type: elf.SHT_PROGBITS})
	for _, name := range []string{".note.nv.tkinfo", ".note.nv.cuinfo", ".note.nv.cuver"} {
		idx := none
		l.each(kNote, func(o, i int, s *Section) {
			if s.Name != name {
				return
			}
			if idx < 0 {
				idx = l.add(&Section{Name: name, Type: elf.SHT_NOTE, Flags: s.Flags, Align: s.Align, Info: s.Info, Link: s.Link, Data: []byte{}})
			}
			out := l.out.Sections[idx]
			if name == ".note.nv.tkinfo" || len(out.Data) == 0 {
				// Every object's toolkit note is kept; of the
				// other notes, which must agree, one copy is.
				off := alignUp(uint64(len(out.Data)), max(s.Align, 1))
				out.Data = append(out.Data, make([]byte, off-uint64(len(out.Data)))...)
				out.Data = append(out.Data, s.Data...)
			}
			l.place[o][i] = place{idx, 0}
		})
	}
	l.modinfo = l.add(&Section{Name: ".nv.info", Type: SHT_CUDA_INFO, Align: 4, Link: uint32(l.symtab), Attrs: []elfinspect.NVInfoRecord{}})
	l.each(kCompat, func(o, i int, s *Section) {
		if l.out.Section(".nv.compat") == nil {
			l.add(&Section{Name: s.Name, Type: s.Type, Flags: s.Flags, Align: s.Align, Data: s.Data})
		}
		l.place[o][i] = place{l.out.SectionIndex(".nv.compat"), 0}
	})

	// Per-function sections: the info, relocations, code and parameter
	// bank of each function, in the order of its code.
	type fn struct{ o, text int }
	var fns []fn
	l.each(kText, func(o, i int, s *Section) { fns = append(fns, fn{o, i}) })
	related := func(o int, k secKind, text int) int {
		for j, s := range l.objs[o].Sections {
			if l.kinds[o][j] == k && int(s.Info) == text {
				return j
			}
		}
		return none
	}
	l.texts = make([]int, len(fns))
	l.infos = make([]int, len(fns))
	l.relaTexts = make([]int, len(fns))
	l.const0s = make([]int, len(fns))
	copySec := func(o, j int, typ elf.SectionType) int {
		s := l.objs[o].Sections[j]
		c := &Section{Name: s.Name, Type: typ, Flags: s.Flags, Align: s.Align, Entsize: s.Entsize, Info: s.Info, Link: s.Link, Data: s.Data, Size: s.Size}
		if typ == SHT_CUDA_INFO {
			c.Attrs = []elfinspect.NVInfoRecord{}
		}
		if typ == elf.SHT_RELA {
			c.Relocs = []Reloc{}
		}
		idx := l.add(c)
		l.place[o][j] = place{idx, 0}
		return idx
	}
	for n, fn := range fns {
		l.infos[n] = none
		if j := related(fn.o, kInfo, fn.text); j >= 0 {
			l.infos[n] = copySec(fn.o, j, SHT_CUDA_INFO)
		}
	}
	l.callgraph = l.add(&Section{Name: ".nv.callgraph", Type: shtCallgraph, Align: 4, Entsize: 8, Link: uint32(l.symtab), Data: []byte{}})
	l.each(kCallgraph, func(o, i int, s *Section) { l.place[o][i] = place{l.callgraph, 0} })
	// A prototype table left with only functions that were left out
	// is dropped.
	used := false
	l.each(kPrototype, func(o, i int, s *Section) {
		for j := 0; j+8 <= len(s.Data); j += 8 {
			used = used || !l.dead[o][int(binary.LittleEndian.Uint32(s.Data[j:]))]
		}
	})
	l.each(kPrototype, func(o, i int, s *Section) {
		if !used {
			l.kinds[o][i] = kDrop
			return
		}
		if l.proto < 0 {
			l.proto = l.add(&Section{Name: s.Name, Type: s.Type, Flags: s.Flags, Align: s.Align, Entsize: s.Entsize, Link: uint32(l.symtab), Data: []byte{}})
		}
		l.place[o][i] = place{l.proto, 0}
	})
	l.const2s = make([]int, len(fns))
	l.relaConst2s = make([]int, len(fns))
	for n, fn := range fns {
		l.relaTexts[n] = none
		if j := related(fn.o, kRelaText, fn.text); j >= 0 {
			l.relaTexts[n] = copySec(fn.o, j, elf.SHT_RELA)
		}
		l.relaConst2s[n] = none
		if c := related(fn.o, kConst2, fn.text); c >= 0 {
			if j := related(fn.o, kRelaConst2, c); j >= 0 {
				l.relaConst2s[n] = copySec(fn.o, j, elf.SHT_RELA)
			}
		}
	}
	l.each(kRelaFrame, func(o, i int, s *Section) {
		if l.relaFrame < 0 {
			l.relaFrame = l.add(&Section{Name: s.Name, Type: elf.SHT_RELA, Flags: s.Flags, Align: 8, Entsize: relaSize, Link: uint32(l.symtab), Info: uint32(l.debugFrame), Relocs: []Reloc{}})
		}
		l.place[o][i] = place{l.relaFrame, 0}
	})
	l.const3 = merge(kConst3, Section{Name: ".nv.constant3", Type: elf.SHT_PROGBITS})
	for n, fn := range fns {
		l.const2s[n] = none
		if j := related(fn.o, kConst2, fn.text); j >= 0 {
			l.const2s[n] = copySec(fn.o, j, elf.SHT_PROGBITS)
		}
	}
	for n, fn := range fns {
		l.texts[n] = copySec(fn.o, fn.text, elf.SHT_PROGBITS)
	}
	l.ginit = merge(kGlobalInit, Section{Name: ".nv.global.init", Type: elf.SHT_PROGBITS})
	l.global = merge(kGlobal, Section{Name: ".nv.global", Type: elf.SHT_NOBITS})
	l.shareds = make([]int, len(fns))
	l.windowOf = make([]*window, len(fns))
	for n, fn := range fns {
		l.shareds[n] = none
		f := l.objs[fn.o]
		w, ok := l.windows[fnRef{fn.o, int(f.Sections[fn.text].Info & codeInfoSym)}]
		if !ok {
			continue
		}
		s := &Section{Name: sharedName(f.Sections[fn.text].Name), Type: elf.SHT_NOBITS,
			Flags: elf.SHF_ALLOC | elf.SHF_WRITE | elf.SHF_INFO_LINK, Align: w.align, Size: w.size, Info: uint32(l.texts[n])}
		if w.sec >= 0 {
			s.Name, s.Flags = f.Sections[w.sec].Name, f.Sections[w.sec].Flags
		}
		l.shareds[n] = l.add(s)
		l.windowOf[n] = w
		if w.sec >= 0 {
			l.place[fn.o][w.sec] = place{l.shareds[n], 0}
		}
	}
	if l.hasDynShared {
		// nvJitLink writes .nv_debug.shared with the reserve's size.
		l.debugShared = l.add(&Section{Name: ".nv_debug.shared", Type: elf.SHT_NOBITS, Flags: elf.SHF_ALLOC | elf.SHF_WRITE, Align: 16, Size: l.reserve})
	}
	for n, fn := range fns {
		l.const0s[n] = none
		if j := related(fn.o, kConst0, fn.text); j >= 0 {
			l.const0s[n] = copySec(fn.o, j, elf.SHT_PROGBITS)
		}
	}
	l.out.shrank = len(l.out.Sections)
	l.out.phrank = l.out.shrank + 1
}

// symbols builds the output symbol table and maps every input symbol
// to it.
func (l *linker) symbols() error {
	out := l.out
	out.Symbols = []Symbol{{}}
	l.syms = make([][]int, len(l.objs))

	// Section symbols, in the order of their sections.
	secSym := map[int]int{}
	needs := map[int]bool{}
	for o, f := range l.objs {
		for _, s := range f.Symbols {
			if s.Type() == elf.STT_SECTION && int(s.Shndx) < len(f.Sections) && l.kinds[o][s.Shndx] != kDebugShared {
				if p, ok := l.place[o][int(s.Shndx)]; ok {
					needs[p.sec] = true
				}
			}
		}
	}
	// A kernel's shared section holding variables from outside the
	// kernel has a section symbol, whether or not its input had one.
	for n, i := range l.shareds {
		if i >= 0 && l.windowOf[n].debug {
			needs[i] = true
		}
	}
	for i, s := range out.Sections {
		if needs[i] {
			secSym[i] = len(out.Symbols)
			out.Symbols = append(out.Symbols, Symbol{Name: s.Name, Info: elf.ST_INFO(elf.STB_LOCAL, elf.STT_SECTION), Shndx: elf.SectionIndex(i)})
		}
	}

	// moved returns sym as it appears in the output, with its section
	// and value moved to where its section was placed.
	moved := func(o int, sym Symbol) (Symbol, bool) {
		if sym.Shndx == elf.SHN_UNDEF || sym.Shndx >= elf.SHN_LORESERVE {
			return sym, true
		}
		p, ok := l.place[o][int(sym.Shndx)]
		if !ok {
			return sym, false
		}
		sym.Shndx = elf.SectionIndex(p.sec)
		sym.Value += p.off
		if sym.Type() == elf.STT_LOPROC {
			// Variables are typed as objects once linked.
			sym.Info = elf.ST_INFO(sym.Bind(), elf.STT_OBJECT)
			sym.Other = 0
		}
		return sym, true
	}

	// Local symbols, then the global definitions.
	defs := map[string]int{}
	for _, local := range []bool{true, false} {
		for o, f := range l.objs {
			if l.syms[o] == nil {
				l.syms[o] = make([]int, len(f.Symbols))
				for i := range l.syms[o] {
					l.syms[o][i] = -1
				}
				l.syms[o][0] = 0
			}
			for i, s := range f.Symbols[1:] {
				i++
				if (s.Bind() == elf.STB_LOCAL) != local || s.Shndx == elf.SHN_UNDEF || l.isSharedVar(o, i) || l.isConst2Var(o, i) {
					// Shared variables and the tables of constant
					// bank 2 are not written; the code refers to
					// them by offset.
					continue
				}
				if s.Type() == elf.STT_SECTION {
					if p, ok := l.place[o][int(s.Shndx)]; ok {
						l.syms[o][i] = secSym[p.sec]
					}
					continue
				}
				m, ok := moved(o, s)
				if !ok {
					if int(s.Shndx) < len(f.Sections) && l.kinds[o][s.Shndx] == kDrop {
						continue
					}
					return l.unsupported(o, "symbol %s in section %s", s.Name, f.Sections[s.Shndx].Name)
				}
				if !local {
					if s.Bind() != elf.STB_GLOBAL && (s.Bind() != elf.STB_WEAK || s.Type() != elf.STT_FUNC) {
						return l.unsupported(o, "%v definition of %s", s.Bind(), s.Name)
					}
					if _, dup := defs[s.Name]; dup {
						return fmt.Errorf("cubin: link: object %d: %s defined more than once", o, s.Name)
					}
					defs[s.Name] = len(out.Symbols)
				}
				l.syms[o][i] = len(out.Symbols)
				out.Symbols = append(out.Symbols, m)
			}
		}
	}

	// Undefined references resolve to the definitions. The weak
	// .nv.reservedSmem symbols, which the driver defines, are kept as
	// undefined globals; the other weak undefined symbols nvcc emits
	// are dropped, and refused if anything refers to them.
	for o, f := range l.objs {
		for i, s := range f.Symbols[1:] {
			i++
			if l.lost[fnRef{o, i}] {
				if j, ok := defs[s.Name]; ok {
					l.syms[o][i] = j
				}
				continue
			}
			if s.Shndx != elf.SHN_UNDEF {
				continue
			}
			if j, ok := defs[s.Name]; ok {
				l.syms[o][i] = j
				continue
			}
			switch {
			case l.isSharedVar(o, i):
			case s.Bind() == elf.STB_WEAK && strings.HasPrefix(s.Name, ".nv.reservedSmem."):
				defs[s.Name] = len(out.Symbols)
				l.syms[o][i] = len(out.Symbols)
				s.Info = elf.ST_INFO(elf.STB_GLOBAL, elf.STT_LOPROC)
				out.Symbols = append(out.Symbols, s)
			case s.Bind() == elf.STB_WEAK:
				// Left at -1; a reference to it is refused.
			default:
				return fmt.Errorf("cubin: link: object %d: undefined reference to %s", o, s.Name)
			}
		}
	}

	// nvcc and nvJitLink set the symbol table's sh_info to the number
	// of symbols.
	out.Sections[l.symtab].Info = uint32(len(out.Symbols))
	return nil
}

// sym maps symbol i of object o to the output.
func (l *linker) sym(o int, i uint32) (int, error) {
	if int(i) >= len(l.syms[o]) || l.syms[o][i] < 0 {
		name := "?"
		if int(i) < len(l.objs[o].Symbols) {
			name = l.objs[o].Symbols[i].Name
		}
		return 0, l.unsupported(o, "reference to symbol %s", name)
	}
	return l.syms[o][i], nil
}

// bias returns the offset at which the section of input symbol i was
// placed, for a section symbol, and 0 otherwise.
func (l *linker) bias(o int, i uint32) uint64 {
	s := l.objs[o].Symbols[i]
	if s.Type() != elf.STT_SECTION {
		return 0
	}
	return l.place[o][int(s.Shndx)].off
}

// contents fills the per-function sections and applies or carries over
// the relocations.
func (l *linker) contents() error {
	out := l.out
	for o, f := range l.objs {
		for i, s := range f.Sections {
			p, ok := l.place[o][i]
			if !ok {
				continue
			}
			t := out.Sections[p.sec]
			switch l.kinds[o][i] {
			case kText:
				fsym, err := l.sym(o, s.Info&codeInfoSym)
				if err != nil {
					return err
				}
				t.Info = s.Info&^codeInfoSym | uint32(fsym)
				t.Link = uint32(l.symtab)
				t.Data = bytes.Clone(s.Data)
			case kShared:
				t.Info = uint32(l.place[o][int(s.Info)].sec)
			case kInfo, kConst0, kRelaText, kConst2, kRelaConst2:
				q, ok := l.place[o][int(s.Info)]
				if !ok {
					return l.unsupported(o, "section %s for missing section %d", s.Name, s.Info)
				}
				t.Info = uint32(q.sec)
				if k := l.kinds[o][i]; k == kConst0 || k == kConst2 {
					t.Data = bytes.Clone(s.Data)
				} else {
					t.Link = uint32(l.symtab)
				}
			case kNote:
				if s.Name == ".note.nv.tkinfo" {
					continue
				}
				if !bytes.Equal(s.Data, t.Data) {
					return l.unsupported(o, "%s differing from object 0's", s.Name)
				}
				if s.Link != 0 {
					q, ok := l.place[o][int(s.Link)]
					if !ok {
						return l.unsupported(o, "%s link", s.Name)
					}
					t.Link = uint32(q.sec)
				}
			case kCompat:
				if !bytes.Equal(s.Data, t.Data) {
					return l.unsupported(o, ".nv.compat differing from object 0's")
				}
			}
		}
	}
	// Relocations need the code in place.
	for o, f := range l.objs {
		for i, s := range f.Sections {
			switch l.kinds[o][i] {
			case kRelaText:
				if err := l.relocText(o, s); err != nil {
					return err
				}
			case kRelaFrame:
				if err := l.relocFrame(o, s); err != nil {
					return err
				}
			case kCallgraph:
				if err := l.readCallgraph(o, s); err != nil {
					return err
				}
			case kPrototype:
				if err := l.prototype(o, s); err != nil {
					return err
				}
			}
		}
	}
	l.writeCallgraph()
	// nvJitLink writes no relocation section that ends up empty, unless
	// it held a shared memory relocation.
	var drop []int
	for _, i := range append(slices.Clone(l.relaTexts), l.relaFrame) {
		if i >= 0 && len(out.Sections[i].Relocs) == 0 && !l.keepRela[i] {
			drop = append(drop, i)
		}
	}
	return l.removeSections(drop)
}

func (l *linker) relocText(o int, rs *Section) error {
	f, out := l.objs[o], l.out
	ts := out.Sections[l.place[o][int(rs.Info)].sec]
	dst := out.Sections[l.place[o][slices.Index(f.Sections, rs)].sec]
	fn := fnRef{o, int(f.Sections[rs.Info].Info & codeInfoSym)}
	for _, r := range rs.Relocs {
		if r.Type == relShared {
			l.keepRela[l.place[o][slices.Index(f.Sections, rs)].sec] = true
			v, err := l.sharedValue(fn, r)
			if err != nil {
				return err
			}
			if err := patchField(ts.Data, r.Offset, r.Type, v); err != nil {
				return l.unsupported(o, "relocation %#x at %s+%#x: %v", r.Type, ts.Name, r.Offset, err)
			}
			continue
		}
		if int(r.Sym) < len(f.Symbols) && l.const2Sym(o, int(r.Sym)) {
			if err := l.relocConst2(o, rs, ts, r); err != nil {
				return err
			}
			continue
		}
		t, err := l.sym(o, r.Sym)
		if err != nil {
			return err
		}
		a := r.Addend + int64(l.bias(o, r.Sym))
		switch r.Type {
		case relAbs32Lo, relAbs32Hi, relCallAbs:
			dst.Relocs = append(dst.Relocs, Reloc{Offset: r.Offset, Sym: uint32(t), Type: r.Type, Addend: a})
		case relImm32, relConstLDC, relConstULDC:
			sym := out.Symbols[t]
			if int(sym.Shndx) != l.const3 || l.const3 < 0 {
				return l.unsupported(o, "relocation %#x against %s outside .nv.constant3", r.Type, sym.Name)
			}
			v := int64(sym.Value) + a
			if err := patchField(ts.Data, r.Offset, r.Type, v); err != nil {
				return l.unsupported(o, "relocation %#x at %s+%#x: %v", r.Type, ts.Name, r.Offset, err)
			}
		default:
			return l.unsupported(o, "relocation type %#x in %s", r.Type, rs.Name)
		}
	}
	return nil
}

// const2Sym reports whether symbol i of object o is in a constant
// bank 2 section, as its section symbol or a table in it.
func (l *linker) const2Sym(o, i int) bool {
	s := l.objs[o].Symbols[i]
	return s.Shndx != elf.SHN_UNDEF && int(s.Shndx) < len(l.kinds[o]) && l.kinds[o][s.Shndx] == kConst2
}

// isConst2Var reports whether symbol i of object o is a table in a
// constant bank 2 section.
func (l *linker) isConst2Var(o, i int) bool {
	return l.const2Sym(o, i) && l.objs[o].Symbols[i].Type() != elf.STT_SECTION
}

// relocConst2 applies relocation r, against the constant bank 2 of the
// function whose code is ts, to that code. The bank stays the
// function's own, so the offset is the symbol's.
func (l *linker) relocConst2(o int, rs, ts *Section, r Reloc) error {
	f := l.objs[o]
	s := f.Symbols[r.Sym]
	if f.Sections[s.Shndx].Info != rs.Info {
		return l.unsupported(o, "relocation in %s against %s of another function", rs.Name, f.Sections[s.Shndx].Name)
	}
	if r.Type != relConstLDC {
		return l.unsupported(o, "relocation type %#x against %s", r.Type, s.Name)
	}
	// nvcc biases the offset by -0x8000, which the field holds as
	// 16 bits, two's complement, as in nvJitLink's output.
	v := int64(s.Value) + r.Addend
	if v < -1<<15 || v >= 1<<15 {
		return l.unsupported(o, "relocation at %s+%#x: offset %#x", ts.Name, r.Offset, v)
	}
	if err := patchField(ts.Data, r.Offset, r.Type, v&(1<<16-1)); err != nil {
		return l.unsupported(o, "relocation %#x at %s+%#x: %v", r.Type, ts.Name, r.Offset, err)
	}
	return nil
}

// patchField writes v into the field relocation type typ refers to in
// the instruction at off. The field must be zero.
func patchField(code []byte, off uint64, typ uint32, v int64) error {
	var shift, width uint
	switch typ {
	case relImm32, relShared:
		shift, width = 32, 32
	case relConstLDC:
		shift, width = 38, 16
	case relConstULDC:
		shift, width = 37, 16
	}
	if off%16 != 0 || off+8 > uint64(len(code)) {
		return fmt.Errorf("offset outside the code")
	}
	if v < 0 || uint64(v) >= 1<<width {
		return fmt.Errorf("value %#x does not fit in %d bits", v, width)
	}
	w := binary.LittleEndian.Uint64(code[off:])
	mask := uint64(1<<width-1) << shift
	if w&mask != 0 {
		return fmt.Errorf("field already holds %#x", (w&mask)>>shift)
	}
	binary.LittleEndian.PutUint64(code[off:], w|uint64(v)<<shift)
	return nil
}

func (l *linker) relocFrame(o int, rs *Section) error {
	f, out := l.objs[o], l.out
	frame := out.Sections[l.debugFrame]
	base := l.place[o][int(rs.Info)].off
	dst := out.Sections[l.relaFrame]
	fr := l.frames[o]
	for _, r := range rs.Relocs {
		in := f.Symbols[r.Sym]
		at, ok := fr.move(r.Offset)
		if !ok {
			continue // in a record of a function left out
		}
		off := at + base
		if off+8 > uint64(len(frame.Data)) {
			return l.unsupported(o, ".debug_frame relocation past the section")
		}
		switch {
		case r.Type == relAbs64 && in.Type() == elf.STT_SECTION && l.kinds[o][in.Shndx] == kDebugFrame:
			// An offset within .debug_frame, such as an FDE's CIE
			// pointer, is resolved.
			// An FDE's CIE pointer. nvcc's addends do not always
			// hold the CIE's offset; nvJitLink points each FDE at
			// the CIE before it, and so does Link.
			cie, ok := fr.cieFor(at)
			if !ok {
				return l.unsupported(o, ".debug_frame relocation at %#x outside a CIE pointer", r.Offset)
			}
			binary.LittleEndian.PutUint64(frame.Data[off:], cie+l.bias(o, r.Sym))
		case r.Type == relAbs64 && in.Type() == elf.STT_FUNC:
			t, err := l.sym(o, r.Sym)
			if err != nil {
				return err
			}
			dst.Relocs = append(dst.Relocs, Reloc{Offset: off, Sym: uint32(t), Type: r.Type, Addend: r.Addend})
		case r.Type == relFuncSize && in.Type() == elf.STT_FUNC:
			t, err := l.sym(o, r.Sym)
			if err != nil {
				return err
			}
			binary.LittleEndian.PutUint64(frame.Data[off:], out.Symbols[t].Size+uint64(r.Addend))
		default:
			return l.unsupported(o, ".debug_frame relocation type %#x against %s", r.Type, in.Name)
		}
	}
	return nil
}

func (l *linker) readCallgraph(o int, s *Section) error {
	le := binary.LittleEndian
	d := s.Data
	if len(d)%8 != 0 || len(d) < 8 || le.Uint32(d) != 0 || le.Uint32(d[4:]) != callgraphHead {
		return l.unsupported(o, ".nv.callgraph layout")
	}
	markers := false
	for i := 8; i < len(d); i += 8 {
		a, b := le.Uint32(d[i:]), le.Uint32(d[i+4:])
		if b >= 0xffff0000 {
			// The marker entries are observed to be empty.
			if a != 0 {
				return l.unsupported(o, ".nv.callgraph entry %#x for marker %#x", a, b)
			}
			markers = true
			continue
		}
		if markers {
			return l.unsupported(o, ".nv.callgraph edge after markers")
		}
		if l.dead[o][int(a)] {
			continue
		}
		x, err := l.sym(o, a)
		if err != nil {
			return err
		}
		y, err := l.sym(o, b)
		if err != nil {
			return err
		}
		if !slices.Contains(l.edges, [2]int{x, y}) {
			l.edges = append(l.edges, [2]int{x, y})
		}
	}
	return nil
}

func (l *linker) writeCallgraph() {
	le := binary.LittleEndian
	d := le.AppendUint32(nil, 0)
	d = le.AppendUint32(d, callgraphHead)
	for _, e := range l.edges {
		d = le.AppendUint32(d, uint32(e[0]))
		d = le.AppendUint32(d, uint32(e[1]))
	}
	for _, m := range []uint32{0xfffffffe, 0xfffffffd, 0xfffffffc} {
		d = le.AppendUint32(d, 0)
		d = le.AppendUint32(d, m)
	}
	l.out.Sections[l.callgraph].Data = d
}

// prototype merges the (function, prototype) pairs of .nv.prototype.
func (l *linker) prototype(o int, s *Section) error {
	le := binary.LittleEndian
	dst := l.out.Sections[l.proto]
	if len(s.Data)%8 != 0 {
		return l.unsupported(o, ".nv.prototype layout")
	}
	for i := 0; i < len(s.Data); i += 8 {
		if l.dead[o][int(le.Uint32(s.Data[i:]))] {
			continue
		}
		t, err := l.sym(o, le.Uint32(s.Data[i:]))
		if err != nil {
			return err
		}
		id := le.Uint32(s.Data[i+4:])
		dup := false
		for j := 0; j < len(dst.Data); j += 8 {
			if int(le.Uint32(dst.Data[j:])) == t {
				if le.Uint32(dst.Data[j+4:]) != id {
					return l.unsupported(o, "prototype %d for %s, also %d", id, l.out.Symbols[t].Name, le.Uint32(dst.Data[j+4:]))
				}
				dup = true
			}
		}
		if !dup {
			dst.Data = le.AppendUint32(dst.Data, uint32(t))
			dst.Data = le.AppendUint32(dst.Data, id)
		}
	}
	return nil
}

// info builds the module .nv.info and the per-function attributes.
func (l *linker) info() error {
	le := binary.LittleEndian
	out := l.out
	frame := map[int]uint32{}
	regs := map[int]uint32{}
	var other []elfinspect.NVInfoRecord
	for o, f := range l.objs {
		for i, s := range f.Sections {
			if l.kinds[o][i] != kModInfo {
				continue
			}
			for _, r := range s.Attrs {
				if moduleSymAttrs[r.Attr] {
					if r.Format != elfinspect.FormatSVal || len(r.Value) != 8 {
						return l.unsupported(o, ".nv.info attribute %#x layout", r.Attr)
					}
					if l.dead[o][int(le.Uint32(r.Value))] {
						continue
					}
					t, err := l.sym(o, le.Uint32(r.Value))
					if err != nil {
						return err
					}
					v := le.Uint32(r.Value[4:])
					switch r.Attr {
					case AttrFrameSize:
						frame[t] = v
					case AttrRegCount:
						regs[t] = v
					case AttrMaxStackSize:
						if v != 0 {
							return l.unsupported(o, "nonzero max stack size %d for %s", v, out.Symbols[t].Name)
						}
					default:
						return l.unsupported(o, ".nv.info attribute %#x", r.Attr)
					}
					continue
				}
				if r.Attr != 0x5f {
					return l.unsupported(o, ".nv.info attribute %#x", r.Attr)
				}
				if i := slices.IndexFunc(other, func(x elfinspect.NVInfoRecord) bool { return x.Attr == r.Attr }); i >= 0 {
					if !bytes.Equal(other[i].Value, r.Value) || other[i].Format != r.Format {
						return l.unsupported(o, ".nv.info attribute %#x differing from another object's", r.Attr)
					}
					continue
				}
				other = append(other, elfinspect.NVInfoRecord{Format: r.Format, Attr: r.Attr, Value: bytes.Clone(r.Value)})
			}
		}
	}

	callees := map[int][]int{}
	for _, e := range l.edges {
		callees[e[0]] = append(callees[e[0]], e[1])
	}
	// stack returns the stack a call to fn needs, and the largest
	// register count of fn and the functions it calls.
	type need struct{ stack, regs uint32 }
	memo := map[int]need{}
	visiting := map[int]bool{}
	var walk func(fn int) (need, error)
	walk = func(fn int) (need, error) {
		if n, ok := memo[fn]; ok {
			return n, nil
		}
		if visiting[fn] {
			return need{}, &UnsupportedError{Object: -1, What: "recursive call through " + out.Symbols[fn].Name}
		}
		visiting[fn] = true
		var deepest need
		for _, c := range callees[fn] {
			n, err := walk(c)
			if err != nil {
				return need{}, err
			}
			deepest.stack = max(deepest.stack, n.stack)
			deepest.regs = max(deepest.regs, n.regs)
		}
		delete(visiting, fn)
		n := need{frame[fn] + deepest.stack, max(regs[fn], deepest.regs)}
		memo[fn] = n
		return n, nil
	}

	mod := out.Sections[l.modinfo]
	mod.Attrs = append(mod.Attrs, other...)
	sval := func(attr byte, sym int, v uint32) elfinspect.NVInfoRecord {
		b := le.AppendUint32(nil, uint32(sym))
		return elfinspect.NVInfoRecord{Format: elfinspect.FormatSVal, Attr: attr, Value: le.AppendUint32(b, v)}
	}
	for t, s := range out.Symbols {
		if s.Type() != elf.STT_FUNC || s.Shndx == elf.SHN_UNDEF {
			continue
		}
		_, hasFrame := frame[t]
		_, hasRegs := regs[t]
		if !hasFrame || !hasRegs {
			return &UnsupportedError{Object: -1, What: "function " + s.Name + " without a frame size or register count"}
		}
		n, err := walk(t)
		if err != nil {
			return err
		}
		r := regs[t]
		if s.Other&stoCUDAEntry != 0 {
			r = n.regs
		}
		mod.Attrs = append(mod.Attrs, sval(AttrFrameSize, t, frame[t]), sval(AttrRegCount, t, r))
		if s.Other&stoCUDAEntry != 0 {
			mod.Attrs = append(mod.Attrs, sval(AttrMinStackSize, t, n.stack))
		}
	}

	// Per-function attributes: symbol indices are renumbered, and the
	// list of external functions, which linking resolves, is dropped.
	for o, f := range l.objs {
		for i, s := range f.Sections {
			if l.kinds[o][i] != kInfo {
				continue
			}
			dst := out.Sections[l.place[o][i].sec]
			for _, r := range s.Attrs {
				switch {
				case r.Attr == AttrExterns:
					continue
				case r.Attr == AttrParamCBank:
					if r.Format != elfinspect.FormatSVal || len(r.Value) < 4 {
						return l.unsupported(o, "%s attribute %#x layout", s.Name, r.Attr)
					}
					t, err := l.sym(o, le.Uint32(r.Value))
					if err != nil {
						return err
					}
					v := bytes.Clone(r.Value)
					le.PutUint32(v, uint32(t))
					dst.Attrs = append(dst.Attrs, elfinspect.NVInfoRecord{Format: r.Format, Attr: r.Attr, Value: v})
				case codeFreeAttrs[r.Attr] || offsetListAttrs[r.Attr] || codeNoSymAttrs[r.Attr]:
					dst.Attrs = append(dst.Attrs, elfinspect.NVInfoRecord{Format: r.Format, Attr: r.Attr, Value: bytes.Clone(r.Value)})
				default:
					return l.unsupported(o, "%s attribute %#x", s.Name, r.Attr)
				}
			}
		}
	}
	return nil
}

// segments adds the program headers nvJitLink writes: the header table,
// constant bank 3, the code, the global data, and the parameter banks.
func (l *linker) segments() {
	out := l.out
	var code, data, params []*Section
	for _, i := range l.texts {
		code = append(code, out.Sections[i])
	}
	for _, i := range append(append([]int{l.ginit, l.global}, l.shareds...), l.debugShared) {
		if i >= 0 {
			data = append(data, out.Sections[i])
		}
	}
	for _, i := range l.const0s {
		if i >= 0 {
			params = append(params, out.Sections[i])
		}
	}
	add := func(typ elf.ProgType, flags elf.ProgFlag, phdrs bool, secs []*Section) {
		if !phdrs && len(secs) == 0 {
			return
		}
		p := &Prog{Type: typ, Flags: flags, Align: 8, phdrs: phdrs}
		for _, s := range secs {
			if hasFileBytes(s.Type) {
				p.files = append(p.files, s)
			} else {
				p.nobits = append(p.nobits, s)
			}
		}
		out.Progs = append(out.Progs, p)
	}
	add(elf.PT_PHDR, elf.PF_R, true, nil)
	add(elf.PT_LOAD, elf.PF_R, true, nil)
	var consts []*Section
	for _, i := range append([]int{l.const3}, l.const2s...) {
		if i >= 0 {
			consts = append(consts, out.Sections[i])
		}
	}
	if len(consts) > 0 {
		add(elf.PT_LOAD, elf.PF_R, false, consts)
	}
	add(elf.PT_LOAD, elf.PF_R|elf.PF_X, false, code)
	add(elf.PT_LOAD, elf.PF_R|elf.PF_W, false, data)
	add(elf.PT_LOAD, elf.PF_R, false, params)
}

// removeSections deletes the given output sections, which nothing but
// the linker's own bookkeeping refers to, and renumbers the rest.
func (l *linker) removeSections(drop []int) error {
	if len(drop) == 0 {
		return nil
	}
	slices.Sort(drop)
	out := l.out
	newIdx := make([]int, len(out.Sections))
	n := 0
	for i := range out.Sections {
		if _, found := slices.BinarySearch(drop, i); found {
			newIdx[i] = -1
			continue
		}
		newIdx[i] = n
		n++
	}
	for i, s := range out.Sections {
		if newIdx[i] < 0 {
			continue
		}
		if s.Link != 0 {
			s.Link = uint32(newIdx[s.Link])
		}
		switch {
		case s.Type == elf.SHT_RELA, s.Type == SHT_CUDA_INFO && s.Name != ".nv.info",
			strings.HasPrefix(s.Name, ".nv.constant0."), strings.HasPrefix(s.Name, ".nv.constant2."), strings.HasPrefix(s.Name, ".nv.shared."):
			if s.Info != 0 {
				s.Info = uint32(newIdx[s.Info])
			}
		}
	}
	for i := range out.Symbols {
		sh := out.Symbols[i].Shndx
		if sh != elf.SHN_UNDEF && sh < elf.SHN_LORESERVE {
			if newIdx[sh] < 0 {
				return fmt.Errorf("cubin: link: symbol %s in removed section", out.Symbols[i].Name)
			}
			out.Symbols[i].Shndx = elf.SectionIndex(newIdx[sh])
		}
	}
	remap := func(p *int) {
		if *p >= 0 {
			*p = newIdx[*p]
		}
	}
	for _, p := range []*int{&l.symtab, &l.debugFrame, &l.relaFrame, &l.const3, &l.global, &l.ginit, &l.callgraph, &l.proto, &l.modinfo, &l.debugShared} {
		remap(p)
	}
	for _, xs := range [][]int{l.texts, l.infos, l.const0s, l.relaTexts, l.shareds, l.const2s, l.relaConst2s} {
		for i := range xs {
			remap(&xs[i])
		}
	}
	kept := out.Sections[:0]
	for i, s := range out.Sections {
		if newIdx[i] >= 0 {
			kept = append(kept, s)
		}
	}
	out.Sections = kept
	for i, s := range out.Sections {
		s.rank = i
	}
	out.shrank = len(out.Sections)
	out.phrank = out.shrank + 1
	return nil
}

// prune leaves out the functions no kernel can reach, as nvJitLink
// does: their code, attributes, relocations and frame records. A
// function is reached by a call graph edge or a relocation in the code
// of a reached function.
func (l *linker) prune() error {
	// The definition of each global or weak function: a global one
	// over weak ones, and otherwise the first. The weak definitions
	// passed over are left out, and references to them go to the one
	// chosen, as nvJitLink does. Two global definitions are refused
	// later. A global definition after a weak one is refused:
	// nvJitLink rewrites the weak one's .debug_frame record in a way
	// not yet understood.
	l.funcs = map[string]fnRef{}
	l.lost = map[fnRef]bool{}
	for o, f := range l.objs {
		for i, s := range f.Symbols {
			if s.Type() != elf.STT_FUNC || s.Shndx == elf.SHN_UNDEF || int(s.Shndx) >= len(f.Sections) || s.Bind() == elf.STB_LOCAL {
				continue
			}
			fn := fnRef{o, i}
			d, ok := l.funcs[s.Name]
			switch {
			case !ok:
				l.funcs[s.Name] = fn
			case s.Bind() == elf.STB_WEAK:
				l.lost[fn] = true
			case l.objs[d.o].Symbols[d.sym].Bind() == elf.STB_WEAK:
				return l.unsupported(o, "global definition of %s after a weak one", s.Name)
			}
		}
	}
	var work []fnRef
	l.dead = make([]map[int]bool, len(l.objs))
	for o, f := range l.objs {
		l.dead[o] = map[int]bool{}
		for i, s := range f.Symbols {
			if s.Type() != elf.STT_FUNC || s.Shndx == elf.SHN_UNDEF || int(s.Shndx) >= len(f.Sections) {
				continue
			}
			if s.Other&stoCUDAEntry != 0 && !l.lost[fnRef{o, i}] {
				work = append(work, fnRef{o, i})
			} else {
				l.dead[o][i] = true
			}
		}
	}
	for len(work) > 0 {
		fn := work[len(work)-1]
		work = work[:len(work)-1]
		for _, c := range l.callees(fn) {
			if l.dead[c.o][c.sym] {
				delete(l.dead[c.o], c.sym)
				work = append(work, c)
			}
		}
	}
	// The sections of a function left out go with it. A section that
	// holds a reached function as well is kept.
	for o, f := range l.objs {
		live := map[int]bool{}
		for i, s := range f.Symbols {
			if s.Type() == elf.STT_FUNC && s.Shndx != elf.SHN_UNDEF && int(s.Shndx) < len(f.Sections) && !l.dead[o][i] {
				live[int(s.Shndx)] = true
			}
		}
		for i := range l.dead[o] {
			sec := int(f.Symbols[i].Shndx)
			if live[sec] && l.lost[fnRef{o, i}] {
				return l.unsupported(o, "weak definition of %s in the section of a function kept", f.Symbols[i].Name)
			}
			if live[sec] {
				delete(l.dead[o], i)
				continue
			}
			l.kinds[o][sec] = kDrop
			for j, s := range f.Sections {
				switch l.kinds[o][j] {
				case kInfo, kRelaText, kConst0, kShared, kConst2:
					if int(s.Info) == sec {
						l.kinds[o][j] = kDrop
					}
				}
			}
		}
		// A constant bank 2 is a kernel's: the bank of a function a
		// kernel calls would be merged into the kernel's, which Link
		// does not do.
		for j, s := range f.Sections {
			switch l.kinds[o][j] {
			case kConst2:
				t := f.Sections[s.Info]
				sym := int(t.Info & codeInfoSym)
				if l.kinds[o][s.Info] != kText || sym >= len(f.Symbols) || f.Symbols[sym].Other&stoCUDAEntry == 0 {
					return l.unsupported(o, "%s of a function that is not a kernel", s.Name)
				}
			case kRelaConst2:
				if l.kinds[o][s.Info] == kDrop {
					l.kinds[o][j] = kDrop
				} else if l.kinds[o][s.Info] != kConst2 {
					return l.unsupported(o, "%s for section %s", s.Name, f.Sections[s.Info].Name)
				}
			}
		}
		fr, err := l.frame(o)
		if err != nil {
			return err
		}
		l.frames = append(l.frames, fr)
	}
	return nil
}

// A frame is an object's .debug_frame with the records of the functions
// left out removed.
type frame struct {
	data  []byte
	spans [][3]uint64 // start, end and new start of each kept record
	cies  []uint64    // new starts of the CIE records
}

// cieFor returns the offset of the CIE before the FDE whose CIE pointer
// is at off in the filtered section.
func (fr frame) cieFor(off uint64) (uint64, bool) {
	cie, ok := uint64(0), false
	for _, c := range fr.cies {
		if c < off {
			cie, ok = c, true
		}
	}
	for _, s := range fr.spans {
		start := s[2]
		if start <= off && off < start+s[1]-s[0] {
			return cie, ok && off == start+12 && !slices.Contains(fr.cies, start)
		}
	}
	return 0, false
}

// move returns where the byte at off of the original section is in the
// filtered one.
func (fr frame) move(off uint64) (uint64, bool) {
	for _, s := range fr.spans {
		if s[0] <= off && off < s[1] {
			return off - s[0] + s[2], true
		}
	}
	return 0, false
}

func (l *linker) frame(o int) (frame, error) {
	f := l.objs[o]
	var data []byte
	var relocs []Reloc
	for i, s := range f.Sections {
		switch l.kinds[o][i] {
		case kDebugFrame:
			data = s.Data
		case kRelaFrame:
			relocs = s.Relocs
		}
	}
	le := binary.LittleEndian
	type record struct {
		off, end  uint64
		cie, keep bool
	}
	var recs []record
	for off := uint64(0); off < uint64(len(data)); {
		var end uint64
		switch {
		case off+4 > uint64(len(data)):
			return frame{}, l.unsupported(o, ".debug_frame layout")
		case le.Uint32(data[off:]) == 0xffffffff && off+12 <= uint64(len(data)):
			end = off + 12 + le.Uint64(data[off+4:])
		default:
			end = off + 4 + uint64(le.Uint32(data[off:]))
		}
		if end > uint64(len(data)) || end <= off {
			return frame{}, l.unsupported(o, ".debug_frame layout")
		}
		r := record{off: off, end: end, keep: true}
		r.cie = le.Uint32(data[off:]) == 0xffffffff && end >= off+20 && le.Uint64(data[off+12:]) == ^uint64(0)
		for _, x := range relocs {
			if off <= x.Offset && x.Offset < end && l.dead[o][int(x.Sym)] {
				r.keep = false
			}
		}
		recs = append(recs, r)
		off = end
	}
	// A CIE goes when every FDE after it, up to the next CIE, goes, as
	// nvJitLink does.
	for i := range recs {
		if !recs[i].cie {
			continue
		}
		used := false
		for j := i + 1; j < len(recs) && !recs[j].cie; j++ {
			used = used || recs[j].keep
		}
		recs[i].keep = used
	}
	var fr frame
	for _, r := range recs {
		if !r.keep {
			continue
		}
		if r.cie {
			fr.cies = append(fr.cies, uint64(len(fr.data)))
		}
		fr.spans = append(fr.spans, [3]uint64{r.off, r.end, uint64(len(fr.data))})
		fr.data = append(fr.data, data[r.off:r.end]...)
	}
	return fr, nil
}
