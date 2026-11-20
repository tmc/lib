package cubin

import (
	"cmp"
	"debug/elf"
	"encoding/binary"
	"maps"
	"slices"
	"strings"
)

// Shared memory is laid out by Link, not as nvJitLink lays it out:
// nvJitLink's order is not known, so the offsets and window sizes differ
// from its output, and the tests check Link's layout for validity
// instead.
//
// Each shared variable declared outside kernels (in .nv_debug.shared)
// gets one offset for every kernel, since the code of a function that
// uses it is shared by the kernels reaching the function. The offsets
// are assigned first fit, in symbol order, keeping apart the variables
// some kernel reaches both of. Each kernel's window holds the outside
// variables it reaches, then its own variables, most aligned first, then
// dynamic shared memory at 16-byte alignment. The kernel's .nv.shared
// section spans the window up to the dynamic part, plus the reserve the
// objects' .nv.reservedSmem.cap symbol names. Code refers to a shared
// variable through relocation 0x37, a 32-bit offset in the window.

const relShared = 0x37

// A window is the shared memory layout of one kernel.
type window struct {
	sec   int    // the kernel's input .nv.shared section, or -1
	size  uint64 // up to the dynamic part, plus the reserve
	align uint64
	dyn   uint64 // offset of dynamic shared memory
	debug bool   // holds variables declared outside the kernel
}

// fnRef names a function symbol of an input object.
type fnRef struct{ o, sym int }

// isSharedVar reports whether symbol i of object o is a shared
// variable: one defined in a shared section, or an undefined reference
// marked shared.
func (l *linker) isSharedVar(o, i int) bool {
	f := l.objs[o]
	s := f.Symbols[i]
	if s.Type() == elf.STT_SECTION {
		return false
	}
	if s.Shndx == elf.SHN_UNDEF {
		return s.Type() == elf.STT_LOPROC && s.Other&stoShared != 0
	}
	if int(s.Shndx) >= len(f.Sections) {
		return false
	}
	k := l.kinds[o][s.Shndx]
	return k == kShared || k == kDebugShared
}

// callees returns the functions fn's code calls or refers to, resolving
// undefined references by name.
func (l *linker) callees(fn fnRef) []fnRef {
	f := l.objs[fn.o]
	text := int(f.Symbols[fn.sym].Shndx)
	var out []fnRef
	add := func(i uint32) {
		if int(i) >= len(f.Symbols) {
			return
		}
		s := f.Symbols[i]
		switch {
		case s.Shndx == elf.SHN_UNDEF:
			if d, ok := l.funcs[s.Name]; ok {
				out = append(out, d)
			}
		case s.Type() == elf.STT_FUNC && s.Bind() != elf.STB_LOCAL:
			// A weak definition passed over goes to the one chosen.
			out = append(out, l.funcs[s.Name])
		case s.Type() == elf.STT_FUNC:
			out = append(out, fnRef{fn.o, int(i)})
		}
	}
	le := binary.LittleEndian
	for i, s := range f.Sections {
		switch {
		case l.kinds[fn.o][i] == kRelaText && int(s.Info) == text:
			for _, r := range s.Relocs {
				add(r.Sym)
			}
		case l.kinds[fn.o][i] == kCallgraph:
			for j := 8; j+8 <= len(s.Data); j += 8 {
				if int(le.Uint32(s.Data[j:])) == fn.sym && le.Uint32(s.Data[j+4:]) < 0xffff0000 {
					add(le.Uint32(s.Data[j+4:]))
				}
			}
		}
	}
	return out
}

// sharedVarRefs calls fn for each shared memory relocation in the code
// of function ref, with the symbol it refers to, resolved by name to a
// definition in another object when undefined.
func (l *linker) sharedVarRefs(ref fnRef, fn func(target fnRef, r Reloc)) {
	f := l.objs[ref.o]
	text := int(f.Symbols[ref.sym].Shndx)
	for i, s := range f.Sections {
		if l.kinds[ref.o][i] != kRelaText || int(s.Info) != text {
			continue
		}
		for _, r := range s.Relocs {
			if r.Type != relShared || int(r.Sym) >= len(f.Symbols) {
				continue
			}
			fn(l.sharedVar(ref.o, int(r.Sym)), r)
		}
	}
}

// sharedVar returns the definition symbol i of object o names: a
// global or weak shared variable is resolved by name, so that every
// object refers to one definition.
func (l *linker) sharedVar(o, i int) fnRef {
	s := l.objs[o].Symbols[i]
	if s.Bind() != elf.STB_LOCAL {
		if d, ok := l.sharedDefs[s.Name]; ok {
			return d
		}
	}
	return fnRef{o, i}
}

// shared lays out the shared memory of every kernel.
func (l *linker) shared() error {
	l.sharedOff = map[fnRef]map[fnRef]uint64{}
	l.windows = map[fnRef]*window{}
	l.sharedDefs = map[string]fnRef{}
	l.keepRela = map[int]bool{}
	l.reachedBy = map[fnRef][]fnRef{}

	for o, f := range l.objs {
		for i, s := range f.Symbols {
			if s.Shndx == elf.SHN_UNDEF && s.Name == ".nv.reservedSmem.cap" {
				l.reserve = max(l.reserve, s.Value)
			}
			if s.Shndx == elf.SHN_UNDEF && s.Type() == elf.STT_LOPROC && s.Other&stoShared != 0 {
				continue
			}
			if l.isSharedVar(o, i) && s.Bind() != elf.STB_LOCAL {
				if _, ok := l.sharedDefs[s.Name]; !ok {
					l.sharedDefs[s.Name] = fnRef{o, i}
				}
			}
		}
	}

	// What each kernel reaches.
	type use struct {
		kernel  fnRef
		w       *window
		debug   []fnRef // outside variables, in symbol order
		usesDyn bool
	}
	var uses []*use
	for o, f := range l.objs {
		for k, ks := range f.Symbols {
			if ks.Type() != elf.STT_FUNC || ks.Other&stoCUDAEntry == 0 || ks.Shndx == elf.SHN_UNDEF || l.dead[o][k] {
				continue
			}
			u := &use{kernel: fnRef{o, k}, w: &window{sec: -1, align: 1}}
			text := int(ks.Shndx)
			for j, sec := range f.Sections {
				if l.kinds[o][j] == kShared && int(sec.Info) == text {
					u.w.sec = j
				}
			}
			debug := map[fnRef]bool{}
			seen := map[fnRef]bool{u.kernel: true}
			work := []fnRef{u.kernel}
			var bad error
			for len(work) > 0 {
				fn := work[len(work)-1]
				work = work[:len(work)-1]
				l.reachedBy[fn] = append(l.reachedBy[fn], u.kernel)
				l.sharedVarRefs(fn, func(t fnRef, r Reloc) {
					ts := l.objs[t.o].Symbols[t.sym]
					switch {
					case ts.Shndx == elf.SHN_UNDEF:
						if fn != u.kernel {
							bad = l.unsupported(fn.o, "dynamic shared memory %s used outside a kernel", ts.Name)
						}
						u.usesDyn = true
					case l.kinds[t.o][ts.Shndx] == kDebugShared:
						debug[t] = true
					case t.o != o || int(ts.Shndx) != u.w.sec:
						bad = l.unsupported(fn.o, "shared variable %s used outside its kernel", ts.Name)
					}
				})
				for _, c := range l.callees(fn) {
					if !seen[c] {
						seen[c] = true
						work = append(work, c)
					}
				}
			}
			if bad != nil {
				return bad
			}
			u.debug = slices.SortedFunc(maps.Keys(debug), compareRef)
			uses = append(uses, u)
		}
	}

	// One offset for each outside variable, first fit against the
	// variables placed already that share a kernel with it.
	near := map[fnRef]map[fnRef]bool{}
	for _, u := range uses {
		for _, v := range u.debug {
			if near[v] == nil {
				near[v] = map[fnRef]bool{}
			}
			for _, x := range u.debug {
				near[v][x] = true
			}
		}
	}
	debugOff := map[fnRef]uint64{}
	for _, v := range slices.SortedFunc(maps.Keys(near), compareRef) {
		s := l.objs[v.o].Symbols[v.sym]
		a, err := l.varAlign(v.o, s)
		if err != nil {
			return err
		}
		type span struct{ lo, hi uint64 }
		var taken []span
		for x := range near[v] {
			if off, ok := debugOff[x]; ok {
				taken = append(taken, span{off, off + l.objs[x.o].Symbols[x.sym].Size})
			}
		}
		slices.SortFunc(taken, func(p, q span) int { return cmp.Compare(p.lo, q.lo) })
		pos := uint64(0)
		for _, t := range taken {
			if pos+s.Size > t.lo && pos < t.hi {
				pos = alignUp(t.hi, a)
			}
		}
		debugOff[v] = pos
	}

	for _, u := range uses {
		o, f, w := u.kernel.o, l.objs[u.kernel.o], u.w
		if w.sec < 0 && len(u.debug) == 0 && !u.usesDyn {
			continue
		}
		off := map[fnRef]uint64{}
		pos := uint64(0)
		for _, v := range u.debug {
			s := l.objs[v.o].Symbols[v.sym]
			w.align = max(w.align, s.Value)
			off[v] = debugOff[v]
			pos = max(pos, debugOff[v]+s.Size)
		}
		if w.sec >= 0 {
			// Most aligned first, which leaves the least padding.
			var own []int
			for i, s := range f.Symbols {
				if int(s.Shndx) == w.sec && l.isSharedVar(o, i) {
					own = append(own, i)
				}
			}
			slices.SortStableFunc(own, func(i, j int) int { return cmp.Compare(f.Symbols[j].Value, f.Symbols[i].Value) })
			for _, i := range own {
				s := f.Symbols[i]
				a, err := l.varAlign(o, s)
				if err != nil {
					return err
				}
				// The window is aligned for its variables, whatever
				// the alignment of the input section.
				w.align = max(w.align, a)
				pos = alignUp(pos, a)
				off[fnRef{o, i}] = pos
				pos += s.Size
			}
		}
		if u.usesDyn {
			w.align = max(w.align, 16)
			pos = alignUp(pos, 16)
			w.dyn = pos
		}
		w.size = pos + l.reserve
		w.debug = len(u.debug) > 0
		l.windows[u.kernel] = w
		l.sharedOff[u.kernel] = off
	}
	for _, f := range l.objs {
		for _, s := range f.Symbols {
			if s.Shndx == elf.SHN_UNDEF && s.Type() == elf.STT_LOPROC && s.Other&stoShared != 0 {
				if _, ok := l.sharedDefs[s.Name]; !ok {
					l.hasDynShared = true
				}
			}
		}
	}
	return nil
}

func compareRef(a, b fnRef) int {
	return cmp.Or(cmp.Compare(a.o, b.o), cmp.Compare(a.sym, b.sym))
}

// varAlign returns the alignment of shared variable s, which nvcc
// records as its value.
func (l *linker) varAlign(o int, s Symbol) (uint64, error) {
	a := s.Value
	if a == 0 || a&(a-1) != 0 || a > maxAlign {
		return 0, l.unsupported(o, "shared variable %s with value %#x", s.Name, s.Value)
	}
	return a, nil
}

// sharedValue returns the window offset relocation r in the code of
// function fn refers to. The offset must be the same in the window of
// every kernel that reaches fn.
func (l *linker) sharedValue(fn fnRef, r Reloc) (int64, error) {
	f := l.objs[fn.o]
	sym := f.Symbols[r.Sym]
	var v fnRef
	dyn := false
	switch {
	case sym.Shndx != elf.SHN_UNDEF:
		v = l.sharedVar(fn.o, int(r.Sym))
	default:
		d, ok := l.sharedDefs[sym.Name]
		v, dyn = d, !ok
	}
	val := int64(-1)
	for _, k := range l.reachedBy[fn] {
		var off uint64
		if dyn {
			off = l.windows[k].dyn
		} else {
			o, ok := l.sharedOff[k][v]
			if !ok {
				return 0, l.unsupported(fn.o, "shared variable %s not laid out", sym.Name)
			}
			off = o
		}
		if val >= 0 && int64(off) != val {
			return 0, l.unsupported(fn.o, "shared variable %s at different offsets in the kernels reaching %s", sym.Name, f.Symbols[fn.sym].Name)
		}
		val = int64(off)
	}
	if val < 0 {
		return 0, l.unsupported(fn.o, "shared variable %s used by no kernel", sym.Name)
	}
	return val + r.Addend, nil
}

// sharedName returns the name of the shared section for the kernel
// whose code is section text.
func sharedName(text string) string {
	return ".nv.shared." + strings.TrimPrefix(text, ".text.")
}
