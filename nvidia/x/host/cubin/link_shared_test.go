package cubin

import (
	"debug/elf"
	"encoding/binary"
	"fmt"
	"strings"
	"testing"
)

// sharedWindows checks the shared memory layout of linked image f,
// built from objs, and returns the size of each kernel's shared section.
// It reads the offset of each shared variable from the code fields of
// the image, so it checks nvJitLink's output as well as Link's.
//
// For each kernel, the shared variables that the code it reaches uses
// must each be aligned as the variable's symbol value says, must not
// overlap, and must end at or before dynamic shared memory, which must
// be 16-byte aligned. The kernel's shared section must be as large as
// the variables' end, plus the reserve, and as aligned as the most
// aligned variable. A variable must have one offset wherever the code
// refers to it.
func checkShared(t *testing.T, linker string, f *File, objs []*File) map[string]uint64 {
	t.Helper()
	le := binary.LittleEndian
	type fn struct {
		vars    map[string]bool // shared variables used
		callees []string
	}
	type variable struct{ align, size uint64 }
	fns := map[string]*fn{}
	vars := map[string]variable{} // by key
	offs := map[string]uint64{}
	var reserve uint64
	for o, obj := range objs {
		// key names a shared variable across objects.
		key := func(i uint32) (string, bool) {
			s := obj.Symbols[i]
			switch {
			case s.Shndx == elf.SHN_UNDEF:
				return s.Name, s.Type() == elf.STT_LOPROC && s.Other&stoShared != 0
			case int(s.Shndx) >= len(obj.Sections) || !isSharedSection(obj.Sections[s.Shndx].Name):
				return "", false
			case s.Bind() == elf.STB_LOCAL:
				return fmt.Sprintf("%d:%s", o, s.Name), true
			}
			return s.Name, true
		}
		for i, s := range obj.Symbols {
			if s.Shndx == elf.SHN_UNDEF && s.Name == ".nv.reservedSmem.cap" {
				reserve = max(reserve, s.Value)
			}
			if k, ok := key(uint32(i)); ok && s.Shndx != elf.SHN_UNDEF {
				vars[k] = variable{s.Value, s.Size}
			}
		}
		for _, rs := range obj.Sections {
			if !strings.HasPrefix(rs.Name, ".rela.text.") {
				continue
			}
			text := strings.TrimPrefix(rs.Name, ".rela")
			code := f.Section(text)
			if code == nil {
				continue // left out by the linker
			}
			name := obj.Symbols[obj.Sections[rs.Info].Info&codeInfoSym].Name
			u := fns[name]
			if u == nil {
				u = &fn{vars: map[string]bool{}}
				fns[name] = u
			}
			for _, r := range rs.Relocs {
				if r.Type != relShared {
					if s := obj.Symbols[r.Sym]; s.Type() == elf.STT_FUNC || s.Shndx == elf.SHN_UNDEF {
						u.callees = append(u.callees, s.Name)
					}
					continue
				}
				k, ok := key(r.Sym)
				if !ok {
					t.Errorf("%s: %s+%#x: relocation %#x against %s, not a shared variable", linker, text, r.Offset, r.Type, obj.Symbols[r.Sym].Name)
					continue
				}
				if _, ok := vars[k]; !ok {
					k = "dynamic@" + name // undefined everywhere
				}
				u.vars[k] = true
				v := le.Uint64(code.Data[r.Offset:])>>32 - uint64(r.Addend)
				if old, ok := offs[k]; ok && old != v {
					t.Errorf("%s: shared variable %s at %#x and %#x", linker, k, old, v)
				}
				offs[k] = v
			}
		}
		if cg := obj.Section(".nv.callgraph"); cg != nil {
			for j := 8; j+8 <= len(cg.Data); j += 8 {
				a, b := le.Uint32(cg.Data[j:]), le.Uint32(cg.Data[j+4:])
				if a == 0 || b >= 0xffff0000 || int(a) >= len(obj.Symbols) || int(b) >= len(obj.Symbols) {
					continue
				}
				if u := fns[obj.Symbols[a].Name]; u != nil {
					u.callees = append(u.callees, obj.Symbols[b].Name)
				}
			}
		}
	}

	sizes := map[string]uint64{}
	for _, k := range f.Symbols {
		if k.Type() != elf.STT_FUNC || k.Other&stoCUDAEntry == 0 || k.Shndx == elf.SHN_UNDEF {
			continue
		}
		used := map[string]bool{}
		seen := map[string]bool{k.Name: true}
		work := []string{k.Name}
		for len(work) > 0 {
			u := fns[work[len(work)-1]]
			work = work[:len(work)-1]
			if u == nil {
				continue
			}
			for v := range u.vars {
				used[v] = true
			}
			for _, c := range u.callees {
				if !seen[c] {
					seen[c] = true
					work = append(work, c)
				}
			}
		}
		sec := f.Section(sharedName(f.Sections[k.Shndx].Name))
		if len(used) == 0 {
			if sec != nil {
				sizes[k.Name] = sec.Size
			}
			continue
		}
		if sec == nil {
			t.Errorf("%s: kernel %s uses shared memory but has no shared section", linker, k.Name)
			continue
		}
		sizes[k.Name] = sec.Size
		type span struct {
			name   string
			lo, hi uint64
		}
		var spans []span
		end, align := uint64(0), uint64(1)
		dyn := []uint64(nil)
		for v := range used {
			if strings.HasPrefix(v, "dynamic@") {
				dyn = append(dyn, offs[v])
				continue
			}
			x, off := vars[v], offs[v]
			if x.align == 0 || off%x.align != 0 {
				t.Errorf("%s: %s: shared variable %s at %#x, not %d-byte aligned", linker, k.Name, v, off, x.align)
			}
			for _, s := range spans {
				if off < s.hi && s.lo < off+x.size {
					t.Errorf("%s: %s: shared variables %s and %s overlap", linker, k.Name, v, s.name)
				}
			}
			spans = append(spans, span{v, off, off + x.size})
			end, align = max(end, off+x.size), max(align, x.align)
		}
		for _, d := range dyn {
			if d%16 != 0 || d < end {
				t.Errorf("%s: %s: dynamic shared memory at %#x, variables end at %#x", linker, k.Name, d, end)
			}
		}
		if len(dyn) > 0 {
			end, align = alignUp(end, 16), max(align, 16)
		}
		if sec.Size != end+reserve {
			t.Errorf("%s: %s: %s has %d bytes, want %d of variables and %d reserved", linker, k.Name, sec.Name, sec.Size, end, reserve)
		}
		if sec.Align < align {
			t.Errorf("%s: %s: %s aligned to %d, its variables to %d", linker, k.Name, sec.Name, sec.Align, align)
		}
	}
	return sizes
}

// TestLinkShared links testdata/link/s0.cu and s1.cu: kernels with
// shared variables of mixed alignment, a function of the other object
// using its file-scope shared variables, and dynamic shared memory.
func TestLinkShared(t *testing.T) {
	objs := linkFixture(t, "s0.cubin.hex", "s1.cubin.hex")
	want := linkFixture(t, "s.nvjitlink.cubin.hex")[0]
	if v := checkLinked(t, objs, want); v != linkShared && v != linkMatches {
		t.Errorf("link %s", v)
	}
	theirs := checkShared(t, "nvJitLink", want, objs)
	got, err := Link(objs...)
	if err != nil {
		t.Fatal(err)
	}
	ours := checkShared(t, "Link", got, objs)
	for _, k := range []string{"sa", "sb", "sd"} {
		if ours[k] == 0 || ours[k] > theirs[k] {
			t.Errorf("%s: shared window %d bytes, nvJitLink's %d", k, ours[k], theirs[k])
		}
	}
}
