package cubin

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// linkFacts describes linked image f as a sorted list of facts that
// should not depend on the linker's choices of order and layout. objs
// are the inputs, whose constant-bank relocations locate the code bits
// that depend on the constant bank's layout.
//
// The facts leave out the .nv.merc and .nv.capmerc sections, which Link
// drops, and .note.nv.tkinfo, which records the tools that wrote the
// image. Symbols in .nv.constant3, .nv.global and .nv.global.init are
// compared by size and contents instead of by value, and the code
// fields relocated against them are masked. The shared memory layout,
// which Link chooses differently from nvJitLink, is described by facts
// beginning "shared": the sizes and alignments of the shared sections
// and the code fields relocated against shared variables.
func linkFacts(t *testing.T, f *File, objs []*File) []string {
	t.Helper()
	var facts []string
	add := func(format string, args ...any) { facts = append(facts, fmt.Sprintf(format, args...)) }
	le := binary.LittleEndian
	symName := func(i uint32) string {
		if int(i) < len(f.Symbols) {
			return f.Symbols[i].Name
		}
		return fmt.Sprintf("#%d", i)
	}
	secName := func(i elf.SectionIndex) string {
		if i == elf.SHN_UNDEF || i >= elf.SHN_LORESERVE || int(i) >= len(f.Sections) {
			return fmt.Sprint(i)
		}
		return f.Sections[i].Name
	}
	layoutDependent := func(sec elf.SectionIndex) bool {
		switch secName(sec) {
		case ".nv.constant3", ".nv.global", ".nv.global.init":
			return true
		}
		return false
	}
	skip := func(name string) bool {
		return strings.HasPrefix(name, ".nv.merc.") || strings.HasPrefix(name, ".nv.capmerc.") || name == ".note.nv.tkinfo"
	}
	// masks holds, for each code section name, the relocated fields.
	masks := map[string][][2]uint64{}
	shared := map[string][]uint64{} // the code fields of shared variables
	for _, o := range objs {
		for _, s := range o.Sections {
			if !strings.HasPrefix(s.Name, ".rela.text.") {
				continue
			}
			for _, r := range s.Relocs {
				var m uint64
				switch r.Type {
				case relImm32, relShared:
					m = 0xffffffff << 32
				case relConstLDC:
					m = 0xffff << 38
				case relConstULDC:
					m = 0xffff << 37
				default:
					continue
				}
				name := strings.TrimPrefix(s.Name, ".rela")
				masks[name] = append(masks[name], [2]uint64{r.Offset, m})
				if r.Type == relShared {
					shared[name] = append(shared[name], r.Offset)
				}
			}
		}
	}

	add("header %v %#x", f.Header.Type, f.Header.Flags)
	for _, s := range f.Sections[1:] {
		if skip(s.Name) {
			continue
		}
		if isSharedSection(s.Name) {
			add("section %s type=%#x flags=%#x entsize=%d", s.Name, uint32(s.Type), uint64(s.Flags), s.Entsize)
			add("shared %s size=%d align=%d", s.Name, s.Size, s.Align)
			continue
		}
		add("section %s type=%#x flags=%#x align=%d entsize=%d", s.Name, uint32(s.Type), uint64(s.Flags), s.Align, s.Entsize)
		switch {
		case s.Type == elf.SHT_SYMTAB, s.Type == elf.SHT_STRTAB:
		case s.Type == elf.SHT_RELA:
			for _, r := range s.Relocs {
				add("reloc %s %#x type=%#x %s%+#x", s.Name, r.Offset, r.Type, symName(r.Sym), r.Addend)
			}
		case s.Type == SHT_CUDA_INFO:
			for _, r := range s.Attrs {
				v := bytes.Clone(r.Value)
				sym := ""
				if (moduleSymAttrs[r.Attr] && s.Name == ".nv.info" || r.Attr == AttrParamCBank) && len(v) >= 4 {
					sym = symName(le.Uint32(v)) + " "
					v = v[4:]
				}
				add("attr %s %#x fmt=%d %s% x", s.Name, r.Attr, r.Format, sym, v)
			}
		case s.Name == ".nv.callgraph" || s.Name == ".nv.prototype":
			for i := 0; i+8 <= len(s.Data); i += 8 {
				a, b := le.Uint32(s.Data[i:]), le.Uint32(s.Data[i+4:])
				x, y := symName(a), fmt.Sprintf("%#x", b)
				if s.Name == ".nv.callgraph" && b < 0xffff0000 {
					y = symName(b)
				}
				if a == 0 {
					x = "0"
				}
				add("%s %s %s", s.Name, x, y)
			}
		case layoutDependent(elf.SectionIndex(f.SectionIndex(s.Name))):
		case !hasFileBytes(s.Type):
			add("size %s %d", s.Name, s.Size)
		default:
			for _, off := range shared[s.Name] {
				if off+8 <= uint64(len(s.Data)) {
					add("shared %s+%#x %#x", s.Name, off, le.Uint64(s.Data[off:])>>32)
				}
			}
			d := bytes.Clone(s.Data)
			for _, m := range masks[s.Name] {
				if m[0]+8 <= uint64(len(d)) {
					le.PutUint64(d[m[0]:], le.Uint64(d[m[0]:])&^m[1])
				}
			}
			if s.Flags&elf.SHF_EXECINSTR != 0 {
				// nvJitLink sometimes rewrites the scheduling
				// control bits, bits 105 and up of each instruction;
				// they are compared separately.
				ctl := make([]byte, 0, len(d)/16*3)
				for i := 0; i+16 <= len(d); i += 16 {
					ctl = append(ctl, d[i+13:i+16]...)
					d[i+13] &= 0x01
					d[i+14], d[i+15] = 0, 0
				}
				add("control %s %x", s.Name, ctl)
			}
			add("data %s %x", s.Name, d)
		}
	}
	for _, s := range f.Symbols[1:] {
		v := fmt.Sprintf("%#x", s.Value)
		if layoutDependent(s.Shndx) {
			sec := f.Sections[s.Shndx]
			v = "?"
			if hasFileBytes(sec.Type) && s.Value+s.Size <= uint64(len(sec.Data)) {
				v = fmt.Sprintf("% x", sec.Data[s.Value:s.Value+s.Size])
			}
		}
		add("symbol %s %v %v other=%#x %s %s size=%d", s.Name, s.Bind(), s.Type(), s.Other, secName(s.Shndx), v, s.Size)
	}
	for i, p := range f.Progs {
		var in []string
		for _, s := range f.Sections[1:] {
			switch {
			case slices.Contains(p.files, s), slices.Contains(p.nobits, s):
				in = append(in, s.Name)
			}
		}
		slices.Sort(in)
		if p.phdrs {
			in = append(in, "PHDR")
		}
		add("segment %d %v %v %v", i, p.Type, p.Flags, in)
	}
	slices.Sort(facts)
	return facts
}

// diffFacts returns the facts only in a and only in b.
func diffFacts(a, b []string) (onlyA, onlyB []string) {
	for _, x := range a {
		if _, ok := slices.BinarySearch(b, x); !ok {
			onlyA = append(onlyA, x)
		}
	}
	for _, x := range b {
		if _, ok := slices.BinarySearch(a, x); !ok {
			onlyB = append(onlyB, x)
		}
	}
	return onlyA, onlyB
}

// How a link compares with nvJitLink's.
const (
	linkMatches   = "matches"
	linkControl   = "matches except control bits"  // nvJitLink rewrote scheduling control bits
	linkRewritten = "code rewritten"               // nvJitLink changed the size of a function's code
	linkShared    = "matches except shared layout" // and perhaps control bits; Link's layout is checked instead
)

// checkLinked links objs, writes and re-parses the result, and compares
// it with want, nvJitLink's output for the same objects. nvJitLink
// sometimes rewrites the code, where Link keeps the code the objects
// hold: usually only the scheduling control bits, which are compared
// apart, and rarely whole instructions, changing the code's size, which
// leaves nothing to compare the code with.
func checkLinked(t *testing.T, objs []*File, want *File) string {
	t.Helper()
	got, err := Link(objs...)
	if err != nil {
		t.Fatal(err)
	}
	b, err := got.Bytes()
	if err != nil {
		t.Fatal(err)
	}
	got, err = Parse(b)
	if err != nil {
		t.Fatalf("re-parse: %v", err)
	}
	if _, err := got.Kernels(); err != nil {
		t.Fatalf("Kernels: %v", err)
	}
	// The segments are compared as Parse finds them in the bytes
	// written.
	onlyGot, onlyWant := diffFacts(linkFacts(t, got, objs), linkFacts(t, want, objs))
	checkConstRelocs(t, got, objs)
	checkDefs(t, got, objs)
	checkShared(t, "Link", got, objs)
	for _, s := range got.Symbols {
		if j := want.SymbolIndex(s.Name); s.Type() == elf.STT_FUNC && j >= 0 && want.Symbols[j].Size != s.Size {
			t.Logf("nvJitLink rewrote %s: %d bytes of code, Link keeps %d", s.Name, want.Symbols[j].Size, s.Size)
			return linkRewritten
		}
	}
	verdict := linkMatches
	for _, x := range onlyGot {
		switch {
		case strings.HasPrefix(x, "shared "):
			verdict = linkShared
		case strings.HasPrefix(x, "control "):
			if verdict == linkMatches {
				verdict = linkControl
			}
		default:
			t.Errorf("Link only: %s", x)
		}
	}
	for _, x := range onlyWant {
		switch {
		case strings.HasPrefix(x, "shared "):
			verdict = linkShared
		case !strings.HasPrefix(x, "control "):
			t.Errorf("nvJitLink only: %s", x)
		}
	}
	return verdict
}

// checkConstRelocs checks that every relocated constant-bank field in
// the linked code holds the symbol's address plus the addend.
func isSharedSection(name string) bool {
	return strings.HasPrefix(name, ".nv.shared.") || name == ".nv_debug.shared"
}

// checkDefs checks that each global or weak function of f is defined
// once, by the definition of objs a linker must choose: the global one,
// or else the first weak one.
func checkDefs(t *testing.T, f *File, objs []*File) {
	t.Helper()
	seen := map[string]bool{}
	for _, s := range f.Symbols {
		if s.Type() != elf.STT_FUNC || s.Bind() == elf.STB_LOCAL || s.Shndx == elf.SHN_UNDEF {
			continue
		}
		if seen[s.Name] {
			t.Errorf("%s defined more than once", s.Name)
		}
		seen[s.Name] = true
		var def *Symbol
		for _, o := range objs {
			d := o.Symbol(s.Name)
			if d == nil || d.Shndx == elf.SHN_UNDEF {
				continue
			}
			if def == nil || def.Bind() == elf.STB_WEAK && d.Bind() == elf.STB_GLOBAL {
				def = d
			}
		}
		if def == nil || def.Bind() != s.Bind() || def.Size != s.Size || def.Other != s.Other {
			t.Errorf("%s: %v, want the definition %v", s.Name, s, def)
		}
	}
}

func checkConstRelocs(t *testing.T, f *File, objs []*File) {
	t.Helper()
	le := binary.LittleEndian
	for _, o := range objs {
		for _, s := range o.Sections {
			if !strings.HasPrefix(s.Name, ".rela.text.") {
				continue
			}
			code := f.Section(strings.TrimPrefix(s.Name, ".rela"))
			if code == nil {
				continue // a function left out
			}
			for _, r := range s.Relocs {
				var shift, width uint
				switch r.Type {
				case relImm32:
					shift, width = 32, 32
				case relConstLDC:
					shift, width = 38, 16
				case relConstULDC:
					shift, width = 37, 16
				default:
					continue
				}
				sym := o.Symbols[r.Sym]
				if bank := o.Sections[sym.Shndx]; strings.HasPrefix(bank.Name, ".nv.constant2.") {
					// A function's constant bank 2 is its own, kept
					// whole, and the field holds 16 bits of the
					// biased offset.
					got := le.Uint64(code.Data[r.Offset:]) >> shift & (1<<width - 1)
					want := (sym.Value + uint64(r.Addend)) & (1<<width - 1)
					if out := f.Section(bank.Name); out == nil || !bytes.Equal(out.Data, bank.Data) || got != want {
						t.Errorf("%s+%#x: field %#x in bank %s, want %s%+#x = %#x", s.Name, r.Offset, got, bank.Name, sym.Name, r.Addend, want)
					}
					continue
				}
				j := f.SymbolIndex(sym.Name)
				if sym.Type() == elf.STT_SECTION || j < 0 {
					t.Errorf("%s+%#x: relocation against %s", s.Name, r.Offset, sym.Name)
					continue
				}
				got := le.Uint64(code.Data[r.Offset:]) >> shift & (1<<width - 1)
				if want := f.Symbols[j].Value + uint64(r.Addend); got != want {
					t.Errorf("%s+%#x: field %#x, want %s%+#x = %#x", s.Name, r.Offset, got, sym.Name, r.Addend, want)
				}
			}
		}
	}
}

func linkFixture(t *testing.T, names ...string) []*File {
	t.Helper()
	var fs []*File
	for _, n := range names {
		f, err := Parse(readHex(t, filepath.Join("testdata/link", n)))
		if err != nil {
			t.Fatal(err)
		}
		fs = append(fs, f)
	}
	return fs
}

// TestLinkFixture links two objects that call across and share a
// global, and compares the result with nvJitLink's.
func TestLinkFixture(t *testing.T) {
	objs := linkFixture(t, "a.cubin.hex", "b.cubin.hex")
	want := linkFixture(t, "ab.nvjitlink.cubin.hex")[0]
	if v := checkLinked(t, objs, want); v != linkMatches {
		t.Errorf("link %s", v)
	}

	// The constant bank holds both objects' variables.
	f, err := Link(objs...)
	if err != nil {
		t.Fatal(err)
	}
	c3 := f.Section(".nv.constant3")
	for _, v := range []struct {
		name string
		want float32
	}{{"bias", 0.5}, {"scale", 3}} {
		s := f.Symbol(v.name)
		if got := binary.LittleEndian.Uint32(c3.Data[s.Value:]); got != math.Float32bits(v.want) {
			t.Errorf("%s = %#x, want %v", v.name, got, v.want)
		}
	}
}

// TestLinkJumpTable links testdata/link/t0.cu and t1.cu, whose kernels
// switch through jump tables in their constant bank 2.
func TestLinkJumpTable(t *testing.T) {
	objs := linkFixture(t, "t0.cubin.hex", "t1.cubin.hex")
	want := linkFixture(t, "t.nvjitlink.cubin.hex")[0]
	if v := checkLinked(t, objs, want); v != linkControl {
		t.Errorf("link %s", v)
	}
	f, err := Link(objs...)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"ja", "jb"} {
		if s := f.Section(".nv.constant2." + k); s == nil || s.Type != elf.SHT_PROGBITS || f.Sections[s.Info].Name != ".text."+k {
			t.Errorf("%s: constant bank 2 %v", k, s)
		}
	}

	// The bank of a function that is not a kernel is refused.
	objs = linkFixture(t, "t0.cubin.hex", "t1.cubin.hex")
	o := objs[1]
	o.Section(".nv.constant2.jb").Info = uint32(o.SectionIndex(".text._Z6helperf"))
	var u *UnsupportedError
	if _, err := Link(objs...); !errors.As(err, &u) {
		t.Errorf("Link with a callee's bank = %v, want UnsupportedError", err)
	}
}

// TestLinkWeak links testdata/link/w0.cu and w1.cu, which define the
// same template instances weak with different bodies: the first
// object's are kept and the second's references go to them.
func TestLinkWeak(t *testing.T) {
	objs := linkFixture(t, "w0.cubin.hex", "w1.cubin.hex")
	want := linkFixture(t, "w.nvjitlink.cubin.hex")[0]
	if v := checkLinked(t, objs, want); v != linkMatches {
		t.Errorf("link %s", v)
	}
	f, err := Link(objs...)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"_Z5twiceILi2EEff", "_Z5twiceILi3EEff", "_Z5scaleILi3EEvPf"} {
		s := f.Symbol(name)
		if s == nil || s.Bind() != elf.STB_WEAK {
			t.Fatalf("%s: %v, want one weak definition", name, s)
		}
		text := f.Sections[s.Shndx].Data
		if !bytes.Equal(text, objs[0].Sections[objs[0].Symbol(name).Shndx].Data) {
			t.Errorf("%s: code is not the first object's", name)
		}
	}

	// A global definition after a weak one is refused; before it,
	// the global one is kept.
	global := linkFixture(t, "w1.cubin.hex")[0]
	global.Symbol("_Z5twiceILi2EEff").Info = elf.ST_INFO(elf.STB_GLOBAL, elf.STT_FUNC)
	var u *UnsupportedError
	if _, err := Link(objs[0], global); !errors.As(err, &u) {
		t.Errorf("Link(weak, global) = %v, want UnsupportedError", err)
	}
	f, err = Link(global, objs[0])
	if err != nil {
		t.Fatal(err)
	}
	if s := f.Symbol("_Z5twiceILi2EEff"); s == nil || s.Bind() != elf.STB_GLOBAL {
		t.Errorf("Link(global, weak): %v, want the global definition", s)
	}
}

func TestLinkErrors(t *testing.T) {
	a, b := linkFixture(t, "a.cubin.hex")[0], linkFixture(t, "b.cubin.hex")[0]
	exec := linkFixture(t, "ab.nvjitlink.cubin.hex")[0]
	var unsupported *UnsupportedError
	for _, tt := range []struct {
		name string
		objs []*File
		want string
		typ  bool // the error is an *UnsupportedError
	}{
		{"undefined", []*File{a}, "undefined reference to", false},
		{"duplicate", []*File{a, a, b}, "defined more than once", false},
		{"executable", []*File{exec}, "unsupported ELF type ET_EXEC", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Link(tt.objs...)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Link: %v, want %q", err, tt.want)
			}
			if errors.As(err, &unsupported) != tt.typ {
				t.Fatalf("Link: %T %v, UnsupportedError %v", err, err, tt.typ)
			}
		})
	}
}

// TestLinkCorpus compares Link with nvJitLink over a directory of
// relocatable objects. $CUBIN_LINK_CORPUS holds, for each link, a
// directory whose *.o files are the inputs, in name order, and whose
// nvjitlink.cubin is nvJitLink's output; testdata/linkcorpus.sh makes
// one. The test reports how many links match and why the others were
// refused.
func TestLinkCorpus(t *testing.T) {
	dir := os.Getenv("CUBIN_LINK_CORPUS")
	if dir == "" {
		t.Skip("CUBIN_LINK_CORPUS not set")
	}
	links, err := filepath.Glob(filepath.Join(dir, "*", "nvjitlink.cubin"))
	if err != nil {
		t.Fatal(err)
	}
	refused, verdicts := map[string]int{}, map[string]int{}
	larger := 0 // kernels whose shared window Link makes larger
	for _, w := range links {
		d := filepath.Dir(w)
		ins, _ := filepath.Glob(filepath.Join(d, "*.o"))
		var objs []*File
		for _, p := range append(ins, w) {
			b, err := os.ReadFile(p)
			if err != nil {
				t.Fatal(err)
			}
			f, err := Parse(b)
			if err != nil {
				t.Fatalf("%s: %v", p, err)
			}
			objs = append(objs, f)
		}
		want := objs[len(objs)-1]
		objs = objs[:len(objs)-1]
		var u *UnsupportedError
		if _, err := Link(objs...); errors.As(err, &u) {
			what := refusalKey(u.What)
			refused[what]++
			continue
		}
		verdict := "differs"
		if t.Run(filepath.Base(d), func(t *testing.T) {
			verdict = checkLinked(t, objs, want)
			if verdict == linkRewritten {
				return // the code fields no longer sit where the inputs say
			}
			// The checker must pass nvJitLink's layout too.
			theirs := checkShared(t, "nvJitLink", want, objs)
			if verdict != linkShared {
				return
			}
			got, _ := Link(objs...)
			for k, n := range checkShared(t, "Link", got, objs) {
				if n > theirs[k] {
					t.Logf("%s: Link's shared window is %d bytes, nvJitLink's %d", k, n, theirs[k])
					larger++
				}
			}
		}) {
			verdicts[verdict]++
		} else {
			verdicts["differs"]++
		}
	}
	t.Logf("%d links: %v; refused: %v", len(links), verdicts, refused)
	t.Logf("%d kernels with a larger shared window than nvJitLink's", larger)
}

// refusalKey groups refusals by kind, dropping the names of kernels and
// symbols.
func refusalKey(what string) string {
	f := strings.Fields(what)
	for i, w := range f {
		for _, p := range []string{".nv.shared.", ".nv.constant2.", ".rela.nv.constant2.", ".nv.info.", ".text.", ".rela.text."} {
			if strings.HasPrefix(w, p) {
				f[i] = p + "*"
			}
		}
		if i > 0 && (f[i-1] == "symbol" || f[i-1] == "against" || f[i-1] == "through" || f[i-1] == "for" || f[i-1] == "function") {
			f[i] = "*"
		}
	}
	return strings.Join(f, " ")
}
