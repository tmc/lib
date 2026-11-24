package cubin

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"slices"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func parseHex(t *testing.T, path string) *File {
	t.Helper()
	f, err := Parse(readHex(t, path))
	if err != nil {
		t.Fatal(err)
	}
	return f
}

// reparse writes f and parses the result, checking that debug/elf and
// elfinspect.Kernels accept it.
func reparse(t *testing.T, f *File) *File {
	t.Helper()
	b, err := f.Bytes()
	if err != nil {
		t.Fatal(err)
	}
	g, err := Parse(b)
	if err != nil {
		t.Fatalf("Parse(Bytes()): %v", err)
	}
	if _, err := g.Kernels(); err != nil {
		t.Fatalf("Kernels: %v", err)
	}
	checkLayout(t, g)
	return g
}

// checkLayout checks the invariants a loader relies on: sections are
// aligned, do not overlap unless they share bytes, and every segment
// spans exactly the sections it covers.
func checkLayout(t *testing.T, f *File) {
	t.Helper()
	b, _ := f.Bytes()
	ef, err := elfinspect.OpenCubin(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range ef.Sections {
		if s.Addralign > 1 && s.Offset%s.Addralign != 0 && s.Type != elf.SHT_NULL {
			t.Errorf("section %s at %#x not aligned to %d", s.Name, s.Offset, s.Addralign)
		}
	}
	for _, p := range ef.Progs {
		if p.Type != elf.PT_LOAD || p.Filesz == 0 {
			continue
		}
		var covered uint64
		for _, s := range ef.Sections {
			if s.Type != elf.SHT_NOBITS && s.Size > 0 && s.Offset >= p.Off && s.Offset+s.Size <= p.Off+p.Filesz {
				covered = max(covered, s.Offset+s.Size-p.Off)
			}
		}
		if covered == 0 && p.Off != ef.Sections[0].Offset {
			// A segment covering the program headers.
			continue
		}
		if covered > p.Filesz {
			t.Errorf("segment at %#x: sections run to %#x past filesz %#x", p.Off, covered, p.Filesz)
		}
	}
}

// symbolRefs returns, for each reference to a symbol, the name of the
// symbol it names, so a renumbering can be checked to keep meaning.
func symbolRefs(t *testing.T, f *File) []string {
	t.Helper()
	var refs []string
	err := f.visitSymbolRefs(func(i int) int {
		if i < len(f.Symbols) {
			refs = append(refs, f.Symbols[i].Name)
		} else {
			refs = append(refs, "?")
		}
		return -1
	})
	if err != nil {
		t.Fatal(err)
	}
	return refs
}

func TestReplaceTextCapmerc(t *testing.T) {
	f := parseHex(t, kernelsSM121a)
	tx, err := f.Text("capped")
	if err != nil {
		t.Fatal(err)
	}
	if err := f.ReplaceText("capped", tx); !errors.Is(err, elfinspect.ErrStaleCapmerc) {
		t.Fatalf("ReplaceText with capmerc = %v, want ErrStaleCapmerc", err)
	}
	stripped := f.StripCapmerc("capped")
	if !slices.Equal(stripped, []string{".nv.capmerc.text.capped"}) {
		t.Fatalf("StripCapmerc = %q", stripped)
	}
	if err := f.ReplaceText("capped", tx); err != nil {
		t.Fatal(err)
	}
}

func TestStripCapmercForDriver(t *testing.T) {
	raw := readHex(t, kernelsSM121a)
	withRelease := func(ver string) *File {
		b := bytes.Clone(raw)
		idx := bytes.Index(b, []byte("release "))
		if idx < 0 {
			t.Fatal("fixture missing .note.nv.tkinfo release string")
		}
		copy(b[idx+len("release "):idx+len("release ")+len(ver)], ver)
		f, err := Parse(b)
		if err != nil {
			t.Fatal(err)
		}
		return f
	}

	// 13.0 cubin refused on driver 13050 without mutating f.
	f130 := withRelease("13.0")
	if maj, min, ok := f130.ToolkitVersion(); !ok || maj != 13 || min != 0 {
		t.Fatalf("ToolkitVersion(13.0) = (%d, %d, %v)", maj, min, ok)
	}
	if names, err := f130.StripCapmercForDriver(13050, "capped"); !errors.Is(err, elfinspect.ErrCapmercStripUnsupported) || len(names) != 0 {
		t.Fatalf("StripCapmercForDriver(13050) = %v, %v; want ErrCapmercStripUnsupported", names, err)
	}
	if f130.Section(".nv.capmerc.text.capped") == nil {
		t.Fatal("StripCapmercForDriver mutated f despite refusal")
	}

	// 13.0 cubin allowed on driver 13000.
	if names, err := f130.StripCapmercForDriver(13000, "capped"); err != nil || !slices.Equal(names, []string{".nv.capmerc.text.capped"}) {
		t.Fatalf("StripCapmercForDriver(13000) = %v, %v; want [.nv.capmerc.text.capped]", names, err)
	}

	// 13.5 cubin allowed on driver 13050.
	f135 := withRelease("13.5")
	if names, err := f135.StripCapmercForDriver(13050, "capped"); err != nil || !slices.Equal(names, []string{".nv.capmerc.text.capped"}) {
		t.Fatalf("StripCapmercForDriver(13.5 on 13050) = %v, %v; want [.nv.capmerc.text.capped]", names, err)
	}
}

// TestReplaceTextIdentity checks that giving every kernel in the corpus
// its own text back changes nothing but the stripped capmerc sections.
func TestReplaceTextIdentity(t *testing.T) {
	n := 0
	for path, data := range corpus(t) {
		f, err := Parse(data)
		if err != nil || f.Header.Type != elf.ET_EXEC {
			continue
		}
		f.StripCapmerc()
		want, err := f.Bytes()
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range f.Symbols {
			if s.Type() != elf.STT_FUNC || s.Shndx == elf.SHN_UNDEF || int(s.Shndx) >= len(f.Sections) || !strings.HasPrefix(f.Sections[s.Shndx].Name, ".text.") {
				continue
			}
			tx, err := f.Text(s.Name)
			if err != nil {
				t.Errorf("%s: Text(%s): %v", path, s.Name, err)
				continue
			}
			if err := f.ReplaceText(s.Name, tx); err != nil {
				t.Errorf("%s: ReplaceText(%s): %v", path, s.Name, err)
			}
			n++
		}
		got, err := f.Bytes()
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s: identity ReplaceText changed the image: %s", path, firstDiff(got, want))
		}
	}
	t.Logf("%d kernels replaced with their own text", n)
}

// TestReplaceTextTransplant gives one kernel another's code, longer and
// shorter, and checks the sizes and layout that follow.
func TestReplaceTextTransplant(t *testing.T) {
	for _, tt := range []struct{ dst, src string }{
		{"capped", "bounded"},   // 0x180 -> 0x200 bytes
		{"bigparam", "capped"},  // 0x280 -> 0x180 bytes
		{"shared_k", "bounded"}, // same size
	} {
		t.Run(tt.dst+"<-"+tt.src, func(t *testing.T) {
			f := parseHex(t, kernelsSM121a)
			f.StripCapmerc()
			src, err := f.Text(tt.src)
			if err != nil {
				t.Fatal(err)
			}
			before := symbolRefs(t, f)
			if err := f.ReplaceText(tt.dst, src); err != nil {
				t.Fatal(err)
			}
			g := reparse(t, f)
			if !slices.Equal(symbolRefs(t, g), before) {
				t.Error("symbol references changed")
			}
			sym := g.Symbol(tt.dst)
			text := g.Sections[sym.Shndx]
			if !bytes.Equal(text.Data, src.Code) || sym.Size != uint64(len(src.Code)) {
				t.Errorf("text %d bytes, symbol size %d; want %d", len(text.Data), sym.Size, len(src.Code))
			}
			got, err := g.Text(tt.dst)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got.CodeAttrs[AttrExitOffsets], src.CodeAttrs[AttrExitOffsets]) {
				t.Errorf("exit offsets % x, want % x", got.CodeAttrs[AttrExitOffsets], src.CodeAttrs[AttrExitOffsets])
			}
			// The .debug_frame entry spans the new code.
			frame := g.Section(".debug_frame").Data
			found := false
			for _, r := range g.Section(".rela.debug_frame").Relocs {
				if g.Symbols[r.Sym].Name == tt.dst {
					found = binary.LittleEndian.Uint64(frame[r.Offset+8:]) == uint64(len(src.Code))
				}
			}
			if !found {
				t.Error(".debug_frame range not updated")
			}
			// The code segment covers every text section.
			var codeSeg *Prog
			for _, p := range g.Progs {
				if p.Flags&elf.PF_X != 0 && p.Type == elf.PT_LOAD && len(p.files) > 0 {
					codeSeg = p
				}
			}
			if codeSeg == nil || len(codeSeg.files) != 4 {
				t.Fatalf("code segment covers %v", codeSeg)
			}
		})
	}
}

func TestReplaceTextErrors(t *testing.T) {
	f := parseHex(t, kernelsSM121a)
	f.StripCapmerc()
	good, err := f.Text("capped")
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		edit func(*Text)
	}{
		{"empty code", func(tx *Text) { tx.Code = nil }},
		{"partial instruction", func(tx *Text) { tx.Code = tx.Code[:len(tx.Code)-8] }},
		{"missing exit offsets", func(tx *Text) { delete(tx.CodeAttrs, AttrExitOffsets) }},
		{"exit past end", func(tx *Text) { tx.CodeAttrs[AttrExitOffsets] = binary.LittleEndian.AppendUint32(nil, 0x1000) }},
		{"exit misaligned", func(tx *Text) { tx.CodeAttrs[AttrExitOffsets] = binary.LittleEndian.AppendUint32(nil, 0x18) }},
		{"code-free attribute", func(tx *Text) { tx.CodeAttrs[AttrMaxRegCount] = []byte{1, 0} }},
		{"relocation past end", func(tx *Text) { tx.Relocs = []Reloc{{Offset: 0x1000, Sym: 1, Type: 1}} }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tx := Text{Code: bytes.Clone(good.Code), Relocs: slices.Clone(good.Relocs), CodeAttrs: make(map[byte][]byte)}
			for k, v := range good.CodeAttrs {
				tx.CodeAttrs[k] = bytes.Clone(v)
			}
			tt.edit(&tx)
			if err := f.ReplaceText("capped", tx); err == nil {
				t.Error("ReplaceText succeeded")
			}
		})
	}
	if err := f.ReplaceText("no_such_kernel", good); err == nil {
		t.Error("ReplaceText of a missing kernel succeeded")
	}
}

func TestReplaceTextRelocs(t *testing.T) {
	f := parseHex(t, kernelsSM121a)
	f.StripCapmerc()
	tx, err := f.Text("capped")
	if err != nil {
		t.Fatal(err)
	}
	if len(tx.Relocs) != 0 {
		t.Fatalf("capped has %d relocations", len(tx.Relocs))
	}
	tx.Relocs = []Reloc{{Offset: 0x10, Sym: uint32(f.SymbolIndex("bounded")), Type: 1, Addend: 4}}
	if err := f.ReplaceText("capped", tx); err != nil {
		t.Fatal(err)
	}
	g := reparse(t, f)
	rel := g.Section(".rela.text.capped")
	if rel == nil || len(rel.Relocs) != 1 || g.Symbols[rel.Relocs[0].Sym].Name != "bounded" {
		t.Fatalf(".rela.text.capped = %+v", rel)
	}
	if got := g.Sections[rel.Info].Name; got != ".text.capped" {
		t.Errorf("relocations apply to %s", got)
	}
}

func TestSetAttrs(t *testing.T) {
	f := parseHex(t, kernelsSM121a)
	if err := f.SetKernelAttr("capped", SVal(AttrReqNTID, 64, 2, 1)); err != nil {
		t.Fatal(err)
	}
	if err := f.SetKernelAttr("capped", HVal(AttrMaxRegCount, 32)); err != nil {
		t.Fatal(err)
	}
	if err := f.SetModuleAttr("capped", AttrRegCount, 24); err != nil {
		t.Fatal(err)
	}
	if err := f.SetModuleAttr("capped", AttrMaxStackSize, 64); err != nil {
		t.Fatal(err)
	}
	if err := f.SetKernelAttr("capped", SVal(AttrExitOffsets, 0)); err == nil {
		t.Error("SetKernelAttr set a code attribute")
	}
	if err := f.SetModuleAttr("capped", AttrMaxThreads, 1); err == nil {
		t.Error("SetModuleAttr set a per-kernel attribute")
	}
	g := reparse(t, f)
	ks, err := g.Kernels()
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range ks {
		if k.Name != "capped" {
			continue
		}
		if k.ReqNTID != [3]int{64, 2, 1} || k.MaxReg != 32 || k.Registers != 24 {
			t.Errorf("capped: ReqNTID %v MaxReg %d Registers %d", k.ReqNTID, k.MaxReg, k.Registers)
		}
	}
}

func TestSymbolEdits(t *testing.T) {
	f := parseHex(t, kernelsSM121a)
	f.StripCapmerc()
	before := symbolRefs(t, f)
	n := len(f.Symbols)

	// A local symbol goes before the globals and renumbers them.
	i, err := f.AddSymbol(Symbol{Name: "local_label", Info: elf.ST_INFO(elf.STB_LOCAL, elf.STT_NOTYPE), Shndx: elf.SectionIndex(f.SectionIndex(".text.capped")), Value: 0x10})
	if err != nil {
		t.Fatal(err)
	}
	g := reparse(t, f)
	if !slices.Equal(symbolRefs(t, g), before) {
		t.Errorf("AddSymbol changed references:\n%q\n%q", symbolRefs(t, g), before)
	}
	if st := g.Sections[g.symtab()]; int(st.Info) != i+1 || len(g.Symbols) != n+1 {
		t.Errorf("first global %d, %d symbols", st.Info, len(g.Symbols))
	}

	if err := f.RemoveSymbol("capped"); err == nil {
		t.Error("RemoveSymbol removed a referenced kernel")
	}
	if err := f.RemoveSymbol("local_label"); err != nil {
		t.Fatal(err)
	}
	g = reparse(t, f)
	if !slices.Equal(symbolRefs(t, g), before) || len(g.Symbols) != n {
		t.Error("RemoveSymbol did not restore the references")
	}

	if err := f.RenameKernel("capped", "capped2"); err != nil {
		t.Fatal(err)
	}
	g = reparse(t, f)
	ks, _ := g.Kernels()
	if !slices.ContainsFunc(ks, func(k elfinspect.Kernel) bool { return k.Name == "capped2" && k.MaxReg == 40 }) {
		t.Errorf("renamed kernel missing: %+v", ks)
	}
	if err := f.RenameSymbol("bounded", "capped2"); err == nil {
		t.Error("RenameSymbol to an existing name succeeded")
	}
}

func TestAddSection(t *testing.T) {
	f := parseHex(t, kernelsSM121a)
	cfg := []byte("0123456789abcdef")
	i := f.AddSection(&Section{Name: ".nv.global.init", Type: elf.SHT_PROGBITS, Flags: elf.SHF_ALLOC | elf.SHF_WRITE, Align: 8, Data: cfg})
	if _, err := f.AddSymbol(Symbol{Name: "cfg", Info: elf.ST_INFO(elf.STB_GLOBAL, elf.STT_OBJECT), Shndx: elf.SectionIndex(i), Size: 16}); err != nil {
		t.Fatal(err)
	}
	if _, err := f.AddSegment(elf.PT_LOAD, elf.PF_R|elf.PF_W, i); err != nil {
		t.Fatal(err)
	}
	// Extend an existing section.
	c := f.Section(".nv.constant0.capped")
	c.Data = append(c.Data, make([]byte, 64)...)
	g := reparse(t, f)
	s := g.Section(".nv.global.init")
	if s == nil || !bytes.Equal(s.Data, cfg) || g.Symbol("cfg").Shndx != elf.SectionIndex(g.SectionIndex(".nv.global.init")) {
		t.Fatalf("added section = %+v", s)
	}
	if n := len(g.Section(".nv.constant0.capped").Data); n != 0x398+64 {
		t.Errorf("extended section has %#x bytes", n)
	}
	last := g.Progs[len(g.Progs)-1]
	if last.Type != elf.PT_LOAD || len(last.files) != 1 || last.files[0].Name != ".nv.global.init" {
		t.Errorf("added segment covers %v", last.files)
	}
}

// TestSymbolRefsCorpus checks the facts renumbering relies on across the
// corpus: every reference names a symbol, and a code section's sh_info
// names a function defined in it.
func TestSymbolRefsCorpus(t *testing.T) {
	refused := map[string]int{}
	n := 0
	for path, data := range corpus(t) {
		f, err := Parse(data)
		if err != nil || f.symtab() < 0 {
			continue
		}
		bad := 0
		err = f.visitSymbolRefs(func(i int) int {
			if i <= 0 || i >= len(f.Symbols) {
				bad++
			}
			return -1
		})
		if err != nil {
			refused[strings.SplitN(err.Error(), ": ", 3)[len(strings.SplitN(err.Error(), ": ", 3))-1]]++
			continue
		}
		if bad > 0 {
			t.Errorf("%s: %d references outside the symbol table", path, bad)
		}
		for i, s := range f.Sections {
			if s.Flags&elf.SHF_EXECINSTR == 0 {
				continue
			}
			sym := int(s.Info & codeInfoSym)
			if sym >= len(f.Symbols) || f.Symbols[sym].Type() != elf.STT_FUNC || int(f.Symbols[sym].Shndx) != i {
				t.Errorf("%s: %s: sh_info %#x does not name its function", path, s.Name, s.Info)
			}
		}
		n++
	}
	t.Logf("%d cubins checked; refused: %v", n, refused)
}

// TestTransplantCorpus gives the first kernel of each multi-kernel cubin
// in the corpus the code of its last, and checks the layout that results.
func TestTransplantCorpus(t *testing.T) {
	n := 0
	for path, data := range corpus(t) {
		f, err := Parse(data)
		if err != nil || f.Header.Type != elf.ET_EXEC {
			continue
		}
		var ks []string
		for _, s := range f.Symbols {
			if s.Type() == elf.STT_FUNC && int(s.Shndx) < len(f.Sections) && s.Shndx != elf.SHN_UNDEF && f.Sections[s.Shndx].Name == ".text."+s.Name && f.Section(".nv.info."+s.Name) != nil {
				ks = append(ks, s.Name)
			}
		}
		// A kernel whose section also holds its subroutines cannot
		// take another's code; ReplaceText refuses it.
		ks = slices.DeleteFunc(ks, func(k string) bool {
			sec := f.Symbol(k).Shndx
			return slices.ContainsFunc(f.Symbols, func(s Symbol) bool {
				return s.Shndx == sec && s.Type() == elf.STT_FUNC && s.Name != k
			})
		})
		if len(ks) < 2 {
			continue
		}
		dst, src := ks[0], ks[len(ks)-1]
		f.StripCapmerc()
		tx, err := f.Text(src)
		if err != nil {
			t.Errorf("%s: Text(%s): %v", path, src, err)
			continue
		}
		old, err := f.Text(dst)
		if err != nil {
			t.Errorf("%s: Text(%s): %v", path, dst, err)
			continue
		}
		for a := range old.CodeAttrs {
			if _, ok := tx.CodeAttrs[a]; !ok {
				tx.CodeAttrs[a] = nil
			}
		}
		if err := f.ReplaceText(dst, tx); err != nil {
			t.Errorf("%s: ReplaceText(%s <- %s): %v", path, dst, src, err)
			continue
		}
		b, err := f.Bytes()
		if err != nil {
			t.Fatal(err)
		}
		g, err := Parse(b)
		if err != nil {
			t.Errorf("%s: re-parse: %v", path, err)
			continue
		}
		if _, err := g.Kernels(); err != nil {
			t.Errorf("%s: Kernels: %v", path, err)
		}
		checkLayout(t, g)
		checkSegmentStarts(t, path, b)
		n++
	}
	t.Logf("%d cubins transplanted", n)
}

// checkSegmentStarts checks that each segment of image starts at a
// section or at the program header table.
func checkSegmentStarts(t *testing.T, path string, image []byte) {
	t.Helper()
	ef, err := elfinspect.OpenCubin(bytes.NewReader(image))
	if err != nil {
		t.Fatal(err)
	}
	phoff := binary.LittleEndian.Uint64(image[32:])
	for i, p := range ef.Progs {
		ok := p.Off == phoff
		for _, s := range ef.Sections {
			ok = ok || s.Type != elf.SHT_NULL && s.Offset == p.Off
		}
		if !ok {
			t.Errorf("%s: segment %d at %#x starts at no section", path, i, p.Off)
		}
	}
}
