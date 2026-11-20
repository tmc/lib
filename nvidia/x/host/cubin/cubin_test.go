package cubin

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func readHex(t testing.TB, path string) []byte {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	data, err := decodeHex(raw)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

const kernelsSM121a = "../elf/testdata/cuobjdump/kernels_sm121a.cubin.hex"

// TestWriteFromModel checks that the writer serializes the decoded
// model rather than replaying the bytes it read.
func TestWriteFromModel(t *testing.T) {
	data := readHex(t, kernelsSM121a)
	tests := []struct {
		name string
		edit func(*File)
		read func(*testing.T, *File)
	}{
		{"symbol value", func(f *File) { f.Symbol("capped").Value = 0x40 }, func(t *testing.T, f *File) {
			if v := f.Symbol("capped").Value; v != 0x40 {
				t.Errorf("value = %#x, want 0x40", v)
			}
		}},
		{"attribute", func(f *File) {
			s := f.Section(".nv.info.capped")
			for i, r := range s.Attrs {
				if r.Attr == elfinspect.AttrMaxRegCount {
					s.Attrs[i].Value = []byte{32, 0}
				}
			}
		}, func(t *testing.T, f *File) {
			ks := kernels(t, f)
			if ks["capped"].MaxReg != 32 {
				t.Errorf("MaxReg = %d, want 32", ks["capped"].MaxReg)
			}
		}},
		{"relocation addend", func(f *File) { f.Section(".rela.debug_frame").Relocs[0].Addend = 16 }, func(t *testing.T, f *File) {
			if a := f.Section(".rela.debug_frame").Relocs[0].Addend; a != 16 {
				t.Errorf("addend = %d, want 16", a)
			}
		}},
		{"section name", func(f *File) { f.Section(".nv.compat").Name = ".nv.compat.renamed" }, func(t *testing.T, f *File) {
			if f.Section(".nv.compat.renamed") == nil {
				t.Error("renamed section missing")
			}
		}},
		{"shared size", func(f *File) { f.Section(".nv.shared.shared_k").Size = 0x2000 }, func(t *testing.T, f *File) {
			if ks := kernels(t, f); ks["shared_k"].SharedBytes != 0x2000 {
				t.Errorf("SharedBytes = %#x, want 0x2000", ks["shared_k"].SharedBytes)
			}
			for _, p := range f.Progs {
				if p.Type == elf.PT_LOAD && p.Flags&elf.PF_W != 0 && p.Memsz != 0x2040 {
					t.Errorf("shared segment memsz = %#x, want 0x2040", p.Memsz)
				}
			}
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f, err := Parse(data)
			if err != nil {
				t.Fatal(err)
			}
			tt.edit(f)
			out, err := f.Bytes()
			if err != nil {
				t.Fatal(err)
			}
			if bytes.Equal(out, data) {
				t.Fatal("edit did not change the output")
			}
			g, err := Parse(out)
			if err != nil {
				t.Fatal(err)
			}
			tt.read(t, g)
		})
	}
}

// kernels reads f's kernels with the elf package, checking that the
// standard library accepts the image.
func kernels(t *testing.T, f *File) map[string]elfinspect.Kernel {
	t.Helper()
	b, err := f.Bytes()
	if err != nil {
		t.Fatal(err)
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	ks, err := elfinspect.Kernels(ef)
	if err != nil {
		t.Fatal(err)
	}
	m := make(map[string]elfinspect.Kernel)
	for _, k := range ks {
		m[k.Name] = k
	}
	return m
}

func TestParseErrors(t *testing.T) {
	good := readHex(t, kernelsSM121a)
	mut := func(f func([]byte)) []byte {
		b := bytes.Clone(good)
		f(b)
		return b
	}
	tests := []struct {
		name string
		data []byte
	}{
		{"empty", nil},
		{"not elf", []byte("not an elf image at all, but long enough to hold a header of sixty four bytes")},
		{"elf32", mut(func(b []byte) { b[elf.EI_CLASS] = byte(elf.ELFCLASS32) })},
		{"big endian", mut(func(b []byte) { b[elf.EI_DATA] = byte(elf.ELFDATA2MSB) })},
		{"section table past end", mut(func(b []byte) { b[40+3] = 0x7f })},
		{"bad shstrndx", mut(func(b []byte) { b[62], b[63] = 0xff, 0x00 })},
		{"nobits alignment", mut(func(b []byte) { editNobits(t, b, 0, 1<<40) })},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := Parse(tt.data); !errors.Is(err, ErrFormat) {
				t.Errorf("Parse = %v, want ErrFormat", err)
			}
		})
	}
}

// TestParseTooManySections checks that Parse refuses more sections than
// the writer can number, before looking for their headers.
func TestParseTooManySections(t *testing.T) {
	b := readHex(t, kernelsSM121a)
	binary.LittleEndian.PutUint16(b[60:], uint16(elf.SHN_LORESERVE)+1)
	if _, err := Parse(b); !errors.Is(err, ErrFormat) || !strings.Contains(err.Error(), "65281 sections") {
		t.Errorf("Parse = %v, want ErrFormat for 65281 sections", err)
	}
}

// editNobits sets the alignment of the first SHT_NOBITS section in
// image b to align and, if off is not zero, its offset to off.
func editNobits(t testing.TB, b []byte, off, align uint64) {
	t.Helper()
	le := binary.LittleEndian
	shoff, shnum := le.Uint64(b[40:]), uint64(le.Uint16(b[60:]))
	for i := range shnum {
		h := b[shoff+i*shdrSize:]
		if elf.SectionType(le.Uint32(h[4:])) == elf.SHT_NOBITS {
			if off != 0 {
				le.PutUint64(h[24:], off)
			}
			le.PutUint64(h[48:], align)
			return
		}
	}
	t.Fatal("no SHT_NOBITS section")
}

// TestNobitsPastEnd checks that a section without file bytes whose
// alignment carries the layout past the end of the file does not stop
// Parse or the writer.
func TestNobitsPastEnd(t *testing.T) {
	b := readHex(t, kernelsSM121a)
	editNobits(t, b, uint64(len(b)), 4096)
	f, err := Parse(b)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.Bytes(); err != nil {
		t.Fatal(err)
	}
}

// TestNonzeroGaps checks that bytes the layout does not account for, in
// a gap or after the last table, survive a round trip.
func TestNonzeroGaps(t *testing.T) {
	good := readHex(t, kernelsSM121a)
	f, err := Parse(good)
	if err != nil {
		t.Fatal(err)
	}
	// The bytes before .text.bigparam's 128-byte alignment are padding.
	s := f.Section(".text.bigparam")
	gap := bytes.Clone(good)
	gap[s.off-1] = 0xaa
	gap = append(gap, 0xbb, 0xcc)
	g, err := Parse(gap)
	if err != nil {
		t.Fatal(err)
	}
	out, err := g.Bytes()
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(out, gap) {
		t.Errorf("round trip differs: %s", firstDiff(out, gap))
	}
}

func FuzzParse(f *testing.F) {
	f.Add(readHex(f, kernelsSM121a))
	f.Add(readHex(f, "../elf/testdata/cuobjdump/frame_sm121a.cubin.hex"))
	for _, e := range []struct{ off, align uint64 }{{0, 1 << 40}, {1 << 20, 4096}} {
		b := readHex(f, kernelsSM121a)
		editNobits(f, b, e.off, e.align)
		f.Add(b)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		file, err := Parse(data)
		if err != nil {
			return
		}
		out, err := file.Bytes()
		if err != nil {
			return
		}
		if bytes.Equal(out, data) {
			return
		}
		// A file the writer changes must parse back to the same output.
		again, err := Parse(out)
		if err != nil {
			t.Fatalf("Parse(Bytes()) = %v", err)
		}
		out2, err := again.Bytes()
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(out, out2) {
			t.Fatal("second round trip differs")
		}
	})
}

// TestZeroFile checks that the zero File reports an error instead of
// writing an image.
func TestZeroFile(t *testing.T) {
	if _, err := (&File{}).Bytes(); err == nil {
		t.Error("Bytes of the zero File succeeded")
	}
}

// TestConstructedSections checks that sections a caller builds, whether
// appended to Sections directly or with AddSection, are written from
// their Attrs and Relocs and placed after the sections read.
func TestConstructedSections(t *testing.T) {
	for _, add := range []struct {
		name string
		add  func(f *File, s *Section)
	}{
		{"append", func(f *File, s *Section) { f.Sections = append(f.Sections, s) }},
		{"AddSection", func(f *File, s *Section) { f.AddSection(s) }},
	} {
		t.Run(add.name, func(t *testing.T) {
			good := readHex(t, kernelsSM121a)
			f, err := Parse(good)
			if err != nil {
				t.Fatal(err)
			}
			n := len(f.Sections)
			symtab := uint32(f.SectionIndex(".symtab"))
			attrs := []elfinspect.NVInfoRecord{SVal(AttrMaxThreads, 1, 32, 1, 1)}
			relocs := []Reloc{{Offset: 0x10, Sym: 1, Type: 0x38, Addend: 8}, {Offset: 0x20, Sym: 2, Type: 0x39}}
			add.add(f, &Section{Name: ".nv.info.extra", Type: SHT_CUDA_INFO, Link: symtab, Align: 4, Attrs: attrs})
			add.add(f, &Section{Name: ".rela.extra", Type: elf.SHT_RELA, Link: symtab, Align: 8, Entsize: relaSize, Relocs: relocs})
			out, err := f.Bytes()
			if err != nil {
				t.Fatal(err)
			}
			ef, err := elfinspect.OpenCubin(bytes.NewReader(out))
			if err != nil {
				t.Fatal(err)
			}
			last := uint64(0)
			for _, s := range ef.Sections[:n] {
				if s.Type != elf.SHT_NOBITS {
					last = max(last, s.Offset+s.Size)
				}
			}
			info, rela := ef.Sections[n], ef.Sections[n+1]
			if info.Offset < last || rela.Offset < info.Offset+info.Size {
				t.Errorf("new sections at %#x and %#x, before the end %#x of the sections read", info.Offset, rela.Offset, last)
			}
			if want, _ := encodeAttrs(attrs); !bytes.Equal(mustData(t, info), want) {
				t.Errorf(".nv.info.extra = % x, want % x", mustData(t, info), want)
			}
			if d := mustData(t, rela); len(d) != len(relocs)*relaSize || binary.LittleEndian.Uint64(d[relaSize:]) != 0x20 {
				t.Errorf(".rela.extra = % x", d)
			}
			// Parsed back, the sections decode as they were built.
			g, err := Parse(out)
			if err != nil {
				t.Fatal(err)
			}
			if got := g.Sections[n+1].Relocs; !slices.Equal(got, relocs) {
				t.Errorf("relocations read back = %v, want %v", got, relocs)
			}
			if got := g.Sections[n].Attrs; len(got) != 1 || !bytes.Equal(got[0].Value, attrs[0].Value) {
				t.Errorf("attributes read back = %v, want %v", got, attrs)
			}
		})
	}
	// A section with both raw and decoded contents is refused.
	f, err := Parse(readHex(t, kernelsSM121a))
	if err != nil {
		t.Fatal(err)
	}
	f.Sections = append(f.Sections, &Section{Name: ".rela.both", Type: elf.SHT_RELA, Data: make([]byte, relaSize), Relocs: []Reloc{{}}})
	if _, err := f.Bytes(); err == nil {
		t.Error("Bytes accepted a section with both Data and Relocs")
	}
}

func mustData(t *testing.T, s *elf.Section) []byte {
	t.Helper()
	d, err := s.Data()
	if err != nil {
		t.Fatal(err)
	}
	return d
}
