package cubin

import (
	"bytes"
	"debug/elf"
	"errors"
	"os"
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
		{"symbol value", func(f *File) { f.Symbols[f.Symbol("capped")].Value = 0x40 }, func(t *testing.T, f *File) {
			if v := f.Symbols[f.Symbol("capped")].Value; v != 0x40 {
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
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := Parse(tt.data); !errors.Is(err, ErrFormat) {
				t.Errorf("Parse = %v, want ErrFormat", err)
			}
		})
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
