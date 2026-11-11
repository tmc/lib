package elfinspect

import (
	"bytes"
	"compress/zlib"
	"crypto/sha256"
	"debug/elf"
	"fmt"
	"strings"
	"testing"
)

func functionFixture() []byte {
	b := fixture()
	put64(b, 512+64+8, uint64(elf.SHF_ALLOC|elf.SHF_EXECINSTR))
	b[344+4] = byte(elf.STB_GLOBAL)<<4 | byte(elf.STT_FUNC)
	b[488+4] = byte(elf.STB_GLOBAL)<<4 | byte(elf.STT_FUNC)
	copy(b[256:], "abcdefgh")
	return b
}

func TestReadFunction(t *testing.T) {
	for _, typ := range []elf.Type{elf.ET_REL, elf.ET_EXEC, elf.ET_DYN} {
		t.Run(typ.String(), func(t *testing.T) {
			b := functionFixture()
			put16(b, 16, uint16(typ))
			if typ == elf.ET_REL {
				put64(b, 344+8, 0)
			}
			f, err := ReadFunction(b, elf.SHT_SYMTAB, "cache")
			if err != nil {
				t.Fatal(err)
			}
			if f.TableSection != 3 || f.Symbol.Index != 1 || f.Symbol.Section.Index != 1 || f.FileOffset != 256 || string(f.Data) != "abcdefgh" {
				t.Fatalf("bad range: %+v", f)
			}
			b[256] ^= 1
			if string(f.Data) != "abcdefgh" {
				t.Fatal("input mutation changed snapshot")
			}
		})
	}
	// A resource-preserving instruction mutation must remain observable.
	a := functionFixture()
	b := bytes.Clone(a)
	b[256] ^= 1
	x, err := ReadFunction(a, elf.SHT_SYMTAB, "cache")
	if err != nil {
		t.Fatal(err)
	}
	y, err := ReadFunction(b, elf.SHT_SYMTAB, "cache")
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(x.Data, y.Data) || sha256.Sum256(x.Data) == sha256.Sum256(y.Data) || x.Symbol.Size != y.Symbol.Size || !bytes.Equal(a[512:], b[512:]) {
		t.Fatal("literal mutation hidden or metadata changed")
	}
	// Table selection is explicit: matching dynamic entries are not merged.
	if f, err := ReadFunction(functionFixture(), elf.SHT_DYNSYM, "cache"); err != nil || f.TableSection != 4 {
		t.Fatalf("dynamic selector: %v", err)
	}
}

func TestReadFunctionRefusals(t *testing.T) {
	for _, test := range []struct {
		name   string
		mutate func([]byte)
		want   string
	}{
		{"ambiguous", func(b []byte) { copy(b[368:392], b[344:368]) }, "ambiguous"},
		{"undefined", func(b []byte) { put16(b, 344+6, 0) }, "defined"},
		{"object", func(b []byte) { b[344+4] = byte(elf.STT_OBJECT) }, "STT_FUNC"},
		{"zero", func(b []byte) { put64(b, 344+16, 0) }, "nonempty"},
		{"nobits", func(b []byte) { put32(b, 512+64+4, uint32(elf.SHT_NOBITS)) }, "unsupported"},
		{"nonexec", func(b []byte) { put64(b, 512+64+8, 0) }, "unsupported"},
		{"compressed", func(b []byte) {
			var packed bytes.Buffer
			z := zlib.NewWriter(&packed)
			if _, err := z.Write([]byte("abcdefgh")); err != nil {
				t.Fatal(err)
			}
			if err := z.Close(); err != nil {
				t.Fatal(err)
			}
			put64(b, 512+64+8, uint64(elf.SHF_EXECINSTR|elf.SHF_COMPRESSED))
			put64(b, 512+64+24, 850)
			put64(b, 512+64+32, uint64(24+packed.Len()))
			put32(b, 850, uint32(elf.COMPRESS_ZLIB))
			put64(b, 858, 8)
			put64(b, 866, 1)
			copy(b[874:], packed.Bytes())
		}, "unsupported"},
		{"before_section", func(b []byte) { put64(b, 344+8, 0xfff) }, "precedes"},
		{"past_section", func(b []byte) { put64(b, 344+16, 9) }, "bounds"},
		{"past_file", func(b []byte) { put64(b, 512+64+24, 1020) }, "bounds"},
		{"overflow", func(b []byte) { put64(b, 344+8, ^uint64(0)-3) }, "overflow"},
		{"core", func(b []byte) { put16(b, 16, uint16(elf.ET_CORE)) }, "unsupported"},
	} {
		t.Run(test.name, func(t *testing.T) {
			b := functionFixture()
			test.mutate(b)
			_, err := ReadFunction(b, elf.SHT_SYMTAB, "cache")
			if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("got %v, want %s", err, test.want)
			}
		})
	}
	for _, selector := range []struct {
		table elf.SectionType
		name  string
	}{{elf.SHT_SYMTAB, "missing"}, {elf.SHT_SYMTAB, ""}, {elf.SHT_PROGBITS, "cache"}} {
		if _, err := ReadFunction(functionFixture(), selector.table, selector.name); err == nil {
			t.Fatal("invalid or missing selector accepted")
		}
	}
}

func ExampleReadFunction() {
	f, err := ReadFunction(functionFixture(), elf.SHT_SYMTAB, "cache")
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("symbol=%s file-offset=%d bytes=%q\n", f.Symbol.Name, f.FileOffset, f.Data)
	// Output: symbol=cache file-offset=256 bytes="abcdefgh"
}

func TestReadFunctionSubrangeAndRelocations(t *testing.T) {
	b := functionFixture()
	put64(b, 344+8, 0x1002)
	put64(b, 344+16, 3)
	// A relocation section remains metadata; its entries are not applied.
	put32(b, 512+4*64+4, uint32(elf.SHT_RELA))
	put32(b, 512+4*64+44, 1)
	put64(b, 512+4*64+32, 24)
	put64(b, 512+4*64+56, 24)
	f, err := ReadFunction(b, elf.SHT_SYMTAB, "cache")
	if err != nil || f.FileOffset != 258 || string(f.Data) != "cde" {
		t.Fatalf("subrange changed: %+v %v", f, err)
	}
	im, err := Read(bytes.NewReader(b))
	if err != nil {
		t.Fatal(err)
	}
	if im.Sections[4].Type != elf.SHT_RELA || im.Sections[4].Info != 1 {
		t.Fatal("relocation metadata lost")
	}
}
