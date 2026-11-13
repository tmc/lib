package ebpfhost

import (
	"bytes"
	"compress/zlib"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// imageFixture is a small ELF64 shared image with one exported function and
// a GNU build ID. It needs no native compiler, loader, or probe privileges.
func imageFixture() []byte {
	b := make([]byte, 768)
	copy(b, "\x7fELF\x02\x01\x01")
	put16 := func(at int, x uint16) { binary.LittleEndian.PutUint16(b[at:], x) }
	put32 := func(at int, x uint32) { binary.LittleEndian.PutUint32(b[at:], x) }
	put64 := func(at int, x uint64) { binary.LittleEndian.PutUint64(b[at:], x) }
	put16(16, 3)
	put16(18, 62)
	put32(20, 1)
	put64(32, 64)
	put64(40, 384)
	put16(52, 64)
	put16(54, 56)
	put16(56, 1)
	put16(58, 64)
	put16(60, 6)
	put16(62, 4)
	put32(64, 1)
	put32(68, 5)
	put64(72, 0)
	put64(80, 0x400000)
	put64(96, uint64(len(b)))
	put64(104, uint64(len(b)))
	put64(112, 4096)
	b[128] = 0xc3
	copy(b[144:], "\x00known\x00")
	put32(184, 1)
	b[188] = 0x12
	put16(190, 1)
	put64(192, 0x400080)
	put64(200, 1)
	names := []byte("\x00.text\x00.dynsym\x00.dynstr\x00.shstrtab\x00.note.gnu.build-id\x00")
	copy(b[224:], names)
	put32(320, 4)
	put32(324, 4)
	put32(328, 3)
	copy(b[332:], "GNU\x00")
	copy(b[336:], []byte{1, 2, 3, 4})
	section := func(index int, name string, kind uint32, flags, off, size uint64, link uint32, entry uint64) {
		at := 384 + index*64
		put32(at, uint32(bytes.Index(names, append([]byte(name), 0))))
		put32(at+4, kind)
		put64(at+8, flags)
		put64(at+24, off)
		put64(at+32, size)
		put32(at+40, link)
		put64(at+48, 8)
		put64(at+56, entry)
	}
	section(1, ".text", 1, 6, 128, 1, 0, 0)
	put64(384+64+16, 0x400080) // .text address
	section(2, ".dynsym", 11, 2, 160, 48, 3, 24)
	section(3, ".dynstr", 3, 2, 144, 7, 0, 0)
	section(4, ".shstrtab", 3, 0, 224, uint64(len(names)), 0, 0)
	section(5, ".note.gnu.build-id", 7, 2, 320, 20, 0, 0)
	return b
}

func TestResolveHeldImage(t *testing.T) {
	data := imageFixture()
	dir := t.TempDir()
	path := filepath.Join(dir, "image.so")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	if _, err := file.Seek(17, io.SeekStart); err != nil {
		t.Fatal(err)
	}
	replacement := append([]byte(nil), data...)
	replacement[336] = 9
	other := filepath.Join(dir, "replacement.so")
	if err := os.WriteFile(other, replacement, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(other, path); err != nil {
		t.Fatal(err)
	}
	image, err := ResolveImageFile(file, "known", "", int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	if image.Path != path || image.Offset != 128 || image.Size != int64(len(data)) || image.SHA256 != hex.EncodeToString(sum[:]) || image.BuildID != "01020304" {
		t.Fatalf("image %+v", image)
	}
	position, err := file.Seek(0, io.SeekCurrent)
	if err != nil || position != 17 {
		t.Fatal("changed offset/ownership", position, err)
	}
	if _, err := file.Stat(); err != nil {
		t.Fatal("closed caller descriptor", err)
	}
	next, err := ResolveImage(path, "known")
	if err != nil {
		t.Fatal(err)
	}
	if next.BuildID != "09020304" || next.SHA256 == image.SHA256 {
		t.Fatal("reopened replaced pathname", next)
	}
}

func TestResolveImageBounds(t *testing.T) {
	data := imageFixture()
	path := filepath.Join(t.TempDir(), "image.so")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	file, err := os.OpenFile(path, os.O_RDWR, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	for _, limit := range []int64{-1, 0, int64(len(data) - 1), maxResolvedImageBytes + 1} {
		if _, err := ResolveImageFile(file, "known", "", limit); err == nil {
			t.Fatal("accepted limit", limit)
		}
	}
	if _, err := ResolveImageFile(nil, "known", "", 1024); err == nil {
		t.Fatal("accepted nil descriptor")
	}
	if _, err := ResolveImageFile(file, "missing", "", 1024); err == nil {
		t.Fatal("accepted absent symbol")
	}
	if err := file.Truncate(2048); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveImageFile(file, "known", "", 1024); err == nil {
		t.Fatal("accepted held file grown beyond limit")
	}
	dir, err := os.Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer dir.Close()
	if _, err := ResolveImageFile(dir, "known", "", 1024); err == nil {
		t.Fatal("accepted directory")
	}
	if _, err := readImageSnapshot(bytes.NewReader(data[:len(data)-1]), int64(len(data)), 1024); err == nil {
		t.Fatal("accepted truncated snapshot")
	}
	if _, err := readImageSnapshot(bytes.NewReader(append(data, 0)), int64(len(data)), 1024); err == nil {
		t.Fatal("accepted grown snapshot")
	}
}

func TestResolveCompressedImageRefusal(t *testing.T) {
	for _, index := range []int{2, 3, 4, 5} {
		t.Run(fmt.Sprint(index), func(t *testing.T) {
			data := imageFixture()
			binary.LittleEndian.PutUint64(data[384+index*64+8:], 0x800)
			if _, err := resolveImageData("fixture", "known", "", data); err == nil {
				t.Fatal("accepted compressed selected section")
			}
		})
	}
	data := imageFixture()
	binary.LittleEndian.PutUint64(data[384+4*64+32:], 1<<40)
	if _, err := resolveImageData("fixture", "known", "", data); err == nil {
		t.Fatal("accepted oversized section name table")
	}
}

func ExampleResolveImageFile() {
	// The caller owns the held descriptor and supplies an explicit read budget.
	_, err := ResolveImageFile(nil, "cudaLaunchKernel", "", 32<<20)
	fmt.Println(err != nil)
	// Output: true
}

type countedImageReader struct {
	*bytes.Reader
	calls int
	bytes int
}

func (r *countedImageReader) ReadAt(p []byte, off int64) (int, error) {
	r.calls++
	n, err := r.Reader.ReadAt(p, off)
	r.bytes += n
	return n, err
}

func TestResolveImageBatchSnapshot(t *testing.T) {
	data := imageFixture()
	reader := &countedImageReader{Reader: bytes.NewReader(data)}
	symbols := []string{"known"}
	for i := 0; i < 255; i++ {
		symbols = append(symbols, fmt.Sprintf("absent%d", i))
	}
	images, err := resolveImagesReader("held-image", reader, int64(len(data)), 1024, symbols, "")
	if err != nil {
		t.Fatal(err)
	}
	if len(images) != 1 {
		t.Fatal("invented missing symbols", len(images))
	}
	image := images["known"]
	if image.Offset != 128 || image.BuildID != "01020304" || image.Path != "held-image" {
		t.Fatalf("image %+v", image)
	}
	if reader.bytes != len(data) || reader.calls != 2 {
		t.Fatal("repeated snapshot reads", reader.bytes, reader.calls)
	}
	sum := sha256.Sum256(data)
	if image.SHA256 != hex.EncodeToString(sum[:]) {
		t.Fatal("wrong snapshot hash")
	}
}

func TestResolveImageBatchValidation(t *testing.T) {
	data := imageFixture()
	path := filepath.Join(t.TempDir(), "image.so")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	cases := [][]string{nil, {""}, {"known", "known"}}
	excessive := make([]string, 257)
	for i := range excessive {
		excessive[i] = fmt.Sprint(i)
	}
	cases = append(cases, excessive)
	for _, symbols := range cases {
		if _, err := ResolveImagesFile(file, symbols, 1024); err == nil {
			t.Fatal("accepted symbol request", symbols)
		}
	}
	images, err := ResolveImagesFile(file, []string{"absent"}, 1024)
	if err != nil || len(images) != 0 {
		t.Fatal(images, err)
	}
	if _, err := ResolveImageFile(file, "absent", "", 1024); err == nil {
		t.Fatal("single resolver changed missing-symbol behavior")
	}
	undefined := append([]byte(nil), data...)
	binary.LittleEndian.PutUint16(undefined[190:], 0)
	if images, err := resolveImagesData("fixture", []string{"known"}, "", undefined); err != nil || len(images) != 0 {
		t.Fatal("undefined symbol invented", images, err)
	}
	nonExecutable := append([]byte(nil), data...)
	binary.LittleEndian.PutUint64(nonExecutable[192:], 0)
	if _, err := resolveImagesData("fixture", []string{"known"}, "", nonExecutable); err == nil {
		t.Fatal("accepted nonexecutable requested function")
	}
	malformed := append([]byte(nil), data...)
	binary.LittleEndian.PutUint64(malformed[384+2*64+32:], 47)
	if _, err := resolveImagesData("fixture", []string{"known"}, "", malformed); err == nil {
		t.Fatal("accepted malformed symbol table")
	}
	data[188] = 0x11 // A defined object is malformed when requested as a function.
	if _, err := resolveImagesData("fixture", []string{"known"}, "", data); err == nil {
		t.Fatal("accepted requested object")
	}
	if images, err := resolveImagesData("fixture", []string{"absent"}, "", data); err != nil || len(images) != 0 {
		t.Fatal("unrequested definition affected omission", images, err)
	}
}

func TestResolveImageBatchAmbiguity(t *testing.T) {
	original := imageFixture()
	data := make([]byte, 896)
	copy(data, original)
	copy(data[512:], original[384:])
	binary.LittleEndian.PutUint64(data[40:], 512)
	binary.LittleEndian.PutUint64(data[96:], uint64(len(data)))
	binary.LittleEndian.PutUint64(data[104:], uint64(len(data)))
	copy(data[352:], original[160:208])
	copy(data[400:], original[184:208])
	binary.LittleEndian.PutUint64(data[408:], 0x400081)
	binary.LittleEndian.PutUint64(data[512+2*64+24:], 352)
	binary.LittleEndian.PutUint64(data[512+2*64+32:], 72)
	binary.LittleEndian.PutUint64(data[512+64+32:], 2) // .text covers both definitions
	if _, err := resolveImagesData("fixture", []string{"known"}, "", data); err == nil || !strings.Contains(err.Error(), "ambiguous") {
		t.Fatal("accepted ambiguous requested symbol", err)
	}
	binary.LittleEndian.PutUint64(data[408:], 0x400080)
	images, err := resolveImagesData("fixture", []string{"known"}, "", data)
	if err != nil || len(images) != 1 || images["known"].Offset != 128 {
		t.Fatal("same-offset duplicate refused", images, err)
	}
}

func ExampleResolveImagesFile() {
	_, err := ResolveImagesFile(nil, []string{"cudaLaunchKernel", "cudaMalloc"}, 32<<20)
	fmt.Println(err != nil)
	// Output: true
}

// TestResolveHeldImageVersion checks that held and batch resolution apply the
// same GNU version selection as ResolveImageVersion.
func TestResolveHeldImageVersion(t *testing.T) {
	path := writeVersionELF(t, versionELF())
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	for _, tt := range []struct {
		version, observed string
		offset            uint64
	}{
		{"V1", "V1", 0x100}, {"V2", "V2", 0x110}, {"", "V2", 0x110},
	} {
		image, err := ResolveImageFile(file, "probe", tt.version, 1<<20)
		if err != nil || image.Offset != tt.offset || image.Symbol != "probe" || image.SymbolVersion != tt.observed {
			t.Fatalf("version %q: image = %+v, %v", tt.version, image, err)
		}
	}
	if _, err := ResolveImageFile(file, "probe", "V3", 1<<20); err == nil {
		t.Fatal("accepted absent version")
	}
	images, err := ResolveImagesFile(file, []string{"probe", "absent"}, 1<<20)
	if err != nil || len(images) != 1 || images["probe"].Offset != 0x110 || images["probe"].SymbolVersion != "V2" {
		t.Fatalf("batch = %+v, %v", images, err)
	}
}

// TestResolveValidCompressedSymbolsRefused uses a well-formed zlib .dynsym that
// debug/elf would decompress; the resolver refuses it before any decompression.
func TestResolveValidCompressedSymbolsRefused(t *testing.T) {
	data := imageFixture()
	if _, err := resolveImageData("fixture", "known", "", data); err != nil {
		t.Fatal(err)
	}
	var z bytes.Buffer
	w := zlib.NewWriter(&z)
	w.Write(data[160:208])
	w.Close()
	header := make([]byte, 24)
	binary.LittleEndian.PutUint32(header, uint32(elf.COMPRESS_ZLIB))
	binary.LittleEndian.PutUint64(header[8:], 48)
	binary.LittleEndian.PutUint64(header[16:], 8)
	at := uint64(len(data))
	data = append(append(data, header...), z.Bytes()...)
	dynsym := 384 + 2*64
	binary.LittleEndian.PutUint64(data[dynsym+8:], 0x800) // SHF_COMPRESSED requires a non-allocated section
	binary.LittleEndian.PutUint64(data[dynsym+24:], at)
	binary.LittleEndian.PutUint64(data[dynsym+32:], uint64(len(data))-at)
	f, err := elf.NewFile(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if symbols, err := f.DynamicSymbols(); err != nil || len(symbols) != 1 {
		t.Fatal("fixture is not a valid compressed symbol table", symbols, err)
	}
	if _, err := resolveImageData("fixture", "known", "", data); err == nil {
		t.Fatal("accepted compressed symbol table")
	}
}

func TestResolveImageBatchOutsideSegment(t *testing.T) {
	data := imageFixture()
	binary.LittleEndian.PutUint32(data[68:], 4) // PT_LOAD readable, not executable
	if _, err := resolveImagesData("fixture", []string{"known"}, "", data); err == nil {
		t.Fatal("omitted a definition outside executable segments")
	}
}
