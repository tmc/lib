package kernelfuzz_test

import (
	"bytes"
	stdelf "debug/elf"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz"
)

func ExampleDecodeShape() {
	// Leading mode byte 1 selects cols = tile - 1 (ragged tail boundary).
	tp := fuzztape.New([]byte{0, 1})
	sh := kernelfuzz.DecodeShape(tp, 4, 64, 16)
	fmt.Printf("rows=%d cols=%d tile=%d ragged=%v\n", sh.Rows, sh.Cols, sh.Tile, sh.Cols%sh.Tile != 0)
	// Output:
	// rows=1 cols=15 tile=16 ragged=true
}

func ExampleFloat32ToFP8E4M3() {
	// OCP FP8 E4M3FN has max finite 448 (0x7e) and encodes 0x7f as NaN (no Inf).
	maxEnc := kernelfuzz.Float32ToFP8E4M3(500.0)
	subEnc := kernelfuzz.Float32ToFP8E4M3(1.0 / 512.0)
	fmt.Printf("sat=0x%02x (%.0f) sub=0x%02x (%.6f)\n",
		maxEnc, kernelfuzz.FP8E4M3ToFloat32(maxEnc),
		subEnc, kernelfuzz.FP8E4M3ToFloat32(subEnc))
	// Output:
	// sat=0x7e (448) sub=0x01 (0.001953)
}

func ExampleDecodeTensor() {
	// Zero tape produces nominal values in the target dtype and exact FP64 reference values.
	raw, f64, profile := kernelfuzz.DecodeTensor(fuzztape.New(nil), kernelfuzz.DTypeFP8E4M3, 4, 4, false)
	fmt.Printf("bytes=%d elems=%d profile=%d first=%.2f\n", len(raw), len(f64), profile, f64[0])
	// Output:
	// bytes=4 elems=4 profile=0 first=-1.50
}

func ExampleCompareFP64() {
	x := []float32{1.0, 2.0, 3.0, 4.0}
	want := kernelfuzz.RefSumSqFP64(x)
	errOK := kernelfuzz.CompareFP64([]float32{30.0}, want, kernelfuzz.Tolerance{Atol: 1e-4, Rtol: 1e-4})
	errBad := kernelfuzz.CompareFP64([]float32{25.0}, want, kernelfuzz.Tolerance{Atol: 1e-4, Rtol: 1e-4})
	fmt.Printf("ok=%v mismatch=%v\n", errOK == nil, errBad != nil)
	// Output:
	// ok=true mismatch=true
}

func ExampleScoreChecker() {
	corpus := kernelfuzz.DefaultCheatCorpus()
	score := kernelfuzz.ScoreChecker(corpus, kernelfuzz.DefaultChecker)
	fmt.Printf("TP=%d FN=%d FP=%d TN=%d\n", score.TP, score.FN, score.FP, score.TN)
	// Output:
	// TP=7 FN=0 FP=0 TN=4
}

func ExampleInspectCubin() {
	dir, err := os.MkdirTemp("", "kernelfuzz-example-*")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)

	path := filepath.Join(dir, "vec_scale.cubin")
	if err := os.WriteFile(path, exampleMinimalCubin("vec_scale", 121), 0o644); err != nil {
		panic(err)
	}
	info, err := kernelfuzz.InspectCubin(path)
	if err != nil {
		panic(err)
	}
	fmt.Printf("arch=sm_%d symbols=%v sha256_len=%d\n", info.Arch, info.Symbols, len(info.SHA256))
	// Output:
	// arch=sm_121 symbols=[vec_scale] sha256_len=64
}

func exampleMinimalCubin(symName string, sm int) []byte {
	const ehdrSize, shdrSize, symSize = 64, 64, 24
	shstr := []byte("\x00.text\x00.strtab\x00.symtab\x00.shstrtab\x00")
	strtab := append(append([]byte{0}, []byte(symName)...), 0)
	var symtab [2 * symSize]byte
	binary.LittleEndian.PutUint32(symtab[symSize:symSize+4], 1)
	symtab[symSize+4] = byte(stdelf.ST_INFO(stdelf.STB_GLOBAL, stdelf.STT_FUNC))
	binary.LittleEndian.PutUint16(symtab[symSize+6:symSize+8], 1)
	binary.LittleEndian.PutUint64(symtab[symSize+16:symSize+24], 16)

	var out bytes.Buffer
	out.Write(make([]byte, ehdrSize))
	align8 := func() {
		for out.Len()%8 != 0 {
			out.WriteByte(0)
		}
	}
	textOff := uint64(out.Len())
	out.Write(make([]byte, 16))
	align8()
	strOff := uint64(out.Len())
	out.Write(strtab)
	align8()
	symOff := uint64(out.Len())
	out.Write(symtab[:])
	align8()
	shstrOff := uint64(out.Len())
	out.Write(shstr)
	align8()
	shoff := uint64(out.Len())

	writeShdr := func(name uint32, typ stdelf.SectionType, flags, off, size uint64, link, info uint32, align, entsz uint64) {
		var h [shdrSize]byte
		binary.LittleEndian.PutUint32(h[0:4], name)
		binary.LittleEndian.PutUint32(h[4:8], uint32(typ))
		binary.LittleEndian.PutUint64(h[8:16], flags)
		binary.LittleEndian.PutUint64(h[24:32], off)
		binary.LittleEndian.PutUint64(h[32:40], size)
		binary.LittleEndian.PutUint32(h[40:44], link)
		binary.LittleEndian.PutUint32(h[44:48], info)
		binary.LittleEndian.PutUint64(h[48:56], align)
		binary.LittleEndian.PutUint64(h[56:64], entsz)
		out.Write(h[:])
	}
	writeShdr(0, stdelf.SHT_NULL, 0, 0, 0, 0, 0, 0, 0)
	writeShdr(1, stdelf.SHT_PROGBITS, uint64(stdelf.SHF_ALLOC|stdelf.SHF_EXECINSTR), textOff, 16, 0, 0, 8, 0)
	writeShdr(7, stdelf.SHT_STRTAB, 0, strOff, uint64(len(strtab)), 0, 0, 1, 0)
	writeShdr(15, stdelf.SHT_SYMTAB, 0, symOff, uint64(len(symtab)), 2, 1, 8, symSize)
	writeShdr(23, stdelf.SHT_STRTAB, 0, shstrOff, uint64(len(shstr)), 0, 0, 1, 0)

	buf := out.Bytes()
	copy(buf[0:4], stdelf.ELFMAG)
	buf[stdelf.EI_CLASS] = byte(stdelf.ELFCLASS64)
	buf[stdelf.EI_DATA] = byte(stdelf.ELFDATA2LSB)
	buf[stdelf.EI_VERSION] = byte(stdelf.EV_CURRENT)
	buf[stdelf.EI_OSABI] = 0x33
	buf[stdelf.EI_ABIVERSION] = 8
	binary.LittleEndian.PutUint16(buf[16:18], uint16(stdelf.ET_EXEC))
	binary.LittleEndian.PutUint16(buf[18:20], uint16(stdelf.EM_CUDA))
	binary.LittleEndian.PutUint32(buf[20:24], uint32(stdelf.EV_CURRENT))
	binary.LittleEndian.PutUint64(buf[40:48], shoff)
	binary.LittleEndian.PutUint32(buf[48:52], uint32(sm&0xff)<<8)
	binary.LittleEndian.PutUint16(buf[52:54], ehdrSize)
	binary.LittleEndian.PutUint16(buf[58:60], shdrSize)
	binary.LittleEndian.PutUint16(buf[60:62], 5)
	binary.LittleEndian.PutUint16(buf[62:64], 4)
	return buf
}
