package main

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/tools/go/analysis/analysistest"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func buildSyntheticCubin(t *testing.T, kernel string, paramSizes []int, sharedBytes, regCount int) []byte {
	t.Helper()

	type sec struct {
		name string
		typ  elf.SectionType
		data []byte
	}

	// Build .nv.info.<kernel> with EIATTR_KPARAM_INFO and EIATTR_CBANK_PARAM_SIZE.
	var nvinfoK bytes.Buffer
	offset := 0
	for ord, sz := range paramSizes {
		rec := make([]byte, 16)
		rec[0] = elfinspect.FormatSVal
		rec[1] = elfinspect.AttrKParamInfo
		binary.LittleEndian.PutUint16(rec[2:4], 12)
		binary.LittleEndian.PutUint16(rec[8:10], uint16(ord))
		binary.LittleEndian.PutUint16(rec[10:12], uint16(offset))
		binary.LittleEndian.PutUint32(rec[12:16], uint32(sz)<<18)
		nvinfoK.Write(rec)
		offset += sz
	}
	cbank := make([]byte, 4)
	cbank[0] = elfinspect.FormatHVal
	cbank[1] = elfinspect.AttrCBankParamSize
	binary.LittleEndian.PutUint16(cbank[2:4], uint16(offset))
	nvinfoK.Write(cbank)

	// Build .strtab and .symtab so .nv.info EIATTR_REGCOUNT resolves the kernel symbol.
	strtab := append([]byte{0}, append([]byte(kernel), 0)...)
	symtab := make([]byte, 2*24) // null symbol + kernel symbol
	binary.LittleEndian.PutUint32(symtab[24:28], 1)
	symtab[24+4] = byte(elf.STT_FUNC)

	var nvinfo bytes.Buffer
	regRec := make([]byte, 12)
	regRec[0] = elfinspect.FormatSVal
	regRec[1] = elfinspect.AttrRegCount
	binary.LittleEndian.PutUint16(regRec[2:4], 8)
	binary.LittleEndian.PutUint32(regRec[4:8], 1) // symbol index 1
	binary.LittleEndian.PutUint32(regRec[8:12], uint32(regCount))
	nvinfo.Write(regRec)

	secs := []sec{
		{typ: elf.SHT_NULL},
		{name: ".shstrtab", typ: elf.SHT_STRTAB},
		{name: ".strtab", typ: elf.SHT_STRTAB, data: strtab},
		{name: ".symtab", typ: elf.SHT_SYMTAB, data: symtab},
		{name: ".text." + kernel, typ: elf.SHT_PROGBITS, data: make([]byte, 16)},
		{name: ".nv.shared." + kernel, typ: elf.SHT_PROGBITS, data: make([]byte, sharedBytes)},
		{name: ".nv.info." + kernel, typ: elf.SHT_PROGBITS, data: nvinfoK.Bytes()},
		{name: ".nv.info", typ: elf.SHT_PROGBITS, data: nvinfo.Bytes()},
	}

	var shstr bytes.Buffer
	shstr.WriteByte(0)
	nameOff := make([]uint32, len(secs))
	for i := 1; i < len(secs); i++ {
		nameOff[i] = uint32(shstr.Len())
		shstr.WriteString(secs[i].name + "\x00")
	}
	secs[1].data = shstr.Bytes()

	b := make([]byte, 64)
	copy(b, elf.ELFMAG)
	b[elf.EI_CLASS] = byte(elf.ELFCLASS64)
	b[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
	b[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	b[elf.EI_OSABI] = 0x33
	b[elf.EI_ABIVERSION] = 7
	binary.LittleEndian.PutUint16(b[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(b[18:20], 190) // EM_CUDA
	binary.LittleEndian.PutUint32(b[20:24], 1)
	binary.LittleEndian.PutUint16(b[52:54], 64)
	binary.LittleEndian.PutUint16(b[58:60], 64)
	binary.LittleEndian.PutUint16(b[60:62], uint16(len(secs)))
	binary.LittleEndian.PutUint16(b[62:64], 1)

	off := make([]uint64, len(secs))
	for i := range secs {
		if len(secs[i].data) > 0 {
			off[i] = uint64(len(b))
			b = append(b, secs[i].data...)
		}
	}
	binary.LittleEndian.PutUint64(b[40:48], uint64(len(b)))
	for i, s := range secs {
		h := make([]byte, 64)
		binary.LittleEndian.PutUint32(h[0:4], nameOff[i])
		binary.LittleEndian.PutUint32(h[4:8], uint32(s.typ))
		binary.LittleEndian.PutUint64(h[24:32], off[i])
		binary.LittleEndian.PutUint64(h[32:40], uint64(len(s.data)))
		if s.typ == elf.SHT_SYMTAB {
			binary.LittleEndian.PutUint32(h[40:44], 2) // link -> .strtab
			binary.LittleEndian.PutUint64(h[56:64], 24)
		}
		binary.LittleEndian.PutUint64(h[48:56], 1)
		b = append(b, h...)
	}
	return b
}

func TestCubinABI_RealELFAndMutant(t *testing.T) {
	cubin := buildSyntheticCubin(t, "rmsnorm", []int{8, 8, 4}, 4096, 72)
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatalf("OpenCubin: %v", err)
	}
	defer ef.Close()
	kernels, err := elfinspect.Kernels(ef)
	if err != nil {
		t.Fatalf("Kernels: %v", err)
	}
	if len(kernels) != 1 {
		t.Fatalf("got %d kernels, want 1", len(kernels))
	}

	// Clean host launch: matches params, shared mem, and registers.
	clean := HostLaunchSpec{
		KernelName:     "rmsnorm",
		ParamSizes:     []int{8, 8, 4},
		ParamBytes:     20,
		SharedMemLimit: 4096,
		MaxRegs:        72,
	}
	if errs := CheckLaunchABI(clean, kernels[0]); len(errs) != 0 {
		t.Fatalf("clean spec reported unexpected mismatches: %v", errs)
	}

	// Mutant host launch: param #1 narrowed to 4B, smem limit lowered to 2048B, max regs lowered to 64.
	mutant := HostLaunchSpec{
		KernelName:     "rmsnorm",
		ParamSizes:     []int{8, 4, 4},
		SharedMemLimit: 2048,
		MaxRegs:        64,
	}
	errs := CheckLaunchABI(mutant, kernels[0])
	if len(errs) != 3 {
		t.Fatalf("mutant spec got %d mismatches %v, want 3 (param, smem, regcount)", len(errs), errs)
	}
	joined := strings.Join(errs, "\n")
	for _, want := range []string{"EIATTR_KPARAM_INFO", ".nv.shared.rmsnorm", "EIATTR_REGCOUNT"} {
		if !strings.Contains(joined, want) {
			t.Errorf("mismatches missing %q:\n%s", want, joined)
		}
	}

	// End-to-end analysistest against the generated cubin in a temp GOPATH.
	dir := t.TempDir()
	pkgDir := filepath.Join(dir, "src", "example.com", "abicheck")
	if err := os.MkdirAll(pkgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "rmsnorm.cubin"), cubin, 0o644); err != nil {
		t.Fatal(err)
	}
	src := `package abicheck

//cuda:cubin rmsnorm.cubin kernel=rmsnorm params=8,8,4 smem=4096 regs=72
func okLaunch() {}

//cuda:cubin rmsnorm.cubin kernel=rmsnorm params=8,4,4 smem=2048 regs=64 // want "EIATTR_KPARAM_INFO" "nv.shared.rmsnorm" "EIATTR_REGCOUNT"
func badLaunch() {}
`
	if err := os.WriteFile(filepath.Join(pkgDir, "launch.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	analysistest.Run(t, dir, cubinABIAnalyzer, "example.com/abicheck")
}
