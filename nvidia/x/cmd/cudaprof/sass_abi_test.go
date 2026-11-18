package main

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func syntheticCubinBytes(kernel string, paramSizes []int, sharedBytes, regCount int) []byte {
	type sec struct {
		name string
		typ  elf.SectionType
		data []byte
	}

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

	strtab := append([]byte{0}, append([]byte(kernel), 0)...)
	symtab := make([]byte, 2*24)
	binary.LittleEndian.PutUint32(symtab[24:28], 1)
	symtab[24+4] = byte(elf.STT_FUNC)

	var nvinfo bytes.Buffer
	regRec := make([]byte, 12)
	regRec[0] = elfinspect.FormatSVal
	regRec[1] = elfinspect.AttrRegCount
	binary.LittleEndian.PutUint16(regRec[2:4], 8)
	binary.LittleEndian.PutUint32(regRec[4:8], 1)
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
			binary.LittleEndian.PutUint32(h[40:44], 2)
			binary.LittleEndian.PutUint64(h[56:64], 24)
		}
		binary.LittleEndian.PutUint64(h[48:56], 1)
		b = append(b, h...)
	}
	return b
}

func buildTestCubin(t *testing.T, kernel string, paramSizes []int, sharedBytes, regCount int) string {
	t.Helper()
	b := syntheticCubinBytes(kernel, paramSizes, sharedBytes, regCount)
	cubinPath := filepath.Join(t.TempDir(), kernel+".cubin")
	if err := os.WriteFile(cubinPath, b, 0o600); err != nil {
		t.Fatal(err)
	}
	return cubinPath
}

func TestSASSABICommand(t *testing.T) {
	cubinPath := buildTestCubin(t, "rmsnorm", []int{8, 8, 4}, 4096, 72)

	// 1. Clean launch specification: passes.
	var out bytes.Buffer
	err := runSASSABICommand([]string{
		"-kernel", "rmsnorm",
		"-params", "8,8,4",
		"-smem", "4096",
		"-regs", "72",
		cubinPath,
	}, &out)
	if err != nil {
		t.Fatalf("runSASSABICommand clean failed: %v", err)
	}
	if !strings.Contains(out.String(), "PASS") {
		t.Errorf("expected PASS in table output:\n%s", out.String())
	}

	// 2. Mismatched launch specification: fails.
	out.Reset()
	err = runSASSABICommand([]string{
		"-kernel", "rmsnorm",
		"-params", "8,4,4",
		"-smem", "2048",
		"-regs", "64",
		cubinPath,
	}, &out)
	if err == nil {
		t.Error("expected runSASSABICommand to fail on mismatched parameters")
	}
	if !strings.Contains(out.String(), "FAIL") {
		t.Errorf("expected FAIL in table output:\n%s", out.String())
	}

	// 3. JSON output.
	out.Reset()
	_ = runSASSABICommand([]string{
		"-kernel", "rmsnorm",
		"-params", "8,8,4",
		"-json",
		cubinPath,
	}, &out)
	var reports []ABIKernelReport
	if err := json.Unmarshal(out.Bytes(), &reports); err != nil {
		t.Fatalf("failed to parse JSON ABI report: %v\n%s", err, out.String())
	}
	if len(reports) != 1 || reports[0].Kernel != "rmsnorm" || reports[0].Status != "PASS" {
		t.Errorf("unexpected ABI report: %+v", reports)
	}

	// 4. Missing argument.
	if err := runSASSABICommand([]string{}, &out); err == nil {
		t.Error("expected error for missing file argument")
	}
}

func ExampleCheckLaunchABI() {
	kernel := elfinspect.Kernel{
		Name:        "rmsnorm",
		Registers:   72,
		SharedBytes: 4096,
		ParamBytes:  20,
		Params: []elfinspect.Param{
			{Ordinal: 0, Offset: 0, Size: 8},
			{Ordinal: 1, Offset: 8, Size: 8},
			{Ordinal: 2, Offset: 16, Size: 4},
		},
	}

	clean := HostLaunchSpec{
		KernelName:     "rmsnorm",
		ParamSizes:     []int{8, 8, 4},
		SharedMemLimit: 4096,
		MaxRegs:        72,
	}
	fmt.Printf("clean mismatches: %d\n", len(CheckLaunchABI(clean, kernel)))

	bad := HostLaunchSpec{
		KernelName:     "rmsnorm",
		ParamSizes:     []int{8, 4, 4},
		SharedMemLimit: 2048,
		MaxRegs:        64,
	}
	for _, msg := range CheckLaunchABI(bad, kernel) {
		fmt.Println("FAIL:", msg)
	}
	// Output:
	// clean mismatches: 0
	// FAIL: kernel rmsnorm param #1: host size 4B != cubin EIATTR_KPARAM_INFO size 8B (offset 0x8)
	// FAIL: kernel rmsnorm: static .nv.shared.rmsnorm (4096B) exceeds host shared-memory limit (2048B)
	// FAIL: kernel rmsnorm: cubin EIATTR_REGCOUNT=72 exceeds host register limit 64
}
