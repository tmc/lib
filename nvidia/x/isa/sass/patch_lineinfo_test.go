package sass_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	cudalineinfo "github.com/tmc/lib/nvidia/x/isa/lineinfo"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func findLineinfoToolchain() (nvccPath, nvdisasmPath string, ok bool) {
	nvccPath = os.Getenv("NVCC")
	if nvccPath == "" {
		var err error
		nvccPath, err = exec.LookPath("nvcc")
		if err != nil {
			return "", "", false
		}
	}
	nvdisasmPath = os.Getenv("NVDISASM")
	if nvdisasmPath == "" {
		sibling := filepath.Join(filepath.Dir(nvccPath), cudasass.ToolName)
		if _, err := os.Stat(sibling); err == nil {
			nvdisasmPath = sibling
		} else {
			var err error
			nvdisasmPath, err = exec.LookPath(cudasass.ToolName)
			if err != nil {
				return "", "", false
			}
		}
	}
	return nvccPath, nvdisasmPath, true
}

func TestPatchCubinEntryExit_LineInfoPreserved(t *testing.T) {
	nvcc, nvdisasmPath, ok := findLineinfoToolchain()
	if !ok {
		testPatchCubinLineInfoFallback(t)
		return
	}

	dir := t.TempDir()

	src := `#line 10 "lineinfo_fixture.go"
extern "C" __global__ void lineinfo_k(int *out, int n) {
#line 11 "lineinfo_fixture.go"
    int i = threadIdx.x + blockIdx.x * blockDim.x;
#line 12 "lineinfo_fixture.go"
    if (i >= n) return;
#line 13 "lineinfo_fixture.go"
    out[i] = out[i] + 1;
#line 14 "lineinfo_fixture.go"
}
`
	cuPath := filepath.Join(dir, "fixture.cu")
	cubinPath := filepath.Join(dir, "fixture.cubin")
	ptxPath := filepath.Join(dir, "fixture.ptx")
	if err := os.WriteFile(cuPath, []byte(src), 0644); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	if out, err := exec.CommandContext(ctx, nvcc, "-arch=sm_121a", "-lineinfo", "-cubin", cuPath, "-o", cubinPath).CombinedOutput(); err != nil {
		t.Fatalf("nvcc -cubin: %v\n%s", err, out)
	}
	if out, err := exec.CommandContext(ctx, nvcc, "-arch=sm_121a", "-lineinfo", "-ptx", cuPath, "-o", ptxPath).CombinedOutput(); err != nil {
		t.Fatalf("nvcc -ptx: %v\n%s", err, out)
	}

	origCubin, err := os.ReadFile(cubinPath)
	if err != nil {
		t.Fatal(err)
	}
	ptxBytes, err := os.ReadFile(ptxPath)
	if err != nil {
		t.Fatal(err)
	}

	patchedCubin, err := cudasass.PatchCubinEntryExitWithConfig(origCubin, "lineinfo_k", cudasass.PatchConfig{
		RingPtr: 0x10002000,
		Mode:    cudasass.FlightModeEntryExit,
		Mask:    1,
	})
	if err != nil {
		t.Fatalf("PatchCubinEntryExitWithConfig: %v", err)
	}

	d := cudasass.Disassembler{Path: nvdisasmPath}
	opts := cudasass.Options{PrintCode: true, SourceLines: true}
	origRes, err := d.Disassemble(ctx, origCubin, opts)
	if err != nil {
		t.Fatalf("nvdisasm(orig): %v\n%s", err, origRes.Stderr)
	}
	patchedRes, err := d.Disassemble(ctx, patchedCubin, opts)
	if err != nil {
		t.Fatalf("nvdisasm(patched): %v\n%s", err, patchedRes.Stderr)
	}

	origDis, err := cudasass.Parse(bytes.NewReader(origRes.Stdout))
	if err != nil {
		t.Fatalf("cudasass.Parse(orig): %v", err)
	}
	patchedDis, err := cudasass.Parse(bytes.NewReader(patchedRes.Stdout))
	if err != nil {
		t.Fatalf("cudasass.Parse(patched): %v", err)
	}

	unit := cudalineinfo.Unit{
		Name: "lineinfo_fixture",
		LineMap: map[int]cudair.SourceLocation{
			10: {File: "lineinfo_fixture.go", Line: 10},
			11: {File: "lineinfo_fixture.go", Line: 11},
			12: {File: "lineinfo_fixture.go", Line: 12},
			13: {File: "lineinfo_fixture.go", Line: 13},
			14: {File: "lineinfo_fixture.go", Line: 14},
		},
	}
	origAttr := cudalineinfo.Attribute(unit, string(ptxBytes), origDis)
	patchedAttr := cudalineinfo.Attribute(unit, string(ptxBytes), patchedDis)

	origELF, err := elfinspect.OpenCubin(bytes.NewReader(origCubin))
	if err != nil {
		t.Fatalf("OpenCubin(orig): %v", err)
	}
	defer origELF.Close()
	origTextLen := origELF.Section(cudasass.TextSectionName("lineinfo_k")).Size

	// Verify .debug_line section survives the cave append intact.
	origDebugLine := origELF.Section(".debug_line")
	if origDebugLine == nil {
		t.Fatal("orig cubin missing .debug_line section")
	}
	origDebugData, err := origDebugLine.Data()
	if err != nil {
		t.Fatalf("read orig .debug_line: %v", err)
	}
	patchedELF, err := elfinspect.OpenCubin(bytes.NewReader(patchedCubin))
	if err != nil {
		t.Fatalf("OpenCubin(patched): %v", err)
	}
	defer patchedELF.Close()
	patchedDebugLine := patchedELF.Section(".debug_line")
	if patchedDebugLine == nil {
		t.Fatal("patched cubin missing .debug_line section")
	}
	patchedDebugData, err := patchedDebugLine.Data()
	if err != nil {
		t.Fatalf("read patched .debug_line: %v", err)
	}
	if !bytes.Equal(origDebugData, patchedDebugData) {
		t.Fatalf(".debug_line section mutated by cave append (orig=%d bytes, patched=%d bytes)", len(origDebugData), len(patchedDebugData))
	}

	// Every original instruction offset < origTextLen must map to the exact same Site before and after patching.
	origFn := origDis.Function("lineinfo_k")
	if origFn == nil {
		t.Fatal("missing lineinfo_k in orig disassembly")
	}
	checked := 0
	for _, inst := range origFn.Instructions {
		if inst.Address >= origTextLen {
			continue
		}
		wantSite, wantOK := origAttr.SiteAt("lineinfo_k", inst.Address)
		gotSite, gotOK := patchedAttr.SiteAt("lineinfo_k", inst.Address)
		if wantOK != gotOK || (wantOK && wantSite != gotSite) {
			t.Errorf("offset %#x lineinfo changed: orig=(%v,%v) patched=(%v,%v)", inst.Address, wantSite, wantOK, gotSite, gotOK)
		}
		checked++
	}
	if checked == 0 {
		t.Fatal("checked 0 original instructions for lineinfo preservation")
	}
	t.Logf("verified identical cudalineinfo attribution across %d original instructions (cave appended at %#x)", checked, origTextLen)
}

func testPatchCubinLineInfoFallback(t *testing.T) {
	t.Helper()
	origCubin := readRoundTripCubin(t)
	origELF, err := elfinspect.OpenCubin(bytes.NewReader(origCubin))
	if err != nil {
		t.Fatalf("OpenCubin(orig): %v", err)
	}
	defer origELF.Close()
	origTextSec := origELF.Section(cudasass.TextSectionName("intmix"))
	if origTextSec == nil {
		t.Fatalf("missing %s in orig cubin", cudasass.TextSectionName("intmix"))
	}
	origTextLen := origTextSec.Size

	patchedCubin, err := cudasass.PatchCubinEntryExitWithConfig(origCubin, "intmix", cudasass.PatchConfig{
		RingPtr: 0x10002000,
		Mode:    cudasass.FlightModeEntryExit,
		Mask:    1,
	})
	if err != nil {
		t.Fatalf("PatchCubinEntryExitWithConfig: %v", err)
	}

	patchedELF, err := elfinspect.OpenCubin(bytes.NewReader(patchedCubin))
	if err != nil {
		t.Fatalf("OpenCubin(patched): %v", err)
	}
	defer patchedELF.Close()

	// 1. Text section was extended with the cave.
	patchedTextSec := patchedELF.Section(cudasass.TextSectionName("intmix"))
	if patchedTextSec == nil {
		t.Fatalf("missing %s in patched cubin", cudasass.TextSectionName("intmix"))
	}
	if patchedTextSec.Size <= origTextLen {
		t.Fatalf("patched text size %#x <= orig text size %#x", patchedTextSec.Size, origTextLen)
	}

	// 2. Original constant sections remain identical.
	for _, name := range []string{".nv.constant0.intmix"} {
		oSec := origELF.Section(name)
		pSec := patchedELF.Section(name)
		if oSec != nil && pSec != nil {
			oData, _ := oSec.Data()
			pData, _ := pSec.Data()
			if !bytes.Equal(oData, pData) {
				t.Errorf("section %s modified unexpectedly", name)
			}
		}
	}

	// 3. Any debug sections (.debug_*) present must be preserved identically.
	for _, sec := range origELF.Sections {
		if strings.HasPrefix(sec.Name, ".debug_") {
			pSec := patchedELF.Section(sec.Name)
			if pSec == nil {
				t.Errorf("debug section %s missing in patched cubin", sec.Name)
				continue
			}
			oData, _ := sec.Data()
			pData, _ := pSec.Data()
			if sec.Name == ".debug_frame" {
				// The kernel's frame entry spans the grown text.
				oData = frameRangeFixed(oData, pData, origTextLen, patchedTextSec.Size)
			}
			if !bytes.Equal(oData, pData) {
				t.Errorf("debug section %s modified in patched cubin", sec.Name)
			}
		}
	}
	t.Logf("verified fallback lineinfo/ELF section preservation on embedded cubin fixture (origTextLen=%#x patchedTextLen=%#x)", origTextLen, patchedTextSec.Size)
}

// frameRangeFixed returns orig with each 8-byte little-endian value equal
// to oldLen replaced by newLen where patched holds newLen, the one change
// patching makes to .debug_frame: the address range of the kernel's FDE.
func frameRangeFixed(orig, patched []byte, oldLen, newLen uint64) []byte {
	if len(orig) != len(patched) {
		return orig
	}
	out := bytes.Clone(orig)
	for i := 0; i+8 <= len(out); i++ {
		if binary.LittleEndian.Uint64(out[i:]) == oldLen && binary.LittleEndian.Uint64(patched[i:]) == newLen {
			binary.LittleEndian.PutUint64(out[i:], newLen)
		}
	}
	return out
}
