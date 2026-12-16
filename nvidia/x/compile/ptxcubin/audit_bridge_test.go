package ptxcubin

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

var (
	sm120TableOnce sync.Once
	sm120TableDir  string
	sm120TableErr  error
)

func TestMain(m *testing.M) {
	code := m.Run()
	if sm120TableDir != "" {
		_ = os.RemoveAll(sm120TableDir)
	}
	os.Exit(code)
}

// ensureSM120ISATable ensures native SM120 ISA decoding is available for tests
// that check positive native paths. When tables are not compiled into the
// binary, it generates a disposable binary cache table in os.TempDir() from
// the local sassgen cache if available.
func ensureSM120ISATable(t *testing.T) {
	t.Helper()
	if _, _, err := sass.ISATableDigest("sm_121a"); err == nil {
		return
	}
	sm120TableOnce.Do(func() {
		home, err := os.UserHomeDir()
		if err != nil {
			sm120TableErr = err
			return
		}
		cacheDir := filepath.Join(home, "go", "src", "github.com", "tmc", "sassgen", "cache", "13.5")
		if _, err := os.Stat(filepath.Join(cacheDir, "manifest.json")); err != nil {
			sm120TableErr = err
			return
		}
		dir, err := os.MkdirTemp("", "ptxcubin-sm120-isa-*")
		if err != nil {
			sm120TableErr = err
			return
		}
		cmd := exec.Command("go", "run", "../../isa/sass/internal/gensasstables", "-cache", cacheDir, "-out", dir, "-targets", "SM120", "-format", "bin")
		if out, err := cmd.CombinedOutput(); err != nil {
			_ = os.RemoveAll(dir)
			sm120TableErr = fmt.Errorf("gensasstables failed: %w\n%s", err, out)
			return
		}
		sm120TableDir = dir
	})
	if sm120TableErr != nil || sm120TableDir == "" {
		t.Skipf("native SM120 ISA table unavailable: %v", sm120TableErr)
	}
	t.Setenv("CUDA_SASS_ISA_DIR", sm120TableDir)
}

func readHexFixture(t *testing.T, rel string) []byte {
	t.Helper()
	raw, err := os.ReadFile(rel)
	if err != nil {
		t.Fatalf("read fixture %s: %v", rel, err)
	}
	clean := strings.Map(func(r rune) rune {
		if r == ' ' || r == '\t' || r == '\n' || r == '\r' {
			return -1
		}
		return r
	}, string(raw))
	b, err := hex.DecodeString(clean)
	if err != nil {
		t.Fatalf("decode hex fixture %s: %v", rel, err)
	}
	return b
}

// extractTextSection extracts the raw SASS bytes of .text.<name> from a real CUBIN.
func extractTextSection(t *testing.T, cubin []byte, name string) []byte {
	t.Helper()
	f, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatalf("OpenCubin: %v", err)
	}
	defer f.Close()
	sec := f.Section(".text." + name)
	if sec == nil {
		t.Fatalf("missing .text.%s section", name)
	}
	b, err := sec.Data()
	if err != nil {
		t.Fatalf("read .text.%s: %v", name, err)
	}
	return b
}

// buildSyntheticTileIRASCubin builds a minimal valid 64-bit CUDA ELF (ABI 8,
// sm_121) with non-zero SM121 SASS text bytes, .note.nv.tkinfo (--gpu-name sm_121),
// .nv.info (EIATTR_REGCOUNT), and .nv.info.<symbol> (EIATTR_KPARAM_INFO + optional
// EIATTR_REQNTID).
func buildSyntheticTileIRASCubin(t *testing.T, symbol string, text []byte, paramSizes []uint32, reqNTID [3]uint32, includeReqNTID bool) []byte {
	t.Helper()
	le := binary.LittleEndian

	// Build .strtab: \x00 + symbol + \x00
	strtab := append([]byte{0}, []byte(symbol)...)
	strtab = append(strtab, 0)
	symNameOff := uint32(1)

	// Build .note.nv.tkinfo with tool="tileiras", options="--gpu-name sm_121".
	tkinfo := buildTKInfoNote("tileiras", "--gpu-name sm_121 --opt-level 3")

	// Build .nv.info: EIATTR_REGCOUNT (FormatSVal=4, Attr=0x2f, size=8, symIdx=1, regs=16)
	var nvinfo []byte
	nvinfo = append(nvinfo, elfinspect.FormatSVal, elfinspect.AttrRegCount, 8, 0)
	nvinfo = le.AppendUint32(nvinfo, 1)  // symbol index 1 in .symtab
	nvinfo = le.AppendUint32(nvinfo, 16) // 16 registers

	// Build .nv.info.<symbol>: EIATTR_KPARAM_INFO + optional EIATTR_REQNTID.
	var knvinfo []byte
	var off uint32
	for ord, sz := range paramSizes {
		// EIATTR_KPARAM_INFO payload is 12 bytes:
		// index(u32), ordinal(u16), offset(u16), logAlign/space/size(u32: size in bits 18..31)
		knvinfo = append(knvinfo, elfinspect.FormatSVal, elfinspect.AttrKParamInfo, 12, 0)
		knvinfo = le.AppendUint32(knvinfo, 0)
		knvinfo = le.AppendUint16(knvinfo, uint16(ord))
		knvinfo = le.AppendUint16(knvinfo, uint16(off))
		knvinfo = le.AppendUint32(knvinfo, (sz&0x3fff)<<18)
		off += sz
	}
	if includeReqNTID {
		knvinfo = append(knvinfo, elfinspect.FormatSVal, elfinspect.AttrReqNTID, 12, 0)
		knvinfo = le.AppendUint32(knvinfo, reqNTID[0])
		knvinfo = le.AppendUint32(knvinfo, reqNTID[1])
		knvinfo = le.AppendUint32(knvinfo, reqNTID[2])
	}
	// EIATTR_CBANK_PARAM_SIZE (FormatHVal) and EIATTR_PARAM_CBANK (FormatSVal, sm_100+ bank offset 0x380).
	knvinfo = append(knvinfo, elfinspect.FormatHVal, elfinspect.AttrCBankParamSize)
	knvinfo = le.AppendUint16(knvinfo, uint16(off))
	knvinfo = append(knvinfo, elfinspect.FormatSVal, elfinspect.AttrParamCBank, 8, 0)
	knvinfo = le.AppendUint32(knvinfo, 0)
	knvinfo = le.AppendUint16(knvinfo, 0x380)
	knvinfo = le.AppendUint16(knvinfo, uint16(off))

	// Section order:
	// 0: NULL
	// 1: .shstrtab
	// 2: .strtab
	// 3: .symtab
	// 4: .note.nv.tkinfo
	// 5: .nv.info
	// 6: .nv.info.<symbol>
	// 7: .text.<symbol>
	const (
		secShstrtab = 1
		secStrtab   = 2
		secSymtab   = 3
		secTKInfo   = 4
		secNVInfo   = 5
		secKNVInfo  = 6
		secText     = 7
	)

	// Build .symtab: null sym + FUNC sym for symbol in secText.
	var symtab bytes.Buffer
	_ = binary.Write(&symtab, le, elf.Sym64{})
	_ = binary.Write(&symtab, le, elf.Sym64{
		Name:  symNameOff,
		Info:  elf.ST_INFO(elf.STB_GLOBAL, elf.STT_FUNC),
		Shndx: secText,
		Value: 0,
		Size:  uint64(len(text)),
	})

	secNames := []string{
		"",
		".shstrtab",
		".strtab",
		".symtab",
		".note.nv.tkinfo",
		".nv.info",
		".nv.info." + symbol,
		".text." + symbol,
	}
	var shstrtab []byte
	nameOff := make([]uint32, len(secNames))
	shstrtab = append(shstrtab, 0)
	for i := 1; i < len(secNames); i++ {
		nameOff[i] = uint32(len(shstrtab))
		shstrtab = append(shstrtab, []byte(secNames[i])...)
		shstrtab = append(shstrtab, 0)
	}

	type secSpec struct {
		name    uint32
		typ     elf.SectionType
		flags   elf.SectionFlag
		link    uint32
		info    uint32
		align   uint64
		entsize uint64
		data    []byte
	}
	specs := []secSpec{
		{}, // NULL
		{name: nameOff[secShstrtab], typ: elf.SHT_STRTAB, align: 1, data: shstrtab},
		{name: nameOff[secStrtab], typ: elf.SHT_STRTAB, align: 1, data: strtab},
		{name: nameOff[secSymtab], typ: elf.SHT_SYMTAB, link: secStrtab, info: 1, align: 8, entsize: 24, data: symtab.Bytes()},
		{name: nameOff[secTKInfo], typ: elf.SHT_NOTE, align: 4, data: tkinfo},
		{name: nameOff[secNVInfo], typ: elf.SectionType(0x70000000), link: secSymtab, align: 4, data: nvinfo},
		{name: nameOff[secKNVInfo], typ: elf.SectionType(0x70000000), link: secSymtab, info: secText, align: 4, data: knvinfo},
		{name: nameOff[secText], typ: elf.SHT_PROGBITS, flags: elf.SHF_ALLOC | elf.SHF_EXECINSTR, link: secSymtab, info: 1, align: 128, data: text},
	}

	var buf bytes.Buffer
	const ehdrSize = 64
	buf.Write(make([]byte, ehdrSize))

	shdrs := make([]elf.Section64, len(specs))
	for i := 1; i < len(specs); i++ {
		sp := specs[i]
		if sp.align > 1 {
			for buf.Len()%int(sp.align) != 0 {
				buf.WriteByte(0)
			}
		}
		off := uint64(buf.Len())
		buf.Write(sp.data)
		shdrs[i] = elf.Section64{
			Name:      sp.name,
			Type:      uint32(sp.typ),
			Flags:     uint64(sp.flags),
			Off:       off,
			Size:      uint64(len(sp.data)),
			Link:      sp.link,
			Info:      sp.info,
			Addralign: sp.align,
			Entsize:   sp.entsize,
		}
	}
	for buf.Len()%8 != 0 {
		buf.WriteByte(0)
	}
	shoff := uint64(buf.Len())
	for _, sh := range shdrs {
		_ = binary.Write(&buf, le, sh)
	}

	// Write ELF64 header: EM_CUDA, OSABI=0x33, ABIVERSION=8, e_flags SM121 in bits 8..15.
	var hdr elf.Header64
	copy(hdr.Ident[:], elf.ELFMAG)
	hdr.Ident[elf.EI_CLASS] = byte(elf.ELFCLASS64)
	hdr.Ident[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
	hdr.Ident[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	hdr.Ident[elf.EI_OSABI] = 0x33
	hdr.Ident[elf.EI_ABIVERSION] = 8
	hdr.Type = uint16(elf.ET_EXEC)
	hdr.Machine = uint16(elf.EM_CUDA)
	hdr.Version = uint32(elf.EV_CURRENT)
	hdr.Shoff = shoff
	hdr.Flags = uint32(121) << 8
	hdr.Ehsize = ehdrSize
	hdr.Shentsize = 64
	hdr.Shnum = uint16(len(shdrs))
	hdr.Shstrndx = secShstrtab

	out := buf.Bytes()
	var hbuf bytes.Buffer
	_ = binary.Write(&hbuf, le, hdr)
	copy(out[:ehdrSize], hbuf.Bytes())
	return out
}

func buildTKInfoNote(tool, options string) []byte {
	le := binary.LittleEndian
	// Descriptor layout: 6 uint32 header fields (version=2, reserved=0,
	// toolNameOff, toolVersionOff, reserved=0, toolOptionsOff) followed by
	// a NUL-terminated string blob.
	var blob []byte
	addStr := func(s string) uint32 {
		off := uint32(len(blob))
		blob = append(blob, []byte(s)...)
		blob = append(blob, 0)
		return off
	}
	toolOff := addStr(tool)
	verOff := addStr("13.5")
	optOff := addStr(options)

	var desc []byte
	desc = le.AppendUint32(desc, 2) // version
	desc = le.AppendUint32(desc, 0) // field 1
	desc = le.AppendUint32(desc, toolOff)
	desc = le.AppendUint32(desc, verOff)
	desc = le.AppendUint32(desc, 0) // field 4
	desc = le.AppendUint32(desc, optOff)
	desc = append(desc, blob...)

	name := append([]byte("NVIDIA Corp"), 0)
	var note []byte
	note = le.AppendUint32(note, uint32(len(name)))
	note = le.AppendUint32(note, uint32(len(desc)))
	note = le.AppendUint32(note, 2000) // tkinfoType
	note = append(note, name...)
	for len(note)%4 != 0 {
		note = append(note, 0)
	}
	note = append(note, desc...)
	for len(note)%4 != 0 {
		note = append(note, 0)
	}
	return note
}

func TestAuditFinalCUBIN_PositiveControls(t *testing.T) {
	ensureSM120ISATable(t)

	ptxasCubin := readHexFixture(t, "../../host/elf/testdata/cuobjdump/reqntid_sm121a.cubin.hex")
	ptxasSHA := fmt.Sprintf("%x", sha256.Sum256(ptxasCubin))

	t.Run("real sm_121a ptxas fixture", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			ExpectedSHA256:  ptxasSHA,
			CompilerFlags:   []string{"-arch=sm_121a"},
			Entries: []EntryLaunchSpec{{
				Symbol:         "fixed",
				Grid:           [3]uint32{4, 1, 1},
				Block:          [3]uint32{128, 2, 1},
				ParamSizes:     []uint32{8, 4},
				ParamOffsets:   []uint32{0, 8},
				RequireReqNTID: true,
				Origin:         OriginNVRTC,
			}},
		})
		if err != nil {
			t.Fatalf("AuditFinalCUBIN failed: %v\nreceipt=%+v", err, rec)
		}
		if !rec.OK || rec.Verdict != OutcomePass {
			t.Fatalf("got OK=%v Verdict=%q, want true/PASS", rec.OK, rec.Verdict)
		}
		if rec.CubinSHA256 != ptxasSHA || rec.BinaryTarget != "sm_121a" || rec.DecoderBackend != BackendNativeSASS || rec.ISATableDigest == "" {
			t.Fatalf("unexpected provenance: sha=%s target=%s backend=%s isa=%s",
				rec.CubinSHA256, rec.BinaryTarget, rec.DecoderBackend, rec.ISATableDigest)
		}
		if rec.RequestedCount == 0 || rec.RequestedCount != rec.CheckedCount || rec.FailedCount != 0 || rec.UnavailableCount != 0 || rec.UnsupportedCount != 0 {
			t.Fatalf("unexpected counts: req=%d chk=%d fail=%d unavail=%d unsup=%d",
				rec.RequestedCount, rec.CheckedCount, rec.FailedCount, rec.UnavailableCount, rec.UnsupportedCount)
		}
		if len(rec.Entries) != 1 || rec.Entries[0].RecommendedBlock != [3]uint32{128, 2, 1} || rec.Entries[0].Instructions == 0 {
			t.Fatalf("unexpected entry receipt: %+v", rec.Entries)
		}
		// Verify receipt marshals cleanly to JSON.
		raw, err := json.Marshal(rec)
		if err != nil || !strings.Contains(string(raw), `"verdict":"PASS"`) {
			t.Fatalf("json.Marshal(receipt) failed: err=%v raw=%s", err, raw)
		}
	})

	t.Run("synthetic non-zero-text sm_121 tileiras cubin with ReqNTID", func(t *testing.T) {
		realSASS := extractTextSection(t, ptxasCubin, "fixed")
		tileCubin := buildSyntheticTileIRASCubin(t, "tile_residual", realSASS, []uint32{8, 4}, [3]uint32{128, 1, 1}, true)
		tileSHA := fmt.Sprintf("%x", sha256.Sum256(tileCubin))

		rec, err := AuditFinalCUBIN(tileCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			ExpectedSHA256:  tileSHA,
			CompilerFlags:   []string{"--gpu-name=sm_121", "--opt-level=3"},
			Entries: []EntryLaunchSpec{{
				Symbol:         "tile_residual",
				Grid:           [3]uint32{2, 1, 1},
				ParamSizes:     []uint32{8, 4},
				ParamOffsets:   []uint32{0, 8},
				RequireReqNTID: true,
				Origin:         OriginTileIRAS,
			}},
		})
		if err != nil {
			t.Fatalf("AuditFinalCUBIN(tileiras) failed: %v\ndiags=%v", err, rec.Diagnostics)
		}
		if !rec.OK || rec.RequestedTarget != "sm_121a" || rec.CompilerTarget != "sm_121" || rec.BinaryTarget != "sm_121" {
			t.Fatalf("unexpected tileiras provenance: ok=%v req=%s comp=%s bin=%s",
				rec.OK, rec.RequestedTarget, rec.CompilerTarget, rec.BinaryTarget)
		}
		if rec.Entries[0].RecommendedBlock != [3]uint32{128, 1, 1} || rec.Entries[0].ReqNTID != [3]uint32{128, 1, 1} {
			t.Fatalf("unexpected ReqNTID/RecommendedBlock: %+v", rec.Entries[0])
		}
	})
}

func TestAuditFinalCUBIN_NegativeControls(t *testing.T) {
	ptxasCubin := readHexFixture(t, "../../host/elf/testdata/cuobjdump/reqntid_sm121a.cubin.hex")
	ptxasSHA := fmt.Sprintf("%x", sha256.Sum256(ptxasCubin))
	realSASS := extractTextSection(t, ptxasCubin, "fixed")

	t.Run("1_missing_ISA_table_fails_closed", func(t *testing.T) {
		t.Setenv("CUDA_SASS_ISA_DIR", "off")
		// If ISA tables are compiled into the binary, test an unsupported SM instead
		// so this test works in both release and compiled-table builds.
		target := "sm_121a"
		if _, _, err := sass.ISATableDigest(target); err == nil {
			t.Skip("ISA tables are compiled into this binary; CUDA_SASS_ISA_DIR=off cannot disable compiled tables")
		}
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: target,
			Entries: []EntryLaunchSpec{{
				Symbol:     "fixed",
				Grid:       [3]uint32{1, 1, 1},
				Block:      [3]uint32{128, 2, 1},
				ParamSizes: []uint32{8, 4},
				Origin:     OriginNVRTC,
			}},
		})
		if err == nil || rec.OK || rec.Verdict != OutcomeFail || rec.DecoderBackend != BackendUnavailable || rec.UnavailableCount == 0 {
			t.Fatalf("expected fail-closed missing ISA table, got ok=%v backend=%s unavail=%d err=%v",
				rec.OK, rec.DecoderBackend, rec.UnavailableCount, err)
		}
		if !errors.Is(err, sass.ErrNoISATables) {
			t.Fatalf("err = %v, want wrapping sass.ErrNoISATables", err)
		}
	})

	// Remaining negative controls exercise full native decode + cubincheck.
	ensureSM120ISATable(t)

	t.Run("2a_wrong_target_fails_closed", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: "sm_90a",
			Entries: []EntryLaunchSpec{{
				Symbol:     "fixed",
				Grid:       [3]uint32{1, 1, 1},
				Block:      [3]uint32{128, 2, 1},
				ParamSizes: []uint32{8, 4},
				Origin:     OriginNVRTC,
			}},
		})
		if err == nil || rec.OK || !strings.Contains(err.Error(), "wrong target") {
			t.Fatalf("expected wrong target failure, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("2b_wrong_suffix_fails_closed", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121f",
			Entries: []EntryLaunchSpec{{
				Symbol:     "fixed",
				Grid:       [3]uint32{1, 1, 1},
				Block:      [3]uint32{128, 2, 1},
				ParamSizes: []uint32{8, 4},
				Origin:     OriginNVRTC,
			}},
		})
		if err == nil || rec.OK || !strings.Contains(err.Error(), "wrong target suffix") {
			t.Fatalf("expected wrong target suffix failure, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("3_mutated_cubin_bytes_fails_closed", func(t *testing.T) {
		mutated := append([]byte(nil), ptxasCubin...)
		mutated[len(mutated)-1] ^= 0xff
		rec, err := AuditFinalCUBIN(mutated, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			ExpectedSHA256:  ptxasSHA,
			Entries: []EntryLaunchSpec{{
				Symbol:     "fixed",
				Grid:       [3]uint32{1, 1, 1},
				Block:      [3]uint32{128, 2, 1},
				ParamSizes: []uint32{8, 4},
				Origin:     OriginNVRTC,
			}},
		})
		if err == nil || rec.OK || !strings.Contains(err.Error(), "sha256 mismatch") {
			t.Fatalf("expected sha256 mismatch, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("4_missing_entry_symbol_fails_closed", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			Entries: []EntryLaunchSpec{{
				Symbol:     "missing_kernel",
				Grid:       [3]uint32{1, 1, 1},
				Block:      [3]uint32{128, 2, 1},
				ParamSizes: []uint32{8, 4},
				Origin:     OriginNVRTC,
			}},
		})
		if err == nil || rec.OK || rec.Entries[0].Found {
			t.Fatalf("expected missing symbol failure, got ok=%v found=%v err=%v", rec.OK, rec.Entries[0].Found, err)
		}
	})

	t.Run("5_wrong_scalar_ABI_8_8_Failed1_Unavailable0_MUST_FAIL", func(t *testing.T) {
		// Regression test for the Unavailable==0 fail-open bug:
		// reqntid_sm121a.cubin.hex has ABI [8, 4]; passing [8, 8] gives
		// cubincheck abi={Requested:1 Checked:1 Unavailable:0 Failed:1}.
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			Entries: []EntryLaunchSpec{{
				Symbol:     "fixed",
				Grid:       [3]uint32{1, 1, 1},
				Block:      [3]uint32{128, 2, 1},
				ParamSizes: []uint32{8, 8},
				Origin:     OriginNVRTC,
			}},
		})
		if err == nil || rec.OK || rec.Verdict != OutcomeFail {
			t.Fatalf("expected [8,8] ABI mismatch to fail closed, got ok=%v verdict=%s err=%v", rec.OK, rec.Verdict, err)
		}
		var abiOutcome *CheckOutcome
		for i := range rec.Outcomes {
			if rec.Outcomes[i].Name == "abi" {
				abiOutcome = &rec.Outcomes[i]
				break
			}
		}
		if abiOutcome == nil || abiOutcome.Failed != 1 || abiOutcome.Unavailable != 0 || abiOutcome.Status != OutcomeFail {
			t.Fatalf("abi outcome = %+v, want Failed=1 Unavailable=0 Status=FAIL", abiOutcome)
		}
	})

	t.Run("6a_missing_ReqNTID_on_tileiras_fails_closed", func(t *testing.T) {
		noReqCubin := buildSyntheticTileIRASCubin(t, "tile_no_req", realSASS, []uint32{8, 4}, [3]uint32{}, false)
		rec, err := AuditFinalCUBIN(noReqCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			Entries: []EntryLaunchSpec{{
				Symbol:         "tile_no_req",
				Grid:           [3]uint32{2, 1, 1},
				ParamSizes:     []uint32{8, 4},
				RequireReqNTID: true,
				Origin:         OriginTileIRAS,
			}},
		})
		if err == nil || rec.OK || !strings.Contains(err.Error(), "REQNTID") {
			t.Fatalf("expected missing ReqNTID failure, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("6b_mismatched_ReqNTID_on_tileiras_fails_closed", func(t *testing.T) {
		tileCubin := buildSyntheticTileIRASCubin(t, "tile_residual", realSASS, []uint32{8, 4}, [3]uint32{128, 1, 1}, true)
		rec, err := AuditFinalCUBIN(tileCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			Entries: []EntryLaunchSpec{{
				Symbol:         "tile_residual",
				Grid:           [3]uint32{2, 1, 1},
				Block:          [3]uint32{64, 1, 1},
				ParamSizes:     []uint32{8, 4},
				RequireReqNTID: true,
				Origin:         OriginTileIRAS,
			}},
		})
		if err == nil || rec.OK || !strings.Contains(err.Error(), "disagrees with ELF ReqNTID") {
			t.Fatalf("expected mismatched ReqNTID failure, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("7a_empty_entries_fails_closed", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
		})
		if err == nil || rec.OK {
			t.Fatalf("expected empty entries failure, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("7b_zero_grid_insufficient_launch_facts_fails_closed", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			Entries: []EntryLaunchSpec{{
				Symbol:     "fixed",
				Grid:       [3]uint32{0, 1, 1},
				Block:      [3]uint32{128, 2, 1},
				ParamSizes: []uint32{8, 4},
			}},
		})
		if err == nil || rec.OK || !strings.Contains(err.Error(), "zero grid") {
			t.Fatalf("expected zero grid failure, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("7c_zero_block_without_RequireReqNTID_fails_closed", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			Entries: []EntryLaunchSpec{{
				Symbol:     "fixed",
				Grid:       [3]uint32{1, 1, 1},
				Block:      [3]uint32{0, 0, 0},
				ParamSizes: []uint32{8, 4},
			}},
		})
		if err == nil || rec.OK || !strings.Contains(err.Error(), "zero block") {
			t.Fatalf("expected zero block failure, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("8_unsupported_checks_recorded_and_never_promoted_to_pass", func(t *testing.T) {
		checks := append(DefaultFinalCUBINChecks(), "cublaslt", "metal-residual", "ptx-analysis")
		rec, err := AuditFinalCUBIN(ptxasCubin, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			Checks:          checks,
			Entries: []EntryLaunchSpec{{
				Symbol:     "fixed",
				Grid:       [3]uint32{1, 1, 1},
				Block:      [3]uint32{128, 2, 1},
				ParamSizes: []uint32{8, 4},
				Origin:     OriginNVRTC,
			}},
		})
		if err == nil || rec.OK || rec.Verdict != OutcomeFail {
			t.Fatalf("expected unsupported checks to fail closed, got ok=%v verdict=%s err=%v", rec.OK, rec.Verdict, err)
		}
		if len(rec.UnsupportedChecks) != 3 || rec.UnsupportedCount != 3 {
			t.Fatalf("UnsupportedChecks=%+v UnsupportedCount=%d, want 3", rec.UnsupportedChecks, rec.UnsupportedCount)
		}
		scopes := map[string]bool{}
		for _, u := range rec.UnsupportedChecks {
			scopes[u.Scope] = true
		}
		for _, want := range []string{"cublaslt", "metal", "ptx"} {
			if !scopes[want] {
				t.Errorf("missing unsupported scope %q in %+v", want, rec.UnsupportedChecks)
			}
		}
	})
}

// TestAuditFinalCUBIN_RealGB10Artifacts validates the real GB10 CUBINs captured
// under ~/tmp/ds4-cudabind/20261216-mixed/cubins/ when present locally (read-only).
func TestAuditFinalCUBIN_RealGB10Artifacts(t *testing.T) {
	home, err := os.UserHomeDir()
	if err != nil {
		t.Skip("no home dir")
	}
	dir := filepath.Join(home, "tmp", "ds4-cudabind", "20261216-mixed", "cubins")
	if _, err := os.Stat(filepath.Join(dir, "native.cubin")); err != nil {
		t.Skipf("local GB10 cubins not present at %s", dir)
	}
	ensureSM120ISATable(t)

	nativeBytes, err := os.ReadFile(filepath.Join(dir, "native.cubin"))
	if err != nil {
		t.Fatal(err)
	}
	addBytes, err := os.ReadFile(filepath.Join(dir, "add.cubin"))
	if err != nil {
		t.Fatal(err)
	}
	staleBytes, err := os.ReadFile(filepath.Join(dir, "stale.cubin"))
	if err != nil {
		t.Fatal(err)
	}

	const (
		wantNativeSHA = "72dc9521d6ed5e90fef529dad58b22fae55db299288cac57566b7665c77c0b88"
		wantAddSHA    = "20e89c29cf114e1ab9ad7529c67c7a91b8c911a97cc0353a19909add0ce41187"
		wantStaleSHA  = "16155502221670629d84880d6fc8bddd27d431a788033862fb081b64d062d940"
	)

	t.Run("native.cubin_pass", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(nativeBytes, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			ExpectedSHA256:  wantNativeSHA,
			Entries: []EntryLaunchSpec{
				{Symbol: "project", Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}, ParamSizes: []uint32{8, 8, 8}, Origin: OriginNVRTC},
				{Symbol: "consume", Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}, ParamSizes: []uint32{8, 8}, Origin: OriginNVRTC},
			},
		})
		if err != nil || !rec.OK {
			t.Fatalf("native.cubin audit failed: err=%v diags=%v", err, rec.Diagnostics)
		}
	})

	t.Run("stable_cold_native.cubin_pass", func(t *testing.T) {
		const wantStableSHA = "446bf5b9e3f0ed580add5fb0d9d31a592365db5f4ceccbeb8447c3ccb2cc2efa"
		stablePath := filepath.Join(home, "tmp", "ds4-cudabind", "20261216-mixed", "gb10-run-yRcjMPer", "native.cubin")
		stableBytes, err := os.ReadFile(stablePath)
		if err != nil {
			t.Skipf("stable cold native.cubin not present at %s", stablePath)
		}
		rec, err := AuditFinalCUBIN(stableBytes, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			ExpectedSHA256:  wantStableSHA,
			Entries: []EntryLaunchSpec{
				{Symbol: "project", Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}, ParamSizes: []uint32{8, 8, 8}, Origin: OriginNVRTC},
				{Symbol: "consume", Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}, ParamSizes: []uint32{8, 8}, Origin: OriginNVRTC},
			},
		})
		if err != nil || !rec.OK {
			t.Fatalf("stable cold native.cubin audit failed: err=%v diags=%v", err, rec.Diagnostics)
		}
	})

	t.Run("add.cubin_pass", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(addBytes, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			ExpectedSHA256:  wantAddSHA,
			Entries: []EntryLaunchSpec{{
				Symbol:         "Add",
				Grid:           [3]uint32{2, 1, 1},
				ParamSizes:     []uint32{8, 8, 8, 8, 8, 8},
				RequireReqNTID: true,
				Origin:         OriginTileIRAS,
			}},
		})
		if err != nil || !rec.OK || rec.Entries[0].ReqNTID != [3]uint32{128, 1, 1} {
			t.Fatalf("add.cubin audit failed: ok=%v reqntid=%v err=%v diags=%v", rec.OK, rec.Entries[0].ReqNTID, err, rec.Diagnostics)
		}
	})

	t.Run("stale.cubin_pass_own_digest", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(staleBytes, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			ExpectedSHA256:  wantStaleSHA,
			Entries: []EntryLaunchSpec{{
				Symbol:         "Add",
				Grid:           [3]uint32{2, 1, 1},
				ParamSizes:     []uint32{8, 8, 8, 8, 8, 8},
				RequireReqNTID: true,
				Origin:         OriginTileIRAS,
			}},
		})
		if err != nil || !rec.OK || rec.Entries[0].ReqNTID != [3]uint32{128, 1, 1} {
			t.Fatalf("stale.cubin audit failed: ok=%v reqntid=%v err=%v diags=%v", rec.OK, rec.Entries[0].ReqNTID, err, rec.Diagnostics)
		}
	})

	t.Run("stale_vs_add_digest_mismatch", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(staleBytes, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			ExpectedSHA256:  wantAddSHA,
			Entries: []EntryLaunchSpec{{
				Symbol:         "Add",
				Grid:           [3]uint32{2, 1, 1},
				ParamSizes:     []uint32{8, 8, 8, 8, 8, 8},
				RequireReqNTID: true,
				Origin:         OriginTileIRAS,
			}},
		})
		if err == nil || rec.OK || !strings.Contains(err.Error(), "sha256 mismatch") {
			t.Fatalf("expected stale-vs-add digest mismatch, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("native_project_wrong_ABI_8_8", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(nativeBytes, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			Entries: []EntryLaunchSpec{
				{Symbol: "project", Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}, ParamSizes: []uint32{8, 8}, Origin: OriginNVRTC},
				{Symbol: "consume", Grid: [3]uint32{4, 1, 1}, Block: [3]uint32{128, 1, 1}, ParamSizes: []uint32{8, 8}, Origin: OriginNVRTC},
			},
		})
		if err == nil || rec.OK {
			t.Fatalf("expected project [8,8] ABI failure, got ok=%v err=%v", rec.OK, err)
		}
	})

	t.Run("add_ReqNTID_mismatch", func(t *testing.T) {
		rec, err := AuditFinalCUBIN(addBytes, FinalCUBINRequest{
			RequestedTarget: "sm_121a",
			Entries: []EntryLaunchSpec{{
				Symbol:         "Add",
				Grid:           [3]uint32{2, 1, 1},
				Block:          [3]uint32{64, 1, 1},
				ParamSizes:     []uint32{8, 8, 8, 8, 8, 8},
				RequireReqNTID: true,
				Origin:         OriginTileIRAS,
			}},
		})
		if err == nil || rec.OK || !strings.Contains(err.Error(), "disagrees with ELF ReqNTID") {
			t.Fatalf("expected ReqNTID mismatch, got ok=%v err=%v", rec.OK, err)
		}
	})
}
