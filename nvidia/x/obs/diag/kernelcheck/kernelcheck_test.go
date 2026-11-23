package kernelcheck_test

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

func TestReadLaunchFile(t *testing.T) {
	dir := t.TempDir()
	validPath := filepath.Join(dir, "cand.launch")
	content := "# Triton launch config\nelems_per_program = 128\nthreads=256\noffset=16\n"
	if err := os.WriteFile(validPath, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	lp, err := kernelcheck.ReadLaunchFile(validPath)
	if err != nil {
		t.Fatalf("ReadLaunchFile valid: %v", err)
	}
	if lp.ElemsPerProgram != 128 || lp.Threads != 256 || lp.Offset != 16 {
		t.Fatalf("LaunchParams = %+v, want {128, 256, 16}", lp)
	}

	badCases := []struct {
		name string
		body string
		want string
	}{
		{"MissingEquals", "elems_per_program 128\n", "expected key=value"},
		{"UnknownKey", "warps=4\n", "unknown launch key"},
		{"ZeroElems", "elems_per_program=0\n", "must be positive"},
		{"ZeroThreads", "threads=-32\n", "must be positive"},
		{"NegativeOffset", "offset=-4\n", "must be non-negative"},
		{"BadInteger", "threads=abc\n", "invalid integer"},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			p := filepath.Join(dir, tc.name+".launch")
			if err := os.WriteFile(p, []byte(tc.body), 0o600); err != nil {
				t.Fatal(err)
			}
			_, err := kernelcheck.ReadLaunchFile(p)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ReadLaunchFile(%s) err = %v, want substring %q", tc.name, err, tc.want)
			}
		})
	}
}

// appendReqNTIDToSection returns a copy of cubin ELF bytes with EIATTR_REQNTID
// [reqX, 1, 1] appended to .nv.info.<kernel>.
func appendReqNTIDToSection(t *testing.T, cubin []byte, kernel string, reqX uint32) []byte {
	t.Helper()
	ef, err := elfinspect.OpenCubin(bytes.NewReader(cubin))
	if err != nil {
		t.Fatalf("OpenCubin: %v", err)
	}
	defer ef.Close()

	targetName := ".nv.info." + kernel
	var names bytes.Buffer
	names.WriteByte(0)
	type secData struct {
		hdr  elf.SectionHeader
		data []byte
	}
	secs := make([]secData, 0, len(ef.Sections)+1)
	secs = append(secs, secData{}) // null section 0
	secs = append(secs, secData{hdr: elf.SectionHeader{Name: ".shstrtab", Type: elf.SHT_STRTAB, Addralign: 1}})

	foundNVInfo := false
	for i, s := range ef.Sections {
		if i == 0 || s.Name == ".shstrtab" {
			continue
		}
		var d []byte
		if s.Type != elf.SHT_NOBITS {
			d, err = s.Data()
			if err != nil {
				t.Fatalf("read section %s: %v", s.Name, err)
			}
			d = bytes.Clone(d)
		}
		if s.Name == targetName {
			foundNVInfo = true
			var rec [16]byte
			rec[0] = elfinspect.FormatSVal
			rec[1] = elfinspect.AttrReqNTID
			binary.LittleEndian.PutUint16(rec[2:4], 12)
			binary.LittleEndian.PutUint32(rec[4:8], reqX)
			binary.LittleEndian.PutUint32(rec[8:12], 1)
			binary.LittleEndian.PutUint32(rec[12:16], 1)
			d = append(d, rec[:]...)
		}
		secs = append(secs, secData{hdr: s.SectionHeader, data: d})
	}
	if !foundNVInfo {
		t.Fatalf("section %s not found", targetName)
	}

	// Note: symbol table shndx references section indices. Instead of renumbering
	// sections, patch the original ELF section data out-of-line at EOF and update
	// only its sh_offset and sh_size in the section header table!
	out := bytes.Clone(cubin)
	shoff := binary.LittleEndian.Uint64(out[40:48])
	shentsize := binary.LittleEndian.Uint16(out[58:60])
	shnum := binary.LittleEndian.Uint16(out[60:62])
	for idx := uint16(0); idx < shnum; idx++ {
		if int(idx) >= len(ef.Sections) || ef.Sections[idx].Name != targetName {
			continue
		}
		origData, err := ef.Sections[idx].Data()
		if err != nil {
			t.Fatal(err)
		}
		var rec [16]byte
		rec[0] = elfinspect.FormatSVal
		rec[1] = elfinspect.AttrReqNTID
		binary.LittleEndian.PutUint16(rec[2:4], 12)
		binary.LittleEndian.PutUint32(rec[4:8], reqX)
		binary.LittleEndian.PutUint32(rec[8:12], 1)
		binary.LittleEndian.PutUint32(rec[12:16], 1)
		newSec := append(bytes.Clone(origData), rec[:]...)
		for len(out)%4 != 0 {
			out = append(out, 0)
		}
		newOff := uint64(len(out))
		out = append(out, newSec...)
		hdrPos := shoff + uint64(idx)*uint64(shentsize)
		binary.LittleEndian.PutUint64(out[hdrPos+24:hdrPos+32], newOff)
		binary.LittleEndian.PutUint64(out[hdrPos+32:hdrPos+40], uint64(len(newSec)))
		return out
	}
	t.Fatalf("failed to patch %s", targetName)
	return nil
}

func TestCheckStaticContractAndControls(t *testing.T) {
	const (
		rtCubinPath = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex"
		rtSASSPath  = "../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.sass"
		alCubinPath = "../../../isa/sass/testdata/align/align.cubin.hex"
		alSASSPath  = "../../../isa/sass/testdata/align/align.sass"
	)

	rtCubin, err := kernelcheck.ReadCubin(rtCubinPath)
	if err != nil {
		t.Fatal(err)
	}
	rtSASSBytes, err := os.ReadFile(rtSASSPath)
	if err != nil {
		t.Fatal(err)
	}
	rtSASS := string(rtSASSBytes)

	// 1. Clean static contract on sm_121a addk.
	lp := kernelcheck.DefaultLaunchParams()
	res, err := kernelcheck.CheckStatic(rtCubin, rtSASS, "addk", lp.LaunchContract())
	if err != nil {
		t.Fatalf("CheckStatic clean addk: %v", err)
	}
	if !res.Facts.EncodingsVerified || !res.Facts.ContractComplete || !res.Facts.LaunchOK {
		t.Fatalf("unexpected addk flags: %+v (diags=%v)", res.Facts, res.Diagnostics)
	}
	// Parity compares the listing with a native decode, which needs the
	// generated ISA tables.
	wantParity := kernelcheck.NoSASSReference
	if _, err := sass.DecodeCUBINFunction(rtCubin, "addk"); err == nil {
		wantParity = "equal"
	}
	if res.Target != "sm_121a" || res.Facts.SASSParity != wantParity {
		t.Fatalf("unexpected target/parity: target=%q parity=%q, want sm_121a and %q", res.Target, res.Facts.SASSParity, wantParity)
	}

	// 2. Alignment control on scale4 (16B LDG.E.128 on param 0):
	//    Offset 0 passes, Offset 4 fails!
	_, alClean, err := kernelcheck.CheckStaticFiles(alCubinPath, alSASSPath, "scale4", lp.LaunchContract())
	if err != nil {
		t.Fatalf("CheckStaticFiles scale4 clean: %v", err)
	}
	if !alClean.Facts.LaunchOK || !strings.HasPrefix(alClean.Facts.MisalignedControl, "caught (") {
		t.Fatalf("scale4 clean LaunchOK=%v MisalignedControl=%q", alClean.Facts.LaunchOK, alClean.Facts.MisalignedControl)
	}

	misLP := lp
	misLP.Offset = 4
	_, alMis, err := kernelcheck.CheckStaticFiles(alCubinPath, alSASSPath, "scale4", misLP.LaunchContract())
	if err != nil {
		t.Fatalf("CheckStaticFiles scale4 offset=4: %v", err)
	}
	if alMis.Facts.LaunchOK || len(alMis.Diagnostics) == 0 || !strings.Contains(alMis.Diagnostics[0], "not 16-byte aligned") {
		t.Fatalf("expected 16-byte misalignment failure on scale4 offset=4, got LaunchOK=%v diags=%v", alMis.Facts.LaunchOK, alMis.Diagnostics)
	}

	// 3. Adjacent control on scale1 (4B LDG.E on param 0): Offset 4 MUST pass!
	_, alAdj, err := kernelcheck.CheckStaticFiles(alCubinPath, alSASSPath, "scale1", misLP.LaunchContract())
	if err != nil {
		t.Fatalf("CheckStaticFiles scale1 offset=4: %v", err)
	}
	if !alAdj.Facts.LaunchOK {
		t.Fatalf("scale1 (4B aligned) falsely failed at offset=4: %v", alAdj.Diagnostics)
	}

	// 4. Planted ReqNTID control: EIATTR_REQNTID=[128,1,1] accepts Block=[128,1,1]
	//    and rejects Block=[256,1,1].
	t.Run("WrongBlockShape", func(t *testing.T) {
		reqCubin := appendReqNTIDToSection(t, rtCubin, "addk", 128)
		okRes, err := kernelcheck.CheckStatic(reqCubin, rtSASS, "addk", lp.LaunchContract())
		if err != nil || !okRes.Facts.LaunchOK {
			t.Fatalf("matching ReqNTID [128,1,1] failed: err=%v diags=%v", err, okRes.Diagnostics)
		}
		badLP := lp
		badLP.Threads = 256
		badRes, err := kernelcheck.CheckStatic(reqCubin, rtSASS, "addk", badLP.LaunchContract())
		if err != nil {
			t.Fatalf("unexpected setup error on wrong block shape: %v", err)
		}
		if badRes.Facts.LaunchOK || !strings.Contains(strings.Join(badRes.Diagnostics, "; "), "EIATTR_REQNTID") {
			t.Fatalf("expected EIATTR_REQNTID failure for block [256,1,1], got LaunchOK=%v diags=%v", badRes.Facts.LaunchOK, badRes.Diagnostics)
		}
	})

	// 5. Planted .text byte corruption control: 1-byte flip in .text.addk MUST be rejected!
	t.Run("CorruptTextByte", func(t *testing.T) {
		ef, err := elfinspect.OpenCubin(bytes.NewReader(rtCubin))
		if err != nil {
			t.Fatal(err)
		}
		sec := ef.Section(".text.addk")
		if sec == nil {
			ef.Close()
			t.Fatal("missing .text.addk")
		}
		textOff := sec.Offset
		ef.Close()

		corrupt := bytes.Clone(rtCubin)
		corrupt[textOff] ^= 0xff
		_, err = kernelcheck.CheckStatic(corrupt, rtSASS, "addk", lp.LaunchContract())
		if err == nil || !strings.Contains(err.Error(), "encoding disagrees") {
			t.Fatalf("expected encoding disagreement error on corrupted .text.addk, got %v", err)
		}
	})
}

// TestCheckStaticFollowsDivisionCall checks the contract of a naive matrix
// product whose loop divides a flat 64-bit output index. ptxas calls a
// division subroutine that converts with F2I.U64.TRUNC, and the waits
// clause is complete only if the analysis can follow that call.
func TestCheckStaticFollowsDivisionCall(t *testing.T) {
	const (
		cubinPath = "../../../isa/sass/testdata/div64/div64.cubin.hex"
		sassPath  = "../../../isa/sass/testdata/div64/div64.sass"
	)
	listing, err := os.ReadFile(sassPath)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(listing), "F2I.U64.TRUNC") {
		t.Fatalf("%s has no F2I.U64.TRUNC", sassPath)
	}
	launch := receipt.LaunchContract{
		Grid:  receipt.FixedGrid(1024, 1, 1),
		Block: [3]uint32{256, 1, 1},
		Args: []receipt.ArgSpec{
			{Kind: receipt.ArgGlobalPtr, SizeBytes: 8},
			{Kind: receipt.ArgGlobalPtr, SizeBytes: 8},
			{Kind: receipt.ArgGlobalPtr, SizeBytes: 8},
			{Kind: receipt.ArgScalar, SizeBytes: 4},
			{Kind: receipt.ArgScalar, SizeBytes: 4},
			{Kind: receipt.ArgScalar, SizeBytes: 4},
		},
	}
	_, res, err := kernelcheck.CheckStaticFiles(cubinPath, sassPath, "div64", launch)
	if err != nil {
		t.Fatal(err)
	}
	if !res.Facts.ContractComplete || !res.Facts.LaunchOK || len(res.Diagnostics) != 0 {
		t.Errorf("ContractComplete = %v, LaunchOK = %v, diagnostics %q; want a complete contract", res.Facts.ContractComplete, res.Facts.LaunchOK, res.Diagnostics)
	}
}

func TestBuildReceiptEarlyStaticFailAndVerify(t *testing.T) {
	const (
		alCubinPath = "../../../isa/sass/testdata/align/align.cubin.hex"
		alSASSPath  = "../../../isa/sass/testdata/align/align.sass"
	)

	// Candidate with misaligned 4B offset fails static-contract before touching GPU
	// and produces a valid FAIL receipt that verifies cleanly under StaticOnly.
	r, err := kernelcheck.BuildReceipt(context.Background(), kernelcheck.ReceiptConfig{
		BasePath:   alCubinPath,
		CandPath:   alCubinPath,
		BaseSASS:   alSASSPath,
		CandSASS:   alSASSPath,
		BaseLaunch: kernelcheck.LaunchParams{ElemsPerProgram: 512, Threads: 128, Offset: 0},
		CandLaunch: kernelcheck.LaunchParams{ElemsPerProgram: 512, Threads: 128, Offset: 4},
		Kernel:     "scale4",
		N:          4096,
		Warmup:     2,
		Rounds:     10,
		MinSpeedup: 1.02,
		Seed:       1,
		ToolName:   "cudabin",
	})
	if err != nil {
		t.Fatalf("BuildReceipt early static fail: %v", err)
	}
	if r.Verdict != receipt.Fail || len(r.Checks) != 1 || r.Checks[0].Verdict != receipt.Fail {
		t.Fatalf("unexpected receipt: verdict=%s checks=%+v", r.Verdict, r.Checks)
	}
	if err := r.Validate(); err != nil {
		t.Fatalf("FAIL receipt Validate: %v", err)
	}

	cubin, err := kernelcheck.ReadCubin(alCubinPath)
	if err != nil {
		t.Fatal(err)
	}
	rep, err := receipt.Verify(context.Background(), r, cubin, cubin, kernelcheck.VerifierRunner{
		StaticOnly: true,
		BaseSASS:   alSASSPath,
		CandSASS:   alSASSPath,
	})
	if err != nil {
		t.Fatalf("Verify FAIL receipt: %v", err)
	}
	if !rep.Agree {
		t.Fatalf("expected Agree=true on authentic FAIL receipt, got %+v", rep)
	}
}

func TestUnsupportedToleranceRefused(t *testing.T) {
	maxULP := uint64(1)
	_, _, err := kernelcheck.CheckDeviceParity(
		context.Background(),
		[]byte("unused"),
		"add_kernel",
		kernelcheck.DefaultLaunchParams().LaunchContract(),
		receipt.InputSpec{Generator: kernelcheck.GeneratorModularF32V1, Seed: 1, N: 128, DType: "f32"},
		receipt.Tolerance{Mode: receipt.ToleranceULP, MaxULP: &maxULP},
	)
	if !errors.Is(err, cuda.ErrUnsupported) {
		t.Fatalf("CheckDeviceParity(ToleranceULP) err = %v, want wrapping cuda.ErrUnsupported", err)
	}
}

func TestBuildReceiptRefusesWideSeed(t *testing.T) {
	cfg := kernelcheck.ReceiptConfig{N: 4096, Rounds: 10, MinSpeedup: 1.02, ToolName: "cudabin"}
	for _, tt := range []struct {
		seed    uint64
		refused bool
	}{
		{receipt.MaxSeed + 1, true},
		{1<<64 - 1, true},
		{receipt.MaxSeed, false},
	} {
		cfg.Seed = tt.seed
		_, err := kernelcheck.BuildReceipt(context.Background(), cfg)
		if refused := err != nil && strings.Contains(err.Error(), "seed"); refused != tt.refused {
			t.Errorf("BuildReceipt(seed=%d) err = %v, want refused=%v", tt.seed, err, tt.refused)
		}
	}
}
