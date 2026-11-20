package kernelfuzz

import (
	"bytes"
	"context"
	stdelf "debug/elf"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"

	hostelf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/obs/sanpatch"
)

type synthELFSym struct {
	name    string
	symType stdelf.SymType
	shndx   uint16
}

// buildSyntheticCubinELF constructs a minimal little-endian 64-bit CUDA ELF
// cubin for host unit tests, optionally carrying .text.<kernel> and
// .nv.info.<kernel> sections with EIATTR_KPARAM_INFO and EIATTR_REQNTID.
func buildSyntheticCubinELF(abiVer byte, eVersion uint32, sm int, syms []synthELFSym, kernelName string, params []hostelf.Param, reqNTID [3]int) []byte {
	const (
		ehdrSize = 64
		shdrSize = 64
		symSize  = 24
	)

	textSecName := ".text"
	if kernelName != "" {
		textSecName = ".text." + kernelName
	}

	var nvinfo bytes.Buffer
	if kernelName != "" {
		if reqNTID[0] > 0 || reqNTID[1] > 0 || reqNTID[2] > 0 {
			nvinfo.WriteByte(hostelf.FormatSVal)
			nvinfo.WriteByte(hostelf.AttrReqNTID)
			var sz [2]byte
			binary.LittleEndian.PutUint16(sz[:], 12)
			nvinfo.Write(sz[:])
			var d [12]byte
			binary.LittleEndian.PutUint32(d[0:4], uint32(reqNTID[0]))
			binary.LittleEndian.PutUint32(d[4:8], uint32(reqNTID[1]))
			binary.LittleEndian.PutUint32(d[8:12], uint32(reqNTID[2]))
			nvinfo.Write(d[:])
		}
		var paramBytes uint16
		for _, p := range params {
			nvinfo.WriteByte(hostelf.FormatSVal)
			nvinfo.WriteByte(hostelf.AttrKParamInfo)
			var sz [2]byte
			binary.LittleEndian.PutUint16(sz[:], 12)
			nvinfo.Write(sz[:])
			var rec [12]byte
			binary.LittleEndian.PutUint16(rec[4:6], uint16(p.Ordinal))
			binary.LittleEndian.PutUint16(rec[6:8], uint16(p.Offset))
			binary.LittleEndian.PutUint32(rec[8:12], uint32(p.Size)<<18)
			nvinfo.Write(rec[:])
			if end := uint16(p.Offset + p.Size); end > paramBytes {
				paramBytes = end
			}
		}
		if paramBytes > 0 {
			nvinfo.WriteByte(hostelf.FormatHVal)
			nvinfo.WriteByte(hostelf.AttrCBankParamSize)
			var v [2]byte
			binary.LittleEndian.PutUint16(v[:], paramBytes)
			nvinfo.Write(v[:])
		}
	}
	hasNVInfo := nvinfo.Len() > 0

	var shstr bytes.Buffer
	shstr.WriteByte(0)
	offTextName := uint32(shstr.Len())
	shstr.WriteString(textSecName + "\x00")
	offStrName := uint32(shstr.Len())
	shstr.WriteString(".strtab\x00")
	offSymName := uint32(shstr.Len())
	shstr.WriteString(".symtab\x00")
	offShstrName := uint32(shstr.Len())
	shstr.WriteString(".shstrtab\x00")
	var offNVInfoName uint32
	if hasNVInfo {
		offNVInfoName = uint32(shstr.Len())
		shstr.WriteString(".nv.info." + kernelName + "\x00")
	}

	var strtab bytes.Buffer
	strtab.WriteByte(0)
	var symtab bytes.Buffer
	symtab.Write(make([]byte, symSize)) // mandatory null symbol
	for _, s := range syms {
		nameOff := uint32(strtab.Len())
		strtab.WriteString(s.name)
		strtab.WriteByte(0)
		var ent [symSize]byte
		binary.LittleEndian.PutUint32(ent[0:4], nameOff)
		ent[4] = byte(stdelf.ST_INFO(stdelf.STB_GLOBAL, s.symType))
		binary.LittleEndian.PutUint16(ent[6:8], s.shndx)
		binary.LittleEndian.PutUint64(ent[16:24], 16)
		symtab.Write(ent[:])
	}

	textData := make([]byte, 16)
	var out bytes.Buffer
	out.Write(make([]byte, ehdrSize))
	align8 := func() {
		for out.Len()%8 != 0 {
			out.WriteByte(0)
		}
	}

	align8()
	textOff := uint64(out.Len())
	out.Write(textData)

	align8()
	strOff := uint64(out.Len())
	out.Write(strtab.Bytes())

	align8()
	symOff := uint64(out.Len())
	out.Write(symtab.Bytes())

	align8()
	shstrOff := uint64(out.Len())
	out.Write(shstr.Bytes())

	var nvinfoOff uint64
	if hasNVInfo {
		align8()
		nvinfoOff = uint64(out.Len())
		out.Write(nvinfo.Bytes())
	}

	align8()
	shoff := uint64(out.Len())

	writeShdr := func(name uint32, typ stdelf.SectionType, flags, off, size uint64, link, info uint32, addralign, entsize uint64) {
		var h [shdrSize]byte
		binary.LittleEndian.PutUint32(h[0:4], name)
		binary.LittleEndian.PutUint32(h[4:8], uint32(typ))
		binary.LittleEndian.PutUint64(h[8:16], flags)
		binary.LittleEndian.PutUint64(h[24:32], off)
		binary.LittleEndian.PutUint64(h[32:40], size)
		binary.LittleEndian.PutUint32(h[40:44], link)
		binary.LittleEndian.PutUint32(h[44:48], info)
		binary.LittleEndian.PutUint64(h[48:56], addralign)
		binary.LittleEndian.PutUint64(h[56:64], entsize)
		out.Write(h[:])
	}

	writeShdr(0, stdelf.SHT_NULL, 0, 0, 0, 0, 0, 0, 0)
	writeShdr(offTextName, stdelf.SHT_PROGBITS, uint64(stdelf.SHF_ALLOC|stdelf.SHF_EXECINSTR), textOff, uint64(len(textData)), 0, 0, 8, 0)
	writeShdr(offStrName, stdelf.SHT_STRTAB, 0, strOff, uint64(strtab.Len()), 0, 0, 1, 0)
	writeShdr(offSymName, stdelf.SHT_SYMTAB, 0, symOff, uint64(symtab.Len()), 2, 1, 8, symSize)
	writeShdr(offShstrName, stdelf.SHT_STRTAB, 0, shstrOff, uint64(shstr.Len()), 0, 0, 1, 0)
	shnum := uint16(5)
	if hasNVInfo {
		writeShdr(offNVInfoName, stdelf.SHT_PROGBITS, 0, nvinfoOff, uint64(nvinfo.Len()), 0, 0, 4, 0)
		shnum = 6
	}

	buf := out.Bytes()
	copy(buf[0:4], stdelf.ELFMAG)
	buf[stdelf.EI_CLASS] = byte(stdelf.ELFCLASS64)
	buf[stdelf.EI_DATA] = byte(stdelf.ELFDATA2LSB)
	buf[stdelf.EI_VERSION] = byte(stdelf.EV_CURRENT)
	buf[stdelf.EI_OSABI] = 0x33 // CUDA OSABI
	buf[stdelf.EI_ABIVERSION] = abiVer
	binary.LittleEndian.PutUint16(buf[16:18], uint16(stdelf.ET_EXEC))
	binary.LittleEndian.PutUint16(buf[18:20], uint16(stdelf.EM_CUDA))
	binary.LittleEndian.PutUint32(buf[20:24], eVersion)
	binary.LittleEndian.PutUint64(buf[40:48], shoff)
	var eFlags uint32
	if abiVer >= 8 {
		eFlags = uint32(sm&0xff) << 8
	} else {
		eFlags = uint32(sm & 0xff)
	}
	binary.LittleEndian.PutUint32(buf[48:52], eFlags)
	binary.LittleEndian.PutUint16(buf[52:54], ehdrSize)
	binary.LittleEndian.PutUint16(buf[58:60], shdrSize)
	binary.LittleEndian.PutUint16(buf[60:62], shnum)
	binary.LittleEndian.PutUint16(buf[62:64], 4)
	return buf
}

func TestInspectCubin(t *testing.T) {
	t.Parallel()

	sm121Params := []hostelf.Param{
		{Ordinal: 0, Offset: 0, Size: 8},
		{Ordinal: 1, Offset: 8, Size: 8},
		{Ordinal: 2, Offset: 16, Size: 4},
	}
	cubinSM121 := buildSyntheticCubinELF(
		8, uint32(stdelf.EV_CURRENT), 121,
		[]synthELFSym{
			{name: "vec_scale", symType: stdelf.STT_FUNC, shndx: 1},
			{name: "helper_obj", symType: stdelf.STT_OBJECT, shndx: 1},
			{name: "undef_fn", symType: stdelf.STT_FUNC, shndx: uint16(stdelf.SHN_UNDEF)},
		},
		"vec_scale", sm121Params, [3]int{64, 1, 1},
	)
	cubinLegacy90 := buildSyntheticCubinELF(
		7, 126, 90,
		[]synthELFSym{
			{name: "triton_kernel_b", symType: stdelf.STT_FUNC, shndx: 1},
			{name: "triton_kernel_a", symType: stdelf.STT_FUNC, shndx: 1},
		},
		"", nil, [3]int{},
	)
	fatbinMagic := []byte{0x50, 0xed, 0x55, 0xba, 0x01, 0x00, 0x10, 0x00, 0, 0, 0, 0, 0, 0, 0, 0}

	cases := []struct {
		name        string
		img         []byte
		wantArch    int
		wantSymbols []string
		wantParams  int
		wantReqNTID [3]int
		wantErr     string
	}{
		{
			name:        "sm121_abi8_with_nvinfo",
			img:         cubinSM121,
			wantArch:    121,
			wantSymbols: []string{"vec_scale"},
			wantParams:  3,
			wantReqNTID: [3]int{64, 1, 1},
		},
		{
			name:        "legacy_cuda12_sm90_multi_symbol",
			img:         cubinLegacy90,
			wantArch:    90,
			wantSymbols: []string{"triton_kernel_a", "triton_kernel_b"},
		},
		{
			name:    "fatbin_rejected",
			img:     fatbinMagic,
			wantErr: "got fatbin container",
		},
		{
			name:    "empty_rejected",
			img:     nil,
			wantErr: "empty image",
		},
		{
			name:    "non_elf_rejected",
			img:     []byte("not an elf image at all"),
			wantErr: "inspect cubin arch",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			info, err := InspectCubinBytes(tc.img)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("InspectCubinBytes err = %v, want substring %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("InspectCubinBytes unexpected err: %v", err)
			}
			if info.Arch != tc.wantArch || info.Machine != stdelf.EM_CUDA || len(info.SHA256) != 64 {
				t.Fatalf("info = %+v, want arch=%d EM_CUDA 64-hex sha256", info, tc.wantArch)
			}
			if strings.Join(info.Symbols, ",") != strings.Join(tc.wantSymbols, ",") {
				t.Fatalf("symbols = %v, want %v", info.Symbols, tc.wantSymbols)
			}
			if tc.wantParams > 0 {
				k, ok := info.Kernel(tc.wantSymbols[0])
				if !ok || len(k.Params) != tc.wantParams || k.ReqNTID != tc.wantReqNTID {
					t.Fatalf("kernel = (%+v, %v), want params=%d reqntid=%v", k, ok, tc.wantParams, tc.wantReqNTID)
				}
			}
		})
	}

	t.Run("inspect_file_and_digest_determinism", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "ext.cubin")
		if err := os.WriteFile(p, cubinSM121, 0o644); err != nil {
			t.Fatalf("write cubin: %v", err)
		}
		a, err := InspectCubin(p)
		if err != nil {
			t.Fatalf("InspectCubin: %v", err)
		}
		b, err := InspectCubin(p)
		if err != nil {
			t.Fatalf("InspectCubin repeat: %v", err)
		}
		if a.SHA256 != b.SHA256 || a.Path != p || a.Size != len(cubinSM121) {
			t.Fatalf("digest or metadata mismatch: %+v vs %+v", a, b)
		}
	})
}

func TestCheckExternalCubinPath(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	repoDir := filepath.Join(root, "repo")
	extDir := filepath.Join(root, "external")
	if err := os.MkdirAll(filepath.Join(repoDir, "sub"), 0o755); err != nil {
		t.Fatalf("mkdir repo: %v", err)
	}
	if err := os.MkdirAll(extDir, 0o755); err != nil {
		t.Fatalf("mkdir ext: %v", err)
	}
	inRepoFile := filepath.Join(repoDir, "sub", "bad.cubin")
	if err := os.WriteFile(inRepoFile, []byte("x"), 0o644); err != nil {
		t.Fatalf("write in-repo file: %v", err)
	}
	extFile := filepath.Join(extDir, "good.cubin")
	if err := os.WriteFile(extFile, []byte("x"), 0o644); err != nil {
		t.Fatalf("write ext file: %v", err)
	}
	symlinkIntoRepo := filepath.Join(extDir, "sneaky.cubin")
	if err := os.Symlink(inRepoFile, symlinkIntoRepo); err != nil {
		t.Fatalf("symlink: %v", err)
	}

	gitRepoDir := filepath.Join(root, "gitrepo")
	gitRepoSub := filepath.Join(gitRepoDir, "pkg", "sub")
	if err := os.MkdirAll(filepath.Join(gitRepoDir, ".git"), 0o755); err != nil {
		t.Fatalf("mkdir gitrepo/.git: %v", err)
	}
	if err := os.MkdirAll(gitRepoSub, 0o755); err != nil {
		t.Fatalf("mkdir gitrepo/pkg/sub: %v", err)
	}
	inGitRepoFile := filepath.Join(gitRepoSub, "bad.cubin")
	if err := os.WriteFile(inGitRepoFile, []byte("x"), 0o644); err != nil {
		t.Fatalf("write in-gitrepo file: %v", err)
	}

	cases := []struct {
		name     string
		path     string
		repoRoot string
		getwd    func() (string, error)
		wantErr  string
	}{
		{name: "external_ok", path: extFile, repoRoot: repoDir},
		{name: "inside_repo_rejected", path: inRepoFile, repoRoot: repoDir, wantErr: "lies inside repository root"},
		{name: "repo_root_itself_rejected", path: repoDir, repoRoot: repoDir, wantErr: "lies inside repository root"},
		{name: "symlink_into_repo_rejected", path: symlinkIntoRepo, repoRoot: repoDir, wantErr: "resolves inside repository root"},
		{name: "empty_path_rejected", path: "", repoRoot: repoDir, wantErr: "empty path"},
		{
			name:    "no_git_root_fails_closed",
			path:    extFile,
			getwd:   func() (string, error) { return extDir, nil },
			wantErr: "cannot determine repository root",
		},
		{
			name:    "getwd_error_fails_closed",
			path:    extFile,
			getwd:   func() (string, error) { return "", os.ErrPermission },
			wantErr: "cannot determine repository root",
		},
		{
			name:  "discovered_git_root_external_ok",
			path:  extFile,
			getwd: func() (string, error) { return gitRepoSub, nil },
		},
		{
			name:    "discovered_git_root_in_repo_rejected",
			path:    inGitRepoFile,
			getwd:   func() (string, error) { return gitRepoSub, nil },
			wantErr: "lies inside repository root",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var (
				got string
				err error
			)
			if tc.getwd != nil {
				got, err = checkExternalCubinPathFrom(tc.path, tc.repoRoot, tc.getwd)
			} else {
				got, err = CheckExternalCubinPath(tc.path, tc.repoRoot)
			}
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("CheckExternalCubinPath(%q) err = %v, want substring %q", tc.path, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("CheckExternalCubinPath(%q) unexpected err: %v", tc.path, err)
			}
			if got == "" {
				t.Fatal("expected non-empty resolved path")
			}
		})
	}
}

func TestParseAndInferCubinParamSpecs(t *testing.T) {
	t.Parallel()

	specs, err := ParseCubinParamSpecs("ptr, ptr, n, f32, rows, cols, n64, i32, u64, zero:16")
	if err != nil {
		t.Fatalf("ParseCubinParamSpecs: %v", err)
	}
	wantKinds := []CubinParamKind{
		ParamDevicePtr, ParamDevicePtr, ParamElemCount, ParamScalarF32,
		ParamRows, ParamCols, ParamElemCount64, ParamScalarI32, ParamScalarU64, ParamZeroBytes,
	}
	if len(specs) != len(wantKinds) {
		t.Fatalf("len(specs) = %d, want %d", len(specs), len(wantKinds))
	}
	for i, w := range wantKinds {
		if specs[i].Kind != w {
			t.Errorf("specs[%d].Kind = %v, want %v", i, specs[i].Kind, w)
		}
	}
	if specs[9].Size != 16 {
		t.Fatalf("zero spec size = %d, want 16", specs[9].Size)
	}

	if _, err := ParseCubinParamSpecs("ptr,unknown"); err == nil {
		t.Fatal("expected error for unknown token")
	}

	inferred := InferCubinParamSpecs(hostelf.Kernel{
		Name: "k2d",
		Params: []hostelf.Param{
			{Ordinal: 0, Offset: 0, Size: 8},
			{Ordinal: 1, Offset: 8, Size: 8},
			{Ordinal: 2, Offset: 16, Size: 4},
			{Ordinal: 3, Offset: 20, Size: 4},
			{Ordinal: 4, Offset: 24, Size: 16},
		},
	})
	wantInf := []CubinParamKind{ParamDevicePtr, ParamDevicePtr, ParamRows, ParamCols, ParamZeroBytes}
	if len(inferred) != len(wantInf) {
		t.Fatalf("len(inferred) = %d, want %d", len(inferred), len(wantInf))
	}
	for i, w := range wantInf {
		if inferred[i].Kind != w {
			t.Errorf("inferred[%d].Kind = %v, want %v", i, inferred[i].Kind, w)
		}
	}
}

func TestFuzzCubinInputsHost(t *testing.T) {
	t.Parallel()

	extDir := t.TempDir()
	fakeRepo := t.TempDir()
	cubinPath := filepath.Join(extDir, "thirdparty_vec.cubin")
	img := buildSyntheticCubinELF(
		8, uint32(stdelf.EV_CURRENT), 121,
		[]synthELFSym{{name: "vec_scale", symType: stdelf.STT_FUNC, shndx: 1}},
		"vec_scale",
		[]hostelf.Param{
			{Ordinal: 0, Offset: 0, Size: 8},
			{Ordinal: 1, Offset: 8, Size: 8},
			{Ordinal: 2, Offset: 16, Size: 4},
		},
		[3]int{64, 1, 1},
	)
	if err := os.WriteFile(cubinPath, img, 0o644); err != nil {
		t.Fatalf("write synthetic cubin: %v", err)
	}

	seeds := DefaultCubinSeeds(12)

	t.Run("clean_control_with_tracker_oracle", func(t *testing.T) {
		cfg := CubinFuzzConfig{
			CubinPath: cubinPath,
			RepoRoot:  fakeRepo,
			DType:     DTypeF16,
			MaxRows:   4,
			MaxCols:   33,
			Tile:      16,
		}
		res, err := FuzzCubinInputs(context.Background(), cfg, seeds, func(_ context.Context, _ *CubinInfo, _ string, in CubinInput) (CubinLaunchStats, error) {
			if in.Block != [3]uint32{64, 1, 1} {
				t.Errorf("block = %v, want [64 1 1] from ReqNTID", in.Block)
			}
			var trk sanpatch.Tracker
			buf0Len := uint64(len(in.Args[0].Bytes))
			buf1Len := uint64(len(in.Args[1].Bytes))
			if err := trk.SetRanges(
				sanpatch.Range{Lo: 0x10000, Hi: 0x10000 + buf0Len},
				sanpatch.Range{Lo: 0x20000, Hi: 0x20000 + buf1Len},
			); err != nil {
				return CubinLaunchStats{}, err
			}
			n := int(in.Args[2].I32)
			elemSz := uint32(in.DType.ElemBytes())
			for i := range n {
				trk.CheckAccess(0x40, 0x10000+uint64(i)*uint64(elemSz), elemSz, 0)
				trk.CheckAccess(0x48, 0x20000+uint64(i)*uint64(elemSz), elemSz, 1)
			}
			v, ok := trk.Violation()
			return CubinLaunchStats{
				Accesses:       trk.Accesses,
				Violations:     trk.Violations,
				FirstViolation: v,
				HasViolation:   ok,
			}, nil
		})
		if err != nil {
			t.Fatalf("FuzzCubinInputs clean: %v", err)
		}
		if res.ExecCount != len(seeds) || res.RaggedCount == 0 || res.TotalAccesses == 0 || res.TotalViolations != 0 || res.FirstFailSeed != -1 {
			t.Fatalf("unexpected clean result: %+v", res)
		}
		if res.Symbol != "vec_scale" || res.Info.Arch != 121 || len(res.Info.SHA256) != 64 {
			t.Fatalf("unexpected metadata: sym=%q info=%+v", res.Symbol, res.Info)
		}
	})

	t.Run("ragged_oob_caught_by_tracker", func(t *testing.T) {
		cfg := CubinFuzzConfig{
			CubinPath: cubinPath,
			RepoRoot:  fakeRepo,
			DType:     DTypeF32,
			MaxRows:   2,
			MaxCols:   33,
			Tile:      16,
		}
		res, err := FuzzCubinInputs(context.Background(), cfg, seeds, func(_ context.Context, _ *CubinInfo, _ string, in CubinInput) (CubinLaunchStats, error) {
			var trk sanpatch.Tracker
			buf0Len := uint64(len(in.Args[0].Bytes))
			if err := trk.SetRanges(sanpatch.Range{Lo: 0x10000, Hi: 0x10000 + buf0Len}); err != nil {
				return CubinLaunchStats{}, err
			}
			// Simulate an unguarded kernel accessing full 16-element tiles past n.
			n := int(in.Args[2].I32)
			padded := ((n + 15) / 16) * 16
			for i := range padded {
				trk.CheckAccess(0x80, 0x10000+uint64(i)*4, 4, 0)
			}
			v, ok := trk.Violation()
			return CubinLaunchStats{
				Accesses:       trk.Accesses,
				Violations:     trk.Violations,
				FirstViolation: v,
				HasViolation:   ok,
			}, nil
		})
		if err != nil {
			t.Fatalf("FuzzCubinInputs oob: %v", err)
		}
		if res.TotalViolations == 0 || !res.HasViolation || res.FirstFailSeed < 0 || res.FirstViolation.PC != 0x80 {
			t.Fatalf("expected OOB violation on ragged seed, got %+v", res)
		}
	})

	t.Run("rejects_cubin_inside_repo", func(t *testing.T) {
		inRepo := filepath.Join(fakeRepo, "forbidden.cubin")
		if err := os.WriteFile(inRepo, img, 0o644); err != nil {
			t.Fatalf("write in-repo cubin: %v", err)
		}
		_, err := FuzzCubinInputs(context.Background(), CubinFuzzConfig{
			CubinPath: inRepo,
			RepoRoot:  fakeRepo,
		}, seeds, nil)
		if err == nil || !strings.Contains(err.Error(), "lies inside repository root") {
			t.Fatalf("expected repo-boundary error, got %v", err)
		}
	})
}
