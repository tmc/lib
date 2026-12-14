package hotswap

import (
	"bytes"
	"context"
	"debug/elf"
	"encoding/binary"
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	hostelf "github.com/tmc/lib/nvidia/x/host/elf"
)

type syntheticCubinSpec struct {
	machine      elf.Machine
	sm           int
	tkinfoArch   string // e.g. "sm_121a", "sm_120a", "sm_120f", "" to omit .note.nv.tkinfo
	entry        string
	textSize     int
	textType     elf.SectionType // defaults to SHT_PROGBITS
	textOffsetOv uint64          // non-zero overrides .text.<entry> sh_offset (for truncation tests)
	dupTextSec   bool            // appends a duplicate .text.<entry> section
	registers    int
	maxReg       int
	frameBytes   int
	sharedBytes  int
	paramBank    int
	paramBytes   int
	params       []hostelf.Param
	withCapmerc  bool
	capmercNull  bool // emits stripped SHT_NULL .nv.capmerc.text.<entry>
}

// buildSyntheticCubin constructs a minimal valid little-endian ELF64 CUDA
// cubin in memory for host-only unit tests (no real SASS dumps).
func buildSyntheticCubin(spec syntheticCubinSpec) []byte {
	if spec.machine == 0 {
		spec.machine = elf.EM_CUDA
	}
	if spec.sm == 0 {
		spec.sm = 121
	}
	if spec.entry == "" {
		spec.entry = "entry"
	}
	if spec.textSize == 0 {
		spec.textSize = 64
	}

	type secDef struct {
		name      string
		typ       elf.SectionType
		flags     elf.SectionFlag
		link      uint32
		info      uint32
		addralign uint64
		entsize   uint64
		data      []byte
		nobitsLen uint64
	}

	var sections []secDef
	// Section 0: SHT_NULL
	sections = append(sections, secDef{})

	// Reserve section 1 for .shstrtab, 2 for .strtab, 3 for .symtab.
	sections = append(sections,
		secDef{name: ".shstrtab", typ: elf.SHT_STRTAB, addralign: 1},
		secDef{name: ".strtab", typ: elf.SHT_STRTAB, addralign: 1},
		secDef{name: ".symtab", typ: elf.SHT_SYMTAB, link: 2, info: 1, addralign: 8, entsize: 24},
	)

	// Section 4: .text.<entry>
	textType := spec.textType
	if textType == 0 {
		textType = elf.SHT_PROGBITS
	}
	textIdx := uint16(len(sections))
	textDef := secDef{
		name:      ".text." + spec.entry,
		typ:       textType,
		flags:     elf.SHF_ALLOC | elf.SHF_EXECINSTR,
		addralign: 128,
	}
	if textType == elf.SHT_NOBITS {
		textDef.nobitsLen = uint64(spec.textSize)
	} else {
		textDef.data = make([]byte, spec.textSize)
	}
	sections = append(sections, textDef)
	if spec.dupTextSec {
		sections = append(sections, secDef{
			name:      ".text." + spec.entry,
			typ:       elf.SHT_PROGBITS,
			flags:     elf.SHF_ALLOC | elf.SHF_EXECINSTR,
			addralign: 128,
			data:      make([]byte, spec.textSize),
		})
	}

	// Build .strtab and .symtab with null symbol (idx 0) + entry symbol (idx 1).
	var strtab bytes.Buffer
	strtab.WriteByte(0)
	entryNameOff := uint32(strtab.Len())
	strtab.WriteString(spec.entry)
	strtab.WriteByte(0)
	sections[2].data = strtab.Bytes()

	var symtab bytes.Buffer
	// Null symbol
	symtab.Write(make([]byte, 24))
	// Symbol 1: entry (STT_FUNC, STB_GLOBAL)
	var sym elf.Sym64
	sym.Name = entryNameOff
	sym.Info = elf.ST_INFO(elf.STB_GLOBAL, elf.STT_FUNC)
	sym.Shndx = textIdx
	sym.Size = uint64(spec.textSize)
	_ = binary.Write(&symtab, binary.LittleEndian, sym)
	sections[3].data = symtab.Bytes()

	// Optional .nv.shared.<entry>
	if spec.sharedBytes > 0 {
		sections = append(sections, secDef{
			name:      ".nv.shared." + spec.entry,
			typ:       elf.SHT_NOBITS,
			flags:     elf.SHF_ALLOC | elf.SHF_WRITE,
			addralign: 16,
			nobitsLen: uint64(spec.sharedBytes),
		})
	}

	// Module-wide .nv.info (EIATTR_REGCOUNT, EIATTR_FRAME_SIZE)
	var nvInfo bytes.Buffer
	if spec.registers > 0 {
		writeNVInfoSVal(&nvInfo, hostelf.AttrRegCount, encodeSymU32(1, uint32(spec.registers)))
	}
	if spec.frameBytes >= 0 {
		writeNVInfoSVal(&nvInfo, hostelf.AttrFrameSize, encodeSymU32(1, uint32(spec.frameBytes)))
	}
	sections = append(sections, secDef{
		name:      ".nv.info",
		typ:       elf.SHT_LOPROC,
		link:      3,
		addralign: 4,
		data:      nvInfo.Bytes(),
	})

	// Per-kernel .nv.info.<entry>
	var kInfo bytes.Buffer
	for _, p := range spec.params {
		var val [12]byte
		binary.LittleEndian.PutUint16(val[4:6], uint16(p.Ordinal))
		binary.LittleEndian.PutUint16(val[6:8], uint16(p.Offset))
		binary.LittleEndian.PutUint32(val[8:12], uint32(p.Size)<<18)
		writeNVInfoSVal(&kInfo, hostelf.AttrKParamInfo, val[:])
	}
	if spec.maxReg > 0 {
		writeNVInfoHVal(&kInfo, hostelf.AttrMaxRegCount, uint16(spec.maxReg))
	}
	if spec.paramBytes > 0 {
		writeNVInfoHVal(&kInfo, hostelf.AttrCBankParamSize, uint16(spec.paramBytes))
	}
	if spec.paramBank > 0 {
		var val [8]byte
		binary.LittleEndian.PutUint16(val[4:6], uint16(spec.paramBank))
		binary.LittleEndian.PutUint16(val[6:8], uint16(spec.paramBytes))
		writeNVInfoSVal(&kInfo, hostelf.AttrParamCBank, val[:])
	}
	sections = append(sections, secDef{
		name:      ".nv.info." + spec.entry,
		typ:       elf.SHT_LOPROC,
		link:      3,
		info:      uint32(textIdx),
		addralign: 4,
		data:      kInfo.Bytes(),
	})

	// Optional .note.nv.tkinfo
	if spec.tkinfoArch != "" {
		sections = append(sections, secDef{
			name:      ".note.nv.tkinfo",
			typ:       elf.SHT_NOTE,
			addralign: 4,
			data:      buildTKInfoNote("ptxas", "Cuda compilation tools, release 13.4, V13.4.59", "-arch "+spec.tkinfoArch),
		})
	}

	// Optional .nv.capmerc.text.<entry>
	if spec.withCapmerc {
		sections = append(sections, secDef{
			name:      hostelf.CapmercTextPrefix + spec.entry,
			typ:       elf.SHT_LOPROC + 0x16,
			addralign: 16,
			data:      make([]byte, 32),
		})
	}
	if spec.capmercNull {
		sections = append(sections, secDef{
			name:      hostelf.CapmercTextPrefix + spec.entry,
			typ:       elf.SHT_NULL,
			addralign: 1,
		})
	}

	// Populate .shstrtab
	var shstr bytes.Buffer
	shstr.WriteByte(0)
	nameOffs := make([]uint32, len(sections))
	for i := 1; i < len(sections); i++ {
		nameOffs[i] = uint32(shstr.Len())
		shstr.WriteString(sections[i].name)
		shstr.WriteByte(0)
	}
	sections[1].data = shstr.Bytes()

	// Layout file: 64-byte ELF64 header, section payloads, then section headers.
	var buf bytes.Buffer
	buf.Write(make([]byte, 64))

	offsets := make([]uint64, len(sections))
	sizes := make([]uint64, len(sections))
	for i := 1; i < len(sections); i++ {
		if sections[i].typ == elf.SHT_NOBITS {
			offsets[i] = uint64(buf.Len())
			sizes[i] = sections[i].nobitsLen
			continue
		}
		for buf.Len()%8 != 0 {
			buf.WriteByte(0)
		}
		offsets[i] = uint64(buf.Len())
		sizes[i] = uint64(len(sections[i].data))
		buf.Write(sections[i].data)
	}
	for buf.Len()%8 != 0 {
		buf.WriteByte(0)
	}
	shoff := uint64(buf.Len())

	for i, s := range sections {
		off := offsets[i]
		if uint16(i) == textIdx && spec.textOffsetOv != 0 {
			off = spec.textOffsetOv
		}
		sh := elf.Section64{
			Name:      nameOffs[i],
			Type:      uint32(s.typ),
			Flags:     uint64(s.flags),
			Off:       off,
			Size:      sizes[i],
			Link:      s.link,
			Info:      s.info,
			Addralign: s.addralign,
			Entsize:   s.entsize,
		}
		_ = binary.Write(&buf, binary.LittleEndian, sh)
	}

	out := buf.Bytes()
	// Write ELF64 header (CUDA 13 ABI v8: SM in e_flags bits 8..15).
	hdr := elf.Header64{
		Type:      uint16(elf.ET_EXEC),
		Machine:   uint16(spec.machine),
		Version:   uint32(elf.EV_CURRENT),
		Shoff:     shoff,
		Flags:     uint32(0x06000002 | ((spec.sm & 0xff) << 8)),
		Ehsize:    64,
		Shentsize: 64,
		Shnum:     uint16(len(sections)),
		Shstrndx:  1,
	}
	copy(hdr.Ident[0:4], elf.ELFMAG)
	hdr.Ident[elf.EI_CLASS] = byte(elf.ELFCLASS64)
	hdr.Ident[elf.EI_DATA] = byte(elf.ELFDATA2LSB)
	hdr.Ident[elf.EI_VERSION] = byte(elf.EV_CURRENT)
	hdr.Ident[elf.EI_OSABI] = 0x41
	hdr.Ident[elf.EI_ABIVERSION] = 8
	var hbuf bytes.Buffer
	_ = binary.Write(&hbuf, binary.LittleEndian, hdr)
	copy(out[:64], hbuf.Bytes())
	return out
}

func writeNVInfoSVal(w *bytes.Buffer, attr byte, payload []byte) {
	w.WriteByte(hostelf.FormatSVal)
	w.WriteByte(attr)
	_ = binary.Write(w, binary.LittleEndian, uint16(len(payload)))
	w.Write(payload)
}

func writeNVInfoHVal(w *bytes.Buffer, attr byte, val uint16) {
	w.WriteByte(hostelf.FormatHVal)
	w.WriteByte(attr)
	_ = binary.Write(w, binary.LittleEndian, val)
}

func encodeSymU32(symIdx, v uint32) []byte {
	var b [8]byte
	binary.LittleEndian.PutUint32(b[0:4], symIdx)
	binary.LittleEndian.PutUint32(b[4:8], v)
	return b[:]
}

func buildTKInfoNote(tool, version, options string) []byte {
	// Descriptor table is 6 uint32 words (24 bytes):
	// word 0 = version (2), words 1..5 = byte offsets into string blob at desc[24:]:
	// [1] objFname, [2] toolName, [3] toolVersion, [4] toolBranch, [5] toolOptions.
	fields := [5]string{"", tool, version, "", options}
	var strBlob bytes.Buffer
	var offs [5]uint32
	for i, s := range fields {
		offs[i] = uint32(strBlob.Len())
		strBlob.WriteString(s)
		strBlob.WriteByte(0)
	}
	var desc bytes.Buffer
	_ = binary.Write(&desc, binary.LittleEndian, uint32(2))
	for _, o := range offs {
		_ = binary.Write(&desc, binary.LittleEndian, o)
	}
	desc.Write(strBlob.Bytes())

	name := append([]byte("NVIDIA Corp"), 0)
	var note bytes.Buffer
	_ = binary.Write(&note, binary.LittleEndian, uint32(len(name)))
	_ = binary.Write(&note, binary.LittleEndian, uint32(desc.Len()))
	_ = binary.Write(&note, binary.LittleEndian, uint32(2000))
	note.Write(name)
	for note.Len()%4 != 0 {
		note.WriteByte(0)
	}
	note.Write(desc.Bytes())
	for note.Len()%4 != 0 {
		note.WriteByte(0)
	}
	return note.Bytes()
}

func standardProbeSignature() cuda.Signature {
	return cuda.Signature{
		KernelName: "entry",
		Params: []cuda.Param{
			{Name: "a", Type: "u64", Size: 8},
			{Name: "b", Type: "u64", Size: 8},
			{Name: "out", Type: "u64", Size: 8},
			{Name: "n", Type: "u32", Size: 4},
		},
	}
}

func standardProbeSpec() syntheticCubinSpec {
	return syntheticCubinSpec{
		sm:          121,
		tkinfoArch:  "sm_121a",
		entry:       "entry",
		textSize:    64,
		registers:   64,
		maxReg:      128,
		frameBytes:  0,
		sharedBytes: 4096,
		paramBank:   0x380,
		paramBytes:  0x1c,
		params: []hostelf.Param{
			{Ordinal: 0, Offset: 0x00, Size: 8},
			{Ordinal: 1, Offset: 0x08, Size: 8},
			{Ordinal: 2, Offset: 0x10, Size: 8},
			{Ordinal: 3, Offset: 0x18, Size: 4},
		},
	}
}

func TestVetCubinForSwapGreenAndRedGates(t *testing.T) {
	ctx := context.Background()
	baseline := standardProbeSignature()
	basePolicy := CubinSwapPolicy{
		TargetMajor:      12,
		TargetMinor:      1,
		Baseline:         &baseline,
		MaxRegisters:     128,
		MaxSharedBytes:   49152,
		ForbidSpillFrame: true,
	}

	// GREEN: valid sm_121a cubin passes all gates.
	spec := standardProbeSpec()
	validCubin := buildSyntheticCubin(spec)
	info, err := VetCubinForSwap(ctx, validCubin, "entry", basePolicy)
	if err != nil {
		t.Fatalf("VetCubinForSwap valid sm_121a cubin: %v", err)
	}
	if int(info.ELFArchSM) != int(spec.sm) || info.Target.String() != spec.tkinfoArch || !info.HasTKInfo {
		t.Fatalf("unexpected target info: %+v", info)
	}
	if info.Registers != 64 || info.FrameBytes != 0 || info.SharedBytes != 4096 || info.ParamBytes != 0x1c {
		t.Fatalf("unexpected resource info: %+v", info)
	}

	// GREEN: sm_120f runs on CC 12.1 when RequireExactArch is false.
	famSpec := standardProbeSpec()
	famSpec.sm = 120
	famSpec.tkinfoArch = "sm_120f"
	famCubin := buildSyntheticCubin(famSpec)
	if _, err := VetCubinForSwap(ctx, famCubin, "entry", basePolicy); err != nil {
		t.Fatalf("expected sm_120f to run on CC 12.1 when RequireExactArch=false, got: %v", err)
	}

	// RED table: every mutation must fail closed with the expected sentinel.
	redCases := []struct {
		name    string
		mutate  func(*syntheticCubinSpec, *CubinSwapPolicy)
		wantErr error
		wantSub string
	}{
		{
			name: "wrong SM major (sm_90a on sm_121a)",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.sm = 90
				s.tkinfoArch = "sm_90a"
			},
			wantErr: ErrCubinArch,
		},
		{
			name: "wrong SM minor arch-specific (sm_120a on sm_121a)",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.sm = 120
				s.tkinfoArch = "sm_120a"
			},
			wantErr: ErrCubinArch,
		},
		{
			name: "RequireExactArch rejects sm_120f on sm_121a",
			mutate: func(s *syntheticCubinSpec, p *CubinSwapPolicy) {
				s.sm = 120
				s.tkinfoArch = "sm_120f"
				p.RequireExactArch = true
			},
			wantErr: ErrCubinArch,
		},
		{
			name: "ABI mismatch: missing parameter",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.params = s.params[:3]
			},
			wantErr: ErrCubinABI,
		},
		{
			name: "ABI mismatch: wrong parameter size (u32 instead of u64)",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.params[0].Size = 4
			},
			wantErr: ErrCubinABI,
		},
		{
			name: "ABI mismatch: shifted parameter-buffer offset",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.params[3].Offset = 0x20
			},
			wantErr: ErrCubinABI,
		},
		{
			name: "ABI mismatch: truncated EIATTR_CBANK_PARAM_SIZE",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.paramBytes = 0x18
			},
			wantErr: ErrCubinABI,
		},
		{
			name: "resource ceiling: 129-register occupancy cliff",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.registers = 129
			},
			wantErr: ErrCubinResources,
		},
		{
			name: "resource ceiling: spill/stack frame forbidden",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.frameBytes = 32
			},
			wantErr: ErrCubinResources,
		},
		{
			name: "resource ceiling: stack frame exceeds MaxFrameBytes",
			mutate: func(s *syntheticCubinSpec, p *CubinSwapPolicy) {
				p.ForbidSpillFrame = false
				p.MaxFrameBytes = 64
				s.frameBytes = 128
			},
			wantErr: ErrCubinResources,
		},
		{
			name: "resource ceiling: static shared memory exceeded",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.sharedBytes = 65536
			},
			wantErr: ErrCubinResources,
		},
		{
			name: "capmerc rejected for patched cubin policy",
			mutate: func(s *syntheticCubinSpec, p *CubinSwapPolicy) {
				s.withCapmerc = true
				p.RejectCapmerc = true
			},
			wantErr: ErrCubinCapmerc,
		},
		{
			name: "misaligned .text section rejected",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.textSize = 24
			},
			wantSub: "multiple of 16",
		},
		{
			name: "wrong ELF machine (x86_64) rejected",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.machine = elf.EM_X86_64
			},
			wantSub: "CUDA ELF",
		},
	}

	for _, tc := range redCases {
		t.Run(tc.name, func(t *testing.T) {
			spec := standardProbeSpec()
			pol := basePolicy
			tc.mutate(&spec, &pol)
			img := buildSyntheticCubin(spec)
			_, err := VetCubinForSwap(ctx, img, "entry", pol)
			if err == nil {
				t.Fatalf("expected rejection for %q, got nil", tc.name)
			}
			if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
				t.Fatalf("got error %v, want errors.Is(_, %v)", err, tc.wantErr)
			}
			if tc.wantSub != "" && !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("got error %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}

type cubinTestLoader struct {
	serviceLoader
	compileCalls   int
	loadCubinCalls int
	loadedCubin    []byte
	nextKernel     Kernel
}

func (l *cubinTestLoader) Compile(ctx context.Context, src Source) (*Compilation, error) {
	l.compileCalls++
	return l.serviceLoader.Compile(ctx, src)
}

func (l *cubinTestLoader) LoadCubin(_ context.Context, _ string, cubin []byte, _ cuda.Signature) (Kernel, error) {
	l.loadCubinCalls++
	l.loadedCubin = bytes.Clone(cubin)
	return l.nextKernel, nil
}

const probePTX = `.version 8.8
.target sm_121a
.address_size 64
.visible .entry entry(
	.param .u64 a,
	.param .u64 b,
	.param .u64 out,
	.param .u32 n
) {
	ret;
}
`

func newCubinTestService(t *testing.T) (*Service, *cubinTestLoader, *[]*serviceCloser) {
	t.Helper()
	l := &cubinTestLoader{
		serviceLoader: serviceLoader{
			compile: func(context.Context, Source) (*Compilation, error) {
				return NewPTXCompilation(probePTX, "compiler", "entry"), nil
			},
			kernel: &serviceKernel{raw: 1},
		},
		nextKernel: &serviceKernel{raw: 2},
	}
	s, leases := testService(t, &l.serviceLoader)
	s.loader = l
	ConfigureCubinVet(s, CubinVetConfig{Skip: true})
	t.Cleanup(func() {
		if err := s.Close(context.Background()); err != nil {
			t.Error(err)
		}
	})
	if _, err := s.Register(context.Background(), "kernel", Source{Code: "baseline", Entry: "entry"}, "baseline"); err != nil {
		t.Fatal(err)
	}
	return s, l, leases
}

func TestPushCubinSuccessZeroRecompileAndRollback(t *testing.T) {
	ctx := context.Background()
	s, l, leases := newCubinTestService(t)
	if _, err := s.SetCheck("kernel", CheckConfig{
		Checker: func(context.Context, State) error { return nil },
	}, "check"); err != nil {
		t.Fatal(err)
	}
	compileBefore := l.compileCalls
	leasesBefore := len(*leases)

	validCubin := buildSyntheticCubin(standardProbeSpec())
	res, err := s.PushCubin(ctx, "kernel", CubinCandidate{
		Entry: "entry",
		CUBIN: validCubin,
		Policy: CubinSwapPolicy{
			TargetMajor:      12,
			TargetMinor:      1,
			MaxRegisters:     128,
			ForbidSpillFrame: true,
		},
	}, "tuned-r128")
	if err != nil {
		t.Fatalf("PushCubin valid cubin failed: %v", err)
	}
	if !res.Published || res.RolledBack || res.Selected.Version != 2 {
		t.Fatalf("unexpected PushResult: %+v", res)
	}
	if l.compileCalls != compileBefore {
		t.Fatalf("PushCubin invoked Compile %d times; want 0 (zero NVRTC/PTX recompilation)", l.compileCalls-compileBefore)
	}
	if l.loadCubinCalls != 1 {
		t.Fatalf("LoadCubin calls = %d, want 1", l.loadCubinCalls)
	}
	if len(*leases) != leasesBefore+1 {
		t.Fatalf("leases acquired = %d, want 1", len(*leases)-leasesBefore)
	}

	// Now verify automatic rollback when the post-publish Checker fails.
	checkErr := errors.New("replay parity regression")
	if _, err := s.SetCheck("kernel", CheckConfig{
		Checker: func(context.Context, State) error { return checkErr },
	}, "failing-check"); err != nil {
		t.Fatal(err)
	}
	l.nextKernel = &serviceKernel{raw: 3}
	res2, err := s.PushCubin(ctx, "kernel", CubinCandidate{
		Entry: "entry",
		CUBIN: validCubin,
		Policy: CubinSwapPolicy{
			TargetMajor: 12,
			TargetMinor: 1,
		},
	}, "bad-candidate")
	if !errors.Is(err, checkErr) {
		t.Fatalf("expected checker error %v, got %v", checkErr, err)
	}
	if !res2.Published || !res2.RolledBack || res2.Selected.Version != 2 {
		t.Fatalf("expected rollback to version 2, got %+v", res2)
	}
}

func TestPushCubinRedRejectionsBeforeLoadAndLease(t *testing.T) {
	ctx := context.Background()
	sasslintErr := errors.New("sasslint: CALL.REL.NOINC detected")

	cases := []struct {
		name    string
		mutate  func(*syntheticCubinSpec, *CubinSwapPolicy)
		wantErr error
	}{
		{
			name: "wrong SM arch rejected before LoadCubin",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.sm = 120
				s.tkinfoArch = "sm_120a"
			},
			wantErr: ErrCubinArch,
		},
		{
			name: "mismatched param-buffer ABI rejected before LoadCubin",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.params[2].Offset = 0x14
			},
			wantErr: ErrCubinABI,
		},
		{
			name: "excessive spills/stack frame rejected before LoadCubin",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.frameBytes = 128
			},
			wantErr: ErrCubinResources,
		},
		{
			name: "129-register cliff rejected before LoadCubin",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.registers = 129
			},
			wantErr: ErrCubinResources,
		},
		{
			name: "sasslint ExtraChecks failure rejected before LoadCubin",
			mutate: func(_ *syntheticCubinSpec, p *CubinSwapPolicy) {
				p.ExtraChecks = func(context.Context, *CubinSwapInfo, []byte) error {
					return sasslintErr
				}
			},
			wantErr: sasslintErr,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s, l, leases := newCubinTestService(t)
			if _, err := s.SetCheck("kernel", CheckConfig{
				Checker: func(context.Context, State) error { return nil },
			}, "check"); err != nil {
				t.Fatal(err)
			}
			leasesBefore := len(*leases)
			compileBefore := l.compileCalls

			spec := standardProbeSpec()
			pol := CubinSwapPolicy{
				TargetMajor:      12,
				TargetMinor:      1,
				MaxRegisters:     128,
				ForbidSpillFrame: true,
			}
			tc.mutate(&spec, &pol)

			res, err := s.PushCubin(ctx, "kernel", CubinCandidate{
				Entry:  "entry",
				CUBIN:  buildSyntheticCubin(spec),
				Policy: pol,
			}, "red-candidate")
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("got err=%v, want errors.Is(_, %v)", err, tc.wantErr)
			}
			if res.Published || res.Selected.Version != 1 {
				t.Fatalf("rejected cubin mutated selection: %+v", res)
			}
			if l.loadCubinCalls != 0 {
				t.Fatalf("LoadCubin was called %d times; RED gate MUST reject before cuModuleLoadData", l.loadCubinCalls)
			}
			if l.compileCalls != compileBefore {
				t.Fatalf("Compile was called %d times; want 0", l.compileCalls-compileBefore)
			}
			if len(*leases) != leasesBefore {
				t.Fatalf("GPU lease was acquired (%d times); RED gate MUST reject before acquiring lease", len(*leases)-leasesBefore)
			}
		})
	}
}

func TestVetCubinForSwapFuzztapeRegressions(t *testing.T) {
	ctx := context.Background()
	baseline := standardProbeSignature()
	basePolicy := CubinSwapPolicy{
		TargetMajor:      12,
		TargetMinor:      1,
		Baseline:         &baseline,
		MaxRegisters:     128,
		ForbidSpillFrame: true,
		RejectCapmerc:    true,
	}

	// #5: Already-stripped SHT_NULL .nv.capmerc.* section must NOT be rejected
	// (aligns with hostelf.DetectCapmerc).
	strippedSpec := standardProbeSpec()
	strippedSpec.capmercNull = true
	info, err := VetCubinForSwap(ctx, buildSyntheticCubin(strippedSpec), "entry", basePolicy)
	if err != nil {
		t.Fatalf("stripped SHT_NULL .nv.capmerc.* should be accepted under RejectCapmerc, got: %v", err)
	}
	if info.HasCapmerc {
		t.Fatalf("stripped SHT_NULL .nv.capmerc.* set HasCapmerc=true; want false")
	}

	// RED regressions for fuzztape findings #1, #2, #3, #4, #7.
	redCases := []struct {
		name    string
		mutate  func(*syntheticCubinSpec, *CubinSwapPolicy)
		wantErr error
		wantSub string
	}{
		{
			name: "#1 omit EIATTR_REGCOUNT under MaxRegisters > 0",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.registers = 0
			},
			wantErr: ErrCubinResources,
			wantSub: "omits EIATTR_REGCOUNT",
		},
		{
			name: "#1 omit EIATTR_FRAME_SIZE under ForbidSpillFrame",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.frameBytes = -1
			},
			wantErr: ErrCubinResources,
			wantSub: "omits EIATTR_FRAME_SIZE",
		},
		{
			name: "#1 omit EIATTR_FRAME_SIZE under MaxFrameBytes > 0",
			mutate: func(s *syntheticCubinSpec, p *CubinSwapPolicy) {
				p.ForbidSpillFrame = false
				p.MaxFrameBytes = 64
				s.frameBytes = -1
			},
			wantErr: ErrCubinResources,
			wantSub: "omits EIATTR_FRAME_SIZE",
		},
		{
			name: "#2 omit EIATTR_CBANK_PARAM_SIZE when Baseline requires params",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.paramBytes = 0
			},
			wantErr: ErrCubinABI,
			wantSub: "omits EIATTR_CBANK_PARAM_SIZE",
		},
		{
			name: "#3 SHT_NOBITS .text.<entry> rejected",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.textType = elf.SHT_NOBITS
			},
			wantSub: "SHT_PROGBITS",
		},
		{
			name: "#4 truncated .text.<entry> past EOF rejected",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.textOffsetOv = 0x100000
			},
			wantSub: "exceeds cubin size",
		},
		{
			name: "#4 overflowing .text.<entry> sh_offset+sh_size rejected",
			mutate: func(s *syntheticCubinSpec, _ *CubinSwapPolicy) {
				s.textOffsetOv = (uint64(1) << 63) - 16
			},
			wantSub: "exceeds cubin size",
		},
		{
			name: "#7 duplicate .text.<entry> rejected unconditionally even with Baseline=nil",
			mutate: func(s *syntheticCubinSpec, p *CubinSwapPolicy) {
				s.dupTextSec = true
				p.Baseline = nil
				p.MaxRegisters = 0
				p.ForbidSpillFrame = false
			},
			wantSub: "duplicate .text.entry",
		},
	}

	for _, tc := range redCases {
		t.Run(tc.name, func(t *testing.T) {
			spec := standardProbeSpec()
			pol := basePolicy
			tc.mutate(&spec, &pol)
			_, err := VetCubinForSwap(ctx, buildSyntheticCubin(spec), "entry", pol)
			if err == nil {
				t.Fatalf("expected rejection for %q, got nil", tc.name)
			}
			if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
				t.Fatalf("got err=%v, want errors.Is(_, %v)", err, tc.wantErr)
			}
			if tc.wantSub != "" && !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("got err=%q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}
