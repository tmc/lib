package sanpatch

import (
	"bytes"
	stdelf "debug/elf"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/sanitizer"
)

func TestTrackerLayoutMatchesCUDA(t *testing.T) {
	t.Parallel()
	var trk Tracker
	if got := unsafe.Sizeof(trk); got != 344 {
		t.Fatalf("sizeof(Tracker) = %d, want 344", got)
	}
	checks := []struct {
		name string
		got  uintptr
		want uintptr
	}{
		{"Accesses", unsafe.Offsetof(trk.Accesses), 0},
		{"Violations", unsafe.Offsetof(trk.Violations), 8},
		{"FirstPC", unsafe.Offsetof(trk.FirstPC), 16},
		{"FirstAddr", unsafe.Offsetof(trk.FirstAddr), 24},
		{"FirstSize", unsafe.Offsetof(trk.FirstSize), 32},
		{"FirstFlags", unsafe.Offsetof(trk.FirstFlags), 36},
		{"RangeCount", unsafe.Offsetof(trk.RangeCount), 40},
		{"Reserved", unsafe.Offsetof(trk.Reserved), 44},
		{"Ranges", unsafe.Offsetof(trk.Ranges), 48},
		{"SharedLimit", unsafe.Offsetof(trk.SharedLimit), 304},
		{"SharedAccesses", unsafe.Offsetof(trk.SharedAccesses), 312},
		{"SharedViolations", unsafe.Offsetof(trk.SharedViolations), 320},
		{"BarrierHits", unsafe.Offsetof(trk.BarrierHits), 328},
		{"BarrierDivergences", unsafe.Offsetof(trk.BarrierDivergences), 336},
	}
	for _, c := range checks {
		if c.got != c.want {
			t.Errorf("offsetof(Tracker.%s) = %d, want %d", c.name, c.got, c.want)
		}
	}
}

func TestTrackerBoundsChecking(t *testing.T) {
	t.Parallel()

	t.Run("unarmed_counts_accesses_without_violation", func(t *testing.T) {
		var trk Tracker
		if !trk.CheckAccess(0x40, 0xdeadbeef, 4, 0) {
			t.Fatal("unarmed tracker rejected access")
		}
		if trk.Accesses != 1 || trk.Violations != 0 {
			t.Fatalf("got accesses=%d violations=%d, want 1, 0", trk.Accesses, trk.Violations)
		}
		if _, ok := trk.Violation(); ok {
			t.Fatal("expected no violation")
		}
	})

	t.Run("multi_range_boundaries_and_overflow", func(t *testing.T) {
		var trk Tracker
		if err := trk.SetRanges(
			Range{Lo: 0x1000, Hi: 0x1010},
			Range{Lo: 0x2000, Hi: 0x2008},
		); err != nil {
			t.Fatalf("SetRanges: %v", err)
		}

		cases := []struct {
			name string
			addr uint64
			size uint32
			want bool
		}{
			{"buf0_start", 0x1000, 4, true},
			{"buf0_end_exact", 0x100c, 4, true},
			{"buf0_full", 0x1000, 16, true},
			{"buf1_end_exact", 0x2004, 4, true},
			{"buf0_1byte_before", 0x0fff, 1, false},
			{"buf0_1byte_past", 0x1010, 1, false},
			{"buf0_straddle_hi", 0x100e, 4, false},
			{"buf0_straddle_lo", 0x0ffe, 4, false},
			{"gap_between_bufs", 0x1800, 4, false},
			{"uint64_wrap", ^uint64(0) - 2, 8, false},
		}
		for _, tc := range cases {
			trk.ResetCounters()
			got := trk.CheckAccess(0x88, tc.addr, tc.size, 3)
			if got != tc.want {
				t.Errorf("%s: CheckAccess(%#x, %d) = %v, want %v", tc.name, tc.addr, tc.size, got, tc.want)
			}
			if !tc.want {
				v, ok := trk.Violation()
				wantFlags := uint32(3) | KindGlobalOOB
				if !ok || v.PC != 0x88 || v.Addr != tc.addr || v.Size != tc.size || v.Flags != wantFlags {
					t.Errorf("%s: violation = (%+v, %v), want pc=0x88 addr=%#x size=%d flags=%#x", tc.name, v, ok, tc.addr, tc.size, wantFlags)
				}
			}
		}
	})

	t.Run("first_violation_preserved", func(t *testing.T) {
		var trk Tracker
		if err := trk.SetRanges(Range{Lo: 0x1000, Hi: 0x1004}); err != nil {
			t.Fatalf("SetRanges: %v", err)
		}
		if trk.CheckAccess(0x111, 0x2000, 4, 1) {
			t.Fatal("first OOB unexpectedly allowed")
		}
		if trk.CheckAccess(0x222, 0x3000, 8, 2) {
			t.Fatal("second OOB unexpectedly allowed")
		}
		if trk.Violations != 2 {
			t.Fatalf("violations = %d, want 2", trk.Violations)
		}
		v, ok := trk.Violation()
		if !ok || v.PC != 0x111 || v.Addr != 0x2000 || v.Size != 4 || v.Flags != (1|KindGlobalOOB) {
			t.Fatalf("first violation overwritten: got %+v", v)
		}
	})

	t.Run("shared_bounds_and_barrier_divergence", func(t *testing.T) {
		var trk Tracker
		if !trk.CheckSharedAccess(0x10, 0x1000, 4, 0) {
			t.Fatal("unarmed shared check rejected access")
		}
		if trk.SharedAccesses != 1 || trk.SharedViolations != 0 {
			t.Fatalf("unarmed shared counts = (%d, %d), want (1, 0)", trk.SharedAccesses, trk.SharedViolations)
		}

		trk.SetSharedLimit(1024)
		trk.ResetCounters()
		if !trk.CheckSharedAccess(0x20, 1020, 4, 1) {
			t.Fatal("in-bounds shared access rejected")
		}
		if trk.CheckSharedAccess(0x24, 1024, 4, 2) {
			t.Fatal("out-of-bounds shared access allowed")
		}
		if trk.SharedViolations != 1 || trk.Violations != 1 {
			t.Fatalf("shared violations = (%d, %d), want (1, 1)", trk.SharedViolations, trk.Violations)
		}
		v, ok := trk.Violation()
		if !ok || v.PC != 0x24 || v.Addr != 1024 || v.Size != 4 || v.Flags != (2|KindSharedOOB) {
			t.Fatalf("shared violation = (%+v, %v)", v, ok)
		}

		trk.ResetCounters()
		if !trk.CheckBarrier(0x30, 0, 0xffffffff, 0xffffffff) {
			t.Fatal("convergent barrier flagged")
		}
		if trk.CheckBarrier(0x34, 0, 0x0000ffff, 0xffffffff) {
			t.Fatal("divergent barrier missed")
		}
		if trk.BarrierHits != 2 || trk.BarrierDivergences != 1 || trk.Violations != 1 {
			t.Fatalf("barrier stats = (%d, %d, %d), want (2, 1, 1)", trk.BarrierHits, trk.BarrierDivergences, trk.Violations)
		}
		v, ok = trk.Violation()
		if !ok || v.PC != 0x34 || v.Addr != 0x0000ffff || v.Size != 0xffffffff || v.Flags != KindBarrierDiverge {
			t.Fatalf("barrier violation = (%+v, %v)", v, ok)
		}
	})

	t.Run("set_ranges_validation", func(t *testing.T) {
		var trk Tracker
		if err := trk.SetRanges(Range{Lo: 0x2000, Hi: 0x1000}); err == nil {
			t.Fatal("expected error for inverted range lo > hi")
		}
		tooMany := make([]Range, MaxRanges+1)
		if err := trk.SetRanges(tooMany...); err == nil {
			t.Fatal("expected error for > MaxRanges")
		}
	})
}

func TestCheckLiveness(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		stats   Stats
		wantErr bool
	}{
		{
			name:    "live_ok",
			stats:   Stats{ModulesPatched: 1, Accesses: 2},
			wantErr: false,
		},
		{
			name:    "zero_modules_fails_closed",
			stats:   Stats{ModulesPatched: 0, Accesses: 2},
			wantErr: true,
		},
		{
			name:    "zero_accesses_fails_closed",
			stats:   Stats{ModulesPatched: 1, Accesses: 0},
			wantErr: true,
		},
		{
			name:    "patch_errors_fails_closed",
			stats:   Stats{ModulesPatched: 1, Accesses: 2, PatchErrors: 1, LastPatchErr: errors.New("invalid parameter")},
			wantErr: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := CheckLiveness(tc.stats)
			if tc.wantErr {
				if !errors.Is(err, ErrLivenessFailed) {
					t.Fatalf("CheckLiveness(%+v) = %v, want ErrLivenessFailed", tc.stats, err)
				}
				return
			}
			if err != nil {
				t.Fatalf("CheckLiveness(%+v) = %v, want nil", tc.stats, err)
			}
		})
	}
}

type synthSym struct {
	name    string
	symType stdelf.SymType
	shndx   uint16
}

// buildSyntheticCubin builds a minimal little-endian 64-bit CUDA ELF cubin with
// the requested ABI version, SM number, and symbol table entries for host tests
// of VerifyPatchCubin (Control 0).
func buildSyntheticCubin(abiVer byte, eVersion uint32, sm int, syms []synthSym) []byte {
	const (
		ehdrSize = 64
		shdrSize = 64
		symSize  = 24
	)

	// Sections:
	//  0: SHT_NULL
	//  1: .text (SHT_PROGBITS)
	//  2: .strtab (SHT_STRTAB)
	//  3: .symtab (SHT_SYMTAB, Link=2)
	//  4: .shstrtab (SHT_STRTAB)
	var shstr bytes.Buffer
	shstr.WriteByte(0)
	offTextName := uint32(shstr.Len())
	shstr.WriteString(".text\x00")
	offStrName := uint32(shstr.Len())
	shstr.WriteString(".strtab\x00")
	offSymName := uint32(shstr.Len())
	shstr.WriteString(".symtab\x00")
	offShstrName := uint32(shstr.Len())
	shstr.WriteString(".shstrtab\x00")

	var strtab bytes.Buffer
	strtab.WriteByte(0)
	var symtab bytes.Buffer
	// Mandatory null symbol (index 0).
	symtab.Write(make([]byte, symSize))
	for _, s := range syms {
		nameOff := uint32(strtab.Len())
		strtab.WriteString(s.name)
		strtab.WriteByte(0)
		var ent [symSize]byte
		binary.LittleEndian.PutUint32(ent[0:4], nameOff)
		ent[4] = byte(stdelf.ST_INFO(stdelf.STB_GLOBAL, s.symType))
		ent[5] = 0
		binary.LittleEndian.PutUint16(ent[6:8], s.shndx)
		binary.LittleEndian.PutUint64(ent[8:16], 0)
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

	align8()
	shoff := uint64(out.Len())

	writeShdr := func(name uint32, typ stdelf.SectionType, flags, off, size uint64, link, info uint32, addralign, entsize uint64) {
		var h [shdrSize]byte
		binary.LittleEndian.PutUint32(h[0:4], name)
		binary.LittleEndian.PutUint32(h[4:8], uint32(typ))
		binary.LittleEndian.PutUint64(h[8:16], flags)
		binary.LittleEndian.PutUint64(h[16:24], 0)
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
	binary.LittleEndian.PutUint16(buf[60:62], 5)
	binary.LittleEndian.PutUint16(buf[62:64], 4)
	return buf
}

func TestVerifyPatchCubin(t *testing.T) {
	t.Parallel()

	validSM121 := buildSyntheticCubin(8, uint32(stdelf.EV_CURRENT), 121, []synthSym{
		{name: DefaultSymbol, symType: stdelf.STT_FUNC, shndx: 1},
	})
	validLegacy126 := buildSyntheticCubin(7, 126, 90, []synthSym{
		{name: DefaultSymbol, symType: stdelf.STT_FUNC, shndx: 1},
	})
	deadStripped := buildSyntheticCubin(8, uint32(stdelf.EV_CURRENT), 121, []synthSym{
		{name: "unrelated_helper", symType: stdelf.STT_FUNC, shndx: 1},
	})
	wrongType := buildSyntheticCubin(8, uint32(stdelf.EV_CURRENT), 121, []synthSym{
		{name: DefaultSymbol, symType: stdelf.STT_OBJECT, shndx: 1},
	})
	undefSym := buildSyntheticCubin(8, uint32(stdelf.EV_CURRENT), 121, []synthSym{
		{name: DefaultSymbol, symType: stdelf.STT_FUNC, shndx: uint16(stdelf.SHN_UNDEF)},
	})
	dupSym := buildSyntheticCubin(8, uint32(stdelf.EV_CURRENT), 121, []synthSym{
		{name: DefaultSymbol, symType: stdelf.STT_FUNC, shndx: 1},
		{name: DefaultSymbol, symType: stdelf.STT_FUNC, shndx: 1},
	})
	fatbinMagic := []byte{0x50, 0xed, 0x55, 0xba, 0x01, 0x00, 0x10, 0x00, 0, 0, 0, 0, 0, 0, 0, 0}

	cases := []struct {
		name     string
		img      []byte
		sym      string
		wantArch int
		wantErr  string
	}{
		{name: "valid_sm121_abi8", img: validSM121, sym: DefaultSymbol, wantArch: 121},
		{name: "valid_legacy_cuda12_sm90", img: validLegacy126, sym: DefaultSymbol, wantArch: 90},
		{name: "dead_stripped_missing_symbol", img: deadStripped, sym: DefaultSymbol, wantErr: "has 0 defined STT_FUNC"},
		{name: "wrong_symbol_type_object", img: wrongType, sym: DefaultSymbol, wantErr: "has 0 defined STT_FUNC"},
		{name: "undefined_symbol_section", img: undefSym, sym: DefaultSymbol, wantErr: "has 0 defined STT_FUNC"},
		{name: "duplicate_symbol", img: dupSym, sym: DefaultSymbol, wantErr: "has 2 defined STT_FUNC"},
		{name: "fatbin_rejected", img: fatbinMagic, sym: DefaultSymbol, wantErr: "got fatbin container"},
		{name: "empty_image", img: nil, sym: DefaultSymbol, wantErr: "empty image"},
		{name: "empty_symbol", img: validSM121, sym: "", wantErr: "empty symbol"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			info, err := VerifyPatchCubin(tc.img, tc.sym)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("VerifyPatchCubin err = %v, want substring %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("VerifyPatchCubin unexpected err: %v", err)
			}
			if info.Arch != tc.wantArch || info.SymbolCount != 1 || info.SymbolName != tc.sym {
				t.Fatalf("info = %+v, want arch=%d count=1 sym=%q", info, tc.wantArch, tc.sym)
			}
		})
	}

	t.Run("verify_file_wrapper", func(t *testing.T) {
		p := filepath.Join(t.TempDir(), "patch.cubin")
		if err := os.WriteFile(p, validSM121, 0o644); err != nil {
			t.Fatalf("write cubin: %v", err)
		}
		info, err := VerifyPatchCubinFile(p, DefaultSymbol)
		if err != nil {
			t.Fatalf("VerifyPatchCubinFile: %v", err)
		}
		if info.Arch != 121 || info.SymbolCount != 1 {
			t.Fatalf("info = %+v, want arch=121 count=1", info)
		}
	})
}

func TestBoundsPatchSourceHasNoGlobalEntry(t *testing.T) {
	t.Parallel()
	if strings.Contains(BoundsPatchSource, "__global__") {
		t.Fatal("patch_bounds.cu must only define __device__ callbacks, not __global__ kernels")
	}
	if !strings.Contains(BoundsPatchSource, DefaultSymbol) {
		t.Fatalf("patch_bounds.cu missing DefaultSymbol %q", DefaultSymbol)
	}
}

func newTestOracle(ops sanOps) *Oracle {
	cubin := buildSyntheticCubin(8, uint32(stdelf.EV_CURRENT), 121, []synthSym{
		{name: DefaultSymbol, symType: stdelf.STT_FUNC, shndx: 1},
	})
	return &Oracle{
		cubin:       cubin,
		info:        PatchCubinInfo{Arch: 121, SymbolName: DefaultSymbol, SymbolCount: 1},
		symbol:      DefaultSymbol,
		instruction: sanitizer.InstructionGlobalMemoryAccess,
		ops:         ops,
		contexts:    make(map[driver.Context]*ctxState),
	}
}

// TestOracleOnLaunchUsesPersistentHostStage verifies Blocker 1: onLaunch must
// pass the persistent heap-allocated ctxState.hostStage pointer to
// MemcpyHostToDeviceAsync (never an ephemeral stack local) so the source buffer
// outlives the async DMA call. Also exercises the HStream==0 resolution path.
func TestOracleOnLaunchUsesPersistentHostStage(t *testing.T) {
	t.Parallel()

	const (
		fakeCtx    driver.Context         = 0x101
		fakeMod    sanitizer.Module       = 0x202
		fakeFn     sanitizer.Function     = 0x303
		fakeDevPtr uintptr                = 0xdead0000
		fakeStream sanitizer.StreamHandle = 0x404
	)

	var (
		capturedSrc   unsafe.Pointer
		capturedCount uint
		h2dCalls      int
		bindCalls     int
	)
	ops := sanOps{
		alloc: func(driver.Context, uint) (uintptr, error) { return fakeDevPtr, nil },
		free:  func(driver.Context, uintptr) error { return nil },
		addPatches: func(unsafe.Pointer, driver.Context) error {
			return nil
		},
		patchInstructions: func(sanitizer.InstructionId, sanitizer.Module, string) error {
			return nil
		},
		patchModule: func(sanitizer.Module) error { return nil },
		getStreamHandle: func(driver.Context, driver.Stream) (sanitizer.StreamHandle, error) {
			return fakeStream, nil
		},
		streamSync: func(sanitizer.StreamHandle) error { return nil },
		memcpyH2DAsync: func(h sanitizer.StreamHandle, dst uintptr, src unsafe.Pointer, count uint) error {
			if h != fakeStream || dst != fakeDevPtr {
				t.Errorf("unexpected H2D args: h=%#x dst=%#x", h, dst)
			}
			capturedSrc = src
			capturedCount = count
			h2dCalls++
			return nil
		},
		memcpyD2H: func(sanitizer.StreamHandle, unsafe.Pointer, uintptr, uint) error { return nil },
		setLaunchCallbackData: func(sanitizer.LaunchHandle, sanitizer.Function, sanitizer.StreamHandle, uintptr) error {
			bindCalls++
			return nil
		},
		setCallbackData: func(sanitizer.Function, uintptr) error {
			bindCalls++
			return nil
		},
	}

	o := newTestOracle(ops)
	md := sanitizer.ResourceModuleData{Context: fakeCtx, Module: fakeMod}
	o.onCallback(0, sanitizer.CbDomainResource, uint32(sanitizer.CbidResourceModuleLoaded), unsafe.Pointer(&md))
	if st := o.Stats(); st.ModulesPatched != 1 || st.PatchErrors != 0 {
		t.Fatalf("after module load stats = %+v, want ModulesPatched=1 PatchErrors=0", st)
	}

	wantRange := Range{Lo: 0x7f000000, Hi: 0x7f004000}
	if err := o.SetRanges(wantRange); err != nil {
		t.Fatalf("SetRanges: %v", err)
	}

	// Pass HStream == 0 to verify GetStreamHandle fallback too.
	ld := sanitizer.LaunchData{Context: fakeCtx, Function: fakeFn, HLaunch: 0x505}
	o.onCallback(0, sanitizer.CbDomainLaunch, uint32(sanitizer.CbidLaunchBegin), unsafe.Pointer(&ld))

	if h2dCalls != 1 || bindCalls != 1 {
		t.Fatalf("h2dCalls=%d bindCalls=%d, want 1, 1 (stats=%+v)", h2dCalls, bindCalls, o.Stats())
	}
	if capturedCount != uint(unsafe.Sizeof(Tracker{})) {
		t.Fatalf("capturedCount = %d, want %d", capturedCount, unsafe.Sizeof(Tracker{}))
	}

	o.mu.Lock()
	cs := o.contexts[fakeCtx]
	o.mu.Unlock()
	if cs == nil || cs.hostStage == nil {
		t.Fatal("ctxState.hostStage is nil")
	}
	if capturedSrc != unsafe.Pointer(cs.hostStage) {
		t.Fatalf("MemcpyHostToDeviceAsync src=%p != persistent ctxState.hostStage=%p (ephemeral stack local?)",
			capturedSrc, cs.hostStage)
	}

	// Force GC and read back from capturedSrc after onLaunch returned to verify
	// the staged payload persists across GC and concurrent reads.
	runtime.GC()
	var wg sync.WaitGroup
	wg.Add(2)
	for range 2 {
		go func() {
			defer wg.Done()
			cs.mu.Lock()
			got := *(*Tracker)(capturedSrc)
			cs.mu.Unlock()
			if got.RangeCount != 1 || got.Ranges[0] != wantRange || got.Accesses != 0 || got.Violations != 0 {
				t.Errorf("persisted hostStage corrupted: %+v", got)
			}
		}()
	}
	wg.Wait()

	if err := o.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
}

// TestOracleSnapshotConcurrentDestroyNoUAF verifies Blocker 2: an in-flight
// Snapshot holding cs.mu across Synchronize + MemcpyDeviceToHost cannot race
// with CbidResourceContextDestroyStarting or Oracle.Close freeing devTracker.
func TestOracleSnapshotConcurrentDestroyNoUAF(t *testing.T) {
	t.Parallel()

	for _, teardown := range []string{"context_destroy_callback", "oracle_close"} {
		t.Run(teardown, func(t *testing.T) {
			const (
				fakeCtx    driver.Context         = 0xaaa
				fakeMod    sanitizer.Module       = 0xbbb
				fakeDevPtr uintptr                = 0xfeed0000
				fakeStream sanitizer.StreamHandle = 0xccc
			)

			var (
				inFlightSnapshot atomic.Int32
				freeCalls        atomic.Int32
				uafObserved      atomic.Bool
			)
			enteredSync := make(chan struct{})
			releaseSync := make(chan struct{})
			freedCh := make(chan struct{})

			ops := sanOps{
				alloc: func(driver.Context, uint) (uintptr, error) { return fakeDevPtr, nil },
				free: func(_ driver.Context, devPtr uintptr) error {
					if devPtr != fakeDevPtr {
						t.Errorf("free devPtr=%#x, want %#x", devPtr, fakeDevPtr)
					}
					if inFlightSnapshot.Load() != 0 {
						uafObserved.Store(true)
					}
					if freeCalls.Add(1) == 1 {
						close(freedCh)
					}
					return nil
				},
				addPatches:        func(unsafe.Pointer, driver.Context) error { return nil },
				patchInstructions: func(sanitizer.InstructionId, sanitizer.Module, string) error { return nil },
				patchModule:       func(sanitizer.Module) error { return nil },
				getStreamHandle: func(driver.Context, driver.Stream) (sanitizer.StreamHandle, error) {
					return fakeStream, nil
				},
				streamSync: func(sanitizer.StreamHandle) error {
					inFlightSnapshot.Add(1)
					close(enteredSync)
					<-releaseSync
					return nil
				},
				memcpyH2DAsync: func(sanitizer.StreamHandle, uintptr, unsafe.Pointer, uint) error { return nil },
				memcpyD2H: func(_ sanitizer.StreamHandle, dst unsafe.Pointer, src uintptr, _ uint) error {
					defer inFlightSnapshot.Add(-1)
					if src != fakeDevPtr {
						t.Errorf("D2H src=%#x, want %#x", src, fakeDevPtr)
					}
					if freeCalls.Load() != 0 {
						uafObserved.Store(true)
					}
					*(*Tracker)(dst) = Tracker{Accesses: 7, Violations: 1, FirstAddr: 0x1234}
					return nil
				},
				setLaunchCallbackData: func(sanitizer.LaunchHandle, sanitizer.Function, sanitizer.StreamHandle, uintptr) error {
					return nil
				},
				setCallbackData: func(sanitizer.Function, uintptr) error { return nil },
			}

			o := newTestOracle(ops)
			// Snapshot before any module load must return ErrNoTracker.
			if _, err := o.Snapshot(fakeCtx, 0); !errors.Is(err, ErrNoTracker) {
				t.Fatalf("pre-load Snapshot err = %v, want ErrNoTracker", err)
			}

			md := sanitizer.ResourceModuleData{Context: fakeCtx, Module: fakeMod}
			o.onCallback(0, sanitizer.CbDomainResource, uint32(sanitizer.CbidResourceModuleLoaded), unsafe.Pointer(&md))

			snapDone := make(chan struct{})
			var (
				snap    Tracker
				snapErr error
			)
			go func() {
				defer close(snapDone)
				snap, snapErr = o.Snapshot(fakeCtx, 0)
			}()

			<-enteredSync

			teardownDone := make(chan struct{})
			go func() {
				defer close(teardownDone)
				if teardown == "context_destroy_callback" {
					cd := sanitizer.ResourceContextData{Context: fakeCtx}
					o.onCallback(0, sanitizer.CbDomainResource, uint32(sanitizer.CbidResourceContextDestroyStarting), unsafe.Pointer(&cd))
				} else {
					if err := o.Close(); err != nil {
						t.Errorf("Close: %v", err)
					}
				}
			}()

			// Give teardown goroutine time to reach cs.mu.Lock(); Free must NOT have run yet.
			for range 10 {
				runtime.Gosched()
			}
			if freeCalls.Load() != 0 {
				t.Fatal("sanitizer.Free ran while Snapshot was still in flight (UAF!)")
			}

			close(releaseSync)
			<-snapDone
			<-teardownDone
			<-freedCh

			if uafObserved.Load() {
				t.Fatal("observed UAF overlap between Snapshot and sanitizer.Free")
			}
			if snapErr != nil {
				t.Fatalf("Snapshot err = %v, want nil", snapErr)
			}
			if snap.Accesses != 7 || snap.Violations != 1 || snap.FirstAddr != 0x1234 {
				t.Fatalf("snap = %+v, want Accesses=7 Violations=1 FirstAddr=0x1234", snap)
			}
			if got := freeCalls.Load(); got != 1 {
				t.Fatalf("freeCalls = %d, want 1", got)
			}

			// Post-teardown Snapshot must fail cleanly with ErrNoTracker, never UAF.
			if _, err := o.Snapshot(fakeCtx, 0); !errors.Is(err, ErrNoTracker) {
				t.Fatalf("post-teardown Snapshot err = %v, want ErrNoTracker", err)
			}
			// Closing afterwards must be idempotent and never double-free.
			if err := o.Close(); err != nil {
				t.Fatalf("final Close: %v", err)
			}
			if got := freeCalls.Load(); got != 1 {
				t.Fatalf("after final Close freeCalls = %d, want 1 (double free?)", got)
			}
		})
	}
}

func TestInstallSubscriptionResults(t *testing.T) {
	multiple := &sanitizer.CallError{Func: "sanitizerSubscribe", Result: sanitizer.ErrMaxLimitReached}
	enable := &sanitizer.CallError{Func: "sanitizerEnableDomain", Result: sanitizer.ErrInvalidOperation}
	for _, tt := range []struct {
		name                    string
		subscribeErr, enableErr error
		wantErr                 sanitizer.Result
		wantCalls               []string
		wantLog                 string
	}{
		{"subscriber-limit", multiple, nil, sanitizer.ErrMaxLimitReached, nil, "operation=subscribe result=10"},
		{"enable-failure", nil, enable, sanitizer.ErrInvalidOperation, []string{"CbDomainResource", "unsubscribe"}, "operation=enable-CbDomainResource result=6"},
		{"success", nil, nil, sanitizer.Success, []string{"CbDomainResource", "CbDomainLaunch"}, "operation=enable-CbDomainLaunch result=0"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var log bytes.Buffer
			o := &Oracle{contextLog: &log}
			sub := &testSubscription{enableErr: tt.enableErr}
			err := o.installSubscription(func() (subscription, error) {
				if tt.subscribeErr != nil {
					return nil, tt.subscribeErr
				}
				return sub, nil
			})
			if tt.wantErr == sanitizer.Success {
				if err != nil || o.sub != sub {
					t.Fatalf("install: (%v, %v), want registered subscription", o.sub, err)
				}
			} else if !errors.Is(err, tt.wantErr) || o.sub != nil {
				t.Fatalf("install: (%v, %v), want unregistered subscription and %v", o.sub, err, tt.wantErr)
			}
			if !slices.Equal(sub.calls, tt.wantCalls) {
				t.Errorf("calls %v, want %v", sub.calls, tt.wantCalls)
			}
			if !strings.Contains(log.String(), tt.wantLog) {
				t.Errorf("log %q, want %q", log.String(), tt.wantLog)
			}
		})
	}
}

type testSubscription struct {
	calls     []string
	enableErr error
}

func (s *testSubscription) EnableDomain(enable bool, domain sanitizer.CallbackDomain) error {
	if !enable {
		return errors.New("unexpected disable")
	}
	s.calls = append(s.calls, domain.String())
	return s.enableErr
}

func (s *testSubscription) Unsubscribe() error {
	s.calls = append(s.calls, "unsubscribe")
	return nil
}
