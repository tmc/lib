package sass_test

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	host_elf "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

func readCubinHexFile(t *testing.T, path string) []byte {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	b, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		t.Fatalf("hex decode %s: %v", path, err)
	}
	return b
}

var testLabelRefRE = regexp.MustCompile("`\\(([^0][^)]*)\\)")
var testHexParenRE = regexp.MustCompile("`\\((0x[0-9a-fA-F]+)\\)")

func normalizeListingTargets(ops string, fn *sass.Function) string {
	defs := make(map[string]uint64)
	if fn.Name != "" {
		defs[fn.Name] = 0
	}
	for _, s := range fn.Symbols {
		defs[s.Name] = s.Address
	}
	for k, v := range fn.Labels {
		defs[k] = v
	}
	ops = testLabelRefRE.ReplaceAllStringFunc(ops, func(m string) string {
		inner := m[2 : len(m)-1]
		if pc, ok := defs[inner]; ok {
			return fmt.Sprintf("%#x", pc)
		}
		return m
	})
	return testHexParenRE.ReplaceAllString(ops, "$1")
}

func TestDecodeAgreementFixtures(t *testing.T) {
	for _, reqSM := range []string{"sm_90a", "sm_100a", "sm_121a"} {
		if _, err := sass.Decode(reqSM, [16]byte{}); errors.Is(err, sass.ErrNoISATables) {
			t.Skipf("skipping native Decode fixture agreement (%s): %v", reqSM, err)
		}
	}
	cubinPairs := []struct {
		sm    string
		cubin string
		sass  string
	}{
		{"sm_90", "testdata/effects-sm90.cubin.hex", "testdata/effects-sm90.sass"},
		{"sm_90", "../../obs/internal/obsprofcore/testdata/inline.cubin.hex", "../../obs/internal/obsprofcore/testdata/inline.sass"},
		{"sm_90", "../../obs/internal/obsprofcore/testdata/kernels.cubin.hex", "../../obs/internal/obsprofcore/testdata/kernels.sass"},
		{"sm_90", "../../obs/internal/obsprofcore/testdata/main.cubin.hex", "../../obs/internal/obsprofcore/testdata/main.sass"},
		{"sm_100a", "testdata/hierarchy/control.sm_100a.cubin.hex", "testdata/hierarchy/control.sm_100a.sass"},
		{"sm_121a", "testdata/align/align.cubin.hex", "testdata/align/align.sass"},
		{"sm_121a", "testdata/fault/fault.cubin.hex", "testdata/fault/fault.sass"},
		{"sm_121a", "testdata/hierarchy/control.sm_121a.cubin.hex", "testdata/hierarchy/control.sm_121a.sass"},
		{"sm_121a", "testdata/roundtrip/sm121a-roundtrip.cubin.hex", "testdata/roundtrip/sm121a-roundtrip.sass"},
		{"sm_121a", "testdata/waits/bounded.sm_121a.cubin.hex", "testdata/waits/bounded.sm_121a.sass"},
		{"sm_121a", "testdata/waits/bounded.mutant.sm_121a.cubin.hex", "testdata/waits/bounded.mutant.sm_121a.sass"},
	}

	totalChecked := 0
	sawNegativeImm := false
	sawBackwardBranch := false
	sawWideLoad := false

	for _, p := range cubinPairs {
		cb := readCubinHexFile(t, p.cubin)
		nativeDis, err := sass.DecodeCUBIN(cb)
		if err != nil {
			t.Fatalf("DecodeCUBIN(%s): %v", p.cubin, err)
		}
		sassText, err := os.ReadFile(p.sass)
		if err != nil {
			t.Fatalf("read %s: %v", p.sass, err)
		}
		wantDis, err := sass.Parse(bytes.NewReader(sassText))
		if err != nil {
			t.Fatalf("Parse(%s): %v", p.sass, err)
		}
		if len(nativeDis.Functions) != len(wantDis.Functions) {
			t.Fatalf("%s: DecodeCUBIN returned %d functions, want %d", p.cubin, len(nativeDis.Functions), len(wantDis.Functions))
		}
		for _, wantFn := range wantDis.Functions {
			gotFn := nativeDis.Function(wantFn.Name)
			if gotFn == nil {
				t.Fatalf("%s: missing function %s", p.cubin, wantFn.Name)
			}
			// Order & stride invariant on DecodeCUBIN
			for idx, inst := range gotFn.Instructions {
				wantPC := uint64(idx * 16)
				if inst.Address != wantPC {
					t.Fatalf("%s %s[%d]: Address=%#x, want %#x", p.cubin, gotFn.Name, idx, inst.Address, wantPC)
				}
			}
			wantByPC := make(map[uint64]sass.Instruction, len(wantFn.Instructions))
			for _, wi := range wantFn.Instructions {
				wantByPC[wi.Address] = wi
			}
			for _, gi := range gotFn.Instructions {
				wi, ok := wantByPC[gi.Address]
				if !ok {
					// Trailing NOP alignment padding omitted in some cuobjdump listings
					if gi.Opcode != "NOP" {
						t.Errorf("%s %s@%#x: unexpected non-NOP instruction %s %s", p.cubin, gotFn.Name, gi.Address, gi.Opcode, gi.Operands)
					}
					continue
				}
				totalChecked++
				di, err := sass.Decode(p.sm, gi.Encoding.Bytes())
				if err != nil {
					t.Fatalf("%s %s@%#x: Decode failed: %v", p.cubin, gotFn.Name, gi.Address, err)
				}
				rawInst := di.Instruction(gi.Address, gi.Encoding)
				wantOps := normalizeListingTargets(wi.Operands, wantFn)
				gotOps := normalizeListingTargets(gi.Operands, gotFn)
				if gi.Predicate != wi.Predicate || gi.Opcode != wi.Opcode || strings.TrimSpace(gotOps) != strings.TrimSpace(wantOps) {
					t.Errorf("%s %s@%#x mismatch:\n  native:   %s %s %s (raw: %s)\n  nvdisasm: %s %s %s",
						p.cubin, gotFn.Name, gi.Address, gi.Predicate, gi.Opcode, gotOps, rawInst.Operands, wi.Predicate, wi.Opcode, wantOps)
				}

				// Check register bounds & widths on every operand
				for _, op := range di.Operands {
					if op.HasReg {
						if op.Reg.Num < 0 || op.Reg.Num > 255 {
							t.Errorf("%s %s@%#x: register %v out of [0, 255]", p.cubin, gotFn.Name, gi.Address, op.Reg)
						}
						if op.Width < 1 || op.Width > 8 {
							t.Errorf("%s %s@%#x: operand %s width=%d out of [1, 8]", p.cubin, gotFn.Name, gi.Address, op.Text, op.Width)
						}
						if op.Width == 4 {
							sawWideLoad = true
						}
					}
					if op.Role == sass.OperandImmediate && op.Imm < 0 {
						sawNegativeImm = true
					}
					if op.Role == sass.OperandTarget && op.Imm < 0 {
						sawBackwardBranch = true
					}
				}

				// Verify DecodedInst.DefsUses agrees with DefsUses(Instruction) on covered opcodes
				if wantDefs, wantUses, covered := sass.DefsUses(gi); covered {
					gotDefs, gotUses := di.DefsUses()
					if !sameRegMultiset(gotDefs, wantDefs) || !sameRegMultiset(gotUses, wantUses) {
						t.Errorf("%s %s@%#x (%s %s) DefsUses mismatch:\n  DecodedInst: defs=%v uses=%v\n  DefsUses:    defs=%v uses=%v",
							p.cubin, gotFn.Name, gi.Address, gi.Opcode, gi.Operands, gotDefs, gotUses, wantDefs, wantUses)
					}
				}
			}
		}
	}

	// Also decode every instruction in standalone cubin.hex fixtures (sm_90a & sm_121/sm_121a)
	// and standalone -hex listings.
	standaloneCubins := []string{
		"testdata/kernels.cubin.hex",
		"../../host/elf/testdata/cuobjdump/kernels_sm90a.cubin.hex",
		"../../host/elf/testdata/cuobjdump/reqntid_sm90a.cubin.hex",
		"../../host/elf/testdata/cuobjdump/kernels_sm121a.cubin.hex",
		"../../host/elf/testdata/cuobjdump/reqntid_sm121a.cubin.hex",
	}
	for _, cbPath := range standaloneCubins {
		cb := readCubinHexFile(t, cbPath)
		cbDis, err := sass.DecodeCUBIN(cb)
		if err != nil {
			t.Fatalf("DecodeCUBIN(%s): %v", cbPath, err)
		}
		for _, fn := range cbDis.Functions {
			for _, gi := range fn.Instructions {
				totalChecked++
				di, err := sass.Decode(cbDis.Target, gi.Encoding.Bytes())
				if err != nil {
					t.Fatalf("%s %s@%#x: %v", cbPath, fn.Name, gi.Address, err)
				}
				if wantDefs, wantUses, covered := sass.DefsUses(gi); covered {
					gotDefs, gotUses := di.DefsUses()
					if !sameRegMultiset(gotDefs, wantDefs) || !sameRegMultiset(gotUses, wantUses) {
						t.Errorf("%s %s@%#x (%s %s) DefsUses mismatch:\n  DecodedInst: defs=%v uses=%v\n  DefsUses:    defs=%v uses=%v",
							cbPath, fn.Name, gi.Address, gi.Opcode, gi.Operands, gotDefs, gotUses, wantDefs, wantUses)
					}
				}
			}
		}
	}

	hexListings := []string{
		"testdata/sm121a-encoding.sass",
		"testdata/sm121a-loop-13.3.sass",
		"testdata/sm121a-loop-13.4.sass",
		"testdata/sm121a-reconvergence.sass",
		"../../tile/mega/testdata/golden/cross-2cta.sm_121a.sass",
		"../../tile/mega/testdata/golden/cta-1cta.sm_121a.sass",
		"../../tile/mega/testdata/golden/device-2cta.sm_121a.sass",
	}
	for _, path := range hexListings {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("read %s: %v", path, err)
		}
		dis, err := sass.Parse(bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("Parse(%s): %v", path, err)
		}
		for _, fn := range dis.Functions {
			rebuilt, err := sass.DecodeFunction("sm_121a", fn)
			if err != nil {
				t.Fatalf("DecodeFunction(%s, %s): %v", path, fn.Name, err)
			}
			for i, wi := range fn.Instructions {
				gi := rebuilt.Instructions[i]
				totalChecked++
				wantOps := normalizeListingTargets(wi.Operands, fn)
				gotOps := normalizeListingTargets(gi.Operands, rebuilt)
				if gi.Predicate != wi.Predicate || gi.Opcode != wi.Opcode || strings.TrimSpace(gotOps) != strings.TrimSpace(wantOps) {
					t.Errorf("%s %s@%#x mismatch:\n  native:   %s %s %s\n  nvdisasm: %s %s %s",
						path, fn.Name, wi.Address, gi.Predicate, gi.Opcode, gotOps, wi.Predicate, wi.Opcode, wantOps)
				}
			}
		}
	}

	if totalChecked < 1500 {
		t.Fatalf("checked only %d instructions across fixtures, want >= 1500", totalChecked)
	}
	if !sawNegativeImm {
		t.Error("expected at least one negative signed immediate across fixtures")
	}
	if !sawBackwardBranch {
		t.Error("expected at least one negative PC-relative branch offset across fixtures")
	}
	if !sawWideLoad {
		t.Error("expected at least one 128-bit (4-register) operand across fixtures")
	}
	t.Logf("verified 100%% native Decode agreement across %d fixture instructions", totalChecked)
}

func sameRegMultiset(a, b []sass.Register) bool {
	ca := uniqueSortedRegs(a)
	cb := uniqueSortedRegs(b)
	return slices.Equal(ca, cb)
}

func uniqueSortedRegs(in []sass.Register) []sass.Register {
	if len(in) == 0 {
		return nil
	}
	cp := slices.Clone(in)
	sort.Slice(cp, func(i, j int) bool {
		if cp[i].Class != cp[j].Class {
			return cp[i].Class < cp[j].Class
		}
		return cp[i].Num < cp[j].Num
	})
	out := cp[:0]
	for _, r := range cp {
		if len(out) == 0 || out[len(out)-1] != r {
			out = append(out, r)
		}
	}
	return out
}

func TestDecodeUnsupportedAndMalformed(t *testing.T) {
	var validNOP [16]byte
	binary.LittleEndian.PutUint64(validNOP[0:8], 0x0000000000007918)
	binary.LittleEndian.PutUint64(validNOP[8:16], 0x000fe20000000000)

	for _, badSM := range []string{"", "sm_50", "sm_75", "sm_80", "sm_89", "unknown"} {
		_, err := sass.Decode(badSM, validNOP)
		if !errors.Is(err, cuda.ErrUnsupported) {
			t.Errorf("Decode(%q) err = %v, want errors.Is(_, cuda.ErrUnsupported)", badSM, err)
		}
		if errors.Is(err, sass.ErrNoISATables) {
			t.Errorf("Decode(%q) err = %v, unexpectedly matched ErrNoISATables", badSM, err)
		}
	}

	var zeroWord [16]byte
	if _, err := sass.Decode("sm_121a", zeroWord); err == nil {
		t.Error("Decode accepted all-zero 128-bit word")
	} else if !errors.Is(err, sass.ErrNoISATables) && !strings.Contains(err.Error(), "zero") {
		t.Errorf("Decode(zeroWord) err = %v, want zero instruction word error", err)
	}

	stubFn := &sass.Function{
		Name:         "k",
		Instructions: []sass.Instruction{{Address: 0, Opcode: "NOP", Encoding: sass.Encoding{Lo: 0x7918, Hi: 0x000fe20000000000}}},
	}
	if _, err := sass.DecodeFunction("sm_80", stubFn); !errors.Is(err, cuda.ErrUnsupported) || errors.Is(err, sass.ErrNoISATables) {
		t.Errorf("DecodeFunction(\"sm_80\") err = %v, want cuda.ErrUnsupported without ErrNoISATables", err)
	}
	if _, err := sass.DecodeFunction("sm_121a", nil); err == nil || errors.Is(err, sass.ErrNoISATables) {
		t.Errorf("DecodeFunction(nil) err = %v, want non-nil nil-function error", err)
	}

	if _, err := sass.DecodeCUBIN(nil); err == nil || errors.Is(err, sass.ErrNoISATables) {
		t.Errorf("DecodeCUBIN(nil) err = %v, want non-nil malformed ELF error", err)
	}
	if _, err := sass.DecodeCUBIN([]byte("not an elf")); err == nil || errors.Is(err, sass.ErrNoISATables) {
		t.Errorf("DecodeCUBIN(non-ELF) err = %v, want non-nil malformed ELF error", err)
	}
}

func TestDecodeEdgeCasesAndRegressions(t *testing.T) {
	if _, err := sass.Decode("sm_121a", [16]byte{}); errors.Is(err, sass.ErrNoISATables) {
		t.Skipf("skipping native Decode edge cases: %v", err)
	}
	// 1. 64-bit ATOMG must decode .64 (not .U64) so ExtractEffects and AlignedAccesses
	// see an 8-byte global atomic rather than a 4-byte one.
	var atomg64 [16]byte
	binary.LittleEndian.PutUint64(atomg64[0:8], 0x80000004020679a8)
	binary.LittleEndian.PutUint64(atomg64[8:16], 0x002ea200081ef50a)
	diAtom, err := sass.Decode("sm_121a", atomg64)
	if err != nil {
		t.Fatalf("Decode(ATOMG.64): %v", err)
	}
	if diAtom.Opcode != "ATOMG.E.ADD.64.STRONG.GPU" {
		t.Fatalf("Decode(ATOMG.64) Opcode = %q, want %q", diAtom.Opcode, "ATOMG.E.ADD.64.STRONG.GPU")
	}
	// Bit-flipped sz=5 (INVALID5) must render .INVALID5 rather than silently masquerading as .32.
	var atomgInv [16]byte
	binary.LittleEndian.PutUint64(atomgInv[0:8], 0x80000004020679a8)
	binary.LittleEndian.PutUint64(atomgInv[8:16], (0x002ea200081ef50a&^(uint64(7)<<9))|(uint64(5)<<9))
	diInv, err := sass.Decode("sm_121a", atomgInv)
	if err != nil {
		t.Fatalf("Decode(ATOMG.INVALID5): %v", err)
	}
	if !strings.Contains(diInv.Opcode, ".INVALID5") {
		t.Errorf("Decode(ATOMG sz=5) Opcode = %q, want .INVALID5 modifier preserved", diInv.Opcode)
	}

	// Verify ExtractEffects and AlignedAccesses both see an 8-byte global atomic on ATOMG.64.
	fnAtom := &sass.Function{
		Name: "scale4",
		Instructions: []sass.Instruction{
			{Address: 0x00, Opcode: "LDC.64", Operands: "R2, c[0x0][0x380]"},
			{Address: 0x10, Opcode: diAtom.Opcode, Operands: "PT, R6, [R2.64], R4"},
			{Address: 0x20, Opcode: "EXIT"},
		},
	}
	eff, err := sass.ExtractEffects(fnAtom, sass.ParamLayout{
		Base:   0x380,
		Size:   8,
		Params: []sass.Param{{Ordinal: 0, Offset: 0, Size: 8}},
	})
	if err != nil {
		t.Fatalf("ExtractEffects(fnAtom): %v", err)
	}
	if len(eff.Params) != 1 || eff.Params[0].Align != 8 {
		t.Fatalf("ExtractEffects(ATOMG.64) = %+v, want Align=8", eff.Params)
	}
	alignCB := readCubinHexFile(t, "testdata/align/align.cubin.hex")
	alignEF, err := host_elf.OpenCubin(bytes.NewReader(alignCB))
	if err != nil {
		t.Fatal(err)
	}
	alignKs, err := host_elf.Kernels(alignEF)
	if err != nil {
		t.Fatal(err)
	}
	acc, err := sass.AlignedAccesses(fnAtom, alignKs[0])
	if err != nil {
		t.Fatalf("AlignedAccesses(fnAtom): %v", err)
	}
	if len(acc) != 1 || acc[0].Width != 8 {
		t.Fatalf("AlignedAccesses(ATOMG.64) = %+v, want 1 access with Width=8", acc)
	}

	// 2. S2R range & last-alias special registers (SR200, SR_MACHINE_ID_1, SR_SW_SCRATCH).
	for _, tc := range []struct {
		sr   uint64
		want string
	}{
		{24, "SR_SW_SCRATCH"},
		{25, "SR_MACHINE_ID_1"},
		{200, "SR200"},
	} {
		var s2rWord [16]byte
		binary.LittleEndian.PutUint64(s2rWord[0:8], 0x0000000000047919)
		binary.LittleEndian.PutUint64(s2rWord[8:16], 0x000e220000000000|(tc.sr<<8))
		di, err := sass.Decode("sm_121a", s2rWord)
		if err != nil {
			t.Fatalf("Decode(S2R sr=%d): %v", tc.sr, err)
		}
		got := di.Instruction(0, sass.Encoding{}).Operands
		if got != "R4, "+tc.want {
			t.Errorf("Decode(S2R sr=%d) operands = %q, want %q", tc.sr, got, "R4, "+tc.want)
		}
	}

	// 3. Dotted field *dstfmt.srcfmt on F2F.F32.F64: valid 26 decodes F2F.F32.F64, invalid 0 rejects.
	cb := readCubinHexFile(t, "../../host/elf/testdata/cuobjdump/kernels_sm121a.cubin.hex")
	dis, err := sass.DecodeCUBIN(cb)
	if err != nil {
		t.Fatal(err)
	}
	fn := dis.Function("bounded")
	var f2fEnc sass.Encoding
	for _, in := range fn.Instructions {
		if in.Address == 0xd0 {
			if in.Opcode != "F2F.F32.F64" {
				t.Fatalf("bounded@0xd0 Opcode = %q, want F2F.F32.F64", in.Opcode)
			}
			f2fEnc = in.Encoding
		}
	}
	if !f2fEnc.Present() {
		t.Fatal("missing bounded@0xd0 encoding")
	}
	// Clear bits [86:84, 77:75] (Hi bits [22:20, 13:11]) to 0, an invalid *dstfmt.srcfmt value.
	badHi := f2fEnc.Hi &^ ((uint64(7) << 20) | (uint64(7) << 11))
	var badF2F [16]byte
	binary.LittleEndian.PutUint64(badF2F[0:8], f2fEnc.Lo)
	binary.LittleEndian.PutUint64(badF2F[8:16], badHi)
	if _, err := sass.Decode("sm_121a", badF2F); err == nil {
		t.Error("Decode accepted out-of-enum hidden *dstfmt.srcfmt=0 on f2f_f64_downconvert")
	}
}

var (
	genStrBlobRE = regexp.MustCompile(`strBlob:\s*("(?:\\.|[^"\\])*"),`)
	genStrOffRE  = regexp.MustCompile(`strOff:\s*\[\]uint32\{([^}]*)\}`)
	genNameRE    = regexp.MustCompile(`^[A-Za-z0-9_.]*$`)
)

func TestNoDescriptorTextCommitted(t *testing.T) {
	// Construct forbidden descriptor markers without embedding them literally
	// on one line in this test file.
	forbidden := []string{
		"FORMAT" + " PREDICATE",
		"ILLEGAL_INSTR_" + "ENCODING_ERROR",
		"OOR_REG_" + "ERROR",
		"MISALIGNED_REG_" + "ERROR",
		"OPERATION " + "PROPERTIES",
		"OPERATION " + "PREDICATES",
	}

	genCount := 0
	err := filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		// internal/gensasstables/main.go switches on section-header names when
		// parsing the local gitignored cache; check it for FORMAT/ERROR prose
		// while checking every other file against the full marker list.
		isGenParser := filepath.ToSlash(path) == "internal/gensasstables/main.go"
		if !strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, ".md") {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		text := string(data)
		for _, marker := range forbidden {
			if isGenParser && strings.HasPrefix(marker, "OPERATION ") {
				continue
			}
			if strings.Contains(text, marker) {
				t.Errorf("%s contains forbidden descriptor text marker %q", path, marker)
			}
		}
		if strings.HasSuffix(path, ".gen.go") {
			genCount++
			bm := genStrBlobRE.FindStringSubmatch(text)
			om := genStrOffRE.FindStringSubmatch(text)
			if bm == nil || om == nil {
				t.Fatalf("%s: missing strBlob or strOff", path)
			}
			blob, err := strconv.Unquote(bm[1])
			if err != nil {
				t.Fatalf("%s: unquote strBlob: %v", path, err)
			}
			offFields := strings.FieldsFunc(om[1], func(r rune) bool { return r == ',' || r == ' ' || r == '\n' || r == '\t' })
			offs := make([]int, len(offFields))
			for i, f := range offFields {
				offs[i], err = strconv.Atoi(f)
				if err != nil {
					t.Fatalf("%s: parse strOff[%d]: %v", path, i, err)
				}
			}
			// Every string is an opcode, enum, slot or field name. Anything
			// else (operand syntax, expressions, prose) is descriptor text.
			for i := 0; i+1 < len(offs); i++ {
				s := blob[offs[i]:offs[i+1]]
				if !genNameRE.MatchString(s) {
					t.Errorf("%s: strBlob[%d] = %q is not a plain name", path, i, s)
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	linkedCount := 0
	for _, sm := range []string{"sm_90a", "sm_100a", "sm_121a"} {
		if _, probeErr := sass.Decode(sm, [16]byte{}); !errors.Is(probeErr, sass.ErrNoISATables) {
			linkedCount++
		}
	}
	if genCount < linkedCount {
		t.Errorf("found %d .gen.go files while %d ISA architecture tables are linked", genCount, linkedCount)
	}
}

// TestDecodePrimaryInvalidBeatsAlternate checks that primary (!ALTERNATE)
// classes whose visible modifier enum resolves to an "INVALID*" symbol (such as
// FMUL.INVALID0 and HMUL2.INVALID1 on single-bit-flipped sm_121a words) rank
// ahead of competing ALTERNATE classes (FMUL32I, HMUL2_32I), matching nvdisasm
// 13.5.
func TestDecodePrimaryInvalidBeatsAlternate(t *testing.T) {
	if _, err := sass.Decode("sm_121a", [16]byte{}); errors.Is(err, sass.ErrNoISATables) {
		t.Skipf("skipping without local ISA tables: %v", err)
	}
	for _, tc := range []struct {
		name       string
		lo, hi     uint64
		wantMnem   string
		wantOpcode string
	}{
		{
			name:       "FMUL.INVALID0_beats_FMUL32I",
			lo:         0x00000003020f7820,
			hi:         0x000fc600078e02ff,
			wantMnem:   "FMUL",
			wantOpcode: "FMUL.INVALID0",
		},
		{
			name:       "HMUL2.INVALID1_beats_HMUL2_32I",
			lo:         0x00000003000a7832,
			hi:         0x000fd600078ec0ff,
			wantMnem:   "HMUL2",
			wantOpcode: "HMUL2.INVALID1",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var w [16]byte
			binary.LittleEndian.PutUint64(w[0:8], tc.lo)
			binary.LittleEndian.PutUint64(w[8:16], tc.hi)
			d, err := sass.Decode("sm_121a", w)
			if err != nil {
				t.Fatalf("Decode: %v", err)
			}
			if d.Alternate {
				t.Errorf("Decode selected ALTERNATE class %s (%s), want primary %s", d.Class, d.Mnemonic, tc.wantMnem)
			}
			if d.Mnemonic != tc.wantMnem || d.Opcode != tc.wantOpcode {
				t.Errorf("Decode = (%s, %s), want (%s, %s)", d.Mnemonic, d.Opcode, tc.wantMnem, tc.wantOpcode)
			}
		})
	}
}
