package sass

import (
	"bytes"
	"encoding/hex"
	"os"
	"strings"
	"testing"
)

func mustParseEquiv(t *testing.T, text string) *Disassembly {
	t.Helper()
	d, err := Parse(strings.NewReader(text))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	return d
}

func mustReadCubinHex(t *testing.T, path string) []byte {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile(%s): %v", path, err)
	}
	b, err := hex.DecodeString(strings.Join(strings.Fields(string(raw)), ""))
	if err != nil {
		t.Fatalf("DecodeString(%s): %v", path, err)
	}
	return b
}

// TestDecodeLiftsPureOpsAndRefusesSideEffects checks that pure instructions
// lift to canonical uninterpreted DAG nodes across register renaming, UR/R
// migration, and native Decode-backed CUBINs, while unmodeled instructions
// with side effects abstain with Unknown.
func TestDecodeLiftsPureOpsAndRefusesSideEffects(t *testing.T) {
	// 1. Native DecodeCUBIN vs Parse equivalence and decoded 64-bit register
	// width sensitivity on sm121a-roundtrip.cubin.hex (when SM120 ISA tables are linked).
	if _, err := tableForSM("sm_121a"); err == nil {
		cb := mustReadCubinHex(t, "testdata/roundtrip/sm121a-roundtrip.cubin.hex")
		nativeDis, err := DecodeCUBIN(cb)
		if err != nil {
			t.Fatalf("DecodeCUBIN: %v", err)
		}
		sassBytes, err := os.ReadFile("testdata/roundtrip/sm121a-roundtrip.sass")
		if err != nil {
			t.Fatalf("ReadFile: %v", err)
		}
		textDis, err := Parse(bytes.NewReader(sassBytes))
		if err != nil {
			t.Fatalf("Parse: %v", err)
		}
		for _, res := range CompareAll(nativeDis, textDis) {
			if res.Verdict != Equal || len(res.Assumes) > 0 {
				t.Fatalf("DecodeCUBIN vs Parse on %s: got %v, want Equal", res.Function, res)
			}
		}

		// Mutating the high register R3 of the 64-bit addend R2 in encoded
		// IMAD.WIDE.U32 R2, R7, 0x4, R2 must be caught via Decode's dop.Width == 2.
		intmixOrig := nativeDis.Function("intmix")
		if intmixOrig == nil {
			t.Fatal("missing intmix in sm121a-roundtrip.cubin.hex")
		}
		intmixHiMut := *intmixOrig
		intmixHiMut.Instructions = make([]Instruction, 0, len(intmixOrig.Instructions)+1)
		insertedHi := false
		for _, in := range intmixOrig.Instructions {
			intmixHiMut.Instructions = append(intmixHiMut.Instructions, in)
			if strings.HasPrefix(in.Opcode, "LDC.64") && strings.HasPrefix(in.Operands, "R2,") {
				// Clobber R3 (high 32-bit word of R2 pair) right before IMAD.WIDE.U32.
				intmixHiMut.Instructions = append(intmixHiMut.Instructions, Instruction{
					Address:  in.Address + 4,
					Opcode:   "MOV",
					Operands: "R3, 0x1",
				})
				insertedHi = true
			}
		}
		for i := range intmixHiMut.Instructions {
			intmixHiMut.Instructions[i].Address = uint64(i) * 0x10
		}
		if !insertedHi {
			t.Fatal("did not find LDC.64 R2 in intmix")
		}
		if got := CompareEquiv(intmixOrig, &intmixHiMut); got.Verdict != Different {
			t.Fatalf("high-word clobber before encoded IMAD.WIDE: got %v, want Different", got)
		}
	}

	if _, err := tableForSM("sm_90a"); err == nil {
		// SM90a HGMMA gdesc[UR12] must decode as gdesc[UR12] with UR12..UR15 read,
		// so mutating UR14 (matrix B descriptor low word) never compares Equal.
		hgmmaWord := Encoding{Lo: 0x01e000000c1879f0, Hi: 0x000fe20008701818}
		decHGMMA, err := Decode("sm_90a", hgmmaWord.Bytes())
		if err != nil {
			t.Fatalf("Decode(sm_90a HGMMA): %v", err)
		}
		if len(decHGMMA.Operands) != 3 || decHGMMA.Operands[1].Text != "gdesc[UR12]" || decHGMMA.Operands[1].Role != OperandAddress {
			t.Fatalf("Decode(sm_90a HGMMA) operands = %+v, want gdesc[UR12] OperandAddress", decHGMMA.Operands)
		}
		if decHGMMA.Operands[0].Width != 64 || decHGMMA.Operands[2].Width != 64 {
			t.Fatalf("Decode(sm_90a HGMMA) Rd/Rc widths = (%d, %d), want (64, 64)", decHGMMA.Operands[0].Width, decHGMMA.Operands[2].Width)
		}
		if defs, uses := decHGMMA.DefsUses(); len(defs) != 64 || len(uses) != 68 {
			t.Fatalf("Decode(sm_90a HGMMA) DefsUses counts = (%d, %d), want (64, 68)", len(defs), len(uses))
		}
		hgmmaBase := mustParseEquiv(t, sass(prologue+`
ULDC.64 UR12, c[0x0][0x220]
ULDC.64 UR14, c[0x0][0x228]
MOV R24, RZ
STG.E desc[UR4][R4.64], R24
EXIT`)).Functions[0]
		// Splice the binary-encoded HGMMA.64x128x16.F32.BF16 before STG.E.
		withHGMMA := func(clobberUR14 bool) *Function {
			fn := cloneFunction(hgmmaBase)
			var ins []Instruction
			for _, in := range fn.Instructions {
				if BaseOpcode(in.Opcode) == "STG" {
					if clobberUR14 {
						ins = append(ins, Instruction{Opcode: "UMOV", Operands: "UR14, 0x80000"})
					}
					ins = append(ins, decHGMMA.Instruction(0, hgmmaWord))
				}
				ins = append(ins, in)
			}
			for i := range ins {
				ins[i].Address = uint64(i) * 0x10
			}
			fn.Instructions = ins
			return fn
		}
		if got := CompareEquiv(withHGMMA(false), withHGMMA(true)); got.Verdict == Equal {
			t.Fatalf("UR14 clobber before encoded SM90a HGMMA gdesc[UR12] compared Equal: %v", got)
		}
	}

	// 2. Pure uninterpreted ops and UR/UP <-> R/P migration compare Equal when
	// renamed/migrated, and Different when an operand changes.
	pureTests := []struct {
		name          string
		before, after string
		want          EquivVerdict
	}{
		{
			name: "pure BFE BFI DP4A SHFL F2FP lifted across renaming",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDG.E R7, desc[UR4][R2.64+0x4]
BFE.U32 R8, R6, 0x804
BFI R9, R8, 0x408, R7
DP4A.S32.S32 R10, R9, R6, R7
SHFL.BFLY PT, R11, R10, 0x1, 0x1f
I2F.F32.S32 R12, R11
F2FP.BF16.F32.PACK_AB R13, R12, R6
STG.E desc[UR4][R4.64], R13
EXIT`,
			after: prologue + `
LDG.E R20, desc[UR4][R2.64+0x4]
LDG.E R18, desc[UR4][R2.64]
UBFE.U32 UR8, R18, 0x804
BFI R21, UR8, 0x408, R20
DP4A.S32.S32 R22, R21, R18, R20
SHFL.BFLY PT, R23, R22, 0x1, 0x1f
I2F.F32.S32 R24, R23
F2FP.BF16.F32.PACK_AB R25, R24, R18
STG.E desc[UR4][R4.64], R25
EXIT`,
			want: Equal,
		},
		{
			name: "pure F2FP.PACK_AB non-commutative halves swapped",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDG.E R7, desc[UR4][R2.64+0x4]
F2FP.BF16.F32.PACK_AB R8, R6, R7
STG.E desc[UR4][R4.64], R8
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDG.E R7, desc[UR4][R2.64+0x4]
F2FP.BF16.F32.PACK_AB R8, R7, R6
STG.E desc[UR4][R4.64], R8
EXIT`,
			want: Different,
		},
		{
			name: "UR/UP and R/P address and integer ops unified",
			before: `
LDC R1, c[0x0][0x28]
ULDC.64 UR4, c[0x0][0x208]
S2R R0, SR_TID.X
S2UR UR6, SR_CTAID.X
ULDC.64 UR8, c[0x0][0x210]
UIMAD UR7, UR6, 0x80, URZ
IADD3 R10, R0, UR7, RZ
SHF.R.S32.HI R11, RZ, 0x1f, R10
LEA R12, P0, R10, UR8, 0x2
LEA.HI.X R13, R10, UR9, R11, 0x2, P0
UVIMNMX UR11, UR6, 0x4, !UPT
VIADDMNMX R14, R0, UR11, 0xff, !PT
STG.E desc[UR4][R12.64], R14
EXIT`,
			after: `
LDC R1, c[0x0][0x28]
ULDC.64 UR4, c[0x0][0x208]
S2R R0, SR_TID.X
S2R R6, SR_CTAID.X
LDC.64 R8, c[0x0][0x210]
IMAD R7, R6, 0x80, RZ
IADD3 R10, R0, R7, RZ
IMAD.WIDE R12, R10, 0x4, R8
IMNMX R11, R6, 0x4, !PT
IADD3 R15, R0, R11, RZ
VIMNMX R14, R15, 0xff, !PT
STG.E desc[UR4][R12.64], R14
EXIT`,
			want: Equal,
		},
		{
			name: "IMAD.HI power-of-two shift matches IMAD.WIDE high word",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDC.64 R8, c[0x0][0x220]
IMAD.HI.U32 R11, R6, 0x4, R8
IMAD.U32 R10, R6, 0x4, R8
STG.E desc[UR4][R10.64], R6
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDC.64 R8, c[0x0][0x220]
IMAD.WIDE.U32 R10, R6, 0x4, R8
STG.E desc[UR4][R10.64], R6
EXIT`,
			want: Equal,
		},
		{
			name: "SHF.L.U64.HI plus 2-dst IADD3/IADD3.X matches LEA/LEA.HI.X",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDC.64 R8, c[0x0][0x220]
SHF.R.S32.HI R7, RZ, 0x1f, R6
SHF.L.U32 R10, R6, 0x2, RZ
SHF.L.U64.HI R11, R6, 0x2, R7
IADD3 R12, P0, R10, R8, RZ
IADD3.X R13, R11, R9, RZ, P0, !PT
STG.E desc[UR4][R12.64], R6
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDC.64 R8, c[0x0][0x220]
LEA R12, P0, R6, R8, 0x2
LEA.HI.X.SX32 R13, R6, R9, 0x2, P0
STG.E desc[UR4][R12.64], R6
EXIT`,
			want: Equal,
		},
	}

	for _, tt := range pureTests {
		t.Run(tt.name, func(t *testing.T) {
			b := mustParseEquiv(t, sass(tt.before))
			a := mustParseEquiv(t, sass(tt.after))
			got := CompareEquiv(b.Functions[0], a.Functions[0])
			if got.Verdict != tt.want {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
		})
	}

	// 3. Side-effecting or zero-destination unmodeled ops must abstain (Unknown),
	// never Equal, even when identical on both sides.
	sideEffectCases := []struct {
		name string
		inst string
	}{
		{"surface store SUST", "SUST.P [R6], R7, 0x0"},
		{"grid dependency control", "GRIDDEPCONTROL.LAUNCH_DEPENDENTS"},
		{"tensor memory load LDTM", "LDTM.x4 R8, [0x0]"},
		{"tensor memory store STTM", "STTM.x4 [0x0], R8"},
		{"trap instruction", "TRAP 0x1"},
		{"breakpoint BPT", "BPT.TRAP 0x1"},
		{"unmodeled zero-dst op", "CUSTOMSYNC 0x0"},
		{"unmodeled memory bracket op", "CUSTOMLD R8, [R2.64]"},
	}
	for _, sc := range sideEffectCases {
		t.Run("refuses_"+sc.name, func(t *testing.T) {
			src := sass(prologue + "\nLDG.E R6, desc[UR4][R2.64]\nMOV R7, 0x1\n" + sc.inst + "\nSTG.E desc[UR4][R4.64], R6\nEXIT")
			d1 := mustParseEquiv(t, src)
			d2 := mustParseEquiv(t, src)
			got := CompareEquiv(d1.Functions[0], d2.Functions[0])
			if got.Verdict != Unknown {
				t.Fatalf("%s: got %v, want Unknown (must never return Equal on unmodeled side effects)", sc.name, got)
			}
		})
	}
}

// TestWrongPRMTAndRebiasControls verifies that bit-routing, scale-rebias,
// overlapping-bit OR, and packed-predicate bit-index bugs return Different
// (or Unknown where non-injective), never Equal.
func TestWrongPRMTAndRebiasControls(t *testing.T) {
	tests := []struct {
		name          string
		before, after string
		want          EquivVerdict
	}{
		{
			name: "wrong PRMT byte select returns Different",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDG.E R7, desc[UR4][R2.64+0x4]
PRMT R8, R6, 0x4163, R7
STG.E desc[UR4][R4.64], R8
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDG.E R7, desc[UR4][R2.64+0x4]
PRMT R8, R6, 0x4162, R7
STG.E desc[UR4][R4.64], R8
EXIT`,
			want: Different,
		},
		{
			name: "wrong E4M3 to BF16 rebias constant 0x7800 vs 0x7700 returns Different",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LOP3.LUT R7, R6, 0x7f, RZ, 0xc0, !PT
SHF.L.U32 R8, R7, 0x4, RZ
IADD3 R9, R8, 0x7700, RZ
STG.E desc[UR4][R4.64], R9
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
SHF.L.U32 R10, R6, 0x4, RZ
LOP3.LUT R11, R10, 0x7f0, RZ, 0xc0, !PT
IADD3 R12, R11, 0x7800, RZ
STG.E desc[UR4][R4.64], R12
EXIT`,
			want: Different,
		},
		{
			name: "correct E4M3 to BF16 rebias 0x7700 across shift-mask order returns Equal",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LOP3.LUT R7, R6, 0x7f, RZ, 0xc0, !PT
SHF.L.U32 R8, R7, 0x4, RZ
IADD3 R9, R8, 0x7700, RZ
STG.E desc[UR4][R4.64], R9
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
SHF.L.U32 R10, R6, 0x4, RZ
LOP3.LUT R11, R10, 0x7f0, RZ, 0xc0, !PT
IADD3 R12, R11, 0x7700, RZ
STG.E desc[UR4][R4.64], R12
EXIT`,
			want: Equal,
		},
		{
			name: "disjoint-bit LOP3 OR equals IADD3",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LOP3.LUT R7, R6, 0x0f, RZ, 0xc0, !PT
LOP3.LUT R8, R6, 0xf0, RZ, 0xc0, !PT
LOP3.LUT R9, R7, R8, RZ, 0xfc, !PT
STG.E desc[UR4][R4.64], R9
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
LOP3.LUT R7, R6, 0x0f, RZ, 0xc0, !PT
LOP3.LUT R8, R6, 0xf0, RZ, 0xc0, !PT
IADD3 R9, R7, R8, RZ
STG.E desc[UR4][R4.64], R9
EXIT`,
			want: Equal,
		},
		{
			name: "overlapping-bit LOP3 OR must NOT equal IADD3",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LOP3.LUT R7, R6, 0x1f, RZ, 0xc0, !PT
LOP3.LUT R8, R6, 0x10, RZ, 0xc0, !PT
LOP3.LUT R9, R7, R8, RZ, 0xfc, !PT
STG.E desc[UR4][R4.64], R9
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
LOP3.LUT R7, R6, 0x1f, RZ, 0xc0, !PT
LOP3.LUT R8, R6, 0x10, RZ, 0xc0, !PT
IADD3 R9, R7, R8, RZ
STG.E desc[UR4][R4.64], R9
EXIT`,
			want: Unknown,
		},
		{
			name: "P2R predicate saved in bit 1 vs GPR bit 4 matches when tested at same bit",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
ISETP.GT.AND P1, PT, R6, 0x0, PT
ISETP.GT.AND P2, PT, R6, 0xa, PT
P2R R8, PR, RZ, 0x6
LOP3.LUT R9, R8, 0x2, RZ, 0xc0, !PT
ISETP.NE.AND P0, PT, R9, RZ, PT
SEL R10, 0x1, RZ, P0
STG.E desc[UR4][R4.64], R10
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
ISETP.GT.AND P1, PT, R6, 0x0, PT
SEL R8, 0x10, RZ, P1
LOP3.LUT R9, R8, 0x10, RZ, 0xc0, !PT
ISETP.NE.AND P0, PT, R9, RZ, PT
SEL R10, 0x1, RZ, P0
STG.E desc[UR4][R4.64], R10
EXIT`,
			want: Equal,
		},
		{
			name: "predicate restored from wrong P2R bit returns Different",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
FSETP.GT.AND P0, PT, R6, RZ, PT
FSETP.GT.AND P1, PT, R6, 1.0, PT
P2R R8, PR, RZ, 0x3
LOP3.LUT R9, R8, 0x2, RZ, 0xc0, !PT
ISETP.NE.AND P2, PT, R9, RZ, PT
SEL R10, R6, RZ, P2
FADD R11, R10, 1.0
STG.E desc[UR4][R4.64], R11
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
FSETP.GT.AND P0, PT, R6, RZ, PT
FSETP.GT.AND P1, PT, R6, 1.0, PT
P2R R8, PR, RZ, 0x3
LOP3.LUT R9, R8, 0x1, RZ, 0xc0, !PT
ISETP.NE.AND P2, PT, R9, RZ, PT
SEL R10, R6, RZ, P2
FADD R11, R10, 1.0
STG.E desc[UR4][R4.64], R11
EXIT`,
			want: Different,
		},
		{
			name: "direct single-bit P2R predicate bit 1 vs bit 0 returns Different",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
FSETP.GT.AND P0, PT, R6, RZ, PT
FSETP.GT.AND P1, PT, R6, 1.0, PT
P2R R8, PR, RZ, 0x2
ISETP.NE.AND P2, PT, R8, RZ, PT
SEL R10, R6, RZ, P2
FADD R11, R10, 1.0
STG.E desc[UR4][R4.64], R11
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
FSETP.GT.AND P0, PT, R6, RZ, PT
FSETP.GT.AND P1, PT, R6, 1.0, PT
P2R R8, PR, RZ, 0x1
ISETP.NE.AND P2, PT, R8, RZ, PT
SEL R10, R6, RZ, P2
FADD R11, R10, 1.0
STG.E desc[UR4][R4.64], R11
EXIT`,
			want: Different,
		},
		{
			name: "disjoint STS and STG hardware spaces commute",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
STG.E desc[UR4][R4.64], R6
STS [R0], R6
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
STS [R0], R6
STG.E desc[UR4][R4.64], R6
EXIT`,
			want: Equal,
		},
		{
			name: "multi-run trailing-zero LOP3 mask 0x12345678 scaled without stack overflow",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LOP3.LUT R8, R6, 0x12345678, RZ, 0xc0, !PT
SHF.L.U32 R9, R8, 0x1, RZ
STG.E desc[UR4][R4.64], R9
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
SHF.R.U32.HI R8, RZ, 0x3, R6
LOP3.LUT R8, R8, 0x2468acf, RZ, 0xc0, !PT
SHF.L.U32 R9, R8, 0x4, RZ
STG.E desc[UR4][R4.64], R9
EXIT`,
			want: Equal,
		},
		{
			name: "multi-run trailing-zero LOP3 mask perturbed bit never Equal",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LOP3.LUT R8, R6, 0x12345678, RZ, 0xc0, !PT
SHF.L.U32 R9, R8, 0x1, RZ
STG.E desc[UR4][R4.64], R9
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
LOP3.LUT R8, R6, 0x12345670, RZ, 0xc0, !PT
SHF.L.U32 R9, R8, 0x1, RZ
STG.E desc[UR4][R4.64], R9
EXIT`,
			want: Unknown,
		},
		{
			name: "UIADD3.64 high-word UR7 clobber never Equal",
			before: prologue + `
ULDC.64 UR6, c[0x0][0x220]
ULDC.64 UR10, c[0x0][0x228]
ULDC.64 UR12, c[0x0][0x230]
UIADD3.64 UR8, UP0, UP1, UR6, UR10, UR12
MOV R8, UR8
MOV R9, UR9
STG.E.64 desc[UR4][R4.64], R8
EXIT`,
			after: prologue + `
ULDC.64 UR6, c[0x0][0x220]
UMOV UR7, 0x1
ULDC.64 UR10, c[0x0][0x228]
ULDC.64 UR12, c[0x0][0x230]
UIADD3.64 UR8, UP0, UP1, UR6, UR10, UR12
MOV R8, UR8
MOV R9, UR9
STG.E.64 desc[UR4][R4.64], R8
EXIT`,
			want: Unknown,
		},
		{
			name: "narrow STG.E.U8 ignores high-byte addend differences",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
IADD3 R8, R6, 0x100, RZ
STG.E.U8 desc[UR4][R4.64], R8
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
IADD3 R8, R6, 0x200, RZ
STG.E.U8 desc[UR4][R4.64], R8
EXIT`,
			want: Equal,
		},
		{
			name: "narrow STG.E.U8 catches low-byte addend difference",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
IADD3 R8, R6, 0x1, RZ
STG.E.U8 desc[UR4][R4.64], R8
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
IADD3 R8, R6, 0x2, RZ
STG.E.U8 desc[UR4][R4.64], R8
EXIT`,
			want: Unknown,
		},
		{
			name: "narrow STG.E.U16 ignores upper PRMT bytes",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
PRMT R8, R6, 0x3201, RZ
STG.E.U16 desc[UR4][R4.64], R8
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
PRMT R8, R6, 0x1101, RZ
STG.E.U16 desc[UR4][R4.64], R8
EXIT`,
			want: Equal,
		},
		{
			name: "narrow STG.E.U16 catches low PRMT byte difference",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
PRMT R8, R6, 0x3201, RZ
STG.E.U16 desc[UR4][R4.64], R8
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
PRMT R8, R6, 0x3202, RZ
STG.E.U16 desc[UR4][R4.64], R8
EXIT`,
			want: Different,
		},
		{
			name: "narrow LDG.E.U8 PRMT on zero-extended high bytes never false Different",
			before: prologue + `
LDG.E.U8 R6, desc[UR4][R2.64]
PRMT R8, R6, 0x4404, RZ
STG.E desc[UR4][R4.64], R8
EXIT`,
			after: prologue + `
LDG.E.U8 R6, desc[UR4][R2.64]
PRMT R8, R6, 0x1101, RZ
STG.E desc[UR4][R4.64], R8
EXIT`,
			want: Unknown,
		},
		{
			name: "narrow I2F.F32.U8 on PRMT differing only in high bytes never false Different",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
PRMT R8, R6, 0x3201, RZ
I2F.F32.U8 R9, R8
STG.E desc[UR4][R4.64], R9
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
PRMT R8, R6, 0x1101, RZ
I2F.F32.U8 R9, R8
STG.E desc[UR4][R4.64], R9
EXIT`,
			want: Unknown,
		},
		{
			name: "sub-word STL.U8 on stack slot does not alias full 32-bit STL",
			before: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDG.E R7, desc[UR4][R2.64+0x4]
STL [R1+0x10], R6
STL.U8 [R1+0x10], R7
LDL R8, [R1+0x10]
STG.E desc[UR4][R4.64], R8
EXIT`,
			after: prologue + `
LDG.E R6, desc[UR4][R2.64]
LDG.E R7, desc[UR4][R2.64+0x4]
STL [R1+0x10], R6
STL [R1+0x10], R7
LDL R8, [R1+0x10]
STG.E desc[UR4][R4.64], R8
EXIT`,
			want: Unknown,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b := mustParseEquiv(t, sass(tt.before))
			a := mustParseEquiv(t, sass(tt.after))
			got := CompareEquiv(b.Functions[0], a.Functions[0])
			if got.Verdict == Equal && tt.want != Equal {
				t.Fatalf("got Equal on negative control %s: %v", tt.name, got)
			}
			if got.Verdict != tt.want {
				t.Fatalf("got %v, want %v", got, tt.want)
			}
		})
	}
}

// TestRegisterLimitFormerUnknownsNowEqual verifies that the committed
// -maxrregcount pairs previously left Unknown in TestRegisterLimitNotDifferent
// now resolve to Equal without uninitialized-register assumptions.
func TestRegisterLimitFormerUnknownsNowEqual(t *testing.T) {
	for _, pair := range [][2]string{
		{"moe8_qkv_gate3.r255", "moe8_qkv_gate3.r96"},
		{"moe8_router_hilo1.r255", "moe8_router_hilo1.r64"},
	} {
		before, after := parse(t, listing(t, pair[0])), parse(t, listing(t, pair[1]))
		for _, r := range CompareAll(before, after) {
			if r.Verdict != Equal || len(r.Assumes) > 0 {
				t.Errorf("%s against %s: got %v, want Equal", pair[0], pair[1], r)
			}
		}
	}
}
