package sass_test

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/nvdisasmoracle"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// TestCaveAsmNvdisasmGate checks every instruction encoder in cave_asm.go and
// patch.go, plus the full [sass.AssembleFlightCave] entry/exit trampoline,
// directly against a live nvdisasm oracle without embedded nvdisasm goldens.
//
// Run with:
//
//	NVDISASM_CMD="ssh gpu-host /usr/local/cuda-13.5/bin/nvdisasm" \
//	NVDISASM_CACHE=$HOME/tmp/lib/20261119-sass-foundation/oracle-cache \
//	go test -count=1 -v -run TestCaveAsmNvdisasmGate ./x/isa/sass
func TestCaveAsmNvdisasmGate(t *testing.T) {
	oracle, ok := nvdisasmoracle.FromEnv()
	if !ok {
		t.Skipf("set %s to run live nvdisasm cave_asm gate", nvdisasmoracle.EnvCommand)
	}
	ctx := context.Background()

	noBar := func(stall uint8, yield bool) sass.ControlCode {
		return sass.ControlCode{
			Stall:        stall,
			Yield:        yield,
			WriteBarrier: sass.NoBarrier,
			ReadBarrier:  sass.NoBarrier,
		}
	}

	type encoderCase struct {
		name     string
		build    func(pc uint64) (sass.Encoding, error)
		wantPred string
		wantBase string
		wantMods []string
		wantSubs []string // exact substrings required in nvdisasm's normalized operands
	}

	var cases []encoderCase
	add := func(c encoderCase) { cases = append(cases, c) }

	// 1. EncodeNOP
	add(encoderCase{
		name:     "NOP_unguarded",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeNOP("", noBar(0, false)) },
		wantBase: "NOP",
	})
	add(encoderCase{
		name:     "NOP_pred_neg",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeNOP("!P2", noBar(4, true)) },
		wantPred: "@!P2",
		wantBase: "NOP",
	})

	// 2. EncodeMOVImm32
	add(encoderCase{
		name:     "MOVImm32_R12",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeMOVImm32(12, 0x12345678, "", noBar(1, true)) },
		wantBase: "MOV",
		wantSubs: []string{"R12", "0x12345678"},
	})
	add(encoderCase{
		name:     "MOVImm32_pred_R31",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeMOVImm32(31, 0xdeadbeef, "P1", noBar(2, true)) },
		wantPred: "@P1",
		wantBase: "MOV",
		wantSubs: []string{"R31", "0xdeadbeef"},
	})

	// 3. EncodeUMOVImm32 (uniform datapath guard predicate prints as @UPn)
	add(encoderCase{
		name:     "UMOVImm32_UR6",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeUMOVImm32(6, 0xfeedface, "", noBar(1, true)) },
		wantBase: "UMOV",
		wantSubs: []string{"UR6", "0xfeedface"},
	})
	add(encoderCase{
		name:     "UMOVImm32_pred_UR14",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeUMOVImm32(14, 0x1, "P0", noBar(6, true)) },
		wantPred: "@UP0",
		wantBase: "UMOV",
		wantSubs: []string{"UR14", "0x1"},
	})

	// 4. EncodeMOVUR
	add(encoderCase{
		name:     "MOVUR_R8_UR6",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeMOVUR(8, 6, "", noBar(6, true)) },
		wantBase: "MOV",
		wantSubs: []string{"R8", "UR6"},
	})
	add(encoderCase{
		name:     "MOVUR_negpred_R20_UR12",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeMOVUR(20, 12, "!P3", noBar(6, true)) },
		wantPred: "@!P3",
		wantBase: "MOV",
		wantSubs: []string{"R20", "UR12"},
	})

	// 5. EncodeLDCU64 (uniform datapath guard predicate prints as @UPn)
	add(encoderCase{
		name:     "LDCU64_UR4_0x358",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeLDCU64(4, 0x358, "", noBar(1, true)) },
		wantBase: "LDCU",
		wantMods: []string{"64"},
		wantSubs: []string{"UR4", "c[0x0][0x358]"},
	})
	add(encoderCase{
		name:     "LDCU64_UR10_0x160",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeLDCU64(10, 0x160, "P4", noBar(1, true)) },
		wantPred: "@UP4",
		wantBase: "LDCU",
		wantMods: []string{"64"},
		wantSubs: []string{"UR10", "c[0x0][0x160]"},
	})

	// 6. EncodeS2UR & 8. EncodeS2R across all supported special registers
	for idx, sr := range []string{
		"SR_LANEID", "SR_CLOCK", "SR_TID", "SR_TID.X", "SR_TID.Y", "SR_TID.Z",
		"SR_CTAID.X", "SR_CTAID.Y", "SR_CTAID.Z",
	} {
		sr := sr
		rd := uint8(2 + idx*3)
		urd := uint8(2 + idx*2)
		add(encoderCase{
			name:     "S2R_" + sr,
			build:    func(uint64) (sass.Encoding, error) { return sass.EncodeS2R(rd, sr, "", noBar(1, true)) },
			wantBase: "S2R",
			wantSubs: []string{fmt.Sprintf("R%d", rd), sr},
		})
		add(encoderCase{
			name:     "S2UR_" + sr,
			build:    func(uint64) (sass.Encoding, error) { return sass.EncodeS2UR(urd, sr, "", noBar(1, true)) },
			wantBase: "S2UR",
			wantSubs: []string{fmt.Sprintf("UR%d", urd), sr},
		})
	}

	// 7. EncodeCS2RClockLo
	add(encoderCase{
		name:     "CS2RClockLo_R13",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeCS2RClockLo(13, "", noBar(1, true)) },
		wantBase: "CS2R",
		wantMods: []string{"32"},
		wantSubs: []string{"R13", "SR_CLOCKLO"},
	})

	// 9. EncodeLDG (32-bit, 64-bit, negative offset, URZ descriptor)
	add(encoderCase{
		name:     "LDG_32_desc_UR4_pos_off",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeLDG(12, 8, 0x8, 32, 4, "", noBar(1, true)) },
		wantBase: "LDG",
		wantMods: []string{"E"},
		wantSubs: []string{"R12", "desc[UR4][R8.64+0x8]"},
	})
	add(encoderCase{
		name:     "LDG_64_desc_UR8_neg_off",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeLDG(4, 30, -0x40, 64, 8, "", noBar(4, true)) },
		wantBase: "LDG",
		wantMods: []string{"E", "64"},
		wantSubs: []string{"R4", "desc[UR8][R30.64+-0x40]"},
	})
	add(encoderCase{
		name: "LDG_32_URZ",
		build: func(uint64) (sass.Encoding, error) {
			return sass.EncodeLDG(6, 2, 0x20, 32, sass.URZNum, "P5", noBar(1, true))
		},
		wantPred: "@P5",
		wantBase: "LDG",
		wantMods: []string{"E"},
		wantSubs: []string{"R6", "R2.64+0x20"},
	})

	// 10. EncodeSTG (32-bit, RZ source, 64-bit negative offset)
	add(encoderCase{
		name:     "STG_32_desc_UR4",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeSTG(16, 13, 0x40, 32, 4, "", noBar(1, true)) },
		wantBase: "STG",
		wantMods: []string{"E"},
		wantSubs: []string{"desc[UR4][R16.64+0x40]", "R13"},
	})
	add(encoderCase{
		name: "STG_32_RZ",
		build: func(uint64) (sass.Encoding, error) {
			return sass.EncodeSTG(16, sass.RZNum, 0x4c, 32, 4, "", noBar(1, true))
		},
		wantBase: "STG",
		wantMods: []string{"E"},
		wantSubs: []string{"desc[UR4][R16.64+0x4c]", "RZ"},
	})
	add(encoderCase{
		name:     "STG_64_neg_off",
		build:    func(uint64) (sass.Encoding, error) { return sass.EncodeSTG(34, 32, -0x20, 64, 8, "", noBar(1, true)) },
		wantBase: "STG",
		wantMods: []string{"E", "64"},
		wantSubs: []string{"desc[UR8][R34.64+-0x20]", "R32"},
	})

	// 11. EncodeISETP across all 6 comparisons, unsigned & signed (including non-PT pc)
	for _, cm := range []struct {
		cmp  sass.IStepCmp
		name string
	}{
		{sass.CmpLT, "LT"},
		{sass.CmpEQ, "EQ"},
		{sass.CmpLE, "LE"},
		{sass.CmpGT, "GT"},
		{sass.CmpNE, "NE"},
		{sass.CmpGE, "GE"},
	} {
		cm := cm
		add(encoderCase{
			name: "ISETP_U32_" + cm.name,
			build: func(uint64) (sass.Encoding, error) {
				return sass.EncodeISETP(cm.cmp, 0, 12, 8, sass.PTNum, false, "", noBar(13, false))
			},
			wantBase: "ISETP",
			wantMods: []string{cm.name, "U32", "AND"},
			wantSubs: []string{"P0,PT,R12,R8,PT"},
		})
		add(encoderCase{
			name: "ISETP_S32_" + cm.name,
			build: func(uint64) (sass.Encoding, error) {
				return sass.EncodeISETP(cm.cmp, 2, 5, sass.RZNum, 1, true, "", noBar(13, false))
			},
			wantBase: "ISETP",
			wantMods: []string{cm.name, "AND"},
			wantSubs: []string{"P2,PT,R5,RZ,P1"},
		})
	}

	// 12. EncodeATOMGAdd (catches any wrong dst/addr/src/desc register mutation)
	add(encoderCase{
		name: "ATOMGAdd_desc_UR4",
		build: func(uint64) (sass.Encoding, error) {
			return sass.EncodeATOMGAdd(12, 8, 15, 0, 32, 4, "", noBar(1, true))
		},
		wantBase: "ATOMG",
		wantMods: []string{"E", "ADD", "STRONG", "GPU"},
		wantSubs: []string{"PT,R12,desc[UR4][R8.64],R15"},
	})
	add(encoderCase{
		name: "ATOMGAdd_desc_UR63",
		build: func(uint64) (sass.Encoding, error) {
			return sass.EncodeATOMGAdd(14, 16, 21, 0, 32, sass.URZNum, "P0", noBar(1, true))
		},
		wantPred: "@P0",
		wantBase: "ATOMG",
		wantMods: []string{"E", "ADD", "STRONG", "GPU"},
		wantSubs: []string{"PT,R14,desc[UR63][R16.64],R21"},
	})

	// 13. EncodeIMADWideImm (unsigned & signed)
	add(encoderCase{
		name: "IMADWideImm_U32",
		build: func(uint64) (sass.Encoding, error) {
			return sass.EncodeIMADWideImm(16, 12, 0x20, 10, false, "", noBar(6, true))
		},
		wantBase: "IMAD",
		wantMods: []string{"WIDE", "U32"},
		wantSubs: []string{"R16,R12,0x20,R10"},
	})
	add(encoderCase{
		name: "IMADWideImm_S32",
		build: func(uint64) (sass.Encoding, error) {
			return sass.EncodeIMADWideImm(4, 7, 0x100, 2, true, "P1", noBar(6, false))
		},
		wantPred: "@P1",
		wantBase: "IMAD",
		wantMods: []string{"WIDE"},
		wantSubs: []string{"R4,R7,0x100,R2"},
	})

	// 14. EncodeBRA (forward, backward, predicated)
	add(encoderCase{
		name:     "BRA_forward",
		build:    func(pc uint64) (sass.Encoding, error) { return sass.EncodeBRA(pc, pc+0x120, "", noBar(5, true)) },
		wantBase: "BRA",
	})
	add(encoderCase{
		name:     "BRA_backward_pred",
		build:    func(pc uint64) (sass.Encoding, error) { return sass.EncodeBRA(pc, 0x0010, "P0", noBar(5, true)) },
		wantPred: "@P0",
		wantBase: "BRA",
		wantSubs: []string{"0x10"},
	})
	add(encoderCase{
		name:     "BRA_negpred",
		build:    func(pc uint64) (sass.Encoding, error) { return sass.EncodeBRA(pc, pc+0x40, "!P6", noBar(5, true)) },
		wantPred: "@!P6",
		wantBase: "BRA",
	})

	rawWords := make([][16]byte, len(cases))
	encs := make([]sass.Encoding, len(cases))
	for i, tc := range cases {
		pc := uint64(i) * 16
		enc, err := tc.build(pc)
		if err != nil {
			t.Fatalf("%s: build failed: %v", tc.name, err)
		}
		encs[i] = enc
		rawWords[i] = nvdisasmoracle.EncodeWord(enc.Lo, enc.Hi)
	}

	got, err := oracle.Words(ctx, "SM121a", rawWords)
	if err != nil {
		t.Fatalf("oracle.Words(cave encoders): %v", err)
	}

	for i, tc := range cases {
		pc := uint64(i) * 16
		w := got[i]
		if !w.OK {
			t.Errorf("%s (%#016x %#016x): rejected by nvdisasm", tc.name, encs[i].Lo, encs[i].Hi)
			continue
		}
		pred, op, args := w.Normalized()
		base, modStr, _ := strings.Cut(op, ".")
		if pred != tc.wantPred {
			t.Errorf("%s: predicate = %q, want %q (nvdisasm %q)", tc.name, pred, tc.wantPred, w)
		}
		if base != tc.wantBase {
			t.Errorf("%s: base mnemonic = %q, want %q (nvdisasm %q)", tc.name, base, tc.wantBase, w)
		}
		modParts := strings.Split(modStr, ".")
		for _, wm := range tc.wantMods {
			found := false
			for _, gm := range modParts {
				if gm == wm {
					found = true
					break
				}
			}
			if !found {
				t.Errorf("%s: opcode %q missing modifier .%s", tc.name, op, wm)
			}
		}
		compactArgs := strings.ReplaceAll(args, " ", "")
		for _, sub := range tc.wantSubs {
			if !strings.Contains(compactArgs, strings.ReplaceAll(sub, " ", "")) {
				t.Errorf("%s: operands %q missing %q", tc.name, args, sub)
			}
		}
		if tc.name == "BRA_forward" {
			wantTgt := fmt.Sprintf("%#x", pc+0x120)
			if !strings.Contains(compactArgs, wantTgt) {
				t.Errorf("%s: operands %q missing target %s", tc.name, args, wantTgt)
			}
		}
		if tc.name == "BRA_negpred" {
			wantTgt := fmt.Sprintf("%#x", pc+0x40)
			if !strings.Contains(compactArgs, wantTgt) {
				t.Errorf("%s: operands %q missing target %s", tc.name, args, wantTgt)
			}
		}
	}

	// Verify full AssembleFlightCave inside a minimal EM_CUDA ELF image with
	// both nvdisasm -c -hex and nvdisasm -bbcfg -poff.
	t.Run("AssembleFlightCaveFullELF", func(t *testing.T) {
		entryOrig, err := sass.EncodeS2R(0, "SR_TID.X", "", noBar(1, true))
		if err != nil {
			t.Fatal(err)
		}
		exitOrig := sass.Encoding{Lo: 0x000000000000794d, Hi: 0x000fea0003800000} // EXIT
		entryBytes := entryOrig.Bytes()
		exitBytes := exitOrig.Bytes()

		// Place FlightCave directly after the 3-instruction kernel body [0x00..0x30)
		// so every block in the image is reachable and matches nvdisasm -bbcfg.
		const caveOffset = 0x30
		cave, err := sass.AssembleFlightCave(caveOffset, entryBytes[:], exitBytes[:])
		if err != nil {
			t.Fatalf("AssembleFlightCave: %v", err)
		}

		//   0x00: BRA caveOffset + EntryOffset
		//   0x10: MOV R2, 0x2a
		//   0x20: BRA caveOffset + ExitOffset
		braEntry, err := sass.EncodeBRA(0x00, caveOffset+cave.EntryOffset, "", noBar(5, true))
		if err != nil {
			t.Fatal(err)
		}
		bodyMov, err := sass.EncodeMOVImm32(2, 0x2a, "", noBar(1, true))
		if err != nil {
			t.Fatal(err)
		}
		braExit, err := sass.EncodeBRA(0x20, caveOffset+cave.ExitOffset, "", noBar(5, true))
		if err != nil {
			t.Fatal(err)
		}

		var image []byte
		for _, e := range []sass.Encoding{braEntry, bodyMov, braExit} {
			b := e.Bytes()
			image = append(image, b[:]...)
		}
		image = append(image, cave.Code...)

		cubin, err := nvdisasmoracle.WrapCUBIN(nvdisasmoracle.EFlagsSM121a, "flightprobe", image)
		if err != nil {
			t.Fatalf("WrapCUBIN: %v", err)
		}
		textOut, err := oracle.RunCUBIN(ctx, cubin, "--print-code", "--print-instruction-encoding")
		if err != nil {
			t.Fatalf("nvdisasm -c -hex on FlightCave ELF: %v", err)
		}
		dis, err := sass.ParseString(string(textOut))
		if err != nil {
			t.Fatalf("sass.ParseString: %v", err)
		}
		fn := dis.Function("flightprobe")
		if fn == nil {
			t.Fatal("missing flightprobe function in nvdisasm output")
		}
		wantInsns := len(image) / 16
		if len(fn.Instructions) != wantInsns {
			t.Fatalf("nvdisasm decoded %d instructions, want %d", len(fn.Instructions), wantInsns)
		}

		dotOut, err := oracle.RunCUBIN(ctx, cubin, "--output-control-flow-graph-with-basic-blocks", "--print-instr-offsets-cfg")
		if err != nil {
			t.Fatalf("nvdisasm -bbcfg on FlightCave ELF: %v", err)
		}
		cfg, err := sass.NewCFG(fn)
		if err != nil {
			t.Fatalf("NewCFG(flightprobe): %v", err)
		}
		_, last := nvdisasmLeaders(t, string(dotOut), "flightprobe")
		cluster := nvdisasmCluster(t, string(dotOut), "flightprobe")
		wantBlocks, wantEdges := dotStructure(t, cluster, last)
		wantBlocks, wantEdges = mergeExitSplits(dotExitBlocks(t, cluster), wantBlocks, wantEdges)
		gotBlocks, gotEdges := dotStructure(t, cfg.DOT(), last)
		if fmt.Sprintf("%#x", gotBlocks) != fmt.Sprintf("%#x", wantBlocks) {
			t.Errorf("FlightCave CFG blocks = %#x, nvdisasm = %#x", gotBlocks, wantBlocks)
		}
		if fmt.Sprintf("%#x", gotEdges) != fmt.Sprintf("%#x", wantEdges) {
			t.Errorf("FlightCave CFG edges = %#x, nvdisasm = %#x", gotEdges, wantEdges)
		}
	})
}
