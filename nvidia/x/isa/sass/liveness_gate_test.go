package sass_test

import (
	"context"
	"errors"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/nvdisasmoracle"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// TestLivenessAndCFGNvdisasmGate checks [sass.DefsUses], [sass.DecodedInst.DefsUses],
// [sass.BasicBlocks], and [sass.NewCFG] against live nvdisasm --print-life-ranges
// (both wide and count modes) and --output-control-flow-graph-with-basic-blocks
// across sm_121a CUBIN fixtures and an assembled multi-width probe kernel.
//
// Run with:
//
//	NVDISASM_CMD="ssh gpu-host /usr/local/cuda-13.5/bin/nvdisasm" \
//	NVDISASM_CACHE=$HOME/tmp/lib/20261119-sass-foundation/oracle-cache \
//	go test -count=1 -v -run TestLivenessAndCFGNvdisasmGate ./x/isa/sass
func TestLivenessAndCFGNvdisasmGate(t *testing.T) {
	oracle, ok := nvdisasmoracle.FromEnv()
	if !ok {
		t.Skipf("set %s to run live nvdisasm liveness and CFG gate", nvdisasmoracle.EnvCommand)
	}
	ctx := context.Background()

	_, decodeErr := sass.Decode("sm_121a", nvdisasmoracle.EncodeWord(0x0000000000007918, 0x000fc00000000000))
	hasTables := !errors.Is(decodeErr, sass.ErrNoISATables)

	type cubinTarget struct {
		name  string
		cubin []byte
	}
	var targets []cubinTarget
	for _, p := range []string{
		"testdata/roundtrip/sm121a-roundtrip.cubin.hex",
		"testdata/align/align.cubin.hex",
		"testdata/fault/fault.cubin.hex",
		"testdata/hierarchy/control.sm_121a.cubin.hex",
		"testdata/waits/bounded.sm_121a.cubin.hex",
	} {
		targets = append(targets, cubinTarget{
			name:  filepath.Base(p),
			cubin: readCubinHexFile(t, p),
		})
	}
	targets = append(targets, cubinTarget{
		name:  "wrapped_pair_width_probe",
		cubin: gateBuildPairWidthProbeCUBIN(t),
	})

	totalWideCompared := 0
	totalCountCompared := 0
	totalCFGFunctions := 0

	for _, tg := range targets {
		t.Run(tg.name, func(t *testing.T) {
			// Obtain true 128-bit instruction encodings separately because
			// --print-instruction-encoding adds a second hex line per instruction
			// that breaks nvdisasm's tabular life-range column alignment.
			encByKey := make(map[wideKey]sass.Encoding)
			if hasTables {
				hexOut, err := oracle.RunCUBIN(ctx, tg.cubin, "--print-code", "--print-instruction-encoding")
				if err != nil {
					t.Fatalf("nvdisasm -c -hex: %v", err)
				}
				hexDis, err := sass.ParseString(string(hexOut))
				if err != nil {
					t.Fatalf("ParseString(-c -hex): %v", err)
				}
				for _, fn := range hexDis.Functions {
					for _, inst := range fn.Instructions {
						if inst.Encoding.Present() {
							encByKey[wideKey{fn.Name, inst.Address}] = inst.Encoding
						}
					}
				}
			}

			// 1. Wide life-range gate: every covered instruction's DefsUses
			// (and DecodedInst.DefsUses when ISA tables are present) must match
			// nvdisasm's per-register ^ / v / x marks.
			wideOut, err := oracle.RunCUBIN(ctx, tg.cubin,
				"--print-life-ranges", "--life-range-mode", "wide", "--print-code")
			if err != nil {
				t.Fatalf("nvdisasm wide life ranges: %v", err)
			}
			wideDis, err := sass.ParseString(string(wideOut))
			if err != nil {
				t.Fatalf("ParseString(wide): %v", err)
			}
			marks, err := parseWideLifeRanges(string(wideOut))
			if err != nil {
				t.Fatalf("parseWideLifeRanges: %v", err)
			}

			for _, fn := range wideDis.Functions {
				for _, inst := range fn.Instructions {
					base := sass.BaseOpcode(inst.Opcode)
					defs, uses, covered := sass.DefsUses(inst)
					if !covered || base == "CALL" {
						continue
					}
					key := wideKey{fn.Name, inst.Address}
					m, hasMark := marks[key]
					if !hasMark {
						t.Errorf("%s %#x %s: missing wide life-range row", fn.Name, inst.Address, inst.Opcode)
						continue
					}
					totalWideCompared++
					wantDefs, wantUses := m.defs, m.uses
					if base == "R2P" {
						defs = nil
					}
					if got := registerNames(defs); !slices.Equal(got, wantDefs) {
						t.Errorf("%s %#x %s %s: DefsUses defs = %v, nvdisasm wide = %v",
							fn.Name, inst.Address, inst.Opcode, inst.Operands, got, wantDefs)
					}
					if got := registerNames(uses); !slices.Equal(got, wantUses) {
						t.Errorf("%s %#x %s %s: DefsUses uses = %v, nvdisasm wide = %v",
							fn.Name, inst.Address, inst.Opcode, inst.Operands, got, wantUses)
					}

					if hasTables {
						if enc, ok := encByKey[key]; ok {
							dec, err := sass.Decode("sm_121a", enc.Bytes())
							if err != nil {
								t.Errorf("%s %#x: Decode failed: %v", fn.Name, inst.Address, err)
								continue
							}
							dDefs, dUses := dec.DefsUses()
							if base == "R2P" {
								dDefs = nil
							}
							if got := registerNames(dDefs); !slices.Equal(got, wantDefs) {
								t.Errorf("%s %#x %s: DecodedInst.DefsUses defs = %v, nvdisasm wide = %v",
									fn.Name, inst.Address, dec.Opcode, got, wantDefs)
							}
							if got := registerNames(dUses); !slices.Equal(got, wantUses) {
								t.Errorf("%s %#x %s: DecodedInst.DefsUses uses = %v, nvdisasm wide = %v",
									fn.Name, inst.Address, dec.Opcode, got, wantUses)
							}
						}
					}
				}
			}

			// 2. Count life-range gate: fixed-point liveness over NewCFG + DefsUses
			// must agree with nvdisasm --life-range-mode count on fully classified blocks.
			countOut, err := oracle.RunCUBIN(ctx, tg.cubin,
				"--print-life-ranges", "--life-range-mode", "count", "--print-code")
			if err != nil {
				t.Fatalf("nvdisasm count life ranges: %v", err)
			}
			countDis, err := sass.ParseString(string(countOut))
			if err != nil {
				t.Fatalf("ParseString(count): %v", err)
			}
			counts, err := sass.ParseLifeRangeCount(strings.NewReader(string(countOut)))
			if err != nil {
				t.Fatalf("ParseLifeRangeCount: %v", err)
			}
			if err := sass.JoinPressure(countDis, counts); err != nil {
				t.Fatalf("JoinPressure: %v", err)
			}

			// 3. Basic-block CFG gate: NewCFG blocks and edges must match
			// nvdisasm -bbcfg -poff (modulo nvdisasm 13.5 single-EXIT splits).
			dotOut, err := oracle.RunCUBIN(ctx, tg.cubin,
				"--output-control-flow-graph-with-basic-blocks", "--print-instr-offsets-cfg")
			if err != nil {
				t.Fatalf("nvdisasm -bbcfg: %v", err)
			}

			for _, fn := range countDis.Functions {
				g, err := sass.NewCFG(fn)
				if err != nil {
					t.Fatalf("NewCFG(%s): %v", fn.Name, err)
				}
				allCovered := !g.IsDegenerate
				for _, inst := range fn.Instructions {
					if _, _, c := sass.DefsUses(inst); !c {
						allCovered = false
						break
					}
				}
				if allCovered {
					gotLive := liveCounts(g)
					for _, inst := range fn.Instructions {
						c, ok := gotLive[inst.Address]
						if !ok {
							continue
						}
						totalCountCompared++
						want := [4]int{inst.LiveGPR, inst.LivePred, inst.LiveUGPR, inst.LiveUPred}
						if c != want {
							t.Errorf("%s %#x %s %s: live counts = %v, nvdisasm = %v",
								fn.Name, inst.Address, inst.Opcode, inst.Operands, c, want)
						}
					}
				}

				if !strings.Contains(string(dotOut), `subgraph "cluster_`+fn.Name+`"`) {
					continue
				}
				_, last := nvdisasmLeaders(t, string(dotOut), fn.Name)
				cluster := nvdisasmCluster(t, string(dotOut), fn.Name)
				wantBlocks, wantEdges := dotStructure(t, cluster, last)
				wantBlocks, wantEdges = mergeExitSplits(dotExitBlocks(t, cluster), wantBlocks, wantEdges)
				gotBlocks, gotEdges := dotStructure(t, g.DOT(), last)
				if len(wantBlocks) == 0 {
					t.Fatalf("%s: empty nvdisasm CFG blocks", fn.Name)
				}
				totalCFGFunctions++
				if !slices.Equal(gotBlocks, wantBlocks) {
					t.Errorf("%s: CFG blocks = %#x, nvdisasm = %#x", fn.Name, gotBlocks, wantBlocks)
				}
				if !slices.Equal(gotEdges, wantEdges) {
					t.Errorf("%s: CFG edges = %#x, nvdisasm = %#x", fn.Name, gotEdges, wantEdges)
				}
			}
		})
	}

	t.Logf("live nvdisasm liveness/CFG gate: %d wide-mode instructions, %d count-mode instructions, %d CFG functions",
		totalWideCompared, totalCountCompared, totalCFGFunctions)
	if totalWideCompared == 0 || totalCountCompared == 0 || totalCFGFunctions == 0 {
		t.Fatalf("vacuous liveness/CFG gate counts: wide=%d count=%d cfg=%d",
			totalWideCompared, totalCountCompared, totalCFGFunctions)
	}
}

// gateBuildPairWidthProbeCUBIN assembles a small sm_121a kernel exercising
// 64-bit memory pairs (LDCU.64, LDG.E.64, STG.E.64), 64-bit wide multiply-add
// (IMAD.WIDE.U32), predicate comparison, conditional branch, and EXIT, wrapped
// via [nvdisasmoracle.WrapCUBIN].
func gateBuildPairWidthProbeCUBIN(t *testing.T) []byte {
	t.Helper()
	ctrl := func(stall uint8, yield bool, wr, rd, wait uint8) sass.ControlCode {
		return sass.ControlCode{
			Stall:        stall,
			Yield:        yield,
			WriteBarrier: wr,
			ReadBarrier:  rd,
			WaitMask:     wait,
		}
	}
	const nb = uint8(sass.NoBarrier)

	var insns []sass.Encoding
	must := func(e sass.Encoding, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		insns = append(insns, e)
	}

	// 0x00: S2R R0, SR_TID.X (wr=0)
	must(sass.EncodeS2R(0, "SR_TID.X", "", ctrl(1, true, 0, nb, 0)))
	// 0x10: LDCU.64 UR4, c[0x0][0x358] (wr=1) -> defines UR4, UR5
	must(sass.EncodeLDCU64(4, 0x358, "", ctrl(1, true, 1, nb, 0)))
	// 0x20: LDCU.64 UR6, c[0x0][0x160] (wr=2) -> defines UR6, UR7
	must(sass.EncodeLDCU64(6, 0x160, "", ctrl(1, true, 2, nb, 0)))
	// 0x30: MOV R2, UR6 (wait=0x04)
	must(sass.EncodeMOVUR(2, 6, "", ctrl(6, true, nb, nb, 1<<2)))
	// 0x40: MOV R3, UR7
	must(sass.EncodeMOVUR(3, 7, "", ctrl(6, true, nb, nb, 0)))
	// 0x50: IMAD.WIDE.U32 R4, R0, 0x8, R2 (wait=0x01) -> defines R4:R5, uses R0, R2:R3
	must(sass.EncodeIMADWideImm(4, 0, 8, 2, false, "", ctrl(6, true, nb, nb, 1<<0)))
	// 0x60: LDG.E.64 R6, desc[UR4][R4.64] (wr=3, wait=0x02) -> defines R6:R7, uses UR4:UR5, R4:R5
	must(sass.EncodeLDG(6, 4, 0, 64, 4, "", ctrl(1, true, 3, nb, 1<<1)))
	// 0x70: ISETP.EQ.U32.AND P0, PT, R0, RZ, PT -> defines P0
	must(sass.EncodeISETP(sass.CmpEQ, 0, 0, sass.RZNum, sass.PTNum, false, "", ctrl(13, false, nb, nb, 0)))
	// 0x80: @P0 BRA 0xa0
	must(sass.EncodeBRA(0x80, 0xa0, "P0", ctrl(5, true, nb, nb, 0)))
	// 0x90: STG.E.64 desc[UR4][R4.64+0x8], R6 (wait=0x08) -> uses UR4:UR5, R4:R5, R6:R7
	must(sass.EncodeSTG(4, 6, 8, 64, 4, "", ctrl(1, true, nb, 4, 1<<3)))
	// 0xa0: NOP (wait=0x18)
	must(sass.EncodeNOP("", ctrl(1, true, nb, nb, (1<<3)|(1<<4))))
	// 0xb0: EXIT
	insns = append(insns, sass.Encoding{Lo: 0x000000000000794d, Hi: 0x000fea0003800000})

	var code []byte
	for _, e := range insns {
		b := e.Bytes()
		code = append(code, b[:]...)
	}
	cubin, err := nvdisasmoracle.WrapCUBIN(nvdisasmoracle.EFlagsSM121a, "pairprobe", code)
	if err != nil {
		t.Fatalf("WrapCUBIN(pairprobe): %v", err)
	}
	return cubin
}
