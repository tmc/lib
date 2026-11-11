package cudasass_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// lifeRangeFixtures are nvdisasm --print-life-ranges --life-range-mode count
// listings, each with the number of instructions it holds, so that a parse
// that lost some cannot pass by comparing fewer.
var lifeRangeFixtures = []struct {
	path  string
	insts int
}{
	// ptxas's sm_90 build of cudalowering/testdata/lowering.cu at
	// --maxrregcount=24; see that directory's gen.sh.
	{"../cudalowering/testdata/lowering.sm90.rr24.life.sass", 194},
	// The same build for sm_121a, recorded by that directory's gen-life.sh
	// with nvdisasm 13.5.
	{"../cudalowering/testdata/lowering.sm121a.rr24.life.sass", 184},
	// testdata/liverange/cs2r.cu, the witness for CS2R and CS2UR, recorded
	// by testdata/liverange/gen.sh with nvdisasm 13.5.
	{"testdata/liverange/cs2r.sm_90.life.sass", 163},
	{"testdata/liverange/cs2r.sm_121a.life.sass", 168},
}

// TestDefsUsesAgreesWithLifeRanges checks DefsUses against nvdisasm's own
// register life ranges. At each instruction nvdisasm counts the GPRs,
// predicates, uniform GPRs and uniform predicates live across it; a
// liveness analysis over the control flow graph built on DefsUses must
// reach the same counts at every instruction. Widths are what make it
// agree: LDC.64 and IMAD.WIDE write pairs, [R2.64] and desc[UR4] read
// them, LDS.128 writes four registers, and CS2R writes a pair unless .32.
func TestDefsUsesAgreesWithLifeRanges(t *testing.T) {
	for _, fx := range lifeRangeFixtures {
		t.Run(filepath.Base(fx.path), func(t *testing.T) {
			data, err := os.ReadFile(fx.path)
			if err != nil {
				t.Fatal(err)
			}
			d, err := cudasass.ParseString(string(data))
			if err != nil {
				t.Fatal(err)
			}
			counts, err := cudasass.ParseLifeRangeCount(strings.NewReader(string(data)))
			if err != nil {
				t.Fatal(err)
			}
			if err := cudasass.JoinPressure(d, counts); err != nil {
				t.Fatal(err)
			}
			compared, total := 0, 0
			for _, fn := range d.Functions {
				total += len(fn.Instructions)
				g, err := cudasass.NewCFG(fn)
				if err != nil {
					t.Errorf("%s: %v", fn.Name, err)
					continue
				}
				got := liveCounts(g)
				for _, inst := range fn.Instructions {
					c, ok := got[inst.Address]
					if !ok {
						t.Errorf("%s %#x: %s is outside the covered subset", fn.Name, inst.Address, inst.Opcode)
						continue
					}
					compared++
					if want := [4]int{inst.LiveGPR, inst.LivePred, inst.LiveUGPR, inst.LiveUPred}; c != want {
						t.Errorf("%s %#x %s %s: live GPR, PRED, UGPR, UPRED = %v, nvdisasm says %v", fn.Name, inst.Address, inst.Opcode, inst.Operands, c, want)
					}
				}
			}
			if compared != total || total != fx.insts {
				t.Errorf("compared %d of %d instructions, want all of %d", compared, total, fx.insts)
			}
		})
	}
}

// liveCounts returns, for each instruction of g whose block is fully
// classified, the number of GPRs, predicates and uniform GPRs live across
// it: those live into it together with those it defines.
//
// nvdisasm treats the stack pointer R1 as live everywhere after the
// function sets it, including the unreachable branch-to-self that pads the
// end of a function, so R1 is live out of every block. A write kills a
// register only when the instruction is unguarded.
func liveCounts(g *cudasass.CFG) map[uint64][4]int {
	type set = map[cudasass.Register]bool
	n := len(g.Blocks)
	liveIn := make([]set, n)
	for i := range liveIn {
		liveIn[i] = set{}
	}
	ok := make([]bool, n)
	for i, b := range g.Blocks {
		ok[i] = true
		for _, inst := range b.Instructions {
			if _, _, c := cudasass.DefsUses(inst); !c {
				ok[i] = false
			}
		}
	}
	sp := cudasass.Register{Class: cudasass.GPR, Num: 1}
	transfer := func(i int, out set, visit func(inst cudasass.Instruction, in, defs set)) set {
		live := set{sp: true}
		for r := range out {
			live[r] = true
		}
		b := g.Blocks[i]
		for k := len(b.Instructions) - 1; k >= 0; k-- {
			inst := b.Instructions[k]
			defs, uses, _ := cudasass.DefsUses(inst)
			d := set{}
			for _, r := range defs {
				d[r] = true
			}
			if inst.Predicate == "" || inst.Predicate == "@PT" {
				for r := range d {
					delete(live, r)
				}
			}
			for _, r := range uses {
				live[r] = true
			}
			if visit != nil {
				visit(inst, live, d)
			}
		}
		return live
	}
	for changed := true; changed; {
		changed = false
		for i := n - 1; i >= 0; i-- {
			out := set{}
			for _, s := range g.Successors(i) {
				for r := range liveIn[s] {
					out[r] = true
				}
			}
			in := transfer(i, out, nil)
			if len(in) != len(liveIn[i]) {
				liveIn[i], changed = in, true
				continue
			}
			for r := range in {
				if !liveIn[i][r] {
					liveIn[i], changed = in, true
					break
				}
			}
		}
	}
	res := map[uint64][4]int{}
	for i := range g.Blocks {
		if !ok[i] {
			continue
		}
		out := set{}
		for _, s := range g.Successors(i) {
			for r := range liveIn[s] {
				out[r] = true
			}
		}
		transfer(i, out, func(inst cudasass.Instruction, in, defs set) {
			var c [4]int
			all := set{}
			for r := range in {
				all[r] = true
			}
			for r := range defs {
				all[r] = true
			}
			for r := range all {
				switch r.Class {
				case cudasass.GPR:
					c[0]++
				case cudasass.Pred:
					c[1]++
				case cudasass.UGPR:
					c[2]++
				case cudasass.UPred:
					c[3]++
				}
			}
			res[inst.Address] = c
		})
	}
	return res
}

func TestDefsUsesWidths(t *testing.T) {
	tests := []struct {
		name, opcode, operands string
		defs, uses             string
	}{
		{"64-bit load writes a pair", "LDG.E.64", "R2, desc[UR4][R6.64]", "R2 R3", "UR4 UR5 R6 R7"},
		{"128-bit shared load writes four", "LDS.128", "R8, [UR6+0x80]", "R8 R9 R10 R11", "UR6"},
		{"64-bit store reads its data pair", "STG.E.64", "desc[UR4][R2.64], R6", "", "UR4 UR5 R2 R3 R6 R7"},
		{"32-bit load writes one", "LDG.E", "R3, desc[UR4][R2.64]", "R3", "UR4 UR5 R2 R3"},
		{"IMAD.WIDE writes a pair and adds a pair", "IMAD.WIDE", "R2, R5, 0x4, R2", "R2 R3", "R5 R2 R3"},
		{"plain IMAD is scalar", "IMAD", "R5, R5, UR4, R0", "R5", "R5 UR4 R0"},
		{"IADD3 carry-out is a definition", "IADD3", "R8, P0, PT, R2, R6, RZ", "R8 P0", "R2 R6"},
		{"IADD3.X carry-in is a use", "IADD3.X", "R9, PT, PT, R3, R7, P0, !PT", "R9", "R3 R7 P0"},
		{"LOP3 source after the destination is a use", "LOP3.LUT", "R22, R22, 0xffff0000, RZ, 0xc0, !PT", "R22", "R22"},
		{"LOP3 leading predicate is a definition", "LOP3.LUT", "P1, R13, R0, 0x3e0, RZ, 0xc0, !PT", "P1 R13", "R0"},
		{"ATOMG destination follows its predicate", "ATOMG.E.ADD.STRONG.GPU", "PT, R2, desc[UR6][R2.64+0x8000], R5", "R2", "UR6 UR7 R2 R3 R5"},
		{"IADD.64 operands are pairs", "IADD.64", "R34, R34, UR6", "R34 R35", "R34 R35 UR6 UR7"},
		{"DFMA operands are pairs", "DFMA", "R6, R4, R6, R2", "R6 R7", "R4 R5 R6 R7 R2 R3"},
		{"ISETP writes two predicates", "ISETP.GE.AND", "P0, PT, R5, UR5, PT", "P0", "R5 UR5"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			defs, uses, ok := cudasass.DefsUses(cudasass.Instruction{Opcode: tt.opcode, Operands: tt.operands})
			if !ok {
				t.Fatalf("%s unclassified", tt.opcode)
			}
			if got := regs(defs); got != tt.defs {
				t.Errorf("defs = %q, want %q", got, tt.defs)
			}
			if got := regs(uses); got != tt.uses {
				t.Errorf("uses = %q, want %q", got, tt.uses)
			}
		})
	}
}

func regs(rs []cudasass.Register) string {
	var s []string
	for _, r := range rs {
		s = append(s, r.String())
	}
	return strings.Join(s, " ")
}
