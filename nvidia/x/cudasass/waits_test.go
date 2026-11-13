package cudasass_test

import (
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// Wait-loop listings, in the shapes ptxas gives a spin on a flag in
// global memory. R2:R3 holds the flag's address and R4:R5 the cause
// word's; R8:R9 is a deadline computed from %globaltimer before the loop.
const waitHeader = "\t.section\t.text.k,\"ax\",@progbits\n" +
	"k:\n" +
	".text.k:\n" +
	"        /*0000*/                   CS2R R6, SR_GLOBALTIMERLO ;\n" +
	"        /*0010*/                   IADD3 R8, P0, R6, 0x989680, RZ ;\n" +
	"        /*0020*/                   IADD3.X R9, RZ, R7, RZ, P0, !PT ;\n"

// boundedSpin leaves when the flag is set, through the predicated EXIT, or
// when the deadline passes, through the fall-through after the back edge
// into a store of cause code 2.
const boundedSpin = waitHeader +
	".L_x_0:\n" +
	"        /*0030*/                   LDG.E.STRONG.SYS R0, [R2.64] ;\n" +
	"        /*0040*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;\n" +
	"        /*0050*/               @P0 EXIT ;\n" +
	"        /*0060*/                   CS2R R10, SR_GLOBALTIMERLO ;\n" +
	"        /*0070*/                   ISETP.GE.U32.AND P1, PT, R10, R8, PT ;\n" +
	"        /*0080*/                   ISETP.GE.U32.AND.EX P1, PT, R11, R9, PT, P1 ;\n" +
	"        /*0090*/              @!P1 BRA `(.L_x_0) ;\n" +
	"        /*00a0*/                   MOV R13, 0x2 ;\n" +
	"        /*00b0*/                   STG.E [R4.64], R13 ;\n" +
	"        /*00c0*/                   EXIT ;\n" +
	".L_x_1:\n" +
	"        /*00d0*/                   BRA `(.L_x_1);\n"

// unboundedSpin leaves only when the flag is set.
const unboundedSpin = waitHeader +
	".L_x_0:\n" +
	"        /*0030*/                   LDG.E.STRONG.SYS R0, [R2.64] ;\n" +
	"        /*0040*/                   NANOSLEEP 0x20 ;\n" +
	"        /*0050*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;\n" +
	"        /*0060*/              @!P0 BRA `(.L_x_0) ;\n" +
	"        /*0070*/                   EXIT ;\n" +
	".L_x_1:\n" +
	"        /*0080*/                   BRA `(.L_x_1);\n"

// localBarrier synchronizes the CTA and runs a counted loop that loads but
// waits on nothing: its exit depends on the counter alone.
const localBarrier = waitHeader +
	"        /*0030*/                   MOV R0, RZ ;\n" +
	"        /*0040*/                   BAR.SYNC.DEFER_BLOCKING 0x0 ;\n" +
	".L_x_0:\n" +
	"        /*0050*/                   LDG.E R12, [R2.64] ;\n" +
	"        /*0060*/                   FADD R14, R14, R12 ;\n" +
	"        /*0070*/                   IADD3 R0, R0, 0x1, RZ ;\n" +
	"        /*0080*/                   LDC R15, c[0x0][0x160] ;\n" +
	"        /*0090*/                   ISETP.GE.AND P0, PT, R0, R15, PT ;\n" +
	"        /*00a0*/              @!P0 BRA `(.L_x_0) ;\n" +
	"        /*00b0*/                   BAR.ARV 0x1, 0x20 ;\n" +
	"        /*00c0*/                   STG.E [R4.64], R14 ;\n" +
	"        /*00d0*/                   EXIT ;\n" +
	".L_x_1:\n" +
	"        /*00e0*/                   BRA `(.L_x_1);\n"

// countedSpin gives up on the flag after 0x1000 polls, as cudamega's
// AbortSpinExhausted bound does.
const countedSpin = waitHeader +
	"        /*0030*/                   MOV R6, RZ ;\n" +
	".L_x_0:\n" +
	"        /*0040*/                   LDG.E.STRONG.GPU R0, [R2.64] ;\n" +
	"        /*0050*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;\n" +
	"        /*0060*/               @P0 EXIT ;\n" +
	"        /*0070*/                   IADD3 R6, R6, 0x1, RZ ;\n" +
	"        /*0080*/                   ISETP.GE.U32.AND P1, PT, R6, 0x1000, PT ;\n" +
	"        /*0090*/              @!P1 BRA `(.L_x_0) ;\n" +
	"        /*00a0*/                   MOV R13, 0x4 ;\n" +
	"        /*00b0*/                   STG.E [R4.64], R13 ;\n" +
	"        /*00c0*/                   EXIT ;\n" +
	".L_x_1:\n" +
	"        /*00d0*/                   BRA `(.L_x_1);\n"

// mbarrierWait polls an mbarrier phase.
const mbarrierWait = waitHeader +
	".L_x_0:\n" +
	"        /*0030*/                   SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [UR4+0x8], R0 ;\n" +
	"        /*0040*/              @!P0 BRA `(.L_x_0) ;\n" +
	"        /*0050*/                   EXIT ;\n" +
	".L_x_1:\n" +
	"        /*0060*/                   BRA `(.L_x_1);\n"

// callingLoop is a counted loop that calls a subroutine, which may wait.
const callingLoop = waitHeader +
	"        /*0030*/                   MOV R0, RZ ;\n" +
	".L_x_0:\n" +
	"        /*0040*/                   CALL.REL.NOINC `(.L_x_9) ;\n" +
	"        /*0050*/                   IADD3 R0, R0, 0x1, RZ ;\n" +
	"        /*0060*/                   ISETP.GE.AND P0, PT, R0, 0x10, PT ;\n" +
	"        /*0070*/              @!P0 BRA `(.L_x_0) ;\n" +
	"        /*0080*/                   EXIT ;\n" +
	".L_x_9:\n" +
	"        /*0090*/                   LDG.E R12, [R2.64] ;\n" +
	"        /*00a0*/                   RET.REL.NODEC R20 `(k) ;\n" +
	".L_x_1:\n" +
	"        /*00b0*/                   BRA `(.L_x_1);\n"

// indirectLoop spins on the flag but jumps through a register.
const indirectLoop = waitHeader +
	".L_x_0:\n" +
	"        /*0030*/                   LDG.E.STRONG.SYS R0, [R2.64] ;\n" +
	"        /*0040*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;\n" +
	"        /*0050*/               @P0 BRX R6 -0x60 ;\n" +
	"        /*0060*/                   BRA `(.L_x_0) ;\n" +
	".L_x_1:\n" +
	"        /*0070*/                   BRA `(.L_x_1);\n"

func waitsOf(t *testing.T, listing string) []cudasass.Wait {
	t.Helper()
	d, err := cudasass.ParseString(listing)
	if err != nil {
		t.Fatal(err)
	}
	g, err := cudasass.NewCFG(d.Functions[0])
	if err != nil {
		t.Fatal(err)
	}
	return g.Waits()
}

func TestWaits(t *testing.T) {
	tests := []struct {
		name    string
		listing string
		want    []cudasass.Wait
	}{
		{"bounded spin", boundedSpin, []cudasass.Wait{{
			Function: "k", Address: 0x30, Class: cudasass.WaitBounded,
			Reason: "a deadline exit stores before it leaves",
			Loads:  []uint64{0x30}, Timers: []uint64{0x60}, Causes: []uint64{0xb0},
		}}},
		{"bounded spin without a cause code", strings.Replace(boundedSpin, "STG.E [R4.64], R13", "NOP", 1), []cudasass.Wait{{
			Function: "k", Address: 0x30, Class: cudasass.WaitBoundedNoCause,
			Reason: "no deadline exit stores before it leaves",
			Loads:  []uint64{0x30}, Timers: []uint64{0x60},
		}}},
		{"unbounded spin", unboundedSpin, []cudasass.Wait{{
			Function: "k", Address: 0x30, Class: cudasass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		{"local barrier and counted loop", localBarrier, []cudasass.Wait{{
			Function: "k", Address: 0x40, Class: cudasass.WaitLocal, Reason: "BAR.SYNC.DEFER_BLOCKING",
		}}},
		// The deadline read only before the loop is loop-invariant: the
		// compare cannot change while the loop spins.
		{"deadline read outside the loop", strings.Replace(boundedSpin, "CS2R R10, SR_GLOBALTIMERLO", "MOV R10, R6", 1), []cudasass.Wait{{
			Function: "k", Address: 0x30, Class: cudasass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		{"flag through an unclassified opcode", strings.Replace(unboundedSpin, "ISETP.NE.AND P0, PT, R0, RZ, PT", "IMNMX P0, PT, R0, RZ, PT", 1), []cudasass.Wait{{
			Function: "k", Address: 0x30,
			Reason: "an exit condition depends on IMNMX, outside the covered subset",
		}}},
		// A deadline on the high word of %globaltimer alone reads the
		// second register of CS2R's pair.
		{"deadline on the high word", strings.Replace(strings.Replace(boundedSpin,
			"ISETP.GE.U32.AND P1, PT, R10, R8, PT", "NOP", 1),
			"ISETP.GE.U32.AND.EX P1, PT, R11, R9, PT, P1", "ISETP.GE.U32.AND P1, PT, R11, R9, PT", 1), []cudasass.Wait{{
			Function: "k", Address: 0x30, Class: cudasass.WaitBounded,
			Reason: "a deadline exit stores before it leaves",
			Loads:  []uint64{0x30}, Timers: []uint64{0x60}, Causes: []uint64{0xb0},
		}}},
		// A predicated write of the flag register does not hide the load
		// it may leave in place.
		{"flag overwritten under a predicate", strings.Replace(unboundedSpin, "NANOSLEEP 0x20", "@P2 MOV R0, RZ", 1), []cudasass.Wait{{
			Function: "k", Address: 0x30, Class: cudasass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		{"flag in the high word of a 64-bit load", strings.Replace(strings.Replace(unboundedSpin,
			"LDG.E.STRONG.SYS R0, [R2.64]", "LDG.E.64.STRONG.SYS R0, [R2.64]", 1),
			"ISETP.NE.AND P0, PT, R0, RZ, PT", "ISETP.NE.AND P0, PT, R1, RZ, PT", 1), []cudasass.Wait{{
			Function: "k", Address: 0x30, Class: cudasass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		// A grid-stride copy, from StoreKVCache in a GB10 capture: the
		// exit compares the index with R12, set before the loop, and the
		// 128-bit load into R8 writes R8 to R11, not R12. It is not a wait.
		{"grid-stride copy beside a vector load", gridStrideCopy, nil},
		{"spin count", countedSpin, []cudasass.Wait{{
			Function: "k", Address: 0x40, Class: cudasass.WaitCounted,
			Reason: "no deadline found, but an exit depends on a value the loop carries, such as a spin count",
			Loads:  []uint64{0x40},
		}}},
		{"mbarrier try-wait", mbarrierWait, []cudasass.Wait{{
			Function: "k", Address: 0x30,
			Reason: "mbarrier try-wait without a deadline; its producer is not visible in SASS",
		}}},
		{"loop with a call", callingLoop, []cudasass.Wait{{
			Function: "k", Address: 0x40, Reason: "the loop calls a subroutine",
		}}},
		{"indirect branch", indirectLoop, []cudasass.Wait{{
			Function: "k", Address: 0x30, Reason: "graph is degenerate: it has an indirect branch",
		}}},
		// A loop that stores to the address it reads is not waiting on
		// another writer.
		{"read-modify-write loop", strings.Replace(unboundedSpin, "NANOSLEEP 0x20", "STG.E [R2.64], R1", 1), nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := waitsOf(t, tt.listing); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("Waits =\n%+v\nwant\n%+v", got, tt.want)
			}
		})
	}
}

// TestWaitsDeadlineMutant removes the deadline compare from the bounded
// spin, leaving the back edge unconditional: the loop must be reclassified
// as unbounded.
func TestWaitsDeadlineMutant(t *testing.T) {
	mutant := boundedSpin
	for _, line := range []string{
		"        /*0070*/                   ISETP.GE.U32.AND P1, PT, R10, R8, PT ;\n",
		"        /*0080*/                   ISETP.GE.U32.AND.EX P1, PT, R11, R9, PT, P1 ;\n",
	} {
		if !strings.Contains(mutant, line) {
			t.Fatalf("listing lacks %q", line)
		}
		mutant = strings.Replace(mutant, line, "", 1)
	}
	mutant = strings.Replace(mutant, "@!P1 BRA `(.L_x_0)", "BRA `(.L_x_0)", 1)
	waits := waitsOf(t, mutant)
	if len(waits) != 1 || waits[0].Class != cudasass.WaitUnbounded {
		t.Fatalf("Waits = %+v, want one unbounded wait", waits)
	}
}

func TestCheckWaits(t *testing.T) {
	tests := []struct {
		name    string
		listing string
		want    string
	}{
		{"bounded", boundedSpin, ""},
		{"counted", countedSpin, ""},
		{"local", localBarrier, ""},
		{"planted unbounded spin", unboundedSpin, "1 unbounded or unclassified waits; k 0x30 unbounded: no exit condition"},
		{"unclassified", mbarrierWait, "1 unbounded or unclassified waits; k 0x30 unclassified: mbarrier"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d, err := cudasass.ParseString(tt.listing)
			if err != nil {
				t.Fatal(err)
			}
			err = cudasass.CheckWaits(d)
			var werr *cudasass.WaitError
			if tt.want == "" && err != nil || tt.want != "" && (!errors.As(err, &werr) || !strings.Contains(err.Error(), tt.want)) {
				t.Fatalf("CheckWaits = %v, want %q", err, tt.want)
			}
		})
	}
}

const gridStrideCopy = `
	.section	.text.k,"ax",@progbits
k:
.text.k:
        /*0000*/                   LDC.64 R16, c[0x0][0x380] ;
        /*0010*/                   LDC.64 R2, c[0x0][0x390] ;
        /*0020*/                   LDC R12, c[0x0][0x3a0] ;
        /*0030*/                   S2R R25, SR_TID.X ;
        /*0040*/                   MOV R24, 0x100 ;
.L_x_0:
        /*0050*/                   IMAD.WIDE R8, R25, 0x10, R16 ;
        /*0060*/                   LDG.E.128.CONSTANT R8, desc[UR6][R8.64] ;
        /*0070*/                   IMAD.WIDE R20, R25, 0x10, R2 ;
        /*0080*/                   IADD R25, R24, R25 ;
        /*0090*/                   ISETP.GE.AND P1, PT, R25, R12, PT ;
        /*00a0*/                   STG.E.128 desc[UR6][R20.64], R8 ;
        /*00b0*/              @!P1 BRA ` + "`" + `(.L_x_0) ;
        /*00c0*/                   EXIT ;
.L_x_1:
        /*00d0*/                   BRA ` + "`" + `(.L_x_1);
`
