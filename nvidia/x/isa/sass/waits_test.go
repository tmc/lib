package sass_test

import (
	"errors"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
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

// callingLoop is a counted loop that calls a subroutine. The subroutine
// loads, but no exit depends on the load.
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

// spinBesideCalledLoop spins on the flag, and also leaves when a
// subroutine returns 0. The subroutine counts R4 up to R5 in a loop of
// its own, so the exit through it depends on nothing the spin carries
// from one iteration to the next: it is not a spin count.
const spinBesideCalledLoop = waitHeader +
	".L_x_0:\n" +
	"        /*0030*/                   LDG.E.STRONG.SYS R0, [R2.64] ;\n" +
	"        /*0040*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;\n" +
	"        /*0050*/               @P0 EXIT ;\n" +
	"        /*0060*/                   CALL.REL.NOINC `(.L_x_9) ;\n" +
	"        /*0070*/                   ISETP.NE.AND P1, PT, R4, RZ, PT ;\n" +
	"        /*0080*/               @P1 BRA `(.L_x_0) ;\n" +
	"        /*0090*/                   EXIT ;\n" +
	".L_x_9:\n" +
	"        /*00a0*/                   MOV R4, RZ ;\n" +
	".L_x_8:\n" +
	"        /*00b0*/                   IADD3 R4, R4, 0x1, RZ ;\n" +
	"        /*00c0*/                   ISETP.LT.AND P2, PT, R4, R5, PT ;\n" +
	"        /*00d0*/               @P2 BRA `(.L_x_8) ;\n" +
	"        /*00e0*/                   RET.REL.NODEC R20 `(k) ;\n" +
	".L_x_1:\n" +
	"        /*00f0*/                   BRA `(.L_x_1);\n"

// spinCallingLoad spins on a flag the subroutine it calls loads, at an
// address the loop also stores to.
const spinCallingLoad = waitHeader +
	".L_x_0:\n" +
	"        /*0030*/                   STG.E [R2.64], RZ ;\n" +
	"        /*0040*/                   CALL.REL.NOINC `(.L_x_9) ;\n" +
	"        /*0050*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;\n" +
	"        /*0060*/              @!P0 BRA `(.L_x_0) ;\n" +
	"        /*0070*/                   EXIT ;\n" +
	".L_x_9:\n" +
	"        /*0080*/                   LDG.E.STRONG.SYS R0, [R2.64] ;\n" +
	"        /*0090*/                   RET.REL.NODEC R20 `(k) ;\n" +
	".L_x_1:\n" +
	"        /*00a0*/                   BRA `(.L_x_1);\n"

// spinPredicatedCall spins on a flag, and when P3 holds, calls a
// subroutine that overwrites the loaded value with zero.
const spinPredicatedCall = waitHeader +
	".L_x_0:\n" +
	"        /*0030*/                   LDG.E.STRONG.SYS R0, [R2.64] ;\n" +
	"        /*0040*/               @P3 CALL.REL.NOINC `(.L_x_9) ;\n" +
	"        /*0050*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;\n" +
	"        /*0060*/              @!P0 BRA `(.L_x_0) ;\n" +
	"        /*0070*/                   EXIT ;\n" +
	".L_x_9:\n" +
	"        /*0080*/                   MOV R0, RZ ;\n" +
	"        /*0090*/                   RET.REL.NODEC R20 `(k) ;\n" +
	".L_x_1:\n" +
	"        /*00a0*/                   BRA `(.L_x_1);\n"

// indirectLoop spins on the flag but jumps through a register.
const indirectLoop = waitHeader +
	".L_x_0:\n" +
	"        /*0030*/                   LDG.E.STRONG.SYS R0, [R2.64] ;\n" +
	"        /*0040*/                   ISETP.NE.AND P0, PT, R0, RZ, PT ;\n" +
	"        /*0050*/               @P0 BRX R6 -0x60 ;\n" +
	"        /*0060*/                   BRA `(.L_x_0) ;\n" +
	".L_x_1:\n" +
	"        /*0070*/                   BRA `(.L_x_1);\n"

func waitsOf(t *testing.T, listing string) []sass.Wait {
	t.Helper()
	d, err := sass.ParseString(listing)
	if err != nil {
		t.Fatal(err)
	}
	g, err := sass.NewCFG(d.Functions[0])
	if err != nil {
		t.Fatal(err)
	}
	return g.Waits()
}

// countedOrLoaded ends when its counter R6 reaches R7 or when the running
// sum of what it loads passes R11, as ptxas compiles
// for (i = 0; i < n && sum < lim; i++): one back edge taken when both
// conditions hold, and the fall-through, taken when either fails, exits.
const countedOrLoaded = waitHeader +
	"        /*0030*/                   MOV R6, RZ ;\n" +
	".L_x_0:\n" +
	"        /*0040*/                   LDS R9, [R6] ;\n" +
	"        /*0050*/                   IADD R6, R6, 0x1 ;\n" +
	"        /*0060*/                   ISETP.GE.AND P0, PT, R6, R7, PT ;\n" +
	"        /*0070*/                   FADD R0, R9, R0 ;\n" +
	"        /*0080*/                   FSETP.LTU.AND P1, PT, R0, R11, PT ;\n" +
	"        /*0090*/              @!P0 BRA P1, `(.L_x_0) ;\n" +
	"        /*00a0*/                   EXIT ;\n" +
	".L_x_1:\n" +
	"        /*00b0*/                   BRA `(.L_x_1);\n"

// countedAndLoaded leaves through its taken edge, only when the counter
// and the loaded sum agree, so the counter alone does not end it.
const countedAndLoaded = waitHeader +
	"        /*0030*/                   MOV R6, RZ ;\n" +
	".L_x_0:\n" +
	"        /*0040*/                   LDS R9, [R6] ;\n" +
	"        /*0050*/                   IADD R6, R6, 0x1 ;\n" +
	"        /*0060*/                   ISETP.GE.AND P0, PT, R6, R7, PT ;\n" +
	"        /*0070*/                   FADD R0, R9, R0 ;\n" +
	"        /*0080*/                   FSETP.LTU.AND P1, PT, R0, R11, PT ;\n" +
	"        /*0090*/               @P0 BRA !P1, `(.L_x_1) ;\n" +
	"        /*00a0*/                   BRA `(.L_x_0) ;\n" +
	".L_x_1:\n" +
	"        /*00b0*/                   EXIT ;\n"

func TestWaits(t *testing.T) {
	tests := []struct {
		name    string
		listing string
		want    []sass.Wait
	}{
		{"bounded spin", boundedSpin, []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitBounded,
			Reason: "a deadline exit stores before it leaves",
			Loads:  []uint64{0x30}, Timers: []uint64{0x60}, Causes: []uint64{0xb0},
		}}},
		{"bounded spin without a cause code", strings.Replace(boundedSpin, "STG.E [R4.64], R13", "NOP", 1), []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitBoundedNoCause,
			Reason: "no deadline exit stores before it leaves",
			Loads:  []uint64{0x30}, Timers: []uint64{0x60},
		}}},
		{"unbounded spin", unboundedSpin, []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		{"counter or loaded value", countedOrLoaded, []sass.Wait{{
			Function: "k", Address: 0x40, Class: sass.WaitCounted,
			Reason: "no deadline found, but an exit depends on a value the loop carries, such as a spin count",
			Loads:  []uint64{0x40},
		}}},
		{"counter and loaded value", countedAndLoaded, []sass.Wait{{
			Function: "k", Address: 0x40, Class: sass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x40},
		}}},
		{"local barrier and counted loop", localBarrier, []sass.Wait{{
			Function: "k", Address: 0x40, Class: sass.WaitLocal, Reason: "BAR.SYNC.DEFER_BLOCKING",
		}}},
		// The deadline read only before the loop is loop-invariant: the
		// compare cannot change while the loop spins.
		{"deadline read outside the loop", strings.Replace(boundedSpin, "CS2R R10, SR_GLOBALTIMERLO", "MOV R10, R6", 1), []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		{"flag through an unclassified opcode", strings.Replace(unboundedSpin, "ISETP.NE.AND P0, PT, R0, RZ, PT", "HSETP2.NE.AND P0, PT, R0.H0_H0, RZ.H0_H0, PT", 1), []sass.Wait{{
			Function: "k", Address: 0x30,
			Reason: "an exit condition depends on HSETP2.NE.AND, outside the covered subset",
		}}},
		// A deadline on the high word of %globaltimer alone reads the
		// second register of CS2R's pair.
		{"deadline on the high word", strings.Replace(strings.Replace(boundedSpin,
			"ISETP.GE.U32.AND P1, PT, R10, R8, PT", "NOP", 1),
			"ISETP.GE.U32.AND.EX P1, PT, R11, R9, PT, P1", "ISETP.GE.U32.AND P1, PT, R11, R9, PT", 1), []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitBounded,
			Reason: "a deadline exit stores before it leaves",
			Loads:  []uint64{0x30}, Timers: []uint64{0x60}, Causes: []uint64{0xb0},
		}}},
		// A predicated write of the flag register does not hide the load
		// it may leave in place.
		{"flag overwritten under a predicate", strings.Replace(unboundedSpin, "NANOSLEEP 0x20", "@P2 MOV R0, RZ", 1), []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		{"flag in the high word of a 64-bit load", strings.Replace(strings.Replace(unboundedSpin,
			"LDG.E.STRONG.SYS R0, [R2.64]", "LDG.E.64.STRONG.SYS R0, [R2.64]", 1),
			"ISETP.NE.AND P0, PT, R0, RZ, PT", "ISETP.NE.AND P0, PT, R1, RZ, PT", 1), []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		// A grid-stride copy, from StoreKVCache in a GB10 capture: the
		// exit compares the index with R12, set before the loop, and the
		// 128-bit load into R8 writes R8 to R11, not R12. It is not a wait.
		{"grid-stride copy beside a vector load", gridStrideCopy, nil},
		// A dot product, from BatchLinearGEMV in the same capture: the
		// weight address is a LEA and LEA.HI.X with a carry, and the exit
		// compares the index with R13, set before the loop. It is not a
		// wait.
		{"dot product through LEA.HI.X", dotProduct, nil},
		{"spin count", countedSpin, []sass.Wait{{
			Function: "k", Address: 0x40, Class: sass.WaitCounted,
			Reason: "no deadline found, but an exit depends on a value the loop carries, such as a spin count",
			Loads:  []uint64{0x40},
		}}},
		{"mbarrier try-wait", mbarrierWait, []sass.Wait{{
			Function: "k", Address: 0x30,
			Reason: "mbarrier try-wait without a deadline; its producer is not visible in SASS",
		}}},
		{"loop with a call", callingLoop, nil},
		// A subroutine that calls another cannot be followed, and the
		// loop might wait inside it.
		{"loop with a nested call", strings.Replace(callingLoop, "LDG.E R12, [R2.64]", "CALL.REL.NOINC `(.L_x_1)", 1), []sass.Wait{{
			Function: "k", Address: 0x40, Reason: "an exit condition depends on a call the analysis cannot follow: it calls a subroutine",
		}}},
		// An exit that does not depend on what the call defines still
		// leaves the call unread: the loop might wait inside it.
		{"exit beside a call that cannot be followed", strings.NewReplacer(
			"LDG.E R12, [R2.64]", "CALL.REL.NOINC `(.L_x_1)",
			"IADD3 R0, R0, 0x1, RZ", "MOV R0, 0x10").Replace(callingLoop), []sass.Wait{{
			Function: "k", Address: 0x40, Reason: "the loop calls a subroutine the analysis cannot follow: it calls a subroutine",
		}}},
		// The recursion is a loop of its own, through the Call edge.
		{"loop with a recursive call", strings.Replace(callingLoop, "LDG.E R12, [R2.64]", "CALL.REL.NOINC `(.L_x_9)", 1), []sass.Wait{
			{Function: "k", Address: 0x40, Reason: "an exit condition depends on a call the analysis cannot follow: it calls a subroutine"},
			{Function: "k", Address: 0x90, Reason: "the loop calls a subroutine the analysis cannot follow: it reaches its own call"},
		}},
		{"subroutine that branches into the loop", strings.Replace(callingLoop, "LDG.E R12, [R2.64]", "@P1 BRA `(.L_x_0)", 1), []sass.Wait{{
			Function: "k", Address: 0x40, Reason: "an exit condition depends on a call the analysis cannot follow: it reaches its own call",
		}}},
		{"subroutine that exits", strings.Replace(callingLoop, "LDG.E R12, [R2.64]", "@P1 EXIT", 1), []sass.Wait{{
			Function: "k", Address: 0x40, Reason: "an exit condition depends on a call the analysis cannot follow: it can leave the function",
		}}},
		{"loop with an uncovered call", strings.Replace(callingLoop, "LDG.E R12, [R2.64]", "F2I.U64.F64.TRUNC R12, R2", 1), []sass.Wait{{
			Function: "k", Address: 0x40, Reason: "an exit condition depends on a call the analysis cannot follow: it has F2I.U64.F64.TRUNC, outside the covered subset",
		}}},
		// The 64-bit division subroutine converts a float to a 64-bit
		// integer, and a call to it can be followed.
		{"loop with a call that converts", strings.Replace(callingLoop, "LDG.E R12, [R2.64]", "F2I.U64.TRUNC R12, R2", 1), nil},
		// A loop inside the subroutine is not a spin count of the loop
		// that calls it.
		{"spin beside a called loop", spinBesideCalledLoop, []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		// The operand text [R2.64] the loop stores to is not taken to
		// name what the subroutine loads.
		{"spin on a load in a subroutine", spinCallingLoad, []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x80},
		}}},
		// A call that may not happen does not hide the load before it.
		{"spin past a predicated call", spinPredicatedCall, []sass.Wait{{
			Function: "k", Address: 0x30, Class: sass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  []uint64{0x30},
		}}},
		{"indirect branch", indirectLoop, []sass.Wait{{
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
	if len(waits) != 1 || waits[0].Class != sass.WaitUnbounded {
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
			d, err := sass.ParseString(tt.listing)
			if err != nil {
				t.Fatal(err)
			}
			err = sass.CheckWaits(d)
			var werr *sass.WaitError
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

// TestWaitsOfRealKernels classifies the loops of whole kernels whose exit
// conditions reach LEA, FSETP, FSEL, FMNMX, MUFU, FCHK, HADD2, VIMNMX,
// WARPSYNC or BREAK. Barriers (WaitLocal) are left out.
//
// BatchArgmax and CausalFlashAttentionDecode are two of the kernels a
// Llama-3.2-1B serving capture launched (see testdata/README.md). Their
// loops step through rows, keys and reduction strides; no exit depends on
// a load, so none is a wait, including the CausalFlashAttentionDecode loop
// that calls the division slow path. The softmax loops, through FMNMX and
// MUFU.EX2, compare a key index, not a score.
//
// spin.cu's waits reach their flag only through those opcodes, and must
// stay unbounded: covering an opcode must not hide the load an exit
// depends on. call.cu's reach it only through a called subroutine, and
// must stay unbounded too: following a call must not hide the load.
//
// bounded.cu holds the four classes as nvcc compiles them. Its acquire
// loads are LDG.E.STRONG.GPU followed by CCTL.IVALL, and the deadline of
// bounded is read by CS2UR into uniform registers and compared by UISETP
// on the back edge's BRA.U. bounded.mutant.sm_121a.sass is the same
// listing with that compare overwritten by a NOP and the BRA.U made
// unconditional: bounded must become unbounded.
func TestWaitsOfRealKernels(t *testing.T) {
	unbounded := func(fn string, addr uint64, loads ...uint64) sass.Wait {
		return sass.Wait{
			Function: fn, Address: addr, Class: sass.WaitUnbounded,
			Reason: "no exit condition depends on a %globaltimer read inside the loop",
			Loads:  loads,
		}
	}
	tests := []struct {
		path string
		want []sass.Wait
	}{
		{"testdata/liverange/batchargmax.sm_121a.wide.sass", nil},
		{"testdata/waits/causalflashattentiondecode.sm_121.sass", nil},
		// The loop of div64.cu calls a 64-bit division subroutine that
		// converts with F2I.U64.TRUNC.
		{"testdata/div64/div64.sass", nil},
		{"testdata/waits/spin.sm_121a.sass", []sass.Wait{
			{
				Function: "walk", Address: 0x110, Class: sass.WaitCounted,
				Reason: "no deadline found, but an exit depends on a value the loop carries, such as a spin count",
				Loads:  []uint64{0x130},
			},
			unbounded("spin_vimnmx", 0x40, 0x40),
			unbounded("spin_select", 0x40, 0x70, 0x80),
			unbounded("spin_mufu", 0x40, 0x40),
			unbounded("spin_fmnmx", 0x40, 0x40),
			unbounded("spin_half", 0x40, 0x40),
			unbounded("spin_fsetp", 0x40, 0x40),
		}},
		{"testdata/waits/call.sm_121a.sass", []sass.Wait{
			// One call passes the counter n, the other the flag;
			// the exit after the first depends on n alone.
			{
				Function: "spin_call_twice", Address: 0xa0, Class: sass.WaitCounted,
				Reason: "no deadline found, but an exit depends on a value the loop carries, such as a spin count",
				Loads:  []uint64{0xb0},
			},
			unbounded("spin_div", 0x30, 0x40),
			unbounded("spin_call_branch", 0x20, 0x30),
			unbounded("spin_call", 0x20, 0x30),
		}},
		{"testdata/waits/bounded.sm_121a.sass", []sass.Wait{
			{
				Function: "counted", Address: 0x50, Class: sass.WaitCounted,
				Reason: "no deadline found, but an exit depends on a value the loop carries, such as a spin count",
				Loads:  []uint64{0x50},
			},
			unbounded("unbounded", 0xb0, 0xc0),
			{
				Function: "bounded_nocause", Address: 0xb0, Class: sass.WaitBoundedNoCause,
				Reason: "no deadline exit stores before it leaves",
				Loads:  []uint64{0xe0}, Timers: []uint64{0xb0},
			},
			{
				Function: "bounded", Address: 0x70, Class: sass.WaitBounded,
				Reason: "a deadline exit stores before it leaves",
				Loads:  []uint64{0x70}, Timers: []uint64{0xb0}, Causes: []uint64{0x100},
			},
		}},
		{"testdata/waits/bounded.mutant.sm_121a.sass", []sass.Wait{
			{
				Function: "counted", Address: 0x50, Class: sass.WaitCounted,
				Reason: "no deadline found, but an exit depends on a value the loop carries, such as a spin count",
				Loads:  []uint64{0x50},
			},
			unbounded("unbounded", 0xb0, 0xc0),
			{
				Function: "bounded_nocause", Address: 0xb0, Class: sass.WaitBoundedNoCause,
				Reason: "no deadline exit stores before it leaves",
				Loads:  []uint64{0xe0}, Timers: []uint64{0xb0},
			},
			unbounded("bounded", 0x70, 0x70),
		}},
	}
	for _, tt := range tests {
		t.Run(tt.path[strings.LastIndexByte(tt.path, '/')+1:], func(t *testing.T) {
			data, err := os.ReadFile(tt.path)
			if err != nil {
				t.Fatal(err)
			}
			d, err := sass.ParseString(string(data))
			if err != nil {
				t.Fatal(err)
			}
			var got []sass.Wait
			for _, fn := range d.Functions {
				g, err := sass.NewCFG(fn)
				if err != nil {
					t.Fatal(err)
				}
				for _, w := range g.Waits() {
					if w.Class != sass.WaitLocal {
						got = append(got, w)
					}
				}
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("Waits =\n%+v\nwant\n%+v", got, tt.want)
			}
		})
	}
}

// dotProduct is BatchLinearGEMV from a GB10 capture up to the end of its
// strided dot product, with an EXIT in place of the warp reduction that
// follows.
const dotProduct = `
	.section	.text.k,"ax",@progbits
k:
.text.k:
        /*0000*/                   LDC R1, c[0x0][0x37c] ;
        /*0010*/                   S2R R0, SR_CTAID.X ;
        /*0020*/                   S2UR UR5, SR_CTAID.Y ;
        /*0030*/                   LDC R2, c[0x0][0x3a8] ;
        /*0040*/                   LDC R3, c[0x0][0x3a4] ;
        /*0050*/                   ISETP.LE.AND P0, PT, R2, UR5, PT ;
        /*0060*/                   ISETP.GE.OR P0, PT, R0, R3, P0 ;
        /*0070*/               @P0 EXIT ;
        /*0080*/                   S2R R2, SR_TID.X ;
        /*0090*/                   LDC R13, c[0x0][0x3a0] ;
        /*00a0*/                   LDCU.64 UR6, c[0x0][0x358] ;
        /*00b0*/                   BSSY.RECONVERGENT B0, ` + "`" + `(.L_x_293) ;
        /*00c0*/                   HFMA2 R10, -RZ, RZ, 0, 0 ;
        /*00d0*/                   LDCU.64 UR8, c[0x0][0x380] ;
        /*00e0*/                   ISETP.GE.AND P0, PT, R2, R13, PT ;
        /*00f0*/               @P0 BRA ` + "`" + `(.L_x_294) ;
        /*0100*/                   LDC R12, c[0x0][0x360] ;
        /*0110*/                   MOV R10, RZ ;
        /*0120*/                   MOV R11, R2 ;
        /*0130*/                   LDC.64 R8, c[0x0][0x388] ;
.L_x_295:
        /*0140*/                   SHF.R.S32.HI R5, RZ, 0x1f, R11 ;
        /*0150*/                   MOV R4, R11 ;
        /*0160*/                   IMAD.WIDE R14, R13, UR5, R4 ;
        /*0170*/                   IMAD R5, R0, R13, R11 ;
        /*0180*/                   LEA R6, P0, R14, UR8, 0x2 ;
        /*0190*/                   IMAD.WIDE R4, R5, 0x4, R8 ;
        /*01a0*/                   LEA.HI.X R7, R14, UR9, R15, 0x2, P0 ;
        /*01b0*/                   LDG.E R4, desc[UR6][R4.64] ;
        /*01c0*/                   LDG.E R7, desc[UR6][R6.64] ;
        /*01d0*/                   IADD R11, R12, R11 ;
        /*01e0*/                   ISETP.GE.AND P0, PT, R11, R13, PT ;
        /*01f0*/                   FFMA R10, R7, R4, R10 ;
        /*0200*/              @!P0 BRA ` + "`" + `(.L_x_295) ;
.L_x_294:
        /*0210*/                   NOP ;
        /*0220*/                   BSYNC.RECONVERGENT B0 ;
.L_x_293:
        /*0230*/                   EXIT ;
.L_x_296:
        /*0240*/                   BRA ` + "`" + `(.L_x_296);
`

// TestWaitsAbortPoll classifies the serve megakernel's grid-barrier loop,
// as abortpoll.cu cuts it down. The loop reads the abort word only when a
// spin count says so; with the deadline deleted, that count gates a load
// but ends nothing, so the wait is unbounded, not counted.
func TestWaitsAbortPoll(t *testing.T) {
	listing, err := os.ReadFile("testdata/waits/abortpoll.sm_121a.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := sass.ParseString(string(listing))
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		function string
		want     sass.WaitClass
	}{
		{"grid_sync", sass.WaitBounded},
		{"grid_sync_nodeadline", sass.WaitUnbounded},
	} {
		fn := d.Function(tt.function)
		if fn == nil {
			t.Fatalf("listing has no function %s", tt.function)
		}
		g, err := sass.NewCFG(fn)
		if err != nil {
			t.Fatalf("%s: %v", tt.function, err)
		}
		var got []sass.Wait
		for _, w := range g.Waits() {
			if w.Class != sass.WaitLocal {
				got = append(got, w)
			}
		}
		if len(got) != 1 || got[0].Class != tt.want {
			t.Errorf("%s: waits %+v, want one %v wait", tt.function, got, tt.want)
		}
	}
}

// TestWaitsJumpTable classifies waits behind a switch that ptxas compiles
// to a jump table, whose BRX and BRXU targets nvdisasm names: the graph
// takes its edges from those names instead of giving up as degenerate.
func TestWaitsJumpTable(t *testing.T) {
	listing, err := os.ReadFile("testdata/waits/jumptable.sm_121a.sass")
	if err != nil {
		t.Fatal(err)
	}
	d, err := sass.ParseString(string(listing))
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		function string
		want     sass.WaitClass
	}{
		{"jumptable", sass.WaitBounded},
		{"jumptable_nodeadline", sass.WaitUnbounded},
	} {
		g, err := sass.NewCFG(d.Function(tt.function))
		if err != nil {
			t.Fatalf("%s: %v", tt.function, err)
		}
		if g.IsDegenerate {
			t.Errorf("%s: graph is degenerate: indirect blocks %v", tt.function, g.Indirect)
		}
		n := 0
		for _, w := range g.Waits() {
			if w.Class == sass.WaitLocal {
				continue
			}
			n++
			if w.Class != tt.want {
				t.Errorf("%s %#x: %v (%s), want %v", tt.function, w.Address, w.Class, w.Reason, tt.want)
			}
		}
		if n != 6 {
			t.Errorf("%s: %d waits, want one per case, 6", tt.function, n)
		}
	}
}
