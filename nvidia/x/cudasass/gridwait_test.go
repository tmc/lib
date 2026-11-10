package cudasass_test

import (
	"errors"
	"fmt"
	"log"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasass"
)

// kernelListing builds a one-function nvdisasm listing named k from instruction
// lines, numbering them 0x10 apart. A line ending in ":" is a label.
func kernelListing(lines ...string) string {
	var b strings.Builder
	b.WriteString(".section .text.k,\"ax\",@progbits\n.text.k:\n")
	addr := 0
	for _, l := range lines {
		if strings.HasSuffix(l, ":") {
			fmt.Fprintf(&b, "%s\n", l)
			continue
		}
		fmt.Fprintf(&b, "        /*%04x*/ %s ;\n", addr, strings.ReplaceAll(l, "'", "`"))
		addr += 0x10
	}
	return b.String()
}

func graph(t *testing.T, src string) *cudasass.CFG {
	t.Helper()
	d, err := cudasass.ParseString(src)
	if err != nil {
		t.Fatal(err)
	}
	g, err := cudasass.NewCFG(d.Function("k"))
	if err != nil {
		t.Fatal(err)
	}
	return g
}

// testWait spells the wait in these tests. It is not a real spelling, so
// nothing here depends on what any ptxas emits.
var testWait = cudasass.Mnemonics{Arch: "test", Wait: "GRIDWAIT"}

func TestLoadsBeforeWait(t *testing.T) {
	tests := []struct {
		name string
		src  string
		want []uint64
	}{
		{"load before the wait", kernelListing(
			"LDG.E R2, desc[UR4][R2.64]",
			"GRIDWAIT",
			"LDG.E R3, desc[UR4][R4.64]",
			"EXIT",
		), []uint64{0x00}},
		{"wait first", kernelListing(
			"GRIDWAIT",
			"LDG.E R3, desc[UR4][R4.64]",
			"ATOMG.E.ADD.STRONG.GPU PT, R2, desc[UR6][R2.64], R5",
			"EXIT",
		), nil},
		{"a branch around the wait", kernelListing(
			"@P0 BRA '(.L_x_0)",
			"GRIDWAIT",
			".L_x_0:",
			"LDG.E R3, desc[UR4][R4.64]",
			"EXIT",
		), []uint64{0x20}},
		{"a guarded wait does not count", kernelListing(
			"@P0 GRIDWAIT",
			"LDG.E R3, desc[UR4][R4.64]",
			"EXIT",
		), []uint64{0x10}},
		{"waits on both arms", kernelListing(
			"@P0 BRA '(.L_x_0)",
			"GRIDWAIT",
			"BRA '(.L_x_1)",
			".L_x_0:",
			"GRIDWAIT.EXTRA",
			".L_x_1:",
			"LDG.E R3, desc[UR4][R4.64]",
			"EXIT",
		), nil},
		{"a loop entered after the wait", kernelListing(
			"GRIDWAIT",
			".L_x_0:",
			"LDG.E R3, desc[UR4][R4.64]",
			"@P0 BRA '(.L_x_0)",
			"EXIT",
		), nil},
		{"a loop that waits on its second trip", kernelListing(
			".L_x_0:",
			"LDG.E R3, desc[UR4][R4.64]",
			"GRIDWAIT",
			"@P0 BRA '(.L_x_0)",
			"EXIT",
		), []uint64{0x00}},
		{"constant, shared and local loads are not global reads", kernelListing(
			"LDC R1, c[0x0][0x28]",
			"LDS R2, [R3]",
			"LDL R4, [R1]",
			"LDGSTS.E [R5], desc[UR4][R6.64]",
			"GRIDWAIT",
			"EXIT",
		), []uint64{0x30}},
		{"code no branch reaches is not reported", kernelListing(
			"GRIDWAIT",
			"EXIT",
			"LDG.E R3, desc[UR4][R4.64]",
			"EXIT",
		), nil},
		{"an unreachable loop is not reported", kernelListing(
			"GRIDWAIT",
			"EXIT",
			".L_x_0:",
			"LDG.E R3, desc[UR4][R4.64]",
			"BRA '(.L_x_0)",
		), nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := graph(t, tt.src).LoadsBeforeWait(testWait)
			if err != nil {
				t.Fatal(err)
			}
			var addrs []uint64
			for _, inst := range got {
				addrs = append(addrs, inst.Address)
			}
			if fmt.Sprint(addrs) != fmt.Sprint(tt.want) {
				t.Errorf("loads before wait at %#x, want %#x", addrs, tt.want)
			}
		})
	}
}

// TestLoadsBeforeWaitMisspelled shows how a wrong spelling fails: every
// load is reported, so a check that no protected load precedes the wait
// fails loudly instead of passing.
func TestLoadsBeforeWaitMisspelled(t *testing.T) {
	g := graph(t, kernelListing("GRIDWAIT", "LDG.E R3, desc[UR4][R4.64]", "EXIT"))
	got, err := g.LoadsBeforeWait(cudasass.Mnemonics{Wait: "GRIDDEPCONTROL"})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 {
		t.Errorf("misspelled wait: got %d loads before it, want the 1 load in the function", len(got))
	}
}

func TestLoadsBeforeWaitRefuses(t *testing.T) {
	g := graph(t, kernelListing("BRX R2", "GRIDWAIT", "LDG.E R3, desc[UR4][R4.64]", "EXIT"))
	if _, err := g.LoadsBeforeWait(testWait); !errors.Is(err, cudasass.ErrDegenerate) {
		t.Errorf("indirect branch: err = %v, want ErrDegenerate", err)
	}
	if _, err := graph(t, kernelListing("EXIT")).LoadsBeforeWait(cudasass.Mnemonics{}); err == nil {
		t.Error("no wait spelling: err = nil, want an error")
	}
}

func TestMatches(t *testing.T) {
	tests := []struct {
		opcode, spelling string
		want             bool
	}{
		{"ACQBULK", "ACQBULK", true},
		{"LDG.E.CONSTANT", "LDG.E.CONSTANT", true},
		{"LDG.E.CONSTANT.128", "LDG.E.CONSTANT", true},
		{"LDG.E", "LDG.E.CONSTANT", false},
		{"ACQBULKX", "ACQBULK", false},
		{"ACQBULK", "", false},
	}
	for _, tt := range tests {
		if got := cudasass.Matches(tt.opcode, tt.spelling); got != tt.want {
			t.Errorf("Matches(%q, %q) = %v, want %v", tt.opcode, tt.spelling, got, tt.want)
		}
	}
}

func ExampleCFG_LoadsBeforeWait() {
	d, err := cudasass.ParseString(`.section .text.k,"ax",@progbits
.text.k:
        /*0000*/       LDG.E R2, desc[UR4][R2.64] ;
        /*0010*/   @P0 BRA ` + "`" + `(.L_x_0) ;
        /*0020*/       GRIDWAIT ;
.L_x_0:
        /*0030*/       LDG.E R3, desc[UR4][R4.64] ;
        /*0040*/       EXIT ;
`)
	if err != nil {
		log.Fatal(err)
	}
	g, err := cudasass.NewCFG(d.Function("k"))
	if err != nil {
		log.Fatal(err)
	}
	// A real check takes its spellings from MnemonicsFor.
	loads, err := g.LoadsBeforeWait(cudasass.Mnemonics{Wait: "GRIDWAIT"})
	if err != nil {
		log.Fatal(err)
	}
	for _, inst := range loads {
		fmt.Printf("%#04x %s %s\n", inst.Address, inst.Opcode, inst.Operands)
	}
	// Output:
	// 0x0000 LDG.E R2, desc[UR4][R2.64]
	// 0x0030 LDG.E R3, desc[UR4][R4.64]
}
