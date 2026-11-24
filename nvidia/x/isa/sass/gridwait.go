package sass

//go:generate sh testdata/mnemonics/gen.sh

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"strings"
)

// Mnemonics are the SASS spellings ptxas uses on one architecture for the
// instructions a programmatic dependent launch is checked by. They differ
// by architecture: ptxas 13.5 spells griddepcontrol.wait ACQBULK on
// sm_121a, so a check that looks for GRIDDEPCONTROL there matches nothing
// and cannot fail.
//
// Each spelling is a base opcode, or an opcode followed by the modifiers it
// must carry, such as "LDG.E.CONSTANT". An instruction matches a spelling
// when its opcode is the spelling or the spelling followed by more
// modifiers.
//
// [MnemonicsFor] returns spellings that a compiled control kernel showed.
// A Mnemonics built by hand has had no such check.
type Mnemonics struct {
	Arch    Arch
	Toolkit string // the CUDA toolkit whose ptxas the control was compiled with
	Wait    string // griddepcontrol.wait
	Trigger string // griddepcontrol.launch_dependents
	NCLoad  string // ld.global.nc, a non-coherent global load
}

// mnemonics holds, for each architecture, the spellings its control kernel
// showed: testdata/mnemonics/probe.cu compiled for that architecture by
// testdata/mnemonics/gen.sh, in the CUDA image that script pins.
// TestMnemonicControls fails an entry without its recorded control, and a
// recorded control without its entry.
//
// The spellings are a property of the toolkit as well as the architecture:
// these are ptxas 13.5's, which spells griddepcontrol.wait ACQBULK even on
// sm_90. An architecture with no recorded control is refused.
var mnemonics = map[Arch]Mnemonics{
	"sm_90":   {Arch: "sm_90", Toolkit: "13.5", Wait: "ACQBULK", Trigger: "PREEXIT", NCLoad: "LDG.E.CONSTANT"},
	"sm_100a": {Arch: "sm_100a", Toolkit: "13.5", Wait: "ACQBULK", Trigger: "PREEXIT", NCLoad: "LDG.E.CONSTANT"},
	SM103a:    {Arch: SM103a, Toolkit: "13.5", Wait: "ACQBULK", Trigger: "PREEXIT", NCLoad: "LDG.E.CONSTANT"},
	"sm_120a": {Arch: "sm_120a", Toolkit: "13.5", Wait: "ACQBULK", Trigger: "PREEXIT", NCLoad: "LDG.E.CONSTANT"},
	SM121a:    {Arch: SM121a, Toolkit: "13.5", Wait: "ACQBULK", Trigger: "PREEXIT", NCLoad: "LDG.E.CONSTANT"},
}

// MnemonicsFor returns the spellings ptxas uses on arch. It returns an
// error if no control kernel compiled for arch has been recorded.
func MnemonicsFor(arch Arch) (Mnemonics, error) {
	m, ok := mnemonics[arch]
	if !ok {
		return Mnemonics{}, fmt.Errorf("cudasass: no recorded mnemonic control for %s", arch)
	}
	return m, nil
}

// Matches reports whether opcode is an instance of spelling.
func Matches(opcode, spelling string) bool {
	op := strings.ToUpper(strings.TrimSpace(opcode))
	sp := strings.ToUpper(spelling)
	return sp != "" && (op == sp || strings.HasPrefix(op, sp+"."))
}

// globalReads are the base opcodes that read global memory a preceding grid
// may have written: plain and generic loads, atomics, and the asynchronous
// copies cp.async (LDGSTS), cp.async.bulk (UBLKCP) and the tensor memory
// accelerator (UTMALDG). Constant-bank loads read what the host wrote
// before the launch, and shared and local loads read the block's own
// memory, so they are not listed.
var globalReads = map[string]bool{
	"LDG": true, "LD": true, "ATOM": true, "ATOMG": true,
	"LDGSTS": true, "UBLKCP": true, "UTMALDG": true,
}

// ErrDegenerate reports a control flow graph with an indirect branch, whose
// paths an analysis cannot enumerate.
var ErrDegenerate = errors.New("cudasass: graph is degenerate: it has an indirect branch")

// LoadsBeforeWait returns the global-memory reads in g that can execute
// before the grid-dependency wait m.Wait, ordered by address.
//
// A read is reported if some path from the function's entry reaches it
// without passing an instruction that matches m.Wait and always executes.
// A wait under a guard other than @PT does not count, because on the path
// where the guard is false the read goes ahead. A block no path reaches is
// never reported. A call is not assumed to wait.
//
// Text order is not control flow: a read placed after the wait in the
// listing can still be reached before it by a branch around the wait, and
// LoadsBeforeWait reports it.
//
// The reads recognized are LDG, LD, ATOM, ATOMG, LDGSTS, UBLKCP and UTMALDG.
// It returns [ErrDegenerate] if g has an indirect branch.
func (g *CFG) LoadsBeforeWait(m Mnemonics) ([]Instruction, error) {
	if m.Wait == "" {
		return nil, errors.New("cudasass: loads before wait: no wait spelling")
	}
	if g.IsDegenerate {
		return nil, ErrDegenerate
	}
	n := len(g.Blocks)
	preds := make([][]int, n)
	for _, e := range g.Edges {
		preds[e.To] = append(preds[e.To], e.From)
	}
	// waits reports whether block b always executes a wait, and the
	// index of the first such instruction.
	waits := func(b int) (int, bool) {
		for k, inst := range g.Blocks[b].Instructions {
			if always, _ := guard(inst.Predicate); always && Matches(inst.Opcode, m.Wait) {
				return k, true
			}
		}
		return 0, false
	}
	// waited[b] is true when every path to the start of b passes a wait.
	// It starts true everywhere but the entry and only falls.
	waited := make([]bool, n)
	for b := 1; b < n; b++ {
		waited[b] = true
	}
	for changed := true; changed; {
		changed = false
		for b := 1; b < n; b++ {
			w := len(preds[b]) > 0
			for _, p := range preds[b] {
				_, pw := waits(p)
				if !waited[p] && !pw {
					w = false
					break
				}
			}
			if w != waited[b] {
				waited[b], changed = w, true
			}
		}
	}
	reach := g.reachable()
	var out []Instruction
	for b, blk := range g.Blocks {
		if waited[b] || !reach[b] {
			continue
		}
		end, ok := waits(b)
		if !ok {
			end = len(blk.Instructions)
		}
		for _, inst := range blk.Instructions[:end] {
			if globalReads[BaseOpcode(inst.Opcode)] {
				out = append(out, inst)
			}
		}
	}
	slices.SortFunc(out, func(a, b Instruction) int { return cmp.Compare(a.Address, b.Address) })
	return out, nil
}

// reachable reports which blocks some path from the entry reaches.
func (g *CFG) reachable() []bool {
	seen := make([]bool, len(g.Blocks))
	stack := []int{0}
	seen[0] = true
	for len(stack) > 0 {
		b := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, s := range g.Successors(b) {
			if !seen[s] {
				seen[s] = true
				stack = append(stack, s)
			}
		}
	}
	return seen
}
