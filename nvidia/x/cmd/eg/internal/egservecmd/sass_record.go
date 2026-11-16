package egservecmd

import (
	_ "embed"
	"fmt"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/nn/attn"
)

// simpleRecordArch is the target whose compilation in
// testdata/multiarch.txtar the simple trajectory reports: the GB10's, the
// one target whose SASS control codes cudasass can decode.
const simpleRecordArch = "sm_121a"

// sm121aSASS is the complete sm_121a disassembly of the simple trajectory,
// written by gen_multiarch.go from the same compilation as
// testdata/multiarch.txtar. Its first line names the toolkit, the source
// hash and the command.
//
//go:embed testdata/sm_121a.sass
var sm121aSASS string

// loadRecordedSASS parses the complete sm_121a listing, after checking that
// it was compiled from the source testdata/multiarch.txtar records.
var loadRecordedSASS = sync.OnceValues(func() (*sass.Disassembly, error) {
	rec, err := loadMultiarch()
	if err != nil {
		return nil, err
	}
	head, text, _ := strings.Cut(sm121aSASS, "\n")
	if want := "source sha256 " + rec.sourceSum; !strings.Contains(head, want) {
		return nil, fmt.Errorf("sm_121a listing: header %q does not name %s", head, want)
	}
	d, err := sass.Parse(strings.NewReader(text))
	if err != nil {
		return nil, fmt.Errorf("sm_121a listing: %w", err)
	}
	return d, nil
})

// recordedFunction returns candidate iter's recorded sm_121a function.
func recordedFunction(iter int) (*sass.Function, error) {
	d, err := loadRecordedSASS()
	if err != nil {
		return nil, err
	}
	name := attn.KernelStreamEntry(iter)
	fn := d.Function(name)
	if fn == nil {
		return nil, fmt.Errorf("no recorded sm_121a listing for %s", name)
	}
	return fn, nil
}

// peakLiveGPRs returns the largest number of general registers live at
// once anywhere in fn, and the address of an instruction after which that
// many are live.
//
// Liveness is solved over fn's control flow graph to a fixed point. A call
// passes control to the callee and each return to every call's return
// site, so a subroutine called from several places sees the union of what
// its callers keep live: the count is an upper bound where call sites
// differ. A graph with an unresolved indirect branch is refused.
//
// This is a property of the code, not the number of registers ptxas
// allocates, which also counts registers the ABI reserves.
func peakLiveGPRs(fn *sass.Function) (peak int, pc uint64, err error) {
	g, err := sass.NewCFG(fn)
	if err != nil {
		return 0, 0, err
	}
	if g.IsDegenerate {
		return 0, 0, fmt.Errorf("%s: control flow graph has unresolved indirect branches", fn.Name)
	}
	n := len(g.Blocks)
	succ := make([][]int, n)
	var callReturns, rets []int
	for _, e := range g.Edges {
		if e.Kind == sass.Call {
			callReturns = append(callReturns, e.From+1)
		}
	}
	for i, b := range g.Blocks {
		last := b.Instructions[len(b.Instructions)-1]
		isCall := sass.BaseOpcode(last.Opcode) == "CALL"
		for _, e := range g.Edges {
			if e.From != i || (isCall && e.Kind == sass.FallThrough) {
				continue
			}
			succ[i] = append(succ[i], e.To)
		}
		if sass.BaseOpcode(last.Opcode) == "RET" {
			rets = append(rets, i)
		}
	}
	for _, r := range rets {
		for _, c := range callReturns {
			if c < n {
				succ[r] = append(succ[r], c)
			}
		}
	}

	liveIn := make([]sass.LiveSet, n)
	liveOut := make([]sass.LiveSet, n)
	after := make([][]sass.LiveSet, n)
	for changed := true; changed; {
		changed = false
		for i := n - 1; i >= 0; i-- {
			out := sass.LiveSet{}
			for _, s := range succ[i] {
				for r := range liveIn[s] {
					out[r] = true
				}
			}
			liveOut[i] = out
			in, a, err := blockLiveness(g.Blocks[i], out)
			if err != nil {
				return 0, 0, fmt.Errorf("%s: %w", fn.Name, err)
			}
			after[i] = a
			if len(in) != len(liveIn[i]) {
				liveIn[i] = in
				changed = true
			}
		}
	}

	for i, b := range g.Blocks {
		if k := countGPRs(liveIn[i]); k > peak {
			peak, pc = k, b.Start
		}
		for j, s := range after[i] {
			if k := countGPRs(s); k > peak {
				peak, pc = k, b.Instructions[j].Address
			}
		}
	}
	return peak, pc, nil
}

// blockLiveness returns the registers live on entry to b and after each of
// its instructions, given those live on exit. The entry set is the set
// after a no-op placed before b's first instruction.
func blockLiveness(b sass.BasicBlock, liveOut sass.LiveSet) (sass.LiveSet, []sass.LiveSet, error) {
	padded := sass.BasicBlock{
		Start:        b.Start,
		End:          b.End,
		Instructions: append([]sass.Instruction{{Opcode: "NOP"}}, b.Instructions...),
	}
	sets, err := sass.Liveness(padded, liveOut, sass.SM121a)
	if err != nil {
		return nil, nil, err
	}
	return sets[0], sets[1:], nil
}

func countGPRs(s sass.LiveSet) int {
	n := 0
	for r := range s {
		if r.Class == sass.GPR {
			n++
		}
	}
	return n
}
