package mioprobe

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// An Inst is one instruction of an nvdisasm listing.
type Inst struct {
	Offset   uint64 // byte offset within the kernel's text section
	Text     string // the instruction as nvdisasm printed it, without ';'
	Mnemonic string // opcode and modifiers, such as "CS2R.32"
	Reg      string // the special register read, such as "SR_CLOCKLO", or ""
}

// A LoopCensus is the body of a kernel's one loop.
type LoopCensus struct {
	Body  []Inst         // the instructions from the loop head to its back branch
	Reads []Inst         // the special-register reads in Body
	Ops   map[string]int // Body's mnemonics, counted by their first dot-separated part
}

var (
	instLine  = regexp.MustCompile(`^\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;`)
	labelLine = regexp.MustCompile(`^\s*(\.L_x_\d+):`)
	branchTo  = regexp.MustCompile("`\\((\\.L_x_\\d+)\\)")
	specialOp = map[string]bool{"S2R": true, "S2UR": true, "CS2R": true, "CS2UR": true}
)

// Census returns the census of every loop in an nvdisasm -c listing of one
// kernel, in program order. A loop is the instructions from the target of a
// backward branch to that branch.
func Census(listing string) ([]LoopCensus, error) {
	insts, spans, err := parseListing(listing)
	if err != nil {
		return nil, err
	}
	var loops []LoopCensus
	for _, sp := range spans {
		c := LoopCensus{Body: insts[sp[0] : sp[1]+1], Ops: map[string]int{}}
		for _, in := range c.Body {
			if in.Reg != "" {
				c.Reads = append(c.Reads, in)
			}
			op, _, _ := strings.Cut(in.Mnemonic, ".")
			c.Ops[op]++
		}
		loops = append(loops, c)
	}
	return loops, nil
}

// CheckTailTimers reports an error unless an nvdisasm -c listing reads
// SR_CLOCKLO and SR_GLOBALTIMERLO after the back branch of its last loop.
// Those reads close the tail loop's windows, which [Arm.CheckValue] tests
// the loop's last value against; a read that ptxas hoisted above the loop
// would close the window early.
func CheckTailTimers(listing string) error {
	insts, spans, err := parseListing(listing)
	if err != nil {
		return err
	}
	if len(spans) == 0 {
		return fmt.Errorf("tail timers: listing has no loop")
	}
	end := spans[len(spans)-1][1]
	clock, timer := false, false
	for _, in := range insts[end+1:] {
		clock = clock || in.Reg == "SR_CLOCKLO"
		timer = timer || in.Reg == "SR_GLOBALTIMERLO"
	}
	if !clock || !timer {
		return fmt.Errorf("tail timers: after the last loop's back branch at %#x, SR_CLOCKLO read %v, SR_GLOBALTIMERLO read %v; want both", insts[end].Offset, clock, timer)
	}
	return nil
}

// parseListing returns the instructions of an nvdisasm -c listing and the
// [first, last] instruction indices of each loop, in program order.
func parseListing(listing string) ([]Inst, [][2]int, error) {
	var (
		insts  []Inst
		labels = map[string]int{} // label -> index of the next instruction
		spans  [][2]int
	)
	for _, line := range strings.Split(listing, "\n") {
		if m := labelLine.FindStringSubmatch(line); m != nil {
			labels[m[1]] = len(insts)
			continue
		}
		m := instLine.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		off, err := strconv.ParseUint(m[1], 16, 64)
		if err != nil {
			return nil, nil, fmt.Errorf("census: offset %q: %w", m[1], err)
		}
		if b := branchTo.FindStringSubmatch(m[2]); b != nil {
			// A branch to itself is the trailing trap after EXIT, not a loop.
			if at, ok := labels[b[1]]; ok && at < len(insts) {
				spans = append(spans, [2]int{at, len(insts)})
			}
		}
		insts = append(insts, parseInst(off, m[2]))
	}
	return insts, spans, nil
}

// CheckLoops reports whether loops are the timed and tail loops of arm a
// with k instructions under test, each passing [LoopCensus.Check].
func CheckLoops(loops []LoopCensus, a Arm, reg string, k int) error {
	if len(loops) != 2 {
		return fmt.Errorf("arm %s: kernel has %d loops, want 2", a.Name, len(loops))
	}
	for _, c := range loops {
		if err := c.Check(a, reg, k); err != nil {
			return err
		}
	}
	return nil
}

func parseInst(off uint64, text string) Inst {
	in := Inst{Offset: off, Text: text}
	f := strings.Fields(text)
	if len(f) > 0 && strings.HasPrefix(f[0], "@") {
		f = f[1:]
	}
	if len(f) == 0 {
		return in
	}
	in.Mnemonic = f[0]
	op, _, _ := strings.Cut(in.Mnemonic, ".")
	if specialOp[op] && len(f) == 3 {
		in.Reg = f[2]
	}
	return in
}

// Check reports whether c is the loop of arm a with k instructions under
// test. For an arm that reads a special register, the loop must read reg
// exactly k times, each with a.Instr, and read no other special register.
// For any other arm, the loop must read no special register and hold
// exactly k instructions whose mnemonic starts with a.Instr.
func (c LoopCensus) Check(a Arm, reg string, k int) error {
	if a.Reg != "" {
		if len(c.Reads) != k {
			return fmt.Errorf("arm %s: loop has %d special-register reads, want %d", a.Name, len(c.Reads), k)
		}
		for _, in := range c.Reads {
			if in.Mnemonic != a.Instr || in.Reg != reg {
				return fmt.Errorf("arm %s: loop reads with %q, want %s %s", a.Name, in.Text, a.Instr, reg)
			}
		}
		return nil
	}
	if len(c.Reads) != 0 {
		return fmt.Errorf("arm %s: loop reads a special register: %q", a.Name, c.Reads[0].Text)
	}
	if n := c.Ops[a.Instr]; n != k {
		return fmt.Errorf("arm %s: loop has %d %s, want %d", a.Name, n, a.Instr, k)
	}
	return nil
}
