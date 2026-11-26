package ptxsync

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// Status describes the scope of a check.
type Status uint8

const (
	// Unknown means the checker has not established a barrier schedule.
	Unknown Status = iota
	// Checked means a finite, thread-independent full-CTA barrier schedule
	// was established, assuming legal PTX and ordinary instruction progress.
	Checked
)

func (s Status) String() string {
	if s == Checked {
		return "CHECKED"
	}
	return "UNKNOWN"
}

// Barrier identifies one static full-CTA synchronization instruction.
type Barrier struct {
	Line int
	ID   uint8
}

// Finding explains why the checker could not establish a schedule.
type Finding struct {
	Line   int
	Reason string
}

// Report is the source-level check for one entry. Barriers is populated only
// when the schedule is established and gives its execution order.
type Report struct {
	Entry    string
	Status   Status
	Barriers []Barrier
	Findings []Finding
}

// Check parses source and reports on each kernel entry in source order.
// The checker assumes legal PTX for the target and does not validate operand
// types, address validity, memory ordering, or machine-code lowering.
func Check(source []byte) ([]Report, error) {
	module, err := ptxast.Parse(source)
	if err != nil {
		return nil, err
	}
	var opaque []*ptxast.Raw
	for _, decl := range module.Decls {
		if raw, ok := decl.(*ptxast.Raw); ok {
			opaque = append(opaque, raw)
		}
	}
	var reports []Report
	for _, decl := range module.Decls {
		f, ok := decl.(*ptxast.Func)
		if !ok || !f.Entry {
			continue
		}
		r := Report{Entry: f.Name}
		for _, raw := range opaque {
			r.note(raw.Line, "opaque module declaration")
		}
		r.check(f)
		reports = append(reports, r)
	}
	return reports, nil
}

func (r *Report) note(line int, reason string) {
	r.Findings = append(r.Findings, Finding{line, reason})
}

func (r *Report) check(f *ptxast.Func) {
	if f.Body == nil {
		r.note(f.Line, "entry has no body")
		return
	}
	labels := make(map[string]bool)
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		switch s := s.(type) {
		case *ptxast.Raw:
			r.note(s.Line, "opaque statement")
		case *ptxast.Directive:
			if s.Name != ".loc" {
				r.note(s.Line, "unmodeled directive "+s.Name)
			}
		case *ptxast.Label:
			if labels[s.Name] {
				r.note(s.Line, "duplicate label "+s.Name)
			}
			labels[s.Name] = true
		case *ptxast.Instr:
			if reason := orderingGap(s); reason != "" {
				r.note(s.Line, s.Opcode()+": "+reason)
			}
		}
		return true
	})
	if len(r.Findings) != 0 {
		return
	}

	g := ptxpass.NewCFG(f)
	seen := make([]bool, len(g.Blocks))
	var barriers []Barrier
	for b := g.Blocks[0]; ; b = b.Succs[0] {
		if len(b.Instrs) == 0 {
			r.note(f.Line, "empty entry")
			return
		}
		if seen[b.Index] {
			r.note(b.Instrs[0].Line, "control-flow cycle needs a termination argument")
			return
		}
		seen[b.Index] = true
		for _, in := range b.Instrs {
			switch in.Opcode() {
			case "bar.sync", "bar.cta.sync", "barrier.sync", "barrier.cta.sync",
				"barrier.sync.aligned", "barrier.cta.sync.aligned":
				id, ok := fullBarrier(in)
				if !ok {
					r.note(in.Line, "barrier needs an unpredicated immediate ID and no participant count")
					return
				}
				barriers = append(barriers, Barrier{in.Line, id})
			case "bra", "bra.uni":
				// bra.uni only promises uniformity in a warp. The check
				// requires the same path for all threads in the CTA.
				if in.Guard != nil || len(in.Args) != 1 {
					r.note(in.Line, "branch target or CTA-wide uniformity is unproved")
					return
				}
			case "ret", "exit":
				if in.Guard != nil || len(in.Args) != 0 {
					r.note(in.Line, "termination is not unconditional")
					return
				}
			default:
				if !localInstruction(in) {
					r.note(in.Line, "unmodeled instruction "+in.Opcode())
					return
				}
			}
		}
		last := b.Instrs[len(b.Instrs)-1]
		switch last.Mnemonic {
		case "ret", "exit":
			if len(barriers) == 0 {
				r.note(last.Line, "no full-CTA barrier on the path")
				return
			}
			r.Status, r.Barriers = Checked, barriers
			return
		default:
			if len(b.Succs) != 1 {
				r.note(last.Line, "unresolved target or implicit exit")
				return
			}
		}
	}
}

func fullBarrier(in *ptxast.Instr) (uint8, bool) {
	if in.Guard != nil || len(in.Args) != 1 {
		return 0, false
	}
	imm, ok := in.Args[0].(*ptxast.Imm)
	if !ok {
		return 0, false
	}
	id, ok := imm.Uint()
	return uint8(id), ok && id < 16
}

func localInstruction(in *ptxast.Instr) bool {
	if !slices.Contains([]string{"mov", "add", "sub", "and", "or", "xor"}, in.Mnemonic) {
		return false
	}
	if len(in.Mods) != 1 || !slices.Contains([]string{"b32", "b64", "u32", "u64", "s32", "s64"}, in.Mods[0]) {
		return false
	}
	want := 3
	if in.Mnemonic == "mov" {
		want = 2
	}
	if len(in.Args) != want {
		return false
	}
	if _, ok := in.Args[0].(*ptxast.Reg); !ok {
		return false
	}
	for _, arg := range in.Args[1:] {
		switch arg.(type) {
		case *ptxast.Reg, *ptxast.Imm:
		default:
			return false
		}
	}
	return true
}

func orderingGap(in *ptxast.Instr) string {
	switch {
	case in.Mnemonic == "mbarrier" || in.HasMod("mbarrier") || slices.ContainsFunc(in.Mods, func(m string) bool {
		return strings.HasPrefix(m, "mbarrier::")
	}):
		return "mbarrier object identity, phase and arrival balance are unproved"
	case (in.Mnemonic == "fence" || in.Mnemonic == "membar") && in.HasMod("proxy"),
		in.HasMod("async"), strings.Contains(in.Mnemonic, "_async"), in.Mnemonic == "tcgen05":
		return "async or proxy completion and alias ordering are unproved"
	case in.Mnemonic == "atom" || in.Mnemonic == "red" || in.Mnemonic == "fence" || in.Mnemonic == "membar",
		in.HasMod("acquire"), in.HasMod("release"), in.HasMod("acq_rel"), in.HasMod("relaxed"):
		return fmt.Sprintf("memory order and scope pairing are unproved for %s", in.Mnemonic)
	default:
		return ""
	}
}
