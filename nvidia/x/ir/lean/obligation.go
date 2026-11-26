package lean

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/contract"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

const obligationModel = "ptx-structural-v2"

type obligationFact struct {
	id         string
	theorem    string
	checks     [][2]uint64
	hypotheses []contract.Assumption
	goals      []string
	phase      *phaseTrace
}

// phaseTrace records one initialized phase, one arrival and an aggregate of
// completion bytes from the declared copy instructions before the wait.
type phaseTrace struct {
	initial, tx, complete, parity uint64
}

func inspectObligations(m *loweredModel, c contract.LaunchContract, src []byte) ([]obligationFact, error) {
	var instructions []*ptxast.Instr
	if len(src) != 0 {
		p, err := ptxast.Parse(src)
		if err != nil {
			return nil, fmt.Errorf("lean: parse PTX: %w", err)
		}
		if p.Target() != c.TargetArch {
			return nil, fmt.Errorf("lean: PTX target %q differs from contract %q", p.Target(), c.TargetArch)
		}
		found := false
		for _, fn := range p.Funcs() {
			if fn.Entry && fn.Name == c.KernelName && fn.Body != nil {
				if found {
					return nil, fmt.Errorf("lean: duplicate PTX entry %q", fn.Name)
				}
				found = true
				instructions = ptxast.Instrs(fn.Body)
			}
		}
		if !found {
			return nil, fmt.Errorf("lean: missing PTX entry %q", c.KernelName)
		}
	}
	get := func(s contract.Site) (*ptxast.Instr, error) {
		if s.PC == nil || *s.PC >= len(instructions) {
			return nil, fmt.Errorf("lean: unknown or unsupported PTX instruction site %+v", s)
		}
		return instructions[*s.PC], nil
	}
	assumptions := make(map[string]contract.Assumption)
	for _, a := range c.Assumptions {
		for _, s := range a.Sites {
			if s.IROp != nil {
				if !slices.ContainsFunc(m.Ops, func(op loweredOp) bool { return op.ID == *s.IROp }) {
					return nil, fmt.Errorf("lean: unknown IR operation %d", *s.IROp)
				}
			} else if _, err := get(s); err != nil {
				return nil, err
			}
		}
		assumptions[a.ID] = a
	}

	facts := make([]obligationFact, 0, len(c.Obligations))
	for i, o := range c.Obligations {
		f := obligationFact{id: o.ID, theorem: fmt.Sprintf("obligation_%d", i)}
		for _, id := range o.AssumptionIDs {
			f.hypotheses = append(f.hypotheses, assumptions[id])
		}
		var err error
		switch o.Kind {
		case "sync_order":
			s := o.SyncOrder
			var producer, consumer *ptxast.Instr
			producer, err = get(s.Producer)
			if err == nil {
				consumer, err = get(s.Consumer)
			}
			if err == nil {
				if producer.Mnemonic != "st" || consumer.Mnemonic != "ld" ||
					!producer.HasMod("release") || !consumer.HasMod("acquire") ||
					barrierAddr(producer, 0) == "" || barrierAddr(producer, 0) != barrierAddr(consumer, 1) {
					err = fmt.Errorf("expected release store and acquire load on the same named object")
				} else {
					err = checkScope(s.Scope, producer, consumer)
					for _, in := range []*ptxast.Instr{producer, consumer} {
						f.checks = append(f.checks, [2]uint64{scopeCode(in), scopeCodeFor(s.Scope)})
					}
				}
			}
		case "mbarrier_phase":
			f.checks, f.phase, err = checkBarrier(*o.MBarrierPhase, instructions, get)
		case "cta_residency":
			// The declared wait graph is validated by contract.Validate. There
			// is no artifact-derived CTA scheduling model in this exporter.
			for _, w := range o.CTAResidency.Waits {
				for i, a := range f.hypotheses {
					if a.Kind == "required_coresidency" && w.Producer < a.Params.ResidentCTAs {
						f.goals = append(f.goals, fmt.Sprintf("(%d : Nat) < resident_%d", w.Producer, i))
						break
					}
				}
			}
			if len(f.goals) == 0 {
				f.goals = append(f.goals, fmt.Sprintf("(%d : Nat) = 0", len(o.CTAResidency.Waits)))
			}
		}
		if err != nil {
			return nil, fmt.Errorf("lean: obligation %q: %w", o.ID, err)
		}
		facts = append(facts, f)
	}
	return facts, nil
}

func checkScope(want string, ins ...*ptxast.Instr) error {
	for _, in := range ins {
		if scopeCode(in) != scopeCodeFor(want) {
			return fmt.Errorf("%s has scope different from %s", in.Opcode(), want)
		}
	}
	return nil
}

func scopeCode(in *ptxast.Instr) uint64 {
	for _, mod := range in.Mods {
		if code := scopeCodeFor(mod); code != 0 {
			return code
		}
	}
	return 0
}

func scopeCodeFor(scope string) uint64 {
	switch scope {
	case "cta":
		return 1
	case "cluster":
		return 2
	case "gpu":
		return 3
	case "sys":
		return 4
	}
	return 0
}

// A named shared or global object is required. Registers need a dataflow model.
func barrierAddr(in *ptxast.Instr, i int) string {
	if i >= len(in.Args) {
		return ""
	}
	addr, ok := in.Args[i].(*ptxast.Addr)
	if !ok || addr.Offset != 0 {
		return ""
	}
	sym, ok := addr.Base.(*ptxast.Sym)
	if !ok {
		return ""
	}
	return sym.Name
}

func operandNat(in *ptxast.Instr, i int) (uint64, error) {
	if i < len(in.Args) {
		if imm, ok := in.Args[i].(*ptxast.Imm); ok {
			return strconv.ParseUint(imm.Text, 0, 32)
		}
	}
	return 0, fmt.Errorf("%s requires a constant operand at %d", in.Opcode(), i)
}

func checkBarrier(s contract.MBarrierPhase, instructions []*ptxast.Instr, get func(contract.Site) (*ptxast.Instr, error)) ([][2]uint64, *phaseTrace, error) {
	init, err := get(s.Init)
	if err != nil {
		return nil, nil, err
	}
	arrive, err := get(s.Arrive)
	if err != nil {
		return nil, nil, err
	}
	wait, err := get(s.Wait)
	if err != nil {
		return nil, nil, err
	}
	if *s.Init.PC >= *s.Arrive.PC || *s.Arrive.PC >= *s.Wait.PC ||
		init.Mnemonic != "mbarrier" || !init.HasMod("init") ||
		arrive.Mnemonic != "mbarrier" || !arrive.HasMod("arrive") ||
		wait.Mnemonic != "mbarrier" || !wait.HasMod("try_wait") || !wait.HasMod("parity") ||
		!arrive.HasMod("release") || !wait.HasMod("acquire") ||
		barrierAddr(init, 0) != s.Barrier || barrierAddr(arrive, 1) != s.Barrier || barrierAddr(wait, 1) != s.Barrier {
		return nil, nil, fmt.Errorf("expected named barrier init, release arrival and acquire parity wait in order")
	}
	if err := checkScope(s.Scope, arrive, wait); err != nil {
		return nil, nil, err
	}
	for i, in := range instructions[:*s.Wait.PC+1] {
		if in.Guard != nil || in.Mnemonic == "bra" || in.Mnemonic == "brx" || in.Mnemonic == "call" ||
			in.Mnemonic == "ret" || in.Mnemonic == "exit" {
			return nil, nil, fmt.Errorf("control flow before barrier wait at PC %d is outside the model", i)
		}
		if in.Mnemonic == "mbarrier" && in != init && in != arrive && in != wait {
			return nil, nil, fmt.Errorf("additional barrier event at PC %d is outside the model", i)
		}
	}
	count, err := operandNat(init, 1)
	if err != nil {
		return nil, nil, err
	}
	parity, err := operandNat(wait, 2)
	if err != nil {
		return nil, nil, err
	}
	var tx uint64
	if arrive.HasMod("expect_tx") {
		tx, err = operandNat(arrive, 2)
		if err != nil {
			return nil, nil, err
		}
	}
	var completedBytes uint64
	for _, in := range instructions[*s.Arrive.PC+1 : *s.Wait.PC] {
		if in.Mnemonic == "cp" && in.HasMod("async") && in.HasMod("bulk") &&
			in.HasMod("mbarrier::complete_tx::bytes") && barrierAddr(in, 3) == s.Barrier {
			n, err := operandNat(in, 2)
			if err != nil {
				return nil, nil, err
			}
			completedBytes += n
		}
	}
	checks := [][2]uint64{
		{count, uint64(s.Arrivals)}, {count, 1}, {parity, uint64(s.Phase)}, {parity, 0},
		{tx, uint64(s.TxBytes)}, {completedBytes, tx},
		{scopeCode(arrive), scopeCodeFor(s.Scope)}, {scopeCode(wait), scopeCodeFor(s.Scope)},
	}
	for _, pair := range checks {
		if pair[0] != pair[1] {
			return nil, nil, fmt.Errorf("barrier arrival, phase or transaction mismatch: got %d, want %d", pair[0], pair[1])
		}
	}
	return checks, &phaseTrace{count, tx, completedBytes, parity}, nil
}

func emitObligations(b *strings.Builder, facts []obligationFact) []string {
	var names []string
	if slices.ContainsFunc(facts, func(f obligationFact) bool { return f.phase != nil }) {
		b.WriteString(phasePrelude)
	}
	for _, f := range facts {
		names = append(names, f.theorem)
		fmt.Fprintf(b, "theorem %s", f.theorem)
		for i, a := range f.hypotheses {
			switch a.Kind {
			case "required_coresidency":
				fmt.Fprintf(b, " (resident_%d : Nat) (h%d : %d ≤ resident_%d)", i, i, a.Params.ResidentCTAs, i)
			case "poll_read_bound":
				fmt.Fprintf(b, " (reads_%d : Nat) (_h%d : reads_%d ≤ %d)", i, i, i, a.Params.MaxPollCount)
			case "poll_agreement":
				fmt.Fprintf(b, " (agrees_%d : Bool) (_h%d : agrees_%d = true)", i, i, i)
			case "extension_fairness":
				fmt.Fprintf(b, " (fair_%d : Prop) (_h%d : fair_%d)", i, i, i)
			}
		}
		goals := slices.Clone(f.goals)
		if p := f.phase; p != nil {
			goals = append(goals, fmt.Sprintf("phaseReady [%d, %d, %d, %d] = true", p.initial, p.tx, p.complete, p.parity))
		}
		for _, pair := range f.checks {
			goals = append(goals, fmt.Sprintf("(%d : Nat) = %d", pair[0], pair[1]))
		}
		fmt.Fprintf(b, " : %s := by ", strings.Join(goals, " ∧ "))
		if len(f.goals) > 0 && len(f.hypotheses) > 0 {
			b.WriteString("omega\n")
		} else {
			b.WriteString("decide\n")
		}
	}
	return names
}

// A first-phase trace contains an init count, one arrival's transaction
// expectation, completed bytes and the observed wait parity, in that order.
const phasePrelude = `
def phaseReady : List Nat → Bool
  | [arrivals, expectedBytes, completedBytes, parity] =>
    decide (arrivals = 1 ∧ expectedBytes = completedBytes ∧ parity = 0)
  | _ => false
`
