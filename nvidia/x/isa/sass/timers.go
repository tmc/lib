package sass

//go:generate sh testdata/timers/gen.sh

import (
	"cmp"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
)

// A TimerKind names a way a timer read can sit in the wrong place relative to
// the work it brackets.
type TimerKind string

const (
	// EndReadBeforeWait is a timer read issued while the result of an
	// instruction issued after the previous timer read is still pending on
	// its scoreboard: the interval ends before that work completes.
	EndReadBeforeWait TimerKind = "end_read_before_wait"

	// StartReadBeforeWait is a timer read issued while the result of an
	// earlier instruction is still pending, where the wait for that result
	// falls before the next timer read: the interval includes the tail of
	// work issued before it began.
	StartReadBeforeWait TimerKind = "start_read_before_wait"

	// StoreUnfenced is a global or generic store or reduction issued between
	// two timer reads with no MEMBAR between it and the later read: the
	// interval covers the store's issue, not its completion.
	StoreUnfenced TimerKind = "store_unfenced"
)

// A TimerViolation is one misplaced timer read.
type TimerViolation struct {
	Kind TimerKind

	// Read is the timer read the violation is reported at: the closing read
	// for EndReadBeforeWait and StoreUnfenced, the opening read for
	// StartReadBeforeWait.
	Read uint64

	// Producer is the instruction whose result (or, for StoreUnfenced,
	// whose store) the interval does not bracket.
	Producer uint64

	// Wait is the instruction that waits on Producer's scoreboard, and End
	// the timer read that closes the interval, for StartReadBeforeWait only.
	Wait, End uint64
}

// A TimerReport is the timer placement of one function.
type TimerReport struct {
	Function string

	// Reads lists the address of every timer read, in address order.
	// ClockReads and GlobalTimerReads count the SR_CLOCK* and
	// SR_GLOBALTIMER* reads among them.
	Reads            []uint64
	ClockReads       int
	GlobalTimerReads int

	// Unchecked, when not empty, is why the placement could not be checked,
	// such as a listing without encodings or an architecture whose control
	// codes are not calibrated. Violations is then nil and means nothing.
	Unchecked string

	// PartialWaits counts DEPBAR.LE SBn, k waits with k > 0. Such a wait
	// retires only the oldest producers on SBn; the check retires none, so
	// a violation through SBn may not be real.
	PartialWaits int

	Violations []TimerViolation
}

// Checked reports whether the function has a timer read and its placement
// was checked. A function that is not checked has no verdict, clean or not.
func (r TimerReport) Checked() bool { return len(r.Reads) > 0 && r.Unchecked == "" }

// CheckTimers checks where fn reads SR_CLOCKLO, SR_CLOCKHI and
// SR_GLOBALTIMER* (by S2R, CS2R, S2UR or CS2UR) relative to the scoreboard
// waits of the work between them, using the control codes of arch.
//
// The check is a forward may-analysis over [NewCFG]: a violation is reported
// if it occurs on some path. Only write scoreboards are followed; a read
// scoreboard releases source registers and says nothing about completion.
// Timer reads are not producers. A wait is a wait-mask bit or DEPBAR.LE SBn,
// 0x0; see [TimerReport.PartialWaits] for other DEPBARs. Asynchronous copies
// and TMA, which complete through mbarriers rather than scoreboards, are not
// followed, nor are shared and local stores.
//
// The check needs every instruction's encoding (nvdisasm -hex) and an
// architecture [DecodeControl] accepts; otherwise the report is unchecked.
func CheckTimers(fn *Function, arch Arch) TimerReport {
	r := TimerReport{Function: fn.Name}
	for _, inst := range fn.Instructions {
		switch timerRead(inst) {
		case "clock":
			r.ClockReads++
		case "globaltimer":
			r.GlobalTimerReads++
		default:
			continue
		}
		r.Reads = append(r.Reads, inst.Address)
	}
	if len(r.Reads) == 0 {
		return r
	}
	ctrl := make(map[uint64]ControlCode, len(fn.Instructions))
	for _, inst := range fn.Instructions {
		c, err := DecodeControl(inst.Encoding, arch)
		if err != nil {
			r.Unchecked = fmt.Sprintf("%#x: %v", inst.Address, err)
			return r
		}
		ctrl[inst.Address] = c
		if b, k, ok := depbar(inst); ok && k > 0 && b >= 0 {
			r.PartialWaits++
		}
	}
	g, err := NewCFG(fn)
	if err != nil {
		r.Unchecked = err.Error()
		return r
	}
	if g.IsDegenerate {
		r.Unchecked = "control flow graph has indirect branches without targets"
		return r
	}

	t := &timerFlow{ctrl: ctrl}
	in := make([]timerState, len(g.Blocks))
	in[0] = newTimerState()
	for i := 1; i < len(in); i++ {
		in[i] = newTimerState()
	}
	work := []int{0}
	queued := map[int]bool{0: true}
	for len(work) > 0 {
		b := work[0]
		work = work[1:]
		queued[b] = false
		out := t.block(g.Blocks[b], in[b].clone(), nil)
		for _, s := range g.Successors(b) {
			if in[s].join(out) && !queued[s] {
				queued[s] = true
				work = append(work, s)
			}
		}
	}
	found := make(map[TimerViolation]bool)
	for b := range g.Blocks {
		t.block(g.Blocks[b], in[b].clone(), found)
	}
	r.Violations = slices.SortedFunc(maps.Keys(found), func(a, b TimerViolation) int {
		return cmp.Or(cmp.Compare(a.Read, b.Read), cmp.Compare(a.Kind, b.Kind),
			cmp.Compare(a.Producer, b.Producer), cmp.Compare(a.Wait, b.Wait), cmp.Compare(a.End, b.End))
	})
	return r
}

// timerRead returns "clock" or "globaltimer" if inst reads that timer, and ""
// otherwise.
func timerRead(inst Instruction) string {
	switch BaseOpcode(inst.Opcode) {
	case "CS2R", "CS2UR", "S2R", "S2UR":
	default:
		return ""
	}
	switch {
	case strings.Contains(inst.Operands, "SR_GLOBALTIMER"):
		return "globaltimer"
	case strings.Contains(inst.Operands, "SR_CLOCK"):
		return "clock"
	}
	return ""
}

// timerStore reports whether inst is a global or generic store, reduction
// or atomic.
func timerStore(inst Instruction) bool {
	switch BaseOpcode(inst.Opcode) {
	case "STG", "ST", "RED", "REDG", "ATOM", "ATOMG":
		return true
	}
	return false
}

// depbar parses DEPBAR.LE SBn, k. It returns ok false for any other
// instruction, and b < 0 for a DEPBAR it cannot read.
func depbar(inst Instruction) (b, k int, ok bool) {
	if BaseOpcode(inst.Opcode) != "DEPBAR" {
		return 0, 0, false
	}
	ops := splitOperands(inst.Operands)
	if len(ops) < 2 || !strings.HasPrefix(ops[0], "SB") {
		return -1, 0, true
	}
	b, err1 := strconv.Atoi(strings.TrimPrefix(ops[0], "SB"))
	k64, err2 := strconv.ParseInt(ops[1], 0, 32)
	if err1 != nil || err2 != nil {
		return -1, 0, true
	}
	return b, int(k64), true
}

// A timerFact is one thing that may be true on some path into a point.
type timerFact struct {
	kind       uint8  // pending result, pending store, or a leak awaiting its closing read
	bar        int8   // the scoreboard of a pending result
	producer   uint64 // the pending instruction
	afterTimer bool   // a timer read precedes the producer on this path
	timer      uint64 // the latest timer read after the producer, if hasTimer
	hasTimer   bool
	wait       uint64 // for a leak, the instruction that waited
}

const (
	factPending uint8 = iota
	factStore
	factLeak
)

type timerState struct {
	facts     map[timerFact]bool
	seenTimer bool
}

func newTimerState() timerState { return timerState{facts: make(map[timerFact]bool)} }

func (s timerState) clone() timerState {
	return timerState{facts: maps.Clone(s.facts), seenTimer: s.seenTimer}
}

// join adds o to s and reports whether s changed.
func (s *timerState) join(o timerState) bool {
	changed := false
	if o.seenTimer && !s.seenTimer {
		s.seenTimer = true
		changed = true
	}
	for f := range o.facts {
		if !s.facts[f] {
			s.facts[f] = true
			changed = true
		}
	}
	return changed
}

type timerFlow struct {
	ctrl map[uint64]ControlCode
}

// block runs s through b and returns the state at its end. If found is not
// nil, violations are added to it.
func (t *timerFlow) block(b BasicBlock, s timerState, found map[TimerViolation]bool) timerState {
	for _, inst := range b.Instructions {
		c := t.ctrl[inst.Address]
		waited := c.WaitMask
		if bar, k, ok := depbar(inst); ok && bar >= 0 && bar < 6 && k == 0 {
			waited |= 1 << uint(bar)
		}
		membar := BaseOpcode(inst.Opcode) == "MEMBAR"
		for f := range s.facts {
			switch {
			case f.kind == factPending && waited&(1<<uint(f.bar)) != 0,
				f.kind == factStore && membar:
				delete(s.facts, f)
				if f.kind == factPending && f.hasTimer {
					s.facts[timerFact{kind: factLeak, producer: f.producer, timer: f.timer, hasTimer: true, wait: inst.Address}] = true
				}
			}
		}
		if timerRead(inst) != "" {
			next := make(map[timerFact]bool, len(s.facts))
			for f := range s.facts {
				switch {
				case f.kind == factLeak:
					if found != nil {
						found[TimerViolation{Kind: StartReadBeforeWait, Read: f.timer, Producer: f.producer, Wait: f.wait, End: inst.Address}] = true
					}
					continue
				case f.afterTimer && !f.hasTimer && found != nil:
					kind := EndReadBeforeWait
					if f.kind == factStore {
						kind = StoreUnfenced
					}
					found[TimerViolation{Kind: kind, Read: inst.Address, Producer: f.producer}] = true
				}
				f.timer, f.hasTimer = inst.Address, true
				next[f] = true
			}
			s.facts = next
			s.seenTimer = true
			continue
		}
		if c.WriteBarrier != NoBarrier {
			s.facts[timerFact{kind: factPending, bar: int8(c.WriteBarrier), producer: inst.Address, afterTimer: s.seenTimer}] = true
		}
		if timerStore(inst) {
			s.facts[timerFact{kind: factStore, producer: inst.Address, afterTimer: s.seenTimer}] = true
		}
	}
	return s
}
