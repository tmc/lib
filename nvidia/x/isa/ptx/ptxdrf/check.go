package ptxdrf

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/equiv"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A Verdict is the outcome of a check.
type Verdict uint8

const (
	// Unknown means the checker established neither result.
	Unknown Verdict = iota
	// Proved means every conflicting pair of accesses in the bounded unit
	// is ordered, under the package's assumptions.
	Proved
	// Racy means some conflicting pair is unordered, or an mbarrier is
	// misused (Report.Faults), on a path the checker explored.
	Racy
	// Vacuous means the checker found nothing to order: the entry
	// accesses memory, but no conflicting pair of shared-memory
	// accesses was checked. Report.Excluded says why.
	Vacuous
)

func (v Verdict) String() string {
	switch v {
	case Proved:
		return "proved"
	case Racy:
		return "race"
	case Vacuous:
		return "vacuous"
	}
	return "unknown"
}

// Options configures a check.
type Options struct {
	// Block is the CTA shape. Zero uses .reqntid, or else .maxntid.
	Block [3]int

	// Unroll is how many times each loop back edge may be taken; zero
	// means 1, so each loop body runs at most twice.
	Unroll int

	// ElectLowest assumes elect.sync elects the lowest lane of its
	// member mask. Without it, elect.sync gives unknown results.
	ElectLowest bool

	// MaxPaths and MaxSteps bound the exploration; zero means 512 paths
	// and 1<<22 instruction steps per path.
	MaxPaths int
	MaxSteps int

	// Solver, if set, decides whether the uniform conditions of a path
	// that has a race can all hold. A race on an infeasible path is
	// dropped; without a solver, races are reported unchecked.
	Solver equiv.Solver
}

func (o Options) unroll() int {
	if o.Unroll <= 0 {
		return 1
	}
	return o.Unroll
}

func (o Options) maxWorlds() int {
	if o.MaxPaths <= 0 {
		return 512
	}
	return o.MaxPaths
}

func (o Options) maxSteps() int {
	if o.MaxSteps <= 0 {
		return 1 << 22
	}
	return o.MaxSteps
}

// An Access is one side of a race.
type Access struct {
	Line      int
	Thread    int // the thread, or the thread that issued an async copy
	Iteration int // 1 for the first pass through a loop body
	Write     bool
	Async     bool // performed by a bulk copy in the async proxy
}

// A Race is an unordered conflicting pair.
type Race struct {
	First, Second Access
	Address       string
	Missing       string   // the ordering edge that is absent
	Path          []string // the uniform conditions of the path
	Feasible      string   // "sat", or "unchecked" without a solver
}

// A Note is a reason the checker could not prove a unit.
type Note struct {
	Line   int
	Reason string
}

// A Report is the result for one kernel entry.
type Report struct {
	Entry   string
	Verdict Verdict
	Paths   int // paths explored
	Pairs   int // conflicting pairs checked, summed over paths
	Races   []Race
	Unknown []Note
	// Induction notes each loop proved for every trip count by barrier
	// induction, and the assumption that proof rests on.
	Induction []Note
	Faults    []Note // mbarrier misuse: a deadlock, or init of a valid object
	Dropped   int    // events beyond the unit: after a barrier or wait the unit does not complete

	// Accesses counts the entry's memory-access instructions, and
	// Excluded those of them that are in no checked pair, by reason.
	Accesses int
	Excluded []Exclusion
}

// An Exclusion counts the memory-access instructions of an entry that
// no checked pair covers, for one reason.
type Exclusion struct {
	Reason string
	Count  int
}

// Check checks each kernel entry in src, or the named ones.
func Check(src []byte, opt Options, entries ...string) ([]Report, error) {
	m, err := ptxast.Parse(src)
	if err != nil {
		return nil, fmt.Errorf("parse ptx: %w", err)
	}
	var out []Report
	for _, d := range m.Decls {
		f, ok := d.(*ptxast.Func)
		if !ok || !f.Entry || f.Body == nil || len(entries) > 0 && !slices.Contains(entries, f.Name) {
			continue
		}
		out = append(out, checkEntry(m, f, opt))
	}
	return out, nil
}

func checkEntry(m *ptxast.Module, f *ptxast.Func, opt Options) (r Report) {
	r.Entry = f.Name
	den := newDenominator(f)
	defer den.fill(&r)
	p, err := newProg(m, f, opt)
	if err != nil {
		if errors.Is(err, errNoShape) && sharedFree(m, f, den) {
			// Without the CTA shape nothing could be checked, but
			// nothing here touches shared memory either.
			for in, sp := range den.space {
				if sp == "generic" {
					den.global[in] = true
				}
			}
			r.Verdict = Vacuous
			return r
		}
		r.Unknown = append(r.Unknown, Note{Line: f.Line, Reason: err.Error()})
		return r
	}
	p.den = den
	seenNote := map[Note]bool{}
	err = p.explore(func(w *world) {
		r.Paths++
		o := newOrder(p, w)
		o.notes = append(o.notes, w.unknown...)
		// Races before the unroll bound stand; what follows it is
		// unknown.
		o.notes = append(o.notes, w.bound...)
		// A path the explorer could not finish has no complete order.
		if len(w.unknown) == 0 && o.run() {
			if o.oneshotInfeasible() {
				return
			}
			for i := range o.ev {
				if k := o.ev[i].kind; o.alive[i] && (k == evAccess || k == evCopy || k == evBulkRead) {
					den.executed[p.ins[o.ev[i].pc]] = true
				}
			}
			races, pairs := o.races()
			oraces, opairs := o.objectRaces()
			races = append(races, oraces...)
			r.Pairs += pairs + opairs
			faults := o.faults
			for i := range o.alive {
				if !o.alive[i] {
					r.Dropped++
				}
			}
			if len(races) > 0 || len(faults) > 0 {
				feasible := p.feasible(w)
				if feasible == "unsat" {
					return
				}
				for _, x := range races {
					x.Feasible = feasible
					r.Races = append(r.Races, x)
				}
				for _, n := range faults {
					if !slices.Contains(r.Faults, n) {
						r.Faults = append(r.Faults, n)
					}
				}
			}
		}
		for _, n := range o.notes {
			if !seenNote[n] {
				seenNote[n] = true
				r.Unknown = append(r.Unknown, n)
			}
		}
	})
	if err != nil {
		r.Unknown = append(r.Unknown, Note{Line: f.Line, Reason: err.Error()})
	}
	switch {
	case len(r.Races) > 0 || len(r.Faults) > 0:
		r.Verdict = Racy
	case len(r.Unknown) > 0:
	case r.Pairs == 0:
		r.Verdict = Vacuous
	default:
		r.Verdict = Proved
	}
	return r
}

// feasible asks the solver whether the path's conditions can all hold.
func (p *prog) feasible(w *world) string {
	if p.opt.Solver == nil {
		return "unchecked"
	}
	b := equiv.NewBuilder()
	vars := map[string]*equiv.Term{}
	var expr func(key string) *equiv.Term
	side := func(ts []term, k int64) *equiv.Term {
		x := b.BV(uint64(k), 64)
		for _, t := range ts {
			v := vars[t.name]
			if v == nil {
				v = b.Var(t.name, equiv.BVSort(64))
				vars[t.name] = v
			}
			x = b.Add(x, b.Mul(b.BV(uint64(t.k), 64), v))
		}
		return x
	}
	expr = func(key string) *equiv.Term {
		if len(key) > 0 && key[0] == '!' {
			return b.Not(expr(key[1:]))
		}
		switch key {
		case "0":
			return b.Bool(false)
		case "1":
			return b.Bool(true)
		}
		c := p.conds[key]
		if c == nil {
			return nil
		}
		if c.bop != "" {
			x, y := expr(c.x), expr(c.y)
			if x == nil || y == nil {
				return nil
			}
			switch c.bop {
			case "and":
				return b.And(x, y)
			case "or":
				return b.Or(x, y)
			}
			return b.Not(b.Eq(x, y))
		}
		x := b.Extract(side(c.a, c.ka), c.bits-1, 0)
		y := b.Extract(side(c.b, c.kb), c.bits-1, 0)
		switch c.op {
		case "eq":
			return b.Eq(x, y)
		case "ne":
			return b.Not(b.Eq(x, y))
		}
		lt, le := b.Ult, b.Ule
		if c.signed {
			lt, le = b.Slt, b.Sle
		}
		switch c.op {
		case "lt", "lo":
			return lt(x, y)
		case "le", "ls":
			return le(x, y)
		case "gt", "hi":
			return lt(y, x)
		case "ge", "hs":
			return le(y, x)
		}
		return nil
	}
	var q equiv.Query
	for k, v := range w.assume {
		if strings.HasPrefix(k, "oneshot:") {
			// A one-shot wait's result is a fresh boolean.
			continue
		}
		x := expr(k)
		if x == nil {
			return "unchecked"
		}
		if !v {
			x = b.Not(x)
		}
		q.Assert = append(q.Assert, x)
	}
	res, err := p.opt.Solver.Solve(context.Background(), &q)
	if err != nil {
		return "unchecked"
	}
	return res.Status.String()
}
