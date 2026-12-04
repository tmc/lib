package ptxdischarge

import (
	"context"
	"fmt"
	"maps"
	"math"
	"math/bits"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudahazard/ptxhazard"
	"github.com/tmc/lib/nvidia/x/host/equiv"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A Verdict is the outcome for a site or a kernel.
type Verdict int

const (
	Unknown Verdict = iota
	Proved
	Counterexample
	// NoSites is a kernel verdict: the kernel has no index site. It is
	// not a proof of anything.
	NoSites
)

func (v Verdict) String() string {
	switch v {
	case Proved:
		return "PROVED"
	case Counterexample:
		return "COUNTEREXAMPLE"
	case NoSites:
		return "NO-SITES"
	}
	return "UNKNOWN"
}

// A SiteResult is the outcome for one index site.
type SiteResult struct {
	Site    ptxhazard.Site
	Verdict Verdict
	// Reason says why the verdict is Unknown.
	Reason string
	// Poly is the bound proved, or the bound the counterexample breaks.
	Poly ptxhazard.Poly
	// Model holds a counterexample's symbol values, and Value the
	// bound's value there.
	Model map[string]int64
	Value int64
	// Replay is the product's range that the range pass gives with the
	// contract pinned to Model.
	Replay ptxhazard.Interval
	// Method says how the verdict was reached: "poly", from the range
	// pass's bounds, or "slice", by encoding the site's slice when the
	// range pass left it Unranged.
	Method string
	// Queries counts solver calls, and Time is their total duration.
	Queries int
	Time    time.Duration
}

// A KernelResult is the outcome for one kernel entry.
type KernelResult struct {
	Function  string
	Contract  *ptxhazard.Contract
	Verdict   Verdict
	Exhausted bool // the range pass used up its work budget
	Sites     []SiteResult
	Time      time.Duration // solver time over all sites
}

// A Checker discharges index-site preconditions.
type Checker struct {
	// Solver decides queries.
	Solver equiv.Solver
	// Contract returns the contract for a kernel entry; nil, or a nil
	// result, means ptxhazard.DefaultContract.
	Contract func(entry string) *ptxhazard.Contract
}

// Check discharges the index sites of every kernel entry in src for which
// keep returns true; a nil keep keeps every entry.
func (c *Checker) Check(ctx context.Context, src []byte, keep func(entry string) bool) ([]KernelResult, error) {
	contract := func(entry string) *ptxhazard.Contract {
		var k *ptxhazard.Contract
		if c.Contract != nil {
			k = c.Contract(entry)
		}
		if k == nil {
			k = ptxhazard.DefaultContract()
		}
		return k
	}
	fs, err := ptxhazard.CheckRangesContract(src, contract)
	if err != nil {
		return nil, err
	}
	m, err := ptxast.Parse(src)
	if err != nil {
		return nil, err
	}
	funcs := map[string]*ptxast.Func{}
	for _, f := range m.Funcs() {
		funcs[f.Name] = f
	}
	var out []KernelResult
	for _, f := range fs {
		if keep != nil && !keep(f.Function) {
			continue
		}
		kr := KernelResult{Function: f.Function, Contract: contract(f.Function), Exhausted: f.Exhausted}
		var sh *shared
		for _, s := range f.Sites {
			r, err := c.site(ctx, src, kr.Contract, s)
			if err != nil {
				return nil, fmt.Errorf("%s:%d: %w", f.Function, s.Line, err)
			}
			if s.Verdict == ptxhazard.Unranged && !f.Exhausted {
				// The range pass lost the value; encode the slice.
				if sh == nil {
					sh = newShared(ctx, newProg(funcs[f.Function]), kr.Contract, c.Solver)
				}
				sl := sh.slicer()
				q0, t0 := sh.q, sh.time
				r.Method = "slice"
				r.Verdict, r.Reason = sl.sliceSite(s)
				if r.Verdict == Unknown {
					r.Reason = "unranged: " + s.Reason + "; " + r.Reason
				}
				r.Queries += sh.q - q0
				r.Time += sh.time - t0
				if sh.err != nil {
					return nil, fmt.Errorf("%s:%d: %w", f.Function, s.Line, sh.err)
				}
			}
			kr.Sites = append(kr.Sites, r)
			kr.Time += r.Time
		}
		kr.Verdict = rollup(kr)
		out = append(out, kr)
	}
	return out, nil
}

// rollup returns a kernel's verdict from its sites'.
func rollup(kr KernelResult) Verdict {
	v := Proved
	for _, s := range kr.Sites {
		switch s.Verdict {
		case Counterexample:
			return Counterexample
		case Unknown:
			v = Unknown
		}
	}
	switch {
	case kr.Exhausted:
		return Unknown
	case len(kr.Sites) == 0:
		return NoSites
	}
	return v
}

// site discharges one site under contract k.
func (c *Checker) site(ctx context.Context, src []byte, k *ptxhazard.Contract, s ptxhazard.Site) (SiteResult, error) {
	r := SiteResult{Site: s, Method: "poly"}
	if s.Verdict == ptxhazard.Unranged {
		r.Reason = "unranged: " + s.Reason
		return r, nil
	}
	if len(s.Uppers) == 0 {
		r.Reason = "no bound in contract symbols"
		return r, nil
	}
	for sym, iv := range s.Vars {
		if iv.Lo < 0 {
			r.Reason = fmt.Sprintf("symbol %s can be negative", sym)
			return r, nil
		}
	}
	type cex struct {
		u ptxhazard.Poly
		m map[string]int64
	}
	var cexs []cex
	// The range's top, a constant, bounds the product too.
	uppers := append(slices.Clip(s.Uppers), ptxhazard.Poly{{Coef: s.Range.Hi}})
	for _, u := range uppers {
		q, vars := encode(u, s.Vars, k.Products, s.Bound, 0)
		res, err := c.solve(ctx, &r, q)
		if err != nil {
			return r, err
		}
		switch res.Status {
		case equiv.Unsat:
			// The contract must allow some input, or every bound
			// holds vacuously.
			res, err := c.solve(ctx, &r, contractQuery(s.Vars, k.Products))
			if err != nil {
				return r, err
			}
			if res.Status != equiv.Sat {
				r.Reason = "contract " + res.Status.String()
				return r, nil
			}
			lo := int64(0)
			if s.Bound == math.MaxInt32 {
				lo = math.MinInt32
			}
			if s.Range.Lo < lo {
				r.Reason = fmt.Sprintf("lower bound %d unproved: range %v", lo, s.Range)
				return r, nil
			}
			r.Verdict, r.Poly = Proved, u
			return r, nil
		case equiv.Sat:
			cexs = append(cexs, cex{u, model(vars, res.Values)})
		}
	}
	if len(cexs) == 0 {
		r.Reason = "solver unknown"
		return r, nil
	}
	// Every bound is broken somewhere. A counterexample stands only if
	// its bound depends on the contract, and the range pass, rerun at
	// its values, also exceeds the limit with a range it did not
	// saturate.
	r.Reason = "every bound broken; none has a contract symbol"
	for _, x := range cexs {
		if !symbolic(x.u) {
			continue
		}
		rr, err := replay(src, k, s, x.m)
		if err != nil {
			return r, err
		}
		if rr.Verdict != ptxhazard.Unranged && rr.Range.Hi >= vrCap {
			// The model drove the range pass to saturation. Ask
			// for one whose bound is past the limit but small.
			q, vars := encode(x.u, s.Vars, k.Products, s.Bound, smallCex)
			res, err := c.solve(ctx, &r, q)
			if err != nil {
				return r, err
			}
			if res.Status == equiv.Sat {
				x.m = model(vars, res.Values)
				if rr, err = replay(src, k, s, x.m); err != nil {
					return r, err
				}
			}
		}
		r.Poly, r.Model, r.Value, r.Replay = x.u, x.m, eval(x.u, x.m), rr.Range
		switch {
		case rr.Verdict == ptxhazard.Unranged:
			r.Reason = "replay unranged: " + rr.Reason
		case rr.Range.Hi > s.Bound && rr.Range.Hi < vrCap:
			r.Verdict, r.Reason = Counterexample, ""
			return r, nil
		default:
			r.Reason = fmt.Sprintf("spurious: bound %d at the model, replay range %v", r.Value, rr.Range)
		}
	}
	return r, nil
}

// vrCap is the range pass's saturation value.
const vrCap = 1 << 61

// smallCex caps a counterexample's bound when the first model saturates
// the range pass on replay.
const smallCex = 1 << 48

// symbolic reports whether u has a non-constant monomial.
func symbolic(u ptxhazard.Poly) bool {
	for _, m := range u {
		if len(m.Syms) > 0 {
			return true
		}
	}
	return false
}

func (c *Checker) solve(ctx context.Context, r *SiteResult, q *equiv.Query) (*equiv.Result, error) {
	start := time.Now()
	res, err := c.Solver.Solve(ctx, q)
	r.Time += time.Since(start)
	r.Queries++
	return res, err
}

// symWidth is the width of the solver variable for a contract symbol.
// Contract intervals fit in an int64.
const symWidth = 64

// width returns a bit-vector width in which every term of u, of the
// products and of the limit fits without wrapping.
func width(u ptxhazard.Poly, vars map[string]ptxhazard.Interval, products []ptxhazard.Product, limit int64) int {
	symBits := func(s string) int { return bits.Len64(uint64(vars[s].Hi)) }
	w := bits.Len64(uint64(limit))
	sum := 0
	for _, m := range u {
		n := bits.Len64(uint64(abs(m.Coef)))
		for _, s := range m.Syms {
			n += symBits(s)
		}
		sum = max(sum, n)
	}
	w = max(w, sum+bits.Len(uint(len(u))))
	for _, p := range products {
		n := 0
		for _, s := range p.Terms {
			n += symBits(s)
		}
		w = max(w, n, bits.Len64(uint64(p.Max)))
	}
	return max(w+2, symWidth+2)
}

// encode returns the query "the contract holds and u > limit", with
// u <= most too if most is not 0, and the symbols whose values the query
// asks for, in order.
func encode(u ptxhazard.Poly, vars map[string]ptxhazard.Interval, products []ptxhazard.Product, limit, most int64) (*equiv.Query, []string) {
	ps := usable(products, vars)
	w := width(u, vars, ps, limit)
	b := equiv.NewBuilder()
	q, names, terms := assumptions(b, vars, ps, w)
	var pos, neg *equiv.Term
	pos, neg = b.BV(0, w), b.BV(0, w)
	for _, m := range u {
		t := b.BV(uint64(abs(m.Coef)), w)
		for _, s := range m.Syms {
			t = b.Mul(t, terms[s])
		}
		if m.Coef > 0 {
			pos = b.Add(pos, t)
		} else {
			neg = b.Add(neg, t)
		}
	}
	q.Assert = append(q.Assert, b.Ult(b.Add(b.BV(uint64(limit), w), neg), pos))
	if most != 0 {
		q.Assert = append(q.Assert, b.Ule(pos, b.Add(b.BV(uint64(most), w), neg)))
	}
	return q, names
}

// contractQuery returns the query "the contract holds" over vars.
func contractQuery(vars map[string]ptxhazard.Interval, products []ptxhazard.Product) *equiv.Query {
	ps := usable(products, vars)
	q, _, _ := assumptions(equiv.NewBuilder(), vars, ps, width(nil, vars, ps, 0))
	return q
}

// assumptions declares a variable per symbol, bounds it by its
// interval, and asserts the product bounds, in w-bit arithmetic. It
// returns the query, the symbols in order, and each symbol's w-bit term.
func assumptions(b *equiv.Builder, vars map[string]ptxhazard.Interval, products []ptxhazard.Product, w int) (*equiv.Query, []string, map[string]*equiv.Term) {
	q := &equiv.Query{}
	names := slices.Sorted(maps.Keys(vars))
	terms := make(map[string]*equiv.Term)
	for _, s := range names {
		iv := vars[s]
		v := b.Var(s, equiv.BVSort(symWidth))
		q.Values = append(q.Values, v)
		q.Assert = append(q.Assert,
			b.Ule(b.BV(uint64(iv.Lo), symWidth), v),
			b.Ule(v, b.BV(uint64(iv.Hi), symWidth)))
		terms[s] = b.ZeroExt(v, w)
	}
	for _, p := range products {
		t := b.BV(1, w)
		for _, s := range p.Terms {
			t = b.Mul(t, terms[s])
		}
		q.Assert = append(q.Assert, b.Ule(t, b.BV(uint64(p.Max), w)))
	}
	return q, names, terms
}

// usable returns the product bounds all of whose symbols are in vars.
// Dropping the others weakens the assumptions, which keeps Proved sound.
func usable(products []ptxhazard.Product, vars map[string]ptxhazard.Interval) []ptxhazard.Product {
	var out []ptxhazard.Product
	for _, p := range products {
		ok := len(p.Terms) > 0 && p.Max >= 0
		for _, s := range p.Terms {
			if _, in := vars[s]; !in {
				ok = false
			}
		}
		if ok {
			out = append(out, p)
		}
	}
	return out
}

func model(names []string, vals []uint64) map[string]int64 {
	m := make(map[string]int64)
	for i, s := range names {
		m[s] = int64(vals[i])
	}
	return m
}

// eval returns u at m, saturating at math.MaxInt64.
func eval(u ptxhazard.Poly, m map[string]int64) int64 {
	var sum int64
	for _, t := range u {
		v := t.Coef
		for _, s := range t.Syms {
			hi, lo := bits.Mul64(uint64(abs(v)), uint64(m[s]))
			if hi != 0 || lo > math.MaxInt64 {
				return math.MaxInt64
			}
			if v < 0 {
				v = -int64(lo)
			} else {
				v = int64(lo)
			}
		}
		if v > 0 && sum > math.MaxInt64-v {
			return math.MaxInt64
		}
		sum += v
	}
	return sum
}

func abs(x int64) int64 {
	if x < 0 {
		return -x
	}
	return x
}

// Pin returns k with each symbol of m fixed to its value.
func Pin(k *ptxhazard.Contract, m map[string]int64) *ptxhazard.Contract {
	out := *k
	out.Params = maps.Clone(k.Params)
	if out.Params == nil {
		out.Params = make(map[string]ptxhazard.Interval)
	}
	for s, v := range m {
		iv := ptxhazard.Interval{Lo: v, Hi: v}
		switch {
		case strings.HasPrefix(s, "nctaid."):
			out.Grid[dim(s)] = iv
		case strings.HasPrefix(s, "ntid."):
			out.Block[dim(s)] = iv
		default:
			out.Params[s] = iv
		}
	}
	return &out
}

func dim(s string) int {
	return strings.IndexByte("xyz", s[len(s)-1])
}

// replay runs the range pass on s's entry with k pinned to m and returns
// s's site.
func replay(src []byte, k *ptxhazard.Contract, s ptxhazard.Site, m map[string]int64) (ptxhazard.Site, error) {
	f, err := ptxhazard.CheckRangesEntry(src, s.Function, Pin(k, m))
	if err != nil {
		return ptxhazard.Site{}, err
	}
	for _, rs := range f.Sites {
		if rs.Line == s.Line {
			return rs, nil
		}
	}
	return ptxhazard.Site{Verdict: ptxhazard.Unranged, Reason: "site not reached"}, nil
}
