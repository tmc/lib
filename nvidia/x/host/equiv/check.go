package equiv

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

// A Verdict is the outcome of a check.
type Verdict int

const (
	// VerdictUnknown means the check neither proved nor refuted the
	// claim: the solver gave up, the kernel left the supported class, or
	// a counterexample could not be confirmed.
	VerdictUnknown Verdict = iota
	// Proved means the solver found the negated claim unsatisfiable
	// under the stated semantics and contract.
	Proved
	// Refuted means the solver produced a counterexample.
	Refuted
)

func (v Verdict) String() string {
	switch v {
	case Proved:
		return "proved"
	case Refuted:
		return "refuted"
	}
	return "unknown"
}

// A Finding is the verdict on one proof obligation.
type Finding struct {
	Kernel  string // "ref", "cand" or "both"
	Name    string
	Verdict Verdict
	Detail  string // why unknown, or the counterexample
	Elapsed time.Duration
}

// A Report is the outcome of Check.
type Report struct {
	Ref, Cand string
	Verdict   Verdict
	Findings  []Finding
}

// Failed returns the findings that are not proved.
func (r *Report) Failed() []Finding {
	var out []Finding
	for _, f := range r.Findings {
		if f.Verdict != Proved {
			out = append(out, f)
		}
	}
	return out
}

// Check tries to prove that launching cand as candL computes the same
// final memory as launching ref as refL, for every input the contract
// allows. It proves, for each kernel: every load reads inside an In
// buffer and every store writes inside the Out buffer, naturally
// aligned; every element of the Out buffer is written; and every store
// of cand writes the value any store of ref writes to the same element.
//
// Check returns an error only for a malformed contract or launch, or a
// solver that cannot run; a kernel outside the supported class yields an
// Unknown verdict.
func Check(ctx context.Context, s Solver, c *Contract, ref Kernel, refL *Launch, cand Kernel, candL *Launch) (*Report, error) {
	if err := c.validate(); err != nil {
		return nil, fmt.Errorf("contract: %w", err)
	}
	if err := refL.validate(c); err != nil {
		return nil, fmt.Errorf("ref launch: %w", err)
	}
	if err := candL.validate(c); err != nil {
		return nil, fmt.Errorf("cand launch: %w", err)
	}
	ck := &checker{ctx: ctx, s: s, c: c, b: NewBuilder()}
	ck.n = ck.b.Var("n", BVSort(32))
	ck.other = ck.b.Var("mem.other", MemSort)
	ck.buf = make(map[int]*Term)
	for i, a := range c.Args {
		if a.Role == In {
			ck.buf[i] = ck.b.Var("mem."+a.Name, MemSort)
		}
	}
	nout := 0
	for i, a := range c.Args {
		if a.Role == Out {
			ck.out = i
			nout++
		}
	}
	if nout != 1 {
		return nil, fmt.Errorf("contract has %d output buffers; only 1 is supported", nout)
	}
	ck.sides = []*side{ck.newSide("ref", ref, refL), ck.newSide("cand", cand, candL)}
	r := &Report{Ref: ref.Name(), Cand: cand.Name()}
	r.Findings = ck.run()
	r.Verdict = Proved
	for _, f := range r.Findings {
		switch f.Verdict {
		case Refuted:
			r.Verdict = Refuted
		case VerdictUnknown:
			if r.Verdict == Proved {
				r.Verdict = VerdictUnknown
			}
		}
	}
	return r, nil
}

type checker struct {
	ctx   context.Context
	s     Solver
	c     *Contract
	b     *Builder
	n     *Term // 32-bit element count
	other *Term
	buf   map[int]*Term // In buffer contents, by arg index
	out   int           // Out arg index
	sides []*side
}

type side struct {
	name   string
	k      Kernel
	l      *Launch
	ptr    map[int]*Term // buffer base addresses, by arg index
	grid   *Term         // 32-bit block count
	params []*Term
	premis []*Term
}

func (ck *checker) newSide(name string, k Kernel, l *Launch) *side {
	b := ck.b
	sd := &side{name: name, k: k, l: l, ptr: make(map[int]*Term)}
	size := ck.size
	for i, a := range ck.c.Args {
		if a.Role == Count {
			continue
		}
		p := b.Var(name+".ptr."+a.Name, BVSort(64))
		sd.ptr[i] = p
		al := l.align()
		sd.premis = append(sd.premis,
			b.Eq(b.URem(p, b.BV(al, 64)), b.BV(l.Offset[i], 64)),
			b.Ule(p, b.Sub(b.BV(math.MaxUint64, 64), size(i))))
	}
	idx := make([]int, 0, len(sd.ptr))
	for i := range sd.ptr {
		idx = append(idx, i)
	}
	sort.Ints(idx)
	for x := 0; x < len(idx); x++ {
		for y := x + 1; y < len(idx); y++ {
			p, q := sd.ptr[idx[x]], sd.ptr[idx[y]]
			sd.premis = append(sd.premis, b.Or(
				b.Ule(b.Add(p, size(idx[x])), q),
				b.Ule(b.Add(q, size(idx[y])), p)))
		}
	}
	n64 := b.ZeroExt(ck.n, 64)
	switch {
	case l.ElemsPerBlock > 0:
		e := b.BV(uint64(l.ElemsPerBlock), 64)
		sd.grid = b.Extract(b.UDiv(b.Add(n64, b.BV(uint64(l.ElemsPerBlock-1), 64)), e), 31, 0)
	case l.Grid > 0:
		sd.grid = b.BV(l.Grid, 32)
	default:
		sd.grid = b.Var(name+".nctaid", BVSort(32))
		sd.premis = append(sd.premis,
			b.Ule(b.BV(1, 32), sd.grid),
			b.Ule(sd.grid, b.BV(l.GridMax, 32)))
	}
	for i, p := range l.Params {
		switch {
		case p < 0:
			sd.params = append(sd.params, b.Var(fmt.Sprintf("%s.param%d", name, i), BVSort(64)))
		case ck.c.Args[p].Role == Count:
			sd.params = append(sd.params, n64)
		default:
			sd.params = append(sd.params, sd.ptr[p])
		}
	}
	return sd
}

// size returns the byte size of buffer arg i as a 64-bit term.
func (ck *checker) size(i int) *Term {
	b := ck.b
	return b.Mul(b.ZeroExt(ck.n, 64), b.BV(uint64(ck.c.Args[i].ElemBytes), 64))
}

func (ck *checker) premises() []*Term {
	b := ck.b
	ps := []*Term{b.Ule(ck.n, b.BV(ck.c.NMax, 32))}
	if m := ck.c.NMultiple; m > 1 {
		ps = append(ps, b.Eq(b.URem(ck.n, b.BV(m, 32)), b.BV(0, 32)))
	}
	for _, sd := range ck.sides {
		ps = append(ps, sd.premis...)
	}
	return ps
}

// An instance is one thread of one side with its effect.
type instance struct {
	sd     *side
	th     *Thread
	eff    *Effect
	err    error
	launch *Term // the thread is part of the launch
}

func (ck *checker) instance(sd *side, prefix string, ctaid, tid, iter *Term) *instance {
	b := ck.b
	th := &Thread{
		Prefix: prefix,
		CTAID:  ctaid,
		NCTAID: sd.grid,
		TID:    tid,
		NTID:   b.BV(uint64(sd.l.Block), 32),
		Iter:   iter,
		Params: sd.params,
	}
	th.Load = func(addr *Term, n int) *Term { return ck.load(sd, addr, n) }
	in := &instance{sd: sd, th: th}
	in.eff, in.err = sd.k.Effect(b, th)
	if in.err == nil {
		ck.checkWidths(in.eff)
	}
	in.launch = b.And(b.Ult(tid, th.NTID), b.Ult(ctaid, sd.grid))
	return in
}

// checkWidths marks an effect inexact if an access's lane width is not
// the element size of a buffer of its role: element indexing, coverage
// and value comparison assume they agree.
func (ck *checker) checkWidths(eff *Effect) {
	ok := func(a Access, r Role) bool {
		for _, arg := range ck.c.Args {
			if arg.Role == r && arg.ElemBytes == a.ElemBytes {
				return true
			}
		}
		return false
	}
	for _, a := range eff.Loads {
		if !ok(a, In) {
			eff.Unsupported = append(eff.Unsupported, fmt.Sprintf("load %s: %d-byte lanes match no input element size", a.Site, a.ElemBytes))
		}
	}
	for _, a := range eff.Stores {
		if !ok(a, Out) {
			eff.Unsupported = append(eff.Unsupported, fmt.Sprintf("store %s: %d-byte lanes do not match the output element size", a.Site, a.ElemBytes))
		}
	}
}

func (ck *checker) generic(sd *side, prefix string) *instance {
	b := ck.b
	return ck.instance(sd, prefix,
		b.Var(prefix+".ctaid", BVSort(32)),
		b.Var(prefix+".tid", BVSort(32)),
		b.Var(prefix+".iter", BVSort(64)))
}

// load returns the n bytes at addr as seen by side sd: In buffers are
// shared between the sides by offset; other memory is shared by address.
func (ck *checker) load(sd *side, addr *Term, n int) *Term {
	b := ck.b
	read := func(mem, off *Term) *Term {
		var v *Term
		for j := n - 1; j >= 0; j-- {
			byt := b.Select(mem, b.Add(off, b.BV(uint64(j), 64)))
			if v == nil {
				v = byt
			} else {
				v = b.Concat(v, byt)
			}
		}
		return v
	}
	v := read(ck.other, addr)
	var idx []int
	for i := range ck.buf {
		idx = append(idx, i)
	}
	sort.Sort(sort.Reverse(sort.IntSlice(idx)))
	for _, i := range idx {
		p := sd.ptr[i]
		v = b.Ite(ck.inside(p, ck.size(i), addr, 1), read(ck.buf[i], b.Sub(addr, p)), v)
	}
	return v
}

// inside reports whether the n bytes at addr lie in [p, p+size).
func (ck *checker) inside(p, size, addr *Term, n int) *Term {
	b := ck.b
	end := b.Add(p, size)
	return b.And(b.Ule(p, addr), b.Ule(addr, end), b.Ule(b.Add(addr, b.BV(uint64(n), 64)), end), b.Ule(addr, b.Add(addr, b.BV(uint64(n), 64))))
}

func aligned(b *Builder, addr *Term, n int) *Term {
	if n&(n-1) != 0 {
		return b.Bool(false)
	}
	return b.Eq(b.BVAnd(addr, b.BV(uint64(n-1), 64)), b.BV(0, 64))
}

// A job is one solver query and how to read its answer.
type job struct {
	f       Finding
	q       *Query
	labels  []string
	sat     Verdict // verdict on Sat
	unsat   Verdict // verdict on Unsat
	confirm func(vals []uint64) (*Query, error)
	// replay re-runs a counterexample concretely and describes the
	// violation it shows, or returns "" if it shows none.
	replay   func(vals []uint64) (string, error)
	replayed bool
	// quantified, if set, decides the claim when confirm cannot: it
	// asks for a counterexample against every thread at once. Its
	// Values match q's.
	quantified *Query
	unsure     []string // reasons the effect is not exact
	side       string   // side whose loop obligation this is, if any
}

func (ck *checker) run() []Finding {
	var jobs []*job
	jobs = append(jobs, ck.vacuity())
	for _, sd := range ck.sides {
		jobs = append(jobs, ck.bounds(sd)...)
		jobs = append(jobs, ck.coverage(sd))
	}
	jobs = append(jobs, ck.values()...)
	return ck.runJobs(jobs)
}

// runJobs runs jobs concurrently and returns their findings in order.
func (ck *checker) runJobs(jobs []*job) []Finding {
	out := make([]Finding, len(jobs))
	var wg sync.WaitGroup
	sem := make(chan struct{}, runtime.GOMAXPROCS(0))
	for i, j := range jobs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			start := time.Now()
			out[i] = ck.do(j)
			out[i].Elapsed = time.Since(start)
		}()
	}
	wg.Wait()
	// A front-end obligation makes its side's effect exact, so every
	// other verdict that involves that side rests on it, except a
	// counterexample a concrete replay reproduced.
	for i, j := range jobs {
		if j.side == "" || out[i].Verdict == Proved {
			continue
		}
		for k := range out {
			if (out[k].Kernel == j.side || out[k].Kernel == "both") && out[k].Verdict != VerdictUnknown && jobs[k].side == "" && !jobs[k].replayed && k != 0 {
				out[k].Verdict = VerdictUnknown
				out[k].Detail = strings.TrimPrefix(out[k].Detail+"; rests on unproved "+j.f.Name, "; ")
			}
		}
	}
	return out
}

func (ck *checker) do(j *job) Finding {
	f := j.f
	if j.q == nil {
		return f
	}
	res, err := ck.s.Solve(ck.ctx, j.q)
	if err != nil {
		f.Verdict = VerdictUnknown
		f.Detail = err.Error()
		return f
	}
	switch res.Status {
	case Unsat:
		f.Verdict = j.unsat
	case Sat:
		f.Verdict = j.sat
		if j.sat == Refuted {
			// Prefer a small counterexample.
			small := &Query{Assert: append(append([]*Term{}, j.q.Assert...), ck.small()...), Values: j.q.Values}
			if sr, err := ck.s.Solve(ck.ctx, small); err == nil && sr.Status == Sat {
				res = sr
			}
		}
		f.Detail = formatModel(j.labels, res.Values, j.q.Values)
		if j.confirm != nil && f.Verdict == Refuted {
			cq, err := j.confirm(res.Values)
			if err != nil {
				f.Verdict = VerdictUnknown
				f.Detail += "; confirm: " + err.Error()
				break
			}
			cr, err := ck.s.Solve(ck.ctx, cq)
			if err != nil || cr.Status != Unsat {
				f.Verdict = VerdictUnknown
				f.Detail += "; not confirmed: some thread may write it"
			}
			if f.Verdict == VerdictUnknown && j.quantified != nil {
				// The guessed writer was wrong; ask with every thread.
				qr, err := ck.s.Solve(ck.ctx, j.quantified)
				switch {
				case err != nil:
					f.Detail += "; quantified: " + err.Error()
				case qr.Status == Unsat:
					f.Verdict = Proved
					f.Detail = "by the quantified query; the guessed writer was wrong"
				case qr.Status == Sat:
					f.Verdict = Refuted
					res = qr
					f.Detail = formatModel(j.labels, res.Values, j.q.Values) + "; by the quantified query"
				default:
					f.Detail += "; quantified: solver: " + firstLine(qr.Detail)
				}
			}
		}
		if j.replay != nil && f.Verdict == Refuted {
			msg, err := j.replay(res.Values)
			switch {
			case err != nil:
				f.Detail += "; replay: " + err.Error()
				if j.confirm == nil {
					f.Verdict = VerdictUnknown
				}
			case msg == "":
				f.Detail += "; concrete replay shows no violation"
				f.Verdict = VerdictUnknown
			default:
				f.Detail += "; " + msg
				j.replayed = true
			}
		}
	default:
		f.Verdict = VerdictUnknown
		f.Detail = "solver: " + firstLine(res.Detail)
	}
	if len(j.unsure) > 0 {
		f.Verdict = VerdictUnknown
		f.Detail = strings.TrimPrefix(f.Detail+"; not exact: "+strings.Join(j.unsure, "; "), "; ")
	}
	return f
}

// small bounds n and any-size grids, to find small counterexamples.
func (ck *checker) small() []*Term {
	b := ck.b
	as := []*Term{b.Ule(ck.n, b.BV(4096, 32))}
	for _, sd := range ck.sides {
		if sd.l.ElemsPerBlock <= 0 && sd.l.Grid == 0 {
			as = append(as, b.Ule(sd.grid, b.BV(4, 32)))
		}
	}
	return as
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i]
	}
	return s
}

func formatModel(labels []string, vals []uint64, terms []*Term) string {
	var parts []string
	for i, l := range labels {
		if l == "" || i >= len(vals) {
			continue
		}
		parts = append(parts, l+"="+formatValue(l, vals[i], terms[i].sort))
	}
	return strings.Join(parts, " ")
}

func formatValue(label string, v uint64, s Sort) string {
	switch {
	case s.Kind == KindBool:
		return fmt.Sprint(v == 1)
	case s.Kind == KindBV && s.Width == 32 && (strings.Contains(label, "value") || strings.Contains(label, "load")):
		return fmt.Sprintf("%#08x(%g)", v, math.Float32frombits(uint32(v)))
	case s.Kind == KindBV && s.Width == 64:
		return fmt.Sprint(int64(v))
	}
	return fmt.Sprint(v)
}

func unsure(effs ...*instance) []string {
	var out []string
	seen := make(map[string]bool)
	for _, in := range effs {
		var msgs []string
		if in.err != nil {
			msgs = []string{in.err.Error()}
		} else {
			msgs = in.eff.Unsupported
		}
		for _, m := range msgs {
			m = in.sd.name + ": " + m
			if !seen[m] {
				seen[m] = true
				out = append(out, m)
			}
		}
	}
	return out
}

// vacuity checks that the contract and both launches admit some thread
// on each side: an unsatisfiable premise would prove everything.
func (ck *checker) vacuity() *job {
	f := Finding{Kernel: "both", Name: "premises satisfiable (contract admits a launch of both kernels)"}
	a := ck.premises()
	var vals []*Term
	var labels []string
	vals = append(vals, ck.n)
	labels = append(labels, "n")
	for _, sd := range ck.sides {
		in := ck.generic(sd, sd.name+".v")
		a = append(a, in.launch)
		vals = append(vals, sd.grid)
		labels = append(labels, sd.name+".nctaid")
	}
	return &job{f: f, q: &Query{Assert: a, Values: vals}, labels: labels, sat: Proved, unsat: Refuted}
}

func (ck *checker) bounds(sd *side) []*job {
	b := ck.b
	in := ck.generic(sd, sd.name+".b")
	if in.err != nil {
		return []*job{{f: Finding{Kernel: sd.name, Name: "translate", Detail: in.err.Error()}}}
	}
	var jobs []*job
	base := append(ck.premises(), in.launch)
	labels, vals := ck.threadValues(sd, in)
	check := func(name string, claim *Term, extra ...*Term) {
		q := &Query{Assert: append(append(append([]*Term{}, base...), extra...), b.Not(claim))}
		lv, vv := append([]string{}, labels...), append([]*Term{}, vals...)
		nl := len(vv)
		q.Values = append(vv, ck.worldTerms()...)
		s := sideIndex(sd.name)
		jobs = append(jobs, &job{
			f:      Finding{Kernel: sd.name, Name: name},
			q:      q,
			labels: lv,
			sat:    Refuted,
			unsat:  Proved,
			unsure: unsure(in),
			replay: func(v []uint64) (string, error) {
				return ck.replayAccess(ck.world(v[nl:]), s, uint32(v[2]), uint32(v[3]))
			},
		})
	}
	where := func(a Access, r Role) {
		for i, arg := range ck.c.Args {
			if arg.Role == r {
				labels = append(labels, "addr-"+arg.Name)
				vals = append(vals, b.Sub(a.Addr, sd.ptr[i]))
			}
		}
	}
	for _, a := range in.eff.Loads {
		l, v := labels, vals
		where(a, In)
		check("load "+a.Site+" in an input buffer, aligned", ck.accessOK(sd, a, In), a.Guard)
		labels, vals = l, v
	}
	for _, a := range in.eff.Stores {
		l, v := labels, vals
		where(a, Out)
		check("store "+a.Site+" in the output buffer, aligned", ck.accessOK(sd, a, Out), a.Guard)
		labels, vals = l, v
	}
	for _, o := range in.eff.Obligations {
		check(o.Name, o.Formula)
		jobs[len(jobs)-1].side = sd.name
	}
	if len(in.eff.Stores) == 0 {
		jobs = append(jobs, &job{f: Finding{Kernel: sd.name, Name: "stores", Verdict: VerdictUnknown, Detail: "kernel has no stores"}})
	}
	return jobs
}

// accessOK says that access a, if it happens, lies inside a buffer of
// role r, aligned to its full width.
func (ck *checker) accessOK(sd *side, a Access, r Role) *Term {
	b := ck.b
	n := a.ElemBytes * a.Lanes
	var ok []*Term
	for i, arg := range ck.c.Args {
		if arg.Role != r {
			continue
		}
		p := sd.ptr[i]
		ok = append(ok, b.And(ck.inside(p, ck.size(i), a.Addr, n),
			b.Eq(b.URem(b.Sub(a.Addr, p), b.BV(uint64(arg.ElemBytes), 64)), b.BV(0, 64))))
	}
	return b.Implies(a.Guard, b.And(b.Or(ok...), aligned(b, a.Addr, n)))
}

func (ck *checker) threadValues(sd *side, in *instance) ([]string, []*Term) {
	labels := []string{"n", sd.name + ".nctaid", "ctaid", "tid"}
	vals := []*Term{ck.n, sd.grid, in.th.CTAID, in.th.TID}
	if in.eff != nil && in.eff.Loop {
		labels = append(labels, "iter")
		vals = append(vals, in.th.Iter)
	}
	return labels, vals
}

// elems returns the number of output elements one block of sd writes per
// loop iteration (or in total, without a loop).
func elems(sd *side, eff *Effect) uint64 {
	lanes := 0
	for _, a := range eff.Stores {
		lanes += a.Lanes
	}
	return uint64(lanes) * uint64(sd.l.Block)
}

// coverage proves that every element of the output buffer is written,
// by naming the thread that writes element i: block (i/E) mod grid,
// loop iteration i/(E·grid), where E is the elements one block writes
// per iteration, and some thread of that block (tried exhaustively).
// A launch of T-element tiles also tries block i/T, iteration
// (i mod T)/E. If no guess fits, a query quantified over all threads
// decides.
func (ck *checker) coverage(sd *side) *job {
	b := ck.b
	f := Finding{Kernel: sd.name, Name: "every output element is written"}
	probe := ck.generic(sd, sd.name+".cp")
	if probe.err != nil {
		f.Detail = probe.err.Error()
		return &job{f: f}
	}
	e := elems(sd, probe.eff)
	if e == 0 {
		f.Detail = "kernel has no stores"
		return &job{f: f}
	}
	i := b.Var(sd.name+".cov.i", BVSort(64))
	n64 := b.ZeroExt(ck.n, 64)
	g64 := b.ZeroExt(sd.grid, 64)
	blk := b.UDiv(i, b.BV(e, 64))
	type guess struct {
		name        string
		ctaid, iter *Term
	}
	guesses := []guess{{"c", b.Extract(b.URem(blk, g64), 31, 0), b.UDiv(blk, g64)}}
	if t := uint64(sd.l.ElemsPerBlock); t > 0 && t != e && probe.eff.Loop {
		// A block owns a tile of t elements and walks it in steps of e:
		// block i/t, iteration (i mod t)/e.
		guesses = append(guesses, guess{"t", b.Extract(b.UDiv(i, b.BV(t, 64)), 31, 0), b.UDiv(b.URem(i, b.BV(t, 64)), b.BV(e, 64))})
	}
	eb := uint64(ck.c.Args[ck.out].ElemBytes)
	target := b.Add(sd.ptr[ck.out], b.Mul(i, b.BV(eb, 64)))
	var wit []*Term
	var ins []*instance
	for _, g := range guesses {
		for t := 0; t < sd.l.Block; t++ {
			in := ck.instance(sd, fmt.Sprintf("%s.%s%d", sd.name, g.name, t), g.ctaid, b.BV(uint64(t), 32), g.iter)
			if in.err != nil {
				f.Detail = in.err.Error()
				return &job{f: f}
			}
			ins = append(ins, in)
			for _, a := range in.eff.Stores {
				for l := 0; l < a.Lanes; l++ {
					addr := b.Add(a.Addr, b.BV(uint64(l*a.ElemBytes), 64))
					wit = append(wit, b.And(in.launch, a.Guard, b.Eq(addr, target)))
				}
			}
		}
	}
	a := append(ck.premises(), b.Ult(i, n64), b.Not(b.Or(wit...)))
	q := &Query{Assert: a, Values: append([]*Term{ck.n, sd.grid, i}, ck.worldTerms()...)}
	replay := func(v []uint64) (string, error) {
		w := ck.world(v[3:])
		s := sideIndex(sd.name)
		ts, ok := ck.allThreads(w, s)
		if !ok {
			return "", fmt.Errorf("launch too large to replay")
		}
		got, err := ck.storesTo(w, s, ts)
		if err != nil {
			return "", err
		}
		if _, ok := got[v[2]]; ok {
			return "", nil
		}
		return fmt.Sprintf("replay: no thread of the %d-thread launch writes element %d", len(ts), v[2]), nil
	}
	confirm := func(vals []uint64) (*Query, error) {
		// Is element i written by any thread at all, for this n and grid?
		in := ck.generic(sd, sd.name+".cc")
		if in.err != nil {
			return nil, in.err
		}
		ii := b.BV(vals[2], 64)
		tg := b.Add(sd.ptr[ck.out], b.Mul(ii, b.BV(eb, 64)))
		var any []*Term
		for _, a := range in.eff.Stores {
			for l := 0; l < a.Lanes; l++ {
				addr := b.Add(a.Addr, b.BV(uint64(l*a.ElemBytes), 64))
				any = append(any, b.And(a.Guard, b.Eq(addr, tg)))
			}
		}
		as := append(ck.premises(), b.Eq(ck.n, b.BV(vals[0], 32)), b.Eq(sd.grid, b.BV(vals[1], 32)), in.launch, b.Or(any...))
		return &Query{Assert: as}, nil
	}
	var fq *Query
	if g := ck.generic(sd, sd.name+".cq"); g.err == nil {
		var w []*Term
		for _, a := range g.eff.Stores {
			for l := 0; l < a.Lanes; l++ {
				addr := b.Add(a.Addr, b.BV(uint64(l*a.ElemBytes), 64))
				w = append(w, b.And(g.launch, a.Guard, b.Eq(addr, target)))
			}
		}
		fq = &Query{
			Assert: append(ck.premises(), b.Ult(i, n64)),
			Values: q.Values,
			Forall: &Forall{Vars: []*Term{g.th.CTAID, g.th.TID, g.th.Iter}, Body: b.Not(b.Or(w...))},
		}
	}
	return &job{
		f:          f,
		q:          q,
		quantified: fq,
		labels:     []string{"n", sd.name + ".nctaid", "unwritten element"},
		sat:        Refuted,
		unsat:      Proved,
		confirm:    confirm,
		replay:     replay,
		unsure:     unsure(append(ins, probe)...),
	}
}

// values proves that each store of cand writes what ref writes to the
// same output element.
func (ck *checker) values() []*job {
	b := ck.b
	ref, cand := ck.sides[0], ck.sides[1]
	ri := ck.generic(ref, "ref.x")
	ci := ck.generic(cand, "cand.x")
	if ri.err != nil || ci.err != nil {
		return []*job{{f: Finding{Kernel: "both", Name: "values", Detail: strings.Join(unsure(ri, ci), "; ")}}}
	}
	out := ck.out
	off := func(sd *side, a Access, l int) *Term {
		return b.Sub(b.Add(a.Addr, b.BV(uint64(l*a.ElemBytes), 64)), sd.ptr[out])
	}
	var jobs []*job
	for _, ca := range ci.eff.Stores {
		for l := 0; l < ca.Lanes; l++ {
			co := off(cand, ca, l)
			var diff []*Term
			for _, ra := range ri.eff.Stores {
				for rl := 0; rl < ra.Lanes; rl++ {
					if ra.Values[rl].sort != ca.Values[l].sort {
						continue // inexact; checkWidths reported it
					}
					diff = append(diff, b.And(ra.Guard, b.Eq(off(ref, ra, rl), co), b.Not(b.Eq(ra.Values[rl], ca.Values[l]))))
				}
			}
			a := append(ck.premises(), ri.launch, ci.launch, ca.Guard, b.Or(diff...))
			name := "store " + ca.Site
			if ca.Lanes > 1 {
				name += fmt.Sprintf(" lane %d", l)
			}
			vals := []*Term{ck.n, b.UDiv(co, b.BV(uint64(ck.c.Args[out].ElemBytes), 64)), ca.Values[l]}
			labels := []string{"n", "element", "cand value"}
			for _, ra := range ri.eff.Stores {
				for rl := 0; rl < ra.Lanes; rl++ {
					vals = append(vals, b.Ite(b.And(ra.Guard, b.Eq(off(ref, ra, rl), co)), ra.Values[rl], b.BV(0, ra.Values[rl].sort.Width)))
					labels = append(labels, "ref value")
				}
			}
			nl := len(vals)
			vals = append(vals, ck.worldTerms()...)
			vals = append(vals, ci.th.CTAID, ci.th.TID, ri.th.CTAID, ri.th.TID)
			for len(labels) < len(vals) {
				labels = append(labels, "")
			}
			type lane struct {
				s     int
				guard *Term
				addr  *Term
				bytes int
			}
			var ls []lane
			for s, in := range []*instance{ri, ci} {
				for _, la := range in.eff.Loads {
					for ll := 0; ll < la.Lanes; ll++ {
						ls = append(ls, lane{s, la.Guard, b.Add(la.Addr, b.BV(uint64(ll*la.ElemBytes), 64)), la.ElemBytes})
						vals = append(vals, la.Guard, ls[len(ls)-1].addr, la.Values[ll])
						site, _, _ := strings.Cut(la.Site, " (")
						labels = append(labels, "", "", fmt.Sprintf("%s load %s[%d] value", in.sd.name, site, ll))
					}
				}
			}
			replay := func(v []uint64) (string, error) {
				w := ck.world(v[nl:])
				k := nl + len(ck.worldTerms())
				th := v[k : k+4]
				k += 4
				for _, l := range ls {
					if v[k] == 1 {
						ck.setMem(w, l.s, v[k+1], l.bytes, v[k+2])
					}
					k += 3
				}
				e := v[1]
				cv, err := ck.storesTo(w, 1, [][2]uint32{{uint32(th[0]), uint32(th[1])}})
				if err != nil {
					return "", err
				}
				rv, err := ck.storesTo(w, 0, [][2]uint32{{uint32(th[2]), uint32(th[3])}})
				if err != nil {
					return "", err
				}
				c, okc := cv[e]
				r, okr := rv[e]
				if !okc || !okr || c == r {
					return "", nil
				}
				return fmt.Sprintf("replay: element %d: cand writes %#x, ref writes %#x", e, c, r), nil
			}
			jobs = append(jobs, &job{
				f:      Finding{Kernel: "both", Name: name + " agrees with ref"},
				q:      &Query{Assert: a, Values: vals},
				labels: labels,
				sat:    Refuted,
				unsat:  Proved,
				replay: replay,
				unsure: unsure(ri, ci),
			})
		}
	}
	return jobs
}
