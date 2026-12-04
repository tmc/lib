package equiv

import (
	"context"
	"fmt"
)

// CheckWrites tries to prove that launching k as l writes every element
// of the contract's Out buffer exactly once, for every input the
// contract allows. It proves that every store lies in the Out buffer,
// naturally aligned; that every element is written (coverage); and that
// no two distinct writes, by different threads, loop iterations, store
// instructions or vector lanes, store different values to one element.
//
// A separate finding, "each output element is written at most once",
// reports duplicate writes even when they agree; it does not change the
// report's verdict. Report.Ref names the kernel and Report.Cand is empty.
//
// Loads are checked like stores: every load must lie in an In buffer.
func CheckWrites(ctx context.Context, s Solver, c *Contract, k Kernel, l *Launch) (*Report, error) {
	if err := c.validate(); err != nil {
		return nil, fmt.Errorf("contract: %w", err)
	}
	if err := l.validate(c); err != nil {
		return nil, fmt.Errorf("launch: %w", err)
	}
	ck := &checker{ctx: ctx, s: s, c: c, b: NewBuilder()}
	ck.n = ck.b.Var("n", BVSort(32))
	ck.other = ck.b.Var("mem.other", MemSort)
	ck.buf = make(map[int]*Term)
	nout := 0
	for i, a := range c.Args {
		switch a.Role {
		case In:
			ck.buf[i] = ck.b.Var("mem."+a.Name, MemSort)
		case Out:
			ck.out = i
			nout++
		}
	}
	if nout != 1 {
		return nil, fmt.Errorf("contract has %d output buffers; only 1 is supported", nout)
	}
	sd := ck.newSide("ref", k, l)
	ck.sides = []*side{sd}
	jobs := []*job{ck.vacuity()}
	jobs = append(jobs, ck.bounds(sd)...)
	jobs = append(jobs, ck.coverage(sd))
	agree, once := ck.writeOnce(sd)
	jobs = append(jobs, agree, once)
	r := &Report{Ref: k.Name()}
	r.Findings = ck.runJobs(jobs)
	r.Verdict = Proved
	for i, f := range r.Findings {
		if jobs[i] == once {
			continue
		}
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

// A write is one lane of one store instruction of a thread.
type write struct {
	in   *instance
	a    Access
	site int // index of a in in.eff.Stores
	lane int
}

func (w write) addr(b *Builder) *Term {
	return b.Add(w.a.Addr, b.BV(uint64(w.lane*w.a.ElemBytes), 64))
}

func writes(in *instance) []write {
	var ws []write
	for i, a := range in.eff.Stores {
		for l := 0; l < a.Lanes; l++ {
			ws = append(ws, write{in, a, i, l})
		}
	}
	return ws
}

// writeOnce returns two jobs over a pair of symbolic writers of side sd:
// agree, which proves that two distinct writes to one element store the
// same bits, and once, which proves that no element has two distinct
// writes at all.
//
// Two writes are distinct if they come from different threads, from
// different iterations of the loop, or from different store lanes of
// one thread and iteration.
func (ck *checker) writeOnce(sd *side) (agree, once *job) {
	b := ck.b
	agree = &job{f: Finding{Kernel: sd.name, Name: "duplicate writes to an output element agree"}}
	once = &job{f: Finding{Kernel: sd.name, Name: "each output element is written at most once"}}
	x := ck.generic(sd, sd.name+".wa")
	y := ck.generic(sd, sd.name+".wb")
	if x.err != nil || y.err != nil {
		agree.f.Detail = joinErr(x.err, y.err)
		once.f.Detail = agree.f.Detail
		return agree, once
	}
	diffThread := b.Or(
		b.Not(b.Eq(x.th.CTAID, y.th.CTAID)),
		b.Not(b.Eq(x.th.TID, y.th.TID)))
	if x.eff.Loop {
		diffThread = b.Or(diffThread, b.Not(b.Eq(x.th.Iter, y.th.Iter)))
	}
	var dup, clash []*Term
	wx, wy := writes(x), writes(y)
	for _, p := range wx {
		for _, q := range wy {
			distinct := diffThread
			if p.site != q.site || p.lane != q.lane {
				distinct = b.Bool(true)
			}
			d := b.And(p.a.Guard, q.a.Guard, b.Eq(p.addr(b), q.addr(b)), distinct)
			dup = append(dup, d)
			pv, qv := p.a.Values[p.lane], q.a.Values[q.lane]
			if pv.sort != qv.sort {
				continue // inexact; checkWidths reported it
			}
			clash = append(clash, b.And(d, b.Not(b.Eq(pv, qv))))
		}
	}
	base := append(ck.premises(), x.launch, y.launch)
	eb := uint64(ck.c.Args[ck.out].ElemBytes)
	vals := []*Term{ck.n, sd.grid, x.th.CTAID, x.th.TID, x.th.Iter, y.th.CTAID, y.th.TID, y.th.Iter}
	labels := []string{"n", sd.name + ".nctaid", "a.ctaid", "a.tid", "a.iter", "b.ctaid", "b.tid", "b.iter"}
	elem := func(ws []write) *Term {
		// The element some write of ws hits, for the model's report.
		var e *Term = b.BV(0, 64)
		for i := len(ws) - 1; i >= 0; i-- {
			w := ws[i]
			off := b.UDiv(b.Sub(w.addr(b), sd.ptr[ck.out]), b.BV(eb, 64))
			e = b.Ite(w.a.Guard, off, e)
		}
		return e
	}
	vals = append(vals, elem(wx))
	labels = append(labels, "element")
	nl := len(vals)
	vals = append(vals, ck.worldTerms()...)
	// The loads of both writers, so a replay sees the inputs the model
	// chose.
	nw := len(vals)
	type lane struct {
		addr  *Term
		bytes int
	}
	var ls []lane
	for _, in := range []*instance{x, y} {
		for _, la := range in.eff.Loads {
			for l := 0; l < la.Lanes; l++ {
				addr := b.Add(la.Addr, b.BV(uint64(l*la.ElemBytes), 64))
				ls = append(ls, lane{addr, la.ElemBytes})
				vals = append(vals, la.Guard, addr, la.Values[l])
			}
		}
	}
	for len(labels) < len(vals) {
		labels = append(labels, "")
	}
	replay := func(strict bool) func(v []uint64) (string, error) {
		return func(v []uint64) (string, error) {
			w := ck.world(v[nl:nw])
			for k, l := range ls {
				if v[nw+3*k] == 1 {
					ck.setMem(w, 0, v[nw+3*k+1], l.bytes, v[nw+3*k+2])
				}
			}
			ts := [][2]uint32{{uint32(v[2]), uint32(v[3])}}
			if v[2] != v[5] || v[3] != v[6] {
				ts = append(ts, [2]uint32{uint32(v[5]), uint32(v[6])})
			}
			return ck.replayDuplicate(w, 0, ts, strict)
		}
	}
	u := unsure(x, y)
	agree.q = &Query{Assert: append(append([]*Term{}, base...), b.Or(clash...)), Values: vals}
	agree.labels, agree.sat, agree.unsat, agree.unsure, agree.replay = labels, Refuted, Proved, u, replay(false)
	once.q = &Query{Assert: append(append([]*Term{}, base...), b.Or(dup...)), Values: vals}
	once.labels, once.sat, once.unsat, once.unsure, once.replay = labels, Refuted, Proved, u, replay(true)
	return agree, once
}

func joinErr(errs ...error) string {
	for _, err := range errs {
		if err != nil {
			return err.Error()
		}
	}
	return ""
}

// replayDuplicate runs threads of side s concretely and reports an
// output element that two stores write, with different values unless
// strict, or "" if there is none.
func (ck *checker) replayDuplicate(w *world, s int, threads [][2]uint32, strict bool) (string, error) {
	sd := ck.sides[s]
	r, ok := sd.k.(Runner)
	if !ok {
		return "", fmt.Errorf("%s cannot run concretely", sd.k.Name())
	}
	eb := uint64(ck.c.Args[ck.out].ElemBytes)
	type store struct {
		th  [2]uint32
		val uint64
	}
	seen := make(map[uint64]store)
	for _, t := range threads {
		evs, err := r.Run(ck.concrete(w, s, t[0], t[1]), ck.loader(w, s), maxReplaySteps)
		if err != nil {
			return "", err
		}
		for _, e := range evs {
			if !e.Store {
				continue
			}
			lb := uint64(e.Bytes / e.Lanes)
			for l, v := range e.Value {
				i, off, ok := ck.locate(w, s, e.Addr+uint64(l)*lb, int(lb))
				if !ok || i != ck.out || lb != eb {
					continue
				}
				el := off / eb
				if prev, ok := seen[el]; ok && (strict || prev.val != v) {
					return fmt.Sprintf("replay: element %d written by thread %v with %#x and by thread %v with %#x", el, prev.th, prev.val, t, v), nil
				}
				seen[el] = store{t, v}
			}
		}
	}
	return "", nil
}
