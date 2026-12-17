package ptxdrf

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
)

// A rec is one thread's or agent's access to shared memory.
type rec struct {
	ev      int
	thr     int // thread, or agent id at or above the thread count
	key     string
	lo, hi  int64 // hi is math.MaxInt64 for an unknown extent
	write   bool
	atomic  bool
	async   bool
	maybe   bool
	unknown bool // address not evaluated
}

// races checks every conflicting pair of accesses in the world.
func (o *order) races() (races []Race, pairs int) {
	p := o.p
	var recs []rec
	for i := range o.ev {
		e := &o.ev[i]
		if !o.alive[i] || e.pre {
			continue
		}
		switch e.kind {
		case evAccess:
			for _, t := range e.members {
				recs = append(recs, o.rec(i, t, t, e.write, e.atomic, false))
			}
		case evCopy, evBulkRead:
			for pi, t := range e.members {
				recs = append(recs, o.rec(i, o.agent[i][pi], t, e.kind == evCopy, false, true))
			}
		}
	}
	fences := o.fences()
	seen := map[string]bool{}
	var unknownPairs = map[string]bool{}
	check := func(a, b *rec, sure bool) {
		if !a.write && !b.write || a.atomic && b.atomic || a.thr == b.thr {
			return
		}
		pairs++
		if d := o.p.den; d != nil {
			d.paired[o.p.ins[o.ev[a.ev].pc]] = true
			d.paired[o.p.ins[o.ev[b.ev].pc]] = true
		}
		ab := o.before(a.ev, a.thr, b.ev, o.clockAt(b))
		ba := o.before(b.ev, b.thr, a.ev, o.clockAt(a))
		missing := ""
		switch {
		case ab:
			missing = o.fenceMissing(a, b, fences)
		case ba:
			missing = o.fenceMissing(b, a, fences)
			a, b = b, a
		default:
			first, second := a, b
			if o.ev[b.ev].iter < o.ev[a.ev].iter || o.ev[b.ev].iter == o.ev[a.ev].iter && o.ev[b.ev].line < o.ev[a.ev].line {
				first, second = b, a
			}
			a, b = first, second
			missing = fmt.Sprintf("no happens-before path from line %d (%s) to line %d (%s), nor back",
				o.ev[a.ev].line, o.who(a), o.ev[b.ev].line, o.who(b))
		}
		if missing == "" {
			return
		}
		if !sure || a.maybe || b.maybe || p.memSync {
			k := fmt.Sprint(o.ev[a.ev].line, o.ev[b.ev].line)
			if !unknownPairs[k] {
				unknownPairs[k] = true
				reason := "may overlap"
				if o.tensorCopy(a) || o.tensorCopy(b) {
					reason = "may overlap: a tensor copy's extent is its box in the tensor map, which the PTX does not hold"
				}
				if p.memSync {
					reason = "the kernel synchronizes through memory, which is not modeled"
				}
				o.note(o.ev[a.ev].line, "%s; %s: %s", missing, reason, o.addrText(a, b))
			}
			return
		}
		k := fmt.Sprint(o.ev[a.ev].line, o.ev[b.ev].line, missing[:10])
		if seen[k] {
			return
		}
		seen[k] = true
		races = append(races, Race{
			First:   o.access(a),
			Second:  o.access(b),
			Address: o.addrText(a, b),
			Missing: missing,
			Path:    o.w.order,
		})
	}
	// Bucket by symbolic address part.
	buckets := map[string][]int{}
	var unknown []int
	for i := range recs {
		if recs[i].unknown {
			unknown = append(unknown, i)
			continue
		}
		buckets[recs[i].key] = append(buckets[recs[i].key], i)
	}
	var keys []string
	for k := range buckets {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		b := buckets[k]
		sort.Slice(b, func(i, j int) bool { return recs[b[i]].lo < recs[b[j]].lo })
		for i, x := range b {
			for _, y := range b[i+1:] {
				if recs[y].lo >= recs[x].hi {
					break
				}
				// An access of unknown extent surely covers its
				// first byte, the lowest of the pair.
				sure := recs[x].hi != math.MaxInt64 && recs[y].hi != math.MaxInt64 ||
					recs[x].lo == recs[y].lo
				check(&recs[x], &recs[y], sure)
			}
		}
	}
	// Buckets whose addresses may overlap, and unknown addresses.
	for i, k1 := range keys {
		for _, k2 := range keys[i+1:] {
			if disjoint(k1, k2) {
				continue
			}
			for _, x := range buckets[k1] {
				for _, y := range buckets[k2] {
					check(&recs[x], &recs[y], false)
				}
			}
		}
	}
	for _, x := range unknown {
		for y := range recs {
			if y != x && (!recs[y].unknown || y > x) {
				check(&recs[x], &recs[y], false)
			}
		}
	}
	return races, pairs
}

// disjoint reports whether two symbolic address parts lie in different
// shared variables.
func disjoint(k1, k2 string) bool {
	b1, ok1 := base(k1)
	b2, ok2 := base(k2)
	return ok1 && ok2 && b1 != b2
}

func base(k string) (string, bool) {
	var b string
	n := 0
	for _, t := range strings.Split(k, "+") {
		if i := strings.Index(t, "*&"); i >= 0 && !strings.HasPrefix(t[i+1:], "&param:") {
			if t[:i] != "1" {
				return "", false
			}
			b = t[i+1:]
			n++
		}
	}
	return b, n == 1
}

func (o *order) rec(i, thr, issuer int, write, atomic, async bool) rec {
	e := &o.ev[i]
	r := rec{ev: i, thr: thr, write: write, atomic: atomic, async: async, maybe: e.maybe}
	if e.addr == nil || e.addr.unknown {
		r.unknown = true
		return r
	}
	r.key = e.addr.symKey()
	r.lo = e.addr.c[issuer] + e.off
	r.hi = math.MaxInt64
	if e.sizeKnown && e.size > 0 {
		r.hi = r.lo + e.size
	}
	return r
}

// clockAt returns the clock an access observes.
func (o *order) clockAt(r *rec) clock {
	if r.thr >= o.p.n {
		return o.agentClock(r.thr)
	}
	return o.clockOf(r.ev)
}

// fences returns, per thread, the trace depths of its proxy fences.
func (o *order) fences() map[int][]int {
	f := map[int][]int{}
	for i := range o.ev {
		e := &o.ev[i]
		if e.kind == evFence && o.alive[i] && !e.maybe {
			for _, t := range e.members {
				f[t] = append(f[t], e.depth)
			}
		}
	}
	return f
}

// fenceMissing checks the proxy rule for a happens-before ordered pair:
// a generic-proxy access followed by a conflicting async-proxy access
// needs a proxy fence by any thread, after the access
// and ordered before the async access. An async access followed by a
// generic one needs none when a full completion orders them, since a
// completion carries an implicit proxy fence; a bulk copy's source read
// completed only by wait_group.read needs a proxy fence by the issuing
// thread after that wait.
func (o *order) fenceMissing(a, b *rec, fences map[int][]int) string {
	if a.async && o.ev[a.ev].kind == evBulkRead && !b.async {
		return o.readFenceMissing(a, b, fences)
	}
	if a.async || !b.async {
		return ""
	}
	// The fence may be any thread's, on a happens-before path from a to
	// b: a proxy fence's effect composes with the other synchronization
	// (PTX 9.7.15.4).
	c := o.clockAt(b)
	ad := int32(o.ev[a.ev].depth)
	for i := range o.ev {
		f := &o.ev[i]
		if f.kind != evFence || !o.alive[i] || f.maybe {
			continue
		}
		var fc clock
		if f.prev >= 0 {
			fc = o.clockOf(f.prev)
		}
		for _, t := range f.members {
			after := t == a.thr && f.depth > o.ev[a.ev].depth || t != a.thr && fc != nil && fc[a.thr] >= ad
			if after && c != nil && c[t] >= int32(f.depth) {
				return ""
			}
		}
	}
	what := "read"
	if a.write {
		what = "write"
	}
	return fmt.Sprintf("no fence.proxy.async on a happens-before path from the %s at line %d (%s) to the async-proxy access at line %d (%s)",
		what, o.ev[a.ev].line, o.who(a), o.ev[b.ev].line, o.who(b))
}

func (o *order) who(r *rec) string {
	e := &o.ev[r.ev]
	it := fmt.Sprint(e.iter + 1)
	if o.p.win != nil {
		// In the step of barrier induction the group's first
		// iteration is iteration J+1, J >= 1.
		it = fmt.Sprintf("J+%d", e.iter+1)
	}
	if r.thr >= o.p.n {
		return fmt.Sprintf("bulk copy issued by thread %d, iteration %s", o.agThr[r.thr-o.p.n], it)
	}
	return fmt.Sprintf("thread %d, iteration %s", r.thr, it)
}

func (o *order) access(r *rec) Access {
	e := &o.ev[r.ev]
	a := Access{Line: e.line, Thread: r.thr, Iteration: e.iter + 1, Write: r.write, Async: r.async}
	if r.thr >= o.p.n {
		a.Thread = o.agThr[r.thr-o.p.n]
	}
	return a
}

// addrText describes the first byte two accesses share.
func (o *order) addrText(a, b *rec) string {
	if a.unknown || b.unknown {
		return "unknown address"
	}
	lo := max(a.lo, b.lo)
	if a.key == "" {
		return fmt.Sprintf("byte %d", lo)
	}
	if a.key != b.key {
		return fmt.Sprintf("%s + %d or %s + %d", a.key, a.lo, b.key, b.lo)
	}
	return fmt.Sprintf("%s + %d", a.key, lo)
}

// readFenceMissing checks a bulk copy's source read a against a later
// generic write b. The read is ordered before b through a wait_group of
// the issuing thread that completes its group. A full wait carries the
// implicit proxy fence of a completion (PTX 9.7.10.28.1.2); a
// wait_group.read waits only for the source reads (9.7.10.28.6.2), so
// read literally it needs a fence.proxy.async after it (8.6).
func (o *order) readFenceMissing(a, b *rec, fences map[int][]int) string {
	t := o.agThr[a.thr-o.p.n]
	c := o.clockAt(b)
	// before reports whether the issuer's event at depth d happens
	// before b: in program order when b is the issuer's own.
	before := func(d int) bool {
		if b.thr == t {
			return d < o.ev[b.ev].depth
		}
		return c[t] >= int32(d)
	}
	readLine := 0
	for _, w := range o.completions(a) {
		we := &o.ev[w]
		if !before(we.depth) {
			continue
		}
		if !we.read {
			return ""
		}
		for _, d := range fences[t] {
			if d > we.depth && before(d) {
				return ""
			}
		}
		readLine = we.line
	}
	if readLine == 0 {
		return ""
	}
	return fmt.Sprintf("no fence.proxy.async by thread %d after its cp.async.bulk.wait_group.read at line %d that happens before the generic write at line %d (%s)",
		t, readLine, o.ev[b.ev].line, o.who(b))
}

// completions returns the wait_group events of a bulk read's issuing
// thread that complete the read's group.
func (o *order) completions(a *rec) []int {
	t := o.agThr[a.thr-o.p.n]
	var ws []int
	for i := range o.ev {
		e := &o.ev[i]
		if e.kind != evWaitGroup || !o.alive[i] || !slices.Contains(e.members, t) {
			continue
		}
		seen := 0
		for j := e.prev; j >= 0; j = o.ev[j].prev {
			f := &o.ev[j]
			if f.kind == evCommit {
				seen++
				continue
			}
			if j == a.ev && seen > e.group {
				ws = append(ws, i)
				break
			}
		}
	}
	return ws
}

// tensorCopy reports whether r is a tensor copy's access of unknown
// extent.
func (o *order) tensorCopy(r *rec) bool {
	return r.async && r.hi == math.MaxInt64 && o.p.ins[o.ev[r.ev].pc].HasMod("tensor")
}
