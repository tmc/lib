package ptxdrf

import (
	"fmt"
	"slices"
	"strings"
)

// A clock maps each thread, then each async agent, to the greatest
// trace position known to happen before a point.
type clock []int32

func join(a, b clock) clock {
	if a == nil {
		return b
	}
	if b == nil {
		return a
	}
	c := slices.Clone(a)
	for i, x := range b {
		if x > c[i] {
			c[i] = x
		}
	}
	return c
}

// order computes happens-before for one world.
type order struct {
	p      *prog
	w      *world
	ev     []event
	nagent int
	agent  [][]int // agent ids of a copy event, by performer index
	agEv   []int   // event of each agent
	agThr  []int   // issuing thread of each agent

	alive []bool
	inst  map[string][]int // barrier instance -> participating events
	exit  []bool           // thread exits normally
	trunc []bool           // thread stops at the unroll bound

	obj    map[string]*object
	target []int // wait event -> phase it observes, or -1
	unres  []bool

	vc    []clock
	state []uint8 // 0 new, 1 visiting, 2 done
	instC map[string]clock
	notes []Note
	// faults are definite mbarrier misuses: a deadlock, or an init of
	// a valid object.
	faults []Note
}

// An object is one mbarrier and its phases.
type object struct {
	key     string
	init    int // init event, or -1
	count   int64
	txKnown bool
	phases  [][]update
	partial bool  // the last phase is incomplete in the unit
	invals  []int // inval events
	reused  bool  // initialized again after an inval
}

// An update is one arrival or transaction completion on an mbarrier:
// an event and one performer, or an agent.
type update struct {
	ev     int
	thread int // performer, or -1 for an agent
	agent  int
}

func newOrder(p *prog, w *world) *order {
	o := &order{p: p, w: w, ev: w.ev, inst: map[string][]int{}}
	o.exit = make([]bool, p.n)
	o.trunc = make([]bool, p.n)
	for _, g := range w.groups {
		for _, t := range g.members {
			switch g.state {
			case exited:
				o.exit[t] = true
			case truncated, running:
				o.trunc[t] = true
			}
		}
	}
	o.agent = make([][]int, len(o.ev))
	for i, e := range o.ev {
		if e.kind == evCopy || e.kind == evBulkRead {
			for _, t := range e.members {
				o.agent[i] = append(o.agent[i], p.n+o.nagent)
				o.agEv = append(o.agEv, i)
				o.agThr = append(o.agThr, t)
				o.nagent++
			}
		}
		if e.kind == evBar || e.kind == evBarArrive || e.kind == evWarpSync {
			k := fmt.Sprintf("%s#%d", e.key, e.occ)
			o.inst[k] = append(o.inst[k], i)
		}
	}
	o.target = make([]int, len(o.ev))
	for i := range o.target {
		o.target[i] = -1
	}
	return o
}

func (o *order) note(line int, format string, args ...any) {
	o.notes = append(o.notes, Note{Line: line, Reason: fmt.Sprintf(format, args...)})
}

func instKey(e *event) string { return fmt.Sprintf("%s#%d", e.key, e.occ) }

// computeAlive marks the events that occur in the unit: an event whose
// barrier instance some thread never reaches, or whose wait observes a
// phase the unit does not complete, ends its trace.
func (o *order) computeAlive() {
	o.alive = make([]bool, len(o.ev))
	for changed := true; changed; {
		changed = false
		for i := range o.ev {
			e := &o.ev[i]
			a := e.prev < 0 || o.alive[e.prev]
			if a && (e.kind == evBar || e.kind == evWarpSync) && !o.instComplete(instKey(e)) {
				a = false
			}
			if a && e.kind == evWait && o.unres != nil && o.unres[i] {
				a = false
			}
			if a != o.alive[i] {
				o.alive[i] = a
				changed = true
			}
		}
	}
}

// instComplete reports whether every expected thread arrives at a
// barrier instance in the unit.
func (o *order) instComplete(k string) bool {
	evs := o.inst[k]
	arrived := map[int]bool{}
	count := int64(-1)
	for _, i := range evs {
		e := &o.ev[i]
		if !(e.prev < 0 || o.alive[e.prev]) {
			continue
		}
		for _, t := range e.members {
			arrived[t] = true
		}
		count = e.count
	}
	if count < 0 {
		return false
	}
	if strings.HasPrefix(k, "warp:") {
		// Every lane of the mask arrives, with the same mask
		// (PTX 9.7.15.2); an exited lane does not hold the others.
		return o.warpMasks(k) == "" && o.maskArrived(k, arrived)
	}
	if count == int64(o.p.n) {
		// A full barrier waits for every thread that has not exited.
		for t := range o.p.n {
			if !arrived[t] && !o.exit[t] {
				return false
			}
		}
		return true
	}
	// A barrier executes per warp, as if every thread of an arriving
	// warp arrived (PTX 9.7.15.1).
	warps := map[int]bool{}
	for t := range arrived {
		warps[t/32] = true
	}
	return int64(32*len(warps)) >= count
}

// checkBarrierCounts reports barriers whose thread count is not a
// multiple of the warp size (PTX 9.7.15.1).
func (o *order) checkBarrierCounts() {
	seen := map[string]bool{}
	for i := range o.ev {
		e := &o.ev[i]
		if e.kind != evBar && e.kind != evBarArrive || !e.counted || e.count%32 == 0 || seen[e.key] {
			continue
		}
		seen[e.key] = true
		o.faults = append(o.faults, Note{Line: e.line, Reason: fmt.Sprintf(
			"barrier %s thread count %d is not a multiple of 32", strings.TrimPrefix(e.key, "bar:"), e.count)})
	}
}

// warpMasks returns the masks of a bar.warp.sync instance if its lanes
// use different ones, or "".
func (o *order) warpMasks(k string) string {
	var masks []uint32
	for _, i := range o.inst[k] {
		if m := o.ev[i].mask; !slices.Contains(masks, m) {
			masks = append(masks, m)
		}
	}
	if len(masks) < 2 {
		return ""
	}
	var b strings.Builder
	for i, m := range masks {
		if i > 0 {
			b.WriteString(", ")
		}
		fmt.Fprintf(&b, "%#x", m)
	}
	return b.String()
}

// maskArrived reports whether every lane named by the mask of a
// bar.warp.sync instance arrives, other than lanes that have exited or
// that the CTA does not have.
func (o *order) maskArrived(k string, arrived map[int]bool) bool {
	e := &o.ev[o.inst[k][0]]
	base := e.members[0] / 32 * 32
	for l := range 32 {
		t := base + l
		if e.mask&(1<<l) != 0 && !arrived[t] && t < o.p.n && !o.exit[t] {
			return false
		}
	}
	return true
}

// topo returns the alive events in an order consistent with program order,
// barrier instances and the current wait targets, preferring shallow
// events so that threads advance together.
func (o *order) topo() []int {
	children := make([][]int, len(o.ev))
	var roots []int
	for i, e := range o.ev {
		if !o.alive[i] {
			continue
		}
		if e.prev < 0 {
			roots = append(roots, i)
		} else {
			children[e.prev] = append(children[e.prev], i)
		}
	}
	done := make([]bool, len(o.ev))
	cand := slices.Clone(roots)
	out := []int{} // not nil: nil reports a cycle
	ready := func(i int) bool {
		e := &o.ev[i]
		switch e.kind {
		case evBar, evWarpSync:
			for _, j := range o.inst[instKey(e)] {
				f := &o.ev[j]
				if f.prev >= 0 && o.alive[f.prev] && !done[f.prev] && j != i {
					return false
				}
			}
		case evWait:
			if t := o.target[i]; t >= 0 {
				ob := o.obj[e.key]
				if ob != nil && t < len(ob.phases) {
					for _, u := range ob.phases[t] {
						if !done[u.ev] {
							return false
						}
					}
				}
			}
		}
		return true
	}
	for len(cand) > 0 {
		best := -1
		for ci, i := range cand {
			if !ready(i) {
				continue
			}
			if best < 0 || o.ev[i].depth < o.ev[cand[best]].depth {
				best = ci
			}
		}
		if best < 0 {
			return nil
		}
		i := cand[best]
		cand = slices.Delete(cand, best, best+1)
		done[i] = true
		out = append(out, i)
		cand = append(cand, children[i]...)
	}
	return out
}

// assign groups each mbarrier's updates into phases in the given order.
func (o *order) assign(seq []int) {
	o.obj = map[string]*object{}
	get := func(k string) *object {
		ob := o.obj[k]
		if ob == nil {
			ob = &object{key: k, init: -1, txKnown: true}
			o.obj[k] = ob
		}
		return ob
	}
	type pend struct{ arr, tx int64 }
	pending := map[string]*pend{}
	lastPhase := map[string]int{} // object and thread -> phase of its last expect_tx
	add := func(ob *object, u update, arr, tx int64, phase int) {
		for len(ob.phases) <= phase {
			ob.phases = append(ob.phases, nil)
		}
		ob.phases[phase] = append(ob.phases[phase], u)
	}
	for _, i := range seq {
		e := &o.ev[i]
		switch e.kind {
		case evInit:
			ob := get(e.key)
			switch {
			case ob.init >= 0 && len(ob.invals) == 0:
				// PTX 9.7.15.16.12: init on a valid mbarrier is
				// undefined.
				o.faults = append(o.faults, Note{Line: e.line, Reason: fmt.Sprintf(
					"mbarrier %s initialized at line %d is initialized again with no mbarrier.inval between", e.key, o.ev[ob.init].line)})
			case ob.init >= 0:
				ob.reused = true
				o.note(e.line, "mbarrier %s initialized again after its inval: reuse is not modeled", e.key)
			}
			ob.init, ob.count = i, e.count
		case evInval:
			ob := get(e.key)
			ob.invals = append(ob.invals, i)
		case evArrive, evCopy:
			ob := get(e.key)
			pd := pending[e.key]
			if pd == nil {
				pd = &pend{}
				pending[e.key] = pd
			}
			for pi, t := range e.members {
				phase := len(ob.phases)
				if len(ob.phases) > 0 && ob.partial {
					phase = len(ob.phases) - 1
				}
				u := update{ev: i, thread: t, agent: -1}
				if e.kind == evCopy {
					u = update{ev: i, thread: -1, agent: o.agent[i][pi]}
					if !ob.txKnown || e.tx < 0 {
						ob.txKnown = false
						if lp, ok := lastPhase[fmt.Sprint(e.key, t)]; ok {
							phase = lp
						}
						add(ob, u, 0, 0, phase)
						// With the transaction count unknown, the
						// phase completes on its arrivals, which
						// may all have come before this copy.
						if phase == len(ob.phases)-1 && ob.partial && pd.arr >= ob.count && ob.count > 0 {
							*pd = pend{}
							ob.partial = false
						}
						continue
					}
					pd.tx -= e.tx
				} else {
					pd.arr += e.count
					if e.tx < 0 {
						ob.txKnown = false
					} else {
						pd.tx += e.tx
					}
					if e.tx != 0 {
						lastPhase[fmt.Sprint(e.key, t)] = phase
					}
				}
				add(ob, u, 0, 0, phase)
				ob.partial = true
				if pd.arr >= ob.count && ob.count > 0 && (pd.tx == 0 || !ob.txKnown) {
					if pd.arr > ob.count {
						o.note(e.line, "mbarrier %s: phase %d receives %d arrivals, more than its count %d", e.key, phase, pd.arr, ob.count)
					}
					*pd = pend{}
					ob.partial = false
				}
			}
		}
	}
}

// rel returns the clock that event i releases: everything before it, and
// it, for each of its performers.
func (o *order) rel(i int) clock {
	e := &o.ev[i]
	var c clock
	if e.prev >= 0 {
		c = o.clockOf(e.prev)
	}
	c = o.with(c, e.members, int32(e.depth))
	return c
}

func (o *order) with(c clock, ts []int, d int32) clock {
	n := o.p.n + o.nagent
	if c == nil {
		c = make(clock, n)
	} else {
		c = slices.Clone(c)
	}
	for _, t := range ts {
		if c[t] < d {
			c[t] = d
		}
	}
	return c
}

// agentClock returns the clock at an agent's access.
func (o *order) agentClock(a int) clock {
	i := o.agEv[a-o.p.n]
	c := o.rel(i)
	if c == nil {
		return nil
	}
	c[a] = 1
	return c
}

type cycleError struct{ line int }

// clockOf returns the clock after event i: what happens before the rest
// of its trace.
func (o *order) clockOf(i int) clock {
	switch o.state[i] {
	case 2:
		return o.vc[i]
	case 1:
		panic(cycleError{o.ev[i].line})
	}
	o.state[i] = 1
	e := &o.ev[i]
	var c clock
	if e.prev >= 0 {
		c = o.clockOf(e.prev)
	}
	switch e.kind {
	case evBar, evWarpSync:
		k := instKey(e)
		ic, ok := o.instC[k]
		if !ok {
			for _, j := range o.inst[k] {
				if j == i {
					ic = join(ic, o.with(c, e.members, int32(e.depth)))
					continue
				}
				if o.alive[j] {
					ic = join(ic, o.rel(j))
				}
			}
			o.instC[k] = ic
		}
		c = join(c, ic)
	case evWait:
		if !e.relaxed {
			c = o.observe(c, i)
		}
	case evMemFence:
		// A relaxed wait followed by an acquire fence is an acquire
		// pattern (PTX 8.8): the fence acquires what the waits before
		// it observed.
		if e.acquire && !e.maybe {
			for j := e.prev; j >= 0; j = o.ev[j].prev {
				if w := &o.ev[j]; w.kind == evWait && w.relaxed {
					c = o.observe(c, j)
				}
			}
		}
	case evWaitGroup:
		// The bulk groups older than the e.group most recent commits
		// are complete.
		seen := 0
		for j := e.prev; j >= 0; j = o.ev[j].prev {
			f := &o.ev[j]
			if f.kind == evCommit {
				seen++
				continue
			}
			if f.kind == evBulkRead && seen > e.group {
				for _, a := range o.agent[j] {
					c = join(c, o.agentClock(a))
				}
			}
		}
	}
	o.vc[i] = c
	o.state[i] = 2
	return c
}

// hbAfter reports whether the access of thread t at depth d, in event x,
// happens before event y as seen by a different thread.
func (o *order) before(x, t int, y int, cy clock) bool {
	if t >= o.p.n {
		return cy != nil && cy[t] >= 1
	}
	return cy != nil && cy[t] >= int32(o.ev[x].depth)
}

// resolve computes the phase each wait observes from the current clocks.
// It reports whether any target changed.
func (o *order) resolve() (changed bool) {
	prev := o.unres
	o.unres = make([]bool, len(o.ev))
	defer func() {
		// A wait that newly blocks drops its trace's tail.
		if !slices.Equal(prev, o.unres) && (prev != nil || slices.Contains(o.unres, true)) {
			changed = true
		}
	}()
	for i := range o.ev {
		e := &o.ev[i]
		if e.kind != evWait {
			continue
		}
		if !o.alive[i] {
			// A wait already blocked stays blocked.
			if prev != nil {
				o.unres[i] = prev[i]
			}
			continue
		}
		ob := o.obj[e.key]
		var c clock
		if e.prev >= 0 {
			c = o.clockOf(e.prev)
		}
		par := e.parity[e.members[0]]
		for _, t := range e.members {
			if e.parity[t] != par {
				o.note(e.line, "threads of one wait use different parities")
			}
		}
		// k counts the phases whose every update happens before the
		// wait; the wait then observes phase k or k-1, whichever has
		// its parity.
		k := 0
		if ob != nil {
		phases:
			for ; k < len(ob.phases); k++ {
				if k == len(ob.phases)-1 && ob.partial {
					break
				}
				if o.observedBefore(e.key, k, i, c) {
					continue
				}
				for _, u := range ob.phases[k] {
					if !o.updateBefore(u, i, c) {
						break phases
					}
				}
			}
		}
		t := -1
		if int64(k%2) == par {
			t = k
			if ob == nil || k >= len(ob.phases) || k == len(ob.phases)-1 && ob.partial {
				// The phase does not complete in the unit.
				o.unres[i] = true
				t = -1
			}
		}
		if t != o.target[i] {
			o.target[i] = t
			changed = true
		}
	}
	return changed
}

// observedBefore reports whether phase k of mbarrier key completes
// before wait w because a wait that observed phase k or a later one
// happens before w. Phase completion is a property of the object, which
// relaxed updates establish as well as release ones; a relaxed update
// is absent from the clocks.
func (o *order) observedBefore(key string, k, w int, c clock) bool {
	for j := o.ev[w].prev; j >= 0; j = o.ev[j].prev {
		if f := &o.ev[j]; f.kind == evWait && f.key == key && o.target[j] >= k {
			return true
		}
	}
	if c == nil {
		return false
	}
	for j := range o.ev {
		f := &o.ev[j]
		if j == w || f.kind != evWait || f.key != key || o.target[j] < k || !o.alive[j] {
			continue
		}
		for _, t := range f.members {
			if c[t] >= int32(f.depth) {
				return true
			}
		}
	}
	return false
}

func (o *order) updateBefore(u update, w int, c clock) bool {
	if u.agent >= 0 {
		return c != nil && c[u.agent] >= 1
	}
	e := &o.ev[u.ev]
	if w < 0 {
		return c != nil && c[u.thread] >= int32(e.depth)
	}
	// Program order covers the update only for the thread that made it:
	// the later event must be that thread's alone.
	if m := o.ev[w].members; len(m) == 1 && m[0] == u.thread && slices.Contains(o.ev[w].owners, u.thread) && e.depth < o.ev[w].depth {
		return true
	}
	return c != nil && c[u.thread] >= int32(e.depth)
}

// run computes the happens-before clocks, iterating wait targets to a
// fixed point. It returns false if the order cannot be established.
func (o *order) run() (ok bool) {
	defer func() {
		if r := recover(); r != nil {
			ce, isCycle := r.(cycleError)
			if !isCycle {
				panic(r)
			}
			o.note(ce.line, "synchronization cycle: the unit deadlocks")
			ok = false
		}
	}()
	for round := 0; ; round++ {
		if round > 16 {
			o.note(0, "mbarrier phase assignment did not converge")
			return false
		}
		o.computeAlive()
		seq := o.topo()
		if seq == nil && len(o.ev) > 0 {
			o.note(0, "synchronization cycle: the unit deadlocks")
			return false
		}
		o.assign(seq)
		o.vc = make([]clock, len(o.ev))
		o.state = make([]uint8, len(o.ev))
		o.instC = map[string]clock{}
		for _, i := range seq {
			o.clockOf(i)
		}
		if !o.resolve() {
			break
		}
	}
	o.checkObjects()
	return true
}

// checkObjects checks that each mbarrier is initialized before use and
// that consecutive phases are ordered, which the phase assignment
// assumes.
func (o *order) checkObjects() {
	for _, ob := range o.obj {
		if ob.init < 0 {
			o.note(0, "mbarrier %s is used without an init in the kernel", ob.key)
			continue
		}
		ini := &o.ev[ob.init]
		it := ini.members[0]
		for k, ph := range ob.phases {
			for _, u := range ph {
				if !o.updateBefore(update{ev: ob.init, thread: it, agent: -1}, u.ev, o.clockBefore(u)) {
					o.note(o.ev[u.ev].line, "mbarrier %s: use not ordered after its init at line %d", ob.key, ini.line)
				}
				if k == 0 {
					continue
				}
				for _, v := range ob.phases[k-1] {
					if !o.orderedUpdates(v, u) {
						o.note(o.ev[u.ev].line, "mbarrier %s: phase %d update not ordered after phase %d update at line %d", ob.key, k, k-1, o.ev[v.ev].line)
					}
				}
			}
		}
	}
	o.checkBarrierCounts()
	o.checkDeadlock()
	for i := range o.ev {
		e := &o.ev[i]
		if e.kind == evWait && o.alive[i] {
			ob := o.obj[e.key]
			if ob == nil || ob.init < 0 {
				o.note(e.line, "wait on mbarrier %s with no init", e.key)
				continue
			}
			var c clock
			if e.prev >= 0 {
				c = o.clockOf(e.prev)
			}
			if !o.updateBefore(update{ev: ob.init, thread: o.ev[ob.init].members[0], agent: -1}, i, c) {
				o.note(e.line, "wait on mbarrier %s not ordered after its init", e.key)
			}
		}
	}
}

// orderedUpdates reports whether update v happens before update u.
func (o *order) orderedUpdates(v, u update) bool {
	if u.agent < 0 && v.agent < 0 && u.thread == v.thread {
		// The same thread's updates are in program order when one is
		// an ancestor of the other in its trace.
		return o.ev[v.ev].depth < o.ev[u.ev].depth && slices.Contains(o.ev[u.ev].owners, v.thread)
	}
	return o.updateBefore(v, -1, o.clockBefore(u))
}

// clockBefore returns the clock just before an update.
func (o *order) clockBefore(u update) clock {
	if u.agent >= 0 {
		return o.agentClock(u.agent)
	}
	e := &o.ev[u.ev]
	if e.prev < 0 {
		return nil
	}
	return o.clockOf(e.prev)
}

// observe joins into c what wait i acquires from the phase it observes.
func (o *order) observe(c clock, i int) clock {
	t := o.target[i]
	if t < 0 {
		return c
	}
	for _, u := range o.obj[o.ev[i].key].phases[t] {
		if u.agent >= 0 {
			// A copy's complete-tx carries the copy's own writes, not
			// what its issuer did before the issue (PTX 8.9.1.1).
			c = o.with(c, []int{u.agent}, 1)
		} else if r := o.released(u.ev); r != nil {
			c = join(c, r)
		}
	}
	return c
}

// released returns the clock an mbarrier update releases: its own for a
// release update; for a relaxed one, the clock at the last release fence
// before it in program order, which with the update makes a release
// pattern (PTX 8.8); or nil.
func (o *order) released(i int) clock {
	e := &o.ev[i]
	if !e.relaxed {
		return o.rel(i)
	}
	for j := e.prev; j >= 0; j = o.ev[j].prev {
		f := &o.ev[j]
		if f.kind == evMemFence && f.release && !f.maybe {
			var c clock
			if f.prev >= 0 {
				c = o.clockOf(f.prev)
			}
			return o.with(c, e.members, int32(f.depth))
		}
	}
	return nil
}

// checkDeadlock reports the barriers and waits that block forever: when
// every thread ends its path in the unit, no later arrival can complete
// a barrier instance or the phase a blocked wait observes.
func (o *order) checkDeadlock() {
	if slices.Contains(o.trunc, true) || o.unres == nil {
		return
	}
	seen := map[string]bool{}
	for i := range o.ev {
		e := &o.ev[i]
		if e.kind != evBar && e.kind != evWarpSync || e.prev >= 0 && !o.alive[e.prev] {
			continue
		}
		k := instKey(e)
		if seen[k] || o.instComplete(k) {
			continue
		}
		seen[k] = true
		if e.kind == evWarpSync {
			// With every thread finished, each lane of the mask
			// arrived or exited; only the masks can differ.
			o.faults = append(o.faults, Note{Line: e.line, Reason: fmt.Sprintf(
				"bar.warp.sync of warp %s (instance %d): lanes use different masks %s",
				strings.TrimPrefix(e.key, "warp:"), e.occ+1, o.warpMasks(k))})
			continue
		}
		warps := map[int]bool{}
		for _, j := range o.inst[k] {
			if f := &o.ev[j]; f.prev < 0 || o.alive[f.prev] {
				for _, t := range f.members {
					warps[t/32] = true
				}
			}
		}
		o.faults = append(o.faults, Note{Line: e.line, Reason: fmt.Sprintf(
			"deadlock: barrier %s (instance %d, %d threads) is reached by %d warps",
			strings.TrimPrefix(e.key, "bar:"), e.occ+1, e.count, len(warps))})
	}
	for i := range o.ev {
		e := &o.ev[i]
		if e.kind != evWait || e.oneshot || !o.unres[i] || e.prev >= 0 && !o.alive[e.prev] {
			continue
		}
		ob := o.obj[e.key]
		count := int64(0)
		if ob != nil {
			count = ob.count
		}
		o.faults = append(o.faults, Note{Line: e.line, Reason: fmt.Sprintf(
			"deadlock: the wait on mbarrier %s (expected count %d) observes a phase that the arrivals of the kernel never complete", e.key, count)})
	}
}

// objectRaces checks each mbarrier.inval against the object's other
// operations: each must happen before the inval (PTX 9.7.15.16.13).
func (o *order) objectRaces() (races []Race, pairs int) {
	for _, ob := range o.obj {
		if ob.reused {
			continue
		}
		for _, iv := range ob.invals {
			if !o.alive[iv] {
				continue
			}
			inv := &o.ev[iv]
			var c clock
			if inv.prev >= 0 {
				c = o.clockOf(inv.prev)
			}
			var uses []update
			if ob.init >= 0 && ob.init != iv {
				uses = append(uses, update{ev: ob.init, thread: o.ev[ob.init].members[0], agent: -1})
			}
			for _, ph := range ob.phases {
				uses = append(uses, ph...)
			}
			for j := range o.ev {
				if f := &o.ev[j]; f.kind == evWait && f.key == ob.key && o.alive[j] {
					for _, t := range f.members {
						uses = append(uses, update{ev: j, thread: t, agent: -1})
					}
				}
			}
			for _, u := range uses {
				pairs++
				if o.updateBefore(u, iv, c) {
					continue
				}
				f := &o.ev[u.ev]
				first := Access{Line: f.line, Thread: u.thread, Iteration: f.iter + 1, Write: true}
				if u.agent >= 0 {
					first.Thread, first.Async = o.agThr[u.agent-o.p.n], true
				}
				races = append(races, Race{
					First:   first,
					Second:  Access{Line: inv.line, Thread: inv.members[0], Iteration: inv.iter + 1, Write: true},
					Address: "mbarrier " + ob.key,
					Missing: "mbarrier operation happens before the mbarrier.inval",
					Path:    o.w.order,
				})
			}
		}
	}
	return races, pairs
}

// oneshotInfeasible reports whether the world assumes a one-shot wait
// true that observes a phase nothing completes. When some thread stops
// at the unroll bound, a later arrival might complete it, so that is
// noted as unknown instead.
func (o *order) oneshotInfeasible() bool {
	for i := range o.ev {
		e := &o.ev[i]
		if e.kind != evWait || !e.oneshot || o.unres == nil || !o.unres[i] || e.prev >= 0 && !o.alive[e.prev] {
			continue
		}
		if slices.Contains(o.trunc, true) {
			o.note(e.line, "one-shot wait assumed true observes a phase the unit does not complete")
			continue
		}
		return true
	}
	return false
}
