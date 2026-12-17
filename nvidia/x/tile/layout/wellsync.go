package layout

import (
	"errors"
	"fmt"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// SyncLaunch is the launch configuration CheckSync specializes a kernel for.
// Branches and loop bounds must follow from it alone.
type SyncLaunch struct {
	Block [3]int // threads per CTA; zero uses the kernel's .reqntid
	Grid  [3]int // CTAs per grid, read through %nctaid; zero means 1 per axis
	CTA   [3]int // the CTA whose threads are checked, read through %ctaid

	// Args holds scalar kernel arguments by .param name. A parameter
	// missing from Args loads as data.
	Args map[string]int64

	// TensorBytes holds the bytes one cp.async.bulk.tensor copy delivers,
	// by the name of its tensor-map parameter. The PTX does not state it.
	TensorBytes map[string]int64

	// ElectLowest assumes elect.sync elects the lowest lane of its member
	// mask. PTX guarantees only that the choice is deterministic.
	ElectLowest bool

	MaxLoopIterations int // per backward branch; zero means 4096
	MaxSteps          int // instructions per thread group; zero means 1<<22
}

// SyncVerdict is the outcome of CheckSync.
type SyncVerdict string

const (
	SyncAccepted    SyncVerdict = "accepted"    // well-synchronized for the launch
	SyncRejected    SyncVerdict = "rejected"    // a check failed; see Witness
	SyncUnsupported SyncVerdict = "unsupported" // outside the model; see Witness
	SyncNoBarriers  SyncVerdict = "no barriers" // no mbarrier or collective sync events to check
)

// SyncCheck names the step of CheckSync that produced a witness.
type SyncCheck string

const (
	SyncCheckSpecialize SyncCheck = "specialize" // branch, loop or form outside the model
	SyncCheckSimulate   SyncCheck = "simulate"   // the reference schedule failed or deadlocked
	SyncCheckInit       SyncCheck = "init"       // a use is not ordered after mbarrier.init
	SyncCheckInval      SyncCheck = "inval"      // a use is not ordered before mbarrier.inval
	SyncCheckSeparation SyncCheck = "separation" // consecutive phases are not ordered
	SyncCheckWait       SyncCheck = "wait"       // a parity wait can observe another phase
	SyncCheckCompletion SyncCheck = "completion" // a phase can complete early
	SyncCheckCounter    SyncCheck = "counter"    // a counter can leave its bounds
)

// SyncEventKind is the kind of a vertex in the happens-before graph.
type SyncEventKind string

const (
	SyncEventInit        SyncEventKind = "init"
	SyncEventInval       SyncEventKind = "inval"
	SyncEventUpdate      SyncEventKind = "update"       // a thread's arrive, expect_tx or complete_tx
	SyncEventAsyncIssue  SyncEventKind = "async issue"  // issue of a bulk copy, tcgen05 operation or commit
	SyncEventAsyncExec   SyncEventKind = "async exec"   // a bulk copy's writes or a tcgen05 operation
	SyncEventAsyncUpdate SyncEventKind = "async update" // a copy's complete_tx or a commit's arrival
	SyncEventTrack       SyncEventKind = "track"        // completion of the work a commit tracks
	SyncEventWaitIssue   SyncEventKind = "wait issue"
	SyncEventWaitReturn  SyncEventKind = "wait return"
	SyncEventBarSync     SyncEventKind = "bar.sync" // one event shared by its participants
	SyncEventPhaseEnd    SyncEventKind = "phase end"
)

// A SyncEvent is a vertex of the happens-before graph.
type SyncEvent struct {
	Kind   SyncEventKind
	Role   int // performing role, or -1 for shared events
	Line   int // PTX line, or 0
	Opcode string

	// Barrier and Phase locate updates, waits and phase ends in the
	// reference trace. Barrier is the mbarrier's symbol and offset, with
	// "#n" appended for its nth re-initialization. A wait's Phase is the
	// phase it targets, -1 for one that is ready at once.
	Barrier string
	Phase   int

	// Arrivals and Bytes are an update's change to the pending arrival and
	// transaction counts.
	Arrivals int64
	Bytes    int64
}

// A SyncRole is a group of threads that take the same path. A role that
// splits ends where its threads diverge; its children continue from there.
type SyncRole struct {
	Parent  int   // the role this one split from, or -1
	Threads []int // linear thread indices within the CTA
	Events  []int // the role's events in program order
}

// A SyncWitness explains a rejection or an unsupported construct.
type SyncWitness struct {
	Check   SyncCheck
	Events  []int // event ids, when the check ran on the graph
	Lines   []int // PTX lines
	Message string
}

// SyncResult is the outcome of CheckSync.
type SyncResult struct {
	Verdict     SyncVerdict
	Witness     *SyncWitness // set unless Verdict is SyncAccepted or SyncNoBarriers
	Roles       []SyncRole
	Events      []SyncEvent
	Assumptions []string // assumptions beyond the PTX the verdict depends on

	succ [][]int
	pos  []int // position in the reference trace
	mark []int
	gen  int
}

// HappensBefore reports whether the graph has a nonempty path from event a
// to event b. Once CheckSync accepts, the graph orders every execution.
func (r *SyncResult) HappensBefore(a, b int) bool {
	if r.pos == nil || a < 0 || b < 0 || a >= len(r.Events) || b >= len(r.Events) {
		return false
	}
	return r.reach(a, b)
}

// Successors returns the direct successors of event e.
func (r *SyncResult) Successors(e int) []int {
	if e < 0 || e >= len(r.succ) {
		return nil
	}
	return r.succ[e]
}

// CheckSync checks that kernel k, specialized for launch l, is
// well-synchronized on its mbarriers: that every execution assigns each
// barrier update and wait to the same phase. It follows SentryWard's
// SyncCheck (arXiv 2611.33817, Algorithm 1): it simulates one schedule to
// completion, builds the candidate happens-before graph from it, and checks
// initialization, separation of consecutive phases, the phase each parity
// wait can observe, and that no phase can complete before all its updates.
//
// Each thread's updates and waits are its own events, even where threads of
// a warp take the same path; bar.sync and bar.warp.sync are collective
// events, matched by occurrence.
//
// CheckSync analyzes the threads of one CTA. It returns an error only for
// invalid arguments; kernels outside the model are SyncUnsupported.
//
// The model has neither the validity report of a reporting bulk copy nor
// the conditional phase of a layout::v1 barrier. A kernel that uses a
// barrier layout other than v0, mbarrier.check_layout, a phase_type wait or
// an mbarrier::report copy anywhere is SyncUnsupported, even on a path the
// launch does not take.
func CheckSync(k *ptx.Kernel, l SyncLaunch) (*SyncResult, error) {
	if k == nil {
		return nil, fmt.Errorf("check sync: nil kernel")
	}
	if l.Block == [3]int{} {
		l.Block = k.Tuning.ReqNTID
	}
	for i := range l.Grid {
		if l.Grid[i] == 0 {
			l.Grid[i] = 1
		}
		if l.Block[i] == 0 && l.Block != [3]int{} {
			l.Block[i] = 1
		}
	}
	n := l.Block[0] * l.Block[1] * l.Block[2]
	if n <= 0 || n > 1024 || l.Block[0] < 0 || l.Block[1] < 0 || l.Block[2] < 0 {
		return nil, fmt.Errorf("check sync: block %v must hold 1 to 1024 threads", l.Block)
	}
	for i := range l.CTA {
		if l.CTA[i] < 0 || l.CTA[i] >= l.Grid[i] {
			return nil, fmt.Errorf("check sync: CTA %v outside grid %v", l.CTA, l.Grid)
		}
	}
	if inst, reason := unmodelledForm(k); reason != "" {
		return &SyncResult{Verdict: SyncUnsupported, Witness: &SyncWitness{
			Check: SyncCheckSpecialize, Lines: []int{inst.Line},
			Message: fmt.Sprintf("%s: %s", inst.Opcode, reason),
		}}, nil
	}
	roles, assumptions, err := specialize(k, l)
	if err != nil {
		var se *specError
		if errors.As(err, &se) {
			return &SyncResult{Verdict: SyncUnsupported, Witness: &SyncWitness{
				Check: SyncCheckSpecialize, Lines: []int{se.line},
				Message: fmt.Sprintf("%s: %s", se.opcode, se.reason),
			}}, nil
		}
		return nil, err
	}
	g := newSyncGraph(roles)
	r := &SyncResult{Roles: g.roles, Events: g.events, Assumptions: assumptions}
	if w := g.matchBarSync(l); w != nil {
		r.Verdict, r.Witness = SyncUnsupported, w
		return r, nil
	}
	if !g.hasBarriers() {
		if len(g.bsync) > 0 {
			r.Verdict = SyncAccepted
			return r, nil
		}
		r.Verdict = SyncNoBarriers
		return r, nil
	}
	sim := &simulation{g: g}
	if w := sim.run(); w != nil {
		r.Verdict, r.Witness = SyncRejected, w
		r.Events = g.events
		return r, nil
	}
	r.Events, r.succ, r.pos = g.events, g.succ, sim.pos
	r.mark = make([]int, len(r.Events))
	c := &checker{r: r, sim: sim}
	if w := c.run(); w != nil {
		r.Verdict, r.Witness = SyncRejected, w
		return r, nil
	}
	r.Verdict = SyncAccepted
	return r, nil
}

// syncGraph is the event view of a specialized kernel: events with their
// program-order edges, before any barrier edges.
type syncGraph struct {
	events []SyncEvent
	succ   [][]int
	preds  [][]int
	roles  []SyncRole
	// Per event: the barrier key, a state wait's token update, and the
	// parity of a parity wait (-1 for a state wait).
	bar    []string
	token  []int
	parity []int
	ret    []int // a wait issue's return
	bsync  map[[2]int64]int
	bsyncN map[[2]int64]int64
	bsyncT map[[2]int64]int // participating threads
	bsyncL map[[2]int64]int // a line, for witnesses
	async  []bool           // performed by the TMA unit or tensor core
}

func newSyncGraph(roles []specRole) *syncGraph {
	g := &syncGraph{
		bsync: make(map[[2]int64]int), bsyncN: make(map[[2]int64]int64),
		bsyncT: make(map[[2]int64]int), bsyncL: make(map[[2]int64]int),
	}
	type lineage struct {
		prev    int   // last event that orders the thread's next instruction
		pending []int // tcgen05 operations since the last commit
		track   int   // the last commit's track event
	}
	end := make([]lineage, len(roles))
	opEvent := make([][]int, len(roles)) // the update event of each op, for tokens
	for ri, sr := range roles {
		lin := lineage{prev: -1, track: -1}
		if sr.parent >= 0 {
			lin = end[sr.parent]
			lin.pending = append([]int(nil), lin.pending...)
		}
		role := SyncRole{Parent: sr.parent, Threads: sr.threads}
		opEvent[ri] = make([]int, len(sr.ops))
		add := func(e SyncEvent, async bool, preds ...int) int {
			id := len(g.events)
			e.Role = ri
			g.events = append(g.events, e)
			g.succ = append(g.succ, nil)
			g.preds = append(g.preds, nil)
			g.bar = append(g.bar, "")
			g.token = append(g.token, -1)
			g.parity = append(g.parity, -1)
			g.ret = append(g.ret, -1)
			g.async = append(g.async, async)
			for _, p := range preds {
				if p >= 0 {
					g.edge(p, id)
				}
			}
			role.Events = append(role.Events, id)
			return id
		}
		for oi, op := range sr.ops {
			base := SyncEvent{Line: op.line, Opcode: op.opcode, Barrier: op.bar}
			switch op.kind {
			case opInit, opInval, opUpdate:
				e := base
				e.Kind = map[specKind]SyncEventKind{opInit: SyncEventInit, opInval: SyncEventInval, opUpdate: SyncEventUpdate}[op.kind]
				if op.kind == opUpdate {
					e.Arrivals, e.Bytes = op.da, op.dx
				} else if op.kind == opInit {
					e.Arrivals = op.da
				}
				id := add(e, false, lin.prev)
				g.bar[id] = op.bar
				opEvent[ri][oi] = id
				lin.prev = id
			case opCopy:
				issue := base
				issue.Kind, issue.Barrier = SyncEventAsyncIssue, ""
				is := add(issue, false, lin.prev)
				ex := base
				ex.Kind, ex.Barrier = SyncEventAsyncExec, ""
				x := add(ex, true, is)
				up := base
				up.Kind, up.Bytes = SyncEventAsyncUpdate, op.dx
				u := add(up, true, x)
				g.bar[u] = op.bar
				opEvent[ri][oi] = u
				lin.prev = is
			case opMMA:
				issue := base
				issue.Kind = SyncEventAsyncIssue
				is := add(issue, false, lin.prev)
				ex := base
				ex.Kind = SyncEventAsyncExec
				x := add(ex, true, is)
				lin.pending = append(lin.pending, x)
				lin.prev = is
			case opCommit:
				issue := base
				issue.Kind, issue.Barrier = SyncEventAsyncIssue, ""
				is := add(issue, false, lin.prev)
				tr := base
				tr.Kind, tr.Barrier = SyncEventTrack, ""
				t := add(tr, true, append([]int{is, lin.track}, lin.pending...)...)
				up := base
				up.Kind, up.Arrivals = SyncEventAsyncUpdate, op.da
				u := add(up, true, t)
				g.bar[u] = op.bar
				opEvent[ri][oi] = u
				lin.track, lin.pending, lin.prev = t, nil, is
			case opWait:
				wi := base
				wi.Kind = SyncEventWaitIssue
				i := add(wi, false, lin.prev)
				wr := base
				wr.Kind = SyncEventWaitReturn
				ret := add(wr, false, i)
				g.bar[i], g.bar[ret] = op.bar, op.bar
				g.parity[i], g.ret[i] = op.parity, ret
				if op.parity < 0 {
					g.token[i] = opEvent[op.token.role][op.token.op]
				}
				lin.prev = ret
			case opBarSync:
				key := [2]int64{op.barID, int64(op.occ)}
				id, ok := g.bsync[key]
				if !ok {
					id = len(g.events)
					g.events = append(g.events, SyncEvent{Kind: SyncEventBarSync, Role: -1, Line: op.line, Opcode: op.opcode, Phase: int(op.occ)})
					g.succ = append(g.succ, nil)
					g.preds = append(g.preds, nil)
					g.bar = append(g.bar, "")
					g.token = append(g.token, -1)
					g.parity = append(g.parity, -1)
					g.ret = append(g.ret, -1)
					g.async = append(g.async, false)
					g.bsync[key], g.bsyncN[key], g.bsyncL[key] = id, op.barN, op.line
				} else if g.bsyncN[key] != op.barN {
					g.bsyncN[key] = -1
				}
				g.bsyncT[key] += len(sr.threads)
				if lin.prev >= 0 {
					g.edge(lin.prev, id)
				}
				role.Events = append(role.Events, id)
				lin.prev = id
			}
		}
		end[ri] = lin
		g.roles = append(g.roles, role)
	}
	return g
}

func (g *syncGraph) edge(a, b int) {
	for _, s := range g.succ[a] {
		if s == b {
			return
		}
	}
	g.succ[a] = append(g.succ[a], b)
	g.preds[b] = append(g.preds[b], a)
}

func (g *syncGraph) hasBarriers() bool {
	for i, b := range g.bar {
		if b != "" && g.events[i].Kind != SyncEventPhaseEnd {
			return true
		}
	}
	return false
}

// matchBarSync checks that each bar.sync occurrence has exactly the threads
// it names. The k-th execution of barrier i by each thread is taken to be
// one instance; a count mismatch falls outside that model.
func (g *syncGraph) matchBarSync(l SyncLaunch) *SyncWitness {
	keys := make([][2]int64, 0, len(g.bsync))
	for k := range g.bsync {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool { return g.bsync[keys[i]] < g.bsync[keys[j]] })
	for _, k := range keys {
		n, have := g.bsyncN[k], int64(g.bsyncT[k])
		if n < 0 || have != n {
			what := fmt.Sprintf("bar.sync %d", k[0])
			if k[0] == clusterBarID {
				what = "barrier.cluster.wait"
			} else if k[0] <= -1024 {
				what = fmt.Sprintf("shfl.sync of warp %d", -1024-k[0])
			} else if k[0] < 0 {
				what = fmt.Sprintf("bar.warp.sync of warp %d", -1-k[0])
			}
			return &SyncWitness{
				Check: SyncCheckSpecialize, Events: []int{g.bsync[k]}, Lines: []int{g.bsyncL[k]},
				Message: fmt.Sprintf("%s instance %d has %d participating threads, expected %d; barriers are matched by occurrence only", what, k[1], have, n),
			}
		}
	}
	return nil
}

// A lifetime is one initialization of an mbarrier.
type lifetime struct {
	name    string
	n       int64
	gen     int
	a, x    int64
	init    int
	inval   int
	phases  []*phase
	waiters map[int][]int // phase -> wait returns blocked on it
	waits   []int         // wait issues on this lifetime
	uses    []int         // updates and wait events, for the inval check
}

type phase struct {
	contrib []int
	end     int // phase end event, or -1 while open
}

func (lt *lifetime) phase(k int) *phase {
	for len(lt.phases) <= k {
		lt.phases = append(lt.phases, &phase{end: -1})
	}
	return lt.phases[k]
}

type simulation struct {
	g      *syncGraph
	pos    []int
	done   []bool
	indeg  []int
	lives  []*lifetime
	cur    map[string]*lifetime
	of     []*lifetime // the lifetime of each barrier event
	target []int       // a wait issue's target phase
	ready  []bool      // a wait return whose phase has completed
	order  int

	prio, async []int
	thread      [][]int // per role
	rr          int
}

func (s *simulation) reject(e int, format string, args ...any) *SyncWitness {
	w := &SyncWitness{Check: SyncCheckSimulate, Message: fmt.Sprintf(format, args...)}
	if e >= 0 {
		w.Events = []int{e}
		if l := s.g.events[e].Line; l > 0 {
			w.Lines = []int{l}
		}
	}
	return w
}

// run simulates one schedule to completion. It runs a wait return as soon as
// its phase completes, threads round-robin, and asynchronous effects only
// when no thread can proceed, so that threads run ahead of their copies.
func (s *simulation) run() *SyncWitness {
	g := s.g
	n := len(g.events)
	s.pos = make([]int, n)
	s.done = make([]bool, n)
	s.indeg = make([]int, n)
	s.of = make([]*lifetime, n)
	s.target = make([]int, n)
	s.ready = make([]bool, n)
	s.cur = make(map[string]*lifetime)
	s.thread = make([][]int, len(g.roles))
	for e := range g.events {
		s.indeg[e] = len(g.preds[e])
	}
	for e := range g.events {
		if s.indeg[e] == 0 {
			s.enqueue(e)
		}
	}
	for {
		e := s.next()
		if e < 0 {
			break
		}
		if w := s.exec(e); w != nil {
			return w
		}
	}
	for e := 0; e < len(g.events); e++ {
		if !s.done[e] && g.events[e].Kind == SyncEventWaitReturn {
			issue := g.preds[e][0]
			w := s.reject(issue, "deadlock: wait on %s for phase %d never returns", g.bar[issue], s.target[issue])
			for f := 0; f < len(g.events); f++ {
				if !s.done[f] && g.events[f].Kind == SyncEventWaitReturn && f != e {
					w.Events = append(w.Events, g.preds[f][0])
					w.Lines = append(w.Lines, g.events[f].Line)
				}
			}
			return w
		}
	}
	for e := range g.events {
		if !s.done[e] {
			return s.reject(e, "deadlock: event never runs")
		}
	}
	return nil
}

func (s *simulation) enqueue(e int) {
	g := s.g
	ev := g.events[e]
	switch {
	case ev.Kind == SyncEventWaitReturn:
		if s.ready[e] {
			s.prio = append(s.prio, e)
		}
	case ev.Role < 0 || ev.Kind == SyncEventTrack:
		s.prio = append(s.prio, e)
	case g.async[e]:
		s.async = append(s.async, e)
	default:
		s.thread[ev.Role] = append(s.thread[ev.Role], e)
	}
}

func (s *simulation) next() int {
	pop := func(q *[]int) int {
		e := (*q)[0]
		*q = (*q)[1:]
		return e
	}
	if len(s.prio) > 0 {
		return pop(&s.prio)
	}
	for i := 0; i < len(s.thread); i++ {
		r := (s.rr + i) % len(s.thread)
		if len(s.thread[r]) > 0 {
			s.rr = r + 1
			return pop(&s.thread[r])
		}
	}
	if len(s.async) > 0 {
		return pop(&s.async)
	}
	return -1
}

func (s *simulation) exec(e int) *SyncWitness {
	g := s.g
	ev := &g.events[e]
	s.pos[e] = s.order
	s.order++
	switch ev.Kind {
	case SyncEventInit:
		if lt := s.cur[g.bar[e]]; lt != nil && lt.inval < 0 {
			return s.reject(e, "%s initialized again without mbarrier.inval", g.bar[e])
		}
		name := g.bar[e]
		count := 0
		for _, lt := range s.lives {
			if strings.SplitN(lt.name, "#", 2)[0] == name {
				count++
			}
		}
		if count > 0 {
			name = fmt.Sprintf("%s#%d", name, count)
		}
		lt := &lifetime{name: name, n: ev.Arrivals, a: ev.Arrivals, init: e, inval: -1, waiters: make(map[int][]int)}
		s.lives = append(s.lives, lt)
		s.cur[g.bar[e]] = lt
		s.of[e] = lt
		ev.Barrier = name
	case SyncEventInval, SyncEventUpdate, SyncEventAsyncUpdate, SyncEventWaitIssue:
		lt := s.cur[g.bar[e]]
		if lt == nil || lt.inval >= 0 {
			return s.reject(e, "%s used before mbarrier.init or after mbarrier.inval", g.bar[e])
		}
		s.of[e] = lt
		ev.Barrier = lt.name
		switch ev.Kind {
		case SyncEventInval:
			lt.inval = e
		case SyncEventWaitIssue:
			lt.waits = append(lt.waits, e)
			lt.uses = append(lt.uses, e)
			ret := g.ret[e]
			var k int
			if p := g.parity[e]; p >= 0 {
				k = lt.gen
				if p != lt.gen%2 {
					k = lt.gen - 1
				}
			} else {
				tok := g.token[e]
				if s.of[tok] != lt {
					return s.reject(e, "state token from line %d belongs to another initialization of %s", g.events[tok].Line, g.bar[e])
				}
				k = g.events[tok].Phase
				if lt.gen >= k+2 {
					return s.reject(e, "state token from line %d expired: %s is at phase %d", g.events[tok].Line, lt.name, lt.gen)
				}
			}
			s.target[e] = k
			ev.Phase = k
			g.events[ret].Phase, g.events[ret].Barrier = k, lt.name
			s.of[ret] = lt
			lt.uses = append(lt.uses, ret)
			if k < lt.gen {
				s.ready[ret] = true
			} else {
				lt.waiters[k] = append(lt.waiters[k], ret)
			}
		default:
			lt.uses = append(lt.uses, e)
			ph := lt.phase(lt.gen)
			ph.contrib = append(ph.contrib, e)
			ev.Phase = lt.gen
			lt.a += ev.Arrivals
			lt.x += ev.Bytes
			if lt.a < 0 || lt.a == 0 && lt.x < 0 {
				return s.reject(e, "%s phase %d counters reach (%d, %d)", lt.name, lt.gen, lt.a, lt.x)
			}
			if lt.x > maxMBarrierCount || lt.x < -maxMBarrierCount {
				return s.reject(e, "%s phase %d transaction count %d exceeds %d", lt.name, lt.gen, lt.x, maxMBarrierCount)
			}
			if lt.a == 0 && lt.x == 0 {
				s.complete(lt, e)
			}
		}
	}
	s.done[e] = true
	for _, f := range g.succ[e] {
		s.indeg[f]--
		if s.indeg[f] == 0 {
			s.enqueue(f)
		}
	}
	return nil
}

// complete ends the current phase of lt at update u.
func (s *simulation) complete(lt *lifetime, u int) {
	g := s.g
	k := lt.gen
	ph := lt.phase(k)
	end := len(g.events)
	g.events = append(g.events, SyncEvent{Kind: SyncEventPhaseEnd, Role: -1, Barrier: lt.name, Phase: k})
	g.succ = append(g.succ, nil)
	g.preds = append(g.preds, nil)
	g.bar = append(g.bar, "")
	g.token = append(g.token, -1)
	g.parity = append(g.parity, -1)
	g.ret = append(g.ret, -1)
	g.async = append(g.async, false)
	s.pos = append(s.pos, 0)
	s.done = append(s.done, false)
	s.indeg = append(s.indeg, 0)
	s.of = append(s.of, lt)
	s.target = append(s.target, 0)
	s.ready = append(s.ready, false)
	for _, c := range ph.contrib {
		g.edge(c, end)
	}
	ph.end = end
	lt.gen++
	lt.a, lt.x = lt.n, 0
	// The end follows u in the trace.
	s.pos[end] = s.order
	s.order++
	s.done[end] = true
	for _, ret := range lt.waiters[k] {
		s.ready[ret] = true
		if s.indeg[ret] == 0 {
			s.enqueue(ret)
		}
	}
	delete(lt.waiters, k)
	// Waits issued earlier for this phase that are already ready get
	// their edge when issued below; here every wait targeting k does.
	for _, w := range lt.waits {
		if s.target[w] == k {
			g.edge(end, g.ret[w])
		}
	}
}

type checker struct {
	r   *SyncResult
	sim *simulation
}

func (r *SyncResult) reach(a, b int) bool {
	if a == b || r.pos[a] >= r.pos[b] {
		return false
	}
	r.gen++
	limit := r.pos[b]
	stack := []int{a}
	r.mark[a] = r.gen
	for len(stack) > 0 {
		v := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		for _, s := range r.succ[v] {
			if s == b {
				return true
			}
			if r.mark[s] != r.gen && r.pos[s] < limit {
				r.mark[s] = r.gen
				stack = append(stack, s)
			}
		}
	}
	return false
}

func (c *checker) witness(check SyncCheck, events []int, format string, args ...any) *SyncWitness {
	w := &SyncWitness{Check: check, Events: events, Message: fmt.Sprintf(format, args...)}
	for _, e := range events {
		if l := c.r.Events[e].Line; l > 0 {
			w.Lines = append(w.Lines, l)
		}
	}
	return w
}

func (c *checker) line(e int) int { return c.r.Events[e].Line }

func (c *checker) run() *SyncWitness {
	// The wait added the end-to-return edge only when its phase completed
	// after it issued; add the remaining ones for waits issued later.
	for _, lt := range c.sim.lives {
		for _, w := range lt.waits {
			if k := c.sim.target[w]; k >= 0 && k < len(lt.phases) && lt.phases[k].end >= 0 {
				c.sim.g.edge(lt.phases[k].end, c.sim.g.ret[w])
			}
		}
	}
	c.r.succ = c.sim.g.succ
	for _, lt := range c.sim.lives {
		if w := c.lifetime(lt); w != nil {
			return w
		}
	}
	return nil
}

func (c *checker) lifetime(lt *lifetime) *SyncWitness {
	r := c.r
	// Initialization and invalidation.
	for _, e := range lt.uses {
		if r.Events[e].Kind == SyncEventWaitReturn {
			continue
		}
		if !r.reach(lt.init, e) {
			return c.witness(SyncCheckInit, []int{lt.init, e}, "%s at line %d is not ordered after mbarrier.init of %s at line %d", r.Events[e].Kind, c.line(e), lt.name, c.line(lt.init))
		}
	}
	if lt.inval >= 0 {
		for _, e := range lt.uses {
			if e != lt.inval && !r.reach(e, lt.inval) {
				return c.witness(SyncCheckInval, []int{e, lt.inval}, "%s at line %d is not ordered before mbarrier.inval of %s at line %d", r.Events[e].Kind, c.line(e), lt.name, c.line(lt.inval))
			}
		}
	}
	waits := make(map[int][]int)
	for _, w := range lt.waits {
		waits[c.sim.target[w]] = append(waits[c.sim.target[w]], w)
	}
	if w := c.waits(lt, -1, waits[-1]); w != nil {
		return w
	}
	for k, ph := range lt.phases {
		// Separation: every update of phase k-1 precedes every update of k.
		if k > 0 {
			prev := lt.phases[k-1]
			for _, e := range ph.contrib {
				if r.reach(prev.end, e) {
					continue
				}
				for _, d := range prev.contrib {
					if !r.reach(d, e) {
						return c.witness(SyncCheckSeparation, []int{d, e}, "update at line %d of %s phase %d is not ordered before update at line %d of phase %d", c.line(d), lt.name, k-1, c.line(e), k)
					}
				}
			}
		}
		if w := c.waits(lt, k, waits[k]); w != nil {
			return w
		}
		if w := c.completion(lt, k); w != nil {
			return w
		}
	}
	return nil
}

// waits checks the parity and state waits that target phase k.
func (c *checker) waits(lt *lifetime, k int, ws []int) *SyncWitness {
	r := c.r
	var next *phase
	if k+1 < len(lt.phases) && lt.phases[k+1].end >= 0 {
		next = lt.phases[k+1]
	}
	for _, w := range ws {
		g := c.sim.g
		if g.parity[w] < 0 {
			// A state wait: its return must precede the next phase.
			if next != nil && !c.precedesSome(g.ret[w], next.contrib) {
				return c.witness(SyncCheckWait, append([]int{w}, next.contrib...), "state wait at line %d on %s phase %d can return after phase %d completes", c.line(w), lt.name, k, k+1)
			}
			continue
		}
		if k > 0 {
			prev := lt.phases[k-1]
			if !r.reach(prev.end, w) {
				for _, d := range prev.contrib {
					if !r.reach(d, w) {
						return c.witness(SyncCheckWait, []int{d, w}, "wait at line %d with parity %d targets %s phase %d but can issue before update at line %d of phase %d", c.line(w), g.parity[w], lt.name, k, c.line(d), k-1)
					}
				}
			}
		}
		if next != nil && !c.precedesSome(w, next.contrib) {
			return c.witness(SyncCheckWait, append([]int{w}, next.contrib...), "wait at line %d with parity %d targets %s phase %d but can issue after phase %d completes", c.line(w), g.parity[w], lt.name, k, k+1)
		}
	}
	return nil
}

func (c *checker) precedesSome(e int, set []int) bool {
	for _, d := range set {
		if c.r.reach(e, d) {
			return true
		}
	}
	return false
}

// completion checks that no ideal of phase k's updates other than all of
// them, for a phase that completes, reaches state (0, 0) or below in
// lexicographic order, and that no ideal leaves the counter bounds.
func (c *checker) completion(lt *lifetime, k int) *SyncWitness {
	r := c.r
	ph := lt.phases[k]
	cs := ph.contrib
	if len(cs) == 0 {
		return nil
	}
	before := func(i, j int) bool { return r.reach(cs[i], cs[j]) }
	n := len(cs)
	reach := make([][]bool, n)
	for i := range reach {
		reach[i] = make([]bool, n)
		for j := range reach[i] {
			reach[i][j] = i != j && before(i, j)
		}
	}
	da := make([]int64, n)
	dx := make([]int64, n)
	for i, e := range cs {
		da[i], dx[i] = r.Events[e].Arrivals, r.Events[e].Bytes
	}
	closed := ph.end >= 0
	res := minState(lt.n, reach, da, dx, closed)
	if res.found && !res.positive {
		var events []int
		for i, in := range res.ideal {
			if in {
				events = append(events, cs[i])
			}
		}
		what := "can complete before all its updates"
		if !closed {
			what = "never completes in the reference trace but can complete"
		}
		if res.a != 0 || res.x != 0 {
			what = "can reach a counter state below (0, 0)"
		}
		return c.witness(SyncCheckCompletion, events, "%s phase %d %s: after only the updates at lines %v the counters are (%d, %d)", lt.name, k, what, linesOf(r, events), res.a, res.x)
	}
	for _, sign := range []int64{1, -1} {
		w := make([]int64, n)
		for i := range w {
			w[i] = -sign * dx[i]
		}
		sum, ideal := minIdeal(reach, w, -1)
		if x := -sum; x > maxMBarrierCount {
			var events []int
			for i, in := range ideal {
				if in {
					events = append(events, cs[i])
				}
			}
			return c.witness(SyncCheckCounter, events, "%s phase %d transaction count can reach %d after the updates at lines %v", lt.name, k, sign*x, linesOf(r, events))
		}
	}
	return nil
}

func linesOf(r *SyncResult, events []int) []int {
	var out []int
	for _, e := range events {
		out = append(out, r.Events[e].Line)
	}
	return out
}

type stateResult struct {
	found    bool // some ideal was considered
	positive bool // every considered ideal is above (0, 0)
	ideal    []bool
	a, x     int64
}

// minState finds the ideal of lexicographically least state (n, 0) + sum of
// (da, dx): over proper ideals when closed, over all ideals otherwise.
// reach[i][j] reports that update i precedes update j.
func minState(n0 int64, reach [][]bool, da, dx []int64, closed bool) stateResult {
	n := len(da)
	var t int64
	for _, x := range dx {
		if x < 0 {
			t -= x
		} else {
			t += x
		}
	}
	m := t + 1
	w := make([]int64, n)
	for i := range w {
		w[i] = m*da[i] + dx[i]
	}
	best := stateResult{positive: true}
	try := func(excl int) {
		sum, ideal := minIdeal(reach, w, excl)
		f := m*n0 + sum
		if !best.found || f < m*best.a+best.x {
			var a, x int64 = n0, 0
			for i, in := range ideal {
				if in {
					a += da[i]
					x += dx[i]
				}
			}
			best = stateResult{found: true, positive: f > 0, ideal: ideal, a: a, x: x}
		}
	}
	if !closed {
		try(-1)
		return best
	}
	// Every proper ideal omits some maximal update.
	for i := 0; i < n; i++ {
		maximal := true
		for j := 0; j < n; j++ {
			if reach[i][j] {
				maximal = false
				break
			}
		}
		if maximal {
			try(i)
		}
	}
	return best
}

// minIdeal returns the least sum of w over ideals of the order reach that
// exclude excl (when excl >= 0), and one such ideal, by a minimum cut of the
// closure network: source side is the ideal.
func minIdeal(reach [][]bool, w []int64, excl int) (int64, []bool) {
	n := len(w)
	s, t := n, n+1
	var inf int64 = 1
	for _, x := range w {
		if x < 0 {
			inf -= x
		} else {
			inf += x
		}
	}
	f := newFlow(n + 2)
	var neg int64
	for i, x := range w {
		if x < 0 {
			f.add(s, i, -x)
			neg -= x
		} else if x > 0 {
			f.add(i, t, x)
		}
	}
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			if reach[i][j] {
				// j in the ideal requires i in it.
				f.add(j, i, inf)
			}
		}
	}
	if excl >= 0 {
		f.add(excl, t, inf)
	}
	cut := f.maxflow(s, t)
	side := f.sourceSide(s)
	ideal := make([]bool, n)
	for i := range ideal {
		ideal[i] = side[i]
	}
	return cut - neg, ideal
}

type flowEdge struct {
	to  int
	cap int64
}

type flow struct {
	edges []flowEdge
	adj   [][]int
	level []int
	iter  []int
}

func newFlow(n int) *flow {
	return &flow{adj: make([][]int, n), level: make([]int, n), iter: make([]int, n)}
}

func (f *flow) add(a, b int, c int64) {
	f.adj[a] = append(f.adj[a], len(f.edges))
	f.edges = append(f.edges, flowEdge{b, c})
	f.adj[b] = append(f.adj[b], len(f.edges))
	f.edges = append(f.edges, flowEdge{a, 0})
}

func (f *flow) bfs(s int) {
	for i := range f.level {
		f.level[i] = -1
	}
	f.level[s] = 0
	q := []int{s}
	for len(q) > 0 {
		v := q[0]
		q = q[1:]
		for _, ei := range f.adj[v] {
			e := f.edges[ei]
			if e.cap > 0 && f.level[e.to] < 0 {
				f.level[e.to] = f.level[v] + 1
				q = append(q, e.to)
			}
		}
	}
}

func (f *flow) dfs(v, t int, up int64) int64 {
	if v == t {
		return up
	}
	for ; f.iter[v] < len(f.adj[v]); f.iter[v]++ {
		ei := f.adj[v][f.iter[v]]
		e := f.edges[ei]
		if e.cap > 0 && f.level[v] < f.level[e.to] {
			d := f.dfs(e.to, t, min(up, e.cap))
			if d > 0 {
				f.edges[ei].cap -= d
				f.edges[ei^1].cap += d
				return d
			}
		}
	}
	return 0
}

func (f *flow) maxflow(s, t int) int64 {
	var total int64
	for {
		f.bfs(s)
		if f.level[t] < 0 {
			return total
		}
		for i := range f.iter {
			f.iter[i] = 0
		}
		for {
			d := f.dfs(s, t, 1<<62)
			if d == 0 {
				break
			}
			total += d
		}
	}
}

func (f *flow) sourceSide(s int) []bool {
	f.bfs(s)
	side := make([]bool, len(f.level))
	for i, l := range f.level {
		side[i] = l >= 0
	}
	return side
}

// unmodelledForm returns the first instruction of k whose mbarrier form
// CheckSync does not model, and why.
func unmodelledForm(k *ptx.Kernel) (ptx.Instruction, string) {
	for _, inst := range k.Instructions {
		op := inst.Opcode
		switch {
		case strings.HasPrefix(op, "mbarrier.check_layout"):
			return inst, "barrier layout checks are outside the model"
		case strings.Contains(op, ".layout::") && !strings.Contains(op, ".layout::v0"):
			return inst, "barrier layouts other than v0 are outside the model"
		case strings.Contains(op, ".phase_type::"):
			return inst, "phase_type waits are outside the model"
		case strings.Contains(op, "mbarrier::report::"):
			return inst, "bulk copy reports are outside the model"
		}
	}
	return ptx.Instruction{}, ""
}
