package cudakvdev

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"slices"
	"strings"
	"testing"
)

// This file is an explicit-state model checker for Region. Actors run
// programs of operations: Region methods, and harness operations that stand
// in for the KV-store and attention kernels around them. The checker runs
// Region's own code, on a memory that stops at every access, and explores
// every interleaving of the actors' accesses, deduplicating states.
//
// In weak mode, a plain (relaxed) store waits in its actor's buffer and may
// become visible at any later point, in any order across locations; a
// release store, an atomic, or a barrier first makes every earlier store of
// its actor visible. KV data is read through a separate async-proxy view,
// as by TMA: a store reaches that view only if its actor executed
// fence.proxy.async after it and then released. Region's own accesses are
// all release stores, acquire loads and acq_rel atomics, as on the device.

// accessKind is the kind of a memory access.
type accessKind uint8

const (
	accLoad         accessKind = iota // ld.acquire
	accStore                          // st.release
	accStoreRelaxed                   // st (generic proxy, weak)
	accAdd                            // atom.add
	accCAS                            // atom.cas
	accAnd                            // atom.and
	accOr                             // atom.or
	accFenceAsync                     // fence.proxy.async
	accLoadAsync                      // a read through the async proxy (TMA)
)

type access struct {
	kind accessKind
	i    int
	a, b uint64
}

type stopAt struct{ acc access }

// replayMemory replays an operation's earlier accesses from hist and stops
// at the first new one, so an operation can be resumed by running it again
// from the start.
type replayMemory struct {
	hist []uint64
	n    int
}

func (m *replayMemory) next(a access) uint64 {
	if m.n < len(m.hist) {
		v := m.hist[m.n]
		m.n++
		return v
	}
	panic(stopAt{a})
}

func (m *replayMemory) load(i int) uint64          { return m.next(access{kind: accLoad, i: i}) }
func (m *replayMemory) store(i int, v uint64)      { m.next(access{kind: accStore, i: i, a: v}) }
func (m *replayMemory) add(i int, d uint64) uint64 { return m.next(access{kind: accAdd, i: i, a: d}) }
func (m *replayMemory) cas(i int, old, new uint64) bool {
	return m.next(access{kind: accCAS, i: i, a: old, b: new}) == 1
}
func (m *replayMemory) and(i int, v uint64) uint64 { return m.next(access{kind: accAnd, i: i, a: v}) }
func (m *replayMemory) or(i int, v uint64) uint64  { return m.next(access{kind: accOr, i: i, a: v}) }
func (m *replayMemory) storeRelaxed(i int, v uint64) {
	m.next(access{kind: accStoreRelaxed, i: i, a: v})
}
func (m *replayMemory) fenceAsync()            { m.next(access{kind: accFenceAsync}) }
func (m *replayMemory) loadAsync(i int) uint64 { return m.next(access{kind: accLoadAsync, i: i}) }

// An op is one operation of an actor's program. It reads and writes memory
// only through m, may read the actor's locals, and returns the actor's new
// locals. A non-nil error is a violation. A nil op is a barrier.
type op struct {
	name string
	run  func(c Config, m *replayMemory, locals []uint64) ([]uint64, error)
}

var barrier = op{name: "barrier"}

type pending struct {
	i      int
	v      uint64
	fenced bool // a fence.proxy.async followed it
}

type actorState struct {
	pc     int
	hist   []uint64
	locals []uint64
	buf    []pending // stores not yet visible to other actors
	vis    []pending // stores visible to other actors but not yet fenced for the async proxy
	proxy  []pending // fenced stores, visible to the async proxy at the next release
}

type world struct {
	w      []uint64 // the region's words, then the harness's words
	async  []uint64 // what the async proxy reads
	actors []actorState
}

func (x *world) clone() *world {
	y := &world{w: slices.Clone(x.w), async: slices.Clone(x.async), actors: slices.Clone(x.actors)}
	for i := range y.actors {
		a := &y.actors[i]
		a.hist = slices.Clone(a.hist)
		a.locals = slices.Clone(a.locals)
		a.buf = slices.Clone(a.buf)
		a.vis = slices.Clone(a.vis)
		a.proxy = slices.Clone(a.proxy)
	}
	return y
}

func (x *world) key() [32]byte {
	var b []byte
	put := func(v uint64) { b = binary.LittleEndian.AppendUint64(b, v) }
	for _, v := range x.w {
		put(v)
	}
	for _, v := range x.async {
		put(v)
	}
	for _, a := range x.actors {
		put(uint64(a.pc))
		for _, s := range [][]uint64{a.hist, a.locals} {
			put(uint64(len(s)))
			for _, v := range s {
				put(v)
			}
		}
		for _, s := range [][]pending{a.buf, a.vis, a.proxy} {
			put(uint64(len(s)))
			for _, p := range s {
				put(uint64(p.i))
				put(p.v)
				if p.fenced {
					put(1)
				} else {
					put(0)
				}
			}
		}
	}
	return sha256.Sum256(b)
}

// release makes every buffered store of actor a visible, and its fenced
// stores visible to the async proxy.
func (x *world) release(a int) {
	s := &x.actors[a]
	for _, p := range s.buf {
		x.w[p.i] = p.v
		if p.fenced {
			s.proxy = append(s.proxy, p)
		} else {
			s.vis = append(s.vis, p)
		}
	}
	s.buf = s.buf[:0]
	for _, p := range s.proxy {
		x.async[p.i] = p.v
	}
	s.proxy = s.proxy[:0]
}

// perform executes acc for actor a and returns its result.
func (x *world) perform(a int, acc access, weak bool) uint64 {
	s := &x.actors[a]
	switch acc.kind {
	case accLoad:
		for j := len(s.buf) - 1; j >= 0; j-- {
			if s.buf[j].i == acc.i {
				return s.buf[j].v
			}
		}
		return x.w[acc.i]
	case accLoadAsync:
		if !weak {
			return x.w[acc.i]
		}
		return x.async[acc.i]
	case accStoreRelaxed:
		if !weak {
			x.w[acc.i] = acc.a
			x.async[acc.i] = acc.a
			return 0
		}
		s.buf = append(s.buf, pending{i: acc.i, v: acc.a})
		return 0
	case accFenceAsync:
		for j := range s.buf {
			s.buf[j].fenced = true
		}
		s.proxy = append(s.proxy, s.vis...)
		s.vis = s.vis[:0]
		return 0
	}
	x.release(a)
	old := x.w[acc.i]
	switch acc.kind {
	case accStore:
		x.w[acc.i] = acc.a
	case accAdd:
		x.w[acc.i] = old + acc.a
	case accCAS:
		if old != acc.a {
			return 0
		}
		x.w[acc.i] = acc.b
		return 1
	case accAnd:
		x.w[acc.i] = old & acc.a
	case accOr:
		x.w[acc.i] = old | acc.a
	}
	x.async[acc.i] = x.w[acc.i]
	return old
}

// exploration is one model-checking run.
type exploration struct {
	c        Config
	programs [][]op
	async    []bool // actors that take no part in barriers, such as a request-ingestion warp in Design C
	weak     bool
	extra    int                    // harness words after the region's
	final    func(w []uint64) error // checks a terminal state
	maxOps   int                    // accesses after which an op is taken not to terminate
	seen     map[[32]byte]bool
	states   int
	terminal int
}

// resume runs actor a's current op until its next new access and reports
// that access, or the op's completion.
func (e *exploration) resume(x *world, a int) (acc access, done bool, locals []uint64, err error) {
	s := &x.actors[a]
	o := e.programs[a][s.pc]
	m := &replayMemory{hist: s.hist}
	defer func() {
		if r := recover(); r != nil {
			st, ok := r.(stopAt)
			if !ok {
				panic(r)
			}
			acc, done = st.acc, false
		}
	}()
	locals, err = o.run(e.c, m, slices.Clone(s.locals))
	return access{}, true, locals, err
}

// settle completes actor a's ops that need no further access, and releases
// barriers every actor has reached.
func (e *exploration) settle(x *world) error {
	for {
		progress := false
		for a := range x.actors {
			s := &x.actors[a]
			if s.pc >= len(e.programs[a]) || e.programs[a][s.pc].run == nil {
				continue
			}
			_, done, locals, err := e.resume(x, a)
			if !done {
				continue
			}
			if err != nil {
				return fmt.Errorf("actor %d %s: %w", a, e.programs[a][s.pc].name, err)
			}
			s.pc++
			s.hist = nil
			s.locals = locals
			progress = true
		}
		all, waiting := true, false
		for a := range x.actors {
			if s := x.actors[a]; !e.isAsync(a) && s.pc < len(e.programs[a]) {
				waiting = true
				if e.programs[a][s.pc].run != nil {
					all = false
				}
			}
		}
		if all && waiting {
			// Every live actor is at a barrier: a grid barrier releases and
			// acquires, so every store becomes visible.
			for a := range x.actors {
				if e.isAsync(a) {
					continue
				}
				x.release(a)
				if s := &x.actors[a]; s.pc < len(e.programs[a]) {
					s.pc++
				}
			}
			progress = true
		}
		if !progress {
			return nil
		}
	}
}

func (e *exploration) isAsync(a int) bool { return a < len(e.async) && e.async[a] }

func (e *exploration) run() error {
	x := &world{
		async:  make([]uint64, e.c.Words()+e.extra),
		actors: make([]actorState, len(e.programs)),
	}
	w, err := e.c.Init()
	if err != nil {
		return err
	}
	x.w = append(w, make([]uint64, e.extra)...)
	copy(x.async, x.w)
	e.seen = make(map[[32]byte]bool)
	if e.maxOps == 0 {
		e.maxOps = 400
	}
	if err := e.settle(x); err != nil {
		return err
	}
	return e.dfs(x, nil)
}

func (e *exploration) dfs(x *world, trace []string) error {
	k := x.key()
	if e.seen[k] {
		return nil
	}
	e.seen[k] = true
	e.states++
	moved := false
	for a := range x.actors {
		s := x.actors[a]
		if s.pc >= len(e.programs[a]) || e.programs[a][s.pc].run == nil {
			continue
		}
		acc, done, _, _ := e.resume(x, a)
		if done {
			continue // settle already completed it; cannot happen
		}
		if len(s.hist) >= e.maxOps {
			return fmt.Errorf("actor %d %s: no progress after %d accesses\n%s", a, e.programs[a][s.pc].name, e.maxOps, strings.Join(trace, "\n"))
		}
		moved = true
		y := x.clone()
		v := y.perform(a, acc, e.weak)
		y.actors[a].hist = append(y.actors[a].hist, v)
		step := fmt.Sprintf("actor %d %s: access %d kind %d word %d -> %#x", a, e.programs[a][s.pc].name, len(s.hist), acc.kind, acc.i, v)
		if err := e.settle(y); err != nil {
			return fmt.Errorf("%w\n%s", err, strings.Join(append(trace, step), "\n"))
		}
		if err := e.dfs(y, append(trace, step)); err != nil {
			return err
		}
	}
	if e.weak {
		for a := range x.actors {
			for j, p := range x.actors[a].buf {
				if slices.ContainsFunc(x.actors[a].buf[:j], func(q pending) bool { return q.i == p.i }) {
					continue // stores to one location become visible in order
				}
				moved = true
				y := x.clone()
				s := &y.actors[a]
				y.w[p.i] = p.v
				if p.fenced {
					s.proxy = append(s.proxy, p)
				} else {
					s.vis = append(s.vis, p)
				}
				s.buf = slices.Delete(s.buf, j, j+1)
				step := fmt.Sprintf("actor %d: store to word %d becomes visible", a, p.i)
				if err := e.dfs(y, append(trace, step)); err != nil {
					return err
				}
			}
		}
	}
	if !moved {
		e.terminal++
		for a := range x.actors {
			if s := x.actors[a]; s.pc < len(e.programs[a]) {
				return fmt.Errorf("deadlock: actor %d stuck at %s\n%s", a, e.programs[a][s.pc].name, strings.Join(trace, "\n"))
			}
			x.release(a)
		}
		if err := e.final(x.w); err != nil {
			return fmt.Errorf("final state: %w\n%s", err, strings.Join(trace, "\n"))
		}
	}
	return nil
}

// Harness operations. The harness words follow the region's: kv[p], the
// KV data of page p, then ready[q], a flag the writer of sequence q raises
// after its KV stores, standing in for its arrival at the step barrier.
func kvWord(c Config, p uint32) int     { return c.Words() + int(p) }
func readyWord(c Config, q int) int     { return c.Words() + c.Pages + q }
func harnessWords(c Config) int         { return c.Pages + c.MaxSeqs }
func region(c Config, m memory) *Region { return &Region{c: c, m: m} }

// kvData is the KV data written for entry e: distinct for each page and
// generation, and never the zero of unwritten memory.
func kvData(e Entry) uint64 { return uint64(e) | 1<<63 }

func admit(q int) op {
	return op{fmt.Sprintf("admit(%d)", q), func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		region(c, m).Admit(q)
		return l, nil
	}}
}

func appendTok(q int, tok uint32) op {
	return op{fmt.Sprintf("append(%d, %d)", q, tok), func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		region(c, m).Append(q, tok) // pressure is a legal outcome
		return l, nil
	}}
}

// lookup looks up toks for q and checks that each page it took holds the
// tokens it was looked up for. A page q holds cannot be evicted, so its key
// is stable once taken.
func lookup(q int, toks ...uint32) op {
	return op{fmt.Sprintf("lookup(%d, %v)", q, toks), func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		r := region(c, m)
		n, err := r.Lookup(q, toks)
		if err != nil {
			return l, err
		}
		parent := Entry(EmptyEntry)
		for i := range n {
			e := Entry(r.load(c.tablesOff() + q*c.MaxSeqPages + i))
			if want, got := c.packKey(parent, toks[i*c.PageTokens:(i+1)*c.PageTokens]), r.key(int(e.Page())); !slices.Equal(got, want) {
				return l, fmt.Errorf("lookup took page %d with key %#x for key %#x", e.Page(), got, want)
			}
			parent = e
		}
		return l, nil
	}}
}

func finish(q int) op {
	return op{fmt.Sprintf("finish(%d)", q), func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		region(c, m).Finish(q)
		return l, nil
	}}
}

func endStep() op {
	return op{"end step", func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		return l, region(c, m).EndStep()
	}}
}

// writeKV stores each page's entry as its KV data with ordinary stores,
// then executes fence.proxy.async, as the RoPE-store kernel must before its
// stores are read by TMA (lane 100 §4.3, item 4).
func writeKV(q int, fence bool) op {
	return op{fmt.Sprintf("writeKV(%d)", q), func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		t, _ := region(c, m).Table(q)
		for _, e := range t {
			m.storeRelaxed(kvWord(c, e.Page()), kvData(e))
		}
		if fence {
			m.fenceAsync()
		}
		return l, nil
	}}
}

// publish raises ready[q], with a release store or, if !release, a plain
// one (§4.3, item 3).
func publish(q int, release bool) op {
	return op{fmt.Sprintf("publish(%d)", q), func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		if release {
			m.store(readyWord(c, q), 1)
		} else {
			m.storeRelaxed(readyWord(c, q), 1)
		}
		return l, nil
	}}
}

// attend reads q's KV through the async proxy once ready[q] is raised,
// and checks that it has q's pages' data.
func attend(q, pages int) op {
	return op{fmt.Sprintf("attend(%d)", q), func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		if m.load(readyWord(c, q)) == 0 {
			return l, nil
		}
		t, _ := region(c, m).Table(q)
		if len(t) != pages {
			return l, fmt.Errorf("ready sequence %d has %d pages, want %d", q, len(t), pages)
		}
		for i, e := range t {
			if v := m.loadAsync(kvWord(c, e.Page())); v != kvData(e) {
				return l, fmt.Errorf("sequence %d page %d: async proxy reads %#x, want %#x", q, i, v, kvData(e))
			}
		}
		return l, nil
	}}
}

// snapshot records q's table in the actor's locals; readSnapshot later
// checks that each page still holds the data written for that entry, as an
// attention kernel holding no reference does within the step.
func snapshot(q int) op {
	return op{fmt.Sprintf("snapshot(%d)", q), func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		t, _ := region(c, m).Table(q)
		l = l[:0]
		for _, e := range t {
			l = append(l, uint64(e))
		}
		return l, nil
	}}
}

func readSnapshot() op {
	return op{"readSnapshot", func(c Config, m *replayMemory, l []uint64) ([]uint64, error) {
		for _, e := range l {
			if v := m.load(kvWord(c, Entry(e).Page())); v != kvData(Entry(e)) {
				return l, fmt.Errorf("page %d reused within the step: reads %#x, want %#x", Entry(e).Page(), v, kvData(Entry(e)))
			}
		}
		return l, nil
	}}
}

// checkFinal decodes the region's words and checks the quiescent
// invariants.
func checkFinal(c Config, drained bool) func([]uint64) error {
	return func(w []uint64) error {
		s, err := Decode(c, w[:c.Words()])
		if err != nil {
			return err
		}
		if err := s.Check(); err != nil {
			return err
		}
		if drained {
			return s.Drained()
		}
		return nil
	}
}

// scenarios are the configurations explored. Each is small enough to explore
// exhaustively.
func scenarios(fence, release bool) []struct {
	name string
	e    exploration
} {
	pub := Config{Pages: 1, PageTokens: 1, MaxSeqs: 1, MaxSeqPages: 1, JournalLen: 8}
	limbo := Config{Pages: 1, PageTokens: 2, MaxSeqs: 3, MaxSeqPages: 1, JournalLen: 16}
	cache := Config{Pages: 1, PageTokens: 1, MaxSeqs: 3, MaxSeqPages: 1, JournalLen: 16}
	shr := Config{Pages: 2, PageTokens: 1, MaxSeqs: 2, MaxSeqPages: 2, JournalLen: 32}
	race := Config{Pages: 1, PageTokens: 1, MaxSeqs: 2, MaxSeqPages: 1, JournalLen: 16}
	return []struct {
		name string
		e    exploration
	}{
		{"publication", exploration{
			c: pub, extra: harnessWords(pub), final: checkFinal(pub, false),
			programs: [][]op{
				{admit(0), appendTok(0, 5), writeKV(0, fence), publish(0, release)},
				{attend(0, 1)},
			},
		}},
		// A partial page goes to limbo when its sequence finishes; it must
		// not be reused in the step, while a reader may still read it.
		{"limbo", exploration{
			c: limbo, extra: harnessWords(limbo), final: checkFinal(limbo, true),
			programs: [][]op{
				{admit(0), appendTok(0, 5), writeKV(0, true), barrier, barrier, finish(0), barrier, endStep()},
				{barrier, snapshot(0), barrier, readSnapshot(), barrier},
				{barrier, barrier, admit(2), appendTok(2, 7), writeKV(2, true), finish(2), barrier},
			},
		}},
		// The same for a full page, which is cached: it must not be
		// evicted in the step.
		{"cache", exploration{
			c: cache, extra: harnessWords(cache), final: checkFinal(cache, true),
			programs: [][]op{
				{admit(0), appendTok(0, 5), writeKV(0, true), barrier, barrier, finish(0), barrier, endStep()},
				{barrier, snapshot(0), barrier, readSnapshot(), barrier},
				{barrier, barrier, admit(2), appendTok(2, 7), writeKV(2, true), finish(2), barrier},
			},
		}},
		{"lookup and finish", exploration{
			c: shr, extra: harnessWords(shr), final: checkFinal(shr, true),
			programs: [][]op{
				{admit(0), appendTok(0, 5), appendTok(0, 6), finish(0), barrier, endStep()},
				{admit(1), lookup(1, 5, 6, 9), finish(1), barrier},
			},
		}},
		// A lookup of a page cached in an earlier step races its eviction
		// by an append.
		{"lookup and evict", exploration{
			c: cache, extra: harnessWords(cache), final: checkFinal(cache, true),
			programs: [][]op{
				{admit(0), appendTok(0, 5), finish(0), barrier, endStep(), barrier, admit(1), lookup(1, 5, 9), finish(1), barrier},
				{barrier, barrier, admit(2), appendTok(2, 7), finish(2), barrier},
			},
		}},
		// An ingestion actor outside the step barriers looks up a page
		// while it is cached, evicted, rewritten with other tokens, and
		// cached again: only the generation in the hash entry it read tells
		// it the page is no longer the one it compared.
		{"stale lookup", exploration{
			c: cache, extra: harnessWords(cache), final: checkFinal(cache, false),
			programs: [][]op{
				{admit(0), appendTok(0, 5), barrier, finish(0), barrier, endStep(), barrier},
				{barrier, barrier, barrier, admit(1), appendTok(1, 7), finish(1)},
				{admit(2), lookup(2, 5, 9)},
			},
			async: []bool{false, false, true},
		}},
		{"last page", exploration{
			c: race, extra: harnessWords(race), final: checkFinal(race, true),
			programs: [][]op{
				{admit(0), appendTok(0, 5), finish(0), barrier, endStep()},
				{admit(1), appendTok(1, 5), finish(1), barrier},
			},
		}},
	}
}

// TestExplore explores every interleaving of each scenario, in sequentially
// consistent and in weak mode, and reports the states explored.
func TestExplore(t *testing.T) {
	for _, weak := range []bool{false, true} {
		for _, sc := range scenarios(true, true) {
			name := sc.name + map[bool]string{false: "/sc", true: "/weak"}[weak]
			t.Run(name, func(t *testing.T) {
				e := sc.e
				e.weak = weak
				if err := e.run(); err != nil {
					t.Fatal(err)
				}
				t.Logf("%d states, %d terminal", e.states, e.terminal)
				if e.terminal == 0 {
					t.Fatal("no terminal state reached")
				}
			})
		}
	}
}

// TestExploreFenceMutants checks that weak mode finds a dropped
// fence.proxy.async and a dropped release on publication, and that
// sequentially consistent mode cannot: those are the bugs the emulator and
// the SC checker are blind to.
func TestExploreFenceMutants(t *testing.T) {
	tests := []struct {
		name           string
		fence, release bool
		want           string
	}{
		{"no fence.proxy.async", false, true, "async proxy reads"},
		{"no release", true, false, "async proxy reads"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			e := scenarios(tt.fence, tt.release)[0].e
			if err := e.run(); err != nil {
				t.Fatalf("SC mode found %v; it should not see fences", err)
			}
			e = scenarios(tt.fence, tt.release)[0].e
			e.weak = true
			err := e.run()
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("weak mode: %v, want %q", err, tt.want)
			}
			t.Logf("found after %d states: %s", e.states, firstLine(err))
		})
	}
}

func firstLine(err error) string {
	s, _, _ := strings.Cut(err.Error(), "\n")
	return s
}
