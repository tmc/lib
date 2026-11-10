package cudakvdev

import (
	"errors"
	"fmt"
	"math/bits"
	"slices"
)

// A Model is a sequential reference for the allocator, kept in Go values
// rather than packed words. It has the Region's semantics, including limbo,
// cached pages and CLOCK eviction, and picks pages as a Region run by one
// thread does, so it says nothing about which physical page a concurrent
// run uses.
type Model struct {
	c      Config
	bitmap []uint64 // pages free and not in limbo
	clock  []uint64 // CLOCK reference bits
	hand   int
	limbo  []uint32
	pages  []modelPage
	hash   map[string]Entry // the hashed page with each key
	seqs   map[int]*modelSeq
	step   uint32
}

type modelPage struct {
	state PageState
	gen   uint32
	ref   uint32 // for a cached page, the step it became cached
	key   []uint64
}

type modelSeq struct {
	state SeqState
	len   int
	table []Entry
}

// NewModel returns a model for c in its initial state.
func NewModel(c Config) (*Model, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	m := &Model{
		c:      c,
		bitmap: make([]uint64, c.bitmapLen()),
		clock:  make([]uint64, c.bitmapLen()),
		pages:  make([]modelPage, c.Pages),
		hash:   make(map[string]Entry),
		seqs:   make(map[int]*modelSeq),
	}
	for p := range c.Pages {
		m.bitmap[p/64] |= 1 << (p % 64)
	}
	return m, nil
}

func keyString(k []uint64) string { return fmt.Sprint(k) }

func (m *Model) seq(q int) (*modelSeq, error) {
	if q < 0 || q >= m.c.MaxSeqs {
		return nil, fmt.Errorf("sequence %d out of range [0, %d)", q, m.c.MaxSeqs)
	}
	s := m.seqs[q]
	if s == nil {
		s = &modelSeq{}
		m.seqs[q] = s
	}
	return s, nil
}

// Admit starts sequence q with no tokens.
func (m *Model) Admit(q int) error {
	s, err := m.seq(q)
	if err != nil {
		return err
	}
	if s.state == SeqActive {
		return fmt.Errorf("admit sequence %d: handle is active", q)
	}
	*s = modelSeq{state: SeqActive}
	return nil
}

// Append appends token tok to q.
func (m *Model) Append(q int, tok uint32) error {
	s, err := m.seq(q)
	if err != nil {
		return err
	}
	if s.state != SeqActive {
		return fmt.Errorf("append to sequence %d: handle is %v", q, s.state)
	}
	P := m.c.PageTokens
	if s.len%P == 0 {
		if len(s.table) >= m.c.MaxSeqPages {
			return fmt.Errorf("append to sequence %d: needs more than %d pages", q, m.c.MaxSeqPages)
		}
		parent := Entry(EmptyEntry)
		if n := len(s.table); n > 0 {
			parent = s.table[n-1]
			m.seal(parent)
		}
		p, ok := m.pick(q)
		if !ok {
			return ErrPressure
		}
		if err := m.alloc(q, p, m.pages[p].gen); err != nil {
			return err
		}
		m.pages[p].key = make([]uint64, m.c.keyWords())
		m.pages[p].key[0] = uint64(parent)
	}
	i := s.len % P
	m.pages[s.table[len(s.table)-1].Page()].key[1+i/2] |= uint64(tok) << (32 * (i % 2))
	s.len++
	return nil
}

// pick chooses the page Region.alloc would: the first free bit scanning
// from word q, or else the page CLOCK evicts, which it moves to the bitmap.
func (m *Model) pick(q int) (uint32, bool) {
	nw := len(m.bitmap)
	for i := range nw {
		wi := (q%nw + i) % nw
		if v := m.bitmap[wi]; v != 0 {
			return uint32(wi*64 + bits.TrailingZeros64(v)), true
		}
	}
	for range 2 * m.c.Pages {
		p := m.hand % m.c.Pages
		m.hand++
		pg := &m.pages[p]
		if pg.state != PageCached || pg.ref == m.step {
			continue
		}
		if bit := uint64(1) << (p % 64); m.clock[p/64]&bit != 0 {
			m.clock[p/64] &^= bit
			continue
		}
		if m.evict(uint32(p), pg.gen) == nil {
			return uint32(p), true
		}
	}
	return 0, false
}

func (m *Model) isFree(p uint32) bool { return m.bitmap[p/64]>>(p%64)&1 == 1 }

func (m *Model) alloc(q int, p, gen uint32) error {
	if int(p) >= m.c.Pages || !m.isFree(p) {
		return fmt.Errorf("alloc page %d: not in the bitmap", p)
	}
	pg := &m.pages[p]
	if pg.gen != gen {
		return fmt.Errorf("alloc page %d: gen %d, want %d", p, gen, pg.gen)
	}
	m.bitmap[p/64] &^= 1 << (p % 64)
	*pg = modelPage{state: PageOwned, gen: gen, ref: 1}
	m.seqs[q].table = append(m.seqs[q].table, makeEntry(p, gen))
	return nil
}

// evict moves cached page p at gen to the bitmap at the next generation.
func (m *Model) evict(p, gen uint32) error {
	if int(p) >= m.c.Pages {
		return fmt.Errorf("evict page %d: out of range", p)
	}
	pg := &m.pages[p]
	if pg.state != PageCached || pg.gen != gen || pg.ref == m.step {
		return fmt.Errorf("evict page %d gen %d: page is %v gen %d since step %d", p, gen, pg.state, pg.gen, pg.ref)
	}
	if pg.key != nil {
		delete(m.hash, keyString(pg.key))
	}
	*pg = modelPage{state: PageFree, gen: (gen + 1) & genMask}
	m.bitmap[p/64] |= 1 << (p % 64)
	return nil
}

// seal enters owned page e in the hash table unless its key is there.
func (m *Model) seal(e Entry) {
	pg := &m.pages[e.Page()]
	if pg.state != PageOwned {
		return
	}
	k := keyString(pg.key)
	if _, ok := m.hash[k]; ok {
		return
	}
	m.hash[k] = e
	pg.state = PageShared
}

// Lookup gives q, with no tokens yet, the hashed pages holding the longest
// whole-page prefix of toks that leaves at least one token, and reports how
// many it took.
func (m *Model) Lookup(q int, toks []uint32) (int, error) {
	s, err := m.seq(q)
	if err != nil {
		return 0, err
	}
	if s.state != SeqActive || s.len != 0 {
		return 0, fmt.Errorf("lookup into sequence %d: handle is %v with %d tokens", q, s.state, s.len)
	}
	P := m.c.PageTokens
	n := min((len(toks)-1)/P, m.c.MaxSeqPages)
	parent := Entry(EmptyEntry)
	hits := 0
	for ; hits < n; hits++ {
		e, ok := m.hash[keyString(m.c.packKey(parent, toks[hits*P:(hits+1)*P]))]
		if !ok {
			break
		}
		if err := m.ref(q, e); err != nil {
			return hits, err
		}
		parent = e
	}
	s.len = hits * P
	return hits, nil
}

func (m *Model) ref(q int, e Entry) error {
	if int(e.Page()) >= m.c.Pages {
		return fmt.Errorf("hit page %d: out of range", e.Page())
	}
	pg := &m.pages[e.Page()]
	switch {
	case pg.gen != e.Gen():
		return fmt.Errorf("hit page %d gen %d: page is gen %d", e.Page(), e.Gen(), pg.gen)
	case pg.state == PageCached:
		pg.ref = 0
	case pg.state != PageShared:
		return fmt.Errorf("hit page %d: page is %v", e.Page(), pg.state)
	}
	pg.state = PageShared
	pg.ref++
	p := e.Page()
	m.clock[p/64] |= 1 << (p % 64)
	m.seqs[q].table = append(m.seqs[q].table, e)
	return nil
}

// Finish enters q's last page in the hash table if it is full, drops every
// page q holds, and retires it.
func (m *Model) Finish(q int) error {
	s, err := m.seq(q)
	if err != nil {
		return err
	}
	if s.state != SeqActive {
		return fmt.Errorf("finish sequence %d: handle is %v", q, s.state)
	}
	if n := len(s.table); n > 0 && s.len%m.c.PageTokens == 0 {
		m.seal(s.table[n-1])
	}
	var errs []error
	for _, e := range s.table {
		errs = append(errs, m.drop(e))
	}
	*s = modelSeq{state: SeqRetired, len: s.len}
	return errors.Join(errs...)
}

func (m *Model) drop(e Entry) error {
	if int(e.Page()) >= m.c.Pages {
		return fmt.Errorf("drop page %d: out of range", e.Page())
	}
	pg := &m.pages[e.Page()]
	if pg.state != PageOwned && pg.state != PageShared || pg.gen != e.Gen() || pg.ref == 0 {
		return fmt.Errorf("drop page %d gen %d: page is %v gen %d ref %d", e.Page(), e.Gen(), pg.state, pg.gen, pg.ref)
	}
	pg.ref--
	switch {
	case pg.ref > 0:
	case pg.state == PageShared:
		pg.state, pg.ref = PageCached, m.step
	default:
		*pg = modelPage{state: PageFree, gen: (pg.gen + 1) & genMask}
		m.limbo = append(m.limbo, e.Page())
	}
	return nil
}

// EndStep returns the pages in limbo to the bitmap.
func (m *Model) EndStep() {
	for _, p := range m.limbo {
		m.bitmap[p/64] |= 1 << (p % 64)
	}
	m.limbo = m.limbo[:0]
	m.step++
}

// Free reports the number of pages in the bitmap.
func (m *Model) Free() int {
	n := 0
	for _, v := range m.bitmap {
		n += bits.OnesCount64(v)
	}
	return n
}

// Cached reports the number of cached pages.
func (m *Model) Cached() int {
	n := 0
	for _, pg := range m.pages {
		if pg.state == PageCached {
			n++
		}
	}
	return n
}

// Limbo reports the number of pages freed this step.
func (m *Model) Limbo() int { return len(m.limbo) }

// Ref reports page p's reference count.
func (m *Model) Ref(p uint32) uint32 {
	if m.pages[p].state == PageCached {
		return 0
	}
	return m.pages[p].ref
}

// Table returns q's page-table entries.
func (m *Model) Table(q int) []Entry {
	if s := m.seqs[q]; s != nil && s.state == SeqActive {
		return slices.Clone(s.table)
	}
	return nil
}

// Len reports q's token count.
func (m *Model) Len(q int) int {
	if s := m.seqs[q]; s != nil {
		return s.len
	}
	return 0
}

// Replay rebuilds a model from a journal, and reports the first event the
// model refuses. Events of a step may be journaled in any order, so Replay
// applies each step's evictions first, then its allocations, insertions,
// hits and drops: whatever order the device ran them in, each was legal at
// that point in the reordered step if it was in the real one. A page cached
// in a step cannot be evicted in it, so no eviction depends on a later
// event of its step. Reordering can turn the drop that cached a page into
// one that released it, and the reverse, so Replay does not tell them
// apart.
// Sequence lengths are not journaled; the replayed tables hold each
// sequence's pages in no particular order.
func Replay(c Config, events []Event) (*Model, error) {
	m, err := NewModel(c)
	if err != nil {
		return nil, err
	}
	for len(events) > 0 {
		step := events[0].Step
		n := 0
		for n < len(events) && events[n].Step == step {
			n++
		}
		batch := slices.Clone(events[:n])
		events = events[n:]
		// EventKind values are in the order to apply them.
		slices.SortStableFunc(batch, func(a, b Event) int { return int(a.Kind) - int(b.Kind) })
		ended := false
		for _, e := range batch {
			if ended {
				return nil, fmt.Errorf("step %d: %v event after the step ended", step, e.Kind)
			}
			if err := m.apply(e); err != nil {
				return nil, fmt.Errorf("step %d: %v sequence %d page %d gen %d: %w", step, e.Kind, e.Seq, e.Page, e.Gen, err)
			}
			ended = e.Kind == EventStep
		}
	}
	return m, nil
}

func (m *Model) apply(e Event) error {
	q := int(e.Seq)
	if e.Kind < EventEvict || e.Kind > EventStep {
		return fmt.Errorf("unknown event kind %d", e.Kind)
	}
	if e.Kind != EventStep {
		s, err := m.seq(q)
		if err != nil {
			return err
		}
		if s.state != SeqActive && e.Kind != EventEvict && e.Kind != EventMiss && e.Kind != EventRetire {
			*s = modelSeq{state: SeqActive}
		}
	}
	switch e.Kind {
	case EventEvict:
		return m.evict(e.Page, e.Gen)
	case EventAlloc:
		return m.alloc(q, e.Page, e.Gen)
	case EventInsert:
		if int(e.Page) >= m.c.Pages {
			return errors.New("page out of range")
		}
		pg := &m.pages[e.Page]
		if pg.state != PageOwned || pg.gen != e.Gen {
			return fmt.Errorf("page is %v gen %d", pg.state, pg.gen)
		}
		pg.state = PageShared
	case EventHit:
		return m.ref(q, makeEntry(e.Page, e.Gen))
	case EventRelease, EventCache, EventFree:
		if int(e.Page) >= m.c.Pages {
			return errors.New("page out of range")
		}
		s := m.seqs[q]
		i := slices.Index(s.table, makeEntry(e.Page, e.Gen))
		if i < 0 {
			return errors.New("sequence does not hold the page")
		}
		s.table = slices.Delete(s.table, i, i+1)
		if pg := m.pages[e.Page]; (pg.state == PageOwned) != (e.Kind == EventFree) {
			return fmt.Errorf("page is %v", pg.state)
		}
		return m.drop(makeEntry(e.Page, e.Gen))
	case EventRetire:
		s := m.seqs[q]
		if s.state == SeqActive && len(s.table) == 0 {
			*s = modelSeq{state: SeqRetired}
		}
	case EventStep:
		if int(e.Page) != len(m.limbo) {
			return fmt.Errorf("step released %d pages, %d in limbo", e.Page, len(m.limbo))
		}
		m.EndStep()
	}
	return nil
}
