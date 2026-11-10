package cudakvdev

import (
	"errors"
	"fmt"
	"slices"
)

// A Model is a sequential reference for the allocator, kept in Go maps
// rather than packed words. It has the Region's semantics, including limbo,
// but picks the lowest free page, so it says nothing about which physical
// page a concurrent run uses.
type Model struct {
	c     Config
	free  map[uint32]bool // pages in the bitmap
	limbo []uint32
	pages []modelPage
	seqs  map[int]*modelSeq
	step  uint32
}

type modelPage struct {
	state PageState
	gen   uint32
	ref   uint32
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
	m := &Model{c: c, free: make(map[uint32]bool, c.Pages), pages: make([]modelPage, c.Pages), seqs: make(map[int]*modelSeq)}
	for p := range c.Pages {
		m.free[uint32(p)] = true
	}
	return m, nil
}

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

// Append reserves room for one more token of q.
func (m *Model) Append(q int) error {
	s, err := m.seq(q)
	if err != nil {
		return err
	}
	if s.state != SeqActive {
		return fmt.Errorf("append to sequence %d: handle is %v", q, s.state)
	}
	if s.len%m.c.PageTokens == 0 {
		if len(s.table) >= m.c.MaxSeqPages {
			return fmt.Errorf("append to sequence %d: needs more than %d pages", q, m.c.MaxSeqPages)
		}
		if len(m.free) == 0 {
			return ErrPressure
		}
		p := slices.Min(keys(m.free))
		if err := m.alloc(q, p, m.pages[p].gen); err != nil {
			return err
		}
	}
	s.len++
	return nil
}

func keys(m map[uint32]bool) []uint32 {
	k := make([]uint32, 0, len(m))
	for p := range m {
		k = append(k, p)
	}
	return k
}

func (m *Model) alloc(q int, p, gen uint32) error {
	if int(p) >= m.c.Pages || !m.free[p] {
		return fmt.Errorf("alloc page %d: not in the bitmap", p)
	}
	pg := &m.pages[p]
	if pg.gen != gen {
		return fmt.Errorf("alloc page %d: gen %d, want %d", p, gen, pg.gen)
	}
	delete(m.free, p)
	*pg = modelPage{state: PageOwned, gen: gen, ref: 1}
	m.seqs[q].table = append(m.seqs[q].table, makeEntry(p, gen))
	return nil
}

// Share gives dst, with no tokens yet, the first n full pages of src, and
// reports how many it took.
func (m *Model) Share(dst, src, n int) (int, error) {
	d, err := m.seq(dst)
	if err != nil {
		return 0, err
	}
	sq, err := m.seq(src)
	if err != nil {
		return 0, err
	}
	if d.state != SeqActive || d.len != 0 {
		return 0, fmt.Errorf("share into sequence %d: handle is %v with %d tokens", dst, d.state, d.len)
	}
	hits := 0
	for ; hits < n && hits < m.c.MaxSeqPages; hits++ {
		if sq.state != SeqActive || sq.len < (hits+1)*m.c.PageTokens {
			break
		}
		if err := m.ref(dst, sq.table[hits]); err != nil {
			return hits, err
		}
	}
	d.len = hits * m.c.PageTokens
	return hits, nil
}

func (m *Model) ref(q int, e Entry) error {
	if int(e.Page()) >= m.c.Pages {
		return fmt.Errorf("share page %d: out of range", e.Page())
	}
	pg := &m.pages[e.Page()]
	if pg.state == PageFree || pg.gen != e.Gen() {
		return fmt.Errorf("share page %d gen %d: page is %v gen %d", e.Page(), e.Gen(), pg.state, pg.gen)
	}
	pg.state = PageShared
	pg.ref++
	m.seqs[q].table = append(m.seqs[q].table, e)
	return nil
}

// Finish drops every page q holds and retires it.
func (m *Model) Finish(q int) error {
	s, err := m.seq(q)
	if err != nil {
		return err
	}
	if s.state != SeqActive {
		return fmt.Errorf("finish sequence %d: handle is %v", q, s.state)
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
	if pg.state == PageFree || pg.gen != e.Gen() || pg.ref == 0 {
		return fmt.Errorf("drop page %d gen %d: page is %v gen %d ref %d", e.Page(), e.Gen(), pg.state, pg.gen, pg.ref)
	}
	pg.ref--
	if pg.ref == 0 {
		*pg = modelPage{state: PageFree, gen: (pg.gen + 1) & genMask}
		m.limbo = append(m.limbo, e.Page())
	}
	return nil
}

// EndStep returns the pages in limbo to the bitmap.
func (m *Model) EndStep() {
	for _, p := range m.limbo {
		m.free[p] = true
	}
	m.limbo = m.limbo[:0]
	m.step++
}

// Free reports the number of pages in the bitmap.
func (m *Model) Free() int { return len(m.free) }

// Limbo reports the number of pages freed this step.
func (m *Model) Limbo() int { return len(m.limbo) }

// Ref reports page p's reference count.
func (m *Model) Ref(p uint32) uint32 { return m.pages[p].ref }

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
// applies each step's allocations first, then its references, then its
// releases, then its frees: whatever order the device ran them in, each was
// legal at that point in the reordered step if it was in the real one.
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
	if e.Kind < EventAlloc || e.Kind > EventStep {
		return fmt.Errorf("unknown event kind %d", e.Kind)
	}
	if e.Kind != EventStep {
		s, err := m.seq(q)
		if err != nil {
			return err
		}
		if s.state != SeqActive && e.Kind != EventMiss && e.Kind != EventRetire {
			*s = modelSeq{state: SeqActive}
		}
	}
	switch e.Kind {
	case EventAlloc:
		return m.alloc(q, e.Page, e.Gen)
	case EventShare:
		return m.ref(q, makeEntry(e.Page, e.Gen))
	case EventRelease, EventFree:
		s := m.seqs[q]
		i := slices.Index(s.table, makeEntry(e.Page, e.Gen))
		if i < 0 {
			return errors.New("sequence does not hold the page")
		}
		s.table = slices.Delete(s.table, i, i+1)
		pg := m.pages[e.Page]
		if freed := pg.ref == 1; freed != (e.Kind == EventFree) {
			return fmt.Errorf("page has %d references", pg.ref)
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
