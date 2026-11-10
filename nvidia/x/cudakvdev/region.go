package cudakvdev

import (
	"fmt"
	"math/bits"
	"sync/atomic"
)

// A Region is the metadata of one arena, operated on with the device
// algorithm: every access to a shared word is atomic, as on the device, so
// any number of goroutines may call its methods at once, subject to the rules
// a step imposes on device threads. One goroutine at a time drives a given
// sequence, and EndStep runs alone, between steps.
type Region struct {
	c Config
	w []uint64
	m memory
}

// memory is the region's view of its words. Each method is one device
// memory operation with the device's ordering: load is ld.acquire, store is
// st.release, and the read-modify-writes are atom.acq_rel, all at gpu scope.
// Region's methods touch the words only through it, so a checker can supply
// a memory that controls the interleaving or delays visibility.
type memory interface {
	load(i int) uint64
	store(i int, v uint64)
	add(i int, d uint64) uint64 // returns the old value
	cas(i int, old, new uint64) bool
	and(i int, v uint64) uint64 // returns the old value
	or(i int, v uint64) uint64  // returns the old value
}

// atomicMemory is memory on a word slice with sync/atomic.
type atomicMemory struct {
	w []uint64
	// yield, if non-nil, is called before every access, so tests can
	// perturb the interleaving.
	yield func()
}

func (m *atomicMemory) pre() {
	if m.yield != nil {
		m.yield()
	}
}

func (m *atomicMemory) load(i int) uint64          { m.pre(); return atomic.LoadUint64(&m.w[i]) }
func (m *atomicMemory) store(i int, v uint64)      { m.pre(); atomic.StoreUint64(&m.w[i], v) }
func (m *atomicMemory) add(i int, d uint64) uint64 { m.pre(); return atomic.AddUint64(&m.w[i], d) - d }
func (m *atomicMemory) cas(i int, old, new uint64) bool {
	m.pre()
	return atomic.CompareAndSwapUint64(&m.w[i], old, new)
}
func (m *atomicMemory) and(i int, v uint64) uint64 { m.pre(); return atomic.AndUint64(&m.w[i], v) }
func (m *atomicMemory) or(i int, v uint64) uint64  { m.pre(); return atomic.OrUint64(&m.w[i], v) }

// NewRegion returns a region for c in its initial state.
func NewRegion(c Config) (*Region, error) {
	w, err := c.Init()
	if err != nil {
		return nil, err
	}
	return &Region{c: c, w: w, m: &atomicMemory{w: w}}, nil
}

// Config returns the region's configuration.
func (r *Region) Config() Config { return r.c }

// Words returns the region's metadata words. They are the region's own
// storage; read them only while no method is running.
func (r *Region) Words() []uint64 { return r.w }

func (r *Region) load(i int) uint64               { return r.m.load(i) }
func (r *Region) store(i int, v uint64)           { r.m.store(i, v) }
func (r *Region) add(i int, d int64) uint64       { return r.m.add(i, uint64(d)) }
func (r *Region) cas(i int, old, new uint64) bool { return r.m.cas(i, old, new) }
func (r *Region) and(i int, v uint64) uint64      { return r.m.and(i, v) }
func (r *Region) or(i int, v uint64) uint64       { return r.m.or(i, v) }

func (r *Region) fail(cause uint64) {
	r.cas(WordCause, CauseNone, cause)
}

func (r *Region) journal(e Event) {
	i := r.add(WordJournalHead, 1)
	off := r.c.journalOff() + 2*int(i&uint64(r.c.JournalLen-1))
	w0, w1 := e.words()
	r.store(off+1, w1)
	r.store(off, w0)
}

func (r *Region) step() uint32 { return uint32(r.load(WordStep)) }

func (r *Region) checkSeq(seq int) error {
	if seq < 0 || seq >= r.c.MaxSeqs {
		return fmt.Errorf("sequence %d out of range [0, %d)", seq, r.c.MaxSeqs)
	}
	return nil
}

// Admit starts sequence seq with no tokens. The handle must be free or
// retired.
func (r *Region) Admit(seq int) error {
	if err := r.checkSeq(seq); err != nil {
		return err
	}
	i := r.c.seqsOff() + seq
	old := SeqWord(r.load(i))
	if old.State() == SeqActive || !r.cas(i, uint64(old), uint64(makeSeqWord(SeqActive, 0))) {
		return fmt.Errorf("admit sequence %d: handle is %v", seq, SeqWord(r.load(i)).State())
	}
	return nil
}

// Append reserves room for one more token of seq, taking a fresh page when
// the token starts one.
func (r *Region) Append(seq int) error {
	if err := r.checkSeq(seq); err != nil {
		return err
	}
	si := r.c.seqsOff() + seq
	sw := SeqWord(r.load(si))
	if sw.State() != SeqActive {
		return fmt.Errorf("append to sequence %d: handle is %v", seq, sw.State())
	}
	n := sw.Len()
	if int(n)%r.c.PageTokens == 0 {
		idx := int(n) / r.c.PageTokens
		if idx >= r.c.MaxSeqPages {
			r.fail(CauseSeqTooLong)
			return fmt.Errorf("append to sequence %d: needs more than %d pages", seq, r.c.MaxSeqPages)
		}
		page, gen, err := r.alloc(seq)
		if err != nil {
			return err
		}
		r.store(r.c.tablesOff()+seq*r.c.MaxSeqPages+idx, uint64(makeEntry(page, gen)))
	}
	r.store(si, uint64(makeSeqWord(SeqActive, n+1)))
	return nil
}

// alloc reserves a page from the free count, then claims a bitmap bit. The
// reservation guarantees the scan finds one.
func (r *Region) alloc(seq int) (page, gen uint32, err error) {
	if old := int64(r.add(WordFreeCount, -1)); old <= 0 {
		r.add(WordFreeCount, 1)
		r.add(WordPressure, 1)
		return 0, 0, ErrPressure
	}
	nw := r.c.bitmapLen()
	start := seq % nw
	for i := 0; ; i++ {
		wi := r.c.bitmapOff() + (start+i)%nw
		v := r.load(wi)
		if v == 0 {
			continue
		}
		bit := uint64(1) << bits.TrailingZeros64(v)
		if r.and(wi, ^bit)&bit != 0 {
			page = uint32((wi-r.c.bitmapOff())*64 + bits.TrailingZeros64(bit))
			break
		}
	}
	pi := r.c.pagesOff() + int(page)
	old := PageWord(r.load(pi))
	if old.State() != PageFree || !r.cas(pi, uint64(old), uint64(makePageWord(PageOwned, old.Gen(), 1))) {
		r.fail(CauseStateCorrupt)
		return 0, 0, fmt.Errorf("alloc page %d: state word %#x", page, uint64(old))
	}
	r.add(WordAllocs, 1)
	r.journal(Event{Kind: EventAlloc, Seq: uint32(seq), Step: r.step(), Page: page, Gen: old.Gen()})
	return page, old.Gen(), nil
}

// Share gives dst, a sequence with no tokens yet, the first n full pages of
// src, taking a reference to each. It stops at the first page src no longer
// holds at the generation its table names (src may have finished meanwhile),
// and reports how many it took; dst then has that many pages of tokens.
func (r *Region) Share(dst, src, n int) (int, error) {
	if err := r.checkSeq(dst); err != nil {
		return 0, err
	}
	if err := r.checkSeq(src); err != nil {
		return 0, err
	}
	di := r.c.seqsOff() + dst
	if dw := SeqWord(r.load(di)); dw.State() != SeqActive || dw.Len() != 0 {
		return 0, fmt.Errorf("share into sequence %d: handle is %v with %d tokens", dst, dw.State(), dw.Len())
	}
	if n > r.c.MaxSeqPages {
		n = r.c.MaxSeqPages
	}
	hits := 0
	for ; hits < n; hits++ {
		sw := SeqWord(r.load(r.c.seqsOff() + src))
		if sw.State() != SeqActive || int(sw.Len()) < (hits+1)*r.c.PageTokens {
			break
		}
		e := Entry(r.load(r.c.tablesOff() + src*r.c.MaxSeqPages + hits))
		if uint64(e) == EmptyEntry || !r.ref(dst, e) {
			break
		}
		r.store(r.c.tablesOff()+dst*r.c.MaxSeqPages+hits, uint64(e))
	}
	r.store(di, uint64(makeSeqWord(SeqActive, uint32(hits*r.c.PageTokens))))
	return hits, nil
}

// ref takes a reference to the page e names, if it still has e's
// generation, and makes it shared.
func (r *Region) ref(seq int, e Entry) bool {
	pi := r.c.pagesOff() + int(e.Page())
	for {
		old := PageWord(r.load(pi))
		if old.State() == PageFree || old.Gen() != e.Gen() {
			r.add(WordMisses, 1)
			r.journal(Event{Kind: EventMiss, Seq: uint32(seq), Step: r.step(), Page: e.Page(), Gen: e.Gen()})
			return false
		}
		if r.cas(pi, uint64(old), uint64(makePageWord(PageShared, old.Gen(), old.Ref()+1))) {
			r.add(WordHits, 1)
			r.journal(Event{Kind: EventShare, Seq: uint32(seq), Step: r.step(), Page: e.Page(), Gen: e.Gen()})
			return true
		}
	}
}

// Finish drops every page seq holds and retires it. A page whose last
// reference it drops goes to limbo until the step ends.
func (r *Region) Finish(seq int) error {
	if err := r.checkSeq(seq); err != nil {
		return err
	}
	si := r.c.seqsOff() + seq
	sw := SeqWord(r.load(si))
	if sw.State() != SeqActive {
		return fmt.Errorf("finish sequence %d: handle is %v", seq, sw.State())
	}
	pages := (int(sw.Len()) + r.c.PageTokens - 1) / r.c.PageTokens
	var err error
	for i := 0; i < pages; i++ {
		ti := r.c.tablesOff() + seq*r.c.MaxSeqPages + i
		if e := r.drop(seq, Entry(r.load(ti))); e != nil && err == nil {
			err = e
		}
		r.store(ti, EmptyEntry)
	}
	r.store(si, uint64(makeSeqWord(SeqRetired, sw.Len())))
	r.journal(Event{Kind: EventRetire, Seq: uint32(seq), Step: r.step()})
	return err
}

func (r *Region) drop(seq int, e Entry) error {
	pi := r.c.pagesOff() + int(e.Page())
	for {
		old := PageWord(r.load(pi))
		if old.State() == PageFree || old.Gen() != e.Gen() || old.Ref() == 0 {
			r.fail(CauseStateCorrupt)
			return fmt.Errorf("drop page %d gen %d: state word %#x", e.Page(), e.Gen(), uint64(old))
		}
		if old.Ref() > 1 {
			if r.cas(pi, uint64(old), uint64(makePageWord(old.State(), old.Gen(), old.Ref()-1))) {
				r.journal(Event{Kind: EventRelease, Seq: uint32(seq), Step: r.step(), Page: e.Page(), Gen: e.Gen()})
				return nil
			}
			continue
		}
		if r.cas(pi, uint64(old), uint64(makePageWord(PageFree, old.Gen()+1, 0))) {
			i := r.add(WordLimboLen, 1)
			r.store(r.c.limboOff()+int(i), uint64(e.Page()))
			r.add(WordFrees, 1)
			r.journal(Event{Kind: EventFree, Seq: uint32(seq), Step: r.step(), Page: e.Page(), Gen: e.Gen()})
			return nil
		}
	}
}

// EndStep returns the pages in limbo to the bitmap and starts the next
// step. It must run alone: on the device, one thread runs it between two
// grid barriers.
func (r *Region) EndStep() error {
	n := int(r.load(WordLimboLen))
	var err error
	for i := 0; i < n; i++ {
		p := r.load(r.c.limboOff() + i)
		bit := uint64(1) << (p % 64)
		if r.or(r.c.bitmapOff()+int(p/64), bit)&bit != 0 {
			r.fail(CauseDoubleFree)
			if err == nil {
				err = fmt.Errorf("end step: page %d freed twice", p)
			}
			continue
		}
		r.add(WordFreeCount, 1)
	}
	r.store(WordLimboLen, 0)
	r.journal(Event{Kind: EventStep, Step: r.step(), Page: uint32(n)})
	r.add(WordStep, 1)
	return err
}

// Table returns seq's page-table entries for the pages its tokens cover.
func (r *Region) Table(seq int) ([]Entry, error) {
	if err := r.checkSeq(seq); err != nil {
		return nil, err
	}
	sw := SeqWord(r.load(r.c.seqsOff() + seq))
	if sw.State() != SeqActive {
		return nil, nil
	}
	pages := (int(sw.Len()) + r.c.PageTokens - 1) / r.c.PageTokens
	t := make([]Entry, pages)
	for i := range t {
		t[i] = Entry(r.load(r.c.tablesOff() + seq*r.c.MaxSeqPages + i))
	}
	return t, nil
}
