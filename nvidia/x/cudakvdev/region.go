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

// Append appends token tok to seq. When the token starts a page it first
// enters the previous page, now full, in the hash table, and takes a fresh
// page, evicting a cached one if none is free.
//
// On the device, a page's KV is written in the step that appends its
// tokens, and the next page boundary comes in a later step, after the
// writes are fenced (lane 100 §4.3, item 4). So entering the previous page
// in the hash table here never publishes a page whose KV is unwritten.
func (r *Region) Append(seq int, tok uint32) error {
	if err := r.checkSeq(seq); err != nil {
		return err
	}
	si := r.c.seqsOff() + seq
	sw := SeqWord(r.load(si))
	if sw.State() != SeqActive {
		return fmt.Errorf("append to sequence %d: handle is %v", seq, sw.State())
	}
	n := int(sw.Len())
	tbl := r.c.tablesOff() + seq*r.c.MaxSeqPages
	idx, off := n/r.c.PageTokens, n%r.c.PageTokens
	if off == 0 {
		if idx >= r.c.MaxSeqPages {
			r.fail(CauseSeqTooLong)
			return fmt.Errorf("append to sequence %d: needs more than %d pages", seq, r.c.MaxSeqPages)
		}
		parent := Entry(EmptyEntry)
		if idx > 0 {
			parent = Entry(r.load(tbl + idx - 1))
			if err := r.seal(seq, parent); err != nil {
				return err
			}
		}
		page, gen, err := r.alloc(seq)
		if err != nil {
			return err
		}
		r.store(r.c.keyOff(int(page)), uint64(parent))
		r.store(tbl+idx, uint64(makeEntry(page, gen)))
	}
	// The sequence owns the page, so it alone writes the page's key.
	ki := r.c.keyOff(int(Entry(r.load(tbl+idx)).Page())) + 1 + off/2
	if off%2 == 0 {
		r.store(ki, uint64(tok))
	} else {
		r.store(ki, r.load(ki)|uint64(tok)<<32)
	}
	r.store(si, uint64(makeSeqWord(SeqActive, uint32(n+1))))
	return nil
}

// alloc reserves a page from the free count, then claims a bitmap bit. The
// reservation guarantees the scan finds one. With nothing to reserve, it
// evicts a cached page.
func (r *Region) alloc(seq int) (page, gen uint32, err error) {
	if old := int64(r.add(WordFreeCount, -1)); old <= 0 {
		r.add(WordFreeCount, 1)
		page, gen, ok := r.evict(seq)
		if !ok {
			r.add(WordPressure, 1)
			return 0, 0, ErrPressure
		}
		r.add(WordAllocs, 1)
		r.journal(Event{Kind: EventAlloc, Seq: uint32(seq), Step: r.step(), Page: page, Gen: gen})
		return page, gen, nil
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

// evict takes a cached page for seq by CLOCK: the hand passes over pages
// cached in an earlier step whose reference bit is set, clearing the bit,
// and takes the first whose bit is clear. Taking the page bumps its
// generation, so a lookup that already read its hash entry misses; then
// the entry is removed. Two sweeps of the hand find a page if there is one.
func (r *Region) evict(seq int) (page, gen uint32, ok bool) {
	step := r.step()
	for range 2 * r.c.Pages {
		p := int(r.add(WordClock, 1) % uint64(r.c.Pages))
		pi := r.c.pagesOff() + p
		old := PageWord(r.load(pi))
		if old.State() != PageCached || old.Since() == step {
			continue
		}
		ci, bit := r.c.clockOff()+p/64, uint64(1)<<(p%64)
		if r.load(ci)&bit != 0 {
			r.and(ci, ^bit)
			continue
		}
		g := (old.Gen() + 1) & genMask
		if !r.cas(pi, uint64(old), uint64(makePageWord(PageOwned, g, 1))) {
			continue // hit or evicted meanwhile
		}
		if !r.unhash(makeEntry(uint32(p), old.Gen())) {
			r.fail(CauseStateCorrupt)
		}
		r.add(WordEvictions, 1)
		r.journal(Event{Kind: EventEvict, Seq: uint32(seq), Step: step, Page: uint32(p), Gen: old.Gen()})
		return uint32(p), g, true
	}
	return 0, 0, false
}

// key loads page p's key.
func (r *Region) key(p int) []uint64 {
	k := make([]uint64, r.c.keyWords())
	for i := range k {
		k[i] = r.load(r.c.keyOff(p) + i)
	}
	return k
}

func (r *Region) slot(h uint64, i int) int {
	return r.c.hashOff() + int((h+uint64(i))&uint64(r.c.HashSlots()-1))
}

// matches reports whether the key of the page e names is k. The page may
// be evicted and rewritten while it reads; the caller confirms the page's
// generation afterwards.
func (r *Region) matches(e Entry, k []uint64) bool {
	for i, w := range k {
		if r.load(r.c.keyOff(int(e.Page()))+i) != w {
			return false
		}
	}
	return true
}

// seal enters seq's full, owned page e in the hash table and makes it
// shared, unless a hashed page with the same key is already there; then e
// stays owned and is freed when seq finishes.
func (r *Region) seal(seq int, e Entry) error {
	pi := r.c.pagesOff() + int(e.Page())
	if old := PageWord(r.load(pi)); old.State() != PageOwned {
		return nil // shared through a lookup, or already sealed
	}
	k := r.key(int(e.Page()))
	h := hashKey(k)
	for {
		// Probe to the first empty slot, checking for the key, and take the
		// first slot on the way that holds no entry.
		free, was := -1, uint64(0)
		for i := range r.c.HashSlots() {
			si := r.slot(h, i)
			v := r.load(si)
			if v != EmptyEntry && v != tombstone {
				if o := Entry(v); r.matches(o, k) && r.hashed(o) {
					return nil
				}
				continue
			}
			if free < 0 {
				free, was = si, v
			}
			if v == EmptyEntry {
				break
			}
		}
		if free < 0 {
			r.fail(CauseHashFull)
			return fmt.Errorf("seal page %d: hash table full", e.Page())
		}
		if r.cas(free, was, uint64(e)) {
			break
		}
	}
	old := makePageWord(PageOwned, e.Gen(), 1)
	if !r.cas(pi, uint64(old), uint64(makePageWord(PageShared, e.Gen(), 1))) {
		r.fail(CauseStateCorrupt)
		return fmt.Errorf("seal page %d gen %d: state word %#x", e.Page(), e.Gen(), r.load(pi))
	}
	r.add(WordInserts, 1)
	r.journal(Event{Kind: EventInsert, Seq: uint32(seq), Step: r.step(), Page: e.Page(), Gen: e.Gen()})
	return nil
}

// hashed reports whether the page e names is hashed at e's generation.
func (r *Region) hashed(e Entry) bool {
	pw := PageWord(r.load(r.c.pagesOff() + int(e.Page())))
	return (pw.State() == PageShared || pw.State() == PageCached) && pw.Gen() == e.Gen()
}

// unhash replaces e's hash entry with a tombstone. The caller has taken
// e's page, so its key is stable.
func (r *Region) unhash(e Entry) bool {
	h := hashKey(r.key(int(e.Page())))
	for i := range r.c.HashSlots() {
		si := r.slot(h, i)
		v := r.load(si)
		if v == EmptyEntry {
			return false
		}
		if v == uint64(e) && r.cas(si, v, tombstone) {
			return true
		}
	}
	return false
}

// Lookup gives seq, a sequence with no tokens yet, the hashed pages that
// hold the longest prefix of toks made of whole pages, leaving at least one
// token of toks to compute, and reports how many pages it took; seq then
// has that many pages of tokens. Each page is matched by its key: the
// previous page's entry and the page's tokens.
func (r *Region) Lookup(seq int, toks []uint32) (int, error) {
	if err := r.checkSeq(seq); err != nil {
		return 0, err
	}
	si := r.c.seqsOff() + seq
	if sw := SeqWord(r.load(si)); sw.State() != SeqActive || sw.Len() != 0 {
		return 0, fmt.Errorf("lookup into sequence %d: handle is %v with %d tokens", seq, sw.State(), sw.Len())
	}
	P := r.c.PageTokens
	n := min((len(toks)-1)/P, r.c.MaxSeqPages)
	parent := Entry(EmptyEntry)
	hits := 0
	for ; hits < n; hits++ {
		e, ok := r.find(seq, r.c.packKey(parent, toks[hits*P:(hits+1)*P]))
		if !ok {
			r.add(WordMisses, 1)
			r.journal(Event{Kind: EventMiss, Seq: uint32(seq), Step: r.step(), Page: uint32(hits)})
			break
		}
		r.store(r.c.tablesOff()+seq*r.c.MaxSeqPages+hits, uint64(e))
		parent = e
	}
	r.store(si, uint64(makeSeqWord(SeqActive, uint32(hits*P))))
	return hits, nil
}

// find probes for a hashed page with key k and takes a reference to it.
// The key comparison and the reference both read the page under the
// generation the hash entry names, and the reference's CAS confirms the
// generation did not change, so a page evicted while find compared its key
// is not taken.
func (r *Region) find(seq int, k []uint64) (Entry, bool) {
	h := hashKey(k)
	for i := range r.c.HashSlots() {
		v := r.load(r.slot(h, i))
		if v == EmptyEntry {
			break
		}
		if v == tombstone || !r.matches(Entry(v), k) {
			continue
		}
		if e := Entry(v); r.ref(seq, e) {
			return e, true
		}
	}
	return 0, false
}

// ref takes a reference to the hashed page e names, if it still has e's
// generation, making a cached page shared again.
func (r *Region) ref(seq int, e Entry) bool {
	pi := r.c.pagesOff() + int(e.Page())
	for {
		old := PageWord(r.load(pi))
		if old.Gen() != e.Gen() || old.State() != PageShared && old.State() != PageCached {
			return false
		}
		ref := old.Ref() + 1
		if old.State() == PageCached {
			ref = 1
		}
		if r.cas(pi, uint64(old), uint64(makePageWord(PageShared, old.Gen(), ref))) {
			p := int(e.Page())
			r.or(r.c.clockOff()+p/64, 1<<(p%64))
			r.add(WordHits, 1)
			r.journal(Event{Kind: EventHit, Seq: uint32(seq), Step: r.step(), Page: e.Page(), Gen: e.Gen()})
			return true
		}
	}
}

// Finish enters seq's last page in the hash table if it is full, drops
// every page seq holds, and retires it. A hashed page whose last reference
// it drops is cached; any other goes to limbo until the step ends.
func (r *Region) Finish(seq int) error {
	if err := r.checkSeq(seq); err != nil {
		return err
	}
	si := r.c.seqsOff() + seq
	sw := SeqWord(r.load(si))
	if sw.State() != SeqActive {
		return fmt.Errorf("finish sequence %d: handle is %v", seq, sw.State())
	}
	tbl := r.c.tablesOff() + seq*r.c.MaxSeqPages
	pages := (int(sw.Len()) + r.c.PageTokens - 1) / r.c.PageTokens
	var err error
	if pages > 0 && int(sw.Len())%r.c.PageTokens == 0 {
		err = r.seal(seq, Entry(r.load(tbl+pages-1)))
	}
	for i := 0; i < pages; i++ {
		if e := r.drop(seq, Entry(r.load(tbl+i))); e != nil && err == nil {
			err = e
		}
		r.store(tbl+i, EmptyEntry)
	}
	r.store(si, uint64(makeSeqWord(SeqRetired, sw.Len())))
	r.journal(Event{Kind: EventRetire, Seq: uint32(seq), Step: r.step()})
	return err
}

func (r *Region) drop(seq int, e Entry) error {
	pi := r.c.pagesOff() + int(e.Page())
	for {
		old := PageWord(r.load(pi))
		st := old.State()
		if st != PageOwned && st != PageShared || old.Gen() != e.Gen() || old.Ref() == 0 {
			r.fail(CauseStateCorrupt)
			return fmt.Errorf("drop page %d gen %d: state word %#x", e.Page(), e.Gen(), uint64(old))
		}
		switch {
		case old.Ref() > 1:
			if r.cas(pi, uint64(old), uint64(makePageWord(st, old.Gen(), old.Ref()-1))) {
				r.journal(Event{Kind: EventRelease, Seq: uint32(seq), Step: r.step(), Page: e.Page(), Gen: e.Gen()})
				return nil
			}
		case st == PageShared:
			step := r.step()
			if r.cas(pi, uint64(old), uint64(makePageWord(PageCached, old.Gen(), step))) {
				r.journal(Event{Kind: EventCache, Seq: uint32(seq), Step: step, Page: e.Page(), Gen: e.Gen()})
				return nil
			}
		default:
			if r.cas(pi, uint64(old), uint64(makePageWord(PageFree, old.Gen()+1, 0))) {
				i := r.add(WordLimboLen, 1)
				r.store(r.c.limboOff()+int(i), uint64(e.Page()))
				r.add(WordFrees, 1)
				r.journal(Event{Kind: EventFree, Seq: uint32(seq), Step: r.step(), Page: e.Page(), Gen: e.Gen()})
				return nil
			}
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
