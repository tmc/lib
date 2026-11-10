package cudakvdev

import (
	"errors"
	"fmt"
)

// Config sizes the metadata regions. The sizes are fixed for the life of
// the arena.
type Config struct {
	Pages       int // physical pages in the arena
	PageTokens  int // tokens per page
	MaxSeqs     int // sequence descriptors
	MaxSeqPages int // page-table entries per sequence
	JournalLen  int // journal events; a power of two
}

// Limits on Config fields, from the widths of the packed words.
const (
	MaxPages = 1<<31 - 1
	MaxSeqs  = 1<<24 - 1
	genMask  = 1<<30 - 1

	// MaxPageTokens bounds a page key, which the device builds on the stack.
	MaxPageTokens = 64
)

// Validate reports whether c describes a usable layout.
func (c Config) Validate() error {
	switch {
	case c.Pages < 1 || c.Pages > MaxPages:
		return fmt.Errorf("pages %d out of range [1, %d]", c.Pages, MaxPages)
	case c.PageTokens < 1 || c.PageTokens > MaxPageTokens:
		return fmt.Errorf("page tokens %d out of range [1, %d]", c.PageTokens, MaxPageTokens)
	case c.MaxSeqs < 1 || c.MaxSeqs > MaxSeqs:
		return fmt.Errorf("max sequences %d out of range [1, %d]", c.MaxSeqs, MaxSeqs)
	case c.MaxSeqPages < 1 || c.MaxSeqPages > 1<<20:
		return fmt.Errorf("max sequence pages %d out of range [1, 1048576]", c.MaxSeqPages)
	case c.JournalLen < 1 || c.JournalLen > 1<<24 || c.JournalLen&(c.JournalLen-1) != 0:
		return fmt.Errorf("journal length %d is not a power of two in [1, 16777216]", c.JournalLen)
	}
	return nil
}

// Header words.
const (
	WordFreeCount   = iota // pages free and not reserved, as a two's-complement int64
	WordStep               // current step
	WordCause              // first cause code recorded, or CauseNone
	WordJournalHead        // events ever appended to the journal
	WordLimboLen           // pages in limbo
	WordAllocs             // pages allocated
	WordFrees              // pages whose last reference was dropped
	WordHits               // shared-page references taken
	WordMisses             // shared-page references refused (page freed or reused)
	WordPressure           // allocations refused for lack of free or evictable pages
	WordClock              // the CLOCK hand: pages examined for eviction
	WordEvictions          // cached pages evicted
	WordInserts            // pages entered in the hash table
	headerWords     = 16
)

// Offsets of the regions, in words.
func (c Config) bitmapOff() int   { return headerWords }
func (c Config) bitmapLen() int   { return (c.Pages + 63) / 64 }
func (c Config) clockOff() int    { return c.bitmapOff() + c.bitmapLen() }
func (c Config) pagesOff() int    { return c.clockOff() + c.bitmapLen() }
func (c Config) keysOff() int     { return c.pagesOff() + c.Pages }
func (c Config) keyWords() int    { return 1 + (c.PageTokens+1)/2 }
func (c Config) keyOff(p int) int { return c.keysOff() + p*c.keyWords() }
func (c Config) hashOff() int     { return c.keysOff() + c.Pages*c.keyWords() }
func (c Config) limboOff() int    { return c.hashOff() + c.HashSlots() }
func (c Config) seqsOff() int     { return c.limboOff() + c.Pages }
func (c Config) tablesOff() int   { return c.seqsOff() + c.MaxSeqs }
func (c Config) journalOff() int  { return c.tablesOff() + c.MaxSeqs*c.MaxSeqPages }

// HashSlots returns the number of hash-table slots: the least power of two
// that is at least twice the number of pages.
func (c Config) HashSlots() int {
	n := 1
	for n < 2*c.Pages {
		n <<= 1
	}
	return n
}

// Words returns the length of the metadata array.
func (c Config) Words() int { return c.journalOff() + 2*c.JournalLen }

// Init returns metadata for c in its initial state: every page free,
// every sequence descriptor free, every page-table entry empty.
func (c Config) Init() ([]uint64, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	w := make([]uint64, c.Words())
	w[WordFreeCount] = uint64(c.Pages)
	for p := 0; p < c.Pages; p++ {
		w[c.bitmapOff()+p/64] |= 1 << (p % 64)
	}
	for i := c.hashOff(); i < c.hashOff()+c.HashSlots(); i++ {
		w[i] = EmptyEntry
	}
	for i := c.tablesOff(); i < c.journalOff(); i++ {
		w[i] = EmptyEntry
	}
	return w, nil
}

// PageState is the state of a physical page.
type PageState uint8

const (
	PageFree   PageState = iota // in the bitmap or in limbo
	PageOwned                   // written by the one sequence that holds it, not hashed
	PageShared                  // full, hashed, read-only, held by Ref sequences
	PageCached                  // full, hashed, read-only, held by none; evictable
)

func (s PageState) String() string {
	switch s {
	case PageFree:
		return "free"
	case PageOwned:
		return "owned"
	case PageShared:
		return "shared"
	case PageCached:
		return "cached"
	}
	return fmt.Sprintf("PageState(%d)", s)
}

// PageWord is a page's state word: state in bits 62-63, generation in bits
// 32-61, reference count in bits 0-31. The generation changes each time the
// page is freed or evicted. A cached page has no references; its bits 0-31
// hold the low bits of the step in which it became cached instead, and it
// cannot be evicted until a later step, so readers of that step are done
// with it.
type PageWord uint64

func makePageWord(s PageState, gen, ref uint32) PageWord {
	return PageWord(uint64(s)<<62 | uint64(gen&genMask)<<32 | uint64(ref))
}

func (w PageWord) State() PageState { return PageState(w >> 62) }
func (w PageWord) Gen() uint32      { return uint32(w>>32) & genMask }
func (w PageWord) Ref() uint32      { return uint32(w) }

// Since reports the step in which a cached page became cached, modulo 2³².
func (w PageWord) Since() uint32 { return uint32(w) }

// SeqState is the state of a sequence descriptor.
type SeqState uint8

const (
	SeqFree    SeqState = iota // unused handle
	SeqActive                  // admitted, holding pages
	SeqRetired                 // finished; its pages are dropped and the handle may be reused
)

func (s SeqState) String() string {
	switch s {
	case SeqFree:
		return "free"
	case SeqActive:
		return "active"
	case SeqRetired:
		return "retired"
	}
	return fmt.Sprintf("SeqState(%d)", s)
}

// SeqWord is a sequence descriptor: state in bits 0-7, token length in bits
// 32-63.
type SeqWord uint64

func makeSeqWord(s SeqState, n uint32) SeqWord { return SeqWord(uint64(n)<<32 | uint64(s)) }

func (w SeqWord) State() SeqState { return SeqState(w) }
func (w SeqWord) Len() uint32     { return uint32(w >> 32) }

// Entry is a page-table entry: the page in bits 0-31 and the generation it
// had when the entry was written in bits 32-61. EmptyEntry marks no page.
type Entry uint64

const EmptyEntry = ^uint64(0)

// tombstone marks a hash slot whose entry was removed. Lookups probe past
// it; inserts may reuse it. No Entry has bits 62-63 set, so it names no page.
const tombstone = EmptyEntry - 1

func makeEntry(page, gen uint32) Entry { return Entry(uint64(gen&genMask)<<32 | uint64(page)) }

func (e Entry) Page() uint32 { return uint32(e) }
func (e Entry) Gen() uint32  { return uint32(e>>32) & genMask }

// Cause codes, written once to WordCause by the first failure. They are
// lane 69's KV causes.
const (
	CauseNone         = 0
	CauseDoubleFree   = 1 // a page returned to the bitmap was already free
	CauseStateCorrupt = 2 // an atomic update saw a state no correct run produces
	CauseSeqTooLong   = 3 // a sequence needed more than MaxSeqPages pages
	CauseHashFull     = 4 // an insert found no free hash slot
)

// ErrPressure reports that an allocation found no free page and no page
// to evict.
var ErrPressure = errors.New("no free page")

// EventKind identifies a journal event.
type EventKind uint8

// Event kinds, in the order Replay applies a step's events.
const (
	EventEvict   EventKind = 1 + iota // Seq evicted cached Page at Gen, to allocate it
	EventAlloc                        // Seq took fresh Page at Gen
	EventInsert                       // Seq entered its full Page at Gen in the hash table
	EventHit                          // Seq took a reference to hashed Page at Gen
	EventMiss                         // Seq's lookup found no page for its block Page
	EventRelease                      // Seq dropped a reference to Page at Gen; others remain
	EventCache                        // Seq dropped the last reference to hashed Page at Gen; it is cached
	EventFree                         // Seq dropped the last reference to Page at Gen; it is in limbo
	EventRetire                       // Seq finished
	EventStep                         // the step ended; Page pages left limbo
)

func (k EventKind) String() string {
	switch k {
	case EventEvict:
		return "evict"
	case EventAlloc:
		return "alloc"
	case EventInsert:
		return "insert"
	case EventHit:
		return "hit"
	case EventMiss:
		return "miss"
	case EventRelease:
		return "release"
	case EventCache:
		return "cache"
	case EventFree:
		return "free"
	case EventRetire:
		return "retire"
	case EventStep:
		return "step"
	}
	return fmt.Sprintf("EventKind(%d)", k)
}

// Event is a journal record. Its two words are kind (bits 0-7), sequence
// (8-31) and step (32-63); then page (0-31) and generation (32-61).
type Event struct {
	Kind EventKind
	Seq  uint32
	Step uint32
	Page uint32
	Gen  uint32
}

func (e Event) words() (uint64, uint64) {
	return uint64(e.Step)<<32 | uint64(e.Seq&MaxSeqs)<<8 | uint64(e.Kind),
		uint64(e.Gen&genMask)<<32 | uint64(e.Page)
}

func eventFromWords(w0, w1 uint64) Event {
	return Event{
		Kind: EventKind(w0),
		Seq:  uint32(w0>>8) & MaxSeqs,
		Step: uint32(w0 >> 32),
		Page: uint32(w1),
		Gen:  uint32(w1>>32) & genMask,
	}
}

// hashKey hashes a packed page key (see packKey) with 64-bit FNV-1a. The
// hash only picks the first slot to probe; a hit is confirmed by comparing
// the whole key.
func hashKey(key []uint64) uint64 {
	h := uint64(14695981039346656037)
	for _, w := range key {
		for range 8 {
			h ^= w & 0xff
			h *= 1099511628211
			w >>= 8
		}
	}
	return h
}

// packKey packs a page key, the parent page's entry and the page's tokens,
// into c.keyWords() words: the parent, then two tokens per word, the even
// one in the low half.
func (c Config) packKey(parent Entry, toks []uint32) []uint64 {
	k := make([]uint64, c.keyWords())
	k[0] = uint64(parent)
	for i, t := range toks {
		k[1+i/2] |= uint64(t) << (32 * (i % 2))
	}
	return k
}
