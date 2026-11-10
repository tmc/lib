package cudakvdev

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math/bits"
)

// A Snapshot is metadata decoded from its words, taken while no thread was
// operating on it.
type Snapshot struct {
	Config    Config
	FreeCount int64
	Step      uint64
	Cause     uint64
	Counters  Counters
	Bitmap    []uint64
	Clock     []uint64 // CLOCK reference bits
	Pages     []PageWord
	Keys      []PageKey
	Hash      []uint64 // slots: an Entry, EmptyEntry, or a removed entry's tombstone
	Limbo     []uint32
	Seqs      []SeqWord
	Tables    [][]Entry // MaxSeqs tables of MaxSeqPages entries
	Journal   []Event   // the retained events, oldest first
	Dropped   uint64    // events overwritten before the snapshot
}

// Counters are the allocator's event counts.
type Counters struct {
	Allocs, Frees, Hits, Misses, Pressure, Evictions, Inserts uint64
}

// A PageKey identifies a page's contents: the entry of the page before it
// in the sequence that wrote it (EmptyEntry for a sequence's first page)
// and its tokens. It is meaningful only for a page that is, or was, full.
type PageKey struct {
	Parent Entry
	Tokens []uint32
}

// Decode decodes metadata words laid out for c.
func Decode(c Config, w []uint64) (*Snapshot, error) {
	if err := c.Validate(); err != nil {
		return nil, fmt.Errorf("decode: %w", err)
	}
	if len(w) != c.Words() {
		return nil, fmt.Errorf("decode: %d words, want %d", len(w), c.Words())
	}
	s := &Snapshot{
		Config:    c,
		FreeCount: int64(w[WordFreeCount]),
		Step:      w[WordStep],
		Cause:     w[WordCause],
		Counters: Counters{
			Allocs:    w[WordAllocs],
			Frees:     w[WordFrees],
			Hits:      w[WordHits],
			Misses:    w[WordMisses],
			Pressure:  w[WordPressure],
			Evictions: w[WordEvictions],
			Inserts:   w[WordInserts],
		},
		Bitmap: append([]uint64(nil), w[c.bitmapOff():c.clockOff()]...),
		Clock:  append([]uint64(nil), w[c.clockOff():c.pagesOff()]...),
		Hash:   append([]uint64(nil), w[c.hashOff():c.limboOff()]...),
	}
	for _, v := range w[c.pagesOff():c.keysOff()] {
		s.Pages = append(s.Pages, PageWord(v))
	}
	for p := range c.Pages {
		k := w[c.keyOff(p) : c.keyOff(p)+c.keyWords()]
		pk := PageKey{Parent: Entry(k[0]), Tokens: make([]uint32, c.PageTokens)}
		for i := range pk.Tokens {
			pk.Tokens[i] = uint32(k[1+i/2] >> (32 * (i % 2)))
		}
		s.Keys = append(s.Keys, pk)
	}
	n := w[WordLimboLen]
	if n > uint64(c.Pages) {
		return nil, fmt.Errorf("decode: limbo length %d exceeds %d pages", n, c.Pages)
	}
	for _, v := range w[c.limboOff() : c.limboOff()+int(n)] {
		s.Limbo = append(s.Limbo, uint32(v))
	}
	for _, v := range w[c.seqsOff():c.tablesOff()] {
		s.Seqs = append(s.Seqs, SeqWord(v))
	}
	for q := 0; q < c.MaxSeqs; q++ {
		t := make([]Entry, c.MaxSeqPages)
		for i := range t {
			t[i] = Entry(w[c.tablesOff()+q*c.MaxSeqPages+i])
		}
		s.Tables = append(s.Tables, t)
	}
	head := w[WordJournalHead]
	first := uint64(0)
	if head > uint64(c.JournalLen) {
		first = head - uint64(c.JournalLen)
	}
	s.Dropped = first
	for i := first; i < head; i++ {
		off := c.journalOff() + 2*int(i&uint64(c.JournalLen-1))
		s.Journal = append(s.Journal, eventFromWords(w[off], w[off+1]))
	}
	return s, nil
}

// Check verifies the invariants that hold whenever no thread is operating
// on the metadata:
//
//   - no cause code is recorded;
//   - every free page is in the bitmap or in limbo, once, and no other page
//     is in either (I1), and the free count equals the bitmap's population;
//   - an owned or shared page's reference count equals the number of active
//     sequences whose table names it at its current generation, an owned
//     page has one, and every active table entry names such a page (I2, I5);
//   - a cached page is named by no table;
//   - every hash entry names a shared or cached page at its generation and
//     lies on the probe path of that page's key, and every shared or cached
//     page has exactly one entry (I3);
//   - an active sequence's table covers exactly its tokens, and every other
//     sequence's table is empty.
func (s *Snapshot) Check() error {
	c := s.Config
	var errs []error
	fail := func(format string, args ...any) { errs = append(errs, fmt.Errorf(format, args...)) }
	if s.Cause != CauseNone {
		fail("cause code %d recorded", s.Cause)
	}
	pop := 0
	for _, v := range s.Bitmap {
		pop += bits.OnesCount64(v)
	}
	if int64(pop) != s.FreeCount {
		fail("free count %d, bitmap has %d free pages", s.FreeCount, pop)
	}
	inLimbo := make([]int, c.Pages)
	for _, p := range s.Limbo {
		if int(p) >= c.Pages {
			fail("limbo names page %d of %d", p, c.Pages)
			continue
		}
		inLimbo[p]++
	}
	refs := make([]uint32, c.Pages)
	for q, sw := range s.Seqs {
		switch sw.State() {
		case SeqFree, SeqRetired:
			for i, e := range s.Tables[q] {
				if uint64(e) != EmptyEntry {
					fail("%v sequence %d has table entry %d", sw.State(), q, i)
				}
			}
		case SeqActive:
			pages := (int(sw.Len()) + c.PageTokens - 1) / c.PageTokens
			if pages > c.MaxSeqPages {
				fail("sequence %d has %d tokens, more than %d pages", q, sw.Len(), c.MaxSeqPages)
				pages = c.MaxSeqPages
			}
			for i, e := range s.Tables[q] {
				if i >= pages {
					if uint64(e) != EmptyEntry {
						fail("sequence %d has entry %d past its %d tokens", q, i, sw.Len())
					}
					continue
				}
				if uint64(e) == EmptyEntry || int(e.Page()) >= c.Pages {
					fail("sequence %d entry %d names no page", q, i)
					continue
				}
				pw := s.Pages[e.Page()]
				if pw.State() == PageFree || pw.Gen() != e.Gen() {
					fail("sequence %d entry %d names page %d gen %d, which is %v gen %d", q, i, e.Page(), e.Gen(), pw.State(), pw.Gen())
					continue
				}
				refs[e.Page()]++
			}
		default:
			fail("sequence %d in state %v", q, sw.State())
		}
	}
	for p, pw := range s.Pages {
		inBitmap := s.Bitmap[p/64]>>(p%64)&1 == 1
		switch pw.State() {
		case PageFree:
			if pw.Ref() != 0 {
				fail("free page %d has %d references", p, pw.Ref())
			}
			if n := inLimbo[p]; (n == 1) == inBitmap || n > 1 {
				fail("free page %d: in bitmap %v, %d times in limbo", p, inBitmap, n)
			}
		case PageOwned, PageShared, PageCached:
			if inBitmap || inLimbo[p] > 0 {
				fail("%v page %d: in bitmap %v, %d times in limbo", pw.State(), p, inBitmap, inLimbo[p])
			}
			want := pw.Ref()
			if pw.State() == PageCached {
				want = 0
			}
			if want != refs[p] {
				fail("%v page %d has %d references, %d tables name it", pw.State(), p, want, refs[p])
			}
			if pw.State() == PageOwned && pw.Ref() != 1 {
				fail("owned page %d has %d references", p, pw.Ref())
			}
			if pw.State() == PageShared && pw.Ref() == 0 {
				fail("shared page %d has no references", p)
			}
		}
	}
	entries := make([]int, c.Pages)
	mask := uint64(len(s.Hash) - 1)
	for i, v := range s.Hash {
		if v == EmptyEntry || v == tombstone {
			continue
		}
		e := Entry(v)
		if v>>62 != 0 || int(e.Page()) >= c.Pages {
			fail("hash slot %d holds %#x", i, v)
			continue
		}
		p := e.Page()
		pw := s.Pages[p]
		if pw.State() != PageShared && pw.State() != PageCached || pw.Gen() != e.Gen() {
			fail("hash slot %d names page %d gen %d, which is %v gen %d", i, p, e.Gen(), pw.State(), pw.Gen())
			continue
		}
		entries[p]++
		k := s.Keys[p]
		h := hashKey(c.packKey(k.Parent, k.Tokens))
		for j := h & mask; j != uint64(i); j = (j + 1) & mask {
			if s.Hash[j] == EmptyEntry {
				fail("hash slot %d for page %d is past empty slot %d on its probe path", i, p, j)
				break
			}
		}
	}
	for p, pw := range s.Pages {
		if hashed := pw.State() == PageShared || pw.State() == PageCached; hashed && entries[p] != 1 || !hashed && entries[p] != 0 {
			fail("%v page %d has %d hash entries", pw.State(), p, entries[p])
		}
	}
	for i, v := range s.Bitmap {
		if hi := c.Pages - 64*i; hi < 64 && v>>hi != 0 {
			fail("bitmap word %d sets bits past page %d", i, c.Pages)
		}
	}
	return errors.Join(errs...)
}

// Drained reports whether s is the state after every sequence has finished
// and the step has ended: every page free and in the bitmap, or cached, with
// no references (I8). It assumes Check passes.
func (s *Snapshot) Drained() error {
	if len(s.Limbo) != 0 {
		return fmt.Errorf("%d pages in limbo", len(s.Limbo))
	}
	cached := 0
	for _, pw := range s.Pages {
		if pw.State() == PageCached {
			cached++
		}
	}
	if s.FreeCount+int64(cached) != int64(s.Config.Pages) {
		return fmt.Errorf("free count %d and %d cached, want %d", s.FreeCount, cached, s.Config.Pages)
	}
	for q, sw := range s.Seqs {
		if sw.State() == SeqActive {
			return fmt.Errorf("sequence %d still active", q)
		}
	}
	return nil
}

// Encoding of metadata words for files: the magic "KVDV", a version, the
// Config fields, then the words, all little-endian.
const (
	snapshotMagic   = 0x5644564b // "KVDV"
	snapshotVersion = 2
)

// WriteWords writes metadata words laid out for c to w.
func WriteWords(w io.Writer, c Config, words []uint64) error {
	if err := c.Validate(); err != nil {
		return fmt.Errorf("write words: %w", err)
	}
	if len(words) != c.Words() {
		return fmt.Errorf("write words: %d words, want %d", len(words), c.Words())
	}
	bw := bufio.NewWriter(w)
	hdr := []uint32{snapshotMagic, snapshotVersion, uint32(c.Pages), uint32(c.PageTokens), uint32(c.MaxSeqs), uint32(c.MaxSeqPages), uint32(c.JournalLen)}
	if err := binary.Write(bw, binary.LittleEndian, hdr); err != nil {
		return fmt.Errorf("write words: %w", err)
	}
	if err := binary.Write(bw, binary.LittleEndian, words); err != nil {
		return fmt.Errorf("write words: %w", err)
	}
	if err := bw.Flush(); err != nil {
		return fmt.Errorf("write words: %w", err)
	}
	return nil
}

// ReadWords reads metadata words written by WriteWords.
func ReadWords(r io.Reader) (Config, []uint64, error) {
	var hdr [7]uint32
	if err := binary.Read(r, binary.LittleEndian, &hdr); err != nil {
		return Config{}, nil, fmt.Errorf("read words: %w", err)
	}
	if hdr[0] != snapshotMagic {
		return Config{}, nil, fmt.Errorf("read words: bad magic %#x", hdr[0])
	}
	if hdr[1] != snapshotVersion {
		return Config{}, nil, fmt.Errorf("read words: version %d, want %d", hdr[1], snapshotVersion)
	}
	c := Config{Pages: int(hdr[2]), PageTokens: int(hdr[3]), MaxSeqs: int(hdr[4]), MaxSeqPages: int(hdr[5]), JournalLen: int(hdr[6])}
	if err := c.Validate(); err != nil {
		return Config{}, nil, fmt.Errorf("read words: %w", err)
	}
	// Read in chunks, so a header that claims a huge layout costs only the
	// bytes actually present.
	n := c.Words()
	words := make([]uint64, 0, min(n, 1<<16))
	buf := make([]uint64, 1<<12)
	for len(words) < n {
		chunk := buf[:min(len(buf), n-len(words))]
		if err := binary.Read(r, binary.LittleEndian, chunk); err != nil {
			return Config{}, nil, fmt.Errorf("read words: %w", err)
		}
		words = append(words, chunk...)
	}
	return c, words, nil
}
