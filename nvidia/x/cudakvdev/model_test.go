package cudakvdev

import (
	"bytes"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudakv"
)

var small = Config{Pages: 12, PageTokens: 4, MaxSeqs: 6, MaxSeqPages: 5, JournalLen: 1 << 12}

func TestConfigValidate(t *testing.T) {
	tests := []struct {
		name string
		c    Config
		want string // error substring, or "" for valid
	}{
		{"small", small, ""},
		{"no pages", Config{0, 16, 1, 1, 1}, "pages"},
		{"no tokens", Config{1, 0, 1, 1, 1}, "page tokens"},
		{"no seqs", Config{1, 16, 0, 1, 1}, "max sequences"},
		{"no table", Config{1, 16, 1, 0, 1}, "max sequence pages"},
		{"journal not power of two", Config{1, 16, 1, 1, 3}, "journal length"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.c.Validate()
			if tt.want == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Validate() = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestWordsRoundTrip(t *testing.T) {
	r, err := NewRegion(small)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range []func() error{
		func() error { return r.Admit(0) },
		func() error { return r.Append(0, 7) },
		func() error { return r.Append(0, 8) },
	} {
		if err := f(); err != nil {
			t.Fatal(err)
		}
	}
	var buf bytes.Buffer
	if err := WriteWords(&buf, small, r.Words()); err != nil {
		t.Fatal(err)
	}
	c, w, err := ReadWords(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if c != small || !slices.Equal(w, r.Words()) {
		t.Fatalf("ReadWords = %+v, %d words; want %+v, the written words", c, len(w), small)
	}
	s, err := Decode(c, w)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Check(); err != nil {
		t.Fatal(err)
	}
	if got := s.Seqs[0].Len(); got != 2 {
		t.Errorf("sequence 0 length %d, want 2", got)
	}
	if p := Entry(s.Tables[0][0]).Page(); !slices.Equal(s.Keys[p].Tokens[:2], []uint32{7, 8}) {
		t.Errorf("page %d key tokens %v, want [7 8 ...]", p, s.Keys[p].Tokens)
	}
}

func TestReadWordsErrors(t *testing.T) {
	var good bytes.Buffer
	w, _ := small.Init()
	if err := WriteWords(&good, small, w); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		b    []byte
		want string
	}{
		{"empty", nil, "EOF"},
		{"magic", append([]byte{1}, good.Bytes()[1:]...), "bad magic"},
		{"truncated", good.Bytes()[:good.Len()-1], "EOF"},
		{"bad config", append(append([]byte(nil), good.Bytes()[:8]...), make([]byte, 20)...), "pages"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := ReadWords(bytes.NewReader(tt.b))
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("ReadWords = %v, want %q", err, tt.want)
			}
		})
	}
	if _, err := Decode(small, w[1:]); err == nil {
		t.Error("Decode of short words succeeded")
	}
}

// FuzzSnapshot checks that malformed metadata yields errors, not panics.
func FuzzSnapshot(f *testing.F) {
	var good bytes.Buffer
	w, _ := small.Init()
	WriteWords(&good, small, w)
	f.Add(good.Bytes())
	f.Fuzz(func(t *testing.T, b []byte) {
		c, w, err := ReadWords(bytes.NewReader(b))
		if err != nil || c.Words() > 1<<16 {
			return
		}
		s, err := Decode(c, w)
		if err != nil {
			return
		}
		s.Check()
		s.Drained()
		Replay(c, s.Journal)
	})
}

// TestCheckFindsCorruption mutates a valid snapshot's words and checks
// that Check reports each mutation.
func TestCheckFindsCorruption(t *testing.T) {
	r, _ := NewRegion(small)
	r.Admit(0)
	var toks []uint32
	for i := range 9 {
		toks = append(toks, uint32(i))
		if err := r.Append(0, uint32(i)); err != nil {
			t.Fatal(err)
		}
	}
	r.Admit(1)
	if n, err := r.Lookup(1, toks); n != 2 || err != nil {
		t.Fatalf("Lookup = %d, %v", n, err)
	}
	r.Admit(2)
	r.Append(2, 100) // one token: freed to limbo
	r.Finish(2)
	r.Admit(3)
	for i := range small.PageTokens { // one full page: cached
		r.Append(3, uint32(200+i))
	}
	r.Finish(3)
	c := small
	tbl0 := c.tablesOff()
	page0 := int(Entry(r.w[tbl0]).Page())
	cached := -1
	slot0 := -1
	for p := range c.Pages {
		if PageWord(r.w[c.pagesOff()+p]).State() == PageCached {
			cached = p
		}
	}
	for i := c.hashOff(); i < c.limboOff(); i++ {
		if Entry(r.w[i]).Page() == uint32(page0) && r.w[i] != EmptyEntry {
			slot0 = i
		}
	}
	if cached < 0 || slot0 < 0 {
		t.Fatalf("cached page %d, hash slot %d: the fixture lacks a cached page or a hash entry", cached, slot0)
	}
	tests := []struct {
		name string
		mut  func(w []uint64)
		want string
	}{
		{"cause", func(w []uint64) { w[WordCause] = CauseDoubleFree }, "cause code"},
		{"free count", func(w []uint64) { w[WordFreeCount]++ }, "free count"},
		{"ref too high", func(w []uint64) { w[c.pagesOff()+page0]++ }, "references"},
		{"ref dropped", func(w []uint64) { w[c.pagesOff()+page0]-- }, "references"},
		{"stale gen", func(w []uint64) { w[tbl0] = uint64(makeEntry(uint32(page0), Entry(w[tbl0]).Gen()+1)) }, "names page"},
		{"page also free", func(w []uint64) { w[c.bitmapOff()+page0/64] |= 1 << (page0 % 64) }, "in bitmap"},
		{"limbo lost", func(w []uint64) { w[WordLimboLen] = 0 }, "free page"},
		{"table past length", func(w []uint64) { w[tbl0+4] = uint64(makeEntry(0, 0)) }, "past its"},
		{"retired table", func(w []uint64) { w[tbl0+2*c.MaxSeqPages] = uint64(makeEntry(0, 0)) }, "retired sequence"},
		{"hash entry lost", func(w []uint64) { w[slot0] = tombstone }, "hash entries"},
		{"hash entry stale", func(w []uint64) { w[slot0] = uint64(makeEntry(uint32(page0), Entry(w[slot0]).Gen()+1)) }, "hash slot"},
		{"hash entry off its path", func(w []uint64) {
			// Move the entry to the last slot of its probe path, past
			// the empty slots between, whatever the hash.
			mask := uint64(c.HashSlots() - 1)
			k := r.key(page0)
			end := c.hashOff() + int((hashKey(k)+mask)&mask)
			if w[end] != EmptyEntry {
				t.Fatal("fixture: the last slot of the probe path is in use")
			}
			w[end], w[slot0] = w[slot0], EmptyEntry
		}, "probe path"},
		{"cached page named", func(w []uint64) {
			w[tbl0+c.MaxSeqPages+2] = uint64(makeEntry(uint32(cached), PageWord(w[c.pagesOff()+cached]).Gen()))
			w[c.seqsOff()+1] += 4 << 32
		}, "cached page"},
	}
	s, err := Decode(c, r.Words())
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Check(); err != nil {
		t.Fatalf("unmutated: %v", err)
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := slices.Clone(r.Words())
			tt.mut(w)
			s, err := Decode(c, w)
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Check(); err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("Check() = %v, want %q", err, tt.want)
			}
		})
	}
}

// TestModelMatchesBlockAllocator drives Model and cudakv.BlockAllocator, an
// independent implementation, with the same random operations and compares
// what they agree on: free pages, table lengths and holder counts, by
// logical position rather than physical page. A cached page counts as free,
// since BlockAllocator has no cache, and every operation ends a step, since
// BlockAllocator frees at once. Each admitted sequence gets tokens no other
// has, except a prefix it looks up from a live sequence, so a lookup hits
// exactly that sequence's pages, which BlockAllocator is told to share.
func TestModelMatchesBlockAllocator(t *testing.T) {
	P := small.PageTokens
	for seed := range uint64(50) {
		rng := rand.New(rand.NewPCG(seed, 1))
		m, _ := NewModel(small)
		a := cudakv.NewBlockAllocator(P, small.Pages)
		live := map[int]bool{}
		hist := map[int][]uint32{}
		next := uint32(0)
		for op := range 400 {
			q := rng.IntN(small.MaxSeqs)
			var what string
			switch {
			case !live[q]:
				what = "admit"
				m.Admit(q)
				hist[q] = nil
				if src := rng.IntN(small.MaxSeqs); live[src] && rng.IntN(2) == 0 {
					what = "lookup"
					n, err := m.Lookup(q, hist[src])
					if err != nil {
						t.Fatal(err)
					}
					if want := min(max(len(hist[src])-1, 0)/P, small.MaxSeqPages); n != want {
						t.Fatalf("seed %d op %d: lookup %d of %d tokens from %d: %d pages, want %d", seed, op, q, len(hist[src]), src, n, want)
					}
					hist[q] = slices.Clone(hist[src][:n*P])
					if err := a.AllocSequence(int64(q), a.Table(int64(src))[:n], n*P); err != nil {
						t.Fatalf("seed %d op %d: AllocSequence: %v", seed, op, err)
					}
				} else if err := a.AllocSequence(int64(q), nil, 0); err != nil {
					t.Fatal(err)
				}
				live[q] = true
			case rng.IntN(8) == 0 || m.Len(q) == small.MaxSeqPages*P:
				what = "finish"
				if err := m.Finish(q); err != nil {
					t.Fatal(err)
				}
				a.FreeSequence(int64(q))
				delete(live, q)
			default:
				what = "append"
				next++
				errM := m.Append(q, next)
				errA := a.AppendToken(int64(q))
				if (errM == nil) != (errA == nil) {
					t.Fatalf("seed %d op %d: append %d: model %v, BlockAllocator %v", seed, op, q, errM, errA)
				}
				if errM == nil {
					hist[q] = append(hist[q], next)
				}
			}
			m.EndStep()
			if m.Free()+m.Cached() != a.NumFreeBlocks() {
				t.Fatalf("seed %d op %d (%s %d): model %d free and %d cached, BlockAllocator %d free", seed, op, what, q, m.Free(), m.Cached(), a.NumFreeBlocks())
			}
			for s := range live {
				mt, at := m.Table(s), a.Table(int64(s))
				if len(mt) != len(at) || m.Len(s) != mustLen(a, s) {
					t.Fatalf("seed %d op %d: sequence %d: model %d pages %d tokens, BlockAllocator %d pages %d tokens",
						seed, op, s, len(mt), m.Len(s), len(at), mustLen(a, s))
				}
				for i := range mt {
					h, _ := a.Holders(at[i])
					if int(m.Ref(mt[i].Page())) != h {
						t.Fatalf("seed %d op %d: sequence %d page %d: model %d references, BlockAllocator %d holders",
							seed, op, s, i, m.Ref(mt[i].Page()), h)
					}
				}
			}
		}
	}
}

func mustLen(a *cudakv.BlockAllocator, s int) int {
	n, _ := a.SequenceLength(int64(s))
	return n
}

// TestModelLimbo checks that a page freed in a step returns to the bitmap
// only when the step ends.
func TestModelLimbo(t *testing.T) {
	c := Config{Pages: 1, PageTokens: 4, MaxSeqs: 2, MaxSeqPages: 1, JournalLen: 16}
	m, _ := NewModel(c)
	m.Admit(0)
	if err := m.Append(0, 1); err != nil {
		t.Fatal(err)
	}
	m.Finish(0)
	m.Admit(1)
	if err := m.Append(1, 1); err != ErrPressure {
		t.Fatalf("Append in the freeing step = %v, want ErrPressure", err)
	}
	m.EndStep()
	if err := m.Append(1, 1); err != nil {
		t.Fatalf("Append after EndStep = %v", err)
	}
}

// TestModelCache checks the life of a full page: cached when its last
// holder finishes, found again by a lookup of the same tokens, not evicted
// in the step it was cached, and evicted, so no longer found, after.
func TestModelCache(t *testing.T) {
	c := Config{Pages: 1, PageTokens: 2, MaxSeqs: 3, MaxSeqPages: 1, JournalLen: 16}
	m, _ := NewModel(c)
	m.Admit(0)
	m.Append(0, 5)
	m.Append(0, 6)
	m.Finish(0)
	if m.Cached() != 1 || m.Free() != 0 {
		t.Fatalf("after finish: %d cached, %d free; want 1, 0", m.Cached(), m.Free())
	}
	m.Admit(1)
	if err := m.Append(1, 9); err != ErrPressure {
		t.Fatalf("Append evicting a page cached this step = %v, want ErrPressure", err)
	}
	m.EndStep()
	if n, _ := m.Lookup(1, []uint32{5, 6, 7}); n != 1 {
		t.Fatalf("Lookup of the cached tokens = %d pages, want 1", n)
	}
	m.Finish(1)
	m.EndStep()
	m.Admit(2)
	if err := m.Append(2, 9); err != nil {
		t.Fatalf("Append evicting a cached page = %v", err)
	}
	m.Admit(0)
	if n, _ := m.Lookup(0, []uint32{5, 6, 7}); n != 0 {
		t.Fatalf("Lookup after eviction = %d pages, want 0", n)
	}
}
