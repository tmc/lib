package cudakvdev

import (
	"fmt"
	"math/bits"
	"math/rand/v2"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
)

// matchReplay checks that m, rebuilt from s's journal, agrees with s: the
// same pages free and in limbo, the same reference counts, and each active
// sequence holding the same pages.
func matchReplay(s *Snapshot, m *Model) error {
	pop := 0
	for _, v := range s.Bitmap {
		pop += bits.OnesCount64(v)
	}
	if m.Free() != pop || m.Limbo() != len(s.Limbo) {
		return fmt.Errorf("replay has %d free and %d in limbo, snapshot %d and %d", m.Free(), m.Limbo(), pop, len(s.Limbo))
	}
	for p, pw := range s.Pages {
		if mp := m.pages[p]; mp.state != pw.State() || mp.gen != pw.Gen() || mp.ref != pw.Ref() {
			return fmt.Errorf("page %d: replay %v gen %d ref %d, snapshot %v gen %d ref %d", p, mp.state, mp.gen, mp.ref, pw.State(), pw.Gen(), pw.Ref())
		}
	}
	for q, sw := range s.Seqs {
		var want []Entry
		if sw.State() == SeqActive {
			n := (int(sw.Len()) + s.Config.PageTokens - 1) / s.Config.PageTokens
			want = slices.Clone(s.Tables[q][:n])
		}
		got := m.Table(q)
		slices.Sort(want)
		slices.Sort(got)
		if !slices.Equal(got, want) {
			return fmt.Errorf("sequence %d: replay holds %v, snapshot %v", q, got, want)
		}
	}
	return nil
}

// randomTokens returns n tokens from an alphabet of two, so that pages
// with the same contents are common.
func randomTokens(rng *rand.Rand, n int) []uint32 {
	t := make([]uint32, n)
	for i := range t {
		t[i] = uint32(rng.IntN(2))
	}
	return t
}

// TestRegionMatchesModel runs one random operation sequence on a Region and
// a Model and checks, after each step, that the region's snapshot passes
// Check, that its journal replays to a model that matches it, and that the
// model run alongside, which picks pages as a one-thread Region does,
// matches it too. Lookups use tokens from a small alphabet, so they hit
// shared and cached pages, and the arena is small, so appends evict.
func TestRegionMatchesModel(t *testing.T) {
	P := small.PageTokens
	var total Counters
	for seed := range uint64(30) {
		rng := rand.New(rand.NewPCG(seed, 2))
		r, _ := NewRegion(small)
		m, _ := NewModel(small)
		var last Counters
		for step := range 60 {
			for range 1 + rng.IntN(6) {
				q := rng.IntN(small.MaxSeqs)
				switch rng.IntN(6) {
				case 0:
					if (r.Admit(q) == nil) != (m.Admit(q) == nil) {
						t.Fatalf("seed %d step %d: admit %d disagrees", seed, step, q)
					}
				case 1:
					if r.Admit(q) != nil || m.Admit(q) != nil {
						continue
					}
					toks := randomTokens(rng, 1+rng.IntN(3*P+1))
					hr, _ := r.Lookup(q, toks)
					hm, _ := m.Lookup(q, toks)
					if hr != hm {
						t.Fatalf("seed %d step %d: lookup %d of %v: region %d pages, model %d", seed, step, q, toks, hr, hm)
					}
				case 2:
					if (r.Finish(q) == nil) != (m.Finish(q) == nil) {
						t.Fatalf("seed %d step %d: finish %d disagrees", seed, step, q)
					}
				default:
					tok := uint32(rng.IntN(2))
					er, em := r.Append(q, tok), m.Append(q, tok)
					if (er == nil) != (em == nil) {
						t.Fatalf("seed %d step %d: append %d: region %v, model %v", seed, step, q, er, em)
					}
					if er != nil && er != ErrPressure && r.w[WordCause] == CauseSeqTooLong {
						r.w[WordCause] = CauseNone // expected: the test overran a table
					}
				}
			}
			if err := r.EndStep(); err != nil {
				t.Fatal(err)
			}
			m.EndStep()
			s, err := Decode(small, r.Words())
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Check(); err != nil {
				t.Fatalf("seed %d step %d: %v", seed, step, err)
			}
			if err := matchReplay(s, m); err != nil {
				t.Fatalf("seed %d step %d: model: %v", seed, step, err)
			}
			last = s.Counters
			rm, err := Replay(small, s.Journal)
			if err != nil {
				t.Fatalf("seed %d step %d: replay: %v", seed, step, err)
			}
			if err := matchReplay(s, rm); err != nil {
				t.Fatalf("seed %d step %d: replay: %v", seed, step, err)
			}
		}
		total.Hits += last.Hits
		total.Evictions += last.Evictions
		total.Inserts += last.Inserts
	}
	t.Logf("30 seeds: %+v", total)
	if total.Hits == 0 || total.Evictions == 0 || total.Inserts == 0 {
		t.Fatalf("counters %+v: the runs did not exercise hits, insertion and eviction", total)
	}
}

// stress runs actors goroutines over r for steps steps. Each actor drives
// its own sequences (q%actors == actor): it admits them, looks up prefixes,
// appends, and finishes them. Tokens come from an alphabet of two, so
// lookups hit pages other actors wrote. Each step also
// reads, from a snapshot of other actors' tables taken at the step's start,
// a tag that each page's allocator wrote; a page reused within the step
// shows up as a tag of another generation. At the end every sequence is
// finished.
func stress(t *testing.T, r *Region, actors, steps int, seed uint64) {
	t.Helper()
	c := r.Config()
	tags := make([]atomic.Uint64, c.Pages)
	var stale atomic.Int64
	var bar sync.WaitGroup
	for step := 0; step <= steps; step++ {
		last := step == steps
		snaps := make([][]Entry, actors)
		for a := range actors {
			rng := rand.New(rand.NewPCG(seed, uint64(step*actors+a)))
			var tbl []Entry
			for range 3 {
				q := rng.IntN(c.MaxSeqs)
				t, _ := r.Table(q)
				tbl = append(tbl, t...)
			}
			snaps[a] = tbl
		}
		for a := range actors {
			bar.Add(1)
			go func() {
				defer bar.Done()
				rng := rand.New(rand.NewPCG(seed, uint64(1<<32+step*actors+a)))
				for q := a; q < c.MaxSeqs; q += actors {
					var err error
					switch op := rng.IntN(10); {
					case last:
						r.Finish(q)
						continue
					case op == 0:
						err = r.Admit(q)
						if err == nil && rng.IntN(2) == 0 {
							_, err = r.Lookup(q, randomTokens(rng, 1+rng.IntN(3*c.PageTokens+1)))
						}
					case op == 1:
						err = r.Finish(q)
					default:
						if err = r.Append(q, uint32(rng.IntN(2))); err == nil {
							if tbl, _ := r.Table(q); len(tbl) > 0 {
								e := tbl[len(tbl)-1]
								if Entry(tags[e.Page()].Load()) != e {
									tags[e.Page()].Store(uint64(e))
								}
							}
						}
					}
					_ = err // admit of an active handle, pressure and the like are expected
					for _, e := range snaps[a] {
						if Entry(tags[e.Page()].Load()) != e {
							stale.Add(1)
						}
					}
				}
			}()
		}
		bar.Wait()
		if r.w[WordCause] == CauseSeqTooLong {
			r.w[WordCause] = CauseNone // expected: a sequence overran its table
		}
		if err := r.EndStep(); err != nil {
			t.Fatal(err)
		}
		s, err := Decode(c, r.Words())
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Check(); err != nil {
			t.Fatalf("seed %d step %d: %v", seed, step, err)
		}
	}
	if n := stale.Load(); n != 0 {
		t.Fatalf("seed %d: %d reads of a page reused within the step", seed, n)
	}
}

// TestRegionConcurrent runs actors concurrently, yielding at random before
// atomic accesses, and checks the invariants after every step, the drained
// state at the end, and that the journal replays to the final state.
func TestRegionConcurrent(t *testing.T) {
	tests := []struct {
		name   string
		c      Config
		actors int
		steps  int
	}{
		{"tight", Config{Pages: 6, PageTokens: 2, MaxSeqs: 6, MaxSeqPages: 4, JournalLen: 1 << 16}, 3, 40},
		{"wide", Config{Pages: 40, PageTokens: 4, MaxSeqs: 48, MaxSeqPages: 8, JournalLen: 1 << 18}, 8, 40},
	}
	seeds := uint64(40)
	if testing.Short() {
		seeds = 5
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var total Counters
			for seed := range seeds {
				r, err := NewRegion(tt.c)
				if err != nil {
					t.Fatal(err)
				}
				rng := rand.New(rand.NewPCG(seed, 3))
				var mu sync.Mutex
				r.m = &atomicMemory{w: r.w, yield: func() {
					mu.Lock()
					y := rng.IntN(4) == 0
					mu.Unlock()
					if y {
						runtime.Gosched()
					}
				}}
				stress(t, r, tt.actors, tt.steps, seed)
				s, err := Decode(tt.c, r.Words())
				if err != nil {
					t.Fatal(err)
				}
				if err := s.Drained(); err != nil {
					t.Fatalf("seed %d: %v", seed, err)
				}
				if s.Dropped != 0 {
					t.Fatalf("seed %d: journal dropped %d events", seed, s.Dropped)
				}
				m, err := Replay(tt.c, s.Journal)
				if err != nil {
					t.Fatalf("seed %d: replay: %v", seed, err)
				}
				if err := matchReplay(s, m); err != nil {
					t.Fatalf("seed %d: %v", seed, err)
				}
				total.Allocs += s.Counters.Allocs
				total.Hits += s.Counters.Hits
				total.Misses += s.Counters.Misses
				total.Frees += s.Counters.Frees
				total.Pressure += s.Counters.Pressure
				total.Evictions += s.Counters.Evictions
				total.Inserts += s.Counters.Inserts
			}
			t.Logf("%d seeds: %+v", seeds, total)
			if total.Allocs == 0 || total.Hits == 0 || total.Pressure == 0 || total.Evictions == 0 || total.Inserts == 0 {
				t.Fatalf("counters %+v: the runs did not exercise allocation, hits, insertion, eviction and pressure", total)
			}
		})
	}
}

// TestStaleEntryMisses checks the generation guard: a reference taken
// through a hash entry read before its page was evicted and reused, as by a
// lookup that stalls across steps, must miss rather than take a reference
// to the page's new owner.
func TestStaleEntryMisses(t *testing.T) {
	c := Config{Pages: 1, PageTokens: 2, MaxSeqs: 3, MaxSeqPages: 1, JournalLen: 64}
	r, _ := NewRegion(c)
	r.Admit(0)
	r.Append(0, 5)
	r.Append(0, 6)
	tbl, _ := r.Table(0)
	stale := tbl[0]
	r.Finish(0) // cached
	r.EndStep()
	r.Admit(1)
	if err := r.Append(1, 9); err != nil { // evicts it
		t.Fatal(err)
	}
	if now, _ := r.Table(1); now[0].Page() != stale.Page() {
		t.Fatalf("page %d reused as %d; the test needs the same page", stale.Page(), now[0].Page())
	}
	r.Admit(2)
	if r.ref(2, stale) {
		t.Fatal("reference through a stale entry succeeded")
	}
	s, _ := Decode(c, r.Words())
	if err := s.Check(); err != nil {
		t.Fatal(err)
	}
	if s.Counters.Evictions != 1 || s.Counters.Hits != 0 {
		t.Fatalf("counters %+v, want 1 eviction and no hits", s.Counters)
	}
}
