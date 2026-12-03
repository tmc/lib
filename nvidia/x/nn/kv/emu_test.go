package kv

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	nnhostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// emuStress is the device counterpart of stress: each thread of one block
// is an actor, __syncthreads separates a step's phases, and thread 0 ends
// the step.
const emuStress = `
__global__ void kvd_stress(unsigned long long* w, unsigned long long* tags, unsigned long long* stale, int* prefix_hits, int steps, unsigned long long seed) {
    const kvd_cfg c = KVD_CFG;
    const int a = threadIdx.x, actors = blockDim.x;
    unsigned long long rng = (seed + 1) * 0x9e3779b97f4a7c15ull + (unsigned long long)a * 0xbf58476d1ce4e5b9ull;
    auto next = [&] { rng = rng * 6364136223846793005ull + 1442695040888963407ull; return (int)(rng >> 33); };
    // Publish a prefix outside the random token alphabet, then have another
    // actor look it up before a competing allocation can evict it.
    unsigned int prefix[64 + 1] = {2};
    if (a == 0) {
        unsigned long long e;
        kvd_admit(c, w, 0);
        for (int i = 0; i < c.page_tokens; ++i) kvd_append(c, w, 0, prefix[i], &e);
        kvd_finish(c, w, 0);
    }
    __syncthreads();
    if (a == 1) {
        kvd_admit(c, w, 1);
        *prefix_hits = kvd_lookup(c, w, 1, prefix, c.page_tokens + 1);
        kvd_finish(c, w, 1);
    }
    __syncthreads();
    unsigned long long snap[32];
    for (int step = 0; step <= steps; ++step) {
        const bool last = step == steps;
        int ns = 0;
        for (int k = 0; k < 3; ++k) {
            const int q = next() % c.max_seqs;
            const unsigned long long sw = kvd_ld(&w[c.seqs_off + q]);
            if ((sw & 0xff) != KVD_SEQ_ACTIVE) continue;
            const int pages = (int)(((sw >> 32) + c.page_tokens - 1) / c.page_tokens);
            for (int i = 0; i < pages && ns < 32; ++i) snap[ns++] = kvd_ld(&kvd_table(c, w, q)[i]);
        }
        __syncthreads();
        for (int q = a; q < c.max_seqs; q += actors) {
            const int op = next() % 10;
            if (last) {
                kvd_finish(c, w, q);
                continue;
            }
            if (op == 0) {
                if (kvd_admit(c, w, q) && next() % 2 == 0) {
                    unsigned int toks[3 * 64 + 1];
                    const int n = 1 + next() % (3 * c.page_tokens + 1);
                    for (int i = 0; i < n; ++i) toks[i] = next() % 2;
                    kvd_lookup(c, w, q, toks, n);
                }
            } else if (op == 1) {
                kvd_finish(c, w, q);
            } else {
                unsigned long long e;
                if (kvd_append(c, w, q, next() % 2, &e) == KVD_OK && e != KVD_EMPTY) kvd_st(&tags[e & 0xffffffffull], e);
            }
            for (int i = 0; i < ns; ++i)
                if (kvd_ld(&tags[snap[i] & 0xffffffffull]) != snap[i]) kvd_add(stale, 1);
        }
        __syncthreads();
        if (a == 0) {
            kvd_cas(&w[KVD_CAUSE], KVD_CAUSE_SEQ_TOO_LONG, 0);  // expected: a sequence overran its table
            kvd_end_step(c, w);
        }
        __syncthreads();
    }
}
`

func u64bytes(w []uint64) []byte {
	b := make([]byte, 8*len(w))
	for i, v := range w {
		binary.LittleEndian.PutUint64(b[8*i:], v)
	}
	return b
}

func bytesU64(b []byte) []uint64 {
	w := make([]uint64, len(b)/8)
	for i := range w {
		w[i] = binary.LittleEndian.Uint64(b[8*i:])
	}
	return w
}

// TestDeviceSourceOnHostEmu runs kvdev.cuh on cudahostemu, one host thread
// per actor, yielding at random before atomic accesses, and checks the final
// metadata: the invariants, the drained state, no page reused within a step
// under a reader, and a journal that replays to the final state. The
// emulator's atomics and fences are sequentially consistent, so this finds
// logic races only, not missing fences.
func TestDeviceSourceOnHostEmu(t *testing.T) {
	if _, err := nnhostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	tests := []struct {
		name    string
		c       Config
		threads int
	}{
		{"tight", Config{Pages: 6, PageTokens: 2, MaxSeqs: 12, MaxSeqPages: 4, JournalLen: 1 << 14}, 6},
		{"wide", Config{Pages: 40, PageTokens: 4, MaxSeqs: 64, MaxSeqPages: 8, JournalLen: 1 << 16}, 32},
	}
	seeds := 3
	if testing.Short() {
		seeds = 1
	}
	for _, tt := range tests {
		for seed := range seeds {
			t.Run(fmt.Sprintf("%s/seed%d", tt.name, seed), func(t *testing.T) {
				t.Parallel()
				w, _ := tt.c.Init()
				const steps = 30
				out, err := nnhostemu.Run(context.Background(), t.TempDir(), nnhostemu.Program{
					Source: "#define KVD_CFG " + tt.c.CSource() + "\n" + Source() + emuStress,
					Flags:  []string{fmt.Sprintf("-DKVD_YIELD=%d", seed+1)},
					Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(%d), 0, kvd_stress, w, tags, stale, prefix_hits, %d, %dull)", tt.threads, steps, seed),
					Buffers: []nnhostemu.Buffer{
						{Name: "w", CType: "unsigned long long", Data: u64bytes(w)},
						{Name: "tags", CType: "unsigned long long", Data: make([]byte, 8*tt.c.Pages)},
						{Name: "stale", CType: "unsigned long long", Data: make([]byte, 8)},
						{Name: "prefix_hits", CType: "int", Data: make([]byte, 4)},
					},
				})
				if errors.Is(err, nnhostemu.ErrNoCompiler) {
					t.Skip(err)
				}
				if err != nil {
					t.Fatal(err)
				}
				if got := int32(binary.LittleEndian.Uint32(out["prefix_hits"])); got != 1 {
					t.Fatalf("published prefix lookup = %d pages, want 1", got)
				}
				s, err := Decode(tt.c, bytesU64(out["w"]))
				if err != nil {
					t.Fatal(err)
				}
				if err := s.Check(); err != nil {
					t.Fatal(err)
				}
				if err := s.Drained(); err != nil {
					t.Fatal(err)
				}
				if n := binary.LittleEndian.Uint64(out["stale"]); n != 0 {
					t.Fatalf("%d reads of a page reused within the step", n)
				}
				if s.Dropped != 0 {
					t.Fatalf("journal dropped %d events", s.Dropped)
				}
				m, err := Replay(tt.c, s.Journal)
				if err != nil {
					t.Fatalf("replay: %v", err)
				}
				if err := matchReplay(s, m); err != nil {
					t.Fatal(err)
				}
				if s.Step != steps+1 {
					t.Fatalf("step = %d, want %d", s.Step, steps+1)
				}
				t.Logf("counters %+v", s.Counters)
				if s.Counters.Allocs == 0 || s.Counters.Hits == 0 || s.Counters.Evictions == 0 {
					t.Fatalf("counters %+v: the run did not exercise allocation, hits and eviction", s.Counters)
				}
			})
		}
	}
}

// TestDeviceStaleEntryMisses is TestStaleEntryMisses for kvdev.cuh.
func TestDeviceStaleEntryMisses(t *testing.T) {
	if _, err := nnhostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	c := Config{Pages: 1, PageTokens: 2, MaxSeqs: 3, MaxSeqPages: 1, JournalLen: 64}
	const kernel = `
__global__ void kvd_stale(unsigned long long* w, unsigned long long* out) {
    const kvd_cfg c = KVD_CFG;
    unsigned long long e;
    kvd_admit(c, w, 0);
    kvd_append(c, w, 0, 5, &e);
    kvd_append(c, w, 0, 6, &e);
    const unsigned long long stale = kvd_ld(&kvd_table(c, w, 0)[0]);
    kvd_finish(c, w, 0);  // cached
    kvd_end_step(c, w);
    kvd_admit(c, w, 1);
    kvd_append(c, w, 1, 9, &e);  // evicts it
    kvd_admit(c, w, 2);
    out[0] = e == stale + (1ull << 32);  // the same page, one generation on
    out[1] = kvd_ref(c, w, 2, stale);
}
`
	w, _ := c.Init()
	out, err := nnhostemu.Run(context.Background(), t.TempDir(), nnhostemu.Program{
		Source: "#define KVD_CFG " + c.CSource() + "\n" + Source() + kernel,
		Launch: "eg_emu_launch(dim3(1), dim3(1), 0, kvd_stale, w, out)",
		Buffers: []nnhostemu.Buffer{
			{Name: "w", CType: "unsigned long long", Data: u64bytes(w)},
			{Name: "out", CType: "unsigned long long", Data: make([]byte, 16)},
		},
	})
	if errors.Is(err, nnhostemu.ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	o := bytesU64(out["out"])
	if o[0] != 1 {
		t.Fatal("the page was not reused at the next generation; the test checks nothing")
	}
	if o[1] != 0 {
		t.Fatal("reference through a stale entry succeeded")
	}
	s, err := Decode(c, bytesU64(out["w"]))
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Check(); err != nil {
		t.Fatal(err)
	}
}

// TestDeviceMatchesRegion runs random operations on one thread of
// kvdev.cuh and on a Region and compares their metadata word for word, so
// the device's hashing, key packing, probing and CLOCK agree with the
// reference's.
func TestDeviceMatchesRegion(t *testing.T) {
	if _, err := nnhostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	c := Config{Pages: 5, PageTokens: 3, MaxSeqs: 4, MaxSeqPages: 3, JournalLen: 1 << 10}
	for seed := range uint64(4) {
		t.Run(fmt.Sprint("seed", seed), func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewPCG(seed, 4))
			r, _ := NewRegion(c)
			w, _ := c.Init()
			var body strings.Builder
			for range 500 {
				q := rng.IntN(c.MaxSeqs)
				switch rng.IntN(8) {
				case 0, 1:
					if r.Admit(q) != nil {
						continue
					}
					fmt.Fprintf(&body, "kvd_admit(c, w, %d);\n", q)
					toks := randomTokens(rng, 1+rng.IntN(3*c.PageTokens+1))
					r.Lookup(q, toks)
					fmt.Fprintf(&body, "{ const unsigned int t[] = {%s}; kvd_lookup(c, w, %d, t, %d); }\n",
						strings.Trim(strings.Join(strings.Fields(fmt.Sprint(toks)), ", "), "[]"), q, len(toks))
				case 2:
					r.Finish(q)
					fmt.Fprintf(&body, "kvd_finish(c, w, %d);\n", q)
				case 3:
					r.EndStep()
					fmt.Fprintf(&body, "kvd_end_step(c, w);\n")
				default:
					tok := uint32(rng.IntN(2))
					r.Append(q, tok)
					fmt.Fprintf(&body, "kvd_append(c, w, %d, %d, &e);\n", q, tok)
				}
			}
			kernel := "__global__ void kvd_seq(unsigned long long* w) {\nconst kvd_cfg c = KVD_CFG;\nunsigned long long e;\n" + body.String() + "}\n"
			out, err := nnhostemu.Run(context.Background(), t.TempDir(), nnhostemu.Program{
				Source: "#define KVD_CFG " + c.CSource() + "\n" + Source() + kernel,
				Launch: "eg_emu_launch(dim3(1), dim3(1), 0, kvd_seq, w)",
				Buffers: []nnhostemu.Buffer{
					{Name: "w", CType: "unsigned long long", Data: u64bytes(w)},
				},
			})
			if errors.Is(err, nnhostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			got := bytesU64(out["w"])
			for i, v := range r.Words() {
				if got[i] != v {
					t.Fatalf("word %d: device %#x, region %#x", i, got[i], v)
				}
			}
			s, _ := Decode(c, got)
			t.Logf("counters %+v", s.Counters)
			if s.Counters.Hits == 0 || s.Counters.Evictions == 0 || s.Counters.Inserts == 0 {
				t.Fatalf("counters %+v: the run did not exercise hits, insertion and eviction", s.Counters)
			}
		})
	}
}
