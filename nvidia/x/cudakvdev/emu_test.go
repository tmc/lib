package cudakvdev

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
)

// emuStress is the device counterpart of stress: each thread of one block
// is an actor, __syncthreads separates a step's phases, and thread 0 ends
// the step.
const emuStress = `
__global__ void kvd_stress(unsigned long long* w, unsigned long long* tags, unsigned long long* stale, int steps, unsigned long long seed) {
    const kvd_cfg c = KVD_CFG;
    const int a = threadIdx.x, actors = blockDim.x;
    unsigned long long rng = (seed + 1) * 0x9e3779b97f4a7c15ull + (unsigned long long)a * 0xbf58476d1ce4e5b9ull;
    auto next = [&] { rng = rng * 6364136223846793005ull + 1442695040888963407ull; return (int)(rng >> 33); };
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
                if (kvd_admit(c, w, q) && next() % 2 == 0) kvd_share(c, w, q, next() % c.max_seqs, 1 + next() % 3);
            } else if (op == 1) {
                kvd_finish(c, w, q);
            } else {
                unsigned long long e;
                if (kvd_append(c, w, q, &e) == KVD_OK && e != KVD_EMPTY) kvd_st(&tags[e & 0xffffffffull], e);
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
	if _, err := cudahostemu.Compiler(); err != nil {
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
				out, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
					Source: "#define KVD_CFG " + tt.c.CSource() + "\n" + Source() + emuStress,
					Flags:  []string{fmt.Sprintf("-DKVD_YIELD=%d", seed+1)},
					Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(%d), 0, kvd_stress, w, tags, stale, %d, %dull)", tt.threads, steps, seed),
					Buffers: []cudahostemu.Buffer{
						{Name: "w", CType: "unsigned long long", Data: u64bytes(w)},
						{Name: "tags", CType: "unsigned long long", Data: make([]byte, 8*tt.c.Pages)},
						{Name: "stale", CType: "unsigned long long", Data: make([]byte, 8)},
					},
				})
				if errors.Is(err, cudahostemu.ErrNoCompiler) {
					t.Skip(err)
				}
				if err != nil {
					t.Fatal(err)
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
				if s.Counters.Allocs == 0 || s.Counters.Allocs != s.Counters.Frees {
					t.Fatalf("counters %+v: allocations and frees do not balance", s.Counters)
				}
			})
		}
	}
}

// TestDeviceStaleEntryMisses is TestShareStaleEntryMisses for kvdev.cuh.
func TestDeviceStaleEntryMisses(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	c := Config{Pages: 1, PageTokens: 2, MaxSeqs: 3, MaxSeqPages: 1, JournalLen: 64}
	const kernel = `
__global__ void kvd_stale(unsigned long long* w, unsigned long long* out) {
    const kvd_cfg c = KVD_CFG;
    unsigned long long e;
    kvd_admit(c, w, 0);
    kvd_append(c, w, 0, &e);
    kvd_append(c, w, 0, &e);
    const unsigned long long stale = kvd_ld(&kvd_table(c, w, 0)[0]);
    kvd_finish(c, w, 0);
    kvd_end_step(c, w);
    kvd_admit(c, w, 1);
    kvd_append(c, w, 1, &e);
    kvd_admit(c, w, 2);
    out[0] = e == stale + (1ull << 32);  // the same page, one generation on
    out[1] = kvd_ref(c, w, 2, stale);
}
`
	w, _ := c.Init()
	out, err := cudahostemu.Run(context.Background(), t.TempDir(), cudahostemu.Program{
		Source: "#define KVD_CFG " + c.CSource() + "\n" + Source() + kernel,
		Launch: "eg_emu_launch(dim3(1), dim3(1), 0, kvd_stale, w, out)",
		Buffers: []cudahostemu.Buffer{
			{Name: "w", CType: "unsigned long long", Data: u64bytes(w)},
			{Name: "out", CType: "unsigned long long", Data: make([]byte, 16)},
		},
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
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
