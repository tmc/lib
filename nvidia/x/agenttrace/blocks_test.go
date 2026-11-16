package agenttrace

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// TestBlocksGolden compares the expansion with vectors computed by a
// standard-library transliteration of the reference trie/blocks.py,
// written and run outside this repository.
func TestBlocksGolden(t *testing.T) {
	var g struct {
		Specs []struct {
			BlockSize int    `json:"block_size"`
			Seed      uint64 `json:"seed"`
			PoolRange [3]int `json:"pool_range"`
		} `json:"specs"`
		Cases []struct {
			Spec   int        `json:"spec"`
			Cycle  uint64     `json:"cycle"`
			Runs   [][]uint64 `json:"runs"`
			N      int        `json:"n"`
			Head   []int      `json:"head"`
			SHA256 string     `json:"sha256"`
		} `json:"cases"`
	}
	readJSON(t, "testdata/blocks-golden.json", &g)
	if len(g.Cases) == 0 {
		t.Fatal("no golden cases")
	}
	for _, c := range g.Cases {
		sp := g.Specs[c.Spec]
		spec := &BlockSpec{Size: sp.BlockSize, Seed: sp.Seed}
		for id := sp.PoolRange[0]; id < sp.PoolRange[1]; id += sp.PoolRange[2] {
			spec.Pool = append(spec.Pool, id)
		}
		b, err := NewBlocks(spec, c.Cycle, nil)
		if err != nil {
			t.Fatal(err)
		}
		runs, err := runs(c.Runs, "runs")
		if err != nil {
			t.Fatal(err)
		}
		got, err := b.Tokens(runs, -1)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != c.N || !reflect.DeepEqual(got[:min(len(got), 12)], c.Head) || TokenIDsSHA256(got) != c.SHA256 {
			t.Errorf("spec %d cycle %d runs %v: got %d tokens %v..., want %d tokens %v...", c.Spec, c.Cycle, c.Runs, len(got), got[:min(len(got), 12)], c.N, c.Head)
		}
	}
}

// TestBlocksProperties checks the properties the reference tests assert.
func TestBlocksProperties(t *testing.T) {
	pool := make([]int, 64)
	for i := range pool {
		pool[i] = 100 + i
	}
	spec := &BlockSpec{Size: 4, Seed: 12345, Pool: pool}
	tokens := func(spec *BlockSpec, cycle uint64, runs []Run, n int) []int {
		t.Helper()
		b, err := NewBlocks(spec, cycle, nil)
		if err != nil {
			t.Fatal(err)
		}
		out, err := b.Tokens(runs, n)
		if err != nil {
			t.Fatal(err)
		}
		return out
	}
	all := tokens(spec, 0, []Run{{0, 3}}, -1)
	if len(all) != 12 {
		t.Fatalf("got %d tokens, want 12", len(all))
	}
	if got := tokens(spec, 0, []Run{{1, 1}}, -1); !reflect.DeepEqual(got, all[4:8]) {
		t.Errorf("a block's content depends on its neighbours: %v != %v", got, all[4:8])
	}
	if got := tokens(spec, 0, []Run{{2, 1}, {0, 1}}, -1); !reflect.DeepEqual(got, append(append([]int{}, all[8:12]...), all[0:4]...)) {
		t.Errorf("runs out of order: %v", got)
	}
	if got := tokens(spec, 0, []Run{{0, 3}}, 10); !reflect.DeepEqual(got, all[:10]) {
		t.Errorf("truncated: %v", got)
	}
	if reflect.DeepEqual(tokens(spec, 1, []Run{{0, 3}}, -1), all) {
		t.Error("replay cycle 1 has the same content as cycle 0")
	}
	if reflect.DeepEqual(tokens(&BlockSpec{Size: 4, Seed: 1, Pool: pool}, 0, []Run{{0, 3}}, -1), all) {
		t.Error("another seed has the same content")
	}
	// A smaller block size gives each block's leading tokens.
	short := tokens(&BlockSpec{Size: 2, Seed: 12345, Pool: pool}, 0, []Run{{0, 3}}, -1)
	if want := []int{all[0], all[1], all[4], all[5], all[8], all[9]}; !reflect.DeepEqual(short, want) {
		t.Errorf("block size 2 = %v, want the leading tokens %v", short, want)
	}
	b, _ := NewBlocks(spec, 0, nil)
	if _, err := b.Tokens([]Run{{0, 1}}, 5); err == nil || !strings.Contains(err.Error(), "requested") {
		t.Errorf("over-long request: err = %v", err)
	}
	if _, err := NewBlocks(&BlockSpec{Size: 4, Seed: 1}, 0, nil); err == nil {
		t.Error("a portable spec without a pool expanded")
	}
	if b, err := NewBlocks(spec, 0, []int{1, 2}); err != nil || !reflect.DeepEqual(mustTokens(t, b, []Run{{0, 3}}), all) {
		t.Error("the spec's own pool does not win")
	}
}

func readJSON(t *testing.T, name string, v any) {
	t.Helper()
	data, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, v); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
}

func mustTokens(t *testing.T, b *Blocks, runs []Run) []int {
	t.Helper()
	out, err := b.Tokens(runs, -1)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestBlocksCoverPoolEvenly(t *testing.T) {
	pool := make([]int, 16)
	for i := range pool {
		pool[i] = 1000 + i
	}
	b, err := NewBlocks(&BlockSpec{Size: 64, Seed: 12345, Pool: pool}, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	counts := map[int]int{}
	for _, x := range mustTokens(t, b, []Run{{0, 2000}}) {
		counts[x]++
	}
	lo, hi := 1<<30, 0
	for _, n := range counts {
		lo, hi = min(lo, n), max(hi, n)
	}
	if len(counts) != 16 || float64(hi)/float64(lo) >= 1.1 {
		t.Errorf("pool coverage: %d ids, max/min %d/%d", len(counts), hi, lo)
	}
}

func TestPoolFromTokenizer(t *testing.T) {
	dir := t.TempDir()
	vocab := map[string]int{}
	for i := 100; i < 170; i++ {
		vocab["t"+string(rune('a'+i%26))+string(rune('a'+i/26))] = i
	}
	tok, _ := json.Marshal(map[string]any{"model": map[string]any{"vocab": vocab}, "added_tokens": []map[string]int{{"id": 164}, {"id": 165}}})
	os.WriteFile(filepath.Join(dir, "tokenizer.json"), tok, 0o644)
	os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"eos_token_id": [166, 167], "pad_token_id": 168, "bos_token_id": null, "vocab_size": 169}`), 0o644)
	pool, err := PoolFromTokenizer(dir)
	if err != nil {
		t.Fatal(err)
	}
	var want []int
	for i := 100; i < 164; i++ {
		want = append(want, i)
	}
	if !reflect.DeepEqual(pool, want) {
		t.Errorf("pool = %v, want %v", pool, want)
	}
}

// TestPublishedTraceExpansion expands sampled generates of the published
// Claude Code traces and compares their digests with those of the
// reference transliteration (testdata/cc). The traces are not in this
// repository: set AGENTTRACE_TRACES to the dataset directory, and
// AGENTTRACE_TOKENIZER to a Llama-3.2-1B model directory for the portable
// trace's pool.
func TestPublishedTraceExpansion(t *testing.T) {
	dir := os.Getenv("AGENTTRACE_TRACES")
	if dir == "" {
		t.Skip("AGENTTRACE_TRACES is not set")
	}
	for _, c := range []struct{ trace, golden, tokenizer string }{
		{"claude-code/cc062126.portable.jsonl", "testdata/cc/golden-portable.jsonl", os.Getenv("AGENTTRACE_TOKENIZER")},
		{"claude-code/cc062126-dsv4-flash.jsonl", "testdata/cc/golden-dsv4-flash.jsonl", ""},
		{"claude-code/cc062126-stationary-full-v1.jsonl", "testdata/cc/golden-stationary.jsonl", ""},
	} {
		t.Run(filepath.Base(c.trace), func(t *testing.T) {
			var pool []int
			if strings.Contains(c.trace, "portable") {
				if c.tokenizer == "" {
					t.Fatal("AGENTTRACE_TOKENIZER is not set")
				}
				var err error
				if pool, err = PoolFromTokenizer(c.tokenizer); err != nil {
					t.Fatal(err)
				}
			}
			type rec struct {
				Task    int    `json:"task"`
				TraceID string `json:"trace_id"`
				Agent   string `json:"agent"`
				Event   int    `json:"event"`
				P0      []any  `json:"prompt_0"`
				O0      []any  `json:"output_0"`
				P3      []any  `json:"prompt_3"`
				O3      []any  `json:"output_3"`
			}
			f, err := os.Open(c.golden)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			want := map[int][]rec{}
			sc := bufio.NewScanner(f)
			n := 0
			for sc.Scan() {
				var r rec
				if err := json.Unmarshal(sc.Bytes(), &r); err != nil {
					t.Fatal(err)
				}
				want[r.Task] = append(want[r.Task], r)
				n++
			}
			if n == 0 {
				t.Fatal("empty golden")
			}
			tf, err := os.Open(filepath.Join(dir, c.trace))
			if err != nil {
				t.Fatal(err)
			}
			defer tf.Close()
			tr := NewReader(tf)
			checked := 0
			for i := 0; len(want) > 0; i++ {
				task, err := tr.Read()
				if err != nil {
					t.Fatalf("task %d: %v", i, err)
				}
				recs, ok := want[i]
				if !ok {
					continue
				}
				delete(want, i)
				for _, r := range recs {
					if task.ID != r.TraceID {
						t.Fatalf("task %d is %q, golden says %q", i, task.ID, r.TraceID)
					}
					a := task.Agent(r.Agent)
					e := &a.Events[r.Event]
					for _, cy := range []struct {
						cycle uint64
						p, o  []any
					}{{0, r.P0, r.O0}, {3, r.P3, r.O3}} {
						b, err := NewBlocks(a.Block, cy.cycle, pool)
						if err != nil {
							t.Fatal(err)
						}
						p := mustTokens(t, b, e.PromptRuns)
						o, err := b.Tokens(e.OutputRuns, e.MaxTokens)
						if err != nil {
							t.Fatal(err)
						}
						if float64(len(p)) != cy.p[0] || TokenIDsSHA256(p) != cy.p[1] || float64(len(o)) != cy.o[0] || TokenIDsSHA256(o) != cy.o[1] {
							t.Errorf("task %d agent %s event %d cycle %d: expansion differs from the reference", i, r.Agent, r.Event, cy.cycle)
						}
						checked++
					}
				}
			}
			t.Logf("%d generate expansions match", checked)
		})
	}
}
