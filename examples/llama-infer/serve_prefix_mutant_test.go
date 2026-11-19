//go:build !tpu

package main

import (
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/eval/agenttrace"
)

// longSessionPrompts returns the prompts of a small long-session trace,
// each with a leading BOS token, interleaved turn by turn across its
// conversations as concurrent conversations reach a server.
func longSessionPrompts(t *testing.T) [][]int32 {
	return longSessionPromptsOf(t, 6, 6, 512)
}

// longSessionPromptsOf is longSessionPrompts for a trace of
// conversations of turns turns, with the given median prompt length.
func longSessionPromptsOf(t *testing.T, conversations, turns, median int) [][]int32 {
	t.Helper()
	c := agenttrace.DefaultLongSession()
	c.MedianTokens, c.Turns = median, turns
	var b strings.Builder
	if err := agenttrace.Generate(&b, agenttrace.SynthConfig{Shape: agenttrace.LongSession, Tasks: conversations, Seed: 1, LongSession: &c}); err != nil {
		t.Fatal(err)
	}
	tasks, err := agenttrace.ReadAll(strings.NewReader(b.String()))
	if err != nil {
		t.Fatal(err)
	}
	pool := make([]int, 4096)
	for i := range pool {
		pool[i] = 2 + i
	}
	expand := agenttrace.BlockPrompter(0, pool)
	var convs [][][]int32
	for _, task := range tasks {
		a := task.Agents[0]
		var turns [][]int32
		for i, e := range a.Events {
			if e.Kind != agenttrace.KindGenerate {
				continue
			}
			p, _, err := expand(task, a, i)
			if err != nil {
				t.Fatal(err)
			}
			prompt := []int32{1}
			for _, id := range p {
				prompt = append(prompt, int32(id))
			}
			turns = append(turns, prompt)
		}
		convs = append(convs, turns)
	}
	var out [][]int32
	for k := 0; ; k++ {
		n := len(out)
		for _, turns := range convs {
			if k < len(turns) {
				out = append(out, turns[k])
			}
		}
		if len(out) == n {
			return out
		}
	}
}

// prefixServeReport is what serving a sequence of prompts showed.
type prefixServeReport struct {
	cached     []int  // tokens reused per request
	wrongReuse int    // requests that reused keys and values of other tokens
	phantom    int    // requests that reused more than an ideal cache held
	reused     uint64 // tokens reused in all
	hits       uint64 // prefix_cache_hits_tokens
	total      uint64 // prefix_cache_total_tokens
	ideal      uint64 // tokens an ideal cache could have served (h* numerator)
}

// servePrefixPrompts serves prompts one at a time, as the serving loop and
// the CUDA backend drive the slot ledger and the block pool, without a
// device: it picks a slot, matches in place and in the pool, and stores
// the prompt. It checks each reuse against the tokens the reused keys and
// values were computed from, and counts what an ideal cache could serve.
func servePrefixPrompts(t *testing.T, prompts [][]int32, slots int) prefixServeReport {
	t.Helper()
	kv := newServeSlotKV(slots)
	state := newServePrefixCacheState(64, 4096)
	reg, err := agenttrace.NewRegistry(servePrefixBlockTokens)
	if err != nil {
		t.Fatal(err)
	}
	free := make([]int, slots)
	for i := range free {
		free[i] = i
	}
	var rep prefixServeReport
	for _, prompt := range prompts {
		idx, matched := kv.selectFreeSlot(free, prompt, true)
		slot := free[idx]
		kv.onAcquire(slot, matched)
		resident := slices.Clone(kv.slots[slot].tokens)
		slotCached := min(matched, kv.matchedPrefix(slot, prompt))
		cached, usePool, match := state.observePromptWithSlot(prompt, slotCached, true)
		switch {
		case usePool:
			// The pool checks every block's tokens itself.
			if match.CachedTokens != cached {
				t.Fatalf("pool match %d tokens, cached %d", match.CachedTokens, cached)
			}
		case cached > len(resident) || !slices.Equal(resident[:cached], prompt[:cached]):
			rep.wrongReuse++
		}
		ids := make([]int, len(prompt))
		for i, id := range prompt {
			ids[i] = int(id)
		}
		ideal := reg.Match(ids)
		reg.Insert(ids)
		if cached > ideal {
			rep.phantom++
		}
		rep.ideal += uint64(ideal)
		rep.reused += uint64(cached)
		rep.cached = append(rep.cached, cached)
		state.storeBlocks(prompt, len(prompt))
		kv.commitPrompt(slot, prompt)
	}
	rep.hits, rep.total, _ = state.counters()
	return rep
}

// TestPrefixMutantsDetectable serves the prompts of a long-session trace on
// two slots, so conversations share slots, and checks that each planted
// mutant fails a check the honest cache passes:
//
//   - the reuse mutant reuses keys and values computed from other tokens,
//     on requests where an ideal cache held nothing to reuse, and so skips
//     prefill the honest cache does; on a device its outputs diverge,
//     which this test cannot show;
//   - the counter mutant reports more hits than it reused and more than
//     an ideal cache could serve (h > h*), while it reuses exactly what
//     the honest cache does.
//
// The honest cache never reports more hits than it reused or than the
// ideal cache held. The reuse mutant may or may not push h above h*,
// depending on how much the honest cache misses, so that is not checked.
func TestPrefixMutantsDetectable(t *testing.T) {
	prompts := longSessionPrompts(t)
	tests := []struct {
		name           string
		reuse, counter bool
		wrongReuse     bool // reuses keys and values of other tokens
		miscounts      bool // reports hits it did not reuse
		aboveIdeal     bool // reports more hits than an ideal cache could serve (checked if set)
		sameReuse      bool // reuses exactly what the honest cache does
		moreReuse      bool // reuses at least as much on every request, more in all
	}{
		{"none", false, false, false, false, false, true, false},
		{"reuse", true, false, true, false, false, false, true},
		{"counter", false, true, false, true, true, true, false},
	}
	servePrefixReuseMutant, servePrefixCounterMutant = false, false
	honest := servePrefixPrompts(t, prompts, 2)
	if honest.wrongReuse != 0 || honest.phantom != 0 || honest.hits != honest.reused || honest.hits > honest.ideal {
		t.Fatalf("honest cache: %d wrong reuses, %d beyond ideal, %d hits, %d reused, ideal %d",
			honest.wrongReuse, honest.phantom, honest.hits, honest.reused, honest.ideal)
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Cleanup(func() { servePrefixReuseMutant, servePrefixCounterMutant = false, false })
			servePrefixReuseMutant, servePrefixCounterMutant = tt.reuse, tt.counter
			got := servePrefixPrompts(t, prompts, 2)
			if got.reused == 0 {
				t.Fatal("nothing reused: the workload does not exercise the cache")
			}
			if wrong := got.wrongReuse > 0 || got.phantom > 0; wrong != tt.wrongReuse {
				t.Errorf("%d requests reused other tokens' keys and values, %d more than an ideal cache held; want any=%v", got.wrongReuse, got.phantom, tt.wrongReuse)
			}
			if miscounts := got.hits != got.reused; miscounts != tt.miscounts {
				t.Errorf("reported %d hits, reused %d tokens; want miscounting=%v", got.hits, got.reused, tt.miscounts)
			}
			if above := got.hits > got.ideal; tt.aboveIdeal && !above {
				t.Errorf("reported %d hits of %d tokens, ideal %d; want h > h* = %v", got.hits, got.total, got.ideal, tt.aboveIdeal)
			}
			if same := slices.Equal(got.cached, honest.cached); same != tt.sameReuse {
				t.Errorf("reuse same as honest = %v, want %v", same, tt.sameReuse)
			}
			more := got.reused > honest.reused
			for i, n := range got.cached {
				more = more && n >= honest.cached[i]
			}
			if more != tt.moreReuse {
				t.Errorf("reused %d tokens, honest %d: more on every request = %v, want %v", got.reused, honest.reused, more, tt.moreReuse)
			}
		})
	}
}

// TestPrefixMutantsGated checks that a default build cannot turn a mutant
// on: no non-test file assigns one, and only a file whose build constraint
// requires the mutant's tag declares it with an initial value.
func TestPrefixMutantsGated(t *testing.T) {
	tags := map[string]string{
		"servePrefixReuseMutant":   "prefixmutant_reuse",
		"servePrefixCounterMutant": "prefixmutant_counter",
	}
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	planted := map[string]bool{}
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		src, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, name, src, parser.ParseComments)
		if err != nil {
			t.Fatal(err)
		}
		var expr constraint.Expr
		for _, g := range f.Comments {
			if g.Pos() >= f.Package {
				break
			}
			for _, c := range g.List {
				if constraint.IsGoBuild(c.Text) {
					if expr, err = constraint.Parse(c.Text); err != nil {
						t.Fatalf("%s: %v", name, err)
					}
				}
			}
		}
		ast.Inspect(f, func(n ast.Node) bool {
			var targets []ast.Expr
			switch n := n.(type) {
			case *ast.AssignStmt:
				targets = n.Lhs
			case *ast.IncDecStmt:
				targets = []ast.Expr{n.X}
			case *ast.UnaryExpr:
				if n.Op == token.AND {
					targets = []ast.Expr{n.X}
				}
			case *ast.ValueSpec:
				for _, id := range n.Names {
					tag, ok := tags[id.Name]
					if !ok || len(n.Values) == 0 {
						continue
					}
					if expr == nil || !requiresTag(expr, tag) {
						t.Errorf("%s: %s given a value in a file that does not require tag %s", fset.Position(id.Pos()), id.Name, tag)
					}
					planted[id.Name] = true
				}
			}
			for _, e := range targets {
				if id, ok := e.(*ast.Ident); ok && tags[id.Name] != "" {
					t.Errorf("%s: non-test code assigns %s", fset.Position(id.Pos()), id.Name)
				}
			}
			return true
		})
	}
	for v, tag := range tags {
		if !planted[v] {
			t.Errorf("no file built with tag %s plants %s", tag, v)
		}
	}
}
