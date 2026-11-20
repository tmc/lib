package servestrategy

import (
	"errors"
	"testing"
)

// ruleContexts are the strategies each rule's rewrites are checked in:
// the baseline and strategies that already changed other fields.
func ruleContexts() []Strategy {
	b := Baseline()
	cached := b
	cached.Prefix = "block"
	small := b
	small.Slots, small.ChunkRows, small.PromptRowsPerStep = 4, 256, 256
	f32 := b
	f32.Precision = "f32"
	inv := b
	inv.BatchInvariant = true
	invCached := cached
	invCached.BatchInvariant = true
	return []Strategy{b, cached, small, f32, inv, invCached}
}

// rewrites returns each (before, after) pair r makes of the matching
// node of BaselineTerm, applied in strategy ctx.
func rewrites(t *testing.T, r Rule, ctx Strategy) [][2]Strategy {
	t.Helper()
	if r.Swap != "" {
		return [][2]Strategy{{ctx, ctx}} // commutation: same fields
	}
	var out [][2]Strategy
	for _, arg := range ruleArgs(r) {
		a := ctx
		if err := ops[r.Op](&a, arg); err != nil {
			t.Fatal(err)
		}
		for _, rw := range r.Rewrite(arg) {
			b := a
			if err := ops[rw.Op](&b, rw.Arg); err != nil {
				t.Fatal(err)
			}
			out = append(out, [2]Strategy{a, b})
		}
	}
	return out
}

// ruleArgs returns the arguments r's operator takes in the saturated
// standard graph: the baseline's and every one a rewrite produces.
func ruleArgs(r Rule) []string {
	args := []string{argOf(BaselineTerm(), r.Op)}
	seen := map[string]bool{args[0]: true}
	for i := 0; i < len(args); i++ {
		for _, rw := range r.Rewrite(args[i]) {
			if rw.Op == r.Op && !seen[rw.Arg] {
				seen[rw.Arg] = true
				args = append(args, rw.Arg)
			}
		}
	}
	return args
}

func argOf(t *Term, op string) string {
	for ; t != nil; t = t.Kid {
		if t.Op == op {
			return t.Arg
		}
	}
	return ""
}

// TestRulesCoverNumerics checks every standard rule against both
// oracles: the numerics table (checkRule) and the toy numerics model.
func TestRulesCoverNumerics(t *testing.T) {
	for _, r := range Rules() {
		if r.Swap == "" {
			for _, arg := range ruleArgs(r) {
				for _, rw := range r.Rewrite(arg) {
					if err := checkRule(r, arg, rw); err != nil {
						t.Errorf("table: %v", err)
					}
				}
			}
		}
		for _, ctx := range ruleContexts() {
			for _, p := range rewrites(t, r, ctx) {
				if got := toyClass(p[0], p[1]); !toyCovers(r.Tol, p[0], p[1], got) {
					t.Errorf("toy: rule %s claims %s, toy observes %s for %s -> %s", r.Name, r.Tol, got, p[0], p[1])
				}
			}
		}
	}
}

// TestToyDistinguishesClasses checks the toy oracle can see each class,
// so a rule passing it is evidence: a chunk change is not bit-identical,
// and an fp8 weight change exceeds the summation bound.
func TestToyDistinguishesClasses(t *testing.T) {
	b := Baseline()
	if got := toyClass(b, b); got.Rank() != 0 {
		t.Errorf("baseline against itself: %s, want exact", got)
	}
	chunk := b
	chunk.ChunkRows, chunk.PromptRowsPerStep = 256, 256
	if got := toyClass(b, chunk); got.String() != BatchVariant.String() {
		t.Errorf("chunk 512 -> 256: %s, want batch-variant", got)
	}
	fp8 := b
	fp8.WeightDType = "fp8"
	if got := toyClass(b, fp8); len(got.Lossy) == 0 {
		t.Errorf("fp8 weights: %s, want lossy", got)
	}
	inv := b
	inv.BatchInvariant = true
	inv4 := inv
	inv4.Slots = 4
	if got := toyClass(inv, inv4); got.Rank() != 0 {
		t.Errorf("slots 8 -> 4, batch-invariant: %s, want exact", got)
	}
	b4 := b
	b4.Slots = 4
	if got := toyClass(b, b4); got.String() != BatchVariant.String() {
		t.Errorf("slots 8 -> 4: %s, want batch-variant", got)
	}
}

// The planted rule mutants: each understates a standard rule's
// tolerance. Both oracles must kill each one on its own.
var ruleMutants = []struct {
	name string
	rule Rule
	// toyBlind is set for a mutant the toy cannot see: it says why,
	// and only the kernel plan and the numerics table check it.
	toyBlind string
}{
	{"fp8-weights-claimed-batch", Rule{
		Name: "weights-fp8", Op: "precision", Tol: BatchVariant,
		Rewrite: func(arg string) []Rewrite {
			if arg != "bf16" {
				return nil
			}
			return []Rewrite{{Op: "precision", Arg: "bf16+fp8w"}}
		},
	}, ""},
	{"chunk-claimed-exact", Rule{
		Name: "chunk-resize", Op: "chunk", Tol: Exact,
		Rewrite: func(arg string) []Rewrite {
			if arg == chunkArg(256, 256) {
				return nil
			}
			return []Rewrite{{Op: "chunk", Arg: chunkArg(256, 256)}}
		},
	}, ""},
	{"fp8-kv-claimed-batch", Rule{
		Name: "kv-fp8", Op: "kv", Tol: BatchVariant,
		Rewrite: func(arg string) []Rewrite {
			if arg != "dense" {
				return nil
			}
			return []Rewrite{{Op: "kv", Arg: "fp8"}}
		},
	}, ""},
	{"prefix-claimed-exact", Rule{
		Name: "prefix-block", Op: "prefix", Tol: Exact,
		Rewrite: func(arg string) []Rewrite {
			if arg != "none" {
				return nil
			}
			return []Rewrite{{Op: "prefix", Arg: "block/lru"}}
		},
	}, ""},
	{"untiled-claimed-batch", Rule{
		Name: "attn-untiled", Op: "attn", Tol: BatchVariant,
		Rewrite: func(arg string) []Rewrite {
			if arg != "tiled" {
				return nil
			}
			return []Rewrite{{Op: "attn", Arg: "untiled"}}
		},
	}, "the toy's tiled and single-row attention differ only by reduction order"},
	{"chunk-claimed-batch-shape", Rule{
		Name: "chunk-resize", Op: "chunk", Tol: BatchShape,
		Rewrite: func(arg string) []Rewrite {
			if arg == chunkArg(256, 256) {
				return nil
			}
			return []Rewrite{{Op: "chunk", Arg: chunkArg(256, 256)}}
		},
	}, ""},
	{"slots-claimed-exact", Rule{
		Name: "batch-shape", Op: "batch", Tol: Exact,
		Rewrite: func(arg string) []Rewrite {
			if arg != "slots=8,wait=0,coalesce=0" {
				return nil
			}
			return []Rewrite{{Op: "batch", Arg: "slots=4,wait=0,coalesce=0"}}
		},
	}, ""},
}

// TestRuleMutantsKilled is the rule kill table: each planted mutant is
// killed by Saturate's numerics-table check and, separately, by the toy
// model.
func TestRuleMutantsKilled(t *testing.T) {
	for _, m := range ruleMutants {
		t.Run(m.name, func(t *testing.T) {
			g, err := NewGraph(BaselineTerm())
			if err != nil {
				t.Fatal(err)
			}
			err = g.Saturate([]Rule{m.rule}, 2)
			table := errors.Is(err, ErrRuleTolerance)
			toy := false
			for _, ctx := range ruleContexts() {
				for _, p := range rewrites(t, m.rule, ctx) {
					if !toyCovers(m.rule.Tol, p[0], p[1], toyClass(p[0], p[1])) {
						toy = true
					}
				}
			}
			t.Logf("mutant %s: table killed=%v toy killed=%v", m.name, table, toy)
			if !table {
				t.Errorf("numerics table did not kill %s (Saturate: %v)", m.name, err)
			}
			switch {
			case m.toyBlind != "" && toy:
				t.Errorf("toy killed %s, which it is marked blind to", m.name)
			case m.toyBlind == "" && !toy:
				t.Errorf("toy model did not kill %s", m.name)
			}
		})
	}
}
