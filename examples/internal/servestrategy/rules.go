package servestrategy

import (
	"fmt"
	"strconv"
)

// A Rule rewrites a term node with operator Op into equivalent nodes.
// Tol is the rule's stated equivalence class: how far the rewritten
// strategy's outputs may be from the original's. Before applying a rule,
// Saturate checks Tol against the numerics table (Required) on every
// rewrite it makes, so a rule that understates its tolerance is refused.
type Rule struct {
	Name string
	Op   string
	Tol  Tol
	Why  string

	// Rewrite returns the replacement nodes for a node with argument
	// arg; each keeps the matched node's child. A replacement with Approx
	// set is wrapped as approx(Approx, op(arg, child)).
	Rewrite func(arg string) []Rewrite

	// Swap, if set, makes the rule a commutation instead: op(a,
	// swap(b, x)) becomes swap(b, op(a, x)). Rewrite is then unused.
	Swap string
}

// A Rewrite is one replacement node a rule makes.
type Rewrite struct {
	Op, Arg string
	Approx  string
}

func set(op string, values ...string) func(string) []Rewrite {
	return func(arg string) []Rewrite {
		var r []Rewrite
		for _, v := range values {
			if v != arg {
				r = append(r, Rewrite{Op: op, Arg: v})
			}
		}
		return r
	}
}

func batchArg(slots int, wait, coalesce float64) string {
	return "slots=" + strconv.Itoa(slots) + ",wait=" + strconv.FormatFloat(wait, 'g', -1, 64) + ",coalesce=" + strconv.FormatFloat(coalesce, 'g', -1, 64)
}

func chunkArg(rows, prompt int) string {
	return fmt.Sprintf("rows=%d,prompt=%d", rows, prompt)
}

// The search grids of the standard rules.
var (
	slotGrid  = []int{4, 8, 16}
	waitGrid  = []float64{0, 5}
	chunkGrid = []int{256, 512, 1024}
	greenGrid = []string{"off", "24"}
)

// Rules returns the standard rules. Only the commutation is exact and
// only batch-shape may become exact (between batch-invariant
// strategies); see Tol for why no other rule claims bit identity.
func Rules() []Rule {
	return []Rule{
		{
			Name: "batch-shape", Op: "batch", Tol: BatchShape,
			Why: "slots and gather timers change which requests share a step and its padded width (pdsim.ServeRows)",
			Rewrite: func(arg string) []Rewrite {
				kv, err := args(arg, "slots", "wait", "coalesce")
				if err != nil {
					return nil
				}
				var r []Rewrite
				for _, s := range slotGrid {
					for _, w := range waitGrid {
						if a := batchArg(s, w, kv["coalesce"]); a != arg {
							r = append(r, Rewrite{Op: "batch", Arg: a})
						}
					}
				}
				return r
			},
		},
		{
			Name: "chunk-resize", Op: "chunk", Tol: BatchVariant,
			Why: "a prefill chunk boundary changes the attention and GEMM row blocks a prompt is reduced in",
			Rewrite: func(arg string) []Rewrite {
				var r []Rewrite
				for _, k := range chunkGrid {
					if a := chunkArg(k, min(k, 512)); a != arg {
						r = append(r, Rewrite{Op: "chunk", Arg: a})
					}
				}
				return r
			},
		},
		{
			Name: "prefix-block", Op: "prefix", Tol: BatchVariant,
			Why:     "a cache hit prefills only the uncached suffix, in different chunks; cached KV is the same values (the block cache stores the bf16 KV it computed)",
			Rewrite: set("prefix", "none", "block/lru", "block/branch-lru", "block/predicted-return"),
		},
		{
			Name: "prefix-paged", Op: "prefix", Tol: BatchVariant,
			Why:     "the paged radix cache, the generic backend's; legal only with -precision f32 (serving_backend_linux.go:302)",
			Rewrite: set("prefix", "none", "paged/lru"),
		},
		{
			Name: "green-split", Op: "green", Tol: BatchVariant,
			Why:     "decode and prefill run on SM partitions as separate steps",
			Rewrite: set("green", greenGrid...),
		},
		{
			Name: "attn-untiled", Op: "attn", Tol: Form("prefill-attention"),
			Why:     "prompt rows move from the tiled prefill attention kernel to the decode rows' single-row kernel: the same function in another form",
			Rewrite: set("attn", "tiled", "untiled"),
		},
		{
			Name: "split-layers", Op: "layers", Tol: BatchVariant,
			Why:     "a stage hand-off is a copy, but PP was only measured exact (256/256 on one GB10), not proved",
			Rewrite: set("layers", "1", "2"),
		},
		{
			Name: "pp-to-wavepp", Op: "layers", Tol: BatchVariant,
			Why: "WavePP reconciles per-stage prefix endpoints; outputs need e_s == e_t, not proved",
			Rewrite: func(arg string) []Rewrite {
				if arg == "1" {
					return nil
				}
				return []Rewrite{{Op: "wavepp", Arg: "stages=" + arg + ",waves=2,micro=4"}}
			},
		},
		{
			Name: "pd-split", Op: "pd", Tol: BatchVariant,
			Why:     "prefill on one GPU, decode on another: the KV hand-off is a copy, the step composition is not the baseline's",
			Rewrite: set("pd", "off", "split"),
		},
		{
			Name: "tensor-parallel", Op: "tp", Tol: BatchVariant,
			Why:     "partial sums across ranks reduce in a different order",
			Rewrite: set("tp", "1", "2"),
		},
		{
			Name: "weights-fp8", Op: "precision", Tol: Lossy("weight_dtype"),
			Why: "fp8 weight storage rounds every weight",
			Rewrite: func(arg string) []Rewrite {
				if arg != "bf16" {
					return nil
				}
				return []Rewrite{{Op: "precision", Arg: "bf16+fp8w", Approx: "weight_dtype"}}
			},
		},
		{
			Name: "weights-f32", Op: "precision", Tol: Lossy("precision"),
			Why: "f32 serves unrounded weights on the generic backend: more precise, still not the bf16 baseline's outputs",
			Rewrite: func(arg string) []Rewrite {
				if arg != "bf16" {
					return nil
				}
				return []Rewrite{{Op: "precision", Arg: "f32", Approx: "precision"}}
			},
		},
		{
			Name: "batch-invariant", Op: "invariant", Tol: BatchVariant,
			Why: "batch-invariant kernels fix a reduction order per row, which is not the baseline's order",
			Rewrite: func(arg string) []Rewrite {
				if arg != "off" {
					return nil
				}
				return []Rewrite{{Op: "invariant", Arg: "on"}}
			},
		},
		{
			Name: "kv-paged", Op: "kv", Tol: BatchVariant,
			Why: "the paged KV engine holds the same float32 values in blocks; the paged prefix cache needs it",
			Rewrite: func(arg string) []Rewrite {
				if arg != "dense" {
					return nil
				}
				return []Rewrite{{Op: "kv", Arg: "paged"}}
			},
		},
		{
			Name: "kv-fp8", Op: "kv", Tol: Lossy("kv"),
			Why: "fp8 KV storage rounds every cached key and value",
			Rewrite: func(arg string) []Rewrite {
				if arg != "dense" {
					return nil
				}
				return []Rewrite{{Op: "kv", Arg: "fp8", Approx: "kv"}}
			},
		},
		{
			Name: "commute-chunk-batch", Op: "chunk", Swap: "batch", Tol: Exact,
			Why: "operators set disjoint fields, so the order of chunk and batch leaves the flattened strategy, and so the server's settings, unchanged",
		},
	}
}

// checkRule reports an error if r's stated tolerance does not cover a
// rewrite it makes of a node with operator r.Op and argument arg. Each
// side is applied to Baseline; only the fields the two nodes set can
// differ, so the comparison is exact.
func checkRule(r Rule, arg string, rw Rewrite) error {
	a, b := Baseline(), Baseline()
	if err := ops[r.Op](&a, arg); err != nil {
		return fmt.Errorf("rule %s: %w", r.Name, err)
	}
	if err := ops[rw.Op](&b, rw.Arg); err != nil {
		return fmt.Errorf("rule %s: %w", r.Name, err)
	}
	return checkCovers("rule "+r.Name+" "+r.Op+"("+arg+") => "+rw.Op+"("+rw.Arg+")", r.Tol, a, b)
}
