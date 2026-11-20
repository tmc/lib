package servestrategy

import (
	"fmt"
	"strconv"
	"strings"
)

// A Term is a serving strategy as an expression: an operator with an
// argument, wrapping the strategy below it. The innermost term is
// serve(baseline), the Baseline strategy; each operator above it sets
// the fields it owns. A term that applies one operator twice is
// ill-formed.
type Term struct {
	Op  string
	Arg string
	Kid *Term // nil only for serve
}

// The operators and the Strategy fields each sets.
//
//	serve(baseline)              the Baseline strategy
//	precision(p)                 Precision, WeightDType: bf16, bf16+fp8w, f32, f16, fp8
//	kv(k)                        KV: dense, paged, fp8
//	batch(slots=S,wait=W,coalesce=C)  Slots, BatchWaitMS, BurstCoalesceMS
//	chunk(rows=R,prompt=P)       ChunkRows, PromptRowsPerStep, and the
//	                             BurstPrefillTokens and MaxAllocRows that R needs
//	prefix(pool/eviction)        Prefix, Eviction: none, block/E, paged/E
//	green(off|N)                 GreenDecodeSMs
//	attn(tiled|untiled)          UntiledAttention
//	layers(S)                    Stages
//	wavepp(stages=S,waves=W,micro=M)  Stages, Waves, Microbatches
//	pd(off|mixed2|split|dynamic) PDRoles
//	tp(N)                        TensorParallel
//	approx(class)                nothing: marks a lossy rewrite (see Tol)
var ops = map[string]func(s *Strategy, arg string) error{
	"serve": func(s *Strategy, arg string) error {
		if arg != "baseline" {
			return fmt.Errorf("serve(%s): only serve(baseline)", arg)
		}
		return nil
	},
	"precision": func(s *Strategy, arg string) error {
		switch arg {
		case "bf16", "f32", "f16", "fp8":
			s.Precision, s.WeightDType = arg, "bf16"
		case "bf16+fp8w":
			s.Precision, s.WeightDType = "bf16", "fp8"
		default:
			return fmt.Errorf("precision(%s)", arg)
		}
		return nil
	},
	"kv": func(s *Strategy, arg string) error {
		switch arg {
		case "dense", "paged", "fp8":
			s.KV = arg
			return nil
		}
		return fmt.Errorf("kv(%s)", arg)
	},
	"batch": func(s *Strategy, arg string) error {
		kv, err := args(arg, "slots", "wait", "coalesce")
		if err != nil {
			return err
		}
		s.Slots = int(kv["slots"])
		s.BatchWaitMS, s.BurstCoalesceMS = kv["wait"], kv["coalesce"]
		return nil
	},
	"chunk": func(s *Strategy, arg string) error {
		kv, err := args(arg, "rows", "prompt")
		if err != nil {
			return err
		}
		rows := int(kv["rows"])
		s.ChunkRows, s.PromptRowsPerStep = rows, int(kv["prompt"])
		// servesettings requires prefill_rows <= burst_prefill_tokens
		// <= max_alloc_rows, with burst_prefill_tokens >= 512 and
		// max_alloc_rows a multiple of 32 >= 512.
		s.BurstPrefillTokens = max(512, rows)
		s.MaxAllocRows = max(512, (rows+31)/32*32)
		return nil
	},
	"prefix": func(s *Strategy, arg string) error {
		if arg == "none" {
			s.Prefix, s.Eviction = "none", "lru"
			return nil
		}
		pool, ev, ok := strings.Cut(arg, "/")
		if !ok || (pool != "block" && pool != "paged") {
			return fmt.Errorf("prefix(%s)", arg)
		}
		switch ev {
		case "lru", "branch-lru", "predicted-return":
		default:
			return fmt.Errorf("prefix(%s): eviction %q", arg, ev)
		}
		s.Prefix, s.Eviction = pool, ev
		return nil
	},
	"green": func(s *Strategy, arg string) error {
		if arg == "off" {
			s.GreenDecodeSMs = ""
			return nil
		}
		if _, err := strconv.Atoi(arg); err != nil {
			return fmt.Errorf("green(%s)", arg)
		}
		s.GreenDecodeSMs = arg
		return nil
	},
	"invariant": func(s *Strategy, arg string) error {
		switch arg {
		case "off", "on":
			s.BatchInvariant = arg == "on"
			return nil
		}
		return fmt.Errorf("invariant(%s)", arg)
	},
	"attn": func(s *Strategy, arg string) error {
		switch arg {
		case "tiled", "untiled":
			s.UntiledAttention = arg == "untiled"
			return nil
		}
		return fmt.Errorf("attn(%s)", arg)
	},
	"layers": func(s *Strategy, arg string) error {
		n, err := strconv.Atoi(arg)
		if err != nil || n < 1 {
			return fmt.Errorf("layers(%s)", arg)
		}
		s.Stages = n
		return nil
	},
	"wavepp": func(s *Strategy, arg string) error {
		kv, err := args(arg, "stages", "waves", "micro")
		if err != nil {
			return err
		}
		s.Stages, s.Waves, s.Microbatches = int(kv["stages"]), int(kv["waves"]), int(kv["micro"])
		return nil
	},
	"pd": func(s *Strategy, arg string) error {
		switch arg {
		case "off", "mixed2", "split", "dynamic":
			s.PDRoles = arg
			return nil
		}
		return fmt.Errorf("pd(%s)", arg)
	},
	"tp": func(s *Strategy, arg string) error {
		n, err := strconv.Atoi(arg)
		if err != nil || n < 1 {
			return fmt.Errorf("tp(%s)", arg)
		}
		s.TensorParallel = n
		return nil
	},
	"approx": func(s *Strategy, arg string) error { return nil },
}

// args parses "k=v,k=v" with exactly the given keys.
func args(arg string, keys ...string) (map[string]float64, error) {
	m := map[string]float64{}
	for _, kv := range strings.Split(arg, ",") {
		k, v, ok := strings.Cut(kv, "=")
		if !ok {
			return nil, fmt.Errorf("argument %q: want k=v", kv)
		}
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			return nil, fmt.Errorf("argument %q: %v", kv, err)
		}
		m[k] = f
	}
	if len(m) != len(keys) {
		return nil, fmt.Errorf("arguments %q: want %v", arg, keys)
	}
	for _, k := range keys {
		if _, ok := m[k]; !ok {
			return nil, fmt.Errorf("arguments %q: want %v", arg, keys)
		}
	}
	return m, nil
}

// Flatten returns the strategy t describes.
func Flatten(t *Term) (Strategy, error) {
	s := Baseline()
	seen := map[string]bool{}
	var path []*Term
	for u := t; u != nil; u = u.Kid {
		path = append(path, u)
	}
	if len(path) == 0 || path[len(path)-1].Op != "serve" {
		return s, fmt.Errorf("term %s: innermost operator is not serve", t)
	}
	for i := len(path) - 1; i >= 0; i-- {
		u := path[i]
		apply, ok := ops[u.Op]
		if !ok {
			return s, fmt.Errorf("term %s: unknown operator %s", t, u.Op)
		}
		if seen[u.Op] && u.Op != "approx" {
			return s, fmt.Errorf("term %s: operator %s applied twice", t, u.Op)
		}
		seen[u.Op] = true
		if err := apply(&s, u.Arg); err != nil {
			return s, fmt.Errorf("term %s: %w", t, err)
		}
	}
	return s, nil
}

// String returns t in the form op(arg, kid).
func (t *Term) String() string {
	if t == nil {
		return "<nil>"
	}
	if t.Kid == nil {
		return t.Op + "(" + t.Arg + ")"
	}
	return t.Op + "(" + t.Arg + ", " + t.Kid.String() + ")"
}

// BaselineTerm returns the term of Baseline with every operator except
// approx and wavepp explicit at its baseline argument, outermost first:
//
//	invariant(off, precision(bf16, kv(dense, tp(1, pd(off, layers(1,
//	green(off, attn(tiled, prefix(none, chunk(rows=512,prompt=512,
//	batch(slots=8,wait=0,coalesce=0, serve(baseline))))))))))))
//
// Rules rewrite an operator's argument in place, so every dimension
// the search may change appears once.
func BaselineTerm() *Term {
	t := &Term{Op: "serve", Arg: "baseline"}
	for _, w := range [][2]string{
		{"batch", "slots=8,wait=0,coalesce=0"},
		{"chunk", "rows=512,prompt=512"},
		{"prefix", "none"},
		{"attn", "tiled"},
		{"green", "off"},
		{"layers", "1"},
		{"pd", "off"},
		{"tp", "1"},
		{"kv", "dense"},
		{"precision", "bf16"},
		{"invariant", "off"},
	} {
		t = &Term{Op: w[0], Arg: w[1], Kid: t}
	}
	return t
}
