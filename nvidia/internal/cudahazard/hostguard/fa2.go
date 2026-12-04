package hostguard

import (
	"regexp"
	"strings"
)

// FA2 holds clauses for FlashAttention-2's host API,
// csrc/flash_attn/flash_api.cpp. Each obligation states the
// precondition its issue reports as violated. The recognizers were
// written with the upstream fixes in view, so they accept the fixes'
// spellings (std::numeric_limits<float>::min(), a binding from
// k.size(1), seqlens_k.max()) along with the equivalent forms the tests
// exercise; a guard spelled some other way reads as missing. Row
// numbers are those of the TensorLean parity ledger.
var FA2 = []Clause{
	{
		Row:        30,
		Issue:      "Dao-AILab/flash-attention#3097",
		Obligation: "cache_batch_idx has exactly one entry per batch row: the split kernel reads it at each batch index",
		Funcs:      []string{"mha_fwd_kvcache"},
		check:      batchIndexLength,
	},
	{
		Row:        33,
		Issue:      "Dao-AILab/flash-attention#3191",
		Obligation: "the log2 softmax scale is finite and at least the smallest normal float: masked scores are -inf and fast math flushes subnormals",
		Funcs:      []string{"set_params_fprop"},
		check:      scaleDomain,
	},
	{
		Row:        38,
		Issue:      "Dao-AILab/flash-attention#3257",
		Obligation: "the appended keys fit in the cache: the length of k is at most the cache's sequence length",
		Funcs:      []string{"mha_fwd_kvcache"},
		check:      appendLength,
	},
	{
		Row:        39,
		Issue:      "Dao-AILab/flash-attention#3259",
		Obligation: "for a non-paged cache, every cache_seqlens entry plus the appended keys is at most the cache's sequence length",
		Funcs:      []string{"mha_fwd_kvcache"},
		check:      cacheCapacity,
	},
	{
		Row:        41,
		Issue:      "Dao-AILab/flash-attention#3267",
		Obligation: "a forward launch has at least one query row: seqlen_q = 0 gives a zero grid",
		Funcs:      []string{"mha_fwd", "mha_varlen_fwd", "mha_fwd_kvcache"},
		check:      launchPositive("seqlen_q > 0", "seqlen_q", "max_seqlen_q", "total_q"),
	},
	{
		Row:        42,
		Issue:      "Dao-AILab/flash-attention#3278",
		Obligation: "a backward launch has at least one key row: seqlen_k = 0 gives a zero grid",
		Funcs:      []string{"mha_bwd", "mha_varlen_bwd"},
		check:      launchPositive("seqlen_k > 0", "seqlen_k", "max_seqlen_k", "total_k"),
	},
	{
		Row:        43,
		Issue:      "Dao-AILab/flash-attention#3279",
		Obligation: "every launch has a positive head dimension: an empty head gives null tensor pointers that the kernels dereference",
		Funcs:      []string{"mha_fwd", "mha_varlen_fwd", "mha_bwd", "mha_varlen_bwd", "mha_fwd_kvcache"},
		check:      launchPositive("head_size > 0", "head_size", "head_size_og"),
	},
}

// fa2Launch returns the name an FA2 entry point launches its kernels by.
func fa2Launch(f *function) string {
	if strings.HasSuffix(f.name, "_bwd") {
		return "launch" // a local pointer to run_mha_bwd
	}
	return "run_mha_fwd"
}

func launchPositive(want string, vs ...string) func(*function) ([]Verdict, error) {
	return func(f *function) ([]Verdict, error) {
		return launchGuard(fa2Launch(f), want, func(s string) bool { return positive(s, vs...) })(f)
	}
}

func batchIndexLength(f *function) ([]Verdict, error) {
	for _, c := range checks(f) {
		shape := len(c.args) == 2 && c.args[0] == "cache_batch_idx" && c.args[1] == "batch_size"
		if shape || equal(c.fact, []string{"cache_batch_idx.size(0)", "cache_batch_idx.numel()"}, []string{"batch_size"}) {
			return []Verdict{{Line: c.ev.line, Status: Guarded, Note: c.fact}}, nil
		}
	}
	return []Verdict{{Line: f.line, Status: Missing, Note: "cache_batch_idx length is not checked against batch_size"}}, nil
}

var (
	scaleNames = []string{"scale_softmax_log2", "scale_softmax", "softmax_scale"}
	minNormal  = []string{"std::numeric_limits<float>::min()", "FLT_MIN"}
	isFinite   = regexp.MustCompile(`^(std::)?isfinite\((.*)\)$`)
)

func scaleDomain(f *function) ([]Verdict, error) {
	var finite, normal *check
	for _, c := range checks(f) {
		if m := isFinite.FindStringSubmatch(c.fact); m != nil && names(m[2], scaleNames...) && finite == nil {
			finite = &c
		}
		if cmp, ok := compareText(c.fact); ok && normal == nil {
			ge := (cmp.op == ">=" || cmp.op == ">") && names(cmp.lhs, scaleNames...) && names(cmp.rhs, minNormal...)
			le := (cmp.op == "<=" || cmp.op == "<") && names(cmp.rhs, scaleNames...) && names(cmp.lhs, minNormal...)
			if ge || le {
				normal = &c
			}
		}
	}
	switch {
	case finite != nil && normal != nil:
		return []Verdict{{Line: normal.ev.line, Status: Guarded, Note: finite.fact + " && " + normal.fact}}, nil
	case finite != nil:
		return []Verdict{{Line: finite.ev.line, Status: Missing, Note: "scale is checked finite but not against the smallest normal float"}}, nil
	case normal != nil:
		return []Verdict{{Line: normal.ev.line, Status: Missing, Note: "scale is checked against the smallest normal float but not for finiteness"}}, nil
	}
	return []Verdict{{Line: f.line, Status: Missing, Note: "softmax scale domain is not checked"}}, nil
}

func appendLength(f *function) ([]Verdict, error) {
	knew := bound(f, func(rhs string) bool { return rhs == "k.size(1)" })
	xs := []string{"k.size(1)"}
	for v := range knew {
		xs = append(xs, v)
	}
	for _, c := range checks(f) {
		if !atMost(c.fact, xs, []string{"seqlen_k"}) {
			continue
		}
		cmp, _ := compareText(c.fact)
		if line, ok := knew[strings.TrimSpace(cmp.lhs)]; ok && c.ev.line < line {
			continue // checks a variable before it holds the key length
		}
		if line, ok := knew[strings.TrimSpace(cmp.rhs)]; ok && c.ev.line < line {
			continue
		}
		return []Verdict{{Line: c.ev.line, Status: Guarded, Note: c.fact}}, nil
	}
	return []Verdict{{Line: f.line, Status: Missing, Note: "the length of k is not checked against seqlen_k"}}, nil
}

func cacheCapacity(f *function) ([]Verdict, error) {
	knew := bound(f, func(rhs string) bool { return rhs == "k.size(1)" })
	ms := bound(f, func(rhs string) bool {
		if !strings.Contains(rhs, "seqlens_k.max(") {
			return false
		}
		if strings.Contains(rhs, "k.size(1)") {
			return true
		}
		for v := range knew {
			if regexp.MustCompile(`\b` + regexp.QuoteMeta(v) + `\b`).MatchString(rhs) {
				return true
			}
		}
		return false
	})
	var xs []string
	for v := range ms {
		xs = append(xs, v)
	}
	pagedOnly := false
	for _, c := range checks(f) {
		if !atMost(c.fact, xs, []string{"seqlen_k"}) {
			continue
		}
		ctx := facts(c.ev.ctx)
		if contains(ctx, "paged_KV") {
			pagedOnly = true
			continue
		}
		note := c.fact
		for _, x := range ctx {
			if strings.Contains(x, "CaptureStatus") {
				note += " (not under CUDA graph capture)"
				break
			}
		}
		return []Verdict{{Line: c.ev.line, Status: Guarded, Note: note}}, nil
	}
	note := "cache_seqlens plus the appended keys is not checked against seqlen_k"
	if pagedOnly {
		note += " for a non-paged cache"
	}
	return []Verdict{{Line: f.line, Status: Missing, Note: note}}, nil
}

// equal reports whether fact s states x == y, either way round.
func equal(s string, xs, ys []string) bool {
	c, ok := compareText(s)
	if !ok || c.op != "==" {
		return false
	}
	return names(c.lhs, xs...) && names(c.rhs, ys...) || names(c.lhs, ys...) && names(c.rhs, xs...)
}

func contains(xs []string, s string) bool {
	for _, x := range xs {
		if x == s {
			return true
		}
	}
	return false
}
