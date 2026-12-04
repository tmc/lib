package hostguard

import (
	"fmt"
	"os"
	"strings"
	"testing"
)

func readFixture(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// rowStatus returns the verdicts for row, and whether all are guarded.
func rowStatus(t *testing.T, src string, row int) ([]Verdict, bool) {
	t.Helper()
	vs, err := Check([]byte(src), FA2)
	if err != nil {
		t.Fatal(err)
	}
	var out []Verdict
	all := true
	for _, v := range vs {
		if v.Row == row {
			out = append(out, v)
			all = all && v.Status == Guarded
		}
	}
	if len(out) == 0 {
		t.Fatalf("no verdicts for row %d", row)
	}
	return out, all
}

func TestFA2(t *testing.T) {
	bug := readFixture(t, "fa2_bug.cc")
	fix := readFixture(t, "fa2_fix.cc")
	for _, c := range FA2 {
		t.Run(fmt.Sprint(c.Row), func(t *testing.T) {
			vs, _ := rowStatus(t, bug, c.Row)
			for _, v := range vs {
				if v.Status != Missing {
					t.Errorf("bug: %v, want missing", v)
				}
			}
			vs, _ = rowStatus(t, fix, c.Row)
			for _, v := range vs {
				if v.Status != Guarded {
					t.Errorf("fix: %v, want guarded", v)
				}
			}
		})
	}
}

// TestFA2Mutations removes or weakens one guard of the fixed fixture at a
// time. Each mutation must leave its row missing at the named function.
func TestFA2Mutations(t *testing.T) {
	fix := readFixture(t, "fa2_fix.cc")
	tests := []struct {
		name     string
		row      int
		fn       string
		old, new string
	}{
		{"30 drop length check", 30, "mha_fwd_kvcache", "cache_batch_idx.size(0) == batch_size", "true"},
		{"30 compare other tensor", 30, "mha_fwd_kvcache", "cache_batch_idx.size(0) == batch_size", "seqlens_k.size(0) == batch_size"},
		{"33 drop finite", 33, "set_params_fprop", "std::isfinite(params.scale_softmax_log2)", "true"},
		{"33 drop normal", 33, "set_params_fprop", "FLT_MIN <= params.scale_softmax_log2", "0 <= params.scale_softmax_log2"},
		{"38 wrong operand", 38, "mha_fwd_kvcache", "seqlen_k >= n_new", "seqlen_k >= seqlen_q"},
		{"38 check before binding", 38, "mha_fwd_kvcache",
			"int n_new = k.size(1);\n        TORCH_CHECK(seqlen_k >= n_new, \"new keys must fit\");",
			"TORCH_CHECK(seqlen_k >= n_new, \"new keys must fit\");\n        int n_new = k.size(1);"},
		{"39 drop non-paged check", 39, "mha_fwd_kvcache", "longest <= seqlen_k", "true"},
		{"39 paged only", 39, "mha_fwd_kvcache", "} else {\n            TORCH_CHECK(longest <= seqlen_k", "}\n        if (paged_KV) {\n            TORCH_CHECK(longest <= seqlen_k"},
		{"39 without new keys", 39, "mha_fwd_kvcache", "n_new + seqlens_k.max().item<int64_t>()", "seqlens_k.max().item<int64_t>()"},
		{"41 drop launch condition", 41, "mha_fwd", "seqlen_k > 0 && seqlen_q > 0", "seqlen_k > 0"},
		{"41 drop early return", 41, "mha_fwd_kvcache", "if (seqlen_q == 0) {", "if (seqlen_q < 0) {"},
		{"41 early return of a conjunction", 41, "mha_varlen_fwd", "max_seqlen_k == 0 || max_seqlen_q == 0", "max_seqlen_k == 0 && max_seqlen_q == 0"},
		{"42 drop launch condition", 42, "mha_bwd", "if (seqlen_k > 0 && seqlen_q > 0) {\n        launch", "if (seqlen_q > 0) {\n        launch"},
		{"42 unbraced body", 42, "mha_varlen_bwd", "max_seqlen_q > 0 && max_seqlen_k > 0", "max_seqlen_q > 0"},
		{"43 admits zero", 43, "mha_fwd", "head_size > 0 && head_size <= 256", "head_size >= 0 && head_size <= 256"},
		{"43 drop check", 43, "mha_bwd", "head_size >= 1", "true"},
		{"43 drop kvcache check", 43, "mha_fwd_kvcache", "    TORCH_CHECK(head_size_og > 0, \"head size\");\n", ""},
		{"43 check under another condition", 43, "mha_fwd_kvcache",
			"    TORCH_CHECK(head_size_og > 0, \"head size\");\n    if (k_) {\n",
			"    if (k_) {\n        TORCH_CHECK(head_size_og > 0, \"head size\");\n"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if !strings.Contains(fix, tt.old) {
				t.Fatalf("mutation does not apply: %q not in fixture", tt.old)
			}
			src := strings.Replace(fix, tt.old, tt.new, 1)
			vs, _ := rowStatus(t, src, tt.row)
			for _, v := range vs {
				if v.Func == tt.fn && v.Status == Missing {
					return
				}
			}
			t.Errorf("row %d still guarded at %s: %v", tt.row, tt.fn, vs)
		})
	}
}

func TestCheckErrors(t *testing.T) {
	fix := readFixture(t, "fa2_fix.cc")
	tests := []struct {
		name, old, new, want string
	}{
		{"no function", "mha_varlen_bwd(", "mha_varlen_bwd_v2(", "no definition of mha_varlen_bwd"},
		{"no launch", "        launch(params, stream());\n    }\n    return {dq};", "    }\n    return {dq};", "no call to launch"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if !strings.Contains(fix, tt.old) {
				t.Fatalf("edit does not apply: %q", tt.old)
			}
			_, err := Check([]byte(strings.Replace(fix, tt.old, tt.new, 1)), FA2)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("Check error = %v, want %q", err, tt.want)
			}
		})
	}
}

func TestFacts(t *testing.T) {
	tests := []struct {
		name string
		src  string
		want []string
	}{
		{"then", "if (a > 0 && (b != 0)) { f(); }", []string{"a>0", "b!=0"}},
		{"else", "if (a > 0) { g(); } else { f(); }", []string{"a<=0"}},
		{"else of disjunction", "if (a == 0 || b < 1) { g(); } else { f(); }", []string{"a!=0", "b>=1"}},
		{"else of conjunction", "if (a == 0 && b == 0) { g(); } else { f(); }", nil},
		{"early return", "if (n == 0) return; f();", []string{"n!=0"}},
		{"early return in block", "if (!ok) { x = 1; return; } f();", []string{"ok"}},
		{"no early return", "if (n == 0) { x = 1; } f();", nil},
		{"nested return is not an early return", "if (a) { if (b) return; } f();", nil},
		{"unbraced nested return", "if (a) if (b) return; f();", nil},
		{"else if", "if (a) { g(); } else if (b > 2) { f(); }", []string{"!(a)", "b>2"}},
		{"nested", "if (a) { if (b) { f(); } }", []string{"a", "b"}},
		{"comment and string", "if (a /* && b */ > 0) { f(\"&& c\"); }", []string{"a>0"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			toks, err := lex("void h() {" + tt.src + "}")
			if err != nil {
				t.Fatal(err)
			}
			fn, err := parseFunc(toks, "h")
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, e := range fn.events {
				if e.call == "f" {
					got = facts(e.ctx)
				}
			}
			if fmt.Sprint(got) != fmt.Sprint(tt.want) {
				t.Errorf("facts at f = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestPositive(t *testing.T) {
	tests := []struct {
		fact string
		want bool
	}{
		{"n>0", true},
		{"n>=1", true},
		{"n!=0", true},
		{"0<n", true},
		{"1<=n", true},
		{"params.n>0", true},
		{"n>=0", false},
		{"n>1", false},
		{"n<=256", false},
		{"m>0", false},
		{"max_n>0", false},
	}
	for _, tt := range tests {
		if got := positive(tt.fact, "n"); got != tt.want {
			t.Errorf("positive(%q) = %v, want %v", tt.fact, got, tt.want)
		}
	}
}

func TestCompareTemplate(t *testing.T) {
	c, ok := compareText("x >= std::numeric_limits<float>::min()")
	if !ok || c.lhs != "x" || c.op != ">=" || c.rhs != "std::numeric_limits<float>::min()" {
		t.Errorf("compareText = %+v, %v", c, ok)
	}
}
