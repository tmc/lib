package main

import (
	"os/exec"
	"strings"
	"testing"
)

func TestSyntaxAlternatives(t *testing.T) {
	for _, tc := range []struct {
		name, syntax string
		want, reject []string
	}{
		{"single optional suffix", "st.param{::func}.b64 [a], b;", []string{".param", ".param::func"}, nil},
		{"shared CTA", "ldmatrix.shared{::cta}.b16 d, [a];", []string{".shared", ".shared::cta"}, nil},
		{"inline dimension", "sust.b.{1d,2d,3d}.b32 [a], b;", []string{".1d", ".2d", ".3d"}, nil},
		{"named colon dimension", "clusterlaunchcontrol.query_cancel.get_first_ctaid{::dimension}.b32.b128 d,a;\n::dimension = { ::x, ::y, ::z };", []string{".get_first_ctaid::x", ".get_first_ctaid::y", ".get_first_ctaid::z"}, []string{".get_first_ctaid::dimension"}},
		{"chained types", "vset4.atype.btype.cmp d,a,b;\n.atype = .btype = { .u32, .s32 };\n.cmp = { eq, ne };", []string{".u32", ".s32", ".eq", ".ne"}, []string{".atype", ".btype", ".cmp"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, got := syntaxVocabulary(tc.syntax)
			for _, q := range tc.want {
				if !got[q] {
					t.Errorf("missing %s", q)
				}
			}
			for _, q := range tc.reject {
				if got[q] {
					t.Errorf("admitted macro %s", q)
				}
			}
		})
	}
}

func TestSectionScopedPlaceholders(t *testing.T) {
	document := `<section id="pmevent"><h4>pmevent</h4><p class="rubric">Syntax</p><pre>pmevent.mask a;</pre></section>
<section id="set"><h4>set</h4><p class="rubric">Syntax</p><pre>set.num.u32 d,a,b;</pre></section>
<section id="other"><h4>other</h4><p class="rubric">Syntax</p><pre>other.mask.num d,a;
.mask = { .b0 };
.num = { .one };
</pre></section>`
	vocab, _ := extract(document, map[string]bool{"pmevent": true, "set": true, "other": true})
	for name, q := range map[string]string{"pmevent": ".mask", "set": ".num"} {
		if !vocab[name][q] {
			t.Errorf("another section removed %s from %s", q, name)
		}
	}
	if vocab["other"][".mask"] || vocab["other"][".num"] {
		t.Fatal("local macros admitted")
	}
}

func TestOracleUsesExamples(t *testing.T) {
	document := `<section id="add"><p class="rubric">Syntax</p><pre>add.type d,a,b;
.type = { .s32 };
</pre><p class="rubric">Examples</p><pre>add.future.s32 d,a,b;
@p add.s32 d,a,b;
</pre></section>`
	vocab, oracle := extract(document, map[string]bool{"add": true})
	if vocab["add"][".future"] {
		t.Fatal("example contaminated syntax vocabulary")
	}
	if !strings.Contains(oracle["add.future.s32"], "add") || len(oracle) != 2 {
		t.Fatalf("missing independent examples: %v", oracle)
	}
}

func TestVectorOperandsOnlySupplyMovWidths(t *testing.T) {
	document := `<section id="vectors-as-operands"><pre>.reg .v4 .f32 V;
mov.v4.f32 {a,b,c,d}, V;
ld.global.v4.f32 {a,b,c,d}, [addr];
V.x = V.r; V.y = V.g; V.z = V.b; V.w = V.a;
</pre></section>`
	vocab, _ := extract(document, map[string]bool{"mov": true, "ld": true})
	if !vocab["mov"][".v2"] || !vocab["mov"][".v4"] {
		t.Fatal("vector mov widths missing")
	}
	for name, qualifiers := range vocab {
		for q := range qualifiers {
			if name != "mov" || (q != ".v2" && q != ".v4") {
				t.Errorf("vector operands leaked %s %s", name, q)
			}
		}
	}
}

func TestGenerateOrder(t *testing.T) {
	cmd := exec.Command("go", "generate", "-n", ".")
	cmd.Dir = "../../../x/isa/ptx"
	output, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("go generate -n: %v\n%s", err, output)
	}
	commands := string(output)
	keywords := strings.Index(commands, "github.com/tmc/lib/nvidia/internal/cmd/genptxtables ")
	audit := strings.Index(commands, "github.com/tmc/lib/nvidia/internal/cmd/genptxaudit ")
	if keywords < 0 || audit < 0 || keywords >= audit {
		t.Fatalf("keywords must generate before audit tables:\n%s", commands)
	}
}
