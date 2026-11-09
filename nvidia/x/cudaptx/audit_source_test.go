package cudaptx_test

import (
	"os"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaptx"
)

func TestAuditMissingTarget(t *testing.T) {
	m, err := cudaptx.ParseString(ptxModule("9.5", "", "ret;"))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"", "k"} {
		if err := m.AuditArchitecture(name); err == nil || !strings.Contains(err.Error(), "no .target directive") {
			t.Errorf("AuditArchitecture(%q) = %v", name, err)
		}
	}
}

func TestAuditCLCActualSource(t *testing.T) {
	instruction := regexp.MustCompile(`clusterlaunchcontrol\.query_cancel\.get_first_ctaid::[a-z]+\.b32\.b128 [^;]+;`)
	for _, path := range []string{"../tcgen05/clc.go", "../egraph/cudalower/sm120.go"} {
		t.Run(path, func(t *testing.T) {
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			body := instruction.FindString(string(data))
			if body == "" {
				t.Fatal("actual CLC instruction missing from source")
			}
			for _, target := range []string{"sm_100a", "sm_120a"} {
				m, err := cudaptx.ParseString(ptxModule("9.5", target, body))
				if err != nil {
					t.Fatal(err)
				}
				if err := m.AuditVersion(""); err != nil {
					t.Fatal(err)
				}
				if err := m.AuditArchitecture(""); err != nil {
					t.Fatal(err)
				}
			}
			mutant := strings.Replace(body, "get_first_ctaid::x", "get_first_ctaid::invented", 1)
			if mutant == body {
				t.Fatal("CLC mutation did not change source")
			}
			m, err := cudaptx.ParseString(ptxModule("9.5", "sm_100a", mutant))
			if err != nil {
				t.Fatal(err)
			}
			if err := m.AuditVersion(""); err == nil {
				t.Fatal("accepted actual-source qualifier mutant")
			}
			if err := m.AuditArchitecture(""); err == nil {
				t.Fatal("accepted actual-source qualifier mutant")
			}
		})
	}
}

func TestAuditGrammarControls(t *testing.T) {
	for _, body := range []string{
		"ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%r1,%r2,%r3,%r4}, [%r5];",
		"stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%r5], {%r1,%r2,%r3,%r4};",
		"cvta.to.param::entry.u64 %rd1, %rd2;",
		"isspacep.param::entry %p1, %rd1;",
		"st.param::func.b64 [%rd1], %rd2;",
		"setp.num.f32 %p1, %f1, %f2;",
		"pmevent.mask 1;",
		"tex.level.2d.v4.f32.f32 {%f1,%f2,%f3,%f4}, [%rd1, {%f5,%f6}], %f7;",
		"txq.level.width.b32 %r1, [%rd1], %r2;",
		"sust.b.2d.v4.b32.trap [%rd1, {%r1,%r2}], {%r3,%r4,%r5,%r6};",
	} {
		t.Run(body, func(t *testing.T) {
			m, err := cudaptx.ParseString(ptxModule("9.5", "sm_100a", body))
			if err != nil {
				t.Fatal(err)
			}
			if err := m.AuditVersion(""); err != nil {
				t.Fatal(err)
			}
			if err := m.AuditArchitecture(""); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestAuditArchitectureOpcodeContext(t *testing.T) {
	const opcode = "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes"
	m, err := cudaptx.ParseString(ptxModule("9.5", "sm_80", opcode+" [%rd1], [%rd2], 16, [%rd3];"))
	if err != nil {
		t.Fatal(err)
	}
	err = m.AuditArchitecture("")
	if err == nil {
		t.Fatal("accepted bulk instruction on sm_80")
	}
	for _, context := range []string{opcode, "(cp.async.bulk)", "requires sm_90", "target is sm_80"} {
		if !strings.Contains(err.Error(), context) {
			t.Errorf("error %q lacks %q", err, context)
		}
	}
}
