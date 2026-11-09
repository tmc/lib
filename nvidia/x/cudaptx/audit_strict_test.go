package cudaptx_test

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaptx"
)

func TestAuditStrictVocabulary(t *testing.T) {
	for _, tc := range []struct{ name, body string }{
		{"opcode", "bogus.made.up.instruction %r1;"},
		{"qualifier", "ld.global.level::cache_hint.u32 %r1, [%rd1], %rd2;"},
		{"qualifier typo", "add.madeup.s32 %r1, %r2, %r3;"},
		{"load component", "ld.x.u32 %r1, [%rd1];"},
		{"load declaration", "ld.global.reg.u32 %r1, [%rd1];"},
		{"load color components", "ld.global.w.a.u32 %r1, [%rd1];"},
		{"move state space", "mov.global.u32 %r1, %r2;"},
		{"move components", "mov.r.g.b.a.u32 %r1, %r2;"},
		{"move declaration", "mov.reg.u32 %r1, %r2;"},
		{"collector placeholder", "tcgen05.mma.collector::buffer::op %r1;"},
		{"CLC dimension placeholder", "clusterlaunchcontrol.query_cancel.get_first_ctaid::dimension.b32.b128 %r1, %rd1;"},
		{"unbound type placeholder", "fma.type %f1, %f2, %f3, %f4;"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, err := cudaptx.ParseString(ptxModule("9.5", "sm_100a", tc.body))
			if err != nil {
				t.Fatal(err)
			}
			if err := m.AuditVersion(""); err == nil {
				t.Fatal("AuditVersion accepted invalid vocabulary")
			}
			if err := m.AuditArchitecture(""); err == nil {
				t.Fatal("AuditArchitecture accepted invalid vocabulary")
			}
		})
	}
}

func TestAuditRequirements(t *testing.T) {
	for _, tc := range []struct {
		name, version, target, body string
		versionOK, targetOK         bool
	}{
		{"locality too old", "8.0", "sm_80", "mov.u32 %r1, %locality_domain_id;", false, false},
		{"locality version only", "9.5", "sm_80", "mov.u32 %r1, %locality_domain_id;", true, false},
		{"locality target only", "8.0", "sm_100", "mov.u32 %r1, %locality_domain_id;", false, true},
		{"locality boundary", "9.5", "sm_100", "mov.u32 %r1, %locality_domain_id;", true, true},
		{"supplemental boundary", "9.5", "sm_100", "mov.u32 %r1, %locality_domain_supplemental_sm;", true, true},
		{"bulk too old", "7.0", "sm_80", "cp.async.bulk.commit_group;", false, false},
		{"bulk boundary", "8.0", "sm_90", "cp.async.bulk.commit_group;", true, true},
		{"trace version", "9.4", "sm_107f", "trace.mark 1;", false, true},
		{"trace target", "9.5", "sm_100", "trace.mark 1;", true, false},
		{"trace boundary", "9.5", "sm_107f", "trace.mark 1;", true, true},
		{"bare instructions", "9.5", "sm_100", "brkpt; trap; exit;", true, true},
		{"video enumeration", "9.5", "sm_100", "vadd4.u32.u32.u32 %r1, %r2, %r3, %r4;", true, true},
		{"cache hint concrete", "9.5", "sm_100", "ld.global.L2::cache_hint.u32 %r1, [%rd1], %rd2;", true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m, err := cudaptx.ParseString(ptxModule(tc.version, tc.target, tc.body))
			if err != nil {
				t.Fatal(err)
			}
			if err := m.AuditVersion(""); (err == nil) != tc.versionOK {
				t.Errorf("AuditVersion = %v, want success %v", err, tc.versionOK)
			}
			if err := m.AuditArchitecture(""); (err == nil) != tc.targetOK {
				t.Errorf("AuditArchitecture = %v, want success %v", err, tc.targetOK)
			}
		})
	}
}

func TestAuditActualSourceMutants(t *testing.T) {
	data, err := os.ReadFile("testdata/vector.sm90.ptx")
	if err != nil {
		t.Fatal(err)
	}
	source := string(data)
	for _, replacement := range []string{"bogus.made.up.instruction", "ld.param.level::cache_hint.u64"} {
		mutant := strings.Replace(source, "ld.param.u64", replacement, 1)
		if mutant == source {
			t.Fatal("mutation did not change source")
		}
		m, err := cudaptx.ParseString(mutant)
		if err != nil {
			t.Fatal(err)
		}
		if err := m.AuditVersion(""); err == nil {
			t.Errorf("AuditVersion accepted %s", replacement)
		}
		if err := m.AuditArchitecture(""); err == nil {
			t.Errorf("AuditArchitecture accepted %s", replacement)
		}
	}
}
