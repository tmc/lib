package ptxcubin

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

type stubSASSSource struct {
	dis *sass.Disassembly
	err error
}

func (s stubSASSSource) DisassembleCUBIN([]byte) (*sass.Disassembly, error) {
	return s.dis, s.err
}

func TestNormalizeTarget(t *testing.T) {
	tests := []struct {
		target, tool, want string
	}{
		{"sm_121", "", "sm_121a"},
		{"sm_121", PTXAS, "sm_121a"},
		{"sm_121a", PTXAS, "sm_121a"},
		{"sm_121f", PTXAS, "sm_121f"},
		{"sm_121a", TileIRAS, "sm_121"},
		{"sm_121", TileIRAS, "sm_121"},
		{"sm_90a", "", "sm_90a"},
	}
	for _, tt := range tests {
		got, err := NormalizeTarget(tt.target, tt.tool)
		if err != nil || got != tt.want {
			t.Errorf("NormalizeTarget(%q, %q) = (%q, %v), want %q", tt.target, tt.tool, got, err, tt.want)
		}
	}
}

func TestCompileAndAudit_DiagnosticsAndTargets(t *testing.T) {
	const findingsSASS = `.section .text.bad_kernel
.text.bad_kernel:
/*0000*/ LDG.E.CONSTANT.F32 R4, [R2.64] ;
/*0010*/ LDGSTS.E.BYPASS.128 [R4], [R6.64] ;
/*0020*/ ATOMG.E.ADD.F32 [R4.64], R8 ;
/*0030*/ EXIT ;
`
	dis, err := sass.ParseString(findingsSASS)
	if err != nil {
		t.Fatal(err)
	}
	dis.Target = "sm_121"
	cubin := []byte("synthetic-tileiras-cubin")
	wantSHA := fmt.Sprintf("%x", sha256.Sum256(cubin))

	res, err := CompileAndAudit(cubin, "sm_121a", AuditOptions{
		Tool:           TileIRAS,
		Source:         stubSASSSource{dis: dis},
		ExpectedSHA256: wantSHA,
	})
	if err != nil {
		t.Fatalf("CompileAndAudit failed: %v", err)
	}
	if res.RequestedTarget != "sm_121a" || res.CompilerTarget != "sm_121" || res.BinaryTarget != "sm_121" {
		t.Fatalf("target provenance = (%q, %q, %q), want (sm_121a, sm_121, sm_121)",
			res.RequestedTarget, res.CompilerTarget, res.BinaryTarget)
	}
	if res.CubinSHA256 != wantSHA {
		t.Fatalf("CubinSHA256 = %q, want %q", res.CubinSHA256, wantSHA)
	}
	if res.Unavailable != 0 || res.Pass || len(res.Diagnostics) != 3 {
		t.Fatalf("got unavailable=%d pass=%v diags=%v, want 0/false/3", res.Unavailable, res.Pass, res.Diagnostics)
	}
	for _, wantSub := range []string{"bad_kernel:0x0000: noncoherent-host-load:", "bad_kernel:0x0010: ldgstspred:", "bad_kernel:0x0020: fp-atomic:"} {
		found := false
		for _, d := range res.Diagnostics {
			if strings.Contains(d, wantSub) && !strings.Contains(d, "\n") {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("missing 1-line diagnostic %q in %v", wantSub, res.Diagnostics)
		}
	}
}

func TestCompileAndAudit_NegativeControls(t *testing.T) {
	const cleanSASS = `.section .text.ok_kernel
.text.ok_kernel:
/*0000*/ LDG.E.SYS R4, [R2.64] ;
/*0010*/ EXIT ;
`
	cleanDis := func(target string) *sass.Disassembly {
		t.Helper()
		d, err := sass.ParseString(cleanSASS)
		if err != nil {
			t.Fatal(err)
		}
		d.Target = target
		return d
	}

	t.Run("missing ISA table fails closed", func(t *testing.T) {
		res, err := CompileAndAudit([]byte("cubin"), "sm_121a", AuditOptions{
			Source: stubSASSSource{err: fmt.Errorf("decode sm_121a: %w", sass.ErrNoISATables)},
		})
		if err == nil || !errors.Is(err, sass.ErrNoISATables) || res.Unavailable == 0 || res.Pass {
			t.Fatalf("got res=%+v err=%v, want fail-closed ErrNoISATables with Unavailable>0", res, err)
		}
	})

	t.Run("wrong target fails closed", func(t *testing.T) {
		res, err := CompileAndAudit([]byte("cubin"), "sm_121a", AuditOptions{
			Source: stubSASSSource{dis: cleanDis("sm_90a")},
		})
		if err == nil || !strings.Contains(err.Error(), "wrong target") || res.BinaryTarget != "sm_90a" || res.Pass {
			t.Fatalf("got res=%+v err=%v, want wrong target error with BinaryTarget=sm_90a", res, err)
		}
	})

	t.Run("wrong suffix fails closed", func(t *testing.T) {
		res, err := CompileAndAudit([]byte("cubin"), "sm_121a", AuditOptions{
			Source: stubSASSSource{dis: cleanDis("sm_121f")},
		})
		if err == nil || !strings.Contains(err.Error(), "wrong target suffix") || res.Pass {
			t.Fatalf("got res=%+v err=%v, want wrong target suffix error", res, err)
		}
	})

	t.Run("modified bytes fails closed", func(t *testing.T) {
		orig := []byte("cubin-v1")
		origSHA := fmt.Sprintf("%x", sha256.Sum256(orig))
		modified := []byte("cubin-v2")
		res, err := CompileAndAudit(modified, "sm_121a", AuditOptions{
			Source:         stubSASSSource{dis: cleanDis("sm_121a")},
			ExpectedSHA256: origSHA,
		})
		if err == nil || !strings.Contains(err.Error(), "sha256 mismatch") || res.CubinSHA256 == origSHA || res.Pass {
			t.Fatalf("got res=%+v err=%v, want sha256 mismatch", res, err)
		}
	})

	t.Run("unknown opcode increments Unavailable", func(t *testing.T) {
		d := cleanDis("sm_121a")
		d.Functions[0].Instructions[0].Opcode = "UNKNOWN_0xdead"
		res, err := CompileAndAudit([]byte("cubin"), "sm_121a", AuditOptions{
			Source: stubSASSSource{dis: d},
		})
		if err == nil || res.Unavailable != 1 || res.Pass {
			t.Fatalf("got res=%+v err=%v, want Unavailable=1 fail-closed", res, err)
		}
	})

	t.Run("clean pass", func(t *testing.T) {
		res, err := CompileAndAudit([]byte("cubin"), "sm_121a", AuditOptions{
			Source: stubSASSSource{dis: cleanDis("sm_121a")},
		})
		if err != nil || !res.Pass || res.Unavailable != 0 || res.Kernels != 1 {
			t.Fatalf("got res=%+v err=%v, want clean pass", res, err)
		}
	})
}
