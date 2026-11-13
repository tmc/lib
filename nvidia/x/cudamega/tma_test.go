package cudamega

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaptx"
	"github.com/tmc/lib/nvidia/x/cudatma"
)

func auditMegaPTX95(t *testing.T, body string, wantOpcode string) *cudaptx.Module {
	t.Helper()
	src := fmt.Sprintf(`.version 9.5
.target sm_121a
.address_size 64

.visible .entry cudamega_ptx95_probe() {
	.reg .u32 %%r<8>;
	%s
	ret;
}
`, body)
	m, err := cudaptx.ParseString(src)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v\nPTX:\n%s", err, src)
	}
	if err := m.AuditVersion(""); err != nil {
		t.Fatalf("Module.AuditVersion failed: %v", err)
	}
	if err := m.AuditArchitecture(""); err != nil {
		t.Fatalf("Module.AuditArchitecture failed: %v", err)
	}
	if err := cudatma.AuditTensormapReplaceAllocClass(m); err != nil {
		t.Fatalf("cudatma.AuditTensormapReplaceAllocClass failed: %v", err)
	}
	if wantOpcode != "" {
		if err := m.AssertOpcodes("cudamega_ptx95_probe", []string{wantOpcode}, nil); err != nil {
			t.Fatalf("AssertOpcodes(%q) failed: %v", wantOpcode, err)
		}
	}
	return m
}

func TestEmitLocalityDomainSpecialRegisters(t *testing.T) {
	idPTX, err := EmitLocalityDomainID("%r1")
	if err != nil {
		t.Fatalf("EmitLocalityDomainID failed: %v", err)
	}
	const wantID = "mov.u32 %r1, %locality_domain_id;"
	if idPTX != wantID {
		t.Fatalf("EmitLocalityDomainID = %q, want %q", idPTX, wantID)
	}
	auditMegaPTX95(t, idPTX, "mov.u32")

	suppPTX, err := EmitLocalityDomainSupplementalSM("%r2")
	if err != nil {
		t.Fatalf("EmitLocalityDomainSupplementalSM failed: %v", err)
	}
	const wantSupp = "mov.u32 %r2, %locality_domain_supplemental_sm;"
	if suppPTX != wantSupp {
		t.Fatalf("EmitLocalityDomainSupplementalSM = %q, want %q", suppPTX, wantSupp)
	}
	auditMegaPTX95(t, suppPTX, "mov.u32")

	for _, reg := range []string{"%locality_domain_id", "%locality_domain_supplemental_sm"} {
		doc := cudaptx.LookupDoc(reg)
		if doc == nil {
			t.Fatalf("cudaptx.LookupDoc(%q) not found", reg)
		}
		if doc.MinPTX != "9.5" {
			t.Fatalf("%s MinPTX = %q, want 9.5", reg, doc.MinPTX)
		}
	}

	if _, err := EmitLocalityDomainID(""); err == nil {
		t.Fatal("expected error for empty register in EmitLocalityDomainID")
	}
	if _, err := EmitLocalityDomainSupplementalSM("   "); err == nil {
		t.Fatal("expected error for empty register in EmitLocalityDomainSupplementalSM")
	}
}

func TestEmitAsyncProxyBulkWait(t *testing.T) {
	waitPTX, err := EmitAsyncProxyBulkWait(0)
	if err != nil {
		t.Fatalf("EmitAsyncProxyBulkWait(0) failed: %v", err)
	}
	const want = "cp.async.bulk.wait_group.sync_restrict::proxy::async 0;"
	if waitPTX != want {
		t.Fatalf("EmitAsyncProxyBulkWait(0) = %q, want %q", waitPTX, want)
	}
	auditMegaPTX95(t, waitPTX, "cp.async.bulk.wait_group.sync_restrict::proxy::async")

	if _, err := EmitAsyncProxyBulkWait(-1); err == nil {
		t.Fatal("expected error for negative pending wait count")
	}
	if _, err := EmitAsyncProxyBulkWait(64); err == nil {
		t.Fatal("expected error for pending wait count > 63")
	}
}

func TestLocalityDomainSourceGuardsAndFallback(t *testing.T) {
	for _, needle := range []string{
		"cudamega_locality_domain_id()",
		"cudamega_locality_domain_supplemental_sm()",
		"cudamega_async_proxy_bulk_wait_zero()",
		"__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))",
		"#define CUDAMEGA_LOCALITY_REGISTERS 0",
		"#error \"cudamega: %locality_domain_id needs CUDA 13.5",
		"%locality_domain_id",
		"%locality_domain_supplemental_sm",
		"cp.async.bulk.wait_group.sync_restrict::proxy::async 0;",
		"#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900",
		"cp.async.bulk.wait_group 0;",
	} {
		if !strings.Contains(LocalityDomainSource, needle) {
			t.Fatalf("LocalityDomainSource missing %q:\n%s", needle, LocalityDomainSource)
		}
	}
}

func TestCheckLocalityRegisters(t *testing.T) {
	tests := []struct {
		target       string
		major, minor int
		wantErr      string
	}{
		{"sm_100a", 13, 5, ""},
		{"sm_100", 13, 5, ""},
		{"sm_103f", 13, 5, ""},
		{"sm_110a", 14, 0, ""},
		{"sm_100a", 13, 4, "CUDA 13.4"},
		{"sm_100a", 12, 9, "CUDA 12.9"},
		{"sm_90a", 13, 5, "target sm_90a"},
		{"sm_120a", 13, 5, "target sm_120a"},
		{"sm_121a", 13, 5, "target sm_121a"},
		{"compute_100", 13, 5, "target \"compute_100\""},
		{"sm_", 13, 5, "target \"sm_\""},
	}
	for _, tt := range tests {
		err := CheckLocalityRegisters(tt.target, tt.major, tt.minor)
		if tt.wantErr == "" {
			if err != nil {
				t.Errorf("CheckLocalityRegisters(%s, %d.%d) = %v, want nil", tt.target, tt.major, tt.minor, err)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
			t.Errorf("CheckLocalityRegisters(%s, %d.%d) = %v, want an error containing %q", tt.target, tt.major, tt.minor, err, tt.wantErr)
		}
		if strings.HasPrefix(tt.target, "sm_1") && !errors.Is(err, ErrNoLocalityRegisters) {
			t.Errorf("CheckLocalityRegisters(%s, %d.%d) = %v, want ErrNoLocalityRegisters", tt.target, tt.major, tt.minor, err)
		}
	}
}
