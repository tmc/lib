package kernelcheck

import (
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestCheckPTXAdmission(t *testing.T) {
	const header = `.version 8.8
.target sm_90
.address_size 64
.entry checked() {
	.reg .b32 %r<8>;
	.reg .b64 %rd<2>;
	.shared .align 16 .b8 data[16];
`
	for _, tt := range []struct {
		name string
		body string
		want string
	}{
		{"wide offset", "mul.wide.s32 %rd0, %r1, %r2; ld.global.u32 %r0, [%rd0]; ret;", ""},
		{"late widening", "mul.lo.s32 %r3, %r1, %r2; cvt.s64.s32 %rd0, %r3; ld.global.u32 %r0, [%rd0]; ret;", "32-bit truncation"},
		{"aligned vector", "ld.global.v4.b32 {%r0,%r1,%r2,%r3}, [32]; ret;", ""},
		{"unaligned vector", "ld.global.v4.b32 {%r0,%r1,%r2,%r3}, [36]; ret;", "16-byte alignment"},
		{"unknown vector", "ld.global.v4.b32 {%r0,%r1,%r2,%r3}, [%rd0]; ret;", "16-byte alignment"},
		{"unknown async copy", "cp.async.cg.shared.global [%r0], [%rd0], 16; ret;", "16-byte alignment"},
		{"bulk followed by barrier", "st.bulk.weak.shared::cta [data], 16, 0; bar.sync 0; ret;", ""},
		{"bulk without barrier", "st.bulk.weak.shared::cta [data], 16, 0; ret;", "st.bulk schedule"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckPTX([]byte(header+tt.body+"\n}"), "checked")
			if (err == nil) != (tt.want == "") || err != nil && !strings.Contains(err.Error(), tt.want) {
				t.Errorf("CheckPTX=%v, want %q", err, tt.want)
			}
		})
	}
}

func TestCheckStaticRejectsOversizedGrid(t *testing.T) {
	lc := receipt.LaunchContract{Grid: receipt.FixedGrid(1, 65536, 1), Block: [3]uint32{128, 1, 1}}
	if _, err := CheckStatic(nil, "", "checked", lc); err == nil || !strings.Contains(err.Error(), "grid y dimension") {
		t.Fatalf("CheckStatic = %v, want grid y rejection before opening cubin", err)
	}
}

func TestCheckCompiledPTX(t *testing.T) {
	if os.Getenv("W24_STATIC_NVRTC") != "1" {
		t.Skip("set W24_STATIC_NVRTC=1 with the CUDA 13.5 compiler and nvdisasm")
	}
	const src = `extern "C" __global__ void scale(float *out, const float *in) {
		out[threadIdx.x] = in[threadIdx.x] * 2.0f;
	}`
	cm, err := nvrtc.CompileContext(t.Context(), src, nvrtc.WithPhysicalArchTarget("sm_121a"))
	if err != nil {
		t.Fatal(err)
	}
	lc := receipt.LaunchContract{Grid: receipt.FixedGrid(1, 1, 1), Block: [3]uint32{128, 1, 1}}
	result, err := (Checker{}).CheckCompiled(cm, "scale", lc)
	if err != nil || result == nil || !result.Facts.LaunchOK {
		t.Fatalf("CheckCompiled = %+v, %v", result, err)
	}
	lc.Grid = receipt.CeilDiv1DGrid(128)
	if _, err := (Checker{}).CheckCompiled(cm, "scale", lc); err == nil || !strings.Contains(err.Error(), "concrete grid") {
		t.Fatalf("CheckCompiled with deferred grid = %v", err)
	}
}

func TestVerifierRunnerRejectsMissingCompilerCustody(t *testing.T) {
	cubin, err := ReadCubin("../../../isa/sass/testdata/roundtrip/sm121a-roundtrip.cubin.hex")
	if err != nil {
		t.Fatal(err)
	}
	lc := receipt.LaunchContract{Grid: receipt.FixedGrid(1, 1, 1), Block: [3]uint32{128, 1, 1}}
	artifact := receipt.KernelArtifact{Kernel: "addk", Launch: lc}
	runner := VerifierRunner{Static: Checker{Compilations: []*nvrtc.CompiledModule{}}}
	if _, err := runner.RunStatic(t.Context(), &receipt.Receipt{Baseline: artifact, Candidate: artifact}, cubin, cubin); err == nil || !strings.Contains(err.Error(), "no matching compiler artifact") {
		t.Fatalf("RunStatic = %v, want custody refusal", err)
	}
}

func TestResolveGridRejectsOversizedComputedGrid(t *testing.T) {
	if _, err := resolveGrid(receipt.CeilDiv1DGrid(1), 1<<31); err == nil || !strings.Contains(err.Error(), "grid x dimension") {
		t.Fatalf("resolveGrid = %v, want device grid cap", err)
	}
}
