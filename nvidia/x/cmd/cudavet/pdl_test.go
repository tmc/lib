package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"golang.org/x/tools/go/analysis/analysistest"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

func TestPDLCleanPackage(t *testing.T) {
	analysistest.Run(t, analysistest.TestData(), pdlAnalyzer, "pdlclean")
}

func TestExtractPDLKernels(t *testing.T) {
	tests := []struct {
		name            string
		src             string
		wantName        string
		wantKind        pdlKernelKind
		wantWait        bool
		wantLaunchDeps  bool
		wantUnclobbered bool
		wantStoreBefore bool
	}{
		{
			name: "ds4_quant_q8_1 missing wait",
			src: `
extern "C" __global__ void ds4_quant_q8_1(const float *in, signed char *q, int n) {
	// griddepcontrol.wait; in a comment must be ignored
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) q[i] = (signed char)in[i];
}`,
			wantName: "ds4_quant_q8_1",
			wantKind: pdlKernelCUDA,
		},
		{
			name: "cuda kernel with inline asm wait and memory clobber",
			src: `
extern "C" __global__ void __launch_bounds__(256) ds4_quant_ok(const float *in, signed char *q, int n) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) q[i] = (signed char)in[i];
}`,
			wantName: "ds4_quant_ok",
			wantKind: pdlKernelCUDA,
			wantWait: true,
		},
		{
			name: "cuda kernel with cudaGridDependencySynchronize",
			src: `
__global__ void consumer_sync(const float *in, float *out) {
	cudaGridDependencySynchronize();
	out[0] = in[0];
}`,
			wantName: "consumer_sync",
			wantKind: pdlKernelCUDA,
			wantWait: true,
		},
		{
			name: "cuda primary kernel with launch_dependents",
			src: `
extern "C" __global__ void ds4_rms(const float *x, float *out) {
	out[0] = x[0];
	asm volatile("griddepcontrol.launch_dependents;" :::);
}`,
			wantName:       "ds4_rms",
			wantKind:       pdlKernelCUDA,
			wantLaunchDeps: true,
		},
		{
			name: "cuda kernel via device helper wrapper",
			src: `
static inline __device__ void pdl_wait_helper(void) {
	asm volatile("griddepcontrol.wait;" ::: "memory");
}
extern "C" __global__ void consumer_via_helper(const float *in, float *out) {
	pdl_wait_helper();
	out[0] = in[0];
}`,
			wantName: "consumer_via_helper",
			wantKind: pdlKernelCUDA,
			wantWait: true,
		},
		{
			name: "cuda multi-stage pipeline with early launch_dependents and later wait",
			src: `
extern "C" __global__ void pipeline_stage(float *x) {
	cudaTriggerProgrammaticLaunchCompletion();
	cudaGridDependencySynchronize();
	x[0] = 1.0f;
}`,
			wantName:       "pipeline_stage",
			wantKind:       pdlKernelCUDA,
			wantWait:       true,
			wantLaunchDeps: true,
		},
		{
			name: "cuda inline asm wait missing memory clobber",
			src: `
extern "C" __global__ void unclobbered(const float *in, float *out) {
	asm volatile("griddepcontrol.wait;");
	out[0] = in[0];
}`,
			wantName:        "unclobbered",
			wantKind:        pdlKernelCUDA,
			wantWait:        true,
			wantUnclobbered: true,
		},
		{
			name: "ptx consumer clean with prologue load before wait",
			src: `
.visible .entry ptx_ok(.param .u64 a, .param .u64 b) {
	.reg .b64 %rd<3>;
	.reg .f32 %f1;
	ld.param.u64 %rd1, [a];
	ld.param.u64 %rd2, [b];
	ld.global.f32 %f1, [%rd1];
	griddepcontrol.wait;
	st.global.f32 [%rd2], %f1;
	ret;
}`,
			wantName: "ptx_ok",
			wantKind: pdlKernelPTX,
			wantWait: true,
		},
		{
			name: "ptx consumer st.global before wait hazard",
			src: `
.visible .entry ptx_bad_store(.param .u64 out) {
	.reg .b64 %rd1;
	.reg .f32 %f1;
	ld.param.u64 %rd1, [out];
	st.global.f32 [%rd1], %f1;
	griddepcontrol.wait;
	ret;
}`,
			wantName:        "ptx_bad_store",
			wantKind:        pdlKernelPTX,
			wantWait:        true,
			wantStoreBefore: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ks := extractPDLKernels(tt.src)
			if len(ks) != 1 {
				t.Fatalf("extractPDLKernels returned %d kernels, want 1: %+v", len(ks), ks)
			}
			got := ks[0]
			if got.name != tt.wantName {
				t.Errorf("name = %q, want %q", got.name, tt.wantName)
			}
			if got.kind != tt.wantKind {
				t.Errorf("kind = %v, want %v", got.kind, tt.wantKind)
			}
			if got.hasWait != tt.wantWait {
				t.Errorf("hasWait = %v, want %v", got.hasWait, tt.wantWait)
			}
			if got.hasLaunchDeps != tt.wantLaunchDeps {
				t.Errorf("hasLaunchDeps = %v, want %v", got.hasLaunchDeps, tt.wantLaunchDeps)
			}
			if got.unclobberedWait != tt.wantUnclobbered {
				t.Errorf("unclobberedWait = %v, want %v", got.unclobberedWait, tt.wantUnclobbered)
			}
			if got.storeBeforeWait != tt.wantStoreBefore {
				t.Errorf("storeBeforeWait = %v, want %v", got.storeBeforeWait, tt.wantStoreBefore)
			}
		})
	}
}

func TestCheckSASSGridWait(t *testing.T) {
	// 1. Real sm_121a mnemonic control listing: mnemonic_probe has an LDG before ACQBULK.
	mnemonicPath := filepath.Join("..", "..", "isa", "sass", "testdata", "mnemonics", "sm_121a.sass")
	raw, err := os.ReadFile(mnemonicPath)
	if err != nil {
		t.Fatalf("read %s: %v", mnemonicPath, err)
	}
	dis, err := cudasass.ParseString(string(raw))
	if err != nil {
		t.Fatalf("parse %s: %v", mnemonicPath, err)
	}
	probeFn := dis.Function("mnemonic_probe")
	if probeFn == nil {
		t.Fatalf("mnemonic_probe not found in %s", mnemonicPath)
	}

	// Synthetic SASS fixtures for clean wait-dominated, branch-bypassed, and missing-wait kernels.
	parseOne := func(t *testing.T, listing string) *cudasass.Function {
		t.Helper()
		d, err := cudasass.ParseString(listing)
		if err != nil {
			t.Fatalf("ParseString: %v", err)
		}
		if len(d.Functions) != 1 {
			t.Fatalf("got %d functions, want 1", len(d.Functions))
		}
		return d.Functions[0]
	}

	cleanWait := parseOne(t, `
	code for sm_121a
		Function : clean_consumer
	.headerflags    @"EF_CUDA_SM121 EF_CUDA_PTX_SM(EF_CUDA_SM121)"
	/*0000*/ ACQBULK ;
	/*0010*/ LDG.E R2, [R4.64] ;
	/*0020*/ STG.E [R6.64], R2 ;
	/*0030*/ EXIT ;
	`)

	branchBypass := parseOne(t, `
	code for sm_121a
		Function : branch_bypass
	.headerflags    @"EF_CUDA_SM121 EF_CUDA_PTX_SM(EF_CUDA_SM121)"
	/*0000*/ @P0 BRA `+"`(.L_skip)"+` ;
	/*0010*/ ACQBULK ;
	.L_skip:
	/*0020*/ LDG.E R2, [R4.64] ;
	/*0030*/ EXIT ;
	`)

	noWaitNoLoad := parseOne(t, `
	code for sm_121a
		Function : empty_no_wait
	.headerflags    @"EF_CUDA_SM121 EF_CUDA_PTX_SM(EF_CUDA_SM121)"
	/*0000*/ MOV R0, RZ ;
	/*0010*/ EXIT ;
	`)

	producerOnly := parseOne(t, `
	code for sm_121a
		Function : producer_only
	.headerflags    @"EF_CUDA_SM121 EF_CUDA_PTX_SM(EF_CUDA_SM121)"
	/*0000*/ STG.E [R4.64], R2 ;
	/*0010*/ PREEXIT ;
	/*0020*/ EXIT ;
	`)

	tests := []struct {
		name     string
		fn       *cudasass.Function
		wantDiag string
	}{
		{
			name:     "real sm_121a mnemonic_probe load before ACQBULK",
			fn:       probeFn,
			wantDiag: "global load(s) can execute before ACQBULK",
		},
		{
			name: "clean ACQBULK dominates LDG",
			fn:   cleanWait,
		},
		{
			name:     "branch bypasses ACQBULK before LDG",
			fn:       branchBypass,
			wantDiag: "global load(s) can execute before ACQBULK",
		},
		{
			name:     "no ACQBULK and no PREEXIT",
			fn:       noWaitNoLoad,
			wantDiag: "launched with -pdl but SASS has no ACQBULK",
		},
		{
			name: "primary producer with PREEXIT only",
			fn:   producerOnly,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			diags := checkSASSGridWait(tt.fn, "sm_121a", 121)
			if tt.wantDiag == "" {
				if len(diags) != 0 {
					t.Errorf("checkSASSGridWait returned unexpected diagnostics: %v", diags)
				}
				return
			}
			if len(diags) == 0 || !strings.Contains(diags[0], tt.wantDiag) {
				t.Errorf("checkSASSGridWait = %v, want substring %q", diags, tt.wantDiag)
			}
		})
	}
}

func TestCubinVetPDLFlag(t *testing.T) {
	hexPath := filepath.Join("..", "..", "isa", "sass", "testdata", "align", "align.cubin.hex")
	var stdout, stderr bytes.Buffer
	code := runCubinVet([]string{"-pdl", "-kernel", "scale1", hexPath}, &stdout, &stderr)
	if code != 1 {
		t.Fatalf("runCubinVet(-pdl) exit = %d, want 1\nstdout:\n%s\nstderr:\n%s", code, stdout.String(), stderr.String())
	}
	if !strings.Contains(stdout.String(), "global load(s) can execute before ACQBULK") {
		t.Errorf("expected LoadsBeforeWait diagnostic in output, got:\n%s", stdout.String())
	}
}
