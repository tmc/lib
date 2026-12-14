package main

import (
	"fmt"
	"math"
	"strings"
)

// Candidate describes one PTX kernel mutation and its ptxas compiler knobs.
type Candidate struct {
	ID           string
	Label        string
	Kernel       string
	PTX          string
	MaxRegisters int
	OptLevel     int
	Mutation     string
	Description  string
	IsBaseline   bool
}

// swigluDivPTX is the baseline grid-stride SwiGLU kernel using IEEE div.rn.f32.
// ABI: swiglu_f32(float *act, const float *gate, const float *up, uint32 n).
const swigluDivPTX = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry swiglu_f32(
	.param .u64 act_ptr,
	.param .u64 gate_ptr,
	.param .u64 up_ptr,
	.param .u32 n
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<10>;

	ld.param.u64 %rd1, [act_ptr];
	ld.param.u64 %rd2, [gate_ptr];
	ld.param.u64 %rd3, [up_ptr];
	ld.param.u32 %r1, [n];

	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ntid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.u32 %r5, %r2, %r3, %r4;
	mov.u32 %r6, %nctaid.x;
	mul.lo.u32 %r7, %r6, %r3;

	cvta.to.global.u64 %rd9, %rd1;
	cvta.to.global.u64 %rd10, %rd2;
	cvta.to.global.u64 %rd11, %rd3;

LOOP:
	setp.ge.u32 %p1, %r5, %r1;
	@%p1 bra DONE;

	mul.wide.u32 %rd5, %r5, 4;
	add.s64 %rd6, %rd10, %rd5;
	add.s64 %rd7, %rd11, %rd5;
	add.s64 %rd8, %rd9, %rd5;

	ld.global.f32 %f1, [%rd6];
	ld.global.f32 %f2, [%rd7];
	mul.f32 %f3, %f1, 0fBFB8AA3B;
	ex2.approx.ftz.f32 %f4, %f3;
	add.f32 %f5, %f4, 0f3F800000;
	div.rn.f32 %f6, 0f3F800000, %f5;
	mul.f32 %f7, %f1, %f6;
	mul.f32 %f8, %f7, %f2;
	st.global.f32 [%rd8], %f8;

	add.u32 %r5, %r5, %r7;
	bra LOOP;
DONE:
	ret;
}
`

// swigluRcpPTX replaces IEEE div.rn.f32 with fast reciprocal rcp.approx.ftz.f32.
var swigluRcpPTX = strings.Replace(
	swigluDivPTX,
	"div.rn.f32 %f6, 0f3F800000, %f5;",
	"rcp.approx.ftz.f32 %f6, %f5;",
	1,
)

// swigluUnroll4RcpPTX processes 4 contiguous floats per thread with 4x ILP
// unrolling and rcp.approx.ftz.f32, preserving the exact swiglu_f32 ABI and
// 4-byte alignment contract.
const swigluUnroll4RcpPTX = `.version 9.0
.target sm_121a
.address_size 64

.visible .entry swiglu_f32(
	.param .u64 act_ptr,
	.param .u64 gate_ptr,
	.param .u64 up_ptr,
	.param .u32 n
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<10>;
	.reg .b64 %rd<12>;
	.reg .f32 %fg<4>;
	.reg .f32 %fu<4>;
	.reg .f32 %ft<16>;
	.reg .f32 %fo<4>;

	ld.param.u64 %rd1, [act_ptr];
	ld.param.u64 %rd2, [gate_ptr];
	ld.param.u64 %rd3, [up_ptr];
	ld.param.u32 %r1, [n];

	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ntid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.u32 %r5, %r2, %r3, %r4;
	mov.u32 %r6, %nctaid.x;
	mul.lo.u32 %r7, %r6, %r3;
	shr.u32 %r8, %r1, 2;

	cvta.to.global.u64 %rd9, %rd1;
	cvta.to.global.u64 %rd10, %rd2;
	cvta.to.global.u64 %rd11, %rd3;

LOOP:
	setp.ge.u32 %p1, %r5, %r8;
	@%p1 bra DONE;

	mul.wide.u32 %rd5, %r5, 16;
	add.s64 %rd6, %rd10, %rd5;
	add.s64 %rd7, %rd11, %rd5;
	add.s64 %rd8, %rd9, %rd5;

	ld.global.f32 %fg0, [%rd6];
	ld.global.f32 %fg1, [%rd6+4];
	ld.global.f32 %fg2, [%rd6+8];
	ld.global.f32 %fg3, [%rd6+12];
	ld.global.f32 %fu0, [%rd7];
	ld.global.f32 %fu1, [%rd7+4];
	ld.global.f32 %fu2, [%rd7+8];
	ld.global.f32 %fu3, [%rd7+12];

	mul.f32 %ft0, %fg0, 0fBFB8AA3B;
	mul.f32 %ft1, %fg1, 0fBFB8AA3B;
	mul.f32 %ft2, %fg2, 0fBFB8AA3B;
	mul.f32 %ft3, %fg3, 0fBFB8AA3B;

	ex2.approx.ftz.f32 %ft4, %ft0;
	ex2.approx.ftz.f32 %ft5, %ft1;
	ex2.approx.ftz.f32 %ft6, %ft2;
	ex2.approx.ftz.f32 %ft7, %ft3;

	add.f32 %ft8, %ft4, 0f3F800000;
	add.f32 %ft9, %ft5, 0f3F800000;
	add.f32 %ft10, %ft6, 0f3F800000;
	add.f32 %ft11, %ft7, 0f3F800000;

	rcp.approx.ftz.f32 %ft12, %ft8;
	rcp.approx.ftz.f32 %ft13, %ft9;
	rcp.approx.ftz.f32 %ft14, %ft10;
	rcp.approx.ftz.f32 %ft15, %ft11;

	mul.f32 %ft0, %fg0, %ft12;
	mul.f32 %ft1, %fg1, %ft13;
	mul.f32 %ft2, %fg2, %ft14;
	mul.f32 %ft3, %fg3, %ft15;

	mul.f32 %fo0, %ft0, %fu0;
	mul.f32 %fo1, %ft1, %fu1;
	mul.f32 %fo2, %ft2, %fu2;
	mul.f32 %fo3, %ft3, %fu3;

	st.global.f32 [%rd8], %fo0;
	st.global.f32 [%rd8+4], %fo1;
	st.global.f32 [%rd8+8], %fo2;
	st.global.f32 [%rd8+12], %fo3;

	add.u32 %r5, %r5, %r7;
	bra LOOP;
DONE:
	ret;
}
`

// swigluSlowCallPTX invokes a .noinline helper function on the hot path,
// emitting CALL.REL.NOINC in SASS to exercise Tier 0 sasslint rejection.
const swigluSlowCallPTX = `.version 9.0
.target sm_121a
.address_size 64

.weak .func (.param .f32 retval) slow_rcp_f32(.param .f32 x)
{
	.reg .f32 %f<3>;
	ld.param.f32 %f1, [x];
	div.rn.f32 %f2, 0f3F800000, %f1;
	st.param.f32 [retval], %f2;
	ret;
}

.visible .entry swiglu_f32(
	.param .u64 act_ptr,
	.param .u64 gate_ptr,
	.param .u64 up_ptr,
	.param .u32 n
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<8>;
	.reg .b64 %rd<12>;
	.reg .f32 %f<10>;

	ld.param.u64 %rd1, [act_ptr];
	ld.param.u64 %rd2, [gate_ptr];
	ld.param.u64 %rd3, [up_ptr];
	ld.param.u32 %r1, [n];

	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ntid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.u32 %r5, %r2, %r3, %r4;
	mov.u32 %r6, %nctaid.x;
	mul.lo.u32 %r7, %r6, %r3;

	cvta.to.global.u64 %rd9, %rd1;
	cvta.to.global.u64 %rd10, %rd2;
	cvta.to.global.u64 %rd11, %rd3;

LOOP:
	setp.ge.u32 %p1, %r5, %r1;
	@%p1 bra DONE;

	mul.wide.u32 %rd5, %r5, 4;
	add.s64 %rd6, %rd10, %rd5;
	add.s64 %rd7, %rd11, %rd5;
	add.s64 %rd8, %rd9, %rd5;

	ld.global.f32 %f1, [%rd6];
	ld.global.f32 %f2, [%rd7];
	mul.f32 %f3, %f1, 0fBFB8AA3B;
	ex2.approx.ftz.f32 %f4, %f3;
	add.f32 %f5, %f4, 0f3F800000;
	{
		.param .f32 p_in;
		.param .f32 p_out;
		st.param.f32 [p_in], %f5;
		call.uni (p_out), slow_rcp_f32, (p_in);
		ld.param.f32 %f6, [p_out];
	}
	mul.f32 %f7, %f1, %f6;
	mul.f32 %f8, %f7, %f2;
	st.global.f32 [%rd8], %f8;

	add.u32 %r5, %r5, %r7;
	bra LOOP;
DONE:
	ret;
}
`

// swigluBrokenParityPTX is a clean-compiling mutant that computes gate*sig+up
// instead of gate*sig*up to prove Tier 1 numerical parity failure and rollback.
var swigluBrokenParityPTX = strings.Replace(
	swigluRcpPTX,
	"mul.f32 %f8, %f7, %f2;",
	"add.f32 %f8, %f7, %f2;",
	1,
)

// retargetPTX rewrites the .target directive in ptx for the requested architecture.
func retargetPTX(ptx, arch string) string {
	if arch == "" || arch == "sm_121a" {
		return ptx
	}
	return strings.Replace(ptx, ".target sm_121a", ".target "+arch, 1)
}

// ProposeSwigluCandidates builds the bounded candidate set for swiglu_f32:
// baseline div.rn.f32, opt-level sweeps (1,2,3), rcp.approx.ftz.f32 with
// maxrregcount sweeps (16,24,32,64,128), a vectorized v4.f32 candidate, a
// CALL.REL.NOINC slowpath mutant (Tier 0 sasslint rejection), and a broken
// numeric mutant (Tier 1 parity rollback).
func ProposeSwigluCandidates(arch string) []Candidate {
	if arch == "" {
		return nil
	}
	divPTX := retargetPTX(swigluDivPTX, arch)
	rcpPTX := retargetPTX(swigluRcpPTX, arch)
	unroll4PTX := retargetPTX(swigluUnroll4RcpPTX, arch)
	slowCallPTX := retargetPTX(swigluSlowCallPTX, arch)
	brokenPTX := retargetPTX(swigluBrokenParityPTX, arch)

	return []Candidate{
		{
			ID:          "c00-baseline-div-o3",
			Label:       "baseline-div-o3",
			Kernel:      "swiglu_f32",
			PTX:         divPTX,
			OptLevel:    3,
			Mutation:    "baseline:div.rn.f32",
			Description: "baseline swiglu_f32 with IEEE div.rn.f32 at -O3",
			IsBaseline:  true,
		},
		{
			ID:          "c01-div-o1",
			Label:       "div-o1",
			Kernel:      "swiglu_f32",
			PTX:         divPTX,
			OptLevel:    1,
			Mutation:    "div.rn.f32,opt=1",
			Description: "div.rn.f32 compiled at --opt-level=1",
		},
		{
			ID:          "c02-div-o2",
			Label:       "div-o2",
			Kernel:      "swiglu_f32",
			PTX:         divPTX,
			OptLevel:    2,
			Mutation:    "div.rn.f32,opt=2",
			Description: "div.rn.f32 compiled at --opt-level=2",
		},
		{
			ID:          "c03-rcp-o3",
			Label:       "rcp-o3",
			Kernel:      "swiglu_f32",
			PTX:         rcpPTX,
			OptLevel:    3,
			Mutation:    "rcp.approx.ftz.f32,opt=3",
			Description: "fast reciprocal rcp.approx.ftz.f32 at -O3",
		},
		{
			ID:           "c04-rcp-r16-o3",
			Label:        "rcp-r16-o3",
			Kernel:       "swiglu_f32",
			PTX:          rcpPTX,
			MaxRegisters: 16,
			OptLevel:     3,
			Mutation:     "rcp.approx.ftz.f32,maxrregcount=16,opt=3",
			Description:  "rcp.approx.ftz.f32 capped at 16 registers",
		},
		{
			ID:           "c05-rcp-r24-o3",
			Label:        "rcp-r24-o3",
			Kernel:       "swiglu_f32",
			PTX:          rcpPTX,
			MaxRegisters: 24,
			OptLevel:     3,
			Mutation:     "rcp.approx.ftz.f32,maxrregcount=24,opt=3",
			Description:  "rcp.approx.ftz.f32 capped at 24 registers",
		},
		{
			ID:           "c06-rcp-r32-o3",
			Label:        "rcp-r32-o3",
			Kernel:       "swiglu_f32",
			PTX:          rcpPTX,
			MaxRegisters: 32,
			OptLevel:     3,
			Mutation:     "rcp.approx.ftz.f32,maxrregcount=32,opt=3",
			Description:  "rcp.approx.ftz.f32 capped at 32 registers",
		},
		{
			ID:           "c07-rcp-r64-o3",
			Label:        "rcp-r64-o3",
			Kernel:       "swiglu_f32",
			PTX:          rcpPTX,
			MaxRegisters: 64,
			OptLevel:     3,
			Mutation:     "rcp.approx.ftz.f32,maxrregcount=64,opt=3",
			Description:  "rcp.approx.ftz.f32 capped at 64 registers",
		},
		{
			ID:           "c08-rcp-r128-o3",
			Label:        "rcp-r128-o3",
			Kernel:       "swiglu_f32",
			PTX:          rcpPTX,
			MaxRegisters: 128,
			OptLevel:     3,
			Mutation:     "rcp.approx.ftz.f32,maxrregcount=128,opt=3",
			Description:  "rcp.approx.ftz.f32 capped at 128 registers",
		},
		{
			ID:          "c09-slowcall-mutant",
			Label:       "slowcall-mutant",
			Kernel:      "swiglu_f32",
			PTX:         slowCallPTX,
			OptLevel:    3,
			Mutation:    "mutant:noinline_call_rel_noinc",
			Description: "deliberate CALL.REL.NOINC slowpath mutant (Tier 0 sasslint reject)",
		},
		{
			ID:          "c10-broken-parity-mutant",
			Label:       "broken-parity-mutant",
			Kernel:      "swiglu_f32",
			PTX:         brokenPTX,
			OptLevel:    3,
			Mutation:    "mutant:broken_parity_add_instead_of_mul",
			Description: "deliberate numeric bug (Tier 1 parity failure + hotswap rollback)",
		},
		{
			ID:           "c11-rcp-unroll4-r32-o3",
			Label:        "rcp-unroll4-r32-o3",
			Kernel:       "swiglu_f32",
			PTX:          unroll4PTX,
			MaxRegisters: 32,
			OptLevel:     3,
			Mutation:     "rcp.approx.ftz.f32,unroll4,maxrregcount=32,opt=3",
			Description:  "4x ILP-unrolled swiglu_f32 + rcp.approx.ftz.f32 capped at 32 regs",
		},
	}
}

// SwigluReference builds deterministic host inputs and the float64-reference
// SwiGLU output for n elements.
func SwigluReference(n int) (gate, up, want []float32) {
	gate = make([]float32, n)
	up = make([]float32, n)
	want = make([]float32, n)
	for i := range n {
		g := float32(i%64-32) * 0.125
		u := float32((i*7)%31-15) * 0.2
		gate[i] = g
		up[i] = u
		sig := float32(1.0 / (1.0 + math.Exp(float64(-g))))
		want[i] = g * sig * u
	}
	return gate, up, want
}

// MaxAbsDiff returns the maximum absolute difference between got and want,
// returning +Inf if any element is NaN or lengths differ.
func MaxAbsDiff(got, want []float32) (float64, error) {
	if len(got) != len(want) {
		return math.Inf(1), fmt.Errorf("length mismatch: got %d, want %d", len(got), len(want))
	}
	var maxAbs float64
	for i := range got {
		g, w := float64(got[i]), float64(want[i])
		if math.IsNaN(g) || math.IsInf(g, 0) {
			return math.Inf(1), fmt.Errorf("non-finite output at index %d: %v", i, got[i])
		}
		if d := math.Abs(g - w); d > maxAbs {
			maxAbs = d
		}
	}
	return maxAbs, nil
}
