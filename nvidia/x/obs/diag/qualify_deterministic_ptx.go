package diag

import (
	"fmt"
	"strings"
)

const (
	philoxM0 = 0xD2511F53
	philoxM1 = 0xCD9E8D57
	philoxW0 = 0x9E3779B9
	philoxW1 = 0xBB67AE85
)

// EmitQualifyDeterministicStochasticRoundPTX emits PTX 8.7 source for sm_100a
// Philox4x32 stochastic rounding to packed e2m1x4.
func EmitQualifyDeterministicStochasticRoundPTX(globalSeed uint64, rounds int, key [2]uint32, funcName string) (string, error) {
	if funcName == "" {
		return "", fmt.Errorf("emit stochastic round ptx: empty function name")
	}
	if rounds < 1 || rounds > 16 {
		return "", fmt.Errorf("emit stochastic round ptx: PhiloxRounds %d out of range 1..16", rounds)
	}
	var b strings.Builder
	fmt.Fprintf(&b, `.version 8.7
.target sm_100a
.address_size 64

// Philox4x32-%d stochastic rounding keyed by (seed=%#x, layer, token, col).
.visible .entry %s(
	.param .u64 p_in,
	.param .u64 p_out,
	.param .u32 p_layer,
	.param .u32 p_token0,
	.param .u32 p_tokens,
	.param .u32 p_cols
)
{
	.reg .pred %%p;
	.reg .b32 %%r<32>;
	.reg .b64 %%rd<8>;
	.reg .f32 %%f<4>;
	.reg .b16 %%h;

	ld.param.u64 %%rd0, [p_in];
	ld.param.u64 %%rd1, [p_out];
	ld.param.u32 %%r0, [p_layer];
	ld.param.u32 %%r1, [p_token0];
	ld.param.u32 %%r2, [p_tokens];
	ld.param.u32 %%r3, [p_cols];
	mov.u32 %%r4, %%ctaid.x;
	mov.u32 %%r5, %%ntid.x;
	mov.u32 %%r6, %%tid.x;
	mad.lo.u32 %%r7, %%r4, %%r5, %%r6;      // global thread index
	shr.u32 %%r8, %%r3, 2;                // groups per token
	mul.lo.u32 %%r9, %%r8, %%r2;
	setp.ge.u32 %%p, %%r7, %%r9;
	@%%p bra DONE;
	div.u32 %%r10, %%r7, %%r8;             // token
	rem.u32 %%r11, %%r7, %%r8;             // group
	shl.b32 %%r12, %%r11, 2;               // col
	// counter = (token0 + token, col, 0, 0), key = (seed.lo ^ layer, seed.hi)
	add.u32 %%r13, %%r1, %%r10;
	mov.u32 %%r14, %%r12;
	mov.u32 %%r15, 0;
	mov.u32 %%r16, 0;
	xor.b32 %%r17, %%r0, %d;
	mov.u32 %%r18, %d;
`, rounds, globalSeed, funcName, key[0], key[1])
	for r := range rounds {
		if r > 0 {
			fmt.Fprintf(&b, "\tadd.u32 %%r17, %%r17, %d;\n\tadd.u32 %%r18, %%r18, %d;\n", uint32(philoxW0), uint32(philoxW1))
		}
		fmt.Fprintf(&b, `	// round %d
	mul.hi.u32 %%r19, %%r13, %d;
	mul.lo.u32 %%r20, %%r13, %d;
	mul.hi.u32 %%r21, %%r15, %d;
	mul.lo.u32 %%r22, %%r15, %d;
	xor.b32 %%r23, %%r21, %%r14;
	xor.b32 %%r13, %%r23, %%r17;
	mov.u32 %%r14, %%r22;
	xor.b32 %%r23, %%r19, %%r16;
	xor.b32 %%r15, %%r23, %%r18;
	mov.u32 %%r16, %%r20;
`, r, uint32(philoxM0), uint32(philoxM0), uint32(philoxM1), uint32(philoxM1))
	}
	b.WriteString(`	// load four f32, round with rbits = counter word 0, store e2m1x4
	mul.lo.u32 %r24, %r10, %r3;
	add.u32 %r24, %r24, %r12;
	mul.wide.u32 %rd2, %r24, 4;
	add.u64 %rd3, %rd0, %rd2;
	ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd3];
	cvt.rs.satfinite.e2m1x4.f32 %h, {%f0, %f1, %f2, %f3}, %r13;
	mul.wide.u32 %rd4, %r7, 2;
	add.u64 %rd5, %rd1, %rd4;
	st.global.b16 [%rd5], %h;
DONE:
	ret;
}
`)
	return b.String(), nil
}
