package lower

import (
	"fmt"
	"strings"
)

type fi0618RMSNormPlan struct {
	xIn     *RowTensor // sub (3-op) or x (1-op / 2-op)
	resIn   *RowTensor // nil for standalone RMSNorm
	wPostIn *RowTensor // non-nil for 3-op DualResidualRMSNorm (post_norm + add + pre_norm)
	wIn     *RowTensor // weight for final RMSNorm (w_next for 3-op)
	resOut  *RowTensor // nil when residual_out is not emitted
	normOut *RowTensor
	epsPost float32 // eps for post_norm (3-op only)
	eps     float32 // eps for final RMSNorm (eps_next for 3-op)
}

// checkSumPrecision verifies that when k.SumPrecision == SumPrecisionBF16,
// any fused residual_add + RMSNorm output normalizes a BF16-rounded sum
// (bf16 (add a b)) rather than an unrounded FP32 sum.
func (k RowKernel) checkSumPrecision(syms map[string]rowSym) error {
	if k.SumPrecision != SumPrecisionBF16 {
		return nil
	}
	for i := range k.Outputs {
		o := &k.Outputs[i]
		v := syms[o.Value].value
		if v == nil || v.Reduce != "" {
			continue
		}
		hArg, _, _, _, ok := matchRMSNormLambda(v, k.D)
		if !ok {
			continue
		}
		hSym := syms[hArg]
		if hSym.value == nil || hSym.value.Reduce != "" || hSym.value.Body.root == nil {
			continue
		}
		if _, _, okBF16 := matchBF16ResidualSum(hSym.value, syms); okBF16 {
			continue
		}
		if hSym.value.Body.root.op == "add" {
			return fmt.Errorf("row kernel %s: SumPrecisionBF16 requested, but residual sum %q is FP32 (build with SumPrecisionBF16 or DualResidualRMSNormOutputs)", k.Name, hArg)
		}
	}
	return nil
}

// matchFlashInfer0618 validates that k is a BF16 RMSNorm, fused 2-op BF16-sum
// residual_add + RMSNorm, or fused 3-op DualResidualRMSNorm
// (post_norm + residual_add + pre_norm) RowKernel eligible for the exact
// flashinfer 0.6.18 CuTe-DSL RMSNormKernel (`True_4_0`) warp-per-row PTX schedule.
func (k RowKernel) matchFlashInfer0618(syms map[string]rowSym) (*fi0618RMSNormPlan, error) {
	if k.D < 64 || k.D > 3072 || k.D%64 != 0 {
		return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order requires 64 <= D <= 3072 (mult 64), got %d", k.Name, k.D)
	}
	if k.Threads != 0 || k.Cluster || k.Slots > 0 || k.inHostBlock {
		return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order requires plain standalone schedule with default Threads", k.Name)
	}
	for _, in := range k.Inputs {
		if in.DType != BF16 {
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order requires BF16 inputs, got %s (%v)", k.Name, in.Name, in.DType)
		}
		if in.Kind != RowData && in.Kind != ColVector {
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order supports only RowData/ColVector inputs, got %s", k.Name, in.Name)
		}
		if in.Padded != 0 {
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order does not support padded input %s", k.Name, in.Name)
		}
	}
	for _, o := range k.Outputs {
		if o.Kind != RowData || o.DType != BF16 || o.Index != "" {
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order requires unindexed BF16 RowData outputs, got %s", k.Name, o.Name)
		}
	}
	if len(k.Outputs) < 1 || len(k.Outputs) > 2 {
		return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order expects 1 or 2 outputs, got %d", k.Name, len(k.Outputs))
	}

	// Find the RMSNorm output whose value has body:
	//   (mul (mul $0 (rsqrt (add (div $1 D) eps))) $2)
	var normOutIdx = -1
	var hArg, ssArg, wArg string
	var eps float32
	for i := range k.Outputs {
		o := &k.Outputs[i]
		v := syms[o.Value].value
		if v == nil || v.Reduce != "" {
			continue
		}
		ha, sa, wa, e, ok := matchRMSNormLambda(v, k.D)
		if ok {
			if normOutIdx >= 0 {
				return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order found multiple RMSNorm outputs", k.Name)
			}
			normOutIdx = i
			hArg, ssArg, wArg, eps = ha, sa, wa, e
		}
	}
	if normOutIdx < 0 {
		return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order requires an RMSNorm output matching (mul (mul $0 (rsqrt (add (div $1 %d) eps))) $2)", k.Name, k.D)
	}

	wSym, ok := syms[wArg]
	if !ok || wSym.tensor == nil || wSym.tensor.Kind != ColVector {
		return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order requires ColVector weight, got %q", k.Name, wArg)
	}

	// Verify ssArg is sum-of-squares over hArg.
	ssSym, ok := syms[ssArg]
	if !ok || ssSym.value == nil || ssSym.value.Reduce != "sum" || !matchesSumSqOf(ssSym.value, syms, hArg) {
		return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order requires sum-of-squares reduction of %q, got %q", k.Name, hArg, ssArg)
	}

	plan := &fi0618RMSNormPlan{
		wIn:     wSym.tensor,
		normOut: &k.Outputs[normOutIdx],
		eps:     eps,
	}

	hSym := syms[hArg]
	if hSym.tensor != nil {
		if hSym.tensor.Kind != RowData {
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 order input %q must be RowData", k.Name, hArg)
		}
		if len(k.Outputs) != 1 {
			return nil, fmt.Errorf("row kernel %s: standalone FlashInfer0618 RMSNorm must have 1 output", k.Name)
		}
		plan.xIn = hSym.tensor
		return plan, nil
	}

	// Fused 2-op (residual_add + RMSNorm) or 3-op (post_norm + residual_add + RMSNorm):
	// hArg MUST be BF16-rounded (bf16 (add a b)).
	aArg, bArg, ok := matchBF16ResidualSum(hSym.value, syms)
	if !ok {
		return nil, fmt.Errorf("row kernel %s: FlashInfer0618 fused residual_add + RMSNorm requires BF16-rounded pre-norm sum (SumPrecisionBF16: bf16(x + residual))", k.Name)
	}
	aSym, bSym := syms[aArg], syms[bArg]
	if aSym.tensor != nil && bSym.tensor != nil {
		if aSym.tensor.Kind != RowData || bSym.tensor.Kind != RowData {
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 residual inputs %q, %q must be RowData", k.Name, aArg, bArg)
		}
		plan.xIn = aSym.tensor
		plan.resIn = bSym.tensor
	} else {
		// 3-op DualResidualRMSNorm: one operand is RowData residual_in,
		// the other is bf16(RMSNorm(sub, wPost, D, epsPost)).
		var resTensor *RowTensor
		var postVal *RowValue
		if aSym.tensor != nil && aSym.tensor.Kind == RowData && bSym.value != nil {
			resTensor, postVal = aSym.tensor, bSym.value
		} else if bSym.tensor != nil && bSym.tensor.Kind == RowData && aSym.value != nil {
			resTensor, postVal = bSym.tensor, aSym.value
		} else {
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 residual inputs %q, %q must be RowData or bf16(RMSNorm(...))", k.Name, aArg, bArg)
		}
		subTensor, wPostTensor, epsPost, ok := matchBF16RMSNormValue(postVal, syms, k.D)
		if !ok {
			var innerDesc string
			if len(postVal.Args) > 0 && syms[postVal.Args[0]].value != nil {
				iv := syms[postVal.Args[0]].value
				innerDesc = fmt.Sprintf(" -> %s(%v)", iv.Body.String(), iv.Args)
			}
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 3-op DualResidualRMSNorm requires bf16(RMSNorm(sub, wPost, %d, epsPost)), got %s(%v)%s", k.Name, k.D, postVal.Body.String(), postVal.Args, innerDesc)
		}
		plan.xIn = subTensor
		plan.resIn = resTensor
		plan.wPostIn = wPostTensor
		plan.epsPost = epsPost
	}

	if len(k.Outputs) == 2 {
		other := &k.Outputs[1-normOutIdx]
		if other.Value != hArg {
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 second output %s must store BF16 residual sum %q (got %q)", k.Name, other.Name, hArg, other.Value)
		}
		plan.resOut = other
	}
	return plan, nil
}

func matchBF16RMSNormValue(v *RowValue, syms map[string]rowSym, dim int) (sub, wPost *RowTensor, epsPost float32, ok bool) {
	if v == nil || v.Reduce != "" || v.Body.root == nil {
		return nil, nil, 0, false
	}
	n := v.Body.root
	if n.op != "bf16" || len(n.kids) != 1 {
		return nil, nil, 0, false
	}
	var normVal *RowValue
	if n.kids[0].op == "$" {
		normVal = syms[v.Args[n.kids[0].arg]].value
	} else {
		// Inlined (bf16 (mul (mul $0 (rsqrt ...)) $2))
		inner := &RowValue{Args: v.Args, Body: Lambda{root: n.kids[0]}}
		normVal = inner
	}
	if normVal == nil || normVal.Reduce != "" {
		return nil, nil, 0, false
	}
	subArg, ssArg, wpArg, eps, matched := matchRMSNormLambda(normVal, dim)
	if !matched {
		return nil, nil, 0, false
	}
	subSym, okS := syms[subArg]
	wpSym, okW := syms[wpArg]
	ssSym, okSS := syms[ssArg]
	if !okS || subSym.tensor == nil || subSym.tensor.Kind != RowData {
		return nil, nil, 0, false
	}
	if !okW || wpSym.tensor == nil || wpSym.tensor.Kind != ColVector {
		return nil, nil, 0, false
	}
	if !okSS || ssSym.value == nil || ssSym.value.Reduce != "sum" || !matchesSumSqOf(ssSym.value, syms, subArg) {
		return nil, nil, 0, false
	}
	return subSym.tensor, wpSym.tensor, eps, true
}

func matchRMSNormLambda(v *RowValue, dim int) (hArg, ssArg, wArg string, eps float32, ok bool) {
	root := v.Body.root
	if root == nil || root.op != "mul" || len(root.kids) != 2 {
		return "", "", "", 0, false
	}
	left, right := root.kids[0], root.kids[1]
	if left.op != "mul" || len(left.kids) != 2 || left.kids[0].op != "$" || right.op != "$" {
		return "", "", "", 0, false
	}
	rsqrtNode := left.kids[1]
	if rsqrtNode.op != "rsqrt" || len(rsqrtNode.kids) != 1 {
		return "", "", "", 0, false
	}
	addNode := rsqrtNode.kids[0]
	if addNode.op != "add" || len(addNode.kids) != 2 {
		return "", "", "", 0, false
	}
	divNode, epsNode := addNode.kids[0], addNode.kids[1]
	if divNode.op != "div" || len(divNode.kids) != 2 || divNode.kids[0].op != "$" || divNode.kids[1].op != "#" || epsNode.op != "#" {
		return "", "", "", 0, false
	}
	if divNode.kids[1].value != float32(dim) {
		return "", "", "", 0, false
	}
	return v.Args[left.kids[0].arg], v.Args[divNode.kids[0].arg], v.Args[right.arg], epsNode.value, true
}

func sameRowArg(syms map[string]rowSym, a, b string) bool {
	if a == b {
		return true
	}
	sa, okA := syms[a]
	sb, okB := syms[b]
	if !okA || !okB || sa.tensor == nil || sb.tensor == nil {
		return false
	}
	ta, tb := sa.tensor, sb.tensor
	return ta.Kind == tb.Kind && ta.DType == tb.DType &&
		ta.buffer() == tb.buffer() &&
		ta.Offset == tb.Offset && ta.Group == tb.Group &&
		ta.GroupStride == tb.GroupStride && ta.RowStride == tb.RowStride &&
		ta.Padded == tb.Padded
}

func isSquareLambda(v *RowValue, syms map[string]rowSym, argName string) bool {
	if v == nil || v.Reduce != "" || v.Body.root == nil {
		return false
	}
	n := v.Body.root
	if n.op != "mul" || len(n.kids) != 2 || n.kids[0].op != "$" || n.kids[1].op != "$" {
		return false
	}
	return sameRowArg(syms, v.Args[n.kids[0].arg], argName) && sameRowArg(syms, v.Args[n.kids[1].arg], argName)
}

func matchesSumSqOf(ss *RowValue, syms map[string]rowSym, hArg string) bool {
	if ss == nil || ss.Reduce != "sum" || ss.Body.root == nil {
		return false
	}
	n := ss.Body.root
	if n.op == "mul" && len(n.kids) == 2 && n.kids[0].op == "$" && n.kids[1].op == "$" {
		return sameRowArg(syms, ss.Args[n.kids[0].arg], hArg) && sameRowArg(syms, ss.Args[n.kids[1].arg], hArg)
	}
	if n.op == "$" && n.arg == 0 && len(ss.Args) >= 1 {
		inner := syms[ss.Args[0]].value
		return isSquareLambda(inner, syms, hArg)
	}
	return false
}

func matchBF16ResidualSum(v *RowValue, syms map[string]rowSym) (xArg, rArg string, ok bool) {
	if v == nil || v.Reduce != "" || v.Body.root == nil {
		return "", "", false
	}
	n := v.Body.root
	if n.op != "bf16" || len(n.kids) != 1 {
		return "", "", false
	}
	k0 := n.kids[0]
	// Case 1: single RowValue (bf16 (add $0 $1))
	if k0.op == "add" && len(k0.kids) == 2 && k0.kids[0].op == "$" && k0.kids[1].op == "$" {
		return v.Args[k0.kids[0].arg], v.Args[k0.kids[1].arg], true
	}
	// Case 2: (bf16 $0) over a prior RowValue (add $0 $1)
	if k0.op == "$" {
		inner := syms[v.Args[k0.arg]].value
		if inner != nil && inner.Reduce == "" && inner.Body.root != nil {
			in := inner.Body.root
			if in.op == "add" && len(in.kids) == 2 && in.kids[0].op == "$" && in.kids[1].op == "$" {
				return inner.Args[in.kids[0].arg], inner.Args[in.kids[1].arg], true
			}
		}
	}
	return "", "", false
}

func emitFI0618PrefetchWeight(b *strings.Builder, arrName string, t *RowTensor, dim int, pdl bool) {
	fmt.Fprintf(b, "    eg_u32x4 %s[NUM_BLOCKS];\n", arrName)
	b.WriteString("#pragma unroll\n")
	b.WriteString("    for (int b = 0; b < NUM_BLOCKS; ++b) {\n")
	b.WriteString("        const int col = b * 256 + lane * 8;\n")
	fmt.Fprintf(b, "        if (col < %d) {\n", dim)
	if pdl {
		b.WriteString("#if defined(EG_HOST_EMU)\n")
		fmt.Fprintf(b, "            %s[b] = eg_ldg16(%s + %d + col);\n", arrName, t.buffer(), t.Offset)
		b.WriteString("#else\n")
		fmt.Fprintf(b, "            asm volatile(\"ld.global.v4.u32 {%%0,%%1,%%2,%%3}, [%%4];\" : \"=r\"(%s[b].x), \"=r\"(%s[b].y), \"=r\"(%s[b].z), \"=r\"(%s[b].w) : \"l\"(%s + %d + col) : \"memory\");\n", arrName, arrName, arrName, arrName, t.buffer(), t.Offset)
		b.WriteString("#endif\n")
	} else {
		fmt.Fprintf(b, "            %s[b] = eg_ldg16(%s + %d + col);\n", arrName, t.buffer(), t.Offset)
	}
	b.WriteString("        } else {\n")
	fmt.Fprintf(b, "            %s[b] = eg_u32x4{0u, 0u, 0u, 0u};\n", arrName)
	b.WriteString("        }\n")
	b.WriteString("    }\n")
}

func emitFI0618SumSq8(b *strings.Builder, indent, accVar, vecVar string) {
	fmt.Fprintf(b, "%s        const float f0 = eg_bf16_to_f32(%s.x), f1 = eg_bf16_hi_to_f32(%s.x);\n", indent, vecVar, vecVar)
	fmt.Fprintf(b, "%s        const float f2 = eg_bf16_to_f32(%s.y), f3 = eg_bf16_hi_to_f32(%s.y);\n", indent, vecVar, vecVar)
	fmt.Fprintf(b, "%s        const float f4 = eg_bf16_to_f32(%s.z), f5 = eg_bf16_hi_to_f32(%s.z);\n", indent, vecVar, vecVar)
	fmt.Fprintf(b, "%s        const float f6 = eg_bf16_to_f32(%s.w), f7 = eg_bf16_hi_to_f32(%s.w);\n", indent, vecVar, vecVar)
	fmt.Fprintf(b, "%s        %s = __fadd_rn(%s, __fmul_rn(f0, f0));\n", indent, accVar, accVar)
	fmt.Fprintf(b, "%s        %s = __fadd_rn(%s, __fmul_rn(f1, f1));\n", indent, accVar, accVar)
	fmt.Fprintf(b, "%s        %s = __fadd_rn(%s, __fmul_rn(f2, f2));\n", indent, accVar, accVar)
	fmt.Fprintf(b, "%s        %s = __fadd_rn(%s, __fmul_rn(f3, f3));\n", indent, accVar, accVar)
	fmt.Fprintf(b, "%s        %s = __fadd_rn(%s, __fmul_rn(f4, f4));\n", indent, accVar, accVar)
	fmt.Fprintf(b, "%s        %s = __fadd_rn(%s, __fmul_rn(f5, f5));\n", indent, accVar, accVar)
	fmt.Fprintf(b, "%s        %s = __fadd_rn(%s, __fmul_rn(f6, f6));\n", indent, accVar, accVar)
	fmt.Fprintf(b, "%s        %s = __fadd_rn(%s, __fmul_rn(f7, f7));\n", indent, accVar, accVar)
}

func emitFI0618ReduceInvRMS(b *strings.Builder, indent, accVar, rstdVar string, dim int, eps float32, declareRstd bool) {
	// Ascending warp butterfly shuffle (offsets 1, 2, 4, 8, 16) — ZERO smem, ZERO __syncthreads.
	for _, off := range []int{1, 2, 4, 8, 16} {
		fmt.Fprintf(b, "%s%s = __fadd_rn(__shfl_xor_sync(0xffffffffu, %s, %d), %s);\n", indent, accVar, accVar, off, accVar)
	}
	// Exact inv-RMS matching flashinfer 0.6.18 CuTe-DSL PTX (pow2 fmaf vs non-pow2 div.rn.f32 + add.rn.f32).
	denomVar := rstdVar + "_denom"
	if dim&(dim-1) == 0 {
		fmt.Fprintf(b, "%sconst float %s = fmaf(%s, %s, %s);\n", indent, denomVar, accVar, floatLiteral(1.0/float32(dim)), floatLiteral(eps))
	} else {
		fmt.Fprintf(b, "%sconst float %s = __fadd_rn(__fdiv_rn(%s, %s), %s);\n", indent, denomVar, accVar, floatLiteral(float32(dim)), floatLiteral(eps))
	}
	if declareRstd {
		fmt.Fprintf(b, "%sfloat %s;\n", indent, rstdVar)
	}
	b.WriteString("#if defined(EG_HOST_EMU)\n")
	fmt.Fprintf(b, "%s%s = rsqrtf(%s);\n", indent, rstdVar, denomVar)
	b.WriteString("#else\n")
	fmt.Fprintf(b, "%sasm volatile(\"rsqrt.approx.ftz.f32 %%0, %%1;\" : \"=f\"(%s) : \"f\"(%s));\n", indent, rstdVar, denomVar)
	b.WriteString("#endif\n")
}

// flashInfer0618Body emits the exact flashinfer 0.6.18 CuTe-DSL RMSNormKernel
// (`True_4_0`) warp-per-row body for standalone RMSNorm, 2-op add+RMSNorm,
// and 3-op DualResidualRMSNorm (post_norm + add + pre_norm):
//   - 32 threads/row (1 warp/row), 4 rows/block (block=128), 0 smem, 0 __syncthreads
//   - VEC=8 uint4 (eg_u32x4 -> LDG.E.128 / STG.E.128), stride 256 elems, predicated col < D
//   - Exact BF16 intermediate rounding matching stock unfused post_norm -> add -> pre_norm
//   - Non-FMA sum of squares (__fmul_rn + sequential __fadd_rn in exact (b, j) order)
//   - Ascending warp butterfly shuffle (1, 2, 4, 8, 16) with __fadd_rn(peer, acc)
//   - Exact inv-RMS: fmaf(sum_sq, 1/D, eps) for pow2 D; __fadd_rn(__fdiv_rn(sum_sq, D), eps) for non-pow2 D
//   - Inline PTX rsqrt.approx.ftz.f32
//   - Strict Blackwell PDL when k.PDL is set (static weights prefetched ahead of
//     griddepcontrol.wait, dynamic x/sub/residual loaded strictly after wait,
//     griddepcontrol.launch_dependents before final norm_out stores/exit)
func (k RowKernel) flashInfer0618Body(syms map[string]rowSym) (string, error) {
	plan, err := k.matchFlashInfer0618(syms)
	if err != nil {
		return "", err
	}
	numBlocks := (k.D + 255) / 256
	addr := func(t *RowTensor) string {
		gs, rs := t.strides(k.D)
		return fmt.Sprintf("(size_t)%d + (size_t)(r / %d) * %d + (size_t)(r %% %d) * %d", t.Offset, t.group(), gs, t.group(), rs)
	}

	var b strings.Builder
	if plan.wPostIn != nil {
		b.WriteString("    // FlashInfer 0.6.18 CuTe-DSL RMSNormKernel (True_4_0) stock-exact 3-op DualResidualRMSNorm.\n")
	} else {
		b.WriteString("    // FlashInfer 0.6.18 CuTe-DSL RMSNormKernel (True_4_0) stock-exact BF16 order.\n")
	}
	b.WriteString("    const int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;\n")
	fmt.Fprintf(&b, "    constexpr int NUM_BLOCKS = %d;\n", numBlocks)
	if !k.PDL {
		b.WriteString("    if (r >= rows) return;\n")
	}

	// Under PDL, prefetch static (non-Dynamic) ColVector weight(s) via 128-bit
	// LDG.E.128 ahead of griddepcontrol.wait so memory fetches overlap with the
	// upstream producer's epilogue. Dynamic ColVectors written by earlier kernels
	// in the same plan (and non-PDL weights) are loaded inline after the wait.
	prefetchPost := k.PDL && plan.wPostIn != nil && !plan.wPostIn.Dynamic
	prefetchW := k.PDL && !plan.wIn.Dynamic
	if prefetchPost {
		emitFI0618PrefetchWeight(&b, "wp_raw", plan.wPostIn, k.D, true)
	}
	if prefetchW {
		emitFI0618PrefetchWeight(&b, "w_raw", plan.wIn, k.D, true)
	}

	indent := "    "
	if k.PDL {
		b.WriteString("    eg_pdl_wait();\n")
		b.WriteString("    eg_u32x4 h_raw[NUM_BLOCKS];\n")
		b.WriteString("    float rstd = 0.0f;\n")
		b.WriteString("    if (r < rows) {\n")
		indent = "        "
	} else {
		b.WriteString("    eg_u32x4 h_raw[NUM_BLOCKS];\n")
	}

	fmt.Fprintf(&b, "%sconst uint16_t* px = %s + %s;\n", indent, plan.xIn.buffer(), addr(plan.xIn))
	if plan.resIn != nil {
		fmt.Fprintf(&b, "%sconst uint16_t* pr = %s + %s;\n", indent, plan.resIn.buffer(), addr(plan.resIn))
	}
	if plan.resOut != nil {
		fmt.Fprintf(&b, "%suint16_t* pro = %s + %s;\n", indent, plan.resOut.Name, addr(plan.resOut))
	}

	if plan.wPostIn != nil {
		// Pass 1 (3-op): load `sub` strictly post-wait and compute exact CuTe-DSL post-norm rstd1.
		fmt.Fprintf(&b, "%sfloat acc1 = 0.0f;\n", indent)
		b.WriteString("#pragma unroll\n")
		fmt.Fprintf(&b, "%sfor (int b = 0; b < NUM_BLOCKS; ++b) {\n", indent)
		fmt.Fprintf(&b, "%s    const int col = b * 256 + lane * 8;\n", indent)
		fmt.Fprintf(&b, "%s    if (col < %d) {\n", indent, k.D)
		fmt.Fprintf(&b, "%s        const eg_u32x4 sv = eg_ldg16(px + col);\n", indent)
		fmt.Fprintf(&b, "%s        h_raw[b] = sv;\n", indent)
		emitFI0618SumSq8(&b, indent, "acc1", "sv")
		fmt.Fprintf(&b, "%s    } else {\n", indent)
		fmt.Fprintf(&b, "%s        h_raw[b] = eg_u32x4{0u, 0u, 0u, 0u};\n", indent)
		fmt.Fprintf(&b, "%s    }\n", indent)
		fmt.Fprintf(&b, "%s}\n", indent)
		emitFI0618ReduceInvRMS(&b, indent, "acc1", "rstd1", k.D, plan.epsPost, true)

		// Pass 2 (3-op): post = bf16(sub * rstd1 * w_post); res = bf16(residual_in + post) -> STG.E.128 -> ss2 -> rstd.
		fmt.Fprintf(&b, "%sfloat acc = 0.0f;\n", indent)
		b.WriteString("#pragma unroll\n")
		fmt.Fprintf(&b, "%sfor (int b = 0; b < NUM_BLOCKS; ++b) {\n", indent)
		fmt.Fprintf(&b, "%s    const int col = b * 256 + lane * 8;\n", indent)
		fmt.Fprintf(&b, "%s    if (col < %d) {\n", indent, k.D)
		fmt.Fprintf(&b, "%s        const eg_u32x4 sv = h_raw[b];\n", indent)
		if prefetchPost {
			fmt.Fprintf(&b, "%s        const eg_u32x4 wpv = wp_raw[b];\n", indent)
		} else {
			fmt.Fprintf(&b, "%s        const eg_u32x4 wpv = eg_ldg16(%s + %d + col);\n", indent, plan.wPostIn.buffer(), plan.wPostIn.Offset)
		}
		fmt.Fprintf(&b, "%s        const eg_u32x4 rv = eg_ldg16(pr + col);\n", indent)
		for idx, field := range []string{"x", "y", "z", "w"} {
			fmt.Fprintf(&b, "%s        const uint32_t p%d = eg_pack_bf16x2(__fmul_rn(__fmul_rn(eg_bf16_to_f32(sv.%s), rstd1), eg_bf16_to_f32(wpv.%s)), __fmul_rn(__fmul_rn(eg_bf16_hi_to_f32(sv.%s), rstd1), eg_bf16_hi_to_f32(wpv.%s)));\n", indent, idx, field, field, field, field)
			fmt.Fprintf(&b, "%s        const uint32_t h%d = eg_pack_bf16x2(__fadd_rn(eg_bf16_to_f32(rv.%s), eg_bf16_to_f32(p%d)), __fadd_rn(eg_bf16_hi_to_f32(rv.%s), eg_bf16_hi_to_f32(p%d)));\n", indent, idx, field, idx, field, idx)
		}
		fmt.Fprintf(&b, "%s        const eg_u32x4 hv = eg_u32x4{h0, h1, h2, h3};\n", indent)
		fmt.Fprintf(&b, "%s        h_raw[b] = hv;\n", indent)
		if plan.resOut != nil {
			fmt.Fprintf(&b, "%s        *reinterpret_cast<eg_u32x4*>(pro + col) = hv;\n", indent)
		}
		emitFI0618SumSq8(&b, indent, "acc", "hv")
		fmt.Fprintf(&b, "%s    }\n", indent)
		fmt.Fprintf(&b, "%s}\n", indent)
		emitFI0618ReduceInvRMS(&b, indent, "acc", "rstd", k.D, plan.eps, !k.PDL)
	} else {
		// 1-op standalone RMSNorm or 2-op add + RMSNorm.
		fmt.Fprintf(&b, "%sfloat acc = 0.0f;\n", indent)
		b.WriteString("#pragma unroll\n")
		fmt.Fprintf(&b, "%sfor (int b = 0; b < NUM_BLOCKS; ++b) {\n", indent)
		fmt.Fprintf(&b, "%s    const int col = b * 256 + lane * 8;\n", indent)
		fmt.Fprintf(&b, "%s    if (col < %d) {\n", indent, k.D)
		if plan.resIn != nil {
			fmt.Fprintf(&b, "%s        const eg_u32x4 xv = eg_ldg16(px + col);\n", indent)
			fmt.Fprintf(&b, "%s        const eg_u32x4 rv = eg_ldg16(pr + col);\n", indent)
			fmt.Fprintf(&b, "%s        const uint32_t h0 = eg_pack_bf16x2(__fadd_rn(eg_bf16_to_f32(xv.x), eg_bf16_to_f32(rv.x)), __fadd_rn(eg_bf16_hi_to_f32(xv.x), eg_bf16_hi_to_f32(rv.x)));\n", indent)
			fmt.Fprintf(&b, "%s        const uint32_t h1 = eg_pack_bf16x2(__fadd_rn(eg_bf16_to_f32(xv.y), eg_bf16_to_f32(rv.y)), __fadd_rn(eg_bf16_hi_to_f32(xv.y), eg_bf16_hi_to_f32(rv.y)));\n", indent)
			fmt.Fprintf(&b, "%s        const uint32_t h2 = eg_pack_bf16x2(__fadd_rn(eg_bf16_to_f32(xv.z), eg_bf16_to_f32(rv.z)), __fadd_rn(eg_bf16_hi_to_f32(xv.z), eg_bf16_hi_to_f32(rv.z)));\n", indent)
			fmt.Fprintf(&b, "%s        const uint32_t h3 = eg_pack_bf16x2(__fadd_rn(eg_bf16_to_f32(xv.w), eg_bf16_to_f32(rv.w)), __fadd_rn(eg_bf16_hi_to_f32(xv.w), eg_bf16_hi_to_f32(rv.w)));\n", indent)
			fmt.Fprintf(&b, "%s        const eg_u32x4 hv = eg_u32x4{h0, h1, h2, h3};\n", indent)
			fmt.Fprintf(&b, "%s        h_raw[b] = hv;\n", indent)
			if plan.resOut != nil {
				fmt.Fprintf(&b, "%s        *reinterpret_cast<eg_u32x4*>(pro + col) = hv;\n", indent)
			}
		} else {
			fmt.Fprintf(&b, "%s        const eg_u32x4 hv = eg_ldg16(px + col);\n", indent)
			fmt.Fprintf(&b, "%s        h_raw[b] = hv;\n", indent)
		}
		emitFI0618SumSq8(&b, indent, "acc", "hv")
		fmt.Fprintf(&b, "%s    } else {\n", indent)
		fmt.Fprintf(&b, "%s        h_raw[b] = eg_u32x4{0u, 0u, 0u, 0u};\n", indent)
		fmt.Fprintf(&b, "%s    }\n", indent)
		fmt.Fprintf(&b, "%s}\n", indent)
		emitFI0618ReduceInvRMS(&b, indent, "acc", "rstd", k.D, plan.eps, !k.PDL)
	}

	// Under PDL, launch dependents right before the final norm_out stores so
	// downstream grid prologues overlap with STG.E.128 (matching sw3d DUALRES;
	// downstream ACQBULK still waits until all CTAs commit global stores).
	if k.PDL {
		b.WriteString("    }\n")
		b.WriteString("    eg_pdl_launch_dependents();\n")
		b.WriteString("    if (r < rows) {\n")
	}

	// Final normalize & cast: bf16(__fmul_rn(__fmul_rn(h_bf, rstd), w)) -> STG.E.128.
	fmt.Fprintf(&b, "%suint16_t* pno = %s + %s;\n", indent, plan.normOut.Name, addr(plan.normOut))
	b.WriteString("#pragma unroll\n")
	fmt.Fprintf(&b, "%sfor (int b = 0; b < NUM_BLOCKS; ++b) {\n", indent)
	fmt.Fprintf(&b, "%s    const int col = b * 256 + lane * 8;\n", indent)
	fmt.Fprintf(&b, "%s    if (col < %d) {\n", indent, k.D)
	fmt.Fprintf(&b, "%s        const eg_u32x4 hv = h_raw[b];\n", indent)
	if prefetchW {
		fmt.Fprintf(&b, "%s        const eg_u32x4 wv = w_raw[b];\n", indent)
	} else {
		fmt.Fprintf(&b, "%s        const eg_u32x4 wv = eg_ldg16(%s + %d + col);\n", indent, plan.wIn.buffer(), plan.wIn.Offset)
	}
	fmt.Fprintf(&b, "%s        const uint32_t o0 = eg_pack_bf16x2(__fmul_rn(__fmul_rn(eg_bf16_to_f32(hv.x), rstd), eg_bf16_to_f32(wv.x)), __fmul_rn(__fmul_rn(eg_bf16_hi_to_f32(hv.x), rstd), eg_bf16_hi_to_f32(wv.x)));\n", indent)
	fmt.Fprintf(&b, "%s        const uint32_t o1 = eg_pack_bf16x2(__fmul_rn(__fmul_rn(eg_bf16_to_f32(hv.y), rstd), eg_bf16_to_f32(wv.y)), __fmul_rn(__fmul_rn(eg_bf16_hi_to_f32(hv.y), rstd), eg_bf16_hi_to_f32(wv.y)));\n", indent)
	fmt.Fprintf(&b, "%s        const uint32_t o2 = eg_pack_bf16x2(__fmul_rn(__fmul_rn(eg_bf16_to_f32(hv.z), rstd), eg_bf16_to_f32(wv.z)), __fmul_rn(__fmul_rn(eg_bf16_hi_to_f32(hv.z), rstd), eg_bf16_hi_to_f32(wv.z)));\n", indent)
	fmt.Fprintf(&b, "%s        const uint32_t o3 = eg_pack_bf16x2(__fmul_rn(__fmul_rn(eg_bf16_to_f32(hv.w), rstd), eg_bf16_to_f32(wv.w)), __fmul_rn(__fmul_rn(eg_bf16_hi_to_f32(hv.w), rstd), eg_bf16_hi_to_f32(wv.w)));\n", indent)
	fmt.Fprintf(&b, "%s        *reinterpret_cast<eg_u32x4*>(pno + col) = eg_u32x4{o0, o1, o2, o3};\n", indent)
	fmt.Fprintf(&b, "%s    }\n", indent)
	fmt.Fprintf(&b, "%s}\n", indent)

	if k.PDL {
		b.WriteString("    }\n")
	}
	return b.String(), nil
}
