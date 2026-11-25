package lower

import (
	"fmt"
	"strings"
)

type fi0618RMSNormPlan struct {
	xIn     *RowTensor
	resIn   *RowTensor // nil for standalone RMSNorm
	wIn     *RowTensor
	resOut  *RowTensor // nil when residual_out is not emitted
	normOut *RowTensor
	eps     float32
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
			return fmt.Errorf("row kernel %s: SumPrecisionBF16 requested, but residual sum %q is FP32 (build with SumPrecisionBF16)", k.Name, hArg)
		}
	}
	return nil
}

// matchFlashInfer0618 validates that k is a BF16 RMSNorm or fused BF16-sum
// residual_add + RMSNorm RowKernel eligible for the exact flashinfer 0.6.18
// CuTe-DSL RMSNormKernel (`True_4_0`) warp-per-row PTX schedule.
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

	// Fused residual_add + RMSNorm: hArg MUST be BF16-rounded (bf16 (add x residual)).
	xArg, rArg, ok := matchBF16ResidualSum(hSym.value, syms)
	if !ok {
		return nil, fmt.Errorf("row kernel %s: FlashInfer0618 fused residual_add + RMSNorm requires BF16-rounded pre-norm sum (SumPrecisionBF16: bf16(x + residual))", k.Name)
	}
	xSym, rSym := syms[xArg], syms[rArg]
	if xSym.tensor == nil || xSym.tensor.Kind != RowData || rSym.tensor == nil || rSym.tensor.Kind != RowData {
		return nil, fmt.Errorf("row kernel %s: FlashInfer0618 residual inputs %q, %q must be RowData", k.Name, xArg, rArg)
	}
	plan.xIn = xSym.tensor
	plan.resIn = rSym.tensor

	if len(k.Outputs) == 2 {
		other := &k.Outputs[1-normOutIdx]
		if other.Value != hArg {
			return nil, fmt.Errorf("row kernel %s: FlashInfer0618 second output %s must store BF16 residual sum %q (got %q)", k.Name, other.Name, hArg, other.Value)
		}
		plan.resOut = other
	}
	return plan, nil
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

func isSquareLambda(v *RowValue, argName string) bool {
	if v == nil || v.Reduce != "" || v.Body.root == nil {
		return false
	}
	n := v.Body.root
	if n.op != "mul" || len(n.kids) != 2 || n.kids[0].op != "$" || n.kids[1].op != "$" {
		return false
	}
	return v.Args[n.kids[0].arg] == argName && v.Args[n.kids[1].arg] == argName
}

func matchesSumSqOf(ss *RowValue, syms map[string]rowSym, hArg string) bool {
	if ss == nil || ss.Reduce != "sum" || ss.Body.root == nil {
		return false
	}
	n := ss.Body.root
	if n.op == "mul" && len(n.kids) == 2 && n.kids[0].op == "$" && n.kids[1].op == "$" {
		return ss.Args[n.kids[0].arg] == hArg && ss.Args[n.kids[1].arg] == hArg
	}
	if n.op == "$" && n.arg == 0 && len(ss.Args) >= 1 {
		inner := syms[ss.Args[0]].value
		return isSquareLambda(inner, hArg)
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

// flashInfer0618Body emits the exact flashinfer 0.6.18 CuTe-DSL RMSNormKernel
// (`True_4_0`) warp-per-row body:
//   - 32 threads/row (1 warp/row), 4 rows/block (block=128), 0 smem, 0 __syncthreads
//   - VEC=8 uint4 (eg_u32x4 -> LDG.E.128 / STG.E.128), stride 256 elems, predicated col < D
//   - BF16 pre-norm residual sum (__fadd_rn -> cvt.rn.bf16x2.f32 -> store residual_out -> unpack h_bf)
//   - Non-FMA sum of squares (__fmul_rn + sequential __fadd_rn in exact (b, j) order)
//   - Ascending warp butterfly shuffle (1, 2, 4, 8, 16) with __fadd_rn(peer, acc)
//   - Exact inv-RMS: fmaf(sum_sq, 1/D, eps) for pow2 D; __fadd_rn(__fdiv_rn(sum_sq, D), eps) for non-pow2 D
//   - Inline PTX rsqrt.approx.ftz.f32
//   - Normalize & cast: bf16(__fmul_rn(__fmul_rn(h_bf, rstd), w)) -> STG.E.128
//   - Strict Blackwell PDL when k.PDL is set (weight prefetched before griddepcontrol.wait,
//     dynamic x/residual loaded strictly after wait, griddepcontrol.launch_dependents before exit)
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
	b.WriteString("    // FlashInfer 0.6.18 CuTe-DSL RMSNormKernel (True_4_0) stock-exact BF16 order.\n")
	b.WriteString("    const int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;\n")
	fmt.Fprintf(&b, "    constexpr int NUM_BLOCKS = %d;\n", numBlocks)
	if !k.PDL {
		b.WriteString("    if (r >= rows) return;\n")
	}

	// Load static ColVector weights before the PDL wait.
	// Under PDL, use volatile ld.global.v4.u32 with a memory clobber so ptxas keeps
	// all weight LDG.E.128 instructions strictly ahead of ACQBULK in SASS.
	preloadW := !k.PDL || !plan.wIn.Dynamic
	if preloadW {
		b.WriteString("    eg_u32x4 w_raw[NUM_BLOCKS];\n")
		b.WriteString("#pragma unroll\n")
		b.WriteString("    for (int b = 0; b < NUM_BLOCKS; ++b) {\n")
		b.WriteString("        const int col = b * 256 + lane * 8;\n")
		fmt.Fprintf(&b, "        if (col < %d) {\n", k.D)
		if k.PDL {
			b.WriteString("#if defined(EG_HOST_EMU)\n")
			fmt.Fprintf(&b, "            w_raw[b] = eg_ldg16(%s + %d + col);\n", plan.wIn.buffer(), plan.wIn.Offset)
			b.WriteString("#else\n")
			fmt.Fprintf(&b, "            asm volatile(\"ld.global.v4.u32 {%%0,%%1,%%2,%%3}, [%%4];\" : \"=r\"(w_raw[b].x), \"=r\"(w_raw[b].y), \"=r\"(w_raw[b].z), \"=r\"(w_raw[b].w) : \"l\"(%s + %d + col) : \"memory\");\n", plan.wIn.buffer(), plan.wIn.Offset)
			b.WriteString("#endif\n")
		} else {
			fmt.Fprintf(&b, "            w_raw[b] = eg_ldg16(%s + %d + col);\n", plan.wIn.buffer(), plan.wIn.Offset)
		}
		b.WriteString("        } else {\n")
		b.WriteString("            w_raw[b] = eg_u32x4{0u, 0u, 0u, 0u};\n")
		b.WriteString("        }\n")
		b.WriteString("    }\n")
	}

	indent := "    "
	if k.PDL {
		b.WriteString("    eg_pdl_wait();\n")
		b.WriteString("    if (r < rows) {\n")
		indent = "        "
	}

	fmt.Fprintf(&b, "%sconst uint16_t* px = %s + %s;\n", indent, plan.xIn.buffer(), addr(plan.xIn))
	if plan.resIn != nil {
		fmt.Fprintf(&b, "%sconst uint16_t* pr = %s + %s;\n", indent, plan.resIn.buffer(), addr(plan.resIn))
	}
	if plan.resOut != nil {
		fmt.Fprintf(&b, "%suint16_t* pro = %s + %s;\n", indent, plan.resOut.Name, addr(plan.resOut))
	}
	fmt.Fprintf(&b, "%seg_u32x4 h_raw[NUM_BLOCKS];\n", indent)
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
	// Exact CuTe-DSL 0.6.18 sum-of-squares: __fmul_rn (NO FMA) + sequential __fadd_rn in (b, j=0..7) order.
	fmt.Fprintf(&b, "%s        const float f0 = eg_bf16_to_f32(hv.x), f1 = eg_bf16_hi_to_f32(hv.x);\n", indent)
	fmt.Fprintf(&b, "%s        const float f2 = eg_bf16_to_f32(hv.y), f3 = eg_bf16_hi_to_f32(hv.y);\n", indent)
	fmt.Fprintf(&b, "%s        const float f4 = eg_bf16_to_f32(hv.z), f5 = eg_bf16_hi_to_f32(hv.z);\n", indent)
	fmt.Fprintf(&b, "%s        const float f6 = eg_bf16_to_f32(hv.w), f7 = eg_bf16_hi_to_f32(hv.w);\n", indent)
	fmt.Fprintf(&b, "%s        acc = __fadd_rn(acc, __fmul_rn(f0, f0));\n", indent)
	fmt.Fprintf(&b, "%s        acc = __fadd_rn(acc, __fmul_rn(f1, f1));\n", indent)
	fmt.Fprintf(&b, "%s        acc = __fadd_rn(acc, __fmul_rn(f2, f2));\n", indent)
	fmt.Fprintf(&b, "%s        acc = __fadd_rn(acc, __fmul_rn(f3, f3));\n", indent)
	fmt.Fprintf(&b, "%s        acc = __fadd_rn(acc, __fmul_rn(f4, f4));\n", indent)
	fmt.Fprintf(&b, "%s        acc = __fadd_rn(acc, __fmul_rn(f5, f5));\n", indent)
	fmt.Fprintf(&b, "%s        acc = __fadd_rn(acc, __fmul_rn(f6, f6));\n", indent)
	fmt.Fprintf(&b, "%s        acc = __fadd_rn(acc, __fmul_rn(f7, f7));\n", indent)
	fmt.Fprintf(&b, "%s    } else {\n", indent)
	fmt.Fprintf(&b, "%s        h_raw[b] = eg_u32x4{0u, 0u, 0u, 0u};\n", indent)
	fmt.Fprintf(&b, "%s    }\n", indent)
	fmt.Fprintf(&b, "%s}\n", indent)

	// Ascending warp butterfly shuffle (offsets 1, 2, 4, 8, 16) — ZERO smem, ZERO __syncthreads.
	for _, off := range []int{1, 2, 4, 8, 16} {
		fmt.Fprintf(&b, "%sacc = __fadd_rn(__shfl_xor_sync(0xffffffffu, acc, %d), acc);\n", indent, off)
	}

	// Exact inv-RMS matching flashinfer 0.6.18 CuTe-DSL PTX (pow2 fmaf vs non-pow2 div.rn.f32 + add.rn.f32).
	if k.D&(k.D-1) == 0 {
		fmt.Fprintf(&b, "%sconst float denom = fmaf(acc, %s, %s);\n", indent, floatLiteral(1.0/float32(k.D)), floatLiteral(plan.eps))
	} else {
		fmt.Fprintf(&b, "%sconst float denom = __fadd_rn(__fdiv_rn(acc, %s), %s);\n", indent, floatLiteral(float32(k.D)), floatLiteral(plan.eps))
	}
	fmt.Fprintf(&b, "%sfloat rstd;\n", indent)
	b.WriteString("#if defined(EG_HOST_EMU)\n")
	fmt.Fprintf(&b, "%srstd = rsqrtf(denom);\n", indent)
	b.WriteString("#else\n")
	fmt.Fprintf(&b, "%sasm volatile(\"rsqrt.approx.ftz.f32 %%0, %%1;\" : \"=f\"(rstd) : \"f\"(denom));\n", indent)
	b.WriteString("#endif\n")

	// Normalize & cast: bf16(__fmul_rn(__fmul_rn(h_bf, rstd), w)) -> STG.E.128.
	fmt.Fprintf(&b, "%suint16_t* pno = %s + %s;\n", indent, plan.normOut.Name, addr(plan.normOut))
	b.WriteString("#pragma unroll\n")
	fmt.Fprintf(&b, "%sfor (int b = 0; b < NUM_BLOCKS; ++b) {\n", indent)
	fmt.Fprintf(&b, "%s    const int col = b * 256 + lane * 8;\n", indent)
	fmt.Fprintf(&b, "%s    if (col < %d) {\n", indent, k.D)
	fmt.Fprintf(&b, "%s        const eg_u32x4 hv = h_raw[b];\n", indent)
	if preloadW {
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
		b.WriteString("    eg_pdl_launch_dependents();\n")
	}
	return b.String(), nil
}
