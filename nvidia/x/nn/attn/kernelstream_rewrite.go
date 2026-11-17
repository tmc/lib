package attn

import (
	"slices"
	"strings"
)

// KernelStreamRewrite applies the named rewrite rules, in order, to baseLines, a
// candidate's 30 source lines, and returns the rewritten lines and the
// rules it applied: lowercased, without duplicates or unknown names. If
// baseLines has fewer than 30 elements, KernelStreamRewrite starts from the first
// candidate's lines with baseLines laid over them; if more, it uses the
// first 30. It does not modify baseLines.
//
// The rules are:
//
//	vec4_ldg128         128-bit float4 loads in Stage s0
//	warp_shfl_bfly      warp butterfly reduction in Stage s0
//	swizzle_128b        128-byte XOR swizzle of s_norm
//	reg_tile_2x4        two float4 weights per loop step in Stage s1
//	launch_bounds_4cta  __launch_bounds__(256, 4)
//	fast_math_mufu      __expf and __frcp_rn in Stage s1
//	cp_async_2stage     streaming __ldcs weight loads in Stage s1
//	l2_evict_last       __ldca activation loads in Stage s0
func KernelStreamRewrite(baseLines, rules []string) (lines, applied []string) {
	if len(baseLines) >= 30 {
		lines = slices.Clone(baseLines[:30])
	} else {
		lines = knobs[0].lines()
		for i := 0; i < len(baseLines) && i < len(lines); i++ {
			lines[i] = baseLines[i]
		}
	}

	seen := make(map[string]bool, len(rules))
	for _, rawRule := range rules {
		ruleID := strings.TrimSpace(strings.ToLower(rawRule))
		if ruleID == "" || seen[ruleID] {
			continue
		}
		switch ruleID {
		case "vec4_ldg128":
			if !strings.Contains(lines[5], "__ldca") {
				lines[5] = "        float4 xv = reinterpret_cast<const float4*>(x)[tid]; // 128-bit LDG.E.128 coalesced"
			}
			lines[6] = "        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();"
			if !strings.Contains(lines[12], "<< 2") && !strings.Contains(lines[12], "& 3") {
				lines[12] = "    reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);"
			}
			ensureStage1Float4Loop(lines)

		case "warp_shfl_bfly":
			lines[8] = "    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);"
			lines[9] = "    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads(); // 8-warp summary"

		case "swizzle_128b":
			lines[12] = "    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w); // Swizzle128B LOP3.LUT"
			ensureStage1Float4Loop(lines)
			lines[20] = "        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)]; // Swizzle128B LDS.128"

		case "reg_tile_2x4":
			ensureStage1Float4Loop(lines)
			if !strings.Contains(lines[18], "cp.async") {
				lines[18] = "    #pragma unroll 4 // 2x4 register accumulator tile"
			}
			lines[19] = "    for (int k4 = 0; k4 < 256; k4 += 2) {"
			if !strings.Contains(lines[21], "__ldcs") {
				lines[21] = "        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]; // paired LDG.E.128"
			}

		case "launch_bounds_4cta":
			lines[26] = "__global__ void __launch_bounds__(256, 4) fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {"
			lines[27] = "    __shared__ __align__(16) float s_norm[1024];"

		case "fast_math_mufu":
			ensureStage1Float4Loop(lines)
			lines[22] = "        acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y)); // MUFU.EX2+RCP"

		case "cp_async_2stage":
			ensureStage1Float4Loop(lines)
			lines[18] = "    #pragma unroll 4 // 2-stage cp.async.cg + wait_group<1> hides HBM latency"
			lines[21] = "        float4 w4 = __ldcs(&reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]); // L2::evict_first streaming weight"

		case "l2_evict_last":
			lines[5] = "        float4 xv = __ldca(&reinterpret_cast<const float4*>(x)[tid]); // L2::evict_last persistent residency"
			lines[6] = "        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();"
			if strings.Contains(lines[16], "__syncthreads()") && !strings.Contains(lines[16], "if (") && !strings.Contains(lines[16], "if(") {
				lines[16] = "    __syncthreads(); // formal RAW + Arena WAR + bar.sync verified"
			}

		default:
			continue
		}
		seen[ruleID] = true
		applied = append(applied, ruleID)
	}

	if len(applied) > 0 {
		phaseTag := strings.Join(applied, "+")
		lines[0] = "// Stage s0: Fused RMSNorm (" + phaseTag + ")"
		lines[14] = "// Stage s1: SwiGLU + Warp GEMV Epilogue (" + phaseTag + ")"
	}
	return lines, applied
}

// ensureStage1Float4Loop rewrites Stage s1's loop to step over float4s,
// unless it already does.
func ensureStage1Float4Loop(lines []string) {
	if len(lines) < 30 {
		return
	}
	if !strings.Contains(lines[19], "k4") {
		lines[19] = "    for (int k4 = 0; k4 < 256; ++k4) {"
	}
	if !strings.Contains(lines[20], "a4") {
		lines[20] = "        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4]; // uniform warp broadcast"
	}
	if !strings.Contains(lines[21], "w4") {
		lines[21] = "        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]; // LDG.E.128"
	}
	if !strings.Contains(lines[22], "a4") {
		lines[22] = "        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));"
	}
}
