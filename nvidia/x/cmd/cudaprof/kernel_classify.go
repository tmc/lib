package main

import (
	"regexp"
	"strconv"
	"strings"

	"github.com/ianlancetaylor/demangle"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

var mangledSymbolRe = regexp.MustCompile(`\b_Z[0-9A-Za-z_$.]+`)

// demangleKernelName returns a human-readable CUDA/C++ kernel name with
// parameter lists stripped, keeping namespace and template information.
// Names that are not Itanium-mangled are returned unchanged (trimmed).
// If the standard demangler rejects a truncated or CUDA-specific _Z symbol,
// a fallback Itanium identifier decoder extracts the qualified name so raw
// mangled _Z tokens never leak into reports.
func demangleKernelName(name string) string {
	s := strings.TrimSpace(name)
	if s == "" {
		return ""
	}
	if !strings.HasPrefix(s, "_Z") {
		return s
	}

	// Try direct demangling first.
	if out, err := demangle.ToString(s, demangle.NoParams); err == nil && out != "" && !strings.HasPrefix(out, "_Z") {
		return cleanDemangledName(out)
	}

	// Strip common CUDA/compiler suffixes (e.g. .kd, .clone.0, $...) and retry.
	trimmed := s
	for _, sep := range []string{".kd", ".clone", "$"} {
		if idx := strings.Index(trimmed, sep); idx > 2 {
			trimmed = trimmed[:idx]
		}
	}
	if trimmed != s {
		if out, err := demangle.ToString(trimmed, demangle.NoParams); err == nil && out != "" && !strings.HasPrefix(out, "_Z") {
			return cleanDemangledName(out)
		}
	}

	// Fallback: decode Itanium length-prefixed identifiers (_ZN... or _Z<len><id>).
	if out := decodeItaniumIdentifiers(trimmed); out != "" {
		return out
	}
	return strings.TrimPrefix(s, "_Z")
}

func cleanDemangledName(s string) string {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "void ")
	return strings.TrimSpace(s)
}

// decodeItaniumIdentifiers extracts length-prefixed C++ namespace and function
// identifiers from a mangled _Z or _ZN symbol that demangle.ToString rejected.
func decodeItaniumIdentifiers(sym string) string {
	if !strings.HasPrefix(sym, "_Z") {
		return ""
	}
	rest := sym[2:]
	nested := false
	if strings.HasPrefix(rest, "N") {
		nested = true
		rest = rest[1:]
		// Skip optional cv-qualifiers (r, V, K) or ref-qualifiers.
		for len(rest) > 0 && (rest[0] == 'K' || rest[0] == 'V' || rest[0] == 'r') {
			rest = rest[1:]
		}
	}
	var parts []string
	for len(rest) > 0 {
		if rest[0] == 'E' || rest[0] == 'I' {
			break
		}
		if rest[0] < '0' || rest[0] > '9' {
			break
		}
		i := 0
		for i < len(rest) && rest[i] >= '0' && rest[i] <= '9' {
			i++
		}
		n, err := strconv.Atoi(rest[:i])
		if err != nil || n <= 0 {
			break
		}
		if i+n > len(rest) {
			if tail := rest[i:]; len(tail) > 0 {
				parts = append(parts, tail)
			}
			break
		}
		parts = append(parts, rest[i:i+n])
		rest = rest[i+n:]
		if !nested {
			break
		}
	}
	if len(parts) == 0 {
		return ""
	}
	return strings.Join(parts, "::")
}

// demangleText replaces every Itanium-mangled _Z... symbol in s with its
// demangled name.
func demangleText(s string) string {
	if !strings.Contains(s, "_Z") {
		return s
	}
	return mangledSymbolRe.ReplaceAllStringFunc(s, demangleKernelName)
}

// kernelFamilyOrder is the canonical display order of semantic kernel families.
var kernelFamilyOrder = []string{
	"gemm",
	"attention",
	"comm",
	"moe",
	"norm",
	"rope",
	"kv_cache",
	"activation",
	"quant",
	"memory",
	"cuda_graph",
	"other",
}

// kernelFamilyColor returns a high-contrast accessible color for each semantic
// family. Communication is deliberately colored apart (coral/orange) from
// compute families.
func kernelFamilyColor(family string) string {
	switch family {
	case "gemm":
		return "#2563eb" // blue
	case "attention":
		return "#7c3aed" // violet
	case "comm":
		return "#ea580c" // coral-orange (distinct from compute)
	case "moe":
		return "#0d9488" // teal
	case "norm":
		return "#16a34a" // green
	case "rope":
		return "#059669" // emerald
	case "kv_cache":
		return "#0284c7" // sky
	case "activation":
		return "#db2777" // pink
	case "quant":
		return "#4f46e5" // indigo
	case "memory":
		return "#64748b" // slate
	case "cuda_graph":
		return "#0891b2" // cyan
	default:
		return "#94a3b8" // muted gray
	}
}

// classifyKernelFamily maps a CUDA activity subtype and kernel name (mangled
// or demangled) into one of the 10 semantic LLM/CUDA families:
// attention, gemm, comm, norm, moe, rope, kv_cache, activation, quant, memory,
// cuda_graph (for graph-level replay envelopes), or "other" as fallback.
//
// Names are always demangled before matching so Itanium-mangled symbols such as
// _ZN7cutlass..., _ZN7deep_ep..., _ZN10flashinfer..., _ZN2at6native... match
// cleanly.
func classifyKernelFamily(subtype, name string) string {
	return classifyKernelFamilyWithMap(subtype, name, nil)
}

// classifyKernelFamilyWithMap classifies a CUDA activity subtype and kernel
// name into a semantic family. When fm is non-nil, its rules are evaluated in
// file order before built-in kernel heuristics (after graph_trace and
// memcpy/memset subtype handling).
func classifyKernelFamilyWithMap(subtype, name string, fm *advise.FamilyMap) string {
	if subtype == "graph_trace" {
		return "cuda_graph"
	}
	demangled := demangleKernelName(name)
	low := strings.ToLower(demangled)

	if subtype == "memcpy" || subtype == "memset" {
		if strings.Contains(low, "peer") || strings.Contains(low, "ptop") || strings.Contains(low, "p2p") {
			return "comm"
		}
		return "memory"
	}

	if fm != nil {
		if fam, ok := fm.Lookup(name, demangled); ok {
			return fam
		}
	}

	// 1. Communication / collectives (highest priority: fused comm+compute is comm).
	if isCollectiveKernelName(low) ||
		strings.Contains(low, "peer copy") ||
		strings.Contains(low, "peer_copy") {
		return "comm"
	}

	// 2. KV-cache management (check before attention so reshape_and_cache /
	// copy_blocks / swap_blocks don't get misclassified, while FlashInfer
	// BatchDecodeWithPagedKVCache still classifies as attention).
	isAttnPaged := strings.Contains(low, "batchdecodewithpagedkvcache") ||
		strings.Contains(low, "batchprefillwith") ||
		strings.Contains(low, "singledecodewith") ||
		strings.Contains(low, "singleprefillwith") ||
		strings.Contains(low, "paged_attention")
	if !isAttnPaged && (strings.Contains(low, "reshape_and_cache") ||
		strings.Contains(low, "copy_blocks") ||
		strings.Contains(low, "swap_blocks") ||
		strings.Contains(low, "cache_append") ||
		strings.Contains(low, "store_kv") ||
		strings.Contains(low, "kv_cache") ||
		strings.Contains(low, "paged_kv") ||
		strings.Contains(low, "concat_and_cache")) {
		return "kv_cache"
	}

	// 3. Attention (FlashInfer, FlashAttention, FMHA, FA2/FA3, SDPA, MLA, etc.).
	// Exclude flashinfer::sampling / flashinfer::norm / flashinfer::rope so they
	// land in their own semantic families.
	if isAttnPaged ||
		strings.Contains(low, "flash_attn") ||
		strings.Contains(low, "flashattn") ||
		strings.Contains(low, "flash_fwd") ||
		strings.Contains(low, "fmha") ||
		strings.Contains(low, "fa2_") || strings.Contains(low, "_fa2") ||
		strings.Contains(low, "fa3_") || strings.Contains(low, "_fa3") ||
		strings.Contains(low, "fa4_") || strings.Contains(low, "_fa4") ||
		strings.Contains(low, "sdpa") ||
		strings.Contains(low, "decode_attention") ||
		strings.Contains(low, "prefill_attention") ||
		strings.Contains(low, "chunked_prefill") ||
		strings.Contains(low, "cascade") ||
		strings.Contains(low, "tree_attn") ||
		strings.Contains(low, "attention") ||
		strings.Contains(low, "attn") ||
		strings.Contains(low, "mla_") || strings.Contains(low, "_mla") ||
		(strings.Contains(low, "flashinfer") &&
			!strings.Contains(low, "sampling") &&
			!strings.Contains(low, "norm") &&
			!strings.Contains(low, "rope") &&
			!strings.Contains(low, "rotary") &&
			!strings.Contains(low, "quant")) {
		return "attention"
	}

	// 3b. Overlay MoE GEMMs (check before generic GEMM so moe_bf16_* and
	// moe_lowbs_slots* stay in moe even if their suffix names gemm/tcgen05).
	if strings.Contains(low, "moe_bf16_") ||
		strings.Contains(low, "moe_lowbs_slots") {
		return "moe"
	}

	// 4. GEMM / MatMul / Linear (check before quant so fp8_gemm / nvfp4_gemm /
	// marlin_gemm_int4 land in gemm rather than quant).
	if strings.Contains(low, "gemm") ||
		strings.Contains(low, "gemv") ||
		strings.Contains(low, "cutlass") ||
		strings.Contains(low, "cublas") ||
		strings.Contains(low, "nvjet") ||
		strings.Contains(low, "xmma") ||
		strings.Contains(low, "tcgen05") ||
		strings.Contains(low, "wgmma") ||
		strings.Contains(low, "marlin") ||
		strings.Contains(low, "hgemm") ||
		strings.Contains(low, "sgemm") ||
		strings.Contains(low, "bgemm") ||
		strings.Contains(low, "dgemm") ||
		strings.Contains(low, "igemm") ||
		strings.Contains(low, "matmul") ||
		strings.Contains(low, "matvec") ||
		strings.Contains(low, "scaled_mm") ||
		strings.Contains(low, "linear") ||
		strings.Contains(low, "bmm") ||
		strings.Contains(low, "splitk") ||
		strings.Contains(low, "wgrad") ||
		strings.Contains(low, "dgrad") {
		return "gemm"
	}

	// 5. MoE routing / permutation / gating (check before activation so
	// topk_gating / moe_align / fused_moe land in moe, while top_k_top_p_sampling
	// lands in activation).
	if strings.Contains(low, "moe_") ||
		strings.Contains(low, "_moe") ||
		strings.Contains(low, "fused_moe") ||
		strings.Contains(low, "router") ||
		strings.Contains(low, "expert") ||
		strings.Contains(low, "permute") ||
		strings.Contains(low, "unpermute") ||
		strings.Contains(low, "scatter_add") ||
		strings.Contains(low, "align_block") ||
		strings.Contains(low, "sort_tokens") ||
		strings.Contains(low, "gating") ||
		strings.Contains(low, "finalize_moe") ||
		((strings.Contains(low, "topk") || strings.Contains(low, "top_k")) &&
			!strings.Contains(low, "sampl") &&
			!strings.Contains(low, "topp") &&
			!strings.Contains(low, "top_p") &&
			!strings.Contains(low, "renorm")) {
		return "moe"
	}

	// 6. Normalization.
	if strings.Contains(low, "rmsnorm") ||
		strings.Contains(low, "rms_norm") ||
		strings.Contains(low, "layernorm") ||
		strings.Contains(low, "layer_norm") ||
		strings.Contains(low, "fused_add_rms") ||
		strings.Contains(low, "fused_dual_res_rms") ||
		strings.Contains(low, "group_norm") ||
		strings.Contains(low, "groupnorm") ||
		strings.Contains(low, "qk_norm") ||
		strings.Contains(low, "qknorm") {
		return "norm"
	}

	// 7. RoPE / positional & token embeddings.
	if strings.Contains(low, "rotary") ||
		strings.Contains(low, "rope") ||
		strings.Contains(low, "pos_emb") ||
		strings.Contains(low, "apply_rotary") ||
		strings.Contains(low, "embedding") ||
		strings.Contains(low, "embed_tokens") {
		return "rope"
	}

	// 8. Activations, softmax, sampling, logits.
	if strings.Contains(low, "silu") ||
		strings.Contains(low, "swiglu") ||
		strings.Contains(low, "gelu") ||
		strings.Contains(low, "geglu") ||
		strings.Contains(low, "relu") ||
		strings.Contains(low, "act_and_mul") ||
		strings.Contains(low, "softmax") ||
		strings.Contains(low, "sampling") ||
		strings.Contains(low, "sample") ||
		strings.Contains(low, "argmax") ||
		strings.Contains(low, "topp") ||
		strings.Contains(low, "top_p") ||
		strings.Contains(low, "topk_sample") ||
		strings.Contains(low, "min_p") ||
		strings.Contains(low, "renorm_prob") ||
		strings.Contains(low, "multinomial") ||
		strings.Contains(low, "gumbel") ||
		strings.Contains(low, "logit") ||
		strings.Contains(low, "sigmoid") ||
		strings.Contains(low, "tanh") {
		return "activation"
	}

	// 9. Quantization / dequantization / scaling casts.
	// Strip template arguments so enum/type parameters such as
	// <MoeA2ACombineQuantMode::...> do not misclassify non-quant kernels.
	lowBase := stripTemplateArgs(low)
	if strings.Contains(lowBase, "quant") ||
		strings.Contains(lowBase, "dequant") ||
		strings.Contains(lowBase, "fp8") ||
		strings.Contains(lowBase, "nvfp4") ||
		strings.Contains(lowBase, "int8") ||
		strings.Contains(lowBase, "int4") ||
		strings.Contains(lowBase, "scale_cast") ||
		strings.Contains(lowBase, "e4m3") ||
		strings.Contains(lowBase, "e5m2") {
		return "quant"
	}

	// 10. Memory / elementwise / PyTorch ATen native kernels.
	if strings.Contains(low, "memcpy") ||
		strings.Contains(low, "memset") ||
		strings.Contains(low, "elementwise") ||
		strings.Contains(low, "copy_kernel") ||
		strings.Contains(low, "cat_kernel") ||
		strings.Contains(low, "index_select") ||
		strings.Contains(low, "gather") ||
		strings.Contains(low, "scatter") ||
		strings.Contains(low, "transpose") ||
		strings.Contains(low, "contiguous") ||
		strings.Contains(low, "fill_kernel") ||
		strings.Contains(low, "reduce_kernel") ||
		strings.Contains(low, "at::native::") ||
		strings.Contains(low, "concat") ||
		strings.Contains(low, "reduce") ||
		strings.Contains(low, "copy") ||
		strings.Contains(low, "cast") ||
		strings.Contains(low, "slice") ||
		strings.Contains(low, "pad") ||
		strings.Contains(low, "arange") ||
		strings.Contains(low, "triton_poi") ||
		strings.Contains(low, "triton_red") {
		return "memory"
	}

	return "other"
}

// stripTemplateArgs removes balanced C++ template argument lists (<...>) from s.
func stripTemplateArgs(s string) string {
	if !strings.ContainsRune(s, '<') {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	depth := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '<':
			depth++
		case '>':
			if depth > 0 {
				depth--
			} else {
				b.WriteByte(s[i])
			}
		default:
			if depth == 0 {
				b.WriteByte(s[i])
			}
		}
	}
	return b.String()
}
