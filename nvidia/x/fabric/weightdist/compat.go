package weightdist

import "strings"

// CompatPolicy configures [AcceleratorCompatible]. Its zero value fails closed
// for cross-family transfers and for unknown accelerators on the authoritative
// post-fetch check because an empty DType is treated as potentially quantized.
type CompatPolicy struct {
	SourceType   SourceType
	Quantization string
	DType        string
	// DeferUnknown controls how an empty (unknown) accelerator is handled for
	// quantized weights. True defers the check to the post-fetch stage (when
	// lightweight SourceInstanceRef omits accelerator); false enforces the
	// authoritative fail-closed post-fetch check.
	DeferUnknown bool
}

var unquantizedDTypes = map[string]bool{
	"float32":  true,
	"float":    true,
	"f32":      true,
	"float16":  true,
	"half":     true,
	"f16":      true,
	"bfloat16": true,
	"bf16":     true,
}

func normalizeDType(dtype string) string {
	s := strings.ToLower(strings.TrimSpace(dtype))
	return strings.TrimPrefix(s, "torch.")
}

func isUnquantized(quantization, dtype string) bool {
	q := strings.ToLower(strings.TrimSpace(quantization))
	if q != "" && q != "none" {
		return false
	}
	return unquantizedDTypes[normalizeDType(dtype)]
}

func isHeteroSourceType(st SourceType) bool {
	return st == SourceWeights
}

func isHeteroWeightPair(target, source string) bool {
	return (target == "cuda" && source == "xpu") || (target == "xpu" && source == "cuda")
}

// AcceleratorCompatible reports whether a pulling target worker may pull from
// source under p, implementing ModelExpress's fail-closed compatibility gate:
//   - Exact known family matches are always allowed.
//   - Cross-family transfers are allowed only for [SourceWeights], the
//     allowlisted ("cuda", "xpu") family pair, and explicitly unquantized
//     weights (Quantization in {"", "none"} and allowlisted float/half/bf16
//     DType).
//   - Empty (unknown) accelerators are deferred when p.DeferUnknown is true
//     and rejected when p.DeferUnknown is false for quantized weights.
func AcceleratorCompatible(target, source string, p CompatPolicy) bool {
	sameKnown := target != "" && source != "" && target == source

	if !p.DeferUnknown && isHeteroSourceType(p.SourceType) && !sameKnown && !isUnquantized(p.Quantization, p.DType) {
		return false
	}

	if target == "" || source == "" {
		return true
	}
	if target == source {
		return true
	}
	if isHeteroSourceType(p.SourceType) {
		if !isHeteroWeightPair(target, source) {
			return false
		}
		return isUnquantized(p.Quantization, p.DType)
	}
	return false
}
