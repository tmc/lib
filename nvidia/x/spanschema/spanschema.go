package spanschema

import (
	"slices"
	"sort"
	"strings"
)

// Version identifies the core vocabulary: span kinds, kernel roles, and
// every attribute key outside serve.*.
const Version = "1.23.0"

// ServeVersion identifies the serve.* attribute vocabulary.
const ServeVersion = "1.0.0"

var (
	core        = strings.Fields(coreKeys)
	serve       = strings.Fields(serveKeys)
	coreFloats  = strings.Fields(coreFloatKeys)
	serveFloats = strings.Fields(serveFloatKeys)

	keys   = merge(core, serve)
	floats = merge(coreFloats, serveFloats)
)

func merge(a, b []string) []string {
	m := append(slices.Clone(a), b...)
	slices.Sort(m)
	return m
}

// Kinds returns the registered span_kind values in sorted order.
func Kinds() []string {
	return strings.Fields("abba_jitter_comparison abba_region_jitter candidate capture collective delta_arm delta_comparison delta_gemm_shape delta_op gpu host host.cuda_api host.cuda_capture host.cuda_step iket_diff iket_overhead_abba iket_stage kernel layer nvtx pd_role prefill rank_operation rank_step request step transfer")
}

// KernelRoles returns the registered kernel.role values in sorted order.
// A role names the transformer operation a kernel span performs the same
// way for every engine, so one query can group engines by it. A fused
// kernel's role is its primary operation, the projection of a GEMM with an
// epilogue; cast is a dtype conversion, quantization included; megakernel
// is a persistent kernel that runs several roles as stages, each of whose
// stage spans carries its own role.
func KernelRoles() []string {
	return strings.Fields("argmax attention attn_combine cast down embed gate_up lm_head megakernel norm o_proj qkv rope swiglu")
}

// Keys returns the registered literal attribute keys of both
// vocabularies in sorted order. Legacy unprefixed names are retained for
// existing consumers. Dynamic op_<name>_ms, stall_<reason>_pct,
// pcsamp.stall_<reason>_pct, and iket.<stage> families are described by
// Valid.
func Keys() []string { return slices.Clone(keys) }

// ServeKeys returns the registered serve.* attribute keys in sorted
// order. They are versioned by ServeVersion, not Version.
func ServeKeys() []string { return slices.Clone(serve) }

// FloatKeys returns the registered literal keys whose values are float64,
// in sorted order.
func FloatKeys() []string { return slices.Clone(floats) }

// Valid reports whether key belongs to either vocabulary. Dynamic names
// must contain a nonempty ASCII identifier, or for the
// iket.<stage>.payload_{min,p50,max} family a dotted stage name; arbitrary
// iket.* keys are not accepted.
func Valid(key string) bool {
	if contains(keys, key) {
		return true
	}
	for _, family := range [][2]string{{"op_", "_ms"}, {"stall_", "_pct"}, {"pcsamp.stall_", "_pct"}, {"iket.", ".p50_ns"}, {"iket.", ".p99_ns"}, {"iket.", ".max_ns"}} {
		if middle, ok := infix(key, family[0], family[1]); ok && identifier(middle) {
			return true
		}
	}
	return isStagePayload(key)
}

// IsFloat reports whether key is registered as a float64 attribute,
// including the dynamic op_<name>_ms, stall_<reason>_pct,
// pcsamp.stall_<reason>_pct, and iket.<stage>.payload_* families, so that
// whole-valued numbers keep their OTLP doubleValue encoding.
func IsFloat(key string) bool {
	if contains(floats, key) {
		return true
	}
	for _, family := range [][2]string{{"op_", "_ms"}, {"stall_", "_pct"}, {"pcsamp.stall_", "_pct"}} {
		if middle, ok := infix(key, family[0], family[1]); ok && middle != "" {
			return true
		}
	}
	return isStagePayload(key)
}

func contains(sorted []string, key string) bool {
	i := sort.SearchStrings(sorted, key)
	return i < len(sorted) && sorted[i] == key
}

// infix returns key with prefix and suffix trimmed, if it has both.
func infix(key, prefix, suffix string) (string, bool) {
	if !strings.HasPrefix(key, prefix) || !strings.HasSuffix(key, suffix) {
		return "", false
	}
	return strings.TrimSuffix(strings.TrimPrefix(key, prefix), suffix), true
}

func identifier(s string) bool {
	if s == "" {
		return false
	}
	for _, c := range s {
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_') {
			return false
		}
	}
	return true
}

// isStagePayload reports whether key is iket.<stage>.payload_min,
// payload_p50, or payload_max, where <stage> is one or more dot-separated
// ASCII identifiers such as rmsnorm.block_reduce.
func isStagePayload(key string) bool {
	stage, ok := strings.CutPrefix(key, "iket.")
	if !ok {
		return false
	}
	i := strings.LastIndexByte(stage, '.')
	if i < 0 {
		return false
	}
	switch stage[i+1:] {
	case "payload_min", "payload_p50", "payload_max":
	default:
		return false
	}
	for _, seg := range strings.Split(stage[:i], ".") {
		if !identifier(seg) {
			return false
		}
	}
	return true
}
