package tileir

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// Attribute tags for self-contained attributes in CUDA Tile IR bytecode
// (include/cuda_tile/Dialect/CudaTile/IR/BytecodeAttrOpcodes.td:43-55).
// attrTagInteger (1) and attrTagFloat (2) are defined in ast_reduce.go.
const (
	attrTagBool              = 3
	attrTagString            = 5
	attrTagDictionary        = 10
	attrTagOptimizationHints = 11
)

// OptHintKind identifies the value kind of an entry in an architecture's
// optimization_hints dictionary.
type OptHintKind uint8

const (
	OptHintBool OptHintKind = iota + 1
	OptHintInt
	OptHintString
)

// OptHintValue is one typed value inside an optimization_hints architecture
// dictionary.
type OptHintValue struct {
	Kind OptHintKind
	Bool bool
	Int  int64
	Str  string
}

// String formats v in MLIR OptimizationHintsAttr assembly form (without type
// suffix, matching NVIDIA/cuda-tile OptimizationHintsAttr::print).
func (v OptHintValue) String() string {
	switch v.Kind {
	case OptHintBool:
		if v.Bool {
			return "true"
		}
		return "false"
	case OptHintInt:
		return strconv.FormatInt(v.Int, 10)
	case OptHintString:
		return strconv.Quote(v.Str)
	default:
		return "<invalid>"
	}
}

// OptHints represents a CUDA Tile optimization_hints attribute: a map from
// architecture key (for example "sm_103", "sm_100", or "default") to a map of
// hint key (for example "latency", "allow_tma", "occupancy", "num_cta_in_cga")
// to typed value.
type OptHints map[string]map[string]OptHintValue

// String formats h in canonical MLIR assembly form, with outer architecture
// keys and inner hint keys sorted alphabetically:
//
//	<>                                          (empty)
//	<sm_103 = {allow_tma = true, latency = 4}>  (non-empty)
func (h OptHints) String() string {
	if len(h) == 0 {
		return "<>"
	}
	archs := make([]string, 0, len(h))
	for arch := range h {
		archs = append(archs, arch)
	}
	slices.Sort(archs)

	var b strings.Builder
	b.WriteByte('<')
	for i, arch := range archs {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString(arch)
		b.WriteString(" = {")
		inner := h[arch]
		keys := make([]string, 0, len(inner))
		for k := range inner {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for j, k := range keys {
			if j > 0 {
				b.WriteString(", ")
			}
			b.WriteString(k)
			b.WriteString(" = ")
			b.WriteString(inner[k].String())
		}
		b.WriteByte('}')
	}
	b.WriteByte('>')
	return b.String()
}

// ParseOptHints parses textual optimization_hints syntax such as
// "<>", "<{}>", or "<sm_103 = {latency = 4, allow_tma = true}>".
func ParseOptHints(text string) (OptHints, error) {
	s := strings.TrimSpace(text)
	if !strings.HasPrefix(s, "<") || !strings.HasSuffix(s, ">") {
		return nil, astUnsupported("optimization_hints %q must be enclosed in <...>", text)
	}
	body := strings.TrimSpace(s[1 : len(s)-1])
	out := make(OptHints)
	if body == "" || body == "{}" {
		return out, nil
	}
	for _, entry := range SplitOperands(body) {
		archRaw, rhs, ok := strings.Cut(entry, "=")
		if !ok {
			return nil, astUnsupported("optimization_hints entry %q missing '='", entry)
		}
		arch, err := unquoteHintKey(archRaw)
		if err != nil || arch == "" {
			return nil, astUnsupported("invalid optimization_hints architecture key %q", archRaw)
		}
		if _, dup := out[arch]; dup {
			return nil, astUnsupported("duplicate optimization_hints architecture key %q", arch)
		}
		rhs = strings.TrimSpace(rhs)
		if !strings.HasPrefix(rhs, "{") || !strings.HasSuffix(rhs, "}") {
			return nil, astUnsupported("optimization_hints entry %q must map to a {...} dictionary", arch)
		}
		innerBody := strings.TrimSpace(rhs[1 : len(rhs)-1])
		inner := make(map[string]OptHintValue)
		if innerBody != "" {
			for _, kv := range SplitOperands(innerBody) {
				kRaw, vRaw, ok := strings.Cut(kv, "=")
				if !ok {
					return nil, astUnsupported("optimization_hints entry %q in %s missing '='", kv, arch)
				}
				k, err := unquoteHintKey(kRaw)
				if err != nil || k == "" {
					return nil, astUnsupported("invalid optimization_hints key %q in %s", kRaw, arch)
				}
				if _, dup := inner[k]; dup {
					return nil, astUnsupported("duplicate optimization_hints key %q in %s", k, arch)
				}
				val, err := parseOptHintValue(vRaw)
				if err != nil {
					return nil, astUnsupported("optimization_hints %s.%s: %v", arch, k, err)
				}
				inner[k] = val
			}
		}
		out[arch] = inner
	}
	return out, nil
}

func unquoteHintKey(raw string) (string, error) {
	s := strings.TrimSpace(raw)
	if strings.HasPrefix(s, "\"") {
		return strconv.Unquote(s)
	}
	return s, nil
}

func parseOptHintValue(raw string) (OptHintValue, error) {
	s := strings.TrimSpace(raw)
	switch {
	case s == "true":
		return OptHintValue{Kind: OptHintBool, Bool: true}, nil
	case s == "false":
		return OptHintValue{Kind: OptHintBool, Bool: false}, nil
	case strings.HasPrefix(s, "\""):
		u, err := strconv.Unquote(s)
		if err != nil {
			return OptHintValue{}, fmt.Errorf("invalid string literal %q: %w", s, err)
		}
		return OptHintValue{Kind: OptHintString, Str: u}, nil
	}
	numStr := s
	if before, after, hasType := strings.Cut(s, ":"); hasType {
		typStr := strings.TrimSpace(after)
		t, err := ParseType(typStr)
		if err != nil || !t.IsInt() {
			return OptHintValue{}, fmt.Errorf("unsupported hint value type %q", typStr)
		}
		numStr = strings.TrimSpace(before)
	}
	v, err := strconv.ParseInt(numStr, 10, 64)
	if err != nil {
		return OptHintValue{}, fmt.Errorf("unsupported hint value %q", s)
	}
	return OptHintValue{Kind: OptHintInt, Int: v}, nil
}

// encodeOptHintsSelfContained appends tag 11 (OptimizationHints) followed by
// the inline dictionary encoding of h. Used in the function table section
// (BytecodeWriter.cpp:1605, writeSelfContainedAttribute).
func encodeOptHintsSelfContained(dst []byte, h OptHints, bm *BytecodeModule) []byte {
	dst = appendVarInt(dst, attrTagOptimizationHints)
	return encodeOptHintsInline(dst, h, bm)
}

// encodeOptHintsInline appends the inline encoding of OptimizationHintsAttr
// (its outer DictionaryAttr without tag 10, where each entry maps an arch
// string index to a self-contained DictionaryAttr with tag 10 whose values are
// self-contained Bool/Integer/String attributes). Used directly for operation
// attributes (load_view_tko, store_view_tko) and after tag 11 for self-contained
// function entry attributes.
func encodeOptHintsInline(dst []byte, h OptHints, bm *BytecodeModule) []byte {
	archs := make([]string, 0, len(h))
	for arch := range h {
		archs = append(archs, arch)
	}
	slices.Sort(archs)

	dst = appendVarInt(dst, uint64(len(archs)))
	for _, arch := range archs {
		dst = appendVarInt(dst, uint64(registerString(&bm.Strings, arch)))
		dst = appendVarInt(dst, attrTagDictionary)
		inner := h[arch]
		keys := make([]string, 0, len(inner))
		for k := range inner {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		dst = appendVarInt(dst, uint64(len(keys)))
		for _, k := range keys {
			dst = appendVarInt(dst, uint64(registerString(&bm.Strings, k)))
			v := inner[k]
			switch v.Kind {
			case OptHintBool:
				dst = appendVarInt(dst, attrTagBool)
				if v.Bool {
					dst = append(dst, 1)
				} else {
					dst = append(dst, 0)
				}
			case OptHintInt:
				dst = appendVarInt(dst, attrTagInteger)
				dst = appendVarInt(dst, uint64(registerType(&bm.Types, Int64)))
				dst = appendVarInt(dst, uint64(v.Int))
			case OptHintString:
				dst = appendVarInt(dst, attrTagString)
				dst = appendVarInt(dst, uint64(registerString(&bm.Strings, v.Str)))
			}
		}
	}
	return dst
}

// decodeOptHintsSelfContained reads a self-contained OptimizationHintsAttr
// (tag 11 followed by its inline dictionary payload).
func decodeOptHintsSelfContained(c *astCursor, strs []string, types []Type) (OptHints, error) {
	tag, err := c.uint()
	if err != nil {
		return nil, err
	}
	if tag != attrTagOptimizationHints {
		return nil, fmt.Errorf("tileir: expected optimization_hints tag %d, got %d", attrTagOptimizationHints, tag)
	}
	return decodeOptHintsInline(c, strs, types)
}

// decodeOptHintsInline reads an inline OptimizationHintsAttr payload.
func decodeOptHintsInline(c *astCursor, strs []string, types []Type) (OptHints, error) {
	nArchs, err := c.uint()
	if err != nil || nArchs > uint64(len(c.data)-c.off) {
		return nil, fmt.Errorf("tileir: invalid optimization_hints dictionary length")
	}
	out := make(OptHints, nArchs)
	for range nArchs {
		archIdx, err := c.uint()
		if err != nil || archIdx >= uint64(len(strs)) || strs[archIdx] == "" {
			return nil, fmt.Errorf("tileir: invalid optimization_hints architecture string index")
		}
		arch := strs[archIdx]
		if _, dup := out[arch]; dup {
			return nil, fmt.Errorf("tileir: duplicate optimization_hints architecture %q", arch)
		}
		dictTag, err := c.uint()
		if err != nil || dictTag != attrTagDictionary {
			return nil, fmt.Errorf("tileir: expected dictionary tag %d for optimization_hints %q, got %d", attrTagDictionary, arch, dictTag)
		}
		nKeys, err := c.uint()
		if err != nil || nKeys > uint64(len(c.data)-c.off) {
			return nil, fmt.Errorf("tileir: invalid optimization_hints inner dictionary length for %q", arch)
		}
		inner := make(map[string]OptHintValue, nKeys)
		for range nKeys {
			keyIdx, err := c.uint()
			if err != nil || keyIdx >= uint64(len(strs)) || strs[keyIdx] == "" {
				return nil, fmt.Errorf("tileir: invalid optimization_hints key string index in %q", arch)
			}
			key := strs[keyIdx]
			if _, dup := inner[key]; dup {
				return nil, fmt.Errorf("tileir: duplicate optimization_hints key %q in %q", key, arch)
			}
			valTag, err := c.uint()
			if err != nil {
				return nil, err
			}
			switch valTag {
			case attrTagBool:
				if c.off >= len(c.data) {
					return nil, fmt.Errorf("tileir: truncated bool optimization hint %s.%s", arch, key)
				}
				b := c.data[c.off]
				c.off++
				if b > 1 {
					return nil, fmt.Errorf("tileir: invalid bool optimization hint %s.%s value %d", arch, key, b)
				}
				inner[key] = OptHintValue{Kind: OptHintBool, Bool: b == 1}
			case attrTagInteger:
				typeIdx, err := c.uint()
				if err != nil || typeIdx >= uint64(len(types)) || types[typeIdx] == nil || !types[typeIdx].IsInt() {
					return nil, fmt.Errorf("tileir: invalid integer type index for optimization hint %s.%s", arch, key)
				}
				raw, err := c.uint()
				if err != nil {
					return nil, err
				}
				v := int64(raw)
				if w := bitWidth(types[typeIdx].Kind()); w > 0 && w < 64 {
					shift := uint(64 - w)
					v = int64(raw<<shift) >> shift
				}
				inner[key] = OptHintValue{Kind: OptHintInt, Int: v}
			case attrTagString:
				strIdx, err := c.uint()
				if err != nil || strIdx >= uint64(len(strs)) {
					return nil, fmt.Errorf("tileir: invalid string index for optimization hint %s.%s", arch, key)
				}
				inner[key] = OptHintValue{Kind: OptHintString, Str: strs[strIdx]}
			default:
				return nil, astUnsupported("optimization_hints value attribute tag %d", valTag)
			}
		}
		out[arch] = inner
	}
	return out, nil
}
