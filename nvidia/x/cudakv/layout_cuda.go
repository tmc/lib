package cudakv

import (
	"fmt"
	"regexp"
	"strings"
)

var cudaName = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9]*$`)

// CUDA returns CUDA source that describes l to device code: macros
// NAME_SLOTS, NAME_LAYERS, NAME_TOKENS, NAME_HEADS, NAME_HEAD_DIM, the
// element strides NAME_SLOT_STRIDE, NAME_LAYER_STRIDE, NAME_TOKEN_STRIDE
// and NAME_HEAD_STRIDE, and NAME_SCALES, where NAME is name in upper case;
// and device functions name_index and name_scale_index, which return what
// [Layout.Index] and [Layout.ScaleIndex] do for coordinates inside l.
// name_scale_index is omitted when l has no scales.
//
// Kernels that include the source address a buffer of layout l the way
// the host does, and a host check that a buffer's layout equals l before
// launching such a kernel binds the two.
func (l Layout) CUDA(name string) (string, error) {
	if err := l.Check(); err != nil {
		return "", err
	}
	if !cudaName.MatchString(name) {
		return "", fmt.Errorf("%s: kv layout: CUDA name %q is not a letter followed by letters and digits", pkgName, name)
	}
	m := strings.ToUpper(name)
	slot, layer, token, head := l.Strides()
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: cudakv.Layout %v, scale granularity %v.\n", name, l.Codec, l.Scale)
	for _, d := range []struct {
		macro string
		v     int64
	}{
		{"SLOTS", int64(l.Slots)},
		{"LAYERS", int64(l.Layers)},
		{"TOKENS", int64(l.Tokens)},
		{"HEADS", int64(l.Heads)},
		{"HEAD_DIM", int64(l.HeadDim)},
		{"SLOT_STRIDE", slot},
		{"LAYER_STRIDE", layer},
		{"TOKEN_STRIDE", token},
		{"HEAD_STRIDE", head},
		{"SCALES", l.Scales()},
	} {
		fmt.Fprintf(&b, "#define %s_%s %dLL\n", m, d.macro, d.v)
	}
	fmt.Fprintf(&b, `__device__ __forceinline__ long long %[1]s_index(int slot, int layer, int token, int head) {
    return slot * %[2]s_SLOT_STRIDE + layer * %[2]s_LAYER_STRIDE + token * %[2]s_TOKEN_STRIDE + head * %[2]s_HEAD_STRIDE;
}
`, name, m)
	var scale string
	switch l.Scale {
	case NoScale:
		return b.String(), nil
	case ScalePerTensor:
		scale = "0"
	case ScalePerLayerHead:
		scale = fmt.Sprintf("((long long)slot * %[1]s_LAYERS + layer) * %[1]s_HEADS + head", m)
	case ScalePerToken:
		scale = fmt.Sprintf("((long long)slot * %[1]s_LAYERS + layer) * %[1]s_TOKENS + token", m)
	case ScalePerTokenHead:
		scale = fmt.Sprintf("(((long long)slot * %[1]s_LAYERS + layer) * %[1]s_TOKENS + token) * %[1]s_HEADS + head", m)
	}
	fmt.Fprintf(&b, `__device__ __forceinline__ long long %s_scale_index(int slot, int layer, int token, int head) {
    return %s;
}
`, name, scale)
	return b.String(), nil
}
