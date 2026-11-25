package advise

import (
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"strings"
)

func explicitDType(name string) string {
	n := strings.ToLower(name)
	switch {
	case strings.Contains(n, "bfloat16"), strings.Contains(n, "bf16"):
		return "bf16"
	case strings.Contains(n, "c10::half"), strings.Contains(n, "float16"), strings.Contains(n, "fp16"), strings.Contains(n, "half"):
		return "fp16"
	case strings.Contains(n, "float32"), strings.Contains(n, "fp32"):
		return "fp32"
	default:
		return ""
	}
}

// stripTemplateArgs removes balanced C++ template argument lists (<...>) from s
// so enum/type arguments such as <MoeA2ACombineQuantMode::...> do not trigger
// substring classifiers meant for the kernel's base name.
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

func isElementwise(ev timeline.Event) bool {
	if commKindName(ev.Name) != "" {
		return false
	}
	name := strings.ToLower(ev.Name)
	if strings.Contains(name, "gemm") || strings.Contains(name, "matmul") ||
		strings.Contains(name, "matvec") || strings.Contains(name, "gemv") ||
		strings.Contains(name, "attention") || strings.Contains(name, "conv") ||
		strings.Contains(name, "tcgen05") || strings.Contains(name, "fa4_") ||
		strings.Contains(name, "_fa4") || strings.Contains(name, "moe_") ||
		strings.Contains(name, "allreduce") || strings.Contains(name, "reduce") ||
		strings.Contains(name, "reduction") || strings.Contains(name, "norm") ||
		strings.Contains(name, "softmax") || strings.Contains(name, "gather") ||
		strings.Contains(name, "scatter") || strings.Contains(name, "scan") {
		return false
	}
	base := stripTemplateArgs(name)
	keywords := []string{
		"swiglu", "silu", "gelu", "relu", "sigmoid", "tanh", "activation",
		"quant", "quantize", "dequant", "pointwise", "elementwise",
		"add", "mul", "scale", "bias", "dropout", "cast", "convert",
	}
	for _, kw := range keywords {
		if strings.Contains(base, kw) {
			return true
		}
	}
	return false
}

func isNormKernel(name string) bool {
	n := strings.ToLower(name)
	if strings.Contains(n, "gemm") || strings.Contains(n, "gemv") || strings.Contains(n, "matvec") || strings.Contains(n, "matmul") {
		return false
	}
	return strings.Contains(n, "rms") || strings.Contains(n, "layernorm") || strings.Contains(n, "norm")
}

func isQuantKernel(name string) bool {
	if commKindName(name) != "" {
		return false
	}
	n := strings.ToLower(name)
	if strings.Contains(n, "gemm") || strings.Contains(n, "gemv") || strings.Contains(n, "matvec") || strings.Contains(n, "matmul") {
		return false
	}
	base := stripTemplateArgs(n)
	return strings.Contains(base, "quant") || strings.Contains(base, "quantize")
}

func isGEMVKernel(name string) bool {
	n := strings.ToLower(name)
	return strings.Contains(n, "matvec") || strings.Contains(n, "gemv")
}

func matchingShapesOrBuffers(ev1, ev2 timeline.Event) bool {
	if ev1.Shape != "" && ev2.Shape != "" {
		return ev1.Shape == ev2.Shape
	}
	if ev1.Buffer != "" && ev2.Buffer != "" {
		return ev1.Buffer == ev2.Buffer
	}
	if ev1.Grid != [3]int{} && ev1.Grid == ev2.Grid && ev1.Block != [3]int{} && ev1.Block == ev2.Block {
		return true
	}
	return false
}

func cleanKernelName(name string) string {
	name = strings.TrimSuffix(name, ".SASS")
	name = strings.TrimSuffix(name, ".PTX")
	name = strings.TrimSuffix(name, ".TILEIR")
	if commKindName(name) != "" {
		return name
	}
	nameLower := stripTemplateArgs(strings.ToLower(name))
	switch {
	case strings.Contains(nameLower, "swiglu"):
		return "SwiGLU"
	case strings.Contains(nameLower, "quant"):
		return "quant"
	case strings.Contains(nameLower, "gelu"):
		return "GELU"
	case strings.Contains(nameLower, "silu"):
		return "SiLU"
	case strings.Contains(nameLower, "relu"):
		return "ReLU"
	case strings.Contains(nameLower, "rmsnorm") || strings.Contains(nameLower, "rms"):
		return "RMSNorm"
	case strings.Contains(nameLower, "layernorm"):
		return "LayerNorm"
	default:
		return name
	}
}
