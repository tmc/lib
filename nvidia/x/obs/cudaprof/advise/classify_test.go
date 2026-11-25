package advise

import (
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestAdvice_ElementwiseExcludesGEMV(t *testing.T) {
	// Verifies that matrix-vector multiplication (GEMV) kernels like ds4_q8_0_matvec_quantized
	// are excluded from elementwise fusion recommendations, even if they have "quant" in name.
	cap := &obsprofcore.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{
				{Type: "kernel_time", Unit: "nanoseconds"},
			},
			Sample: []*profile.Sample{
				{
					Value: []int64{50000},
					Label: map[string][]string{
						"name":    {"ds4_swiglu_quant_q8_0"},
						"subtype": {"kernel"},
						"stream":  {"1"},
					},
				},
				{
					Value: []int64{30000},
					Label: map[string][]string{
						"name":    {"ds4_q8_0_matvec_quantized"},
						"subtype": {"kernel"},
						"stream":  {"1"},
					},
				},
			},
		},
	}

	report, err := Analyze(cap)
	if err != nil {
		t.Fatalf("Analyze failed: %v", err)
	}

	for _, item := range report.Items {
		if item.Category == CategoryMemoryCompute && strings.Contains(item.Finding, "ds4_q8_0_matvec_quantized") && strings.Contains(item.Finding, "elementwise") {
			t.Errorf("unexpected elementwise fusion recommendation between SwiGLU and GEMV: %+v", item)
		}
	}
}

func TestMoeA2ACombineNotQuant(t *testing.T) {
	kernels := []string{
		"flashinfer::moe_a2a::moeA2ACombineKernel<bfloat16, MoeA2ACombineQuantMode::kFp8>",
		"tensorrt_llm::kernels::moe_a2a::moeA2ACombineKernel<half, MoeA2ACombineQuantMode::kNone>",
		"_ZN10flashinfer7moe_a2a19moeA2ACombineKernelI8__nv_fp8L22MoeA2ACombineQuantMode1EEEvPv",
	}
	for _, k := range kernels {
		if got := commKindName(k); got != commKindEPCombine {
			t.Errorf("commKindName(%q) = %q, want %q", k, got, commKindEPCombine)
		}
		if got := cleanKernelName(k); got == "quant" {
			t.Errorf("cleanKernelName(%q) = %q, must not collapse EP combine to quant", k, got)
		}
		if isQuantKernel(k) {
			t.Errorf("isQuantKernel(%q) = true, want false", k)
		}
		if fam, ok := classifyFusibleKernel(k); ok || fam == "quant" {
			t.Errorf("classifyFusibleKernel(%q) = (%q, %v), want (\"\", false)", k, fam, ok)
		}
	}
}
