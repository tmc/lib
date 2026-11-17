package mega

import (
	"fmt"
	"strings"
)

// RubinPreviewStage summarizes one stage for [EmitCUDALowerRubinPTX94Preview].
type RubinPreviewStage struct {
	Name    string
	Blocks  int
	Threads int
	Shared  int
	IsRow   bool
}

// EmitCUDALowerRubinPTX94Preview emits a PTX 9.4 assembly preview targeting Vera Rubin (sm_107a).
func EmitCUDALowerRubinPTX94Preview(
	archRubin, ptxVer, name string,
	threads, maxCluster int,
	biBW, uniBW, hbm4BW float64,
	stages []RubinPreviewStage,
) string {
	if name == "" {
		name = "rubin_sm107a_crosslayer_mega"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "//\n// Vera Rubin (%s) PTX %s Cross-Layer Megakernel Lowering: %s\n",
		archRubin, ptxVer, name)
	fmt.Fprintf(&b, "// NVL144 Fabric Metadata: 144 GPUs | %.1f TB/s (%.0f GB/s) bidirectional | %.1f TB/s (%.0f GB/s) unidirectional | HBM4 %.1f TB/s\n",
		biBW/1000.0, biBW, uniBW/1000.0, uniBW, hbm4BW)
	fmt.Fprintf(&b, "// Cluster Topology: %d-CTA cooperative cluster | Stages: %d\n//\n",
		maxCluster, len(stages))
	fmt.Fprintf(&b, ".version %s\n.target %s\n.address_size 64\n\n", ptxVer, archRubin)
	fmt.Fprintf(&b, ".visible .entry %s()\n", name)
	fmt.Fprintf(&b, ".reqntid %d, 1, 1\n", threads)
	fmt.Fprintf(&b, ".explicitcluster\n.maxclusterrank %d\n", maxCluster)
	b.WriteString("{\n")
	b.WriteString("    .reg .b32 %f16x2_a, %f16x2_b, %f16x2_d;\n")
	b.WriteString("    .reg .b32 %bf16x2_a, %bf16x2_b, %bf16x2_c, %bf16x2_d;\n")
	b.WriteString("    .reg .b64 %nvl144_mc_ptr;\n\n")

	for i, st := range stages {
		fmt.Fprintf(&b, "    // --- Stage %d: %s (Blocks=%d, Threads=%d, Shared=%dB) ---\n",
			i, st.Name, st.Blocks, max(st.Threads, 256), st.Shared)
		if st.IsRow {
			b.WriteString("    // Vectorized Rubin PTX 9.4 SIMD RMSNorm / SwiGLU row epilogue:\n")
			b.WriteString("    add.rn.f16x2 %f16x2_d, %f16x2_a, %f16x2_b;\n")
			b.WriteString("    fma.rn.bf16x2 %bf16x2_d, %bf16x2_a, %bf16x2_b, %bf16x2_c;\n")
		} else {
			b.WriteString("    // Vectorized Rubin PTX 9.4 SIMD GEMM accumulator + residual epilogue:\n")
			b.WriteString("    fma.rn.bf16x2 %bf16x2_d, %bf16x2_a, %bf16x2_b, %bf16x2_c;\n")
			b.WriteString("    add.rn.f16x2 %f16x2_d, %f16x2_a, %f16x2_b;\n")
		}
		b.WriteString("    // 32-CTA cluster barrier hint & NVL144 (3.6 TB/s bidirectional) multicast sync:\n")
		b.WriteString("    barrier.cluster.arrive.relaxed.aligned;\n")
		b.WriteString("    barrier.cluster.wait.acquire.aligned;\n\n")
	}

	b.WriteString("    ret;\n}\n")
	return b.String()
}
