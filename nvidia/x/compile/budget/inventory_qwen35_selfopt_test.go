package budget

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

func qwen35SelfOptUnits() []unit {
	const program = "qwen35_selfopt.cu"
	const launcher = qwen35Dir + "/selfopt_cuda.go (*selfOptProjection).measure"
	var out []unit
	for _, variant := range []struct {
		name, template string
		lookahead      int
	}{
		{"k-lookahead-2", "selfOptFP8Lookahead", 2},
		{"k-lookahead-4", "selfOptFP8Lookahead", 4},
		{"paired-rows", "selfOptFP8PairedRows", 0},
	} {
		out = append(out, unit{
			name:  "qwen35/self-opt-" + variant.name,
			archs: []string{sm121a},
			source: func() (string, error) {
				dense, err := goConst(qwen35Dir, "KernelSourceCUDA")()
				if err != nil {
					return "", err
				}
				preamble, _, ok := strings.Cut(dense, `extern "C"`)
				if !ok {
					return "", fmt.Errorf("qwen35: missing CUDA preamble boundary")
				}
				body, err := goConst(qwen35Dir, variant.template)()
				if err != nil {
					return "", err
				}
				if variant.lookahead != 0 {
					body = fmt.Sprintf(body, variant.lookahead)
				}
				return preamble + body, nil
			},
			nvrtc: &nvrtcProgram{
				name:    program,
				headers: func() (map[string]string, error) { return nil, nil },
				options: func(arch string) ([]nvrtc.Option, error) {
					opts := []nvrtc.Option{
						nvrtc.WithName(program),
						nvrtc.WithPhysicalArchTarget(arch),
					}
					if inc := nvrtc.ToolkitIncludeDir(); inc != "" {
						opts = append(opts, nvrtc.WithIncludePaths(inc))
					}
					return opts, nil
				},
			},
			kernels: []kernel{{entry: "qwen35_gemv_fp8_block_b1", block: 128, launcher: launcher}},
		})
	}
	return out
}
