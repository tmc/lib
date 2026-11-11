package kernelbudget

// The examples module. Nothing here has a unit yet: every file is a gap
// until it is inventoried, and treated as shipped until shown otherwise.

const examplesGap = "not inventoried yet; treated as shipped"

var examplesSites = map[string]site{
	"examples/internal/faultbench/cmd/gpustream/main.go": {n: 1, gap: examplesGap},
	"examples/internal/ropecheck/ropecheck.go":           {n: 1, gap: examplesGap},
	"examples/llama-infer/cudagraph_cuda.go":             {n: 3, gap: examplesGap},
	"examples/llama-infer/forward.cu":                    {n: 10, gap: examplesGap},
	"examples/llama-infer/fp8_kv.go":                     {n: 2, gap: examplesGap},
	"examples/llama-infer/megakernel_decode_source.go":   {n: 1, gap: examplesGap},
	"examples/llama-infer/serve.cu":                      {n: 13, gap: examplesGap},
	"examples/llama-infer/serve_fault.go":                {n: 1, gap: examplesGap},
	"examples/llama-infer/serve_flight_delay.go":         {n: 1, gap: examplesGap},
	"examples/llama-infer/serve_iket.go":                 {n: 3, gap: examplesGap},
	"examples/llama-infer/serve_prefix_cache_cuda.go":    {n: 1, gap: examplesGap},
	"examples/mk/arch_ops.cu":                            {n: 4, gap: examplesGap},
	"examples/mk/kernels.cu":                             {n: 23, gap: examplesGap},
	"examples/mk/moe_ops.cu":                             {n: 35, gap: examplesGap},
	"examples/mk/paged_kv.cu":                            {n: 3, gap: examplesGap},
	"examples/mk/pipeline_unix.go":                       {n: 1, gap: examplesGap},
	"examples/mk/sampling.cu":                            {n: 3, gap: examplesGap},
	"examples/mk/search_space.go":                        {n: 6, gap: examplesGap},
	"examples/mk/serve_step.cu":                          {n: 7, gap: examplesGap},
	"examples/mk/ssm_ops.cu":                             {n: 3, gap: examplesGap},
	"examples/mk/verify_kernels.cu":                      {n: 9, gap: examplesGap},
	"examples/nvidia/egraph-fusion/benchmark.go":         {n: 7, gap: examplesGap},
	"examples/nvidia/features/main.go":                   {n: 1, gap: examplesGap},
	"examples/nvidia/jit-vector-add/main.go":             {n: 1, gap: examplesGap},
	"examples/nvidia/laya-infer/forward.cu":              {n: 20, gap: examplesGap},
	"examples/nvidia/qwen-egraph-infer/egraph_opt.go":    {n: 10, gap: examplesGap},
	"examples/nvidia/simple-addition/main.go":            {n: 1, gap: examplesGap},
}
