package budget

import (
	"fmt"
	"go/ast"
	"maps"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/host/taskgraph"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	cudafuse "github.com/tmc/lib/nvidia/x/ir/lower"
	cudaattn "github.com/tmc/lib/nvidia/x/nn/attn"
	cudamoe "github.com/tmc/lib/nvidia/x/nn/moe"
	cudaquant "github.com/tmc/lib/nvidia/x/nn/quant"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
	cudareduce "github.com/tmc/lib/nvidia/x/nn/train"
	diag_streamread "github.com/tmc/lib/nvidia/x/obs/diag/streamread"
	obs_iket "github.com/tmc/lib/nvidia/x/obs/iket"
	tile_layout "github.com/tmc/lib/nvidia/x/tile/layout"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// cudaUnits are the units of the nvidia/x/cuda* packages.
func cudaUnits() []unit {
	us := slices.Concat(cudaUnitsA(), cudaUnitsB(), cudaUnitsC(), cudaUnitsD(), cudaUnitsE(), cudaUnitsF())
	for i := range us {
		if e, ok := cudaStackFrames[us[i].name]; ok {
			us[i].exceptions = exceptionsOn(cmpOr(e.archs, us[i].archs), exception{frame: e.frame, why: e.why}, e.funcs...)
		}
	}
	return us
}

func cmpOr(a, b []string) []string {
	if a != nil {
		return a
	}
	return b
}

// cudaStackFrames are the functions of the cuda units that ptxas gives a
// stack frame, none spilling, by unit, on all its archs unless listed,
// with the frame in bytes.
// They are recorded, not fixed, in this inventory.
var cudaStackFrames = map[string]struct {
	archs []string
	funcs []string
	frame int // bytes; none of them spills
	why   string
}{
	"cudaattn/indexed":                       {funcs: []string{"indexed_attention"}, frame: 512, why: "512 B stack frame, no spills; known, not fixed in this lane"},
	"cudablock/topk":                         {funcs: []string{"topk_fp32"}, frame: 128, why: "128 B stack frame for the local selected[32], no spills; known, not fixed in this lane"},
	"cudablock/topkbf16":                     {funcs: []string{"topk_bf16"}, frame: 128, why: "128 B stack frame for the local selected[32], no spills; known, not fixed in this lane"},
	"cudafuse/mhc-fused":                     {funcs: []string{"mhc_fused_fp32"}, frame: 64, why: "64 B stack frame, no spills; known, not fixed in this lane"},
	"cudalayer/fused-mlp64":                  {funcs: []string{"mlp64_kernel"}, frame: 256, why: "256 B stack frame, no spills; known, not fixed in this lane"},
	"cudalayer/iket-decoder":                 {funcs: []string{"InstrumentedDecoderLayer"}, frame: 32, why: "32 B stack frame, no spills; known, not fixed in this lane"},
	"cudalayer/llama1b-bf16":                 {funcs: []string{"Llama1BDecodeMegakernel"}, frame: 64, why: "64 B stack frame, no spills; known, not fixed in this lane"},
	"cudalayer/llama1b-fp8":                  {funcs: []string{"llama1b_decode_megakernel_fp8"}, frame: 64, why: "64 B stack frame, no spills; known, not fixed in this lane"},
	"cudamega/llama-decode":                  {funcs: []string{"cudamega_llama_decode"}, frame: 32, why: "32 B stack frame, no spills; known, not fixed in this lane"},
	"cudamoe/proj-argmax-epilogue-bf16":      {archs: []string{sm100a, sm121a}, funcs: []string{"cudamoe_proj_argmax_epilogue_bf16"}, frame: 32, why: "32 B stack frame on sm_100a and sm_121a only, no spills; known, not fixed in this lane"},
	"cudamoe/proj-spec-verify-epilogue-bf16": {archs: []string{sm100a, sm121a}, funcs: []string{"cudamoe_proj_spec_verify_epilogue_bf16"}, frame: 32, why: "32 B stack frame on sm_100a and sm_121a only, no spills; known, not fixed in this lane"},
	"cudamoe/proj-topk-epilogue-bf16":        {funcs: []string{"cudamoe_proj_topk_epilogue_bf16"}, frame: 544, why: "544 B stack frame, no spills; known, not fixed in this lane"},
	"cudamoe/shared-input-multiproj-bf16":    {funcs: []string{"cudamoe_shared_input_multiproj_bf16"}, frame: 32, why: "32 B stack frame, no spills; known, not fixed in this lane"},
	"cudamoe/small-m-matmul-bf16":            {funcs: []string{"cudamoe_small_m_matmul_bf16"}, frame: 32, why: "32 B stack frame, no spills; known, not fixed in this lane"},
}

// archFindings returns findings for fn on each of archs.
func archFindings(archs []string, fn, why string) map[string]string {
	m := make(map[string]string)
	for _, a := range archs {
		m[a+" "+fn] = why
	}
	return m
}

// cudaSites are the kernel sites of the nvidia/x/cuda* packages.
var cudaSites = func() map[string]site {
	m := make(map[string]site)
	for _, s := range []map[string]site{cudaSitesA, cudaSitesB, cudaSitesC, cudaSitesD, cudaSitesE, cudaSitesF, cudaprobeSites} {
		maps.Copy(m, s)
	}
	return m
}()

func cudaUnitsA() []unit {
	// The dense and paged decode kernels size their scores by the context
	// window, so the request varies at run time. Both shipping engines
	// default the window to 2048 (examples/nvidia/llama-infer/model.go:226,
	// examples/llama-infer/engine_other.go:614); budget that.
	const window = 2048
	// examples/nvidia/llama-infer/decode_graph.go newDecodeGraphWith:
	// DecodeSharedMemoryBytes(cfg.MaxSeqLen, attnThreads), attnThreads = 128
	// (gpu_model.go:360). examples/llama-infer launches the same kernel with
	// Block(1) and window*4 bytes (gpu_model_cuda.go:469), which the kernel
	// allows; 128 is the largest block.
	decodeSmem, _ := cudaattn.DecodeSharedMemoryBytes(window, 128)
	// examples/llama-infer/paged_kv_cuda.go Decode:
	// PagedSharedMemoryBytes(r.maxSeqLen, pagedThreads), pagedThreads = 32.
	pagedSmem, _ := cudaattn.PagedSharedMemoryBytes(window, 32)
	return []unit{
		{
			// cudaattn.Compile: WithPhysicalArch, no other options.
			// Callers: examples/nvidia/llama-infer/main.go:394,
			// examples/llama-infer/engine_other.go:783,
			// examples/llama-infer/cudagraph_cuda.go:151,
			// examples/nvidia/cuda-attention-compile/main.go:29.
			name:   "cudaattn/decode",
			archs:  allArchs,
			source: text(cudaattn.CausalFlashAttentionTemplate),
			kernels: []kernel{
				{entry: "CausalFlashAttentionDecode", block: 128, smem: llamaInferPackage.request("gpu_model.go", "emitForwardStep", "attnFn", "attnShared", decodeSmem), declared: decodeSmem, launcher: "examples/nvidia/llama-infer/gpu_model.go emitForwardStep"},
				// (*decodeGraph).captureBody runs one thread with
				// window*4 bytes, the scores of every position; with one
				// thread the kernel touches nothing past them.
				{entry: "CausalFlashAttentionDecodeDevicePos", block: 1, smem: exLlamaPackage.request("cudagraph_cuda.go", "decodeGraph.captureBody", "g.attnFn.fn", "attnShared", window*4), declared: window * 4, launcher: exLlamaLaunch("cudagraph_cuda.go", "(*decodeGraph).captureBody")},
			},
		},
		{
			// cudaattn.CompilePaged: WithPhysicalArch, no other options.
			// Caller: examples/llama-infer/paged_kv_cuda.go newPagedKVRuntime.
			name:   "cudaattn/paged",
			archs:  allArchs,
			source: text(cudaattn.BatchedPagedAttentionTemplate),
			kernels: []kernel{
				{entry: "BatchedPagedAttentionDecode", block: 32, smem: exLlamaPackage.request("paged_kv_cuda.go", "pagedKVRuntime.Decode", "r.decode.fn", "sharedMem", pagedSmem), declared: pagedSmem, launcher: "examples/llama-infer/paged_kv_cuda.go (*pagedKVRuntime).Decode"},
				{entry: "PagedRoPEStoreKV", block: 32, launcher: "examples/llama-infer/paged_kv_cuda.go (*pagedKVRuntime).StoreKV"},
				// Compiled into the module but launched by no code in the
				// tree (only attn_test.go names them, as source text).
				{entry: "BatchedPagedAttentionCausal", launcher: "none: compiled by cudaattn.CompilePaged, never launched"},
				{entry: "PackedPagedRoPEStoreKV", launcher: "none: compiled by cudaattn.CompilePaged, never launched"},
			},
		},
		{
			// cudaattn.CompileIndexedArtifact (indexed_runtime.go
			// indexedCompileSource): WithPhysicalArchTarget, --std=c++17,
			// --fmad=false, --ftz=false.
			name:   "cudaattn/indexed",
			archs:  allArchs,
			flags:  []string{"-std=c++17", "--fmad=false", "--ftz=false"},
			source: text(cudaattn.IndexedSource),
			kernels: []kernel{
				// indexed_runtime.go:394: block {1,1,1}, 0 dynamic smem.
				{entry: "indexed_attention", block: 1, launcher: "nvidia/x/nn/attn/indexed_runtime.go (*IndexedAttention).launch"},
			},
		},
		{
			// cudaattn.CompileKDA (kda.go kdaCompileArtifact):
			// WithPhysicalArchTarget, --std=c++17, --fmad=false, --ftz=false.
			name:   "cudaattn/kda",
			archs:  allArchs,
			flags:  []string{"-std=c++17", "--fmad=false", "--ftz=false"},
			source: text(cudaattn.KDASource),
			kernels: []kernel{
				// kda.go:488: grid and block {1,1,1}, 0 dynamic smem.
				{entry: "kda_fp32", block: 1, launcher: "nvidia/x/nn/attn/kda.go (*KDA).Execute"},
			},
		},
		{
			// cudablock.CompileTopK (topk_runtime.go topkCompileNamedArtifact):
			// WithPhysicalArchTarget, --std=c++17, --generate-line-info.
			name:   "cudablock/topk",
			archs:  allArchs,
			flags:  []string{"-std=c++17", "-lineinfo"},
			source: text(tile_layout.TopKSource),
			kernels: []kernel{
				// topk_runtime.go:194,267: block {1,1,1}, 0 dynamic smem.
				{entry: "topk_fp32", block: 1, launcher: "nvidia/x/tile/layout/topk_runtime.go (*TopK).launchInput"},
			},
		},
		{
			// cudablock.CompileTopKBF16: same compile options as topk.
			name:   "cudablock/topkbf16",
			archs:  allArchs,
			flags:  []string{"-std=c++17", "-lineinfo"},
			source: text(tile_layout.TopKBF16Source),
			kernels: []kernel{
				// (*TopKBF16).Execute -> (*TopK).execute -> launchInput, block 1.
				{entry: "topk_bf16", block: 1, launcher: "nvidia/x/tile/layout/topk_runtime.go (*TopK).launchInput"},
			},
		},
	}
}

var cudaSitesA = map[string]site{
	"nvidia/x/nn/attn/attn.go":           {n: 6, units: []string{"cudaattn/decode", "cudaattn/paged"}},
	"nvidia/x/nn/attn/indexed_source.go": {n: 1, units: []string{"cudaattn/indexed"}},
	"nvidia/x/nn/attn/kda_source.go":     {n: 1, units: []string{"cudaattn/kda"}},
	"nvidia/x/nn/attn/mla.go": {n: 1, skip: "not built by any non-test code path: MLACUDATemplate and GenerateMLACUDAShader are " +
		"referenced only by cudaattn/splitk_test.go (grep of all .go files, repo-wide)"},
	"nvidia/x/nn/attn/mla_paged_fp8.go": {n: 1, skip: "not built by any non-test code path: FusedNormRoPEHadamardCastStoreKVSource is " +
		"called only by cudaattn/mla_paged_fp8_test.go (grep of all .go files, repo-wide)"},
	"nvidia/x/nn/attn/relative_gated_decode.cu": {n: 2, skip: "not built by any non-test code path: " +
		"RelativeGatedDecode.CUDA supplies source for callers; only the compile test builds it in this repository"},
	"nvidia/x/nn/attn/splitk.go": {n: 2, skip: "not built by any non-test code path: SplitKCUDATemplate and GenerateSplitKCUDAShader are " +
		"referenced only by cudaattn/splitk_test.go (grep of all .go files, repo-wide)"},
	"nvidia/x/nn/attn/tree_attn.go": {n: 1, skip: "not built by any non-test code path: TreeAttentionCUDA and GenerateTreeAttentionCUDAShader " +
		"are referenced only by _test.go files in cudaattn, cudaspec and cudaplan (grep of all .go files, repo-wide)"},
	"nvidia/x/nn/batch/zos.go": {n: 1, skip: "not built by any non-test code path: ZOSRemapKernelSource is called only by " +
		"cudabatch/zos_test.go, which checks the text (grep of all .go files, repo-wide)"},
	"nvidia/x/tile/layout/topk_bf16_source.go": {n: 1, units: []string{"cudablock/topkbf16"}},
	"nvidia/x/tile/layout/topk_source.go":      {n: 1, units: []string{"cudablock/topk"}},
	"nvidia/x/tile/layout/topk_timing_source.go": {n: 1, skip: "test-only: fixture: topkParallelSource is an unqualified timing candidate " +
		"compiled only by topk_timing_native_test.go, topk_timing_source_test.go and topk_bf16_native_test.go"},
	"nvidia/x/nn/kv/fused_index_store.go": {n: 1, skip: "not built by any non-test code path: CompileFusedIndexKVStore is called " +
		"only by cudakvrot/fused_index_store_test.go (grep of all .go files, repo-wide)"},
	"nvidia/x/nn/spec/confidence_head.go": {n: 1, skip: "not built by any non-test code path: GenerateConfidenceCudaSource is called " +
		"only by cudamtp/confidence_head_test.go (grep of all .go files, repo-wide)"},
	"nvidia/x/nn/spec/mtp.go": {n: 1, skip: "not built by any non-test code path: GenerateMTPCudaSource is called only by " +
		"cudamtp/native_test.go, cudamtp/mtp_test.go and cudaspec/native_cycle_test.go (grep of all .go files, repo-wide)"},
	"nvidia/x/nn/spec/varlen_kernel.go": {n: 1, skip: "not built by any non-test code path: VarlenSeqlensKernelSource is called " +
		"only by cudaspec/varlen_kernel_test.go (grep of all .go files, repo-wide)"},
}

// cudafuse emitters. No code outside cudafuse and its tests calls the MHC or
// attention-residual builders (grep for MHCSource, MHCFusedSource,
// MHCBF16Source, ExecuteMHC*, CompileMHC*, AttentionResidualSource,
// CompileAttentionResidual outside nvidia/x/cudafuse finds nothing), so the
// library's own entry points are the shipping callers and their configs
// come from the caller. Each is bounded at the largest config validate admits
// where it bounds one (mhc Repeat<=16; attention residual C<=8, R<=4, D<=129)
// and at the package examples' width otherwise (Width 33, mhc_example_test.go).

// cudaMHCConfigB is the MHC config the units build. Width and Repeat are
// source-specialized; Batch is not.
var cudaMHCConfigB = cudafuse.MHCConfig{Batch: 1, Width: 33, Repeat: 16, Epsilon: 1e-6}

// cudaMHCB returns source i of MHCSource, or of MHCBF16Source when bf16.
func cudaMHCB(i int, bf16 bool) func() (string, error) {
	return func() (string, error) {
		f := cudafuse.MHCSource
		if bf16 {
			f = cudafuse.MHCBF16Source
		}
		s, err := f(cudaMHCConfigB)
		if err != nil {
			return "", fmt.Errorf("mhc source: %w", err)
		}
		return s[i].Source, nil
	}
}

// cudaWiringB lowers one source-wiring kernel as
// examples/nvidia/source-wiring/main.go attribute does and returns the
// text cudalineinfo.Compile hands NVRTC (cudalineinfo/compile.go:57),
// less its #line directives. The graphs repeat examples/source-wiring/kernels.go,
// which is package main and cannot be imported.
func cudaWiringB(name string) func() (string, error) {
	return func() (string, error) {
		g := cudair.NewGraph()
		shape := []int{4096}
		in := func(n string) cudair.Tensor { return cudair.NewInput(g, n, shape, cudair.Float32) }
		switch name {
		case "fused_gate":
			x, w := in("x"), in("w")
			x.Silu().Mul(w)
		case "fused_residual":
			h, skip := in("h"), in("skip")
			h.Add(skip).Relu()
		case "fused_rescale":
			v, d := in("v"), in("d")
			v.Div(d.Sqrt()).Neg()
		case "fused_layered":
			x, w := in("x"), in("w")
			x.Silu().Div(w.Sqrt())
		default:
			return "", fmt.Errorf("unknown source-wiring kernel %s", name)
		}
		fk, err := cudafuse.FuseWithSourceMap(g, name)
		if err != nil {
			return "", fmt.Errorf("fuse %s: %w", name, err)
		}
		// The #line directives name the caller's file by absolute path,
		// which differs between hosts and the census container; they
		// change only line info, so the unit drops them.
		var b strings.Builder
		for line := range strings.Lines(fk.SourceWithLineDirectives()) {
			if !strings.HasPrefix(line, "#line ") {
				b.WriteString(line)
			}
		}
		return b.String(), nil
	}
}

func cudaUnitsB() []unit {
	// The MHC kernels compile through nativeExecutionOps
	// (nvidia/x/nn/attn/execution.go:682): nvrtcx.WithArch(device) and
	// --fmad=false. CompileMHC (mhc_artifact.go:31) passes the same flags;
	// CompileMHCCached (mhc_cache.go:112) adds -std=c++17, --ftz=false,
	// --prec-div=true and --prec-sqrt=true, which are the defaults.
	// Launch: 256 threads, no dynamic shared memory (execution.go:706).
	const mhcLauncher = "nvidia/x/nn/attn/execution.go nativeExecutionOps"
	mhcFlags := []string{"--fmad=false"}

	// source-wiring compiles with nvrtcx.WithLineInfo and
	// WithPhysicalArchTarget(-arch, default sm_121) (cudalineinfo/compile.go:61);
	// fastMath adds nvrtcx.WithFastMath for fused_gate (fastmath.go:29).
	// Only fused_gate is launched: 256 threads, no dynamic shared memory
	// (fastmath.go:155, through runOnce from profile and compare). The
	// others are compiled and disassembled only; 256 is the block the
	// package's own executor uses for these kernels (execution.go:706).
	const wiringLauncher = "examples/nvidia/source-wiring/fastmath.go loadedKernel.launch"
	wiring := func(name string, flags ...string) unit {
		suffix := ""
		if len(flags) > 1 {
			suffix = "-fastmath"
		}
		return unit{
			name:    "cudafuse/wiring-" + name[len("fused_"):] + suffix,
			archs:   allArchs,
			flags:   flags,
			source:  cudaWiringB(name),
			kernels: []kernel{{entry: name, block: 256, launcher: wiringLauncher}},
		}
	}

	return []unit{
		{
			// AttentionResidualSource returns the same text for every entry
			// and both paths: all five kernels, each compiled once per entry
			// by compileAttentionResidualSources (attention_residual_source.go:121)
			// with WithArch(major, minor) and these four flags. Launched with
			// 32 threads, grid Rows, no dynamic shared memory
			// (attention_residual.go:439); the kernels use static shared only.
			name:  "cudafuse/attnres",
			archs: allArchs,
			flags: []string{"--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"},
			source: func() (string, error) {
				s, err := cudafuse.AttentionResidualSource(cudafuse.AttentionResidualConfig{Candidates: 8, Rows: 4, Width: 129, Epsilon: 1e-5}, cudafuse.AttentionResidualFused)
				if err != nil {
					return "", fmt.Errorf("attention residual source: %w", err)
				}
				return s[0].Source, nil
			},
			kernels: []kernel{
				{entry: "ar_validate", block: 32, launcher: "nvidia/x/nn/attn/attention_residual.go AttentionResidual.execute"},
				{entry: "ar_score", block: 32, launcher: "nvidia/x/nn/attn/attention_residual.go AttentionResidual.execute"},
				{entry: "ar_softmax", block: 32, launcher: "nvidia/x/nn/attn/attention_residual.go AttentionResidual.execute"},
				{entry: "ar_contract", block: 32, launcher: "nvidia/x/nn/attn/attention_residual.go AttentionResidual.execute"},
				{entry: "ar_fused", block: 32, launcher: "nvidia/x/nn/attn/attention_residual.go AttentionResidual.execute"},
			},
		},
		{
			// ExecuteMHC and ExecuteMHCBF16 (mhc.go:170 mhcExecute).
			name:    "cudafuse/mhc-sinkhorn",
			archs:   allArchs,
			flags:   mhcFlags,
			source:  cudaMHCB(0, false),
			kernels: []kernel{{entry: "mhc_sinkhorn_fp32", block: 256, launcher: mhcLauncher}},
		},
		{
			// ExecuteMHC (mhc.go:170 mhcExecute).
			name:    "cudafuse/mhc-post",
			archs:   allArchs,
			flags:   mhcFlags,
			source:  cudaMHCB(1, false),
			kernels: []kernel{{entry: "mhc_post_fp32", block: 256, launcher: mhcLauncher}},
		},
		{
			// ExecuteMHCBF16 (mhc_bf16.go:131, compiled by mhcBF16Ops).
			name:    "cudafuse/mhc-post-bf16",
			archs:   allArchs,
			flags:   mhcFlags,
			source:  cudaMHCB(1, true),
			kernels: []kernel{{entry: "mhc_post_bf16", block: 256, launcher: mhcLauncher}},
		},
		{
			// ExecuteMHCFused (mhc_fused.go:113 mhcFusedExecute).
			name:  "cudafuse/mhc-fused",
			archs: allArchs,
			flags: mhcFlags,
			source: func() (string, error) {
				s, err := cudafuse.MHCFusedSource(cudaMHCConfigB)
				if err != nil {
					return "", fmt.Errorf("mhc fused source: %w", err)
				}
				return s.Source, nil
			},
			kernels: []kernel{{entry: "mhc_fused_fp32", block: 256, launcher: mhcLauncher}},
		},
		wiring("fused_gate", "-lineinfo"),
		wiring("fused_gate", "-lineinfo", "--use_fast_math"),
		wiring("fused_residual", "-lineinfo"),
		wiring("fused_rescale", "-lineinfo"),
		wiring("fused_layered", "-lineinfo"),
	}
}

var cudaSitesB = map[string]site{
	"nvidia/x/nn/attn/attention_residual_source.go": {n: 5, units: []string{"cudafuse/attnres"}},
	"nvidia/x/nn/attn/mhc_source.go":                {n: 2, units: []string{"cudafuse/mhc-sinkhorn", "cudafuse/mhc-post"}},
	"nvidia/x/nn/attn/mhc_bf16.go":                  {n: 1, units: []string{"cudafuse/mhc-post-bf16"}},
	// One __global__ is the strings.Cut anchor (mhc_fused.go:23), not a kernel.
	"nvidia/x/nn/attn/mhc_fused.go": {n: 2, units: []string{"cudafuse/mhc-fused"}},
	// FuseWithSourceMap: the only shipping callers that compile its output
	// with fixed graphs are examples/source-wiring (main.go attribute) and its
	// fast-math rebuild. egraph (lazy_fusion.go ExtractFusionRegions) and
	// cudatensor (Tensor.Compile, used by examples/nvidia/cuda-tensor-dsl)
	// only return the text; MaterializedPlan.Execute compiles whatever lazy
	// graph its caller builds.
	"nvidia/x/compile/nvrtc/fuse_source.go": {n: 1, units: []string{
		"cudafuse/wiring-gate", "cudafuse/wiring-gate-fastmath", "cudafuse/wiring-residual",
		"cudafuse/wiring-rescale", "cudafuse/wiring-layered",
	}},
	"nvidia/x/compile/nvrtc/indexed_lazy_source.go": {n: 1, skip: "user-supplied: FuseLazy/compileIndexedLazyRegion emit whatever lazy graph the caller builds; " +
		"the only run-time compile is MaterializedPlan.Execute/ExecuteEager (execution.go:682) on caller graphs, and the one non-test caller of FuseLazy, " +
		"egraph indexed_fusion.go via ExtractFusionRegions, returns text without compiling it (grep FuseLazy, CompileDeferredGraph, Execute outside _test.go)"},
	"nvidia/x/compile/nvrtc/boundary_source.go": {n: 2, units: []string{"cudafuse/exec-sum", "cudafuse/exec-sum-empty", "cudafuse/exec-scan"}},
	"nvidia/x/compile/nvrtc/filter_source.go":   {n: 2, units: []string{"cudafuse/exec-filter-count", "cudafuse/exec-filter-scatter"}},
	"nvidia/x/nn/attn/mhc_pre_post.go": {n: 2, skip: "not built by any non-test code path: MHCPrePostFusedSource only returns text; " +
		"its sole caller is mhc_pre_post_test.go, which checks the text without compiling it (grep MHCPrePostFusedSource across the repo)"},
}

// cudamega emits every kernel from Go: the embedded cudasrc/*.cu files are
// fragments (fmt format strings) of one translation unit, never compiled
// alone, so each unit calls the exported builder that assembles them. No
// cudamega kernel declares extern __shared__ (only static __shared__), and
// every launcher passes 0 dynamic bytes, so smem and declared are 0 throughout.

// cudamegaFlagsC are the options of compilePartitionedKernel
// (nvidia/x/cudamega/partition.go) and of the moe artifact identity
// (moe_weight.go checkedMoEArtifact: --std=c++17 --fmad=false --ftz=false).
var cudamegaFlagsC = []string{"-std=c++17", "--fmad=false", "--ftz=false"}

// cudamegaProgramC returns the source of cudamega.NewProgram(tasks, ops,
// grid, target).Source().
func cudamegaProgramC(tasks []taskgraph.Task, ops map[string]mega.Operation, grid mega.Grid, target mega.Target) func() (string, error) {
	return func() (string, error) {
		g, err := taskgraph.New(tasks)
		if err != nil {
			return "", err
		}
		return mega.ProgramSource(g, ops, grid, target)
	}
}

// cudamegaPairBodyC is the two-input body of TestMultiInputSource
// (nvidia/x/cudamega/multi_input_test.go pairBody).
type cudamegaPairBodyC struct{}

func (cudamegaPairBodyC) Inputs() int { return 2 }
func (cudamegaPairBodyC) Source(inputs []string, output string) (string, error) {
	return output + " = " + inputs[0] + "*7u + " + inputs[1] + ";", nil
}
func (cudamegaPairBodyC) Evaluate(inputs []uint32) uint32 { return inputs[0]*7 + inputs[1] }

// cudamegaChainC is the program of schedule_test.go chainProgram.
func cudamegaChainC(ctas uint32, policy mega.Policy) (*mega.Program, error) {
	g, err := taskgraph.New([]taskgraph.Task{
		{ID: "a", Rank: 0, Scope: taskgraph.ScopeDevice},
		{ID: "d", Rank: 0, Scope: taskgraph.ScopeDevice},
		{ID: "b", Rank: 1, Deps: []string{"a"}, Scope: taskgraph.ScopeDevice},
		{ID: "c", Rank: 2, Deps: []string{"b", "a"}, Inputs: []string{"b"}, Scope: taskgraph.ScopeSystem},
	})
	if err != nil {
		return nil, err
	}
	return mega.NewProgram(g, map[string]mega.Operation{
		"a": {Kind: mega.Add, Scalar: 1},
		"b": {Kind: mega.Multiply, Scalar: 3},
		"c": {Kind: mega.Add, Scalar: 5},
		"d": {Kind: mega.Add, Scalar: 7},
	}, mega.Grid{CTAs: ctas, ThreadsPerCTA: 32, MaxElements: 1 << 12, Policy: policy}, mega.SM80)
}

// cudamegaMoEC is the shape the native packet and the counted compile test
// build (moe_weight_native_test.go moePacketConfig, moe_counted_test.go:19).
var cudamegaMoEC = mega.MoEWeightConfig{Layers: 3, Experts: 2, Intermediate: 16, Hidden: 17}

// cudamegaPartitionC returns the source of DefaultPartitionedProgram(split,
// train, serve, sim) rendered by emit.
func cudamegaPartitionC(split mega.RoleSplit, train, serve, sim uint32, emit func(*mega.PartitionedProgram) (string, string, error)) func() (string, error) {
	return func() (string, error) {
		p, err := mega.DefaultPartitionedProgram(split, train, serve, sim)
		if err != nil {
			return "", err
		}
		src, _, err := emit(p)
		return src, err
	}
}

// cudamegaTestSplitC is the split partition_native_test.go and
// partition_gin_test.go launch the traced and GIN kernels with.
var cudamegaTestSplitC = mega.RoleSplit{TrainSMs: 36, ServeSMs: 8, SimSMs: 4, BlocksPerSM: 1, ThreadsPerCTA: 128}

func cudaUnitsC() []unit {
	// The persistent dag_worker as cudaagreement's MegaExecutor builds it: a
	// chain of device-scope tasks in plan order (cudaagreement/mega.go
	// MegaExecutor.program). Operations and Grid come from the executor's
	// caller; the only callers are its tests (mega_fixture_test.go megaChain
	// add3/mul5/add7, megaGrid {8, 128, 4096}, target sm_121a). Compile is
	// caller-supplied too; the tests use plain nvcc, so flags are nil.
	chain := []taskgraph.Task{
		{ID: "add3", Rank: 0, Scope: taskgraph.ScopeDevice},
		{ID: "mul5", Rank: 1, Deps: []string{"add3"}, Scope: taskgraph.ScopeDevice},
		{ID: "add7", Rank: 2, Deps: []string{"mul5"}, Scope: taskgraph.ScopeDevice},
	}
	chainOps := map[string]mega.Operation{
		"add3": {Kind: mega.Add, Scalar: 3},
		"mul5": {Kind: mega.Multiply, Scalar: 5},
		"add7": {Kind: mega.Add, Scalar: 7},
	}
	// The CTA-scope fixture (golden_test.go ctaFixture), the only shape
	// that splices cudasrc/cta_barrier.cu's mbarrier into the worker.
	cta := []taskgraph.Task{
		{ID: "add3", Rank: 0, Bytes: 16, Scope: taskgraph.ScopeCTA},
		{ID: "multiply2", Deps: []string{"add3"}, Rank: 1, Bytes: 16, Scope: taskgraph.ScopeCTA},
	}
	ctaOps := map[string]mega.Operation{
		"add3":      {Kind: mega.Add, Scalar: 3},
		"multiply2": {Kind: mega.Multiply, Scalar: 2},
	}
	// A bound program (declared extents and a two-input Body) takes the
	// multi_input.go path: boundChecks in the worker and boundReference's
	// ordinary_task instead of cudasrc/ordinary_task.cu
	// (multi_input_test.go TestMultiInputSource).
	bound := []taskgraph.Task{
		{ID: "a", Scope: taskgraph.ScopeDevice, Extent: 5},
		{ID: "b", Scope: taskgraph.ScopeDevice, Extent: 3},
		{ID: "c", Rank: 1, Deps: []string{"a", "b"}, Inputs: []string{"b", "a"}, Scope: taskgraph.ScopeDevice, Extent: 3},
	}
	boundOps := map[string]mega.Operation{
		"a": {Kind: mega.Add, Scalar: 1},
		"b": {Kind: mega.Multiply, Scalar: 3},
		"c": {Body: cudamegaPairBodyC{}},
	}
	// ordinary_task is the reference the tests launch with the worker's
	// block (native_test.go: ordinary_task<<<..., threads>>>); no library
	// code launches it.
	const ordinaryLauncher = "nvidia/x/tile/mega/native_test.go (test reference only)"

	return []unit{
		{
			name:   "cudamega/dag-worker",
			archs:  allArchs,
			source: cudamegaProgramC(chain, chainOps, mega.Grid{CTAs: 8, ThreadsPerCTA: 128, MaxElements: 4096}, mega.SM121a),
			kernels: []kernel{
				{entry: "dag_worker", block: 128, launcher: "nvidia/x/ir/plan/agreement_mega.go MegaExecutor.run"},
				{entry: "ordinary_task", block: 128, launcher: ordinaryLauncher},
			},
		},
		{
			name:   "cudamega/dag-worker-cta",
			archs:  allArchs,
			source: cudamegaProgramC(cta, ctaOps, mega.Grid{CTAs: 1, ThreadsPerCTA: 128, MaxElements: 1048576}, mega.SM121a),
			kernels: []kernel{
				// MegaExecutor builds device-scope chains only.
				{entry: "dag_worker", block: 128, launcher: "nvidia/x/tile/mega/native_test.go (test only)"},
				{entry: "ordinary_task", block: 128, launcher: ordinaryLauncher},
			},
		},
		{
			name:   "cudamega/multi-input",
			archs:  allArchs,
			source: cudamegaProgramC(bound, boundOps, mega.Grid{CTAs: 2, ThreadsPerCTA: 32, MaxElements: 5, Policy: mega.CountedPolicy}, mega.SM80),
			kernels: []kernel{
				// MegaExecutor's tasks carry no Extent or Inputs, so no
				// shipping code builds a bound program.
				{entry: "dag_worker", block: 32, launcher: "none: no non-test code builds a bound program"},
				{entry: "ordinary_task", block: 32, launcher: ordinaryLauncher},
			},
		},
		{
			// Program.ScheduleSource: "compiled with NVRTC but never
			// launched"; TestCompileScheduleSource compiles chainProgram(3,
			// WavePolicy) with WithStandard("c++17").
			name:  "cudamega/schedule",
			archs: allArchs,
			flags: []string{"-std=c++17"},
			source: func() (string, error) {
				p, err := cudamegaChainC(3, mega.WavePolicy)
				if err != nil {
					return "", err
				}
				return p.ScheduleSource()
			},
			kernels: []kernel{
				{entry: "schedule_worker", block: 32, launcher: "nvidia/x/tile/mega/schedule_test.go TestCompileScheduleSource (never launched)"},
			},
		},
		{
			// FiniteWorkerSource is the legacy ordinary fallback. Nothing
			// in the tree compiles or launches it (finite_test.go only
			// string-checks it), so no block is fixed.
			name:   "cudamega/finite",
			archs:  allArchs,
			source: text(mega.FiniteWorkerSource()),
			kernels: []kernel{
				{entry: "finite_worker", block: 0, launcher: "none: FiniteWorkerSource has no launcher in the tree"},
			},
		},
		{
			// MoEWeightSource refuses any target but sm_121; the loader
			// launches one 32-thread CTA per task (moe_weight.go:407).
			name:   "cudamega/moe-weight",
			archs:  []string{sm121a},
			flags:  cudamegaFlagsC,
			source: func() (string, error) { return mega.MoEWeightSource(cudamegaMoEC, "sm_121") },
			kernels: []kernel{
				{entry: "moe_weight_worker", block: 32, launcher: "nvidia/x/tile/mega/moe_weight.go MoEWeightConsumer.submitBorrowed"},
			},
		},
		{
			// The counted TU prepends cudamoe's moe_weight_slab ordinary
			// consumer (moe_counted.go MoECountedWeightSource).
			name:   "cudamega/moe-counted",
			archs:  []string{sm121a},
			flags:  cudamegaFlagsC,
			source: func() (string, error) { return mega.MoECountedWeightSource(cudamegaMoEC, "sm_121") },
			kernels: []kernel{
				{entry: "moe_weight_slab", block: 32, launcher: "nvidia/x/nn/moe/weight_storage_source.go MoEWeightConsumer.Execute"},
				{entry: "moe_weight_counted_worker", block: 32, launcher: "nvidia/x/tile/mega/moe_weight.go MoEWeightConsumer.submitBorrowed"},
			},
		},
		{
			// NewMoEMixtureProgram(...).Source() is moeMixtureSource: the
			// slab consumer, moe_mixture_ordinary (MoEOrdinarySource) and
			// moe_mixture_worker. It is "source, not a compiler, launch or
			// device qualification receipt": nothing compiles or launches
			// it, so flags are nil. Config and grid are the only builder's
			// (moe_program_example_test.go ExampleNewMoEMixtureProgram:
			// {3,2,8,17}, 1 CTA of 1 thread, SM80).
			name:  "cudamega/moe-mixture",
			archs: allArchs,
			source: func() (string, error) {
				p, err := mega.NewMoEMixtureProgram(mega.MoEWeightConfig{Layers: 3, Experts: 2, Intermediate: 8, Hidden: 17},
					mega.Grid{CTAs: 1, ThreadsPerCTA: 1, MaxElements: 8, Policy: mega.CountedPolicy}, mega.SM80)
				if err != nil {
					return "", err
				}
				return p.Source()
			},
			kernels: []kernel{
				{entry: "moe_weight_slab", block: 32, launcher: "nvidia/x/nn/moe/weight_storage_source.go MoEWeightConsumer.Execute"},
				{entry: "moe_mixture_ordinary", block: 0, launcher: "none: MoEOrdinarySource has no launcher in the tree"},
				{entry: "moe_mixture_worker", block: 1, launcher: "none: moe_mixture_worker has no launcher in the tree"},
			},
		},
		{
			// LlamaDecodeSource's only runner is TraceLlamaDecodeHostEmu
			// (cudahostemu, 64-thread CTAs in llama_test.go
			// PrepareCooperativeGrid(4, 64, ...)), which writes
			// cudaprofile.cuh and iket.cuh next to the source; they are
			// inlined here. Without CUDAHOSTEMU the device branches compile.
			// Config and options: llama_test.go:130 with EnableIKET.
			name:        "cudamega/llama-decode",
			cooperative: true,
			archs:       allArchs,
			source: func() (string, error) {
				src, err := mega.LlamaDecodeSource(mega.LlamaDecodeConfig{
					NumLayers: 2, BatchM: 4, HiddenDim: 32, IntermediateDim: 64,
					NumQHeads: 4, NumKVHeads: 2, HeadDim: 8, MaxSeqLen: 16, MaxSlots: 1,
					VocabSize: 48, RMSNormEps: 1e-5, RoPETheta: 10000.0,
				}, mega.LlamaDecodeOptions{EnableIKET: true})
				if err != nil {
					return "", err
				}
				src = strings.Replace(src, `#include "cudaprofile.cuh"`, obs_iket.RingHeader, 1)
				return strings.Replace(src, `#include "iket.cuh"`, obs_iket.Header, 1), nil
			},
			kernels: []kernel{
				{entry: "cudamega_llama_decode", block: 64, launcher: "nvidia/x/tile/mega/llama.go TraceLlamaDecodeHostEmu (host emulation only)"},
			},
		},
		{
			// StepLoopSource needs the caller's cudamega_step; this is the
			// body TestStepLoopSourceCompiles appends (steploop_source_test.go),
			// compiled with WithStandard("c++17"). One CTA of 32 threads
			// (cudamegacpu/steps_emu_test.go eg_emu_launch(dim3(1), dim3(32)...)).
			name:  "cudamega/step-loop",
			archs: allArchs,
			flags: []string{"-std=c++17"},
			source: text(mega.StepLoopSource() + `
__device__ unsigned cudamega_step(const unsigned *in, int *tokens) {
    if (threadIdx.x < in[CUDAMEGA_I_OUTPUTS]) tokens[threadIdx.x] = (int)in[CUDAMEGA_I_ROW_BASE] + 1;
    return 0u;
}
`),
			kernels: []kernel{
				{entry: "cudamega_step_loop", block: 32, launcher: "nvidia/x/tile/mega/steps_emu_test.go (host emulation only)"},
			},
		},
		{
			// OpenGreenTile (greentile_linux.go) compiles BackgroundKernelSource
			// with compilePartitionedKernel for the device's target, and
			// GreenTile.Launch runs it with tileThreads (128) threads per CTA
			// and no dynamic shared memory.
			name:   "cudamega/background",
			archs:  allArchs,
			flags:  cudamegaFlagsC,
			source: text(mega.BackgroundKernelSource()),
			kernels: []kernel{
				{entry: mega.BackgroundKernelEntry, block: 128, launcher: "nvidia/x/tile/mega/greentile_linux.go GreenTile.Launch"},
			},
		},
		{
			// OpenGreenTile compiles BackgroundTrafficKernelSource in place
			// of BackgroundKernelSource for a tile with traffic, as above.
			name:   "cudamega/background-traffic",
			archs:  allArchs,
			flags:  cudamegaFlagsC,
			source: text(mega.BackgroundTrafficKernelSource()),
			kernels: []kernel{
				{entry: mega.BackgroundTrafficKernelEntry, block: 128, launcher: "nvidia/x/tile/mega/greentile_linux.go GreenTile.Launch"},
			},
		},
		{
			// examples/mk/partition.go RunPartitionedMegakernel: split
			// 36/8/4 SMs, 1 block/SM, 128 threads, 32 train steps, 24 serve
			// tokens, 16 sim frames (normalizePartitionConfig, every
			// target not starting sm_100), compiled for cfg.TargetArch
			// (default sm_121a) by compilePartitionedKernel.
			name:   "cudamega/partitioned",
			archs:  []string{sm90a, sm121a},
			flags:  cudamegaFlagsC,
			source: cudamegaPartitionC(mega.RoleSplit{TrainSMs: 36, ServeSMs: 8, SimSMs: 4, BlocksPerSM: 1, ThreadsPerCTA: 128}, 32, 24, 16, (*mega.PartitionedProgram).KernelSource),
			kernels: []kernel{
				{entry: "cudamega_partitioned_tri_worker", block: 128, launcher: "nvidia/x/tile/mega/partition.go LaunchPartitionedProgram"},
			},
		},
		{
			// The same, with normalizePartitionConfig's sm_100 split
			// (116/24/8 SMs).
			name:   "cudamega/partitioned-sm100",
			archs:  []string{sm100a},
			flags:  cudamegaFlagsC,
			source: cudamegaPartitionC(mega.RoleSplit{TrainSMs: 116, ServeSMs: 24, SimSMs: 8, BlocksPerSM: 1, ThreadsPerCTA: 128}, 32, 24, 16, (*mega.PartitionedProgram).KernelSource),
			kernels: []kernel{
				{entry: "cudamega_partitioned_tri_worker", block: 128, launcher: "nvidia/x/tile/mega/partition.go LaunchPartitionedProgram"},
			},
		},
		{
			// TracedKernelSource (cudaprofile.Header + iket.Header + the
			// base kernel with its entry rewritten). LaunchPartitionedProgramIKET
			// has no non-test caller; config is partition_native_test.go's
			// (split 36/8/4x128, 8 train, 6 serve, 4 sim).
			name:   "cudamega/partitioned-iket",
			archs:  allArchs,
			flags:  cudamegaFlagsC,
			source: cudamegaPartitionC(cudamegaTestSplitC, 8, 6, 4, (*mega.PartitionedProgram).TracedKernelSource),
			kernels: []kernel{
				{entry: "cudamega_partitioned_tri_worker_iket", block: 128, launcher: "nvidia/x/tile/mega/partition_iket.go LaunchPartitionedProgramIKET"},
			},
		},
		{
			// GINKernelSource under BackendLoopback, which compiles with
			// NVRTC alone (LaunchPartitionedProgramGIN, through
			// compilePartitionedKernel). Spec and config: partition_gin_test.go
			// (signals 4, counters 2, 2 ranks, peer 0, data slot 0, signal
			// slot 1). The BackendNCCLGin text #includes the NCCL device
			// headers and links libnccl_device.ltoir
			// (nccldev.Toolchain.CompileAndLink); it is not a unit.
			name:  "cudamega/partitioned-gin",
			archs: allArchs,
			flags: cudamegaFlagsC,
			source: cudamegaPartitionC(cudamegaTestSplitC, 8, 6, 4, func(p *mega.PartitionedProgram) (string, string, error) {
				return p.GINKernelSource(mega.GINCollectiveSpec{
					Desc:             ncclx.GinDescriptor{SignalCount: 4, CounterCount: 2},
					NRanks:           2,
					PeerRank:         0,
					DataWindowSlot:   0,
					SignalWindowSlot: 1,
					Backend:          mega.BackendLoopback,
				})
			}),
			kernels: []kernel{
				{entry: "cudamega_partitioned_tri_worker_gin", block: 128, launcher: "nvidia/x/tile/mega/partition_gin.go ginLaunch.run"},
			},
		},
	}
}

var cudaSitesC = map[string]site{
	"nvidia/x/tile/mega/background.go":              {n: 2, units: []string{"cudamega/background"}},
	"nvidia/x/tile/mega/background_traffic.go":      {n: 2, units: []string{"cudamega/background-traffic"}},
	"nvidia/x/tile/mega/cudasrc/finite_worker.cu":   {n: 1, units: []string{"cudamega/finite"}},
	"nvidia/x/tile/mega/cudasrc/ordinary_task.cu":   {n: 1, units: []string{"cudamega/dag-worker", "cudamega/dag-worker-cta"}},
	"nvidia/x/tile/mega/cudasrc/schedule_worker.cu": {n: 1, units: []string{"cudamega/schedule"}},
	"nvidia/x/tile/mega/cudasrc/worker_entry.cu":    {n: 1, units: []string{"cudamega/dag-worker", "cudamega/dag-worker-cta", "cudamega/multi-input"}},
	"nvidia/x/tile/mega/llama.go":                   {n: 1, units: []string{"cudamega/llama-decode"}},
	"nvidia/x/tile/mega/moe_counted.go":             {n: 1, units: []string{"cudamega/moe-counted"}},
	"nvidia/x/tile/mega/moe_mixture.go":             {n: 2, units: []string{"cudamega/moe-mixture"}},
	"nvidia/x/tile/mega/moe_weight.go":              {n: 1, units: []string{"cudamega/moe-weight"}},
	"nvidia/x/tile/mega/multi_input.go":             {n: 1, units: []string{"cudamega/multi-input"}},
	"nvidia/x/tile/mega/partition.go":               {n: 1, units: []string{"cudamega/partitioned", "cudamega/partitioned-sm100"}},
	"nvidia/x/tile/mega/partition_gin.go":           {n: 2, units: []string{"cudamega/partitioned-gin"}},
	"nvidia/x/tile/mega/partition_iket.go":          {n: 2, units: []string{"cudamega/partitioned-iket", "cudamega/partitioned-gin"}},
	"nvidia/x/tile/mega/steploop_source.go":         {n: 1, units: []string{"cudamega/step-loop"}},
}

// inlineProfileHeadersD pastes the in-memory headers that cudalayer's
// NVRTC compiles supply with nvrtcx.WithHeader in place of their #include
// lines. iket.cuh includes nothing, so the order of the two is immaterial.
func inlineProfileHeadersD(src string) string {
	src = strings.ReplaceAll(src, `#include "cudaprofile.cuh"`, obs_iket.RingHeader)
	return strings.ReplaceAll(src, `#include "iket.cuh"`, obs_iket.Header)
}

// cudaUnitsD are the kernels of cudalayer and cudamoe.
func cudaUnitsD() []unit {
	// The only callers of LaunchDecoderLayerIKET are examples/mk
	// VerifyDecoderLayerIKET, whose only native caller is
	// nvidia_x_bridge_test.go:242 with dim 32, threads 32, epsilon 1e-5.
	iketCfg := cudaattn.ProjectionNormConfig{Dim: 32, Threads: 32, Epsilon: 1e-5}

	// llama1b: Llama32_1BConfig is the canonical exported configuration;
	// the tree builds it in both weight types (llama1b_native_test.go:27,376).
	// No non-test code calls NewLlamaDecodeMegakernelGPU.
	llama := func(dtype cudaattn.DecodeWeightDType) func() (string, error) {
		return func() (string, error) {
			cfg := cudaattn.Llama32_1BConfig()
			cfg.WeightDType = dtype
			src, _, err := cudaattn.LlamaDecodeMegakernelSource(cfg)
			return inlineProfileHeadersD(src), err
		}
	}
	llamaThreads := cudaattn.Llama32_1BConfig().ThreadsPerCTA
	const llamaLauncher = "nvidia/x/nn/attn/llama1b_megakernel.go LlamaDecodeMegakernelGPU.runStep"
	// mk_spec_verify_greedy_i32 is in the same translation unit; nothing in
	// the tree launches it (llama1b_megakernel_test.go:231 checks its name).
	specVerify := kernel{entry: "mk_spec_verify_greedy_i32", launcher: "none: never launched"}

	gatherBlock := func() int {
		_, block, err := cudamoe.GatherGeometry(1, 1, 16)
		if err != nil {
			panic(err)
		}
		return int(block[0])
	}()
	gather := func(tile int) func() (string, error) {
		return func() (string, error) { return cudamoe.GatherSource(tile) }
	}
	const gatherLauncher = "nvidia/x/ir/rank/gather.go GatherCompiler.Compile"

	epilogue := func(f func() (string, string)) func() (string, error) {
		return func() (string, error) {
			src, _ := f()
			return src, nil
		}
	}

	moeWeight := func(kind cudamoe.MoEWeightConsumerKind) func() (string, error) {
		return func() (string, error) {
			src, _, err := cudamoe.MoEWeightSource(kind)
			return src, err
		}
	}
	// The consumer contract (and the only compile, weight_storage_native_test.go:119)
	// is sm_121 with --std=c++17 --fmad=false --ftz=false.
	moeWeightFlags := []string{"-std=c++17", "--fmad=false", "--ftz=false"}
	const moeWeightLauncher = "nvidia/x/nn/moe/weight_storage_source.go MoEWeightConsumer.Execute"

	const epilogueFile = "nvidia/x/nn/moe/matrix_epilogue_kernel.go "

	return []unit{
		cudalayerDecoderUnit(),
		{
			// launchDecoderLayerWithPayloadExpr prepends the payload define,
			// then the device-IKET define (iket_decoder.go:546-551).
			name:        "cudalayer/iket-decoder",
			cooperative: true,
			archs:       allArchs,
			flags:       []string{"-std=c++17"},
			source: func() (string, error) {
				src, _, err := cudaattn.InstrumentDecoderKernelSource(iketCfg)
				src = "#define CUDALAYER_USE_IKET_DEVICE 1\n" +
					"#define CUDALAYER_IKET_PAYLOAD_EXPR(tok) (((unsigned int)(tok)))\n" + src
				return inlineProfileHeadersD(src), err
			},
			kernels: []kernel{
				{entry: "InstrumentedDecoderLayer", block: iketCfg.Threads, launcher: "nvidia/x/nn/attn/iket_decoder.go launchDecoderLayerWithPayloadExpr"},
			},
		},
		{
			name:        "cudalayer/llama1b-bf16",
			cooperative: true,
			archs:       allArchs,
			flags:       []string{"-std=c++17"},
			source:      llama(cudaattn.WeightDTypeBF16),
			kernels: []kernel{
				{entry: "Llama1BDecodeMegakernel", block: llamaThreads, launcher: llamaLauncher},
				specVerify,
			},
		},
		{
			name:        "cudalayer/llama1b-fp8",
			cooperative: true,
			archs:       allArchs,
			flags:       []string{"-std=c++17"},
			source:      llama(cudaattn.WeightDTypeFP8),
			kernels: []kernel{
				{entry: "llama1b_decode_megakernel_fp8", block: llamaThreads, launcher: llamaLauncher},
				specVerify,
			},
		},
		{
			// No non-test code splices OuterKernelTemplate. The tree's only
			// configuration is the 3-layer width-64 MLP, spliced as in
			// fused_mlp_test.go:23-83 and cudainspect/compiled_resource_fixture_test.go:20.
			name:  "cudalayer/fused-mlp64",
			archs: allArchs,
			source: func() (string, error) {
				m, err := cudaattn.NewFusedMLP(64, 64, 64, 3)
				if err != nil {
					return "", err
				}
				u, err := cudair.EmitTree(m, "fused_mlp64_eval")
				if err != nil {
					return "", err
				}
				return nvrtc.SpliceTemplate(cudaattn.OuterKernelTemplate, map[string]string{
					"FORWARD_DEVICE_FUNCTION": u.Source,
					"LOSS_DEVICE_FUNCTION":    "",
					"KERNEL_NAME":             "mlp64_kernel",
					"FUNC_NAME":               "fused_mlp64_eval",
					"IN_WIDTH":                "64",
					"OUT_WIDTH":               "64",
				})
			},
			kernels: []kernel{
				{entry: "mlp64_kernel", launcher: "none: no launcher in the tree"},
			},
		},

		// cudamoe gather: cudasearch.GatherCompiler compiles the scalar and
		// tile 16/32 alternatives (cudasearch/gather.go:149,151) with
		// WithPhysicalArchTarget, WithStandard("c++17"), WithToolkitIncludes
		// (gather.go:150), launching GatherCandidates' geometry.
		{
			name:    "cudamoe/gather-scalar",
			archs:   allArchs,
			flags:   []string{"-std=c++17"},
			source:  text(cudamoe.GatherScalarSource()),
			kernels: []kernel{{entry: "moe_gather_scalar", block: gatherBlock, launcher: gatherLauncher}},
		},
		{
			name:    "cudamoe/gather16",
			archs:   allArchs,
			flags:   []string{"-std=c++17"},
			source:  gather(16),
			kernels: []kernel{{entry: "moe_gather", block: gatherBlock, launcher: gatherLauncher}},
		},
		{
			name:    "cudamoe/gather32",
			archs:   allArchs,
			flags:   []string{"-std=c++17"},
			source:  gather(32),
			kernels: []kernel{{entry: "moe_gather", block: gatherBlock, launcher: gatherLauncher}},
		},

		// cudamoe matrix epilogues: compileMatrixEpilogue admits sm_90,
		// sm_90a, sm_100a, sm_121a with WithStandard("c++17")
		// (matrix_epilogue_kernel.go:18-35).
		{
			name:    "cudamoe/shared-input-multiproj-bf16",
			archs:   allArchs,
			flags:   []string{"-std=c++17"},
			source:  epilogue(cudamoe.SharedInputMultiProjBF16Source),
			kernels: []kernel{{entry: "cudamoe_shared_input_multiproj_bf16", block: 128, launcher: epilogueFile + "LaunchSharedInputMultiProjBF16"}}, // :288
		},
		{
			name:    "cudamoe/small-m-matmul-bf16",
			archs:   allArchs,
			flags:   []string{"-std=c++17"},
			source:  epilogue(cudamoe.SmallMMatMulBF16Source),
			kernels: []kernel{{entry: "cudamoe_small_m_matmul_bf16", block: 128, launcher: epilogueFile + "LaunchSmallMMatMulBF16"}}, // :391, :916
		},
		{
			name:    "cudamoe/proj-argmax-epilogue-bf16",
			archs:   allArchs,
			flags:   []string{"-std=c++17"},
			source:  epilogue(cudamoe.ProjArgmaxEpilogueBF16Source),
			kernels: []kernel{{entry: "cudamoe_proj_argmax_epilogue_bf16", block: 64, launcher: epilogueFile + "LaunchProjArgmaxEpilogueBF16"}}, // :489, :927
		},
		{
			name:    "cudamoe/proj-topk-epilogue-bf16",
			archs:   allArchs,
			flags:   []string{"-std=c++17"},
			source:  epilogue(cudamoe.ProjTopKEpilogueBF16Source),
			kernels: []kernel{{entry: "cudamoe_proj_topk_epilogue_bf16", block: 64, launcher: epilogueFile + "LaunchProjTopKEpilogueBF16"}}, // :594
		},
		{
			name:    "cudamoe/proj-spec-verify-epilogue-bf16",
			archs:   allArchs,
			flags:   []string{"-std=c++17"},
			source:  epilogue(cudamoe.ProjSpecVerifyEpilogueBF16Source),
			kernels: []kernel{{entry: "cudamoe_proj_spec_verify_epilogue_bf16", block: 64, launcher: epilogueFile + "LaunchProjSpecVerifyEpilogueBF16"}}, // :733
		},
		{
			// f32ToBF16RNEArtifact is unexported; its source is the package const.
			name:    "cudamoe/f32-to-bf16-rne",
			archs:   allArchs,
			flags:   []string{"-std=c++17"},
			source:  goConst("nvidia/x/nn/moe", "f32ToBF16RNESource"),
			kernels: []kernel{{entry: "cudamoe_f32_to_bf16_rne", block: 128, launcher: epilogueFile + "LaunchChainedStepPipelineBF16"}}, // :921
		},

		// cudamoe prefill: compilePrefill admits only sm_100a and sm_121a
		// (prefill.go:49) with WithStandard("c++17"), WithToolkitIncludes;
		// cudasearch.PrefillCompiler launches both with block 128
		// (cudasearch/prefill.go:116).
		{
			name:    "cudamoe/prefill-w256",
			archs:   []string{sm100a, sm121a},
			flags:   []string{"-std=c++17"},
			source:  cudamoe.PrefillW256Source,
			kernels: []kernel{{entry: "moe_prefill_w256", block: 128, launcher: "nvidia/x/ir/rank/prefill.go prefillExecutable.run"}},
		},
		{
			name:    "cudamoe/prefill-scalar",
			archs:   []string{sm100a, sm121a},
			flags:   []string{"-std=c++17"},
			source:  goConst("nvidia/x/nn/moe", "prefillW256ScalarSource"),
			kernels: []kernel{{entry: "moe_prefill_scalar", block: 128, launcher: "nvidia/x/ir/rank/prefill.go prefillExecutable.run"}},
		},

		// cudamoe weight consumers: Execute launches block 32
		// (weight_storage_source.go:247).
		{
			name:    "cudamoe/weight-view",
			archs:   []string{sm121a},
			flags:   moeWeightFlags,
			source:  moeWeight(cudamoe.MoEWeightViewConsumer),
			kernels: []kernel{{entry: "moe_weight_view", block: 32, launcher: moeWeightLauncher}},
		},
		{
			name:    "cudamoe/weight-slab",
			archs:   []string{sm121a},
			flags:   moeWeightFlags,
			source:  moeWeight(cudamoe.MoEWeightSlabConsumer),
			kernels: []kernel{{entry: "moe_weight_slab", block: 32, launcher: moeWeightLauncher}},
		},
	}
}

var cudaSitesD = map[string]site{
	"nvidia/x/nn/attn/fused_mlp.go":          {n: 1, units: []string{"cudalayer/fused-mlp64"}},
	"nvidia/x/nn/attn/iket_decoder.go":       {n: 1, units: []string{"cudalayer/iket-decoder"}},
	"nvidia/x/nn/attn/layer.go":              {n: 4, units: []string{"cudalayer/decoder"}},
	"nvidia/x/nn/attn/llama1b_megakernel.go": {n: 2, units: []string{"cudalayer/llama1b-bf16", "cudalayer/llama1b-fp8"}},
	"nvidia/x/nn/attn/mlp_backward.go": {n: 3, skip: "not built by any non-test code path: (*FusedMLP).backwardSource is compiled only by BackwardBatch, which has no non-test caller (grep BackwardBatch)" +
		"needs an exported BackwardSource(MLPBackwardOptions). Its only compiler, BackwardBatch, has no non-test caller (grep BackwardBatch)"},
	"nvidia/x/nn/moe/engram.go": {n: 1, skip: "not built by any non-test code path: nothing compiles FusedEngramGateSource; " +
		"its only caller is engram_test.go:142, which checks the text (grep FusedEngramGateSource, engram_gate_kernel)"},
	"nvidia/x/nn/moe/gather.go":                 {n: 1, units: []string{"cudamoe/gather-scalar"}},
	"nvidia/x/nn/moe/matrix_epilogue_kernel.go": {n: 6, units: []string{"cudamoe/shared-input-multiproj-bf16", "cudamoe/small-m-matmul-bf16", "cudamoe/proj-argmax-epilogue-bf16", "cudamoe/proj-topk-epilogue-bf16", "cudamoe/proj-spec-verify-epilogue-bf16", "cudamoe/f32-to-bf16-rne"}},
	"nvidia/x/nn/moe/moe.go":                    {n: 1, units: []string{"cudamoe/gather16", "cudamoe/gather32"}},
	"nvidia/x/nn/moe/prefill.go":                {n: 2, units: []string{"cudamoe/prefill-w256", "cudamoe/prefill-scalar"}},
	"nvidia/x/nn/moe/weight_storage_source.go":  {n: 1, units: []string{"cudamoe/weight-view", "cudamoe/weight-slab"}},
}

func cudaUnitsE() []unit {
	// streamread: cmd/streamceiling compiles streamread.Source
	// (nvidia/x/cmd/streamceiling/main.go:111) and sweeps
	// streamread.DefaultConfigs over every kernel in streamread.Unrolls.
	var streamBlock int
	for _, c := range diag_streamread.DefaultConfigs() {
		streamBlock = max(streamBlock, c.Block)
	}
	var stream []kernel
	for _, u := range diag_streamread.Unrolls {
		stream = append(stream, kernel{entry: diag_streamread.KernelName(u), block: streamBlock,
			launcher: "nvidia/x/obs/diag/streamread/measure.go measure"})
	}

	// The segmented column sum takes groups*Threads doubles of dynamic
	// shared memory (cudareduce/reduce.go SegmentColumnSum, and the
	// cudareduce_segment_partials comment in cudareduce/header.go);
	// groups is at most MaxGroups.
	segmentSmem := cudareduce.MaxGroups * cudareduce.Threads * 8

	ownedActivation := func(f cudaquant.ActivationFormat, entry string) unit {
		return unit{
			name:  "cudaquant/act-" + strings.ReplaceAll(string(f), "_", "-"),
			archs: allArchs, // WithPhysicalArchTarget: sm_90, sm_90a, sm_100a, sm_121a
			flags: []string{"-std=c++17"},
			source: func() (string, error) {
				src, _, err := cudaquant.OwnedActivationKernelSource(f)
				return src, err
			},
			// Block: ownedActivationBlockSize (owned_activation_kernel.go:335),
			// 32 to 256 threads by cols. No dynamic shared memory (:260).
			kernels: []kernel{{entry: entry, block: 256,
				launcher: "nvidia/x/nn/quant/owned_activation_kernel.go LaunchDeviceActivationQuant"}},
		}
	}

	// cudaquant norm-quant artifacts are built by cudasearch.NormQuantCompiler
	// (nvidia/x/cudasearch/norm_quant.go:204,210) and launched with
	// the candidates' 32-thread blocks (cudaquant/norm_candidates.go:72).
	normLauncher := "nvidia/x/ir/rank/sequence.go sequenceExecutable.run"

	return []unit{
		{
			name:  "cudaoptim/adamw",
			archs: allArchs, // WithDeviceArch
			// NewAdamW (adamw.go) gives the program two in-memory
			// headers: cudablock.cuh and cudaoptim_layout.h, the
			// layoutHeader devlayout generates (layout.gen.go).
			source: func() (string, error) {
				layout, err := goConst("nvidia/x/nn/train", "layoutHeader")()
				if err != nil {
					return "", err
				}
				src := includeHeaderE(goConst("nvidia/x/nn/train", "optimKernelSource"), "cudablock.cuh", tile_layout.Header)
				return includeHeaderE(src, "cudaoptim_layout.h", layout)()
			},
			// blockThreads = 256 (cudaoptim/kernels.go:4), launched with no
			// dynamic shared memory (cudaoptim/adamw.go:303).
			kernels: []kernel{
				{entry: "cudaoptim_norm_partials", block: 256, launcher: "nvidia/x/nn/train/adamw.go AdamW.launch"},
				{entry: "cudaoptim_finalize", block: 256, launcher: "nvidia/x/nn/train/adamw.go AdamW.launch"},
				{entry: "cudaoptim_adamw", block: 256, launcher: "nvidia/x/nn/train/adamw.go AdamW.launch"},
			},
		},
		{
			name:    "cudaquant/rmsnorm-q8-1",
			archs:   allArchs, // WithPhysicalArchTarget
			flags:   []string{"-std=c++17"},
			source:  text(cudaquant.RMSNormQ8_1Source()),
			kernels: []kernel{{entry: "rms_quant_q8_1", block: 32, launcher: normLauncher}},
		},
		{
			name:   "cudaquant/rmsnorm-q8-1-unfused",
			archs:  allArchs, // WithPhysicalArchTarget
			flags:  []string{"-std=c++17"},
			source: text(cudaquant.RMSNormQ8_1UnfusedSource()),
			kernels: []kernel{
				{entry: "rms_f32", block: 32, launcher: normLauncher},
				{entry: "quant_q8_1", block: 32, launcher: normLauncher},
			},
		},
		// LaunchOwnedActivationQuant takes the format from its caller
		// (examples/mk/policy_search.go:1231); each format is its own program.
		ownedActivation(cudaquant.ActFormatBF16, "cudaquant_act_bf16"),
		ownedActivation(cudaquant.ActFormatFP8PerToken, "cudaquant_act_fp8_per_token"),
		ownedActivation(cudaquant.ActFormatMXFP8Block32, "cudaquant_act_mxfp8_block32"),
		{
			name:   "cudareduce/reducer",
			archs:  allArchs, // WithDeviceArch
			source: includeHeaderE(goConst("nvidia/x/nn/train", "reduceKernelHeader"), "cudareduce.cuh", cudareduce.Header),
			kernels: []kernel{
				{entry: "cudareduce_colsum", block: cudareduce.Threads, launcher: "nvidia/x/nn/train/reduce.go Reducer.launch"},
				// SegmentColumnSum requests groups*Threads*8 bytes, for
				// at most MaxGroups groups.
				{entry: "cudareduce_segment_colsum", block: cudareduce.Threads, declared: segmentSmem, launcher: "nvidia/x/nn/train/reduce.go Reducer.launch",
					smem: cudareducePackage.callRequest("reduce.go", "Reducer.SegmentColumnSum", "r.launch", 0, "r.segment", 4, "uint32(groups * Threads * 8)", segmentSmem)},
				{entry: "cudareduce_layernorm_partials", block: cudareduce.Threads, launcher: "nvidia/x/nn/train/reduce.go Reducer.launch"},
				{entry: "cudareduce_finish_kernel", block: cudareduce.Threads, launcher: "nvidia/x/nn/train/reduce.go Reducer.launch"},
			},
		},
		{
			name:    "streamread/stream",
			archs:   allArchs, // WithPhysicalArch
			source:  text(diag_streamread.Source),
			kernels: stream,
		},
		{
			// cudasample.Compile: examples/nvidia/llama-infer/main.go:415,
			// examples/llama-infer/engine_other.go:773.
			name:   "cudasample/argmax",
			archs:  allArchs, // WithPhysicalArch
			source: text(cudasample.ArgmaxKernelTemplate),
			kernels: []kernel{{entry: "ArgmaxLogits", block: cudasample.ArgmaxBlockDim,
				launcher: "examples/nvidia/llama-infer/gpu_model.go emitForwardStep"}},
		},
		{
			// cudasample.CompileSampler: examples/llama-infer/serve_sample_cuda.go:45.
			name:   "cudasample/sampler",
			archs:  allArchs, // WithPhysicalArch
			source: text(cudasample.SamplerKernelSource),
			kernels: []kernel{{
				// SampleRows is not extern "C"; mangling checked with clang++ (Itanium ABI).
				entry:    "SampleRows",
				block:    cudasample.SampleThreads,
				launcher: "examples/llama-infer/serve_sample_cuda.go serveStep.sampleOps",
			}},
		},
	}
}

// includeHeaderE returns src with its #include of name replaced by header,
// as nvrtcx.WithHeader(name, header) supplies it to the run-time compile.
func includeHeaderE(src func() (string, error), name, header string) func() (string, error) {
	return func() (string, error) {
		s, err := src()
		if err != nil {
			return "", err
		}
		inc := `#include "` + name + `"`
		if strings.Count(s, inc) != 1 {
			return "", fmt.Errorf("source does not include %s once", name)
		}
		return strings.Replace(s, inc, header, 1), nil
	}
}

var cudaSitesE = map[string]site{
	"nvidia/x/nn/train/kernels.go":             {n: 3, units: []string{"cudaoptim/adamw"}},
	"nvidia/x/tile/layout/attention_source.go": {n: 1, skip: "not built by any non-test code path: PipelineSchedule.AttentionSource's only non-test caller is egraph.NewOnlineAttentionSchedule, whose callers are all egraph _test.go files (grep NewOnlineAttentionSchedule); the kernel is emitted per caller-supplied shape, and no shipping code supplies one"},
	"nvidia/x/tile/layout/schedule.go":         {n: 1, skip: "not built by any non-test code path: PipelineSchedule.CopySources is called only from cudapipeline/schedule_source_test.go (grep CopySources)"},
	"nvidia/x/nn/quant/norm_unfused.go":        {n: 2, units: []string{"cudaquant/rmsnorm-q8-1-unfused"}},
	"nvidia/x/nn/quant/owned_activation_kernel.go": {n: 3, units: []string{
		"cudaquant/act-bf16", "cudaquant/act-fp8-e4m3-pertoken", "cudaquant/act-mxfp8-e4m3-ue8m0-b32",
	}},
	"nvidia/x/nn/quant/quant.go":             {n: 1, units: []string{"cudaquant/rmsnorm-q8-1"}},
	"nvidia/x/nn/quant/swiglu_quant.go":      {n: 1, skip: "not built by any non-test code path: FusedSwiGLUPerTokenCastSource is called only from cudaquant tests (swiglu_quant_test.go, owned_activation_emu_test.go, swiglu_quant_native_test.go; grep); llama-infer uses the CPU SwiGLUPerTokenQuantCPU"},
	"nvidia/x/nn/train/distill_source.go":    {n: 1, units: []string{"cudareduce/sparse-teacher"}},
	"nvidia/x/nn/train/header.go":            {n: 4, units: []string{"cudareduce/reducer"}},
	"nvidia/x/obs/diag/streamread/kernel.go": {n: 1, units: []string{"streamread/stream"}},
	"nvidia/x/nn/sample/sample.go":           {n: 1, units: []string{"cudasample/argmax"}},
	"nvidia/x/nn/sample/sampler.cu":          {n: 1, units: []string{"cudasample/sampler"}},
}

func cudaUnitsF() []unit {
	return []unit{
		{
			// nvidia/x/cudadiagdemo/native.go RunNative: nvrtc.CreateProgram(nativeSource)
			// then Compile("--gpu-architecture="+nvrtc.SmArch(device), "--fmad=false").
			// Shipping caller: nvidia/x/cmd/gpudiagdemo/main.go (cudadiagdemo.RunNative).
			name:   "cudadiagdemo/transform",
			archs:  allArchs,
			flags:  []string{"--fmad=false"},
			source: goConst("nvidia/x/obs/diag", "nativeSource"),
			kernels: []kernel{
				// native.go cudaNativeStream.launch: grid (n+127)/128, block 128, smem 0.
				{entry: "transform", block: 128, smem: 0, declared: 0, launcher: "nvidia/x/obs/diag/native.go cudaNativeStream.launch"},
			},
		},
	}
}

// Fixture skips: checked with grep over the whole repo (nvidia, nvidia/cmd,
// nvidia/x/cmd, examples) for non-_test.go callers of each generator, both
// package-qualified and in-package.
var cudaSitesF = map[string]site{
	"nvidia/x/nn/ref/differential.go":          {n: 1, skip: "not built by any non-test code path: eval_graph_kernel is synthesized from the caller's cudair.Graph by unexported synthesizeGraphKernel, reached only via cudacheck.Compare; no non-test file in the repo imports nvidia/x/cudacheck (only cudacheck *_test.go)"},
	"nvidia/x/tile/layout/cluster_fixture.go":  {n: 2, skip: "test-only: fixture: ReductionFixture (dsmem_reduce) and unexported cooperativeReductionFixture (oracle) have no non-test callers; nvidia/x/cudacluster is imported by no non-test file, callers are cudacluster native_test.go, cluster_test.go, fixture_liveness_test.go"},
	"nvidia/x/obs/diag/family.go":              {n: 1, skip: "not a kernel: __global__ appears only in a Go comment describing name stripping; not compiled"},
	"nvidia/x/compile/budget/check.go":         {n: 2, skip: "user-supplied: one __global__ is in a doc comment, the other is the Fprintf template that wraps caller-provided TU.Probes; tooling compiles whatever it is given (cmd/cudacompilecheck takes .cu files from argv)"},
	"nvidia/x/obs/diag/native.go":              {n: 1, units: []string{"cudadiagdemo/transform"}},
	"nvidia/x/cuda/graph/conditional.go":       {n: 1, skip: "not a kernel: __global__ appears only in the ConditionalHandle doc comment showing cudaGraphSetConditional; not compiled"},
	"nvidia/x/cuda/graph/group_fixture.go":     {n: 1, skip: "test-only: fixture: GenerateReductionFixture/GenerateReductionFixtureForTarget are called only by GenerateReductionFixtureWithCapability (capability.go), and none of the three has a non-test caller (cudareg/cudatmem import cudagroup only for Group/WarpGroup types); callers are cudagroup *_test.go"},
	"nvidia/x/nn/hostemu/clc.go":               {n: 2, skip: "host-only: emulator: __global__ appears in a regexp (reCLCGlobalKernel) and an error string; cudahostemu runs user source on the host CPU"},
	"nvidia/x/nn/hostemu/condgraph.go":         {n: 2, skip: "host-only: emulator: __global__ appears in a struct field comment and a regexp (reCondGraphKernel); not compiled"},
	"nvidia/x/nn/hostemu/hazard.go":            {n: 4, skip: "host-only: emulator: __global__ appears in doc/field comments, a regexp (reGlobalKernel) and an error string; not compiled"},
	"nvidia/x/nn/hostemu/pdl.go":               {n: 2, skip: "host-only: emulator: __global__ appears in a struct field comment and a regexp (rePDLKernel); not compiled"},
	"nvidia/x/tile/layout/fixture.go":          {n: 1, skip: "test-only: fixture: FixtureSource/FixtureSourceForTarget (layout_copy) have no non-test callers; the many non-test importers of cudalayout use only layout types (Layout, Tile, Partition, ...), callers are cudalayout *_test.go"},
	"nvidia/x/isa/lineinfo/unit.go":            {n: 1, skip: "not a kernel: __global__ appears only in a Go doc comment about symbol matching; not compiled"},
	"nvidia/x/isa/sass/patch_arch.go":          {n: 1, skip: "not built by any non-test code path: SM103ACalibrationProbeSource (sm103a_flight_cave_probe) returns .cu text for compiling by hand with nvcc on an sm_103a host; its only caller is patch_arch_test.go, which checks the text and compiles nothing (grep across the repo)"},
	"nvidia/x/tile/mega/register.go":           {n: 2, skip: "test-only: fixture: GenerateFixture (cudareg_fixture) and FixedBudgetSource (cudareg_fixed) have no non-test callers; non-test importers (cudainspect, cudasearch) use only cudareg.Resources/Budget/Fact types; callers are cudainspect and cudareg *_test.go"},
	"nvidia/x/obs/diag/access.go":              {n: 1, skip: "not a kernel: __global__ appears only in a regexp matching compute-sanitizer log text (accessHeadline); not compiled"},
	"nvidia/x/obs/diag/log.go":                 {n: 1, skip: "not a kernel: __global__ appears only in a Go doc comment quoting a compute-sanitizer headline; not compiled"},
	"nvidia/x/tile/layout/shared_fixture.go":   {n: 1, skip: "test-only: fixture: StagedCopyFixtureSource/StagedCopyFixture (staged_copy) have no non-test callers; non-test importers (cudacluster, cudatrial, cudalaunch, cudaheadroom) use only Plan/Limits/Hazard types; callers are cudashared *_test.go"},
	"nvidia/x/nn/quant/q8_fixture.go":          {n: 1, skip: "test-only: fixture: StagedQ8CopyFixture (staged_q8_copy) has no non-test callers; callers are cudashared q8_fixture_test.go, q8_native_test.go and mxfp4 fixture_owner_test.go"},
	"nvidia/x/cuda/cudatest/nvrtc.go":          {n: 1, skip: "test-only: probe: probeKernel is compiled only by RequireNVRTC/RequireNVRTCArch, which take testing.TB and have no non-test callers (examples/mk/native_exec.go uses cudatest.CompileSource on its own sources, not probeKernel)"},
	"nvidia/x/obs/cudatimer/cudatimer.cu":      {n: 10, skip: "test-only: probe: the timer_steps, timer_tear_*, timer_rate, timer_release and timer_pingpong measurement kernels are compiled only by cudatimer native_test.go (TestNative, nvrtc.Compile(Source, ...)); Source has no non-test caller (grep cudatimer)"},
	"nvidia/x/tile/layout/multicast_source.go": {n: 1, skip: "test-only: fixture: MulticastPlan.Source (tma_multicast) is reached via NewMulticastPlan and MulticastSource (tma.go), none with a non-test caller; callers are cudatma native_test.go and other *_test.go"},
	"nvidia/x/tile/layout/ptx95.go":            {n: 1, skip: "test-only: fixture: PTX95AllocClassFixtureSource has no non-test callers; non-test importers use only the Emit*/Audit* helpers, callers are cudatma *_test.go"},
	"nvidia/x/tile/layout/tma.go":              {n: 2, skip: "test-only: fixtures: FixtureSource and TMAFixtureSource (both tma_fixture) have no non-test callers; non-test importers (tcgen05, egraph/model, nvl72, cudamega, cudakv, examples/mk) use Descriptor/Transfer/Multicast types and Emit* helpers only"},
	"nvidia/x/tile/layout/tmem_fixture.go":     {n: 1, skip: "test-only: fixture: GenerateFixture/GenerateMutantCUDA (cudatmem_fixture via unexported cudaFixture) have no non-test callers; non-test importers (tcgen05, egraph, nvl72) use Target/TraceEvent/VerifyTrace only, callers are cudatmem *_test.go"},
}

// cudalayerDecoderUnit is cudalayer's decoder-layer module, which only
// examples/llama-infer's cudalayerRuntime launches, through
// cudalayerRuntime.launch: cudalayerThreads per block and the dynamic
// shared memory KernelSharedMemoryBytes gives for the entry each caller
// names. The census reads the SharedMem of that launch, what it is
// computed from, and the entry each call names, so a dropped request or a
// call naming another kernel's entry is a request of 0. RMSNormQKV and
// ProjectionResidualRMSNorm index extern __shared__ float reduce[] by
// threadIdx.x (layer.go): they declare one float per thread.
func cudalayerDecoderUnit() unit {
	// cudaattn.Compile: nvrtcx.WithPhysicalArch, no other options.
	u := unit{
		name:   "cudalayer/decoder",
		archs:  allArchs,
		source: text(cudaattn.ProjectionResidualRMSNormTemplate),
	}
	fail := func(err error) unit {
		u.source = func() (string, error) { return "", fmt.Errorf("%s: %w", u.name, err) }
		return u
	}
	const file, launch = "cudalayer_cuda.go", "cudalayerRuntime.launch"
	threads, err := exLlamaPackage.intConst("cudalayerThreads")
	if err != nil {
		return fail(err)
	}
	smem, err := launchSmem(exLlamaPackage, file, launch, "k")
	if err != nil {
		return fail(err)
	}
	if smem != "" {
		from, err := assignedCall(exLlamaPackage, file, launch, "shared")
		if err != nil {
			return fail(err)
		}
		if smem != "uint32(shared)" || !strings.HasSuffix(from, ".KernelSharedMemoryBytes(entry)") {
			return fail(fmt.Errorf("%s launches with smem %s, shared = %s; update the inventory", launch, smem, from))
		}
	}
	cfg := cudaattn.ProjectionNormConfig{Dim: 2048, Threads: threads, Epsilon: 1e-5}
	for _, l := range []struct {
		entry, fn, kernel string
		declared          int
	}{
		{"RMSNormQKV", "cudalayerRuntime.qkv", "r.normQKV", 4 * threads},
		{"ProjectionResidualRMSNorm", "cudalayerRuntime.ffn", "r.projNorm", 4 * threads},
		{"GateUpSiLU", "cudalayerRuntime.ffn", "r.gateUp", 0},
		{"DownResidual", "cudalayerRuntime.ffn", "r.down", 0},
	} {
		// r.launch(launcher, kernel, entry, cfg, batch, args...)
		arg, err := callSmem(exLlamaPackage, file, l.fn, "r.launch", 1, l.kernel, 2)
		if err != nil {
			return fail(err)
		}
		named, err := strconv.Unquote(arg)
		if err != nil {
			return fail(fmt.Errorf("%s launches %s naming entry %s; update the inventory", l.fn, l.kernel, arg))
		}
		k := kernel{entry: l.entry, block: threads, declared: l.declared, launcher: exLlama + "/" + file + " " + launch}
		if smem != "" {
			if k.smem, err = cfg.KernelSharedMemoryBytes(named); err != nil {
				return fail(err)
			}
		}
		u.kernels = append(u.kernels, k)
	}
	return u
}

// assignedCall returns, as source text, the call whose first result
// function fn, in file of p, assigns to name; there must be one.
func assignedCall(p *goPackage, file, fn, name string) (string, error) {
	body, err := p.funcBody(file, fn)
	if err != nil {
		return "", err
	}
	var exprs []string
	ast.Inspect(body, func(n ast.Node) bool {
		a, ok := n.(*ast.AssignStmt)
		if !ok || len(a.Rhs) != 1 || len(a.Lhs) == 0 {
			return true
		}
		if id, ok := a.Lhs[0].(*ast.Ident); ok && id.Name == name {
			if _, ok := a.Rhs[0].(*ast.CallExpr); ok {
				exprs = append(exprs, exprString(a.Rhs[0]))
			}
		}
		return true
	})
	if len(exprs) != 1 {
		return "", fmt.Errorf("%s/%s %s: %d calls assigned to %s, want 1", p.dir, file, fn, len(exprs), name)
	}
	return exprs[0], nil
}
