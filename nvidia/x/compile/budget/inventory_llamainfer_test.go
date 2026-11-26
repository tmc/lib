package budget

import (
	"fmt"
	"strings"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// llamaInfer is the llama-infer example, package main of a separate module:
// the test reads its embedded sources and constants, and writes its
// launchers' block and shared memory sizes as numbers.
const llamaInfer = "examples/nvidia/llama-infer"

// llamaInferFile returns a source for the file name in llamaInfer.
func llamaInferFile(name string) func() (string, error) {
	return readFile(llamaInfer + "/" + name)
}

// llamaInferLaunch names a launcher in llamaInfer.
func llamaInferLaunch(file, fn string) string {
	return llamaInfer + "/" + file + " " + fn
}

const afmoeDir = "examples/internal/afmoe"

var afmoePackage = &goPackage{dir: afmoeDir, goos: "linux"}

func afmoeFile(name string) func() (string, error) {
	return readFile(afmoeDir + "/" + name)
}

func afmoeLaunch(file, fn string) string {
	return afmoeDir + "/" + file + " " + fn
}

// withHeader returns src with its #include of name replaced by header, as
// nvrtcx.WithHeader(name, header) makes NVRTC include it.
func withHeader(name string, header, src func() (string, error)) func() (string, error) {
	return func() (string, error) {
		h, err := header()
		if err != nil {
			return "", err
		}
		s, err := src()
		if err != nil {
			return "", err
		}
		inc := `#include "` + name + `"`
		if strings.Count(s, inc) != 1 {
			return "", fmt.Errorf("source does not include %s exactly once", name)
		}
		return strings.Replace(s, inc, h, 1), nil
	}
}

// The AFMoE attention decode kernels size their dynamic shared memory at
// run time, (count+blockDim.x)*4 bytes for count cached positions
// (afmoe_attention.cu:120-122); the launchers request shared, (count+256)*4,
// and refuse more than 48 KiB (afmoe_attention_gpu.go:206, 239, 317). The
// rows record that largest launch.
const afmoeAttentionSmemMax = 48 * 1024

// afmoeAttentionRequest is the dynamic shared memory the launch of kernel
// in function fn of afmoe_attention_gpu.go requests: uint32(shared), at
// most afmoeAttentionSmemMax.
func afmoeAttentionRequest(fn, kernel string) int {
	return afmoePackage.request("afmoe_attention_gpu.go", fn, kernel, "uint32(shared)", afmoeAttentionSmemMax)
}

// afmoeMMARequest is the dynamic shared memory the launches of kernel in
// each function fn of afmoe_mma.go request: the constant want.
func afmoeMMARequest(kernel, want string, fns ...string) int {
	n := 0
	for i, fn := range fns {
		r := afmoePackage.request("afmoe_mma.go", fn, kernel, want, afmoePackage.int(want))
		if i > 0 && r != n {
			panic(fmt.Sprintf("afmoe_mma.go: %s launches %s with %d bytes, %s with %d", fns[0], kernel, n, fn, r))
		}
		n = r
	}
	return n
}

// afmoeMMASmem is afmoe_mma.cu's afmoe_mma_layout<wm>::bytes
// (afmoe_mma.cu:78-83) with the defines afmoe_mma.go:50-51 passes:
// AFMOE_MMA_STAGES * (64*wm*(BK+8)*2 + TOK*(BK+8)*4).
func afmoeMMASmem(wm int) int {
	const bk, stages, tok = 64, 3, 32
	return stages * (64*wm*(bk+8)*2 + tok*(bk+8)*4)
}

// afmoeAttentionKernels are afmoe_attention.cu's kernels, compiled by
// compileAfmoeAttentionModule (afmoe_attention_gpu.go:40) and launched
// from that module.
func afmoeAttentionKernels() []kernel {
	at := func(fn string) string { return afmoeLaunch("afmoe_attention_gpu.go", fn) }
	return []kernel{
		{entry: "AfmoeHeadNorm", block: 256, launcher: at("emitHeadNorm")},
		{entry: "AfmoeHeadNormAt", block: 256, launcher: at("emitHeadNormAt")},
		{entry: "AfmoeRoPE", block: 256, launcher: at("emitRoPE")},
		{entry: "AfmoeRoPEAt", block: 256, launcher: at("emitRoPEAt")},
		{entry: "AfmoeRoPETokens", block: 256, launcher: afmoeLaunch("afmoe_prefill.go", "emitRoPETokens")},
		{entry: "AfmoeAttentionDecode", block: 256, smem: afmoeAttentionRequest("afmoeAttentionModule.emitDecode", "m.decode"), declared: afmoeAttentionSmemMax, launcher: at("emitDecode")},
		{entry: "AfmoeAttentionTokens", block: 256, smem: afmoeAttentionRequest("afmoeAttentionModule.emitDecodeTokens", "m.decodeTokens"), declared: afmoeAttentionSmemMax, launcher: at("emitDecodeTokens")},
		{entry: "AfmoeAttentionDecodeAt", block: 256, smem: afmoeAttentionRequest("afmoeAttentionModule.emitDecodeAt", "m.decodeAt"), declared: afmoeAttentionSmemMax, launcher: at("emitDecodeAt")},
		{entry: "AfmoeAttentionGate", block: 256, launcher: at("emitGate")},
		{entry: "AfmoeAttentionPrefill", block: 128, launcher: at("emitPrefill")},
	}
}

// sincosStack is why a RoPE kernel has a stack frame: sinf and cosf (not
// the __sinf intrinsics) reduce a large argument by Payne-Hanek in a local
// array, a 32-byte frame (56 with two inlined calls on sm_100a and sm_121a)
// that only arguments above about 105615 touch.
const sincosStack = "sinf/cosf Payne-Hanek slow path keeps its reduction array in local memory; known, not fixed in this lane"

func llamaInferUnits() []unit {
	std17 := []string{"-std=c++17"} // NVRTC's default; no options add to it
	tile := afmoeFile("afmoe_tile.cuh")

	dec := func(fn string) string { return afmoeLaunch("afmoe_decode_gpu.go", fn) }
	core := func(fn string) string { return afmoeLaunch("afmoe_core_gpu.go", fn) }
	moe := func(fn string) string { return afmoeLaunch("afmoe_moe_launch.go", fn) }
	prefill := func(fn string) string { return afmoeLaunch("afmoe_prefill.go", fn) }
	mma := func(fn string) string { return afmoeLaunch("afmoe_mma.go", fn) }
	fwd := llamaInferLaunch("gpu_model.go", "emitForwardStep")

	// emitLinearTokens picks AFMoEMMALinear64 or 128 and its smem
	// together and requests uint32(smem); sharedLaunches launches
	// AFMoEMMALinear128 too. A kernel launched from two places records
	// the lesser request.
	linearTokens := func(want string) int {
		return afmoePackage.request("afmoe_mma.go", "afmoeMMAModule.emitLinearTokens", "fn", "uint32(smem)", afmoePackage.int(want))
	}
	linear64 := linearTokens("afmoeMMASmem64")
	linear128 := min(linearTokens("afmoeMMASmem128"), afmoeMMARequest("m.linear128", "afmoeMMASmem128", "afmoeMMAModule.sharedLaunches"))

	return []unit{
		{
			// compileAfmoeAttentionModule, afmoe_attention_gpu.go:40.
			name:       "llama-infer/afmoe-attention",
			archs:      allArchs,
			flags:      std17,
			source:     afmoeFile("afmoe_attention.cu"),
			kernels:    afmoeAttentionKernels(),
			exceptions: exceptionsOn(allArchs, exception{frame: 32, why: sincosStack}, "AfmoeRoPE", "AfmoeRoPEAt", "AfmoeRoPETokens"),
		},
		{
			// compileAfmoeDecodeModule, afmoe_decode_gpu.go:51, compiles
			// afmoe_attention.cu ahead of afmoe_decode.cu. It looks up
			// only the decode kernels; the attention kernels it also
			// compiles are launched from the attention module.
			name:   "llama-infer/afmoe-decode",
			archs:  allArchs,
			flags:  std17,
			source: concat(afmoeFile("afmoe_attention.cu"), afmoeFile("afmoe_decode.cu")),
			kernels: append(afmoeAttentionKernels(),
				kernel{entry: "AfmoeEmbedNormAt", block: 256, launcher: dec("emitEmbedNormAt")},
				kernel{entry: "AfmoeAddNorm", block: 256, launcher: dec("emitAddNorm")},
				kernel{entry: "AfmoeQKVGAt", block: 256, launcher: dec("emitQKVGAt")},
				kernel{entry: "AfmoeQKNormRoPEAt", block: 256, launcher: dec("emitQKNormRoPEAt")},
				kernel{entry: "AfmoeQKNormRoPETokens", block: 256, launcher: dec("emitQKNormRoPETokens")},
				kernel{entry: "AfmoeArgmaxBlocks", block: 256, launcher: dec("emitArgmax")},
				kernel{entry: "AfmoeAttentionScoresAt", block: 256, launcher: dec("emitAttentionAt")},
				kernel{entry: "AfmoeAttentionOutputAt", block: 256, launcher: dec("emitAttentionAt")},
				kernel{entry: "AfmoePagedQKNormRoPEAppend", block: 256, launcher: dec("emitPagedQKNormRoPEAppend")},
				kernel{entry: "AfmoePagedAttentionScoresAt", block: 256, launcher: dec("emitPagedAttentionAt")},
				kernel{entry: "AfmoePagedAttentionOutputAt", block: 256, launcher: dec("emitPagedAttentionAt")},
				kernel{entry: "AfmoeBatchedArgmaxBlocks", block: 256, launcher: dec("emitBatchedArgmax")},
			),
			exceptions: mergeExceptions(
				exceptionsOn(allArchs, exception{frame: 32, why: sincosStack}, "AfmoeRoPE", "AfmoeRoPEAt", "AfmoeRoPETokens"),
				exceptionsOn([]string{sm90a}, exception{frame: 32, why: sincosStack}, "AfmoeQKNormRoPEAt", "AfmoeQKNormRoPETokens", "AfmoePagedQKNormRoPEAppend"),
				exceptionsOn([]string{sm100a, sm121a}, exception{frame: 56, why: sincosStack}, "AfmoeQKNormRoPEAt", "AfmoeQKNormRoPETokens", "AfmoePagedQKNormRoPEAppend"),
			),
		},
		{
			// compileAfmoeCoreModule, afmoe_core_gpu.go:35, with
			// afmoeTileHeader (afmoe_tile.go:26).
			name:   "llama-infer/afmoe-core",
			archs:  allArchs,
			flags:  std17,
			source: withHeader("afmoe_tile.cuh", tile, afmoeFile("afmoe_core.cu")),
			kernels: []kernel{
				{entry: "AfmoeEmbedding", block: 256, launcher: core("emitEmbedding")},
				{entry: "AfmoeEmbeddingAt", block: 256, launcher: core("emitEmbeddingAt")},
				{entry: "AfmoeLinear", block: 256, launcher: core("emitLinear")},
				{entry: "AfmoeLinearAt", block: 256, launcher: core("emitLinearAt")},
				{entry: "AfmoeResidual", block: 256, launcher: core("emitResidual")},
				{entry: "AfmoeArgmax", block: 256, launcher: core("emitArgmax")},
				{entry: "AfmoeLinearTokens", block: 256, launcher: prefill("emitLinearTokens")},
			},
		},
		{
			// compileAfmoeMoEModule, afmoe_moe_kernels.go:57, with
			// afmoeTileHeader.
			name:   "llama-infer/afmoe-moe",
			archs:  allArchs,
			flags:  std17,
			source: withHeader("afmoe_tile.cuh", tile, afmoeFile("afmoe_moe.cu")),
			kernels: []kernel{
				{entry: "AFMoERouterLinearBF16", block: 128, launcher: moe("emitMoE")},
				{entry: "AFMoERoute", block: 128, launcher: moe("emitMoE")},
				{entry: "AFMoEMLPGateUpBF16", block: 128, launcher: moe("emitMoE")},
				{entry: "AFMoEMLPDownBF16", block: 128, launcher: moe("emitMoE")},
				{entry: "AFMoESelectedGateUpBF16", block: 128, launcher: moe("emitMoE")},
				{entry: "AFMoESelectedDownBF16", block: 128, launcher: moe("emitMoE")},
				{entry: "AFMoECombine", block: 128, launcher: moe("emitMoE")},
				{entry: "AFMoEClearFault", block: 1, launcher: moe("emitMoE")},
				{entry: "AFMoELinearTokensBF16", block: 128, launcher: prefill("emitDenseMLPTokens")},
				{entry: "AFMoEMLPGateUpTokensBF16", block: 128, launcher: prefill("emitDenseMLPTokens")},
				{entry: "AFMoERouteTokens", block: 128, launcher: prefill("emitMoETokens")},
				{entry: "AFMoEBucketRoutes", block: 128, launcher: prefill("emitMoETokens")},
				{entry: "AFMoESelectedGateUpTokensBF16", block: 128, launcher: prefill("emitMoETokens")},
				{entry: "AFMoESelectedDownTokensBF16", block: 128, launcher: prefill("emitMoETokens")},
				{entry: "AFMoECombineTokens", block: 128, launcher: prefill("emitMoETokens")},
				{entry: "AFMoESelectedGateUpMMATokensBF16", block: 128, launcher: prefill("emitMoETokens")},
				{entry: "AFMoESelectedDownMMATokensBF16", block: 128, launcher: prefill("emitMoETokens")},
			},
			exceptions: map[string]exception{
				sm100a + " AFMoESelectedDownTokensBF16": {frame: 8, stores: 8, loads: 8, why: "spills at the 128-register cap of __launch_bounds__(128, 4), sm_100a only; known, not fixed in this lane"},
			},
		},
		{
			name:   "llama-infer/afmoe-moe-fp8",
			archs:  allArchs,
			flags:  std17,
			source: withHeader("afmoe_tile.cuh", tile, afmoeFile("afmoe_moe_fp8.cu")),
			kernels: []kernel{
				{entry: "AFMoESelectedGateUpFP8", block: 128, launcher: moe("emitMoE")},
				{entry: "AFMoESelectedDownFP8", block: 128, launcher: moe("emitMoE")},
				{entry: "AFMoESelectedGateUpTokensFP8", block: 128, launcher: prefill("emitMoETokens")},
				{entry: "AFMoESelectedDownTokensFP8", block: 128, launcher: prefill("emitMoETokens")},
			},
		},
		{
			name:   "llama-infer/afmoe-prefill-lt",
			archs:  allArchs,
			flags:  std17,
			source: afmoeFile("afmoe_prefill_lt.cu"),
			kernels: []kernel{
				{entry: "AFMoEPrefillPackBF16", block: 256, launcher: afmoeLaunch("afmoe_prefill_lt.go", "packInput")},
				{entry: "AFMoEPrefillRoundBF16", block: 256, launcher: afmoeLaunch("afmoe_prefill_lt.go", "project")},
			},
		},
		{
			// compileAfmoeMMAModule, afmoe_mma.go:50-51, defines
			// AFMOE_MMA_BK, _STAGES and _TOK from afmoe_mma.go:35-39. The
			// launchers request afmoeMMASmem64 (55296) for AFMoEMMALinear64
			// and afmoeMMASmem128 (82944) for the rest (afmoe_mma.go:45-46,
			// 66-71); emitLinearTokens picks the kernel and its smem
			// together, and requests uint32(smem).
			name:   "llama-infer/afmoe-mma",
			archs:  allArchs,
			flags:  []string{"-std=c++17", "-DAFMOE_MMA_BK=64", "-DAFMOE_MMA_STAGES=3", "-DAFMOE_MMA_TOK=32"},
			source: afmoeFile("afmoe_mma.cu"),
			kernels: []kernel{
				{entry: "AFMoEMMALinear64", block: 128, smem: linear64, declared: afmoeMMASmem(1), launcher: mma("emitLinearTokens")},
				{entry: "AFMoEMMALinear128", block: 128, smem: linear128, declared: afmoeMMASmem(2), launcher: mma("emitLinearTokens")},
				{entry: "AFMoEMMALinear4", block: 128, smem: afmoeMMARequest("m.linear4", "afmoeMMASmem128", "afmoeMMAModule.emitLinear4Tokens"), declared: afmoeMMASmem(2), launcher: mma("emitLinear4Tokens")},
				{entry: "AFMoEMMAGateUp", block: 128, smem: afmoeMMARequest("m.gateUp", "afmoeMMASmem128", "afmoeMMAModule.emitGateUpTokens", "afmoeMMAModule.sharedLaunches"), declared: afmoeMMASmem(2), launcher: mma("emitGateUpTokens")},
				{entry: "AFMoEMMARoutedGateUp", block: 128, smem: afmoeMMARequest("m.routedGateUp", "afmoeMMASmem128", "afmoeMMAModule.routedLaunches"), declared: afmoeMMASmem(2), launcher: mma("routedLaunches")},
				{entry: "AFMoEMMARoutedDown", block: 128, smem: afmoeMMARequest("m.routedDown", "afmoeMMASmem128", "afmoeMMAModule.routedLaunches"), declared: afmoeMMASmem(2), launcher: mma("routedLaunches")},
			},
			exceptions: exceptionsOn(allArchs, exception{frame: 80, why: "the w, out and rows arrays of four (afmoe_mma.cu:293-295) are indexed by a run-time matrix number; known, not fixed in this lane"},
				"AFMoEMMALinear4"),
		},
		{
			// CompileGPUModules, gpu_kernels.go:59, and gen.go:62 (the
			// forward.sass generator, same text) compile forward.cu,
			// forward_bf16.cu and fused_decode.cu as one module.
			// printKernelDisassembly (main.go:1135) compiles forward.cu
			// alone, a prefix of this text, for -disasm only.
			//
			// ApplyRoPE runs headDim/2 threads (gpu_model.go:683); 64 for
			// Llama's head dimension 128.
			// WeightConvertProbeBF16 and LinearGEMVBF16Wide are looked up
			// (gpu_kernels.go:113, 125) but launched only by
			// bf16_parity_cuda_test.go.
			name:   "llama-infer/forward",
			archs:  allArchs,
			flags:  std17,
			source: concat(llamaInferFile("forward.cu"), llamaInferFile("forward_bf16.cu"), llamaInferFile("fused_decode.cu")),
			kernels: []kernel{
				{entry: "EmbeddingLookup", block: 256, launcher: fwd},
				{entry: "RMSNorm", block: 256, launcher: fwd},
				{entry: "LinearGEMV", block: 128, launcher: fwd},
				{entry: "ApplyRoPE", block: 64, launcher: fwd},
				{entry: "StoreKVCache", block: 128, launcher: fwd},
				{entry: "SwiGLU", block: 256, launcher: fwd},
				{entry: "AddResidual", block: 256, launcher: fwd},
				{entry: "FusedRMSNormQKV", block: 128, launcher: fwd},
				{entry: "FusedSwiGLUDown", block: 128, launcher: fwd},
				{entry: "WeightConvertProbeBF16", block: 256, launcher: llamaInferLaunch("bf16_parity_cuda_test.go", "convertMismatches")},
				{entry: "LinearGEMVBF16", block: 128, launcher: fwd},
				{entry: "EmbeddingLookupBF16", block: 256, launcher: fwd},
				{entry: "FusedRMSNormQKVBF16", block: 128, launcher: fwd},
				{entry: "FusedSwiGLUDownBF16", block: 128, launcher: fwd},
				{entry: "LinearGEMVBF16Wide", block: 128, launcher: llamaInferLaunch("bf16_parity_cuda_test.go", "runGEMVWide")},
				{entry: "FusedRMSNormQKVRoPEStore", block: 128, launcher: fwd},
				{entry: "FusedRMSNormQKVRoPEStoreBF16", block: 128, launcher: fwd},
				{entry: "FusedOutProjResidual", block: 128, launcher: fwd},
				{entry: "FusedOutProjResidualBF16", block: 128, launcher: fwd},
				{entry: "FusedRMSNormGateUpSwiGLU", block: 128, launcher: fwd},
				{entry: "FusedRMSNormGateUpSwiGLUBF16", block: 128, launcher: fwd},
				{entry: "FusedDownProjResidual", block: 128, launcher: fwd},
				{entry: "FusedDownProjResidualBF16", block: 128, launcher: fwd},
			},
			exceptions: exceptionsOn([]string{sm100a}, exception{frame: 32, why: sincosStack},
				"FusedRMSNormQKVRoPEStore", "FusedRMSNormQKVRoPEStoreBF16"),
		},
		{
			// The -egraph-iket timestamp kernels, which
			// egraphDecoder.source (egraph_gpu.go:803-811) writes after
			// cudalower.Prelude, PDLHelpers and IKETScopePrelude, ahead of
			// the generated kernels (the egraph lane's units). The slot
			// count only sizes a __device__ array; 1 stands for any.
			name:  "llama-infer/egraph-iket-clock",
			archs: allArchs,
			flags: []string{"-std=c++20"}, // egraph_gpu.go:922
			source: concat(
				text(cudalower.Prelude+cudalower.PDLHelpers()+cudalower.IKETScopePrelude(1)),
				goConst(llamaInfer, "egraphIKETStampCUDA"),
			),
			kernels: []kernel{
				{entry: "eg_iket_stamp", block: 1, launcher: llamaInferLaunch("egraph_iket_clock.go", "calibrate")},
				{entry: "eg_iket_ticks", block: 32, launcher: llamaInferLaunch("egraph_iket_clock.go", "calibrate")},
			},
		},
		{
			// The hand-written prefill embedding gather, which
			// egraphDecoder.source (egraph_gpu.go:880) and
			// tpDecoder.compile (tp.go:241) append to cudalower.Prelude
			// and the generated kernels.
			name:  "llama-infer/embed-gather",
			archs: allArchs,
			flags: []string{"-std=c++20"}, // egraph_gpu.go:922, tp.go:251
			source: concat(
				text(cudalower.Prelude),
				goConst(llamaInfer, "embedGatherCUDA"),
			),
			kernels: []kernel{
				{entry: "llama_embed_gather", block: 256, launcher: llamaInferLaunch("egraph_prefill.go", "prefill")},
			},
		},
	}
}

// testOnly is the skip reason for a llama-infer source compiled only by
// afmoe_all_native_test.go's afmoeNativePrepareSuiteModule.
func testOnly(v string) string {
	return "test-only: " + v + " is compiled only by afmoe_all_native_test.go (afmoeNativePrepareSuiteModule); " +
		"no non-test file in examples/nvidia/llama-infer passes it to a compiler (grep of its variable, accessor and aliases)"
}

var llamaInferSites = map[string]site{
	afmoeDir + "/afmoe_attention.cu":     {n: 10, units: []string{"llama-infer/afmoe-attention", "llama-infer/afmoe-decode"}},
	afmoeDir + "/afmoe_core.cu":          {n: 7, units: []string{"llama-infer/afmoe-core"}},
	afmoeDir + "/afmoe_decode.cu":        {n: 12, units: []string{"llama-infer/afmoe-decode"}},
	afmoeDir + "/afmoe_dspark.cu":        {n: 3, skip: testOnly("afmoeDSparkSource (afmoeDSparkCU)")},
	afmoeDir + "/afmoe_kv_ring.cu":       {n: 3, skip: testOnly("afmoeKVRingCUDA")},
	afmoeDir + "/afmoe_mma.cu":           {n: 6, units: []string{"llama-infer/afmoe-mma"}},
	afmoeDir + "/afmoe_moe_fp8.cu":       {n: 4, units: []string{"llama-infer/afmoe-moe-fp8"}},
	afmoeDir + "/afmoe_prefill_lt.cu":    {n: 2, units: []string{"llama-infer/afmoe-prefill-lt"}},
	afmoeDir + "/afmoe_moe.cu":           {n: 17, units: []string{"llama-infer/afmoe-moe"}},
	afmoeDir + "/afmoe_nvlink_ep.cu":     {n: 4, skip: testOnly("afmoeNVLinkEPCUDA (AfmoeNVLinkEPCUDASource)")},
	afmoeDir + "/afmoe_spec_graph.cu":    {n: 6, skip: testOnly("afmoeSpecGraphCUDA (AfmoeSpecGraphCUDA)")},
	afmoeDir + "/afmoe_tcgen05.cu":       {n: 3, skip: testOnly("afmoeTCGen05CUDA (AfmoeTCGen05CUDA)")},
	afmoeDir + "/afmoe_tensorcore.cu":    {n: 7, skip: testOnly("afmoeTensorCoreSource (afmoeTensorCoreCUDA, AfmoeTensorCoreCUDA)")},
	afmoeDir + "/afmoe_verify.cu":        {n: 3, skip: testOnly("afmoeVerifyCUDA")},
	llamaInfer + "/egraph_iket_clock.go": {n: 2, units: []string{"llama-infer/egraph-iket-clock"}},
	llamaInfer + "/egraph_prefill.go":    {n: 1, units: []string{"llama-infer/embed-gather"}},
	llamaInfer + "/forward.cu":           {n: 9, units: []string{"llama-infer/forward"}},
	llamaInfer + "/forward_bf16.cu":      {n: 6, units: []string{"llama-infer/forward"}},
	llamaInfer + "/fused_decode.cu":      {n: 8, units: []string{"llama-infer/forward"}},
}
