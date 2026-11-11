package kernelbudget

import (
	"fmt"
	"go/ast"
	"go/constant"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/cudacompilecheck"
)

// mk is the model-agnostic megakernel example, package main of the
// examples module. The test reads its embedded sources and its integer
// constants; it cannot import it.
const mk = "examples/mk"

// mkFile returns a source for the file name in mk.
func mkFile(name string) func() (string, error) {
	return readFile(mk + "/" + name)
}

// mkLaunch names a launcher in mk.
func mkLaunch(file, fn string) string {
	return mk + "/" + file + " " + fn
}

// mkConsts are the package-level integer constants of mk.
var mkConsts = sync.OnceValues(func() (map[string]int, error) {
	dir := filepath.Join(root, mk)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	fset := token.NewFileSet()
	var files []*ast.File
	for _, e := range entries {
		n := e.Name()
		if !strings.HasSuffix(n, ".go") || strings.HasSuffix(n, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, filepath.Join(dir, n), nil, parser.SkipObjectResolution)
		if err != nil {
			return nil, err
		}
		files = append(files, f)
	}
	conf := types.Config{Error: func(error) {}} // imports are not resolved; only constants matter
	info := &types.Info{Defs: make(map[*ast.Ident]types.Object)}
	conf.Check(mk, fset, files, info)
	m := make(map[string]int)
	for id, obj := range info.Defs {
		c, ok := obj.(*types.Const)
		if !ok || c.Parent() == nil || c.Parent().Parent() != types.Universe || c.Val().Kind() != constant.Int {
			continue
		}
		if v, ok := constant.Int64Val(c.Val()); ok {
			m[id.Name] = int(v)
		}
	}
	return m, nil
})

// mkInt returns the integer constant name declared at package level in mk.
func mkInt(name string) int {
	m, err := mkConsts()
	if err != nil {
		panic(fmt.Sprintf("read %s constants: %v", mk, err))
	}
	v, ok := m[name]
	if !ok {
		panic(fmt.Sprintf("no integer constant %s in %s", name, mk))
	}
	return v
}

// mkServeAttentionSmem is the dynamic shared memory that
// serveAttentionShared (serve_step.go) gives ServeAttention:
// 4*group*(maxSeq + headDim*threads/32) bytes.
func mkServeAttentionSmem(group, headDim, maxSeq, threads int) int {
	return 4 * group * (maxSeq + headDim*threads/32)
}

// mkServeAttentionStatic is ServeAttention's static shared memory:
// red[32], qs[8*128] and sums[8] floats (serve_step.cu:145, 146, 198).
// If ptxas reports more, the row below stops fitting and the test fails.
const mkServeAttentionStatic = 4 * (32 + 8*128 + 8)

// mkServeAttentionFit is the block fitAttention (serve_step.go) chooses
// for ServeAttention on arch, as serveAttentionFit computes it: the most
// threads, a multiple of 32 from serveAttentionMinThreads to
// serveAttentionMaxThreads, at which static plus dynamic shared memory
// fits arch's opt-in limit per block.
func mkServeAttentionFit(arch string, group, headDim, maxSeq int) int {
	_, optin, err := cudacompilecheck.SharedLimits(arch)
	if err != nil {
		panic(err)
	}
	for t := mkInt("serveAttentionMaxThreads"); t >= mkInt("serveAttentionMinThreads"); t -= 32 {
		if mkServeAttentionStatic+mkServeAttentionSmem(group, headDim, maxSeq, t) <= optin {
			return t
		}
	}
	panic(fmt.Sprintf("ServeAttention with group %d, head dimension %d and %d positions fits no block on %s", group, headDim, maxSeq, arch))
}

// mkKernelsLaunch is where kernels.cu's kernels without a Go launcher are
// launched: nowhere outside tests. The shipped path, mk compile -native
// (compile.go:1058), emits their PTX and launches nothing; the rows record
// __launch_bounds__'s block.
const mkKernelsLaunch = mk + "/kernels.cu (no launcher outside tests; mk compile -native emits PTX)"

func mkUnits() []unit {
	std17 := []string{"-std=c++17"} // NVRTC's default; no options add to it
	native := func(fn string) string { return mkLaunch("native_exec.go", fn) }
	serve := func(fn string) string { return mkLaunch("serve_step.go", fn) }

	// kernels.cu leaves MK_CTA_THREADS at its default (kernels.cu:70-72);
	// no compile of it passes a define.
	const cta = 128

	// ServeAttention's largest launch: NewCheckpointServeStep refuses a
	// group above 8 or a head dimension above 128 (serve_step.go:323),
	// and mk serve's -max-seq-len defaults to defaultServeMaxSeqLen
	// (serve.go:2591). fitAttention opts in for the most threads that fit
	// the device, and attentionThreads launches at most that many, so the
	// launch differs by target: 256 threads on sm_90a and sm_100a, 224 on
	// sm_121a. A longer -max-seq-len takes fewer threads; past 2779
	// positions on sm_121a and 6875 on sm_90a and sm_100a no block fits
	// and the step refuses to load.
	serveStep := func(arch string) unit {
		attnThreads := mkServeAttentionFit(arch, 8, 128, mkInt("defaultServeMaxSeqLen"))
		attnSmem := mkServeAttentionSmem(8, 128, mkInt("defaultServeMaxSeqLen"), attnThreads)
		return unit{
			// NewCheckpointServeStep (serve_step.go:441), reached from mk
			// serve (serve.go:870) and mk infer (infer.go:1405), compiles
			// serve_step.cu with nvrtcx.WithDeviceArch and no options.
			// BatchEngine.LoadCandidate (serve_step.go:1860) loads a
			// caller's image of the same kernels; that one is the
			// caller's.
			name:       "mk/serve-step",
			archs:      []string{arch},
			flags:      std17,
			source:     mkFile("serve_step.cu"),
			exceptions: exceptionsOn([]string{sm100a, sm121a}, exception{frame: 64, why: mkServeAttentionLocal}, "ServeAttention"),
			kernels: []kernel{
				{entry: "ServeEmbed", block: 256, launcher: serve("launchGraphBody")},
				{entry: "ServeRMSNorm", block: 256, launcher: serve("launchGraphBody")},
				{entry: "ServeRoPEStore", block: 256, launcher: serve("launchGraphBody")},
				{entry: "ServeAttention", block: attnThreads, smem: attnSmem, declared: attnSmem, launcher: serve("launchGraphBody")},
				{entry: "ServeSwiGLU", block: 256, launcher: serve("launchGraphBody")},
				{entry: "ServeL2Prefetch", block: 256, launcher: serve("launchGraphBody")},
				{entry: "ServeArgmax", block: 1024, launcher: serve("launchGraphBody")},
			},
		}
	}

	units := []unit{
		{
			// mk compile -native (runCompileCmd, compile.go:1058) passes
			// KernelsCUSource to CompileCUDASourceToPTXNative
			// (native_exec.go:430): cudatest.CompileSource, NVRTC with
			// -arch=compute_XY and no other options, or nvcc --ptx when
			// NVRTC fails. The native_exec.go launchers are called only
			// from native_test.go.
			name:       "mk/kernels",
			archs:      allArchs,
			flags:      std17,
			source:     mkFile("kernels.cu"),
			exceptions: mkKernelsExceptions(),
			kernels: []kernel{
				{entry: "mk_gemv_bf16_vec8", block: 128, launcher: native("LaunchGemvBF16Vec8")},
				{entry: "mk_gemv_mxfp8_vec16", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_fused_gate_up_swiglu_bf16", block: 128, launcher: native("LaunchFusedGateUpSwiGLUBF16")},
				{entry: "mk_fused_gate_up_act_bf16", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_mma_m16n8k16_bf16", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_tcgen05_mxfp8_gemm", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_grouped_moe_gemm_bf16", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_grouped_moe_gemm", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_nvlink_ep_dispatch", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_nvls_multimem_allreduce_bf16", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_nvls_multimem_combine", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_quantize_act_mxfp8_block32", block: 128, launcher: native("LaunchQuantizeActMXFP8Block32")},
				{entry: "mk_quantize_act_fp8_per_token", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_grouped_shared_qkv_bf16", block: 128, launcher: native("LaunchGroupedSharedQKVBF16")},
				{entry: "mk_grouped_shared_gate_up_swiglu_bf16", block: 128, launcher: native("LaunchGroupedSharedGateUpSwiGLUBF16")},
				{entry: "mk_grouped_shared_gate_up_swiglu_mxfp8", block: 128, launcher: native("LaunchGroupedSharedGateUpSwiGLUMXFP8")},
				{entry: "mk_batched_gemm_small_m_bf16", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_batched_gemm_small_m_mxfp8", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_moe_build_compact_worklist", block: 32, launcher: native("LaunchMoEBuildCompactWorklist")},
				{entry: "mk_grouped_moe_balanced_bf16", block: 128, launcher: native("LaunchGroupedMoEBalancedBF16")},
				{entry: "mk_grouped_moe_balanced_mxfp8", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_proj_argmax_epilogue_bf16", block: cta, launcher: mkKernelsLaunch},
				{entry: "mk_proj_topk_epilogue_bf16", block: 128, launcher: native("LaunchProjTopKEpilogueBF16")},
			},
		},
	}
	for _, arch := range allArchs {
		units = append(units, serveStep(arch))
	}
	return units
}

// mkLocal is why a kernels.cu kernel has a stack frame: a float array
// indexed by the run-time row m < m_rows (at most 16) lives in local
// memory. spills, if set, says what else the frame holds.
func mkLocal(arrays, spills string) string {
	why := arrays + " indexed by the run-time row m < m_rows, a runtime-indexed local array"
	if spills != "" {
		why += "; " + spills
	}
	return why + "; known, not fixed in this lane"
}

// mkCap is the register cap of kernels.cu's __launch_bounds__(MK_CTA_THREADS, 8):
// 65536 registers over 8 blocks of 128 threads.
const mkCap = "spills at the 64-register cap of __launch_bounds__(128, 8)"

// mkKernelsExceptions are kernels.cu's stack frames and spills, from the
// census and the SASS (STL/LDL at run-time addresses for the arrays, at
// fixed offsets past them for the spills).
func mkKernelsExceptions() map[string]exception {
	qkv := "acc[16] (kernels.cu:1075, 1112, 1127)"
	gsBF16 := "g_acc[16] and u_acc[16] (kernels.cu:1178-1179, 1227-1235)"
	gsMX := "g_acc[16] and u_acc[16] (kernels.cu:1279-1280, 1311-1319)"
	smBF16 := "acc[16] (kernels.cu:1354, 1364-1378)"
	smMX := "acc[16] (kernels.cu:1417, 1440-1445)"
	wf := mkCap + ", holding wf[32] (kernels.cu:1426) across the row loop"
	wgf := mkCap + ", holding wg_f[32] and wu_f[32] (kernels.cu:1292-1293) across the row loop"
	on := func(arch string, e exception, fn string) map[string]exception {
		return exceptionsOn([]string{arch}, e, fn)
	}
	return mergeExceptions(
		on(sm90a, exception{frame: 64, why: mkLocal(smMX, "")}, "mk_batched_gemm_small_m_mxfp8"),
		on(sm90a, exception{frame: 128, why: mkLocal(gsBF16, "")}, "mk_grouped_shared_gate_up_swiglu_bf16"),
		on(sm90a, exception{frame: 304, stores: 208, loads: 208, why: mkLocal(gsMX, wgf)}, "mk_grouped_shared_gate_up_swiglu_mxfp8"),

		on(sm100a, exception{frame: 64, why: mkLocal(qkv, "")}, "mk_grouped_shared_qkv_bf16"),
		on(sm100a, exception{frame: 128, why: mkLocal(gsBF16, "")}, "mk_grouped_shared_gate_up_swiglu_bf16"),
		on(sm100a, exception{frame: 480, stores: 992, loads: 2608, why: mkLocal(gsMX, wgf)}, "mk_grouped_shared_gate_up_swiglu_mxfp8"),
		on(sm100a, exception{frame: 64, why: mkLocal(smBF16, "")}, "mk_batched_gemm_small_m_bf16"),
		on(sm100a, exception{frame: 192, stores: 208, loads: 128, why: mkLocal(smMX, wf)}, "mk_batched_gemm_small_m_mxfp8"),

		on(sm121a, exception{frame: 80, stores: 24, loads: 20, why: mkLocal(qkv, mkCap)}, "mk_grouped_shared_qkv_bf16"),
		on(sm121a, exception{frame: 144, stores: 16, loads: 16, why: mkLocal(gsBF16, mkCap)}, "mk_grouped_shared_gate_up_swiglu_bf16"),
		on(sm121a, exception{frame: 448, stores: 1172, loads: 2436, why: mkLocal(gsMX, wgf)}, "mk_grouped_shared_gate_up_swiglu_mxfp8"),
		on(sm121a, exception{frame: 64, why: mkLocal(smBF16, "")}, "mk_batched_gemm_small_m_bf16"),
		on(sm121a, exception{frame: 64, why: mkLocal(smMX, "")}, "mk_batched_gemm_small_m_mxfp8"),
	)
}

// mkServeAttentionLocal is why ServeAttention has a stack frame on
// sm_100a and sm_121a: its per-group float[8] arrays are indexed by the
// run-time g < group.
const mkServeAttentionLocal = "acc[8], local_sum[8], a0[8] and a1[8] (serve_step.cu:161, 188, 210) are indexed by the run-time g < group " +
	"(serve_step.cu:181-183, 192-200, 225-227), runtime-indexed local arrays, two of them (64 bytes) in local memory; " +
	"sm_90a keeps them in registers; known, not fixed in this lane"

// mkTestOnly is the skip reason for an mk source that only tests compile.
func mkTestOnly(file, v, accessor, tests string) string {
	return "test-only: " + file + " is compiled only by " + tests + " (cudatest.CompileSource); no non-test file in " + mk +
		" passes " + v + " or " + accessor + "() to a compiler (grep of both; package main, so nothing outside imports them)"
}

// mkUncompiled is the skip reason for an mk source that nothing compiles:
// its tests only search the text for kernel names.
func mkUncompiled(file, v, accessor, tests string) string {
	return "not built by any non-test code path: " + file + " is embedded as " + v + " and returned by " + accessor +
		"(), whose only callers are " + tests + ", which search the text and compile nothing (grep of both; package main, so nothing outside imports them)"
}

// mkGenerated is the gap reason for a candidate generator: shipped, but
// the source exists only once Go code in package main of the examples
// module, which the nvidia module cannot import, has run.
func mkGenerated(gen, callers string) string {
	return "built at run time by " + gen + " in package main of the examples module, compiled by cudatest.CompileSource or nvcc --ptx under " +
		callers + "; the census cannot run it. Unblock by moving the generator into a package the nvidia module imports, " +
		"or by committing its canonical outputs under examples/mk/testdata with an mk test that they equal the generator's"
}

var mkSites = map[string]site{
	mk + "/arch_ops.cu":       {n: 4, skip: mkUncompiled("arch_ops.cu", "archOpsCUSource", "ArchOpsCUSource", "arch_ops_test.go and arch_ops_rope_test.go (ropecheck.Check, a regexp check)")},
	mk + "/kernels.cu":        {n: 23, units: []string{"mk/kernels"}},
	mk + "/moe_ops.cu":        {n: 35, skip: mkTestOnly("moe_ops.cu", "embeddedMoEOpsKernelsCU", "MoEOpsKernelsCUSource", "moe_ops_native_test.go")},
	mk + "/paged_kv.cu":       {n: 3, skip: mkUncompiled("paged_kv.cu", "pagedKVCUSource", "PagedKVCUSource", "paged_kv_test.go")},
	mk + "/pipeline_unix.go":  {n: 1, gap: mkGenerated("synthesizeCandidateCUDASource (pipeline_unix.go:565), one kernel per CandidateRecord", "mk bench -native (ExecuteAndTimePipelineCandidateNative, native_exec.go:2171)")},
	mk + "/sampling.cu":       {n: 3, skip: mkUncompiled("sampling.cu", "samplingCUSource", "SamplingCUSource", "infer_test.go")},
	mk + "/search_space.go":   {n: 6, gap: mkGenerated("GenerateCandidateCUDASource (search_space.go:766) for EnumerateSearchSpace's candidates", "mk search -native (search_engine.go:1697, RunEndToEndSearch; NativeCandidateRunner, native_exec.go:1529, 1582)")},
	mk + "/serve_step.cu":     {n: 7, units: []string{"mk/serve-step"}},
	mk + "/ssm_ops.cu":        {n: 3, skip: mkUncompiled("ssm_ops.cu", "ssmOpsCUSource", "SSMOpsCUSource", "ssm_ops_test.go")},
	mk + "/verify_kernels.cu": {n: 9, skip: mkTestOnly("verify_kernels.cu", "verifyKernelsCUSource", "VerifyKernelsCUSource", "native_test.go")},
}
