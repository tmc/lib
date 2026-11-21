package budget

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

// mkPackage is mk, read for its launches.
var mkPackage = &goPackage{dir: mk, goos: "linux"}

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
// 4*group*(tile + headDim*threads/32) bytes.
func mkServeAttentionSmem(group, headDim, tile, threads int) int {
	return 4 * group * (tile + headDim*threads/32)
}

// mkServeAttentionStatic is ServeAttention's static shared memory:
// red[32], qs[8*128] and sums[8] floats (serve_step.cu:148, 149, 254).
// If ptxas reports more, the row below stops fitting and the test fails.
const mkServeAttentionStatic = 4 * (32 + 8*128 + 8)

// mkServeAttentionTile is the tile serveAttentionTile (serve_step.go)
// gives ServeAttention on arch with threads per block, where fitAttention
// opts in to arch's opt-in limit less the static shared memory: all
// maxSeq positions if they fit, else the most that fit, a multiple of 32.
func mkServeAttentionTile(arch string, group, headDim, maxSeq, threads int) int {
	_, optin, err := SharedLimits(arch)
	if err != nil {
		panic(err)
	}
	n := (optin-mkServeAttentionStatic)/(4*group) - headDim*threads/32
	if n >= maxSeq {
		return maxSeq
	}
	if n < 32 {
		panic(fmt.Sprintf("ServeAttention with group %d, head dimension %d and %d threads fits no tile on %s", group, headDim, threads, arch))
	}
	return n &^ 31
}

// mkFP8Unwired is where the online fp8 kernels of serve_step_f32.cu are
// launched: nowhere outside tests until the step runs fp8 linears. The
// rows record the blocks their tests launch with.
const mkFP8Unwired = "none: online fp8 kernels, launched only by serve_fp8_emu_test.go and serve_fp8_native_test.go until the step runs fp8 linears"

// mkKernelsLaunch is where kernels.cu's kernels without a Go launcher are
// launched: nowhere outside tests. The shipped path, mk compile -native
// (compile.go:1058), emits their PTX and launches nothing; the rows record
// __launch_bounds__'s block.
const mkKernelsLaunch = mk + "/kernels.cu (no launcher outside tests; mk compile -native emits PTX)"

func mkUnits() []unit {
	std17 := []string{"-std=c++17"} // NVRTC's default; no options add to it
	native := func(fn string) string { return mkLaunch("native_exec.go", fn) }
	serve := func(fn string) string { return mkLaunch("serve_step.go", fn) }
	f32 := func(fn string) string { return mkLaunch("serve_step_f32.go", fn) }

	// kernels.cu leaves MK_CTA_THREADS at its default (kernels.cu:70-72);
	// no compile of it passes a define.
	const cta = 128

	// ServeAttention's largest launch: NewCheckpointServeStep refuses a
	// group above 8 or a head dimension above 128 (serve_step.go:325),
	// and mk serve's -max-seq-len defaults to defaultServeMaxSeqLen
	// (serve.go:2591). A plan launches at most serveAttentionMaxThreads,
	// which fit every target, with the longest tile of positions that
	// fits beside them: all 2048 on sm_90a and sm_100a, 1984 on sm_121a.
	// Any -max-seq-len fits; a longer one takes more tiles.
	serveStep := func(arch string) unit {
		attnThreads := mkInt("serveAttentionMaxThreads")
		attnTile := mkServeAttentionTile(arch, 8, 128, mkInt("defaultServeMaxSeqLen"), attnThreads)
		attnSmem := mkServeAttentionSmem(8, 128, attnTile, attnThreads)
		return unit{
			// NewCheckpointServeStep (serve_step.go:429), reached from mk
			// serve (serve.go:870) and mk infer (infer.go:1405), compiles
			// serve_step.cu with serve_step_f32.cu appended, with
			// nvrtcx.WithDeviceArch and no options, for either compute
			// dtype; the float32 step binds the second file's kernels too.
			// BatchEngine.LoadCandidate (serve_step.go:1882) loads a
			// caller's image of the same kernels; that one is the
			// caller's.
			name:   "mk/serve-step",
			archs:  []string{arch},
			flags:  std17,
			source: concat(mkFile("serve_step.cu"), mkFile("serve_step_f32.cu")),
			kernels: []kernel{
				{entry: "ServeEmbed", block: 256, launcher: serve("launchGraphBody")},
				{entry: "ServeRMSNorm", block: 256, launcher: serve("launchGraphBody")},
				{entry: "ServeRoPEStore", block: 256, launcher: serve("launchGraphBody")},
				// launchGraphBody requests attnShared, which
				// attentionSharedForThreads gives for attnThreads.
				{entry: "ServeAttention", block: attnThreads, declared: attnSmem, launcher: serve("launchGraphBody"),
					smem: mkPackage.request("serve_step.go", "CheckpointServeStep.launchGraphBody", "s.k.Attention", "attnShared", attnSmem)},
				{entry: "ServeSwiGLU", block: 256, launcher: serve("launchGraphBody")},
				{entry: "ServeL2Prefetch", block: 256, launcher: serve("launchGraphBody")},
				{entry: "ServeArgmax", block: 1024, launcher: serve("launchGraphBody")},
				{entry: "ServeRMSNormF32", block: 256, launcher: f32("launchGraphBodyF32")},
				{entry: "ServeRoPEStoreF32", block: 256, launcher: f32("launchGraphBodyF32")},
				// launchGraphBodyF32 requests attnShared, as launchGraphBody
				// does: ServeAttentionF32 declares the same shared memory.
				{entry: "ServeAttentionF32", block: attnThreads, declared: attnSmem, launcher: f32("launchGraphBodyF32"),
					smem: mkPackage.request("serve_step_f32.go", "CheckpointServeStep.launchGraphBodyF32", "s.kf.Attention", "attnShared", attnSmem)},
				{entry: "ServeSwiGLUF32", block: 256, launcher: f32("launchGraphBodyF32")},
				{entry: "ServeMatmulW16", block: mkInt("serveMatmulWarps") * 32, launcher: f32("matmulF32")},
				{entry: "ServeGemmW16", block: mkInt("serveGemmThreads"), launcher: f32("matmulF32")},
				// The online fp8 linears' decode kernels, tested on the
				// host and the GB10 but not yet launched by the step.
				{entry: "ServeQuantRowsFP8", block: 256, launcher: mkFP8Unwired},
				{entry: "ServeGemvFP8", block: mkInt("serveMatmulWarps") * 32, launcher: mkFP8Unwired},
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

var mkSites = map[string]site{
	mk + "/arch_ops.cu":       {n: 4, skip: mkUncompiled("arch_ops.cu", "archOpsCUSource", "ArchOpsCUSource", "arch_ops_test.go and arch_ops_rope_test.go (ropecheck.Check, a regexp check)")},
	mk + "/kernels.cu":        {n: 23, units: []string{"mk/kernels"}},
	mk + "/moe_ops.cu":        {n: 35, skip: mkTestOnly("moe_ops.cu", "embeddedMoEOpsKernelsCU", "MoEOpsKernelsCUSource", "moe_ops_native_test.go")},
	mk + "/paged_kv.cu":       {n: 3, skip: mkUncompiled("paged_kv.cu", "pagedKVCUSource", "PagedKVCUSource", "paged_kv_test.go")},
	mk + "/sampling.cu":       {n: 3, skip: mkUncompiled("sampling.cu", "samplingCUSource", "SamplingCUSource", "infer_test.go")},
	mk + "/serve_step.cu":     {n: 7, units: []string{"mk/serve-step"}},
	mk + "/serve_step_f32.cu": {n: 8, units: []string{"mk/serve-step"}},
	mk + "/ssm_ops.cu":        {n: 3, skip: mkUncompiled("ssm_ops.cu", "ssmOpsCUSource", "SSMOpsCUSource", "ssm_ops_test.go")},
	mk + "/verify_kernels.cu": {n: 9, skip: mkTestOnly("verify_kernels.cu", "verifyKernelsCUSource", "VerifyKernelsCUSource", "native_test.go")},
}
