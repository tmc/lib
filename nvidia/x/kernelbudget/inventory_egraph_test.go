package kernelbudget

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/egraph/kernelstream"
)

// The one run-time compile of kernels declared under nvidia/x/egraph
// outside cudalower is the hardware-in-the-loop tuner: (*Tuner).SelectBest
// runs measureExpression (autotune_choice.go:367), which emits each
// candidate with GenerateCUDA at Precision "float" and compiles it with
// nvrtcx.CompileContext(src, WithDeviceArch(dev)) in
// benchmarkCandidateContext (autotune.go:383). Only operators with a
// benchmarkPlan (autotune.go:270-352) reach the compile; the others fail
// before it. The block sizes are autotuneBlockSizes, {64, 128, 256, 512}
// (autotune.go:34); the source differs by block only in the kernel name, so
// each unit is the 512-thread candidate. The launch requests plan.shared
// bytes (autotune.go:461-466).
const egraphTunerLauncher = "nvidia/x/egraph/autotune.go benchmarkCandidateContext"

// egraphTunerBlock is the largest of autotuneBlockSizes (autotune.go:34).
const egraphTunerBlock = 512

// egraphBenchInterSmem is benchmarkPlan's shared, benchInter*4 bytes with
// benchInter = 512 (autotune.go:252, 298, 305, 342), for the kernels that
// stage intermediate_dim (or hidden_dim = benchInter) floats in extern
// __shared__: s_act[intermediate_dim] (codegen.go:299, 338) and
// s_stage1[hidden_dim] (codegen.go:923, pdl.go:332), sized by the
// scalars benchmarkPlan passes.
const egraphBenchInterSmem = 512 * 4

// egraphLeaf returns a leaf expression, as egraph.NewLeaf makes its node.
func egraphLeaf(name string) *egraph.Expr {
	return &egraph.Expr{Op: name, Data: name}
}

// egraphTunerUnit returns the tuner's candidate for op over children, as
// measureExpression emits it, declaring declared bytes of dynamic shared
// memory.
func egraphTunerUnit(op string, declared int, children ...*egraph.Expr) unit {
	return egraphTunerUnitExcept(op, declared, nil, children...)
}

// egraphPackage is nvidia/x/egraph, read for the tuner's launch.
var egraphPackage = &goPackage{dir: "nvidia/x/egraph", goos: "linux"}

// egraphTunerRequest returns the dynamic shared memory the tuner's launch
// of an op candidate requests: benchmarkCandidateContext requests shared,
// the plan's shared that benchmarkPlan's case for op sets, or 0.
func egraphTunerRequest(op string) int {
	e, err := egraphPackage.switchField("autotune.go", "benchmarkPlan", op, "shared")
	if err != nil {
		panic(err.Error())
	}
	plan := 0
	if e != nil {
		n, ok := egraphPackage.evalInt(e)
		if !ok {
			panic(fmt.Sprintf("nvidia/x/egraph/autotune.go benchmarkPlan: cannot evaluate shared %s for %s", exprString(e), op))
		}
		plan = n
	}
	return egraphPackage.request("autotune.go", "benchmarkCandidateContext", "fn", "shared", plan)
}

// egraphTunerUnitExcept is egraphTunerUnit with the unit's exceptions.
func egraphTunerUnitExcept(op string, declared int, exceptions map[string]exception, children ...*egraph.Expr) unit {
	entry := "Kernel_Auto_" + op + "_Block512"
	expr := &egraph.Expr{Op: op, Children: children}
	return unit{
		name:  "egraph/tuner-" + op,
		archs: allArchs,
		flags: []string{"-std=c++17"}, // NVRTC's default; WithDeviceArch adds only the target
		source: func() (string, error) {
			return egraph.GenerateCUDA(expr, egraph.CodegenOptions{KernelName: entry, Precision: "float"})
		},
		kernels: []kernel{{
			entry:    entry,
			block:    egraphTunerBlock,
			smem:     egraphTunerRequest(op),
			declared: declared,
			launcher: egraphTunerLauncher,
		}},
		exceptions: exceptions,
	}
}

func egraphUnits() []unit {
	x, w := egraphLeaf("x"), egraphLeaf("w")
	return []unit{
		// generateCompositeKernel (codegen.go:894); add needs two leaves.
		egraphTunerUnit("add", 0, egraphLeaf("a"), egraphLeaf("b")),
		// generateRMSNormGEMVKernel (codegen.go:394), children (x, w_norm,
		// eps, W) as extractRMSNormConfig reads them (tile_codegen.go:61).
		egraphTunerUnit("fused_rmsnorm_gemv", 0, x, egraphLeaf("w_norm"), egraphLeaf("1e-5"), w),
		egraphTunerUnit("fused_swiglu_gemv", egraphBenchInterSmem, x, egraphLeaf("w_gate"), egraphLeaf("w_up"), egraphLeaf("w_down")),
		egraphTunerUnit("fused_swiglu_q8_0", egraphBenchInterSmem, x, egraphLeaf("w_gate"), egraphLeaf("w_up"), egraphLeaf("w_down")),
		egraphTunerUnit("q8_0_matvec", 0, w, x),
		egraphTunerUnit("u2_simd", 0, w, x),
		egraphTunerUnit("u2_scalar", 0, w, x),
		egraphTunerUnit("q2_k_matvec", 0, w, x),
		egraphTunerUnit("iq2_xxs_matvec", 0, w, x),
		// generateFusedRoPEStoreKVKernel (codegen.go:833) calls sinf and
		// cosf (codegen.go:854-855, 871-872).
		egraphTunerUnitExcept("fused_rope_store_kv", 0,
			exceptionsOn(allArchs, exception{frame: 32, why: sincosStack}, "Kernel_Auto_fused_rope_store_kv_Block512"),
			egraphLeaf("q"), egraphLeaf("k"), egraphLeaf("v"), egraphLeaf("kv_cache")),
		egraphTunerUnit("fused_gemv_pipeline", egraphBenchInterSmem, x, egraphLeaf("w1"), egraphLeaf("w2")),
		// generatePDLKernel's pdl_gemv_pipeline arm (pdl.go:322) and its
		// default arm (pdl.go:531), which pdl_split and pdl_pipeline reach.
		egraphTunerUnit("pdl_gemv_pipeline", egraphBenchInterSmem, x, egraphLeaf("w1"), egraphLeaf("w2")),
		egraphTunerUnit("pdl_split", 0, x, w),
	}
}

// egserve compiles the simple trajectory's candidates, which
// kernelstream generates, into one translation unit (kernelstream.TU) with
// nvcc --cubin -lineinfo -arch=<arch> -Xptxas -v (runLocalNVCCPipeline and
// runRemoteSSHNVCCPipeline, live_nvcc.go), on the -arch the server is
// given. The source does not depend on the bucket M, so one unit covers
// every bucket the server uses (1, 2, 4 and 8). The cubin is disassembled,
// not launched; BuildLiveGPUBenchmarkCUDA (live_gpu.go) launches the 24
// candidates in a benchmark program, each on one block of
// kernelstream.BlockThreads threads with no dynamic shared memory. The
// sandbox compiles a candidate rewritten by kernelstream.Rewrite the same
// way (EvaluateSandboxCandidate with live_compile, sandbox.go) and does not
// launch it.
const (
	egserveBenchLauncher   = "nvidia/x/egraph/cmd/egserve/live_gpu.go BuildLiveGPUBenchmarkCUDA"
	egserveSandboxLauncher = "nvidia/x/egraph/cmd/egserve/sandbox.go EvaluateSandboxCandidate (compiled, not launched; the block its __launch_bounds__ names)"
)

// egserveCandidates is the length of the trajectory egserve serves.
const egserveCandidates = 24

// kernelstreamUnit returns the unit compiling cands as egserve does, each
// entry launched by launcher.
func kernelstreamUnit(name, launcher string, cands func() ([]kernelstream.Candidate, error)) unit {
	cs, err := cands()
	var ks []kernel
	for _, c := range cs {
		ks = append(ks, kernel{
			entry:    kernelstream.Entry(c.Index),
			block:    kernelstream.BlockThreads,
			launcher: launcher,
		})
	}
	return unit{
		name:  name,
		archs: allArchs,
		flags: []string{"-lineinfo"}, // runLocalNVCCPipeline's flags beyond -cubin -arch -Xptxas -v
		source: func() (string, error) {
			if err != nil {
				return "", err
			}
			return kernelstream.TU(cs), nil
		},
		kernels: ks,
	}
}

func egserveUnits() []unit {
	return []unit{
		kernelstreamUnit("egraph/egserve-trajectory", egserveBenchLauncher, func() ([]kernelstream.Candidate, error) {
			cands := kernelstream.Candidates()
			if len(cands) != egserveCandidates {
				return nil, fmt.Errorf("kernelstream has %d candidates, want %d", len(cands), egserveCandidates)
			}
			return cands, nil
		}),
		// The sandbox's all-rules candidate, rewritten from the first
		// candidate and appended to the trajectory as #24.
		kernelstreamUnit("egraph/egserve-sandbox-all-rules", egserveSandboxLauncher, func() ([]kernelstream.Candidate, error) {
			rules := []string{"vec4_ldg128", "warp_shfl_bfly", "swizzle_128b", "reg_tile_2x4", "launch_bounds_4cta", "fast_math_mufu", "cp_async_2stage", "l2_evict_last"}
			lines, applied := kernelstream.Rewrite(nil, rules)
			if len(applied) != len(rules) {
				return nil, fmt.Errorf("kernelstream.Rewrite applied %q of %q", applied, rules)
			}
			return []kernelstream.Candidate{{Index: egserveCandidates, Phase: "sandbox_" + strings.Join(applied, "_"), Lines: lines}}, nil
		}),
	}
}

// Skip reasons shared by several sites.
const (
	egraphNoCaller = "not built by any non-test code path: the emitter's output reaches no NVRTC, nvcc or cudahotswap compile outside tests (checked: no non-test caller of the emitter in nvidia/ or examples/, and the package itself calls no compiler)"

	// egraphTrainGap is why the train kernels examples/nvidia/llama-infer
	// compiles have no unit yet.
	egraphTrainGap = "built at run time by examples/nvidia/llama-infer trainserve_cuda.go cudaTrainerSource, with sizes from the served model's config; needs a unit that compiles that translation unit for a pinned config"

	egraphHotSwapOnly = "not built by any non-test code path: compiled only through a caller-supplied cudahotswap.Service; no non-test code in nvidia/ or examples/ passes one to these pipelines (only nvidia/x/cmd/cudahotswap calls cudahotswap.NewService)"
)

var egraphSites = map[string]site{
	"nvidia/x/egraph/cmd/egserve/kernel_stream.go":  {n: 5, skip: "not a kernel: four strings.HasPrefix patterns in mutateCUDALinesForIteration and a comment; the simple trajectory's source is in nvidia/x/egraph/kernelstream"},
	"nvidia/x/egraph/cmd/egserve/live_gpu.go":       {n: 1, skip: "not a kernel: the __global__ is in a strings.Contains test on candidate lines, not a kernel"},
	"nvidia/x/egraph/cmd/egserve/multiarch_diff.go": {n: 4, skip: "not a kernel: display-only CUDA text for the multi-arch diff view; BuildMultiArchComparison's output reaches no compiler (no call into CompileSimpleKernelTrajectoryLive or nvcc)"},
	"nvidia/x/egraph/cmd/egtune/main.go":            {n: 1, skip: "not a kernel: the __global__ is in a regexp that parses kernel names, not a kernel"},

	"nvidia/x/egraph/codegen.go": {n: 15, units: []string{
		"egraph/tuner-add",
		"egraph/tuner-fused_rmsnorm_gemv",
		"egraph/tuner-fused_swiglu_gemv",
		"egraph/tuner-fused_swiglu_q8_0",
		"egraph/tuner-q8_0_matvec",
		"egraph/tuner-u2_simd",
		"egraph/tuner-u2_scalar",
		"egraph/tuner-q2_k_matvec",
		"egraph/tuner-iq2_xxs_matvec",
		"egraph/tuner-fused_rope_store_kv",
		"egraph/tuner-fused_gemv_pipeline",
	}}, // the q8_1 arms have no benchmarkPlan, so the tuner never compiles them
	"nvidia/x/egraph/pdl.go": {n: 5, units: []string{
		"egraph/tuner-pdl_gemv_pipeline",
		"egraph/tuner-pdl_split",
	}}, // the swiglu, rmsnorm and q8_0 PDL arms need EnablePDL or ops with no benchmarkPlan
	"nvidia/x/egraph/emit.go": {n: 1, skip: egraphNoCaller + " (EmitCUDA)"},
	"nvidia/x/egraph/fp8.go":  {n: 1, skip: egraphNoCaller + " (GenerateFP8CUDA)"},

	"nvidia/x/egraph/kernelstream/kernelstream.go": {n: 26, units: []string{"egraph/egserve-trajectory"}}, // 24 candidates, a comment and the strings.Contains in TU
	"nvidia/x/egraph/kernelstream/rewrite.go":      {n: 1, units: []string{"egraph/egserve-sandbox-all-rules"}},

	"nvidia/x/egraph/expertparallel/source.go":         {n: 3, skip: egraphNoCaller + " (Plan.Source; stepplan uses only Plan.Stages and Collectives)"},
	"nvidia/x/egraph/expertparallel/tbo_megakernel.go": {n: 1, skip: egraphNoCaller + " (BuildTBOMegakernel; nvl72 uses only PartitionTBOCTAs and the role constants)"},

	"nvidia/x/egraph/model/autonomous_pipeline.go": {n: 3, skip: egraphHotSwapOnly + " (synthesizeHotSwapSource, ensureEntryWrapper; the third __global__ is a strings.Contains test)"},
	"nvidia/x/egraph/model/dist_autonomous.go":     {n: 1, skip: "not a kernel: the __global__ is in a strings.Contains test on cached schedule JSON, not a kernel"},
	"nvidia/x/egraph/model/fatbin.go":              {n: 1, skip: egraphNoCaller + " (emitTargetUnitCUDA via BuildMultiArchBundle, called only by CompileProductionModel, which has no non-test caller)"},
	"nvidia/x/egraph/model/loader.go":              {n: 1, skip: egraphNoCaller + " (SwizzleRepackCUDA)"},
	"nvidia/x/egraph/model/lower_all.go":           {n: 8, skip: egraphNoCaller + " (emitSpecializedKernelsForTarget, emitMultiArchMegakernelCUDA via CompileProductionModel, which has no non-test caller)"},

	"nvidia/x/egraph/qualify/deterministic_cuda.go": {n: 3, skip: egraphNoCaller + " (DeterministicCUDA)"},
	"nvidia/x/egraph/qualify/iket_cost.go":          {n: 1, skip: egraphNoCaller + " (InstrumentMegakernelWithIKET)"},
	"nvidia/x/egraph/qualify/power_pace.go":         {n: 1, skip: egraphNoCaller + " (PacedPrologueCUDA)"},
	"nvidia/x/egraph/qualify/sdc.go":                {n: 1, skip: egraphNoCaller + " (ABFTCUDA)"},

	"nvidia/x/egraph/specdecode/bucket_table.go":      {n: 1, skip: "not a kernel: the __global__ is in a strings.Contains test on cached schedule JSON, not a kernel; the table's megakernels are cudalower.Megakernel.Source"},
	"nvidia/x/egraph/specdecode/early_exit.go":        {n: 2, skip: egraphNoCaller + " (EarlyExitConfig emitters)"},
	"nvidia/x/egraph/specdecode/flight_bucket.go":     {n: 1, skip: egraphHotSwapOnly + " (the placeholder bucket kernel, compiled only by BindService/SwitchBucket on a bound service)"},
	"nvidia/x/egraph/specdecode/megakernel_verify.go": {n: 2, skip: egraphNoCaller + " (BuildFinalHeadVerifySampleMegakernel)"},
	"nvidia/x/egraph/specdecode/sampler.go":           {n: 1, skip: egraphNoCaller + " (GrammarSampler)"},
	"nvidia/x/egraph/specdecode/specdecode_loop.go":   {n: 2, skip: egraphNoCaller + " (SpeculativeDecodeController)"},
	"nvidia/x/egraph/specdecode/tree_spec.go":         {n: 3, skip: egraphNoCaller + " (TreeSpecVerify)"},

	"nvidia/x/egraph/train/attention.go":     {n: 3, gap: egraphTrainGap},
	"nvidia/x/egraph/train/backward.go":      {n: 3, gap: egraphTrainGap},
	"nvidia/x/egraph/train/blackwell_bwd.go": {n: 2, skip: egraphNoCaller + " (no non-test caller of this emitter; llama-infer uses only the forward, attention and backward.go kernels)"},
	"nvidia/x/egraph/train/forward.go":       {n: 5, gap: egraphTrainGap},
	"nvidia/x/egraph/train/optim.go":         {n: 1, skip: egraphNoCaller + " (no non-test caller of this emitter; llama-infer uses only the forward, attention and backward.go kernels)"},
	"nvidia/x/egraph/train/optim_rl.go":      {n: 6, skip: egraphNoCaller + " (no non-test caller of this emitter; llama-infer uses only the forward, attention and backward.go kernels)"},

	"nvidia/x/egraph/warpsynth/emit.go": {n: 1, skip: egraphNoCaller + " (package warpsynth has no non-test importer)"},
}
