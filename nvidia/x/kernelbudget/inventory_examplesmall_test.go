package kernelbudget

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"path/filepath"
	"strconv"
	"sync"

	"github.com/tmc/lib/nvidia/x/cudakv"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// The smaller programs of the examples module: examples/llama-infer (not
// examples/nvidia/llama-infer, which inventory_llamainfer_test.go covers),
// six programs under examples/nvidia and two under examples/internal. Each
// is package main of the examples module, so the units read their files
// and constants and write the launchers' block and shared memory sizes as
// numbers, with the line that sets each.

const (
	exLlama  = "examples/llama-infer"
	exNVIDIA = "examples/nvidia"
)

// exLlamaLaunch names a launcher in exLlama.
func exLlamaLaunch(file, fn string) string {
	return exLlama + "/" + file + " " + fn
}

// exConsts caches goConst by "dir name": examples/llama-infer has hundreds
// of Go files, and every unit reads its source once per target.
var exConsts sync.Map

// exConst returns goConst(dir, name), parsed once per test binary.
func exConst(dir, name string) func() (string, error) {
	f, _ := exConsts.LoadOrStore(dir+" "+name, sync.OnceValues(goConst(dir, name)))
	return f.(func() (string, error))
}

// goFuncLiteral returns a source that is the one string literal holding a
// __global__ in the body of function fn in the Go file at path under root:
// a source passed inline to the compiler, which goConst cannot name.
func goFuncLiteral(path, fn string) func() (string, error) {
	return func() (string, error) {
		f, err := parser.ParseFile(token.NewFileSet(), filepath.Join(root, path), nil, parser.SkipObjectResolution)
		if err != nil {
			return "", err
		}
		var lits []string
		for _, d := range f.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Recv != nil || fd.Name.Name != fn {
				continue
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				if b, ok := n.(*ast.BasicLit); ok && b.Kind == token.STRING {
					if s, err := strconv.Unquote(b.Value); err == nil && globalRE.MatchString(s) {
						lits = append(lits, s)
					}
				}
				return true
			})
		}
		if len(lits) != 1 {
			return "", fmt.Errorf("%s: %s holds %d string literals declaring a kernel, want 1", path, fn, len(lits))
		}
		return lits[0], nil
	}
}

// exWindow is the context window the units budget where a launch sizes
// its shared memory by it: engine_other.go:614 defaults MaxSeqLen to 2048,
// as cudaUnitsA does for the same engines.
const exWindow = 2048

// exFP8Layout is the cache layout newFP8KVRuntime (fp8_kv_cuda.go:93)
// specializes the FP8 kernels for: one layer of the model's KV heads, head
// dimension and window. The heads and head dimension are Llama 3 8B's (8
// and 128); the window is exWindow.
var exFP8Layout = cudakv.Layout{
	Codec: cudakv.FP8E4M3, Scale: cudakv.ScalePerLayerHead,
	Slots: 1, Layers: 1, Tokens: exWindow, Heads: 8, HeadDim: 128,
}

// exFP8Source is fp8KVSource(exFP8Layout) (fp8_kv.go:185): the layout's
// address helpers, then fp8KVKernelsCUDA.
func exFP8Source() (string, error) {
	h, err := exFP8Layout.CUDA("kv")
	if err != nil {
		return "", err
	}
	k, err := exConst(exLlama, "fp8KVKernelsCUDA")()
	if err != nil {
		return "", err
	}
	return h + k, nil
}

// exLlamaPackage holds the package-level constants of exLlama's non-test
// Go files for GOOS=linux.
var exLlamaPackage = &goPackage{dir: exLlama, goos: "linux"}

// exMegakernelSource is serveMegakernelSource
// (megakernel_decode_source.go:103): fmt.Sprintf of a format literal with
// stepdesc constants and integer constants of the package as its
// arguments, then the constant serveMegakernelBody. It reads the format and
// the names of the arguments from the declaration and takes their values
// from stepdesc or the package, so that a change to either is a change to
// the source.
func exMegakernelSource() (string, error) {
	path := filepath.Join(root, exLlama, "megakernel_decode_source.go")
	f, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.SkipObjectResolution)
	if err != nil {
		return "", err
	}
	causes := map[string]any{
		"AbortDeadline":  stepdesc.AbortDeadline,
		"AbortBadLaunch": stepdesc.AbortBadLaunch,
	}
	for _, d := range f.Decls {
		g, ok := d.(*ast.GenDecl)
		if !ok || g.Tok != token.VAR {
			continue
		}
		for _, spec := range g.Specs {
			vs := spec.(*ast.ValueSpec)
			if len(vs.Names) != 1 || vs.Names[0].Name != "serveMegakernelSource" || len(vs.Values) != 1 {
				continue
			}
			bad := fmt.Errorf("%s: serveMegakernelSource is not fmt.Sprintf(format, constants...) + serveMegakernelBody", path)
			sum, ok := vs.Values[0].(*ast.BinaryExpr)
			if !ok || sum.Op != token.ADD {
				return "", bad
			}
			if id, ok := sum.Y.(*ast.Ident); !ok || id.Name != "serveMegakernelBody" {
				return "", bad
			}
			call, ok := sum.X.(*ast.CallExpr)
			if !ok || len(call.Args) == 0 || exprString(call.Fun) != "fmt.Sprintf" {
				return "", bad
			}
			lit, ok := call.Args[0].(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return "", bad
			}
			format, err := strconv.Unquote(lit.Value)
			if err != nil {
				return "", err
			}
			var args []any
			for _, a := range call.Args[1:] {
				if id, ok := a.(*ast.Ident); ok {
					n, err := exLlamaPackage.intConst(id.Name)
					if err != nil {
						return "", fmt.Errorf("%s: serveMegakernelSource formats %s: %w", path, id.Name, err)
					}
					args = append(args, n)
					continue
				}
				sel, ok := a.(*ast.SelectorExpr)
				if !ok || exprString(sel.X) != "stepdesc" {
					return "", bad
				}
				v, ok := causes[sel.Sel.Name]
				if !ok {
					return "", fmt.Errorf("%s: serveMegakernelSource formats stepdesc.%s, which the unit does not know", path, sel.Sel.Name)
				}
				args = append(args, v)
			}
			body, err := exConst(exLlama, "serveMegakernelBody")()
			if err != nil {
				return "", err
			}
			return fmt.Sprintf(format, args...) + body, nil
		}
	}
	return "", fmt.Errorf("%s: no var serveMegakernelSource", path)
}

// exMegakernelExceptions are the serve megakernel's frame and spills.
// __launch_bounds__(256, 3) (megakernel_decode_source.go:817) caps it at
// 65536/(256*3) rounded down to 80 registers, and ptxas uses all 80 on every
// target. The SASS's STL and LDL are of [R1+imm], live values spilled
// across the 16 inlined row-count instantiations, except one runtime
// index: the sincosf of the RoPE store (megakernel_decode_source.go:661),
// whose Payne-Hanek slow path reads its reduction words back at
// [Rn+0x10..0x18] next to the 2/pi constant 0x3bf921fb54442d19. The same
// source with __launch_bounds__(256, 1) uses 251, 186 and 188 registers
// on sm_90a, sm_100a and sm_121a, spills nothing and keeps a 32-byte
// frame, that table.
//
// f50932024 added the barrier record to serve_mega_grid_sync, which is
// inlined at all 176 grid barriers: the barrier count each CTA stores,
// and the slot, number and arrivals the timing-out CTA stores. That moved
// the spills at the 80-register cap: sm_100a from 1216/2028 to 1124/1840
// bytes stored/loaded, sm_121a from 1096/1800 to 1272/2016, sm_90a
// unchanged. The same source with only that hunk reverted gives the old
// numbers on all three targets, compiled with nvcc 13.5.
func exMegakernelExceptions() map[string]exception {
	why := "register cap: __launch_bounds__(256, 3) caps it at 80 registers, all used; STL/LDL of [R1+imm] " +
		"spill live values of the 16 inlined row-count instantiations, and 32 bytes of the frame are sincosf's " +
		"Payne-Hanek reduction array, read back at a run-time index; with __launch_bounds__(256, 1) it spills nothing " +
		"and keeps the 32-byte frame; the sm_100a and sm_121a spill sizes are those after f50932024's barrier record " +
		"in serve_mega_grid_sync; known, not fixed in this lane"
	const fn = "ServePersistentDecodeMegakernel"
	return mergeExceptions(
		exceptionsOn([]string{sm90a}, exception{frame: 576, stores: 4650, loads: 12692, why: why}, fn),
		exceptionsOn([]string{sm100a}, exception{frame: 72, stores: 1124, loads: 1840, why: why}, fn),
		exceptionsOn([]string{sm121a}, exception{frame: 96, stores: 1272, loads: 2016, why: why}, fn),
	)
}

// exForwardKernels are forward.cu's entry points. WEIGHT_KERNELS
// (forward.cu:149) defines each weight-reading kernel three times, for
// float32 (no suffix), F16 and BF16 weights; bindWeightKernels
// (gpu_weights_cuda.go:214) binds the suffix of the model's dtype, so each
// launch below runs one of the three.
func exForwardKernels() []kernel {
	fwd := exLlamaLaunch("gpu_model_cuda.go", "gpuForwardPassBody")
	batch := exLlamaLaunch("gpu_batch_cuda.go", "gpuForwardBatchKV")
	weights := []struct {
		name     string
		block    int
		launcher string
	}{
		// Launched only by gpu_weightdtype_linux_test.go, Block(256).
		{"WeightConvertProbe", 256, exLlamaLaunch("gpu_weightdtype_linux_test.go", "TestCUDADeviceConversionMatchesGo")},
		{"EmbeddingLookup", 256, fwd},        // gpu_model_cuda.go:393
		{"RMSNorm", 256, fwd},                // gpu_model_cuda.go:414
		{"LinearGEMV", 128, fwd},             // gpu_model_cuda.go:388
		{"FusedRMSNormQKV", 128, fwd},        // gpu_model_cuda.go:406
		{"FusedSwiGLUDown", 128, fwd},        // gpu_model_cuda.go:507
		{"BatchEmbeddingLookup", 256, batch}, // gpu_batch_cuda.go:202
		{"BatchRMSNorm", 256, batch},         // gpu_batch_cuda.go:223
		{"BatchLinearGEMV", 128, batch},      // gpu_batch_cuda.go:248
		{"BatchFusedRMSNormQKV", 128, batch}, // gpu_batch_cuda.go:216
		{"BatchFusedSwiGLUDown", 128, batch}, // gpu_batch_cuda.go:338
		{"BatchAddBias", 256, batch},         // gpu_batch_cuda.go:241, mxfp4_cuda.go:228
	}
	var ks []kernel
	for _, w := range weights {
		for _, suffix := range []string{"", "F16", "BF16"} {
			ks = append(ks, kernel{entry: w.name + suffix, block: w.block, launcher: w.launcher})
		}
	}
	return append(ks,
		// headDim/2 threads (gpu_model_cuda.go:453); 64 for Llama's
		// head dimension 128.
		kernel{entry: "ApplyRoPE", block: 64, launcher: fwd},
		kernel{entry: "StoreKVCache", block: 128, launcher: fwd},       // gpu_model_cuda.go:459
		kernel{entry: "SwiGLU", block: 256, launcher: fwd},             // gpu_model_cuda.go:513
		kernel{entry: "AddResidual", block: 256, launcher: fwd},        // gpu_model_cuda.go:485
		kernel{entry: "BatchSwiGLU", block: 256, launcher: batch},      // gpu_batch_cuda.go:344
		kernel{entry: "BatchAddResidual", block: 256, launcher: batch}, // gpu_batch_cuda.go:322
		kernel{entry: "BatchArgmax", block: 256, launcher: batch},      // gpu_batch_cuda.go:380
	)
}

// exServeKernels are serve.cu's entry points (serveKernels,
// serve_cuda.go:39), launched by (*serveStep).ops.
func exServeKernels() []kernel {
	ops := exLlamaLaunch("serve_cuda.go", "(*serveStep).ops")
	// normThreads is h/8 (serve_cuda.go:1751); checkServeShape refuses
	// h > 8192 (serve_shape.go:26), so the largest block is 1024.
	const normThreads = 8192 / 8
	return []kernel{
		{entry: "ServeEmbed", block: 256, launcher: ops},              // serve_cuda.go:1772
		{entry: "ServeRMSNorm", block: normThreads, launcher: ops},    // serve_cuda.go:1762
		{entry: "ServeRMSNormFP8", block: normThreads, launcher: ops}, // serve_cuda.go:1766
		{entry: "ServeRoPEStore", block: 256, launcher: ops},          // serve_cuda.go:1798
		{entry: "ServeAttention4", block: 128, launcher: ops},         // serveAttentionThreads, serve_cuda.go:1804
		{entry: "ServeAttention8", block: 128, launcher: ops},         // serveAttentionThreads, serve_cuda.go:1804
		{entry: "ServeAttentionCombine", block: 256, launcher: ops},   // serve_cuda.go:1814
		{entry: "ServePrefillAttention", block: 128, launcher: ops},   // serve_cuda.go:1820
		{entry: "ServeQuantRowsBF16ToFP8", block: 256, launcher: ops}, // serve_cuda.go:1826
		{entry: "ServeSwiGLU", block: 256, launcher: ops},             // serve_cuda.go:1846
		{entry: "ServeSwiGLUFP8", block: 1024, launcher: ops},         // serve_cuda.go:1848, serveSwiGLUFP8Threads: 1024 above inter 8192
		{entry: "ServeScaleLogitsFP8", block: 256, launcher: ops},     // serve_cuda.go:1880
		{entry: "ServeArgmax", block: 1024, launcher: ops},            // serve_cuda.go:1888
	}
}

// exServeUnit returns the unit for serve.cu compiled as compileServeKernels
// (serve_iket.go:285) compiles it with defines, in a build without the
// faultbench tag, where serveFaultSource returns the source unchanged
// (serve_fault_off.go:12).
func exServeUnit(name string, defines ...string) unit {
	flags := []string{"-std=c++17"}
	for _, d := range defines {
		flags = append(flags, "-D"+d)
	}
	return unit{
		name:    name,
		archs:   allArchs,
		flags:   flags,
		source:  readFile(exLlama + "/serve.cu"),
		kernels: exServeKernels(),
	}
}

func exampleSmallUnits() []unit {
	std17 := []string{"-std=c++17"} // NVRTC's default; no options add to it
	exWindowSmem := exWindow * 4
	return []unit{
		{
			// loadForwardKernels (kernels_noaot_cuda.go:25 and, with the
			// llamaaot tag, kernels_aot_cuda.go:74): forward.cu with
			// forwardKernelOptions (kernels_aot.go:41), a name and the
			// target. The llamaaot images are built from the same text.
			name:    "ex-llama-infer/forward",
			archs:   allArchs,
			flags:   std17,
			source:  readFile(exLlama + "/forward.cu"),
			kernels: exForwardKernels(),
		},
		{
			// (*decodeGraph).ensureKernels, cudagraph_cuda.go:215. The
			// attention launch (cudagraph_cuda.go:394) runs one thread
			// with cfg.MaxSeqLen*4 bytes, the scores of every position;
			// with one thread the kernel touches nothing past them.
			name:   "ex-llama-infer/decode-graph-pos",
			archs:  allArchs,
			flags:  std17,
			source: exConst(exLlama, "decodeGraphDevicePosKernelsCUDA"),
			kernels: []kernel{
				{entry: "ApplyRoPEDevicePos", block: 64, launcher: exLlamaLaunch("cudagraph_cuda.go", "(*decodeGraph).captureBody")},
				{entry: "StoreKVCacheDevicePos", block: 128, launcher: exLlamaLaunch("cudagraph_cuda.go", "(*decodeGraph).captureBody")},
				{entry: "CausalFlashAttentionDecodeDevicePos", block: 1, smem: exLlamaPackage.request("cudagraph_cuda.go", "decodeGraph.captureBody", "g.attnFn.fn", "attnShared", exWindowSmem), declared: exWindowSmem, launcher: exLlamaLaunch("cudagraph_cuda.go", "(*decodeGraph).captureBody")},
			},
			// cosf and sinf (cudagraph_cuda.go:50-51): the SASS stores
			// the Payne-Hanek table to [R1] and reads it back at a
			// run-time index (STL.64 [R1]..[R1+0x18], LDL [R17]).
			exceptions: exceptionsOn(allArchs, exception{frame: 32, why: sincosStack}, "ApplyRoPEDevicePos"),
		},
		{
			// newFP8KVRuntime, fp8_kv_cuda.go:98, for exFP8Layout.
			name:   "ex-llama-infer/fp8-kv",
			archs:  allArchs,
			flags:  std17,
			source: exFP8Source,
			kernels: []kernel{
				{entry: "FP8StoreKV", block: 128, launcher: exLlamaLaunch("fp8_kv_cuda.go", "(*fp8KVRuntime).storeRow")},     // fp8StoreThreads
				{entry: "FP8DequantKV", block: 256, launcher: exLlamaLaunch("fp8_kv_cuda.go", "(*fp8KVRuntime).dequantize")}, // fp8DequantThreads
			},
		},
		// serveKernelOptions (serve_iket.go:296): CUDAPROFILE_DISABLE=1
		// without IKET, LLAMA_SERVE_IKET=1 with it, and with
		// SERVE_IKET_NO_SUBSTAGES=1 when sub-stages are off;
		// servePDLKernelOptions (serve_pdl.go:41) adds SERVE_ENABLE_PDL=1
		// to the first.
		exServeUnit("ex-llama-infer/serve", "CUDAPROFILE_DISABLE=1"),
		exServeUnit("ex-llama-infer/serve-iket", "LLAMA_SERVE_IKET=1"),
		exServeUnit("ex-llama-infer/serve-iket-nosub", "LLAMA_SERVE_IKET=1", "SERVE_IKET_NO_SUBSTAGES=1"),
		exServeUnit("ex-llama-infer/serve-pdl", "CUDAPROFILE_DISABLE=1", "SERVE_ENABLE_PDL=1"),
		{
			// newServeMegakernel, megakernel_decode_cuda.go:74, behind
			// LLAMA_SERVE_MEGAKERNEL=1: nvrtcx.Compile with a name and
			// the target, then one cooperative launch of
			// serveMegaThreads threads and no dynamic shared memory
			// (megakernel_decode_cuda.go:109). Its 16 row-count
			// instantiations need more memory than the census image's
			// VM has, so it is recorded natively (testdata/native_gen.sh).
			name:        "ex-llama-infer/serve-megakernel",
			cooperative: true,
			archs:       allArchs,
			flags:       std17,
			source:      exMegakernelSource,
			kernels: []kernel{
				{entry: "ServePersistentDecodeMegakernel", block: exLlamaPackage.int("serveMegaThreads"), launcher: exLlamaLaunch("megakernel_decode_cuda.go", "(*serveMegakernel).ops")},
			},
			exceptions: exMegakernelExceptions(),
		},
		{
			// (*serveStep).enableIKETRing, serve_iket.go:879.
			name:   "ex-llama-infer/serve-gemm-ts",
			archs:  allArchs,
			flags:  std17,
			source: exConst(exLlama, "serveGEMMTimestampCUDA"),
			kernels: []kernel{
				{entry: "ServeGEMMTimestampTick", block: 1, launcher: exLlamaLaunch("serve_iket.go", "(*serveIKET).stampGEMMTick")},
			},
		},
		{
			// newServeTimestampBracket, serve_iket.go:410.
			name:   "ex-llama-infer/serve-ts-stamp",
			archs:  allArchs,
			flags:  std17,
			source: exConst(exLlama, "serveTimestampHelperCUDA"),
			kernels: []kernel{
				{entry: "ServeTimestampStamp", block: 1, launcher: exLlamaLaunch("serve_iket.go", "(*serveTimestampBracket).stamp")},
				{entry: "ServeTimestampSampleTicks", block: 32, launcher: exLlamaLaunch("serve_iket.go", "(*serveTimestampBracket).measureTimerTickNs")},
			},
		},
		{
			// (*serveStep).newFlightDelay, serve_flight_delay.go:37, for
			// -flight-test-delay (main.go:342) and the reproducer
			// (serve_repro_linux.go:61).
			name:   "ex-llama-infer/flight-delay",
			archs:  allArchs,
			flags:  std17,
			source: exConst(exLlama, "serveFlightDelayCUDA"),
			kernels: []kernel{
				{entry: "ServeFlightDelay", block: 1, launcher: exLlamaLaunch("serve_flight_delay.go", "(*serveFlightDelay).launch")},
			},
		},
		{
			// (*serveStep).ensurePrefixPool, serve_prefix_cache_cuda.go:126.
			name:   "ex-llama-infer/prefix-copy",
			archs:  allArchs,
			flags:  std17,
			source: exConst(exLlama, "serveCopyKVBlocksCUDA"),
			kernels: []kernel{
				{entry: "ServeCopyKVBlocks", block: 256, launcher: exLlamaLaunch("serve_prefix_cache_cuda.go", "(*serveStep).launchPrefixTransfersAsync")},
			},
		},
		{
			// RunBenchmarkComparison, benchmark_comparison.go:93; every
			// launch is Block(128) (benchmark_comparison.go:118-162).
			name:   "egraph-fusion/bench",
			archs:  allArchs,
			flags:  std17,
			source: exConst(exNVIDIA+"/egraph-fusion", "benchKernelsCU"),
			kernels: func() []kernel {
				var ks []kernel
				for _, e := range []string{"kernel_rmsnorm", "kernel_gemv", "kernel_silu", "kernel_mul", "kernel_add", "kernel_fused_rmsnorm_gemv", "kernel_fused_swiglu_gemv"} {
					ks = append(ks, kernel{entry: e, block: 128, launcher: exNVIDIA + "/egraph-fusion/benchmark_comparison.go RunBenchmarkComparison"})
				}
				return ks
			}(),
		},
		{
			// nvrtcFeature, features/main.go:110: nvrtc.CreateProgram
			// and Compile with no options, to report that NVRTC works.
			name:   "features/noop",
			archs:  allArchs,
			flags:  std17,
			source: goFuncLiteral(exNVIDIA+"/features/main.go", "nvrtcFeature"),
			kernels: []kernel{
				{entry: "noop", launcher: "none: " + exNVIDIA + "/features/main.go nvrtcFeature compiles it to PTX and never loads it"},
			},
		},
		{
			// run, jit-vector-add/main.go:34.
			name:   "jit-vector-add/add",
			archs:  allArchs,
			flags:  std17,
			source: exConst(exNVIDIA+"/jit-vector-add", "source"),
			kernels: []kernel{
				{entry: "add", block: 256, launcher: exNVIDIA + "/jit-vector-add/main.go run"},
			},
		},
		{
			// compileKernels, laya-infer/kernels.go:106. GELU is resolved
			// (kernels.go:78) but no code launches it.
			name:   "laya-infer/forward",
			archs:  allArchs,
			flags:  std17,
			source: readFile(exNVIDIA + "/laya-infer/forward.cu"),
			kernels: func() []kernel {
				at := exNVIDIA + "/laya-infer/forward.go (*model).launch"
				ks := []kernel{
					{entry: "SplitQKVRope", block: 64, launcher: at},        // forward.go:542
					{entry: "SplitQKVRopeHalf", block: 64, launcher: at},    // forward.go:542
					{entry: "FlashAttention", block: 128, launcher: at},     // forward.go:550
					{entry: "FlashAttentionHalf", block: 128, launcher: at}, // forward.go:550
					{entry: "GELU", launcher: "none: resolved by " + exNVIDIA + "/laya-infer/kernels.go loadKernels, never launched"},
				}
				// Every other launch is 256 threads (forward.go:518-715).
				for _, e := range []string{"LayerNorm", "LayerNormHalf", "ToHalf", "Embed", "EmbedHalf", "AttnSoftmax",
					"AddResidual", "AddBias", "AddBiasHalf", "AddTypeEmb", "GeGLU", "GeGLUHalf", "ReLU", "ReLUHalf", "GatherRows"} {
					ks = append(ks, kernel{entry: e, block: 256, launcher: at})
				}
				return ks
			}(),
		},
		{
			// run, simple-addition/main.go:148: NVRTC to
			// compute_<major><minor> PTX, which the driver loads.
			name:   "simple-addition/vectoradd",
			archs:  allArchs,
			flags:  std17,
			source: exConst(exNVIDIA+"/simple-addition", "kernelSource"),
			kernels: []kernel{
				{entry: "VectorAdd", block: 128, launcher: exNVIDIA + "/simple-addition/main.go run"}, // threadsPerBlock
			},
		},
		{
			// stream, gpustream/main.go:93.
			name:   "faultbench/gpustream",
			archs:  allArchs,
			flags:  std17,
			source: exConst("examples/internal/faultbench/cmd/gpustream", "streamCUDA"),
			kernels: []kernel{
				{entry: "Stream", block: 256, launcher: "examples/internal/faultbench/cmd/gpustream/main.go stream"},
			},
		},
	}
}

var exampleSmallSites = map[string]site{
	exLlama + "/cudagraph_cuda.go":                       {n: 3, units: []string{"ex-llama-infer/decode-graph-pos"}},
	exLlama + "/forward.cu":                              {n: 10, units: []string{"ex-llama-infer/forward"}},
	exLlama + "/fp8_kv.go":                               {n: 2, units: []string{"ex-llama-infer/fp8-kv"}},
	exLlama + "/megakernel_decode_source.go":             {n: 1, units: []string{"ex-llama-infer/serve-megakernel"}},
	exLlama + "/serve.cu":                                {n: 13, units: []string{"ex-llama-infer/serve", "ex-llama-infer/serve-iket", "ex-llama-infer/serve-iket-nosub", "ex-llama-infer/serve-pdl"}},
	exLlama + "/serve_fault.go":                          {n: 1, skip: "not a kernel: the one __global__ is in the signature pattern serveFaultSource searches serve.cu for (serve_fault.go:74), not a definition"},
	exLlama + "/serve_flight_delay.go":                   {n: 1, units: []string{"ex-llama-infer/flight-delay"}},
	exLlama + "/serve_iket.go":                           {n: 3, units: []string{"ex-llama-infer/serve-gemm-ts", "ex-llama-infer/serve-ts-stamp"}},
	exLlama + "/serve_prefix_cache_cuda.go":              {n: 1, units: []string{"ex-llama-infer/prefix-copy"}},
	exNVIDIA + "/egraph-fusion/benchmark.go":             {n: 7, units: []string{"egraph-fusion/bench"}},
	exNVIDIA + "/features/main.go":                       {n: 1, units: []string{"features/noop"}},
	exNVIDIA + "/jit-vector-add/main.go":                 {n: 1, units: []string{"jit-vector-add/add"}},
	exNVIDIA + "/laya-infer/forward.cu":                  {n: 20, units: []string{"laya-infer/forward"}},
	exNVIDIA + "/qwen-egraph-infer/egraph_opt.go":        {n: 10, units: []string{"qwen-egraph-infer/fused", "qwen-egraph-infer/unfused"}},
	exNVIDIA + "/simple-addition/main.go":                {n: 1, units: []string{"simple-addition/vectoradd"}},
	"examples/internal/faultbench/cmd/gpustream/main.go": {n: 1, units: []string{"faultbench/gpustream"}},
	"examples/internal/ropecheck/ropecheck.go": {n: 1, skip: "host-only: ropecheck is compiled by a host C++ compiler and run on the CPU under " +
		"cudahostemu.Run (ropecheck.go:71-86); no code compiles it for a device"},
}
