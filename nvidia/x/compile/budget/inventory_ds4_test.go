package budget

import (
	"fmt"
	"go/ast"
	"go/build"
	"go/constant"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// ds4 is the ds4-min example, package main of the examples module. Its
// CUDA sources are .cu files the linux build embeds and compiles with
// nvrtcx.Compile when a model loads. The test reads the files, the file
// list and the launch constants from the package, without importing it.
const ds4 = "examples/ds4-min"

// ds4File returns a source for the file name in ds4.
func ds4File(name string) func() (string, error) {
	return readFile(ds4 + "/" + name)
}

// ds4Launch names a launcher in ds4.
func ds4Launch(file, fn string) string {
	return ds4 + "/" + file + " " + fn
}

// ds4Join returns a source joining the sources with no separator, as Go's
// + does (cuda_streaming_experts_linux.go:50).
func ds4Join(srcs ...func() (string, error)) func() (string, error) {
	return func() (string, error) {
		var b strings.Builder
		for _, s := range srcs {
			text, err := s()
			if err != nil {
				return "", err
			}
			b.WriteString(text)
		}
		return b.String(), nil
	}
}

// ds4MathSource returns the text NVRTC compiles for the math module,
// cudaMathCompilationSource (cuda_runtime_linux.go:83): an #include of
// cudaSourceRoot+name for each of cudaMathFiles.
func ds4MathSource() (string, error) {
	files, err := ds4Package.strings("cudaMathFiles")
	if err != nil {
		return "", err
	}
	var b strings.Builder
	for _, name := range files {
		fmt.Fprintf(&b, "#include %q\n", ds4Package.str("cudaSourceRoot")+name)
	}
	return b.String(), nil
}

// ds4MathHeaders returns the headers of the math module,
// cudaMathHeaderOptions (cuda_runtime_linux.go:92): each of cudaMathFiles
// under cudaSourceRoot+name.
func ds4MathHeaders() (map[string]string, error) {
	files, err := ds4Package.strings("cudaMathFiles")
	if err != nil {
		return nil, err
	}
	hs := make(map[string]string)
	for _, name := range files {
		data, err := ds4File(name)()
		if err != nil {
			return nil, err
		}
		hs[ds4Package.str("cudaSourceRoot")+name] = data
	}
	return hs, nil
}

// ds4Package holds the package-level constants and string-array variables
// of ds4's non-test Go files for GOOS=linux, evaluated once.
var ds4Package = &goPackage{dir: ds4, goos: "linux"}

// A goPackage evaluates constants and string-array literals of a package
// the test cannot import.
type goPackage struct {
	dir, goos string

	once   sync.Once
	err    error
	consts map[string]constant.Value
	arrays map[string][]string
}

func (p *goPackage) load() error {
	p.once.Do(func() {
		fset := token.NewFileSet()
		dir := filepath.Join(root, p.dir)
		entries, err := os.ReadDir(dir)
		if err != nil {
			p.err = err
			return
		}
		ctxt := build.Default
		ctxt.GOOS = p.goos
		var files []*ast.File
		for _, e := range entries {
			n := e.Name()
			if ok, err := ctxt.MatchFile(dir, n); err != nil || !ok || strings.HasSuffix(n, "_test.go") {
				continue
			}
			f, err := parser.ParseFile(fset, filepath.Join(root, p.dir, n), nil, parser.SkipObjectResolution)
			if err != nil {
				p.err = err
				return
			}
			files = append(files, f)
		}
		conf := types.Config{Importer: nil, Error: func(error) {}}
		info := &types.Info{Defs: make(map[*ast.Ident]types.Object)}
		conf.Check(p.dir, fset, files, info)
		p.consts = make(map[string]constant.Value)
		for id, obj := range info.Defs {
			if c, ok := obj.(*types.Const); ok && obj.Parent() != nil && obj.Parent().Parent() == types.Universe {
				p.consts[id.Name] = c.Val()
			}
		}
		p.arrays = make(map[string][]string)
		for _, f := range files {
			for _, d := range f.Decls {
				g, ok := d.(*ast.GenDecl)
				if !ok || g.Tok != token.VAR {
					continue
				}
				for _, s := range g.Specs {
					vs := s.(*ast.ValueSpec)
					if len(vs.Names) != 1 || len(vs.Values) != 1 {
						continue
					}
					lit, ok := vs.Values[0].(*ast.CompositeLit)
					if !ok {
						continue
					}
					var elts []string
					for _, e := range lit.Elts {
						bl, ok := e.(*ast.BasicLit)
						if !ok || bl.Kind != token.STRING {
							elts = nil
							break
						}
						v, err := strconv.Unquote(bl.Value)
						if err != nil {
							elts = nil
							break
						}
						elts = append(elts, v)
					}
					if elts != nil {
						p.arrays[vs.Names[0].Name] = elts
					}
				}
			}
		}
	})
	return p.err
}

// strings returns the string elements of the package-level variable name,
// a composite literal of string literals.
func (p *goPackage) strings(name string) ([]string, error) {
	if err := p.load(); err != nil {
		return nil, err
	}
	v, ok := p.arrays[name]
	if !ok {
		return nil, fmt.Errorf("no string array %s in %s", name, p.dir)
	}
	return v, nil
}

// str returns the value of the string constant name, panicking as int
// does.
func (p *goPackage) str(name string) string {
	if err := p.load(); err != nil {
		panic(fmt.Sprintf("%s: %v", p.dir, err))
	}
	if v, ok := p.consts[name]; ok && v.Kind() == constant.String {
		return constant.StringVal(v)
	}
	panic(fmt.Sprintf("no string constant %s in %s", name, p.dir))
}

// int returns the value of the integer constant name. The inventory is
// built without a testing.T, so a constant the package no longer declares
// panics, naming it.
func (p *goPackage) int(name string) int {
	if err := p.load(); err != nil {
		panic(fmt.Sprintf("%s: %v", p.dir, err))
	}
	v, ok := p.consts[name]
	if ok {
		if n, exact := constant.Int64Val(v); exact {
			return int(n)
		}
	}
	panic(fmt.Sprintf("no integer constant %s in %s", name, p.dir))
}

// ds4Request is the dynamic shared memory the launches of kernel in
// function fn, in file of ds4, request: value if the request is the text
// want (goPackage.request).
func ds4Request(file, fn, kernel, want string, value int) int {
	return ds4Package.request(file, fn, kernel, want, value)
}

// ds4PlainArchs are the targets of the math and Q8_0 quantizer modules.
// loadMathKernels and loadQ80Quantizer pass --gpu-architecture=sm_%d%d
// (cuda_runtime_linux.go:109, cuda_q80_linux.go:290) for the device's
// compute capability, without the "a" that nvrtcx.NativeTarget adds.
var ds4PlainArchs = []string{"sm_90", "sm_100", "sm_121"}

// ds4ProbeKernels are cuda_probe.cu's kernels. The math module, the probe
// module and the streaming-experts module all compile the file; each
// kernel is looked up from one of them, and the row names that launch.
func ds4ProbeKernels() []kernel {
	c := ds4Package.int
	rt := func(fn string) string { return ds4Launch("cuda_runtime_linux.go", fn) }
	return []kernel{
		{entry: "ds4_probe", block: 1, launcher: rt("cudaFoundation.probe")},
		{entry: "ds4_read_u16", block: 1, launcher: rt("cudaFoundation.probeModel")},
		{entry: "ds4_read_u8", launcher: "none: launched only by cuda_runtime_linux_test.go"},
		// Also q80Matvec and q80Row, which launch it at 256 too.
		{entry: "ds4_q8_0_matvec", block: 256, launcher: rt("cudaFoundation.encodeQ80MatvecReduction")},
		{entry: "ds4_q8_0_matvec_one_barrier", block: 256, launcher: rt("cudaFoundation.encodeQ80MatvecReduction")},
		// 128, 256 or 1024 threads by row width.
		{entry: "ds4_rms", block: 1024, launcher: rt("cudaFoundation.encodeRMS")},
		{entry: "ds4_rms_pair", block: 1024, launcher: rt("cudaFoundation.encodeRMSPair")},
		{entry: "ds4_f16_matvec", block: 256, launcher: rt("cudaFoundation.encodeF16Matvec")},
		// Also encodeOutputTransform, at 256.
		{entry: "ds4_hc_pre", block: 256, launcher: rt("cudaFoundation.encodeHCPrePrecision")},
		{entry: "ds4_hc_post", block: 256, launcher: rt("cudaFoundation.encodeHCPostPrecision")},
		{entry: "ds4_get_row_f16", block: 256, launcher: rt("cudaFoundation.encodeEmbeddingRow")},
		{entry: "ds4_get_rows_f16", block: 256, launcher: rt("cudaFoundation.encodeEmbeddingRows")},
		{entry: "ds4_rope_attention_raw", block: 64, launcher: rt("cudaFoundation.encodeRawAttention")},
		{entry: "ds4_raw_attention_prepare", block: 512, launcher: rt("cudaFoundation.encodeRawAttention")},
		// The launcher requests 4 bytes per raw-cache row, and the raw
		// cache holds min(context, cudaRawCap) rows (cuda_session_linux.go:423).
		{entry: "ds4_raw_attention_eval", block: 512, smem: ds4Request("cuda_runtime_linux.go", "cudaFoundation.encodeRawAttention", "r.rawAttentionEvalFn", "shmem", 4*c("cudaRawCap")), declared: 4 * c("cudaRawCap"), launcher: rt("cudaFoundation.encodeRawAttention")},
		{entry: "ds4_router_hash", block: 256, launcher: rt("cudaFoundation.encodeRouterHash")},
		{entry: "ds4_router_biased", block: 256, launcher: rt("cudaFoundation.encodeRouterBiased")},
		{entry: "ds4_router_hash_batch", block: 1, launcher: rt("cudaFoundation.encodeRouterHashBatch")},
		{entry: "ds4_router_biased_batch", block: 256, launcher: rt("cudaFoundation.encodeRouterBiasedBatch")},
		{entry: "ds4_swiglu", block: 256, launcher: rt("cudaFoundation.encodeSwiGLUSlots")},
		{entry: "ds4_sum_vectors", block: 256, launcher: rt("cudaFoundation.encodeSumVectors")},
		{entry: "ds4_sum_routed_shared", block: 256, launcher: rt("cudaFoundation.encodeSumRoutedShared")},
		{entry: "ds4_sum_routed_shared_batch", block: 256, launcher: rt("cudaFoundation.encodeSumRoutedSharedBatch")},
		{entry: "ds4_argmax_f32_stage1", block: 256, launcher: rt("cudaFoundation.encodeArgmaxF32")},
		{entry: "ds4_argmax_f32_stage2", block: 256, launcher: rt("cudaFoundation.encodeArgmaxF32")},
	}
}

// ds4ExpertKernels are cuda_experts.cu's kernels, which the math and
// streaming-experts modules compile and the math module's launchers run.
func ds4ExpertKernels() []kernel {
	at := func(fn string) string { return ds4Launch("cuda_experts_linux.go", fn) }
	return []kernel{
		{entry: "ds4_iq2_xxs_pair_selected_f32", block: 256, launcher: at("cudaFoundation.encodeMatvecIQ2Selected")},
		{entry: "ds4_q2_k_selected_f32", block: 256, launcher: at("cudaFoundation.encodeMatvecQ2KSelected")},
		{entry: "ds4_quant_q8_k", block: 256, launcher: at("cudaFoundation.encodeQuantQ8K")},
		{entry: "ds4_iq2_xxs_pair_selected_q8_k", block: 256, launcher: at("cudaFoundation.encodeMatvecIQ2SelectedQ8K")},
		{entry: "ds4_q2_k_selected_q8_k", block: 256, launcher: at("cudaFoundation.encodeMatvecQ2KSelectedQ8K")},
	}
}

// ds4MathKernels are the kernels of the math module that the files after
// cuda_probe.cu and cuda_experts.cu in cudaMathFiles declare.
func ds4MathKernels() []kernel {
	c := ds4Package.int
	at := func(file string) func(string) string {
		return func(fn string) string { return ds4Launch(file, fn) }
	}
	q4 := at("cuda_experts_q4_linux.go")
	q4b := at("cuda_experts_q4_batch_linux.go")
	cmp := at("cuda_compressed_linux.go")
	q80 := at("cuda_q80_linux.go")
	q81 := at("cuda_q81_linux.go")
	rt := at("cuda_runtime_linux.go")
	f16 := at("cuda_f16_default_linux.go")
	xq81 := at("cuda_experts_q81_linux.go")
	hc := at("cuda_hc_linux.go")
	gat := at("cuda_experts_gather_linux.go")
	d2r := at("cuda_moe_d2r_linux.go")
	hmma := at("cuda_attention_hmma_linux.go")
	dense := at("cuda_dense_d2r_linux.go")
	// Each request is read from its launch (ds4Request).
	req := ds4Request
	const cmpFile, denseFile = "cuda_compressed_linux.go", "cuda_dense_d2r_linux.go"

	// The score tile is DS4_SCORE_TILE_ROWS key rows of
	// DS4_SCORE_TILE_STRIDE floats and DS4_SCORE_TILE_HEADS query rows of
	// DS4_SCORE_TILE_QSTRIDE halves (cuda_compressed.cu:784-799), as
	// cudaScoreTileShared spells it. loadMathKernels raises the finalize
	// kernels' ceiling to that size (cuda_runtime_linux.go:1466-1481),
	// ignoring the error; their launchers request 4 bytes per score, times
	// cudaFinalizeHeadsPerBlock for the single-token kernel, so a launch
	// past the ceiling fails. The rows record the ceiling.
	tile := c("cudaScoreTileShared")
	// The batched tile is DS4_SCORE_TILE_HEADS query rows and 32 key rows,
	// all of DS4_SCORE_TILE_STRIDE floats (cuda_compressed.cu:1273-1276);
	// 32 is the kernel's own literal (g_base, sh_add). sh_add is static.
	d := ds4Define("cuda_compressed.cu")
	tileBatch := (d("DS4_SCORE_TILE_HEADS") + 32) * d("DS4_SCORE_TILE_STRIDE") * 4
	// ds4_attention_mixed_fused's launcher requests 4 bytes per score with
	// no attribute raised, so the driver refuses a launch above 48 KiB. It
	// runs only when the tile kernels are absent, which loadMathKernels
	// never leaves them.
	const fusedMax = 48 << 10
	// kDqSmemTotalBytes, cuda_dense_d2r.cu:29-37: three stages of 128
	// weight rows and 128 activation rows of 80 bytes, 128 activation
	// scales of 16 bytes and 128 weight scales of 4.
	const denseD2R = 3 * (128*80 + 128*80 + 128*16 + 128*4)
	// The token-tile layout, cuda_attention_hmma.cu:901-917: two KV ring
	// planes of kTTStageRows*64*16 bytes, two probability tiles of
	// kTTM*kProbStride halves, kTTM*kTTStageRows float4 of scores, four
	// kTTM float arrays and kTTRecordRingPlanes*kTTStageRows int2 records,
	// each 16-byte aligned.
	const tokentile = 2*32*64*16 + 2*32*40*2 + 32*32*16 + 4*32*4 + 4*32*8

	return []kernel{
		{entry: "ds4_q4_k_selected_q8_k", block: 256, launcher: q4("cudaFoundation.encodeMatvecQ4KSelectedQ8K")},

		{entry: "ds4_q4_k_pair_selected_q8_k_gather", block: 256, launcher: q4b("cudaFoundation.encodeQ4KPairGather")},
		{entry: "ds4_q4_k_selected_q8_k_gather", block: 256, launcher: q4b("cudaFoundation.encodeQ4KDownGather")},

		{entry: "ds4_fill_u32", block: 256, launcher: cmp("cudaFoundation.encodeFillU32")},
		{entry: "ds4_kv_rms_ordered", block: 512, launcher: cmp("cudaFoundation.encodeKVNormOrdered")},
		// head is 512 threads for attention and 128 for the indexer.
		{entry: "ds4_compressor_pool", block: 512, launcher: cmp("cudaFoundation.encodeCompressor")},
		{entry: "ds4_compressor_pool_batch", block: 512, launcher: cmp("cudaFoundation.encodeCompressorBatch")},
		{entry: "ds4_compressor_state_batch", block: 256, launcher: cmp("cudaFoundation.encodeCompressorBatch")},
		{entry: "ds4_compressor_attention", block: 512, launcher: cmp("cudaFoundation.encodeCompressor")},
		{entry: "ds4_compressor_attention_batch", block: 512, launcher: cmp("cudaFoundation.encodeCompressorBatch")},
		{entry: "ds4_compressor_indexer", block: 128, launcher: cmp("cudaFoundation.encodeCompressor")},
		{entry: "ds4_compressor_indexer_batch", block: 128, launcher: cmp("cudaFoundation.encodeCompressorBatch")},
		{entry: "ds4_indexer_query", block: 128, launcher: cmp("cudaFoundation.encodeIndexer")},
		{entry: "ds4_indexer_score", block: 32 * c("cudaIndexRowsPerBlock"), launcher: cmp("cudaFoundation.encodeIndexer")},
		{entry: "ds4_indexer_select", block: c("cudaSelectBlock"), launcher: cmp("cudaFoundation.encodeIndexer")},
		{entry: "ds4_attention_mixed", block: 64, launcher: cmp("cudaFoundation.encodeMixedAttention")},
		{entry: "ds4_attention_mixed_prepare", block: 64, launcher: cmp("cudaFoundation.encodeMixedAttentionParallel")},
		{entry: "ds4_attention_mixed_scores", block: 64, launcher: cmp("cudaFoundation.encodeMixedAttentionParallel")},
		{entry: "ds4_attention_mixed_normalize", block: 64, launcher: cmp("cudaFoundation.encodeMixedAttentionParallel")},
		{entry: "ds4_attention_mixed_values", block: 256, launcher: cmp("cudaFoundation.encodeMixedAttentionParallel")},
		{entry: "ds4_attention_mixed_fused", block: 256, smem: req(cmpFile, "cudaFoundation.encodeMixedAttentionParallel", "r.mixedAttentionFusedFn", "shmem", fusedMax), declared: fusedMax, launcher: cmp("cudaFoundation.encodeMixedAttentionParallel")},
		{entry: "ds4_attention_mixed_scores_tile", block: 256, smem: req(cmpFile, "cudaFoundation.encodeMixedAttentionParallel", "r.mixedAttentionTileScoresFn", "cudaScoreTileShared", tile), declared: 16*513*4 + 16*512*2, launcher: cmp("cudaFoundation.encodeMixedAttentionParallel")},
		{entry: "ds4_attention_mixed_finalize", block: c("cudaFinalizeThreads"), smem: req(cmpFile, "cudaFoundation.encodeMixedAttentionParallel", "r.mixedAttentionFinalizeFn", "shmemFinal", tile), declared: tile, launcher: cmp("cudaFoundation.encodeMixedAttentionParallel")},
		{entry: "ds4_attention_mixed_prepare_batch", block: 64, launcher: cmp("cudaFoundation.mixedAttentionPrepareBatch")},
		{entry: "ds4_attention_mixed_prepare_kv_batch", block: 64, launcher: cmp("cudaFoundation.mixedAttentionPrepareKVBatch")},
		{entry: "ds4_head_rms_rope_batch", block: 256, launcher: cmp("cudaFoundation.headRMSRoPEBatch")},
		// The launcher requests cudaScoreTileBatchShared, and
		// loadMathKernels raises the ceiling to that.
		{entry: "ds4_attention_mixed_scores_tile_batch", block: 512, smem: req(cmpFile, "cudaFoundation.mixedAttentionTileScoresBatch", "r.mixedAttentionTileScoresBatchFn", "cudaScoreTileBatchShared", c("cudaScoreTileBatchShared")), declared: tileBatch, launcher: cmp("cudaFoundation.mixedAttentionTileScoresBatch")},
		{entry: "ds4_attention_mixed_finalize_batch", block: 512, smem: req(cmpFile, "cudaFoundation.mixedAttentionFinalizeBatch", "r.mixedAttentionFinalizeBatchFn", "shmemFinal", tile), declared: tile, launcher: cmp("cudaFoundation.mixedAttentionFinalizeBatch")},
		{entry: "ds4_attention_mixed_commit_raw", block: 64, launcher: cmp("cudaFoundation.mixedAttentionCommitRaw")},

		{entry: "ds4_q8_0_matvec_quantized", block: 256, launcher: q80("cudaFoundation.encodeQ80MatvecQuantized")},
		{entry: "ds4_q8_0_matvec_quantized_aligned", block: 256, launcher: q80("cudaFoundation.encodeQ80MatvecQuantizedAligned")},
		{entry: "ds4_q8_0_matvec_quantized_aligned_hc_expand", block: 256, launcher: q80("cudaFoundation.encodeQ80MatvecQuantizedAlignedHCExpand")},
		{entry: "ds4_q8_0_matvec_quantized_aligned_routed_hc_expand", block: 256, launcher: q80("cudaFoundation.encodeQ80MatvecQuantizedAlignedRoutedHCExpand")},
		{entry: "ds4_q8_0_matvec_quantized_blockdiag_aligned", block: 256, launcher: q80("cudaFoundation.encodeQ80MatvecQuantizedBlockDiagAligned")},
		{entry: "ds4_q8_0_matvec_quantized_batch", block: 256, launcher: q80("cudaFoundation.encodeQ80MatvecQuantizedBatch")},
		{entry: "ds4_q8_0_matvec_quantized_small", block: 256, launcher: q80("cudaFoundation.encodeQ80MatvecQuantizedBatch")},
		{entry: "ds4_q8_0_matvec_quantized_blockdiag", block: 256, launcher: q80("cudaFoundation.encodeQ80MatvecQuantizedBlockDiag")},
		{entry: "ds4_q8_0_matvec_quantized_blockdiag_batch", block: 256, launcher: q80("cudaFoundation.encodeQ80MatvecQuantizedBlockDiagBatch")},
		{entry: "ds4_swiglu_quant_q8_0", block: 256, launcher: rt("cudaFoundation.encodeSwiGLUQuantQ80")},

		{entry: "ds4_quant_q8_1", block: 32, launcher: q81("cudaFoundation.encodeQuantQ81")},
		{entry: "ds4_quant_q8_1_batch", block: 32, launcher: q81("cudaFoundation.encodeQuantQ81Batch")},
		{entry: "ds4_q8_0_matvec_q8_1", block: 256, launcher: q81("cudaFoundation.encodeQ80MatvecQ81")},
		{entry: "ds4_q8_0_matvec_q8_1_aligned", block: 256, launcher: q81("cudaFoundation.encodeQ80MatvecQ81Aligned")},
		{entry: "ds4_q8_0_matvec_q8_1_aligned_grouped", block: 256, launcher: ds4Launch("cuda_exact_grouped_linux.go", "cudaRuntime.encodeExactGroupedQ81")},
		{entry: "ds4_q8_0_matvec_q8_1_batch", block: 256, launcher: q81("cudaFoundation.encodeQ80MatvecQ81Batch")},
		{entry: "ds4_swiglu_quant_q8_1", block: 32, launcher: rt("cudaFoundation.encodeSwiGLUQuantQ81")},

		{entry: "ds4_f16_matvec_half_input", block: 256, launcher: f16("cudaFoundation.encodeF16MatvecDefault")},
		{entry: "ds4_f16_pair_ordered_chunks", block: 32, launcher: f16("cudaFoundation.encodeF16PairOrdered")},
		{entry: "ds4_f32_to_f16", block: 256, launcher: f16("cudaRuntime.narrowActivations")},
		{entry: "ds4_f16_pair_ordered_chunks_batch", block: 256, launcher: f16("cudaFoundation.encodeF16PairOrderedBatch")},
		{entry: "ds4_f16_matvec_half_input_batch", block: 256, launcher: f16("cudaFoundation.encodeF16MatvecDefaultBatch")},

		{entry: "ds4_iq2_xxs_pair_selected_q8_1", block: 32 * c("cudaExpertWarps"), launcher: xq81("cudaFoundation.encodeMatvecIQ2SelectedQ81")},
		{entry: "ds4_iq2_xxs_pair_selected_q8_1_scalar", block: 32 * c("cudaExpertWarps"), launcher: xq81("cudaFoundation.encodeMatvecIQ2SelectedQ81Scalar")},
		{entry: "ds4_q2_k_selected_q8_1", block: 32 * c("cudaExpertWarps"), launcher: xq81("cudaFoundation.encodeMatvecQ2KSelectedQ81")},
		{entry: "ds4_q2_k_selected_q8_1_scalar", block: 32 * c("cudaExpertWarps"), launcher: xq81("cudaFoundation.encodeMatvecQ2KSelectedQ81Scalar")},
		{entry: "ds4_iq2_xxs_pair_selected_q8_1_aligned", block: 32 * c("cudaExpertWarps"), launcher: xq81("cudaFoundation.encodeMatvecIQ2SelectedQ81Aligned")},
		{entry: "ds4_iq2_xxs_pair_swiglu_q8_1_aligned", block: 256, launcher: xq81("cudaFoundation.encodeMatvecIQ2SelectedSwiGLUQ81Aligned")},
		{entry: "ds4_q2_k_selected_q8_1_aligned", block: 32 * c("cudaExpertWarps"), launcher: xq81("cudaFoundation.encodeMatvecQ2KSelectedQ81Aligned")},

		{entry: "ds4_hc_half_input", block: 256, launcher: hc("cudaHC.project")},
		{entry: "ds4_hc_cached_split", block: 32, launcher: hc("cudaHC.pre")},
		{entry: "ds4_hc_cached_collapse", block: 256, launcher: hc("cudaHC.pre")},
		{entry: "ds4_hc_split_collapse_rms_q8_1", block: 1024, launcher: hc("cudaHC.preQ81")},
		{entry: "ds4_hc_cached_expand", block: 256, launcher: hc("cudaHC.post")},
		{entry: "ds4_hc_rms_half_batch", block: 1024, launcher: hc("cudaHCBatch.pre")},
		{entry: "ds4_hc_cached_split_batch", block: 32, launcher: hc("cudaHCBatch.pre")},
		{entry: "ds4_hc_cached_collapse_batch", block: 256, launcher: hc("cudaHCBatch.pre")},
		{entry: "ds4_hc_cached_split_collapse_batch", launcher: "none: compiled into the math module, looked up by no code in the tree"},
		{entry: "ds4_hc_cached_expand_batch", block: 256, launcher: hc("cudaHCBatch.post")},
		{entry: "ds4_hc_norm_batch", block: 1024, launcher: hc("cudaHCBatch.pre")},

		{entry: "ds4_moe_group_count", block: 256, launcher: gat("cudaFoundation.encodeMoEGroupCSR")},
		{entry: "ds4_moe_group_prefix", block: 1, launcher: gat("cudaFoundation.encodeMoEGroupCSR")},
		{entry: "ds4_moe_group_fill", block: 256, launcher: gat("cudaFoundation.encodeMoEGroupCSR")},
		{entry: "ds4_moe_ids_helper", block: 32, launcher: gat("cudaFoundation.encodeMoEIDsHelper")},
		{entry: "ds4_iq2_xxs_pair_selected_q8_1_gather", block: 32 * c("cudaExpertGatherWarps"), launcher: gat("cudaFoundation.encodeMatvecIQ2SelectedQ81Gather")},
		{entry: "ds4_q2_k_selected_q8_1_gather", block: 32 * c("cudaExpertGatherWarps"), launcher: gat("cudaFoundation.encodeMatvecQ2KSelectedQ81Gather")},

		{entry: "ds4_repack_iq2_xxs_aligned", block: 256, launcher: d2r("cudaFoundation.repackIQ2")},
		{entry: "ds4_repack_q2_k_aligned", block: 256, launcher: d2r("cudaFoundation.repackQ2K")},
		{entry: "ds4_d2r_build_worklist_32", block: 256, launcher: d2r("cudaFoundation.encodeD2RBuildWorklist32")},
		{entry: "ds4_d2r_build_worklist_64", block: 256, launcher: d2r("cudaFoundation.encodeD2RBuildWorklist64")},
		{entry: "ds4_gateup_iq2_swiglu_q8_d2r", block: 32 * 8, launcher: d2r("cudaFoundation.encodeGateUpD2R")},
		{entry: "ds4_gateup_iq2_swiglu_q8_d2r_mid", block: 32 * 8, launcher: d2r("cudaFoundation.encodeGateUpD2RMid")},
		{entry: "ds4_down_q2k_d2r", block: 32 * 8, launcher: d2r("cudaFoundation.encodeDownD2R")},
		{entry: "ds4_quantize_mmq_q8_1", block: 32, launcher: d2r("cudaFoundation.encodeQuantMMQ")},
		{entry: "ds4_quantize_mmq_q8_1_blocks", block: 32, launcher: d2r("cudaFoundation.encodeQuantMMQBlocks")},
		{entry: "ds4_d2r_make_ids_src", block: 256, launcher: d2r("cudaFoundation.encodeD2RMakeIdsSrc")},
		// The __global__ templates the wrappers above call without a
		// launch configuration, which NVRTC accepts and compiles as a
		// call; each instantiation is an entry function too, which no
		// code looks up.
		{entry: d2rWorklist32, launcher: ds4Template("ds4_d2r_build_worklist_32", 2806)},
		{entry: d2rWorklist64, launcher: ds4Template("ds4_d2r_build_worklist_64", 2814)},
		{entry: d2rGateUp, launcher: ds4Template("ds4_gateup_iq2_swiglu_q8_d2r", 2830)},
		{entry: d2rGateUpMid, launcher: ds4Template("ds4_gateup_iq2_swiglu_q8_d2r_mid", 2850)},
		{entry: d2rDown, launcher: ds4Template("ds4_down_q2k_d2r", 2865)},
		{entry: d2rPair, launcher: "none: a __global__ function (cuda_moe_d2r.cu:2403) with C++ linkage that nothing calls, launches or looks up"},

		{entry: "ds4_attention_tokentile_dense_build", block: c("tokentileThreads"), launcher: hmma("cudaFoundation.encodeTokentileDenseBuild")},
		// loadMathKernels raises its ceiling to 65540 bytes
		// (cuda_runtime_linux.go:1484), but nothing launches it.
		{entry: "ds4_attention_tokentile_union_build", launcher: "none: compiled into the math module and looked up by loadMathKernels, launched by no code in the tree"},
		{entry: "ds4_attention_tokentile_raw_mirror", block: 256, launcher: hmma("cudaFoundation.encodeTokentileRawMirror")},
		{entry: "ds4_attention_tokentile_comp_mirror", block: 256, launcher: hmma("cudaFoundation.encodeTokentileCompMirror")},
		{entry: "ds4_attention_tokentile_hmma", block: c("tokentileThreads"), smem: req("cuda_attention_hmma_linux.go", "cudaFoundation.encodeTokentileHMMA", "r.tokentileHMMAFn", "tokentileSmemBudget", c("tokentileSmemBudget")), declared: tokentile, launcher: hmma("cudaFoundation.encodeTokentileHMMA")},

		// The launchers request their own const smem
		// (cuda_dense_d2r_linux.go:85, 136) for a 32x16 block.
		{entry: "ds4_dense_q8_d2r", block: 32 * 16, smem: req(denseFile, "cudaFoundation.encodeDenseQ8D2R", "r.denseQ8D2RFn", "smem", ds4Package.localInt(denseFile, "cudaFoundation.encodeDenseQ8D2R", "smem")), declared: denseD2R, launcher: dense("cudaFoundation.encodeDenseQ8D2R")},
		{entry: "ds4_dense_q8_d2r_blockdiag", block: 32 * 16, smem: req(denseFile, "cudaFoundation.encodeDenseQ8D2RBlockDiag", "r.denseQ8D2RBlockDiagFn", "smem", ds4Package.localInt(denseFile, "cudaFoundation.encodeDenseQ8D2RBlockDiag", "smem")), declared: denseD2R, launcher: dense("cudaFoundation.encodeDenseQ8D2RBlockDiag")},
		{entry: "ds4_repack_q8_0_aligned", block: 256, launcher: dense("cudaFoundation.repackQ80")},
	}
}

// The mangled entry functions of cuda_moe_d2r.cu's __global__ templates
// and its one C++-linkage kernel.
const (
	d2rWorklist32 = "_Z25d2r_build_worklist_kernelILi32EEvPKiPiS2_i"
	d2rWorklist64 = "_Z25d2r_build_worklist_kernelILi64EEvPKiPiS2_i"
	d2rGateUp     = "_Z31gateup_iq2_swiglu_q8_d2r_kernelILi32ELi32ELb0EEvPKvS1_PK14block_q8_1_mmqPKiS6_S6_PKfS6_S6_PS2_iiiiifPf"
	d2rGateUpMid  = "_Z31gateup_iq2_swiglu_q8_d2r_kernelILi32ELi32ELb1EEvPKvS1_PK14block_q8_1_mmqPKiS6_S6_PKfS6_S6_PS2_iiiiifPf"
	d2rDown       = "_Z19down_q2k_d2r_kernelILi64ELi64EEvPKvPK14block_q8_1_mmqPKiS6_S6_S6_Pfiiii"
	d2rPair       = "_Z26gateup_iq2_d2r_pair_kernelPKvS0_PK14block_q8_1_mmqPKiS5_S5_S5_PfS6_iiii"
)

// ds4Template is the launcher of a __global__ template instantiated only
// by its call from the wrapper at cuda_moe_d2r.cu:line.
func ds4Template(wrapper string, line int) string {
	return fmt.Sprintf("none: a __global__ template instantiated by its call from %s (cuda_moe_d2r.cu:%d); no code looks it up", wrapper, line)
}

// ds4MathExceptions are the math module's register-cap spills. Each
// function is declared __launch_bounds__(kThreads, 2) (cuda_moe_d2r.cu:2208,
// 2268, 2403, 2532, 2817, 2836), which caps it at 65536/(256*2) = 128
// registers, or __launch_bounds__(512, 1) (cuda_attention_hmma.cu:866),
// 65536/512 = 128, and ptxas uses all 128 on every target where it spills.
// The SASS (nvdisasm -g) shows STL and LDL of live values spread over the
// kernel body, not a runtime-indexed array: ds4_down_q2k_d2r, the same
// body as down_q2k_d2r_kernel<64, 64> without the bound, uses 154, 145 and
// 107 registers on sm_90, sm_100 and sm_121 and spills nothing.
func ds4MathExceptions() map[string]exception {
	gateup := "register cap: __launch_bounds__(kThreads, 2) caps it at 128 registers, all used; " +
		"STL/LDL at the acc[nf][] accumulator updates (cuda_moe_d2r.cu:1143-1150), the MMA fragment index math (:53, :71) " +
		"and the cp.async wait (:1402); known, not fixed in this lane"
	pair := "register cap: __launch_bounds__(kThreads, 2) (cuda_moe_d2r.cu:2403) caps it at 128 registers, all used; " +
		"STL/LDL at the acc[nf][] accumulator updates (:1134-1150) and the k128 loop head (:1321); known, not fixed in this lane"
	down := "register cap: __launch_bounds__(kThreads, 2) (cuda_moe_d2r.cu:2268) caps it at 128 registers, all used; " +
		"STL/LDL at the Q2_K dot accumulators (:1495-1526, :877) and the k128 loop head (:2137); its unbounded wrapper ds4_down_q2k_d2r does not spill; known, not fixed in this lane"
	hmma := "register cap: __launch_bounds__(512, 1) (cuda_attention_hmma.cu:866) caps it at 128 registers, all used; " +
		"STL/LDL at the record-ring store (cuda_attention_hmma.cu:290) and the tile setup (:898); known, not fixed in this lane"
	e := func(frame, stores, loads int, why string) exception {
		return exception{frame: frame, stores: stores, loads: loads, why: why}
	}
	return mergeExceptions(
		exceptionsOn([]string{"sm_90"}, e(32, 72, 64, gateup), d2rGateUp, d2rGateUpMid, "ds4_gateup_iq2_swiglu_q8_d2r", "ds4_gateup_iq2_swiglu_q8_d2r_mid"),
		exceptionsOn([]string{"sm_90"}, e(272, 276, 364, pair), d2rPair),
		exceptionsOn([]string{"sm_90"}, e(64, 244, 192, down), d2rDown),

		exceptionsOn([]string{"sm_100"}, e(192, 240, 260, gateup), d2rGateUp, "ds4_gateup_iq2_swiglu_q8_d2r"),
		exceptionsOn([]string{"sm_100"}, e(160, 204, 204, gateup), d2rGateUpMid, "ds4_gateup_iq2_swiglu_q8_d2r_mid"),
		exceptionsOn([]string{"sm_100"}, e(232, 234, 292, pair), d2rPair),
		exceptionsOn([]string{"sm_100"}, e(48, 48, 48, down), d2rDown),
		exceptionsOn([]string{"sm_100"}, e(16, 16, 12, hmma), "ds4_attention_tokentile_hmma"),

		exceptionsOn([]string{"sm_121"}, e(216, 280, 280, gateup), d2rGateUp, "ds4_gateup_iq2_swiglu_q8_d2r"),
		exceptionsOn([]string{"sm_121"}, e(192, 272, 272, gateup), d2rGateUpMid, "ds4_gateup_iq2_swiglu_q8_d2r_mid"),
		exceptionsOn([]string{"sm_121"}, e(128, 128, 128, pair), d2rPair),
		exceptionsOn([]string{"sm_121"}, e(8, 8, 8, hmma), "ds4_attention_tokentile_hmma"),
	)
}

func ds4EGraphRoutedSource() (string, error) {
	var source strings.Builder
	for _, entry := range []struct{ op, name string }{
		{"iq2_xxs_selected_matvec_q8_1", "ds4_egraph_iq2_q81"},
		{"fused_swiglu_q8_1", "ds4_egraph_swiglu_q81"},
		{"q2_k_selected_matvec_q8_1_raw_simd", "ds4_egraph_q2_q81"},
	} {
		code, err := egraph.GenerateCUDA(&egraph.Expr{Op: entry.op}, egraph.CodegenOptions{
			KernelName: entry.name, Precision: "q8_1",
		})
		if err != nil {
			return "", err
		}
		source.WriteString(code)
		source.WriteByte('\n')
	}
	return source.String(), nil
}

func ds4Units() []unit {
	std17 := []string{"-std=c++17"} // NVRTC's default; WithDeviceArch adds only the target
	return append([]unit{
		{
			name:   "ds4-min/egraph-routed-ffn",
			archs:  []string{"sm_121"},
			source: ds4EGraphRoutedSource,
			nvrtc: &nvrtcProgram{
				name:    "ds4_egraph_routed_ffn.cu",
				headers: ds4MathHeaders,
				options: func(arch string) ([]nvrtc.Option, error) {
					opts, err := shippedOptions(ds4Package, "cuda_runtime_linux.go", "cudaMathCompileOptions", ds4Package.str("cudaSourceRoot")+"ds4_math.cu")(arch)
					if err != nil {
						return nil, err
					}
					// Record with the GB10 host's pinned CUDA 13.5 toolkit.
					return append(opts, nvrtc.WithIncludePaths("/usr/local/cuda-13.5/targets/sbsa-linux/include")), nil
				},
			},
			kernels: []kernel{
				{entry: "ds4_egraph_iq2_q81", block: 64, launcher: ds4Launch("cuda_egraph_dispatch_linux.go", "cudaRuntime.encodeEGraphRoutedFFN")},
				{entry: "ds4_egraph_swiglu_q81", block: 32, launcher: ds4Launch("cuda_egraph_dispatch_linux.go", "cudaRuntime.encodeEGraphRoutedFFN")},
				{entry: "ds4_egraph_q2_q81", block: 64, launcher: ds4Launch("cuda_egraph_dispatch_linux.go", "cudaRuntime.encodeEGraphRoutedFFN")},
			},
		},
		{
			// loadMathKernels, cuda_runtime_linux.go:1442: nvrtcx.Compile
			// of cudaMathCompilationSource with cudaMathCompileOptions
			// (cuda_runtime_linux.go:105), the headers and program name
			// it gives and the options shippedOptions reads from it.
			// nvcc refuses this text (cuda_moe_d2r.cu:15 typedefs
			// int64_t against nvcc's host <stdint.h>, and
			// cuda_moe_d2r.cu:2806-2865 call __global__ templates
			// without a launch configuration); NVRTC accepts it.
			name:   "ds4-min/math",
			archs:  ds4PlainArchs,
			source: ds4MathSource,
			nvrtc: &nvrtcProgram{
				name:    ds4Package.str("cudaSourceRoot") + "ds4_math.cu",
				headers: ds4MathHeaders,
				options: shippedOptions(ds4Package, "cuda_runtime_linux.go", "cudaMathCompileOptions", ds4Package.str("cudaSourceRoot")+"ds4_math.cu"),
			},
			kernels:    concatKernels(ds4ProbeKernels(), ds4ExpertKernels(), ds4MathKernels()),
			exceptions: ds4MathExceptions(),
		},
		{
			// loadQ80Quantizer, cuda_q80_linux.go:288-293, compiles
			// cudaQ80QuantSource, cuda_q80_layout.cu + cuda_q80_quant.cu
			// (cuda_q80_linux.go:22).
			name:   "ds4-min/quant-q8-0",
			archs:  ds4PlainArchs,
			flags:  []string{"-std=c++17", "-lineinfo", "--use_fast_math"},
			source: ds4Join(ds4File("cuda_q80_layout.cu"), ds4File("cuda_q80_quant.cu")),
			kernels: []kernel{
				{entry: "ds4_quant_q8_0", block: 32, launcher: ds4Launch("cuda_q80_linux.go", "cudaFoundation.encodeQuantQ80")},
				{entry: "ds4_quant_q8_0_strided", block: 32, launcher: ds4Launch("cuda_q80_strided_linux.go", "cudaFoundation.encodeQuantQ80Strided")},
			},
		},
		{
			// compileCUDAProbe, cuda_probe_compile_linux.go:28, from
			// cudaFoundation.probe and probeModel (cuda_runtime_linux.go:664,
			// 784): cudaProbeSource alone, WithDeviceArch, CUBIN output.
			name:    "ds4-min/probe",
			archs:   allArchs,
			flags:   std17,
			source:  ds4File("cuda_probe.cu"),
			kernels: ds4ProbeKernels(),
		},
		{
			// newCUDAStreamingExperts, cuda_streaming_experts_linux.go:50:
			// cudaProbeSource+cudaExpertSource+cudaExpertAddressSource,
			// WithDeviceArch. It looks up only the two address kernels.
			name:   "ds4-min/streaming-experts",
			archs:  allArchs,
			flags:  std17,
			source: ds4Join(ds4File("cuda_probe.cu"), ds4File("cuda_experts.cu"), ds4File("cuda_experts_address.cu")),
			kernels: concatKernels(ds4ProbeKernels(), ds4ExpertKernels(), []kernel{
				{entry: "ds4_iq2_xxs_pair_address_f32", block: 256, launcher: ds4Launch("cuda_experts_address_linux.go", "cudaExpertAddressLaunch.gateUp")},
				{entry: "ds4_q2_k_address_f32", block: 256, launcher: ds4Launch("cuda_experts_address_linux.go", "cudaExpertAddressLaunch.down")},
			}),
		},
		{
			// cudaSteering.load, steering_cuda_linux.go:74.
			name:   "ds4-min/steering",
			archs:  allArchs,
			flags:  std17,
			source: ds4File("cuda_steering.cu"),
			kernels: []kernel{
				{entry: "ds4_directional_project", block: 256, launcher: ds4Launch("steering_cuda_linux.go", "cudaSteering.projectRows")},
			},
		},
	}, ds4DSparkUnits()...)
}

func ds4DSparkUnits() []unit {
	const mathGo = "dspark_cuda_dense_linux.go"
	const headGo = "dspark_cuda_head_linux.go"
	const attnGo = "dspark_cuda_attention_linux.go"
	const ffnGo = "dspark_cuda_ffn_linux.go"
	noHeaders := func() (map[string]string, error) { return nil, nil }
	program := func(name string, headers func() (map[string]string, error), toolkitHeaders bool) *nvrtcProgram {
		return &nvrtcProgram{name: name, headers: headers, options: func(arch string) ([]nvrtc.Option, error) {
			opts := []nvrtc.Option{nvrtc.WithPhysicalArchTarget(arch)}
			if toolkitHeaders {
				// The native GB10 census uses CUDA_HOME=/usr/local/cuda-13.5.
				// Its headers are distinct from the host's default toolkit.
				opts = append(opts, nvrtc.WithIncludePaths("/usr/local/cuda-13.5/targets/sbsa-linux/include"))
			}
			return opts, nil
		}}
	}
	ffnTables := func() (string, error) {
		source, err := ds4File("cuda_experts.cu")()
		if err != nil {
			return "", err
		}
		tables, _, ok := strings.Cut(source, ds4Package.str("cudaDSparkIQ2TableEnd"))
		if !ok {
			return "", fmt.Errorf("missing DSpark IQ2 table boundary")
		}
		return tables, nil
	}
	return []unit{
		{
			name:  "ds4-min/dspark-math",
			archs: ds4PlainArchs,
			source: func() (string, error) {
				var parts []string
				for _, name := range []string{"cuda_dspark_dense.cu", "cuda_dspark_attention.cu", "cuda_dspark_input.cu", "cuda_dspark_head.cu"} {
					text, err := ds4File(name)()
					if err != nil {
						return "", err
					}
					parts = append(parts, text)
				}
				return strings.Join(parts, "\n"), nil
			},
			nvrtc: program("cuda_dspark_math.cu", noHeaders, true),
			kernels: []kernel{
				{entry: "ds4_dspark_matvec_f32", block: 256, launcher: ds4Launch(mathGo, "cudaDSparkWeights.encodeDenseRange")},
				{entry: "ds4_dspark_store_raw", block: 64, launcher: ds4Launch(attnGo, "cudaDSparkWeights.encodeStoreRaw")},
				{entry: "ds4_dspark_attention_noncausal", block: 256, launcher: ds4Launch(attnGo, "cudaDSparkWeights.encodeNoncausal")},
				{entry: "ds4_dspark_rope_tail", block: 32, launcher: ds4Launch(attnGo, "cudaDSparkWeights.encodeRope")},
				{entry: "ds4_dspark_repeat_hc", block: 256, launcher: ds4Launch("dspark_cuda_input_linux.go", "cudaDSparkWeights.encodeInput")},
				{entry: "ds4_dspark_markov_row", block: 256, launcher: ds4Launch(headGo, "cudaDSparkWeights.launchHead")},
				{entry: "ds4_dspark_markov_argmax", block: 256, launcher: ds4Launch(headGo, "cudaDSparkWeights.launchHead")},
				{entry: "ds4_dspark_confidence_input", block: 256, launcher: ds4Launch(headGo, "cudaDSparkWeights.launchHead")},
				{entry: "ds4_dspark_confidence_prefix", block: 256, launcher: ds4Launch(headGo, "cudaDSparkWeights.launchHead")},
				{entry: "ds4_dspark_confidence_probe", block: 256, launcher: ds4Launch(headGo, "cudaDSparkWeights.launchHead")},
			},
		},
		{
			name:   "ds4-min/dspark-features",
			archs:  ds4PlainArchs,
			source: ds4File("cuda_dspark_features.cu"),
			nvrtc:  program("cuda_dspark_features.cu", noHeaders, false),
			kernels: []kernel{
				{entry: "ds4_dspark_capture_feature", block: 256, launcher: ds4Launch("dspark_cuda_features_linux.go", "cudaDSparkFeatures.capture")},
			},
		},
		{
			name:  "ds4-min/dspark-hc-post",
			archs: []string{"sm_121"},
			source: func() (string, error) {
				return fmt.Sprintf("#include %q\n#include %q\n", ds4Package.str("cudaSourceRoot")+"cuda_probe.cu", ds4Package.str("dsparkHCPostHeader")), nil
			},
			nvrtc: &nvrtcProgram{
				name: ds4Package.str("cudaSourceRoot") + "ds4_math.cu",
				headers: func() (map[string]string, error) {
					headers, err := ds4MathHeaders()
					if err != nil {
						return nil, err
					}
					split, err := ds4File("cuda_dspark_hc_post_split.cu")()
					if err != nil {
						return nil, err
					}
					headers[ds4Package.str("dsparkHCPostHeader")] = split
					return headers, nil
				},
				options: shippedOptions(ds4Package, "cuda_runtime_linux.go", "cudaMathCompileOptions", ds4Package.str("cudaSourceRoot")+"ds4_math.cu"),
			},
			kernels: concatKernels(ds4ProbeKernels(), []kernel{
				{entry: "ds4_hc_post_norm", block: 256, launcher: ds4Launch("dspark_cuda_hc_post_linux.go", "cudaDSparkHCPost.encode")},
				{entry: "ds4_hc_post_mix", block: 256, launcher: ds4Launch("dspark_cuda_hc_post_linux.go", "cudaDSparkHCPost.encode")},
				{entry: "ds4_hc_post_gate", block: 32, launcher: ds4Launch("dspark_cuda_hc_post_linux.go", "cudaDSparkHCPost.encode")},
				{entry: "ds4_hc_post_residual", block: 256, launcher: ds4Launch("dspark_cuda_hc_post_linux.go", "cudaDSparkHCPost.encode")},
			}),
		},
		{
			name:   "ds4-min/dspark-ffn",
			archs:  ds4PlainArchs,
			source: ds4Join(ffnTables, ds4File("cuda_dspark_ffn.cu")),
			nvrtc:  program("cuda_dspark_ffn.cu", noHeaders, true),
			kernels: []kernel{
				{entry: "ds4_dspark_ffn_quant_d2s6", block: 32, launcher: ds4Launch(ffnGo, "cudaDSparkFFN.encodeRows")},
				{entry: "ds4_dspark_ffn_iq2_mmq", block: 32, launcher: ds4Launch(ffnGo, "cudaDSparkFFN.encodeRows")},
				{entry: "ds4_dspark_ffn_weighted_mid", block: 256, launcher: ds4Launch(ffnGo, "cudaDSparkFFN.encodeRows")},
				{entry: "ds4_dspark_ffn_q2_mmq", block: 32, launcher: ds4Launch(ffnGo, "cudaDSparkFFN.encodeRows")},
				{entry: "ds4_dspark_ffn_copy", block: 256, launcher: ds4Launch(ffnGo, "cudaDSparkFFN.encodeRows")},
				{entry: "ds4_dspark_ffn_q8_mmq", block: 32, launcher: ds4Launch(ffnGo, "cudaDSparkFFN.encodeRows")},
				{entry: "ds4_dspark_ffn_sum", block: 256, launcher: ds4Launch(ffnGo, "cudaDSparkFFN.encodeRows")},
			},
			exceptions: exceptionsOn([]string{"sm_90"}, exception{
				frame: 32,
				why:   "CUDA 13.5 allocates a local frame for the Hopper IQ2 path with zero register spills",
			}, "ds4_dspark_ffn_iq2_mmq"),
		},
	}
}

func concatKernels(ks ...[]kernel) []kernel {
	var all []kernel
	for _, k := range ks {
		all = append(all, k...)
	}
	return all
}

// ds4Define returns a function that gives the value of an integer
// #define in ds4's file name, "#define NAME 513u", panicking as
// goPackage.int does if there is none.
func ds4Define(name string) func(string) int {
	return func(macro string) int {
		data, err := os.ReadFile(filepath.Join(root, ds4, name))
		if err != nil {
			panic(err)
		}
		re := regexp.MustCompile(`(?m)^#define\s+` + regexp.QuoteMeta(macro) + `\s+(\d+)u?\s*$`)
		m := re.FindSubmatch(data)
		if m == nil {
			panic(fmt.Sprintf("no integer #define %s in %s/%s", macro, ds4, name))
		}
		n, err := strconv.Atoi(string(m[1]))
		if err != nil {
			panic(err)
		}
		return n
	}
}

// ds4Dead is the skip reason for a ds4-min source whose only compiler,
// fn at file:line, deadcode reports unreachable from main.
func ds4Dead(fn, at string) string {
	return "not built by any non-test code path: its only compile is in " + fn + " (" + at + "), which " +
		"golang.org/x/tools/cmd/deadcode, run on examples/ds4-min for GOOS=linux on amd64 and arm64, reports unreachable from main; " +
		"only ds4-min's tests reach it"
}

var ds4Sites = map[string]site{
	ds4 + "/cuda_attention_hmma.cu":           {n: 5, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_compressed.cu":               {n: 26, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_dense_d2r.cu":                {n: 3, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_dspark_attention.cu":         {n: 3, units: []string{"ds4-min/dspark-math"}},
	ds4 + "/cuda_dspark_dense.cu":             {n: 1, units: []string{"ds4-min/dspark-math"}},
	ds4 + "/cuda_dspark_features.cu":          {n: 1, units: []string{"ds4-min/dspark-features"}},
	ds4 + "/cuda_dspark_ffn.cu":               {n: 7, units: []string{"ds4-min/dspark-ffn"}},
	ds4 + "/cuda_dspark_hc_post_split.cu":     {n: 4, units: []string{"ds4-min/dspark-hc-post"}},
	ds4 + "/cuda_dspark_head.cu":              {n: 5, units: []string{"ds4-min/dspark-math"}},
	ds4 + "/cuda_dspark_input.cu":             {n: 1, units: []string{"ds4-min/dspark-math"}},
	ds4 + "/cuda_experts.cu":                  {n: 5, units: []string{"ds4-min/streaming-experts", "ds4-min/math"}},
	ds4 + "/cuda_experts_address.cu":          {n: 2, units: []string{"ds4-min/streaming-experts"}},
	ds4 + "/cuda_experts_gather.cu":           {n: 6, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_experts_mxfp4.cu":            {n: 1, skip: ds4Dead("compileCUDAMXFP4Selected", "cuda_experts_mxfp4_linux.go:39")},
	ds4 + "/cuda_experts_q4.cu":               {n: 1, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_experts_q4_batch.cu":         {n: 2, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_experts_q81.cu":              {n: 7, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_f16_default.cu":              {n: 5, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_flashvision.cu":              {n: 11, skip: ds4Dead("newFlashVisionEncoder", "cuda_flashvision_owner_linux.go:68")},
	ds4 + "/cuda_hc.cu":                       {n: 11, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_moe_d2r.cu":                  {n: 14, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_probe.cu":                    {n: 25, units: []string{"ds4-min/probe", "ds4-min/streaming-experts", "ds4-min/math", "ds4-min/dspark-hc-post"}},
	ds4 + "/cuda_q80_matvec.cu":               {n: 10, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_q80_quant.cu":                {n: 2, units: []string{"ds4-min/quant-q8-0"}},
	ds4 + "/cuda_q81.cu":                      {n: 7, units: []string{"ds4-min/math"}},
	ds4 + "/cuda_shape_attention.cu":          {n: 1, skip: "test-only: cudaShapeAttentionSource is passed to a compiler only by cuda_shape_attention_value_linux_test.go; no non-test file in examples/ds4-min names it outside its declaration (grep)"},
	ds4 + "/cuda_shape_attention_external.cu": {n: 1, skip: ds4Dead("newCUDAShapeConsumers", "cuda_shape_consumers_linux.go:54")},
	ds4 + "/cuda_shape_group.cu":              {n: 1, skip: ds4Dead("shapeGroupingDefaults", "cuda_shape_group_linux.go:45")},
	ds4 + "/cuda_shape_hc.cu":                 {n: 2, skip: ds4Dead("newCUDAShapeHC", "cuda_shape_hc_linux.go:49")},
	ds4 + "/cuda_shape_hc_mix.cu":             {n: 3, skip: ds4Dead("newCUDAShapeHCMix", "cuda_shape_hc_mix_linux.go:65")},
	ds4 + "/cuda_shape_indexer.cu":            {n: 1, skip: ds4Dead("newCUDAShapeConsumers", "cuda_shape_consumers_linux.go:54")},
	ds4 + "/cuda_shape_output.cu":             {n: 1, skip: ds4Dead("newCUDAShapeConsumers", "cuda_shape_consumers_linux.go:54")},
	ds4 + "/cuda_shape_raw_commit.cu":         {n: 1, skip: ds4Dead("newCUDAShapeConsumers", "cuda_shape_consumers_linux.go:54")},
	ds4 + "/cuda_shape_rms.cu":                {n: 1, skip: ds4Dead("newCUDAShapeForward", "cuda_shape_forward_linux.go:58")},
	ds4 + "/cuda_shape_rope.cu":               {n: 1, skip: ds4Dead("newCUDAShapeConsumers", "cuda_shape_consumers_linux.go:54")},
	ds4 + "/cuda_shape_router.cu":             {n: 1, skip: ds4Dead("newCUDAShapeConsumers", "cuda_shape_consumers_linux.go:54")},
	ds4 + "/cuda_steering.cu":                 {n: 1, units: []string{"ds4-min/steering"}},
	ds4 + "/cuda_v41_aligned_q8.cu":           {n: 5, skip: ds4Dead("compileCUDAV41AlignedMatrix", "cuda_v41_aligned_q8_linux.go:120")},
	ds4 + "/cuda_v41_compressed.cu":           {n: 7, skip: ds4Dead("compileCUDAV41Compressed", "cuda_v41_compressed_linux.go:63")},
	ds4 + "/cuda_v41_engram.cu":               {n: 3, skip: ds4Dead("compileCUDAV41Engram", "cuda_v41_engram_linux.go:135")},
	ds4 + "/cuda_v41_ops.cu":                  {n: 2, skip: ds4Dead("compileCUDAV41Ops", "cuda_v41_ops_linux.go:39")},
	ds4 + "/cuda_v41_pool.cu":                 {n: 2, skip: ds4Dead("compileCUDAV41Pool", "cuda_v41_pool_linux.go:47")},
	ds4 + "/cuda_v41_raw_attention.cu":        {n: 3, skip: ds4Dead("compileCUDAV41RawAttentionCaptured", "cuda_v41_raw_attention_linux.go:65")},
}
