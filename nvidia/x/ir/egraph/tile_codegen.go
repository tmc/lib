package egraph

import (
	"fmt"
	"strconv"
	"strings"
)

type rmsNormConfig struct {
	hasWeight bool
	wName     string
	wVal      float32
	hasWVal   bool
	epsName   string
	epsVal    float32
	hasEps    bool
}

func numericValue(data any) (float32, bool) {
	switch v := data.(type) {
	case float32:
		return v, true
	case float64:
		return float32(v), true
	case int:
		return float32(v), true
	case int32:
		return float32(v), true
	case int64:
		return float32(v), true
	case string:
		if f, err := strconv.ParseFloat(v, 32); err == nil {
			return float32(f), true
		}
	}
	return 0, false
}

func extractRMSNormConfig(expr *Expr) rmsNormConfig {
	cfg := rmsNormConfig{
		hasWeight: true,
		wName:     "W_norm",
		epsName:   "eps",
		epsVal:    1e-5,
	}
	if expr == nil {
		return cfg
	}

	var wExpr, epsExpr *Expr
	switch expr.Op {
	case "rmsnorm", "tile_rmsnorm", "fused_rmsnorm":
		if len(expr.Children) == 2 {
			cfg.hasWeight = false
			epsExpr = expr.Children[1]
		} else if len(expr.Children) >= 3 {
			cfg.hasWeight = true
			wExpr = expr.Children[1]
			epsExpr = expr.Children[2]
		}
	case "tile_rmsnorm_qkv", "fused_rmsnorm_qkv", "tile_rmsnorm_proj", "fused_rmsnorm_proj", "fused_rmsnorm_gemv":
		if len(expr.Children) == 3 {
			cfg.hasWeight = false
			epsExpr = expr.Children[1]
		} else if len(expr.Children) >= 4 {
			cfg.hasWeight = true
			wExpr = expr.Children[1]
			epsExpr = expr.Children[2]
		}
	case "tile_rmsnorm_qkv_split", "fused_rmsnorm_qkv_split":
		if len(expr.Children) == 5 {
			cfg.hasWeight = false
			epsExpr = expr.Children[1]
		} else if len(expr.Children) >= 6 {
			cfg.hasWeight = true
			wExpr = expr.Children[1]
			epsExpr = expr.Children[2]
		}
	case "tile_rmsnorm_gemv_swiglu", "tile_rmsnorm_swiglu", "fused_rmsnorm_gemv_swiglu", "fused_rmsnorm_swiglu":
		if len(expr.Children) == 6 {
			cfg.hasWeight = false
			epsExpr = expr.Children[1]
		} else if len(expr.Children) >= 7 {
			cfg.hasWeight = true
			wExpr = expr.Children[1]
			epsExpr = expr.Children[2]
		}
	default:
		for _, ch := range expr.Children {
			if ch != nil && (ch.Op == "rmsnorm" || strings.Contains(ch.Op, "rmsnorm")) {
				return extractRMSNormConfig(ch)
			}
		}
	}

	if wExpr != nil {
		if wExpr.Op != "" {
			cfg.wName = wExpr.Op
		}
		if len(wExpr.Children) == 0 {
			if v, ok := numericValue(wExpr.Data); ok {
				cfg.wVal = v
				cfg.hasWVal = true
			} else if v, err := strconv.ParseFloat(wExpr.Op, 32); err == nil {
				cfg.wVal = float32(v)
				cfg.hasWVal = true
			}
		}
	}

	if epsExpr != nil {
		if epsExpr.Op != "" {
			cfg.epsName = epsExpr.Op
		}
		if len(epsExpr.Children) == 0 {
			if v, ok := numericValue(epsExpr.Data); ok {
				cfg.epsVal = v
				cfg.hasEps = true
			} else if v, err := strconv.ParseFloat(epsExpr.Op, 32); err == nil {
				cfg.epsVal = float32(v)
				cfg.hasEps = true
			}
		}
	}

	return cfg
}

func sanitizeTileIdent(s string) string {
	var sb strings.Builder
	for i, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || r == '_' || (i > 0 && r >= '0' && r <= '9') {
			sb.WriteRune(r)
		} else if i == 0 && r >= '0' && r <= '9' {
			sb.WriteByte('_')
			sb.WriteRune(r)
		} else {
			sb.WriteByte('_')
		}
	}
	out := sb.String()
	if out == "" {
		return "sym"
	}
	return out
}

func declarativeRMSNormPrelude(elemType string, cfg rmsNormConfig) (epsSetup, weightView, normTileExpr string) {
	epsSetup = "    const float norm_eps = eps;"
	if cfg.hasEps {
		epsSetup = fmt.Sprintf("    const float norm_eps = %sf;\n    (void)eps;", strconv.FormatFloat(float64(cfg.epsVal), 'g', -1, 32))
	} else if cfg.epsName != "" && cfg.epsName != "eps" {
		epsSetup = fmt.Sprintf("    const float norm_eps = eps; // eps: %s", sanitizeTileIdent(cfg.epsName))
	}

	if !cfg.hasWeight {
		weightView = "    (void)W_norm;"
		normTileExpr = fmt.Sprintf("tile<%s, shape<TM, TK>>{x.load(m, k) * rms_scale}", elemType)
		return epsSetup, weightView, normTileExpr
	}

	if cfg.hasWVal {
		weightView = fmt.Sprintf("    (void)W_norm;\n    const %s w_norm_const = static_cast<%s>(%sf);", elemType, elemType, strconv.FormatFloat(float64(cfg.wVal), 'g', -1, 32))
		normTileExpr = fmt.Sprintf("tile<%s, shape<TM, TK>>{(x.load(m, k) * rms_scale) * w_norm_const}", elemType)
		return epsSetup, weightView, normTileExpr
	}

	wComment := ""
	if cfg.wName != "" && cfg.wName != "w" && cfg.wName != "W_norm" {
		wComment = fmt.Sprintf(" // weight: %s", sanitizeTileIdent(cfg.wName))
	}
	weightView = fmt.Sprintf("    auto w_norm_span = tensor_span{assume_aligned<16>(W_norm), extents{1, K}};%s\n    auto w_norm = partition_view{w_norm_span, shape<1, TK>{}};", wComment)
	normTileExpr = fmt.Sprintf("tile<%s, shape<TM, TK>>{(x.load(m, k) * rms_scale) * w_norm.load(0, k)}", elemType)
	return epsSetup, weightView, normTileExpr
}

// GenerateDeclarativeTile generates C++ Tile source. Normalized projections
// require the shape and ABI contract documented by TileNormalizedProjection.
// Ordinary MMA and FFN kernels retain pointer arguments followed by runtime
// M,N,K. Buffers are disjoint, contiguous row-major matrices: MMA uses A[M,K],
// B[K,N], C[M,N]; FFN uses X[M,K], input weights[K,N], down weights[N,K],
// Out[M,K]. The reference launch uses CTA0 to visit every output tile; other
// CTAs do nothing. Nonpositive or overflowing byte extents do nothing before
// addresses are formed. Callers still own buffer sizes, lifetimes and launch
// admission. No tensor-core throughput or non-FP32 numerical parity is implied.
// Source generation does not establish compiler acceptance or device parity.
func GenerateDeclarativeTile(expr *Expr, opts CodegenOptions) (string, error) {
	if expr == nil {
		return "", fmt.Errorf("egraph: nil expr passed to GenerateDeclarativeTile")
	}
	if normalizedProjectionOp(expr.Op) {
		return normalizedProjectionSource(expr, opts)
	}
	if normalizedSwiGLUNode(expr) {
		return "", fmt.Errorf("egraph: %s requires full-row RMS normalization and composite output lowering", expr.Op)
	}

	if opts.KernelName == "" {
		opts.KernelName = "DeclarativeTileKernel"
	}
	if opts.Precision == "" {
		opts.Precision = "float"
	}

	if !strings.HasPrefix(expr.Op, "tile_") && len(expr.Children) > 0 {
		if fused := fuseNode(expr); fused != nil && strings.HasPrefix(fused.Op, "tile_") {
			expr = fused
		}
	}

	elemType := "float"
	switch opts.Precision {
	case "float", "float32":
		elemType = "float"
	case "half", "float16":
		elemType = "half"
	case "bf16", "bfloat16":
		elemType = "bfloat16"
	case "f8", "fp8", "f8e4m3", "f8E4M3FN":
		elemType = "cuda::fp8_e4m3"
	case "f4", "fp4", "f4e2m1", "f4E2M1FN":
		elemType = "cuda::fp4_e2m1"
	case "q8_0":
		elemType = "int8_t"
	default:
		elemType = "float"
	}

	var sb strings.Builder
	sb.WriteString("// Declarative C++ Tile IR generated by nvidia/x/egraph\n")
	sb.WriteString("#include \"cuda_tile.h\"\n")
	sb.WriteString("using namespace cuda::tiles;\n\n")

	canLowerRootNorm := expr.Op == "rmsnorm" && len(expr.Children) > 0
	if !IsLowerableTileOp(expr.Op) && !canLowerRootNorm {
		return "", fmt.Errorf("egraph: no Tile IR lowering for operator %q", expr.Op)
	}

	cfg := extractRMSNormConfig(expr)

	switch expr.Op {
	case "tile_rmsnorm", "fused_rmsnorm", "rmsnorm":
		sb.WriteString(generateDeclarativeRMSNorm(opts.KernelName, elemType, cfg))
	case "tile_swiglu", "fused_swiglu":
		sb.WriteString(generateDeclarativeSwiGLU(opts.KernelName, elemType))
	case "tile_geglu", "fused_geglu":
		sb.WriteString(generateDeclarativeGeGLU(opts.KernelName, elemType))
	case "tile_gelu", "fused_gelu":
		sb.WriteString(generateDeclarativeGeLU(opts.KernelName, elemType))
	case "tile_mma", "tile_mma_aligned", "mma":
		sb.WriteString(generateDeclarativeMMA(opts.KernelName, elemType))
	case "tile_mma_fp8", "tile_fp8_gemm", "tile_fp8", "fp8_matmul":
		sb.WriteString(generateDeclarativeFP8(opts.KernelName))
	case "mmaf_scaled", "tile_fp4_gemm", "tile_fp4", "fp4_matmul":
		sb.WriteString(generateDeclarativeFP4(opts.KernelName))
	default:
		return "", fmt.Errorf("egraph: no Tile IR lowering for operator %q", expr.Op)
	}

	return sb.String(), nil
}

func generateDeclarativeRMSNorm(kernelName, elemType string, cfg rmsNormConfig) string {
	epsSetup, weightView, normTileExpr := declarativeRMSNormPrelude(elemType, cfg)
	return fmt.Sprintf(`extern "C" __tile_global__ void %s(
    const %s* __restrict__ X,
    const %s* __restrict__ W_norm,
    %s* __restrict__ Out,
    int M, int K,
    float eps
) {
    constexpr int TM = 16, TK = 16;
%s
    auto x_span = tensor_span{assume_aligned<16>(X), extents{M, K}};
%s
    auto out_span = tensor_span{assume_aligned<16>(Out), extents{M, K}};

    auto x = partition_view{x_span, shape<TM, TK>{}};
    auto out = partition_view{out_span, shape<TM, TK>{}};

    const int m_tiles = (M + TM - 1) / TM;
    const int k_tiles = (K + TK - 1) / TK;
    for (auto m : irange(0, m_tiles)) {
        auto sq_sum = full<tile<float, shape<TM, 1>>>(0.0f);
        for (auto k : irange(0, k_tiles)) {
            auto x_tile = x.load(m, k);
            sq_sum = sq_sum + row_sum(x_tile * x_tile);
        }
        auto rms_scale = rsqrt(sq_sum / static_cast<float>(K) + norm_eps);
        for (auto k : irange(0, k_tiles)) {
            auto x_norm = %s;
            out.store(x_norm, m, k);
        }
    }
}
`, kernelName, elemType, elemType, elemType, epsSetup, weightView, normTileExpr)
}

func generateDeclarativeSwiGLU(kernelName, elemType string) string {
	return generateDeclarativeFFN(kernelName, elemType, true, false)
}

func generateDeclarativeGeGLU(kernelName, elemType string) string {
	return generateDeclarativeFFN(kernelName, elemType, true, true)
}

func generateDeclarativeGeLU(kernelName, elemType string) string {
	return generateDeclarativeFFN(kernelName, elemType, false, true)
}

// The reference source uses masked pointer tiles rather than relying on a
// partition view's padding behavior. Reshape/masked-load syntax still requires
// qualification against the selected CUDA Tile header and compiler.
func declarativeMatrixSupport() string {
	return `#ifndef EGRAPH_DECLARATIVE_MATRIX_DEFINED
#define EGRAPH_DECLARATIVE_MATRIX_DEFINED
template<class T> inline bool egraph_tile_shape(int M, int N, int K, bool ffn) {
    if (M <= 0 || N <= 0 || K <= 0) return false;
    constexpr long long limit = 9223372036854775807LL / sizeof(T);
    return (long long)M <= limit / K && (long long)K <= limit / N &&
           (ffn || (long long)M <= limit / N);
}
inline auto egraph_tile_indices() {
    return reshape<shape<16, 16>>(iota<tile<long long, shape<256>>>());
}
template<class T> inline auto egraph_tile_load(const T* base, long long r, long long c, int rows, int cols) {
    auto indices = egraph_tile_indices();
    auto row = r + indices / 16LL;
    auto col = c + indices % 16LL;
    auto valid = (row < (long long)rows) & (col < (long long)cols);
    auto offset = select(valid, row * (long long)cols + col, full<tile<long long, shape<16, 16>>>(0LL));
    return load_masked(base + offset, valid, full<tile<T, shape<16, 16>>>(T(0)));
}
template<class T, class V> inline void egraph_tile_store(T* base, V value, long long r, long long c, int rows, int cols) {
    auto indices = egraph_tile_indices();
    auto row = r + indices / 16LL;
    auto col = c + indices % 16LL;
    auto valid = (row < (long long)rows) & (col < (long long)cols);
    auto offset = select(valid, row * (long long)cols + col, full<tile<long long, shape<16, 16>>>(0LL));
    store_masked(base + offset, value, valid);
}
#endif
`
}

func generateDeclarativeFFN(kernelName, elemType string, gated, gelu bool) string {
	inputWeight, downWeight := "W_in", "W_out"
	upParam, upInit, upMMA, upMultiply := "", "", "", ""
	if gated {
		inputWeight, downWeight = "W_gate", "W_down"
		upParam = fmt.Sprintf("    const %s* __restrict__ W_up,\n", elemType)
		upInit = fmt.Sprintf("                auto up = full<tile<%s, shape<16, 16>>>(0.0f);\n", elemType)
		upMMA = "                    up = mma(x, egraph_tile_load(W_up, (long long)k * 16, (long long)n * 16, K, N), up);\n"
		upMultiply = "                act = act * up;\n"
	}
	activation := "gate / (1.0f + exp(-gate))"
	if gelu {
		activation = "0.5f * gate * (1.0f + erf(gate * 0.7071067811865475f))"
	}
	return declarativeMatrixSupport() + fmt.Sprintf(`extern "C" __tile_global__ void %s(
    const %s* __restrict__ X,
    const %s* __restrict__ %s,
%s    const %s* __restrict__ %s,
    %s* __restrict__ Out,
    int M, int N, int K
) {
    if (!egraph_tile_shape<%s>(M, N, K, true)) return;
    if (bid().x != 0 || bid().y != 0 || bid().z != 0) return;
    const int row_tiles = (M - 1) / 16 + 1;
    const int hidden_tiles = (N - 1) / 16 + 1;
    const int output_tiles = (K - 1) / 16 + 1;
    for (auto m : irange(0, row_tiles)) {
        for (auto o : irange(0, output_tiles)) {
            auto down = full<tile<%s, shape<16, 16>>>(0.0f);
            for (auto n : irange(0, hidden_tiles)) {
                auto gate = full<tile<%s, shape<16, 16>>>(0.0f);
%s                for (auto k : irange(0, output_tiles)) {
                    auto x = egraph_tile_load(X, (long long)m * 16, (long long)k * 16, M, K);
                    gate = mma(x, egraph_tile_load(%s, (long long)k * 16, (long long)n * 16, K, N), gate);
%s                }
                auto act = %s;
%s                auto hidden = (long long)n * 16 + egraph_tile_indices() %% 16LL;
                act = select(hidden < (long long)N, act, full<decltype(act)>(0.0f));
                down = mma(act, egraph_tile_load(%s, (long long)n * 16, (long long)o * 16, N, K), down);
            }
            egraph_tile_store(Out, down, (long long)m * 16, (long long)o * 16, M, K);
        }
    }
}
`, kernelName, elemType, elemType, inputWeight, upParam, elemType, downWeight, elemType,
		elemType, elemType, elemType, upInit, inputWeight, upMMA, activation, upMultiply, downWeight)
}

func generateDeclarativeMMA(kernelName, elemType string) string {
	return declarativeMatrixSupport() + fmt.Sprintf(`extern "C" __tile_global__ void %s(
    const %s* __restrict__ A,
    const %s* __restrict__ B,
    %s* __restrict__ C,
    int M, int N, int K
) {
    if (!egraph_tile_shape<%s>(M, N, K, false)) return;
    if (bid().x != 0 || bid().y != 0 || bid().z != 0) return;
    const int row_tiles = (M - 1) / 16 + 1;
    const int column_tiles = (N - 1) / 16 + 1;
    const int reduction_tiles = (K - 1) / 16 + 1;
    for (auto m : irange(0, row_tiles)) {
        for (auto n : irange(0, column_tiles)) {
            auto sum = full<tile<%s, shape<16, 16>>>(0.0f);
            for (auto k : irange(0, reduction_tiles)) {
                sum = mma(egraph_tile_load(A, (long long)m * 16, (long long)k * 16, M, K),
                          egraph_tile_load(B, (long long)k * 16, (long long)n * 16, K, N), sum);
            }
            egraph_tile_store(C, sum, (long long)m * 16, (long long)n * 16, M, N);
        }
    }
}
`, kernelName, elemType, elemType, elemType, elemType, elemType)
}

func generateDeclarativeFP8(kernelName string) string {
	return fmt.Sprintf(`extern "C" __tile_global__ void %s(
    const float* __restrict__ A,
    const cuda::fp8_e4m3* __restrict__ B_fp8,
    const float* __restrict__ scale_b,
    float* __restrict__ C,
    int M, int N, int K
) {
    constexpr int TM = 16, TN = 16, TK = 32;
    auto a = partition_view{tensor_span{assume_aligned<16>(A), extents{M, K}}, shape<TM, TK>{}};
    auto b = partition_view{tensor_span{assume_aligned<16>(B_fp8), extents{K, N}}, shape<TK, TN>{}};
    auto c = partition_view{tensor_span{assume_aligned<16>(C), extents{M, N}}, shape<TM, TN>{}};
    auto sum = full<tile<float, shape<TM, TN>>>(0.0f);
    for (auto k : irange(0, K / TK)) {
        sum = mma(a.load(0, k), b.load(k, 0), sum);
    }
    c.store(sum, 0, 0);
}
`, kernelName)
}

func generateDeclarativeFP4(kernelName string) string {
	return fmt.Sprintf(`extern "C" __tile_global__ void %s(
    const float* __restrict__ A,
    const cuda::fp4_e2m1* __restrict__ B_fp4,
    const float* __restrict__ scale_b,
    float* __restrict__ C,
    int M, int N, int K
) {
    constexpr int TM = 16, TN = 16, TK = 64;
    auto a = partition_view{tensor_span{assume_aligned<16>(A), extents{M, K}}, shape<TM, TK>{}};
    auto b = partition_view{tensor_span{assume_aligned<16>(B_fp4), extents{K, N}}, shape<TK, TN>{}};
    auto c = partition_view{tensor_span{assume_aligned<16>(C), extents{M, N}}, shape<TM, TN>{}};
    auto sum = full<tile<float, shape<TM, TN>>>(0.0f);
    for (auto k : irange(0, K / TK)) {
        sum = mma(a.load(0, k), b.load(k, 0), sum);
    }
    c.store(sum, 0, 0);
}
`, kernelName)
}

func fuseNode(node *Node) *Node {
	if node == nil {
		return nil
	}
	g := New()
	var addExpr func(e *Expr) Id
	addExpr = func(e *Expr) Id {
		if len(e.Children) == 0 {
			if e.Data != nil {
				return g.Add(ENode{Op: e.Op, Data: e.Data})
			}
			return g.Add(NewLeaf(e.Op))
		}
		childIds := make([]Id, len(e.Children))
		for i, child := range e.Children {
			childIds[i] = addExpr(child)
		}
		return g.Add(NewNode(e.Op, childIds...))
	}
	rootId := addExpr(node)
	rules := TransformerTileRules()
	if _, err := SaturateChecked(g, rules, SaturationOptions{MaxIterations: 15}); err != nil {
		return node
	}
	best, _, err := ExtractBest(g, rootId, FusedMegakernelCost{})
	if err == nil && best != nil {
		return best
	}
	return node
}
