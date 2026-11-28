package tcgen05

import "fmt"

// BlockNVFP4GEMM emits an SM100a GEMM for row-major packed E2M1 operands,
// unsigned E4M3 or E8M0 scales per 16 K elements, and row-major FP32 output. The
// E2M1 low nibble is the even K element.
type BlockNVFP4GEMM struct {
	Name string
	N, K int

	// UE8M0 selects unsigned exponent-only scales. The default is UE4M3.
	UE8M0 bool

	// Multimem reduces each partial output element atomically into a
	// multicast address with multimem.red.relaxed.sys.global.add.f32
	// instead of writing a unicast store. Under host emulation it
	// accumulates into out for multi-rank TP/EP equivalence checks.
	Multimem bool
}

func (g BlockNVFP4GEMM) opts() CUDALowerUMMAGEMMOpts {
	return CUDALowerUMMAGEMMOpts{
		Name: g.Name, N: g.N, K: g.K, BN: 128, Stages: 2,
		Weight: clWeightNVFP4, Out: clF32,
		EpilogueCUDA: func(args ...string) (string, error) { return args[0], nil },
		Params: []string{
			"int m_total", "EG_TMAP tm_a", "EG_TMAP tm_b",
			"EG_TMAP tm_sfa", "EG_TMAP tm_sfb", "const float* w_gs", "float* out",
		},
	}
}

// SharedBytes returns the dynamic shared memory required by CUDA.
func (g BlockNVFP4GEMM) SharedBytes() int {
	return 2048 + 2*g.opts().stageBytes() + 8192
}

// CUDA returns CUDA source without Prelude. Launch with 128 threads per
// block and grid dimensions (N/128, ceil(M/128), 1). Use 128-row TMA
// boxes of 128 bytes for the swizzled operands and 16 bytes for the
// unswizzled scales. The first float at w_gs multiplies each output.
func (g BlockNVFP4GEMM) CUDA() (string, error) {
	if !cIdent(g.Name) || g.N <= 0 || g.N%128 != 0 || g.K <= 0 || g.K%256 != 0 {
		return "", fmt.Errorf("block NVFP4 gemm: invalid kernel name %q or shape N=%d K=%d", g.Name, g.N, g.K)
	}
	return g.opts().cuda(g.UE8M0, g.Multimem)
}
