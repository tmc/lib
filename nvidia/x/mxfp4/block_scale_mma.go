package mxfp4

import (
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudaerrors"
)

// ConformantBlock32 is a conformant 17-byte OCP Microscaling MXFP4 block
// encoding 32 E2M1 elements in 16 bytes (two 4-bit nibbles per byte, low
// nibble first) followed by a 1-byte unsigned E8M0 power-of-two scale.
type ConformantBlock32 struct {
	PackedE2M1 [16]byte
	ScaleUE8M0 uint8
}

// MarshalBinary encodes b into its 17-byte OCP MXFP4 wire representation:
// 16 bytes of packed E2M1 nibbles followed by 1 byte of UE8M0 scale.
func (b ConformantBlock32) MarshalBinary() ([]byte, error) {
	out := make([]byte, OCPBlockBytes)
	copy(out[:16], b.PackedE2M1[:])
	out[16] = b.ScaleUE8M0
	return out, nil
}

// UnmarshalBinary decodes a 17-byte OCP MXFP4 block into b.
func (b *ConformantBlock32) UnmarshalBinary(data []byte) error {
	if len(data) != OCPBlockBytes {
		return fmt.Errorf("mxfp4: conformant block must be %d bytes, got %d", OCPBlockBytes, len(data))
	}
	if UE8M0(data[16]).IsNaN() {
		return fmt.Errorf("mxfp4: conformant block has NaN UE8M0 scale (0xff)")
	}
	copy(b.PackedE2M1[:], data[:16])
	b.ScaleUE8M0 = data[16]
	return nil
}

// QuantizeConformantBlock32 quantizes 32 float32 values into a 17-byte
// ConformantBlock32 using an OCP UE8M0 power-of-two scale.
func QuantizeConformantBlock32(vals [32]float32) ConformantBlock32 {
	var b ConformantBlock32
	amax := float32(0)
	for _, v := range vals {
		abs := float32(math.Abs(float64(v)))
		if math.IsNaN(float64(abs)) || math.IsInf(float64(abs), 0) {
			b.ScaleUE8M0 = uint8(0xFF)
			return b
		}
		if abs > amax {
			amax = abs
		}
	}

	var scaleExp UE8M0
	if amax == 0 {
		scaleExp = UE8M0(127)
	} else {
		scaleExp = Float32ToUE8M0(amax / e2m1MaxMagnitude)
	}
	b.ScaleUE8M0 = uint8(scaleExp)

	scaleVal := scaleExp.Float32()
	var invScale float32
	if scaleVal > 0 && !math.IsNaN(float64(scaleVal)) && !math.IsInf(float64(scaleVal), 0) {
		invScale = 1.0 / scaleVal
	}

	for i := 0; i < 32; i += 2 {
		n0 := cudadtype.E2M1bits(vals[i] * invScale)
		n1 := cudadtype.E2M1bits(vals[i+1] * invScale)
		b.PackedE2M1[i/2] = byte(n0 | (n1 << 4))
	}
	return b
}

// DequantizeConformantBlock32 unpacks a 17-byte ConformantBlock32 back to 32
// float32 values.
func DequantizeConformantBlock32(b ConformantBlock32) [32]float32 {
	var out [32]float32
	scale := UE8M0(b.ScaleUE8M0).Float32()
	for i := 0; i < 16; i++ {
		packedByte := b.PackedE2M1[i]
		n0 := packedByte & 0x0F
		n1 := (packedByte >> 4) & 0x0F
		out[i*2] = E2M1Table[n0] * scale
		out[i*2+1] = E2M1Table[n1] * scale
	}
	return out
}

// BlockScaleMMAConfig configures a Blackwell block-scaled Tensor Core MXFP4
// matrix multiplication plan (m16n8k64 with 32-element UE8M0 scale blocks).
type BlockScaleMMAConfig struct {
	M                  int
	N                  int
	K                  int
	TargetArch         string
	RequireHardwareMMA bool
}

// supportsHardwareBlockScaleMMA reports whether arch accepts mma.sync with
// .kind::mxf4.block_scale or .kind::mxf4nvf4.block_scale. The PTX ISA
// requires sm_120a, or sm_120f or later in the same family; sm_100-family
// parts reach block scaling only through tcgen05.mma. Every target here that
// cudadevicetable probed must agree with its mmasyncmxf4 entry.
func supportsHardwareBlockScaleMMA(arch string) bool {
	switch strings.TrimSpace(arch) {
	case "sm_120a", "sm_120f", "sm_121a", "sm_121f":
		return true
	default:
		return false
	}
}

func isKnownTargetArch(arch string) bool {
	a := strings.TrimSpace(arch)
	if !strings.HasPrefix(a, "sm_") || len(a) < 5 {
		return false
	}
	rest := a[3:]
	if strings.HasSuffix(rest, "a") || strings.HasSuffix(rest, "f") {
		rest = rest[:len(rest)-1]
	}
	if len(rest) == 0 {
		return false
	}
	for i := 0; i < len(rest); i++ {
		if rest[i] < '0' || rest[i] > '9' {
			return false
		}
	}
	return true
}

// BlockScaleMMAPlan holds a validated MXFP4 block-scaled GEMM lowering plan.
type BlockScaleMMAPlan struct {
	cfg   BlockScaleMMAConfig
	hwMMA bool
}

// NewBlockScaleMMAPlan validates cfg and constructs a BlockScaleMMAPlan.
//
// Targets "sm_120a", "sm_120f", "sm_121a", and "sm_121f" lower to the Blackwell
// mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0
// instruction. Other targets, including the sm_100 family, return an error
// wrapping [cudaerrors.ErrUnsupported] when RequireHardwareMMA is true, or
// select the LUT fallback path when false.
func NewBlockScaleMMAPlan(cfg BlockScaleMMAConfig) (*BlockScaleMMAPlan, error) {
	if cfg.M <= 0 || cfg.M%16 != 0 {
		return nil, fmt.Errorf("mxfp4: M (%d) must be a positive multiple of 16", cfg.M)
	}
	if cfg.N <= 0 || cfg.N%8 != 0 {
		return nil, fmt.Errorf("mxfp4: N (%d) must be a positive multiple of 8", cfg.N)
	}
	if cfg.K <= 0 || cfg.K%64 != 0 {
		return nil, fmt.Errorf("mxfp4: K (%d) must be a positive multiple of 64", cfg.K)
	}
	cfg.TargetArch = strings.TrimSpace(cfg.TargetArch)
	if !isKnownTargetArch(cfg.TargetArch) {
		return nil, fmt.Errorf("mxfp4: invalid target architecture %q", cfg.TargetArch)
	}

	hw := supportsHardwareBlockScaleMMA(cfg.TargetArch)
	if !hw && cfg.RequireHardwareMMA {
		return nil, fmt.Errorf("mxfp4: target %s does not support kind::mxf4.block_scale: %w",
			cfg.TargetArch, cudaerrors.ErrUnsupported)
	}
	return &BlockScaleMMAPlan{
		cfg:   cfg,
		hwMMA: hw,
	}, nil
}

// Config returns the validated configuration used to create p.
func (p *BlockScaleMMAPlan) Config() BlockScaleMMAConfig {
	return p.cfg
}

// UsesHardwareBlockScaleMMA reports whether p uses the hardware Blackwell
// kind::mxf4.block_scale Tensor Core instruction rather than software fallback.
func (p *BlockScaleMMAPlan) UsesHardwareBlockScaleMMA() bool {
	return p.hwMMA
}

// SimulateGEMM quantizes the M*(K/32) 32-element blocks of A (row-major [M x K])
// and the N*(K/32) 32-element blocks of B (column-major / row-major B^T [N x K])
// into 17-byte ConformantBlock32 records, evaluates the block-scaled dot products
// across K, and returns the M*N float32 output matrix along with its cosine
// similarity against an exact float64 reference GEMM.
func (p *BlockScaleMMAPlan) SimulateGEMM(a [][32]float32, b [][32]float32) ([]float32, float64, error) {
	if p == nil {
		return nil, 0, fmt.Errorf("mxfp4: nil BlockScaleMMAPlan")
	}
	blocksPerK := p.cfg.K / DefaultGroupSize
	wantA := p.cfg.M * blocksPerK
	wantB := p.cfg.N * blocksPerK
	if len(a) != wantA {
		return nil, 0, fmt.Errorf("mxfp4: a has %d 32-element blocks, want %d (M=%d, K=%d)", len(a), wantA, p.cfg.M, p.cfg.K)
	}
	if len(b) != wantB {
		return nil, 0, fmt.Errorf("mxfp4: b has %d 32-element blocks, want %d (N=%d, K=%d)", len(b), wantB, p.cfg.N, p.cfg.K)
	}

	qa := make([]ConformantBlock32, wantA)
	for i := range a {
		for j, v := range a[i] {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, 0, fmt.Errorf("mxfp4: non-finite element in a[%d][%d]", i, j)
			}
		}
		qa[i] = QuantizeConformantBlock32(a[i])
	}

	qb := make([]ConformantBlock32, wantB)
	for i := range b {
		for j, v := range b[i] {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, 0, fmt.Errorf("mxfp4: non-finite element in b[%d][%d]", i, j)
			}
		}
		qb[i] = QuantizeConformantBlock32(b[i])
	}

	deqA := make([][32]float32, wantA)
	for i := range qa {
		deqA[i] = DequantizeConformantBlock32(qa[i])
	}
	deqB := make([][32]float32, wantB)
	for i := range qb {
		deqB[i] = DequantizeConformantBlock32(qb[i])
	}

	out := make([]float32, p.cfg.M*p.cfg.N)
	var dotProd, normQuantSq, normRefSq float64

	for m := 0; m < p.cfg.M; m++ {
		aRowOffset := m * blocksPerK
		for n := 0; n < p.cfg.N; n++ {
			bRowOffset := n * blocksPerK
			var qAcc float32
			var refAcc float64
			for kb := 0; kb < blocksPerK; kb++ {
				da := deqA[aRowOffset+kb]
				db := deqB[bRowOffset+kb]
				ra := a[aRowOffset+kb]
				rb := b[bRowOffset+kb]
				var blockDot float32
				for i := 0; i < 32; i++ {
					blockDot += da[i] * db[i]
					refAcc += float64(ra[i]) * float64(rb[i])
				}
				qAcc += blockDot
			}
			out[m*p.cfg.N+n] = qAcc
			qf := float64(qAcc)
			dotProd += qf * refAcc
			normQuantSq += qf * qf
			normRefSq += refAcc * refAcc
		}
	}

	var cosSim float64
	if normQuantSq == 0 && normRefSq == 0 {
		cosSim = 1.0
	} else if normQuantSq > 0 && normRefSq > 0 {
		cosSim = dotProd / (math.Sqrt(normQuantSq) * math.Sqrt(normRefSq))
	}
	return out, cosSim, nil
}

func isValidCUDAIdent(s string) bool {
	if len(s) == 0 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		isAlpha := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
		isDigit := c >= '0' && c <= '9'
		if i == 0 && !isAlpha {
			return false
		}
		if !isAlpha && !isDigit {
			return false
		}
	}
	return true
}

// EmitCUDA emits standalone NVRTC-clean CUDA C++ device code (without
// #include <stdint.h>) defining funcName and its warp-level m16n8k64 MXFP4
// block-scaled Tensor Core helper alongside a software LUT fallback for targets
// outside the sm_120 family.
func (p *BlockScaleMMAPlan) EmitCUDA(funcName string) (string, error) {
	if p == nil {
		return "", fmt.Errorf("mxfp4: nil BlockScaleMMAPlan")
	}
	if !isValidCUDAIdent(funcName) {
		return "", fmt.Errorf("mxfp4: invalid CUDA function identifier %q", funcName)
	}

	var b strings.Builder
	fmt.Fprintf(&b, "// Generated by mxfp4.BlockScaleMMAPlan.EmitCUDA (M=%d, N=%d, K=%d, arch=%s, hw_mma=%t)\n",
		p.cfg.M, p.cfg.N, p.cfg.K, p.cfg.TargetArch, p.hwMMA)
	b.WriteString("#ifndef MXFP4_BLOCK_SCALE_STDINT_TYPES\n")
	b.WriteString("#define MXFP4_BLOCK_SCALE_STDINT_TYPES\n")
	b.WriteString("typedef unsigned char uint8_t;\n")
	b.WriteString("typedef unsigned short uint16_t;\n")
	b.WriteString("typedef unsigned int uint32_t;\n")
	b.WriteString("#endif\n\n")

	fmt.Fprintf(&b, "__device__ __forceinline__ float %s_ue8m0_to_f32(uint8_t u) {\n", funcName)
	b.WriteString("    if (u == 0xffu) {\n")
	b.WriteString("        return __uint_as_float(0x7fffffffu);\n")
	b.WriteString("    }\n")
	b.WriteString("    if (u == 0u) {\n")
	b.WriteString("        return __uint_as_float(0x00400000u);\n")
	b.WriteString("    }\n")
	b.WriteString("    return __uint_as_float(((uint32_t)u) << 23);\n")
	b.WriteString("}\n\n")

	fmt.Fprintf(&b, "__device__ __forceinline__ float %s_e2m1_lut(uint32_t nib) {\n", funcName)
	b.WriteString("    const float lut[16] = {\n")
	b.WriteString("        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,\n")
	b.WriteString("        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f\n")
	b.WriteString("    };\n")
	b.WriteString("    return lut[nib & 0xfu];\n")
	b.WriteString("}\n\n")

	fmt.Fprintf(&b, "__device__ __forceinline__ void %s_tile_m16n8k64(\n", funcName)
	b.WriteString("    float& d0, float& d1, float& d2, float& d3,\n")
	b.WriteString("    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n")
	b.WriteString("    uint32_t b0, uint32_t b1,\n")
	b.WriteString("    float c0, float c1, float c2, float c3,\n")
	b.WriteString("    uint32_t sfa, uint32_t sfb)\n")
	b.WriteString("{\n")
	b.WriteString("#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || " +
		"(defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300)\n")
	b.WriteString("    asm volatile(\n")
	b.WriteString("        \"mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 \"\n")
	b.WriteString("        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\\n\"\n")
	b.WriteString("        : \"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)\n")
	b.WriteString("        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3),\n")
	b.WriteString("          \"r\"(b0), \"r\"(b1),\n")
	b.WriteString("          \"f\"(c0), \"f\"(c1), \"f\"(c2), \"f\"(c3),\n")
	b.WriteString("          \"r\"(sfa), \"r\"(sfb)\n")
	b.WriteString("    );\n")
	// The fallback computes what the instruction does, one output element
	// per accumulator register, gathering the operands from the lanes the
	// PTX ISA m16n8k64 .e2m1 fragment layout puts them on: A[row][k] is
	// nibble k%8 of register (row/8)+2*(k/32) on lane (row%8)*4+(k%32)/8,
	// B[k][col] is nibble k%8 of register k/32 on lane col*4+(k%32)/8, and
	// d[i] is (row g+8*(i/2), col 2t+i%2). With selectors {0, 0} and 2X,
	// byte k/32 of sfa on lane (row%8)*4+row/8 scales A's row and byte k/32
	// of sfb on lane col*4 scales B's column. Register choices are uniform
	// across the warp, as __shfl_sync requires.
	b.WriteString("#else\n")
	b.WriteString("    const int lane = (int)(threadIdx.x & 31u);\n")
	b.WriteString("    const int g = lane >> 2, t = lane & 3;\n")
	b.WriteString("    const float c[4] = {c0, c1, c2, c3};\n")
	b.WriteString("    float d[4];\n")
	b.WriteString("    for (int i = 0; i < 4; ++i) {\n")
	b.WriteString("        const int row = g + 8 * (i >> 1), col = 2 * t + (i & 1);\n")
	b.WriteString("        const uint32_t row_sf = __shfl_sync(0xffffffffu, sfa, (row & 7) * 4 + (row >> 3));\n")
	b.WriteString("        const uint32_t col_sf = __shfl_sync(0xffffffffu, sfb, col * 4);\n")
	b.WriteString("        float acc = c[i];\n")
	b.WriteString("        for (int k = 0; k < 64; ++k) {\n")
	b.WriteString("            const int areg = (row >> 3) + 2 * (k >> 5);\n")
	b.WriteString("            const uint32_t aw = areg == 0 ? a0 : areg == 1 ? a1 : areg == 2 ? a2 : a3;\n")
	b.WriteString("            const uint32_t av = __shfl_sync(0xffffffffu, aw, (row & 7) * 4 + ((k & 31) >> 3));\n")
	b.WriteString("            const uint32_t bv = __shfl_sync(0xffffffffu, k < 32 ? b0 : b1, col * 4 + ((k & 31) >> 3));\n")
	b.WriteString("            const int sh = 4 * (k & 7), sb = 8 * (k >> 5);\n")
	fmt.Fprintf(&b, "            acc += %[1]s_e2m1_lut(av >> sh) * %[1]s_ue8m0_to_f32((uint8_t)(row_sf >> sb)) *\n", funcName)
	fmt.Fprintf(&b, "                   %[1]s_e2m1_lut(bv >> sh) * %[1]s_ue8m0_to_f32((uint8_t)(col_sf >> sb));\n", funcName)
	b.WriteString("        }\n")
	b.WriteString("        d[i] = acc;\n")
	b.WriteString("    }\n")
	b.WriteString("    d0 = d[0];\n")
	b.WriteString("    d1 = d[1];\n")
	b.WriteString("    d2 = d[2];\n")
	b.WriteString("    d3 = d[3];\n")
	b.WriteString("#endif\n")
	b.WriteString("}\n\n")

	fmt.Fprintf(&b, "__device__ __forceinline__ void %s(\n", funcName)
	b.WriteString("    const uint8_t* __restrict__ a_blocks,\n")
	b.WriteString("    const uint8_t* __restrict__ b_blocks,\n")
	b.WriteString("    float* __restrict__ c_out)\n")
	b.WriteString("{\n")
	fmt.Fprintf(&b, "    const int M_DIM = %d;\n", p.cfg.M)
	fmt.Fprintf(&b, "    const int N_DIM = %d;\n", p.cfg.N)
	fmt.Fprintf(&b, "    const int K_BLOCKS = %d;\n", p.cfg.K/DefaultGroupSize)
	b.WriteString("    for (int idx = threadIdx.x; idx < M_DIM * N_DIM; idx += blockDim.x) {\n")
	b.WriteString("        int m = idx / N_DIM;\n")
	b.WriteString("        int n = idx % N_DIM;\n")
	b.WriteString("        float acc = 0.0f;\n")
	b.WriteString("        for (int kb = 0; kb < K_BLOCKS; ++kb) {\n")
	b.WriteString("            const uint8_t* ab = a_blocks + (m * K_BLOCKS + kb) * 17;\n")
	b.WriteString("            const uint8_t* bb = b_blocks + (n * K_BLOCKS + kb) * 17;\n")
	fmt.Fprintf(&b, "            float sa = %s_ue8m0_to_f32(ab[16]);\n", funcName)
	fmt.Fprintf(&b, "            float sb = %s_ue8m0_to_f32(bb[16]);\n", funcName)
	b.WriteString("            float block_sum = 0.0f;\n")
	b.WriteString("            #pragma unroll\n")
	b.WriteString("            for (int i = 0; i < 16; ++i) {\n")
	b.WriteString("                uint8_t pa = ab[i];\n")
	b.WriteString("                uint8_t pb = bb[i];\n")
	fmt.Fprintf(&b, "                block_sum += %s_e2m1_lut(pa & 0xfu) * %s_e2m1_lut(pb & 0xfu);\n", funcName, funcName)
	fmt.Fprintf(&b, "                block_sum += %s_e2m1_lut(pa >> 4) * %s_e2m1_lut(pb >> 4);\n", funcName, funcName)
	b.WriteString("            }\n")
	b.WriteString("            acc += block_sum * (sa * sb);\n")
	b.WriteString("        }\n")
	b.WriteString("        c_out[idx] = acc;\n")
	b.WriteString("    }\n")
	b.WriteString("}\n")

	return b.String(), nil
}
