package cudaoptim

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// LoRAConfig configures an inline low-rank adaptation (LoRA) task with frozen
// BF16 base weights, FP32 master adapters A [Rank x InDim] and B [OutDim x Rank],
// optional warp-level Tensor Core PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
// code generation, and optional double-buffered shadow banks (A_serve[2], B_serve[2])
// for tear-free concurrent inference.
type LoRAConfig struct {
	InDim                int
	OutDim               int
	Rank                 int
	Alpha                float32
	LearningRate         float32
	WeightDecay          float32
	UseTensorCoreMMA     bool
	DoubleBufferedShadow bool
}

// Validate checks that every dimension and hyperparameter in c is valid and
// aligned for m16n8k16 Tensor Core tiles.
func (c LoRAConfig) Validate() error {
	if c.InDim <= 0 || c.InDim%16 != 0 {
		return fmt.Errorf("cudaoptim: lora in_dim must be a positive multiple of 16, got %d", c.InDim)
	}
	if c.OutDim <= 0 || c.OutDim%8 != 0 {
		return fmt.Errorf("cudaoptim: lora out_dim must be a positive multiple of 8, got %d", c.OutDim)
	}
	if c.Rank <= 0 || c.Rank%8 != 0 {
		return fmt.Errorf("cudaoptim: lora rank must be a positive multiple of 8, got %d", c.Rank)
	}
	if !isFinite32(c.Alpha) || c.Alpha <= 0 {
		return fmt.Errorf("cudaoptim: lora alpha must be finite and > 0, got %v", c.Alpha)
	}
	if !isFinite32(c.LearningRate) || c.LearningRate <= 0 {
		return fmt.Errorf("cudaoptim: lora learning rate must be finite and > 0, got %v", c.LearningRate)
	}
	if !isFinite32(c.WeightDecay) || c.WeightDecay < 0 {
		return fmt.Errorf("cudaoptim: lora weight decay must be finite and >= 0, got %v", c.WeightDecay)
	}
	return nil
}

// Scale returns the LoRA scaling factor Alpha / Rank.
func (c LoRAConfig) Scale() float32 {
	if c.Rank <= 0 {
		return 0
	}
	return c.Alpha / float32(c.Rank)
}

// Float32ToBF16 converts a float32 scalar to round-to-nearest-even IEEE-754
// bfloat16 bits.
func Float32ToBF16(f float32) uint16 {
	return EncodeBF16RNE(f)
}

// BF16ToFloat32 converts IEEE-754 bfloat16 bits to float32.
func BF16ToFloat32(b uint16) float32 {
	return DecodeBF16(b)
}

// LoRATask represents a validated online LoRA forward, backward, and inline
// optimizer task suitable for persistent megakernel CTAs.
type LoRATask struct {
	cfg LoRAConfig
}

// NewLoRATask validates cfg and returns a configured LoRATask.
func NewLoRATask(cfg LoRAConfig) (*LoRATask, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	return &LoRATask{cfg: cfg}, nil
}

// Config returns the task's validated configuration.
func (t *LoRATask) Config() LoRAConfig {
	return t.cfg
}

// AdapterParams returns the total number of trainable LoRA parameters across
// A [Rank x InDim] and B [OutDim x Rank].
func (t *LoRATask) AdapterParams() int {
	return t.cfg.Rank*t.cfg.InDim + t.cfg.OutDim*t.cfg.Rank
}

// ShadowBanks returns the number of BF16 serving banks maintained for the
// low-rank adapters (2 when DoubleBufferedShadow is enabled, 1 otherwise).
func (t *LoRATask) ShadowBanks() int {
	if t.cfg.DoubleBufferedShadow {
		return 2
	}
	return 1
}

// AdapterBytes returns the total byte footprint of the FP32 master weights
// (A_master and B_master, 4 bytes per element) plus the BF16 working/shadow
// banks (2 bytes per element per bank).
func (t *LoRATask) AdapterBytes() int {
	params := t.AdapterParams()
	fp32MasterBytes := params * 4
	bf16ShadowBytes := params * 2 * t.ShadowBanks()
	return fp32MasterBytes + bf16ShadowBytes
}

// FLOPsPerToken returns the total floating-point operations for batchSize
// tokens across the frozen base GEMM, the LoRA low-rank forward path, and the
// inline LoRA backward + weight-decay update.
func (t *LoRATask) FLOPsPerToken(batchSize int) int64 {
	if batchSize <= 0 {
		return 0
	}
	b := int64(batchSize)
	inDim := int64(t.cfg.InDim)
	outDim := int64(t.cfg.OutDim)
	rank := int64(t.cfg.Rank)
	adapterParams := rank*inDim + outDim*rank

	baseFwd := 2 * b * inDim * outDim
	loraFwd := 2 * b * adapterParams
	baseBwdDX := 2 * b * inDim * outDim
	loraBwd := 4 * b * adapterParams
	inlineOpt := 4 * adapterParams
	return baseFwd + loraFwd + baseBwdDX + loraBwd + inlineOpt
}

// SimulateStep executes a deterministic host reference of one fused LoRA
// forward pass, backward gradient computation, and inline decoupled weight
// decay + SGD update on FP32 master adapters aMaster [Rank x InDim] and
// bMaster [OutDim x Rank] while keeping baseWBF16 [OutDim x InDim] frozen.
//
// Input x has shape [batchSize x InDim] and upstream gradient dy has shape
// [batchSize x OutDim], where batchSize = len(x) / InDim >= 1. Both aMaster
// and bMaster are quantized to BF16 working weights during the forward and
// backward passes to match the Tensor Core mma.sync data path, and updated in
// FP32 in-place.
func (t *LoRATask) SimulateStep(
	x, dy []float32,
	baseWBF16 []uint16,
	aMaster, bMaster []float32,
) (y, dx []float32, lossGradNorm float32, err error) {
	inDim := t.cfg.InDim
	outDim := t.cfg.OutDim
	rank := t.cfg.Rank

	if len(x) == 0 || len(x)%inDim != 0 {
		return nil, nil, 0, fmt.Errorf("cudaoptim: x length %d must be a positive multiple of in_dim %d", len(x), inDim)
	}
	batchSize := len(x) / inDim
	if len(dy) != batchSize*outDim {
		return nil, nil, 0, fmt.Errorf("cudaoptim: dy length %d does not match batch %d * out_dim %d", len(dy), batchSize, outDim)
	}
	if len(baseWBF16) != outDim*inDim {
		return nil, nil, 0, fmt.Errorf("cudaoptim: baseWBF16 length %d does not match out_dim*in_dim %d", len(baseWBF16), outDim*inDim)
	}
	if len(aMaster) != rank*inDim {
		return nil, nil, 0, fmt.Errorf("cudaoptim: aMaster length %d does not match rank*in_dim %d", len(aMaster), rank*inDim)
	}
	if len(bMaster) != outDim*rank {
		return nil, nil, 0, fmt.Errorf("cudaoptim: bMaster length %d does not match out_dim*rank %d", len(bMaster), outDim*rank)
	}

	for i, v := range x {
		if !isFinite32(v) {
			return nil, nil, 0, fmt.Errorf("cudaoptim: non-finite x at index %d", i)
		}
	}
	for i, v := range dy {
		if !isFinite32(v) {
			return nil, nil, 0, fmt.Errorf("cudaoptim: non-finite dy at index %d", i)
		}
	}
	for i, v := range aMaster {
		if !isFinite32(v) {
			return nil, nil, 0, fmt.Errorf("cudaoptim: non-finite aMaster at index %d", i)
		}
	}
	for i, v := range bMaster {
		if !isFinite32(v) {
			return nil, nil, 0, fmt.Errorf("cudaoptim: non-finite bMaster at index %d", i)
		}
	}

	// Materialize RNE BF16 working weights from FP32 master adapters.
	aWork := make([]float32, len(aMaster))
	for i, v := range aMaster {
		aWork[i] = BF16ToFloat32(Float32ToBF16(v))
	}
	bWork := make([]float32, len(bMaster))
	for i, v := range bMaster {
		bWork[i] = BF16ToFloat32(Float32ToBF16(v))
	}

	scale := t.cfg.Scale()
	y = make([]float32, batchSize*outDim)
	h := make([]float32, batchSize*rank)

	// Forward pass: y = x @ W_base^T + scale * (x @ A_work^T) @ B_work^T
	for b := range batchSize {
		xRow := x[b*inDim : (b+1)*inDim]
		hRow := h[b*rank : (b+1)*rank]
		yRow := y[b*outDim : (b+1)*outDim]

		for r := range rank {
			aRow := aWork[r*inDim : (r+1)*inDim]
			var sum float32
			for i := range inDim {
				sum += xRow[i] * aRow[i]
			}
			hRow[r] = sum
		}

		for o := range outDim {
			wRow := baseWBF16[o*inDim : (o+1)*inDim]
			var baseSum float32
			for i := range inDim {
				baseSum += xRow[i] * BF16ToFloat32(wRow[i])
			}
			bRow := bWork[o*rank : (o+1)*rank]
			var loraSum float32
			for r := range rank {
				loraSum += hRow[r] * bRow[r]
			}
			yRow[o] = baseSum + scale*loraSum
		}
	}

	// Backward pass: compute gradients dA, dB, and input gradient dx.
	dA := make([]float32, rank*inDim)
	dB := make([]float32, outDim*rank)
	dx = make([]float32, batchSize*inDim)
	invBatch := 1.0 / float32(batchSize)

	for b := range batchSize {
		xRow := x[b*inDim : (b+1)*inDim]
		hRow := h[b*rank : (b+1)*rank]
		dyRow := dy[b*outDim : (b+1)*outDim]
		dxRow := dx[b*inDim : (b+1)*inDim]

		dh := make([]float32, rank)
		for o := range outDim {
			dyo := dyRow[o]
			scaledDyo := dyo * scale * invBatch
			bRow := bWork[o*rank : (o+1)*rank]
			dBRow := dB[o*rank : (o+1)*rank]
			for r := range rank {
				dBRow[r] += scaledDyo * hRow[r]
				dh[r] += dyo * scale * bRow[r]
			}
			wRow := baseWBF16[o*inDim : (o+1)*inDim]
			for i := range inDim {
				dxRow[i] += dyo * BF16ToFloat32(wRow[i])
			}
		}

		for r := range rank {
			dhr := dh[r]
			dhrBatch := dhr * invBatch
			aRow := aWork[r*inDim : (r+1)*inDim]
			dARow := dA[r*inDim : (r+1)*inDim]
			for i := range inDim {
				dARow[i] += dhrBatch * xRow[i]
				dxRow[i] += dhr * aRow[i]
			}
		}
	}

	var gradNormSq float64
	for _, g := range dA {
		gf := float64(g)
		gradNormSq += gf * gf
	}
	for _, g := range dB {
		gf := float64(g)
		gradNormSq += gf * gf
	}
	norm := math.Sqrt(gradNormSq)
	if math.IsNaN(norm) || math.IsInf(norm, 0) {
		return nil, nil, 0, errors.New("cudaoptim: non-finite lora gradient norm")
	}
	lossGradNorm = float32(norm)

	// Decoupled weight decay + inline SGD step on FP32 master weights.
	lr := float64(t.cfg.LearningRate)
	wd := float64(t.cfg.WeightDecay)
	decay := 1.0 - lr*wd
	for i, p := range aMaster {
		aMaster[i] = float32(float64(p)*decay - lr*float64(dA[i]))
	}
	for i, p := range bMaster {
		bMaster[i] = float32(float64(p)*decay - lr*float64(dB[i]))
	}

	return y, dx, lossGradNorm, nil
}

// EmitCUDA generates a self-contained CUDA C++ snippet defining the inline
// device function funcName for executing the frozen-base + low-rank LoRA
// projection, backward pass, FP32 master update, and optional double-buffered
// BF16 shadow bank publish.
func (t *LoRATask) EmitCUDA(funcName string) (string, error) {
	if !isValidCIdent(funcName) {
		return "", fmt.Errorf("cudaoptim: invalid CUDA function identifier %q", funcName)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "// Generated by cudaoptim.LoRATask.EmitCUDA (in=%d, out=%d, rank=%d, scale=%.6gf, mma=%t, shadow=%t)\n",
		t.cfg.InDim, t.cfg.OutDim, t.cfg.Rank, t.cfg.Scale(), t.cfg.UseTensorCoreMMA, t.cfg.DoubleBufferedShadow)
	b.WriteString("#ifndef CUDAOPTIM_STDINT_TYPES_DEFINED\n#define CUDAOPTIM_STDINT_TYPES_DEFINED\ntypedef unsigned short uint16_t;\ntypedef unsigned int uint32_t;\n#endif\n\n")

	fmt.Fprintf(&b, "__device__ __forceinline__ uint16_t %s_f32_to_bf16_rne(float v) {\n", funcName)
	b.WriteString("    uint32_t u = __float_as_uint(v);\n")
	b.WriteString("    if ((u & 0x7fffffffu) > 0x7f800000u) {\n")
	b.WriteString("        return (uint16_t)(0x7fc0u | ((u >> 16) & 0x8000u));\n")
	b.WriteString("    }\n")
	b.WriteString("    u += 0x7fffu + ((u >> 16) & 1u);\n")
	b.WriteString("    return (uint16_t)(u >> 16);\n")
	b.WriteString("}\n\n")

	fmt.Fprintf(&b, "__device__ __forceinline__ float %s_bf16_to_f32(uint16_t b) {\n", funcName)
	b.WriteString("    return __uint_as_float(((uint32_t)b) << 16);\n")
	b.WriteString("}\n\n")

	if t.cfg.UseTensorCoreMMA {
		fmt.Fprintf(&b, "__device__ __forceinline__ void %s_mma_m16n8k16_bf16(\n", funcName)
		b.WriteString("    float& d0, float& d1, float& d2, float& d3,\n")
		b.WriteString("    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n")
		b.WriteString("    uint32_t b0, uint32_t b1,\n")
		b.WriteString("    float c0, float c1, float c2, float c3)\n")
		b.WriteString("{\n")
		b.WriteString("#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)\n")
		b.WriteString("    asm volatile(\n")
		b.WriteString("        \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n")
		b.WriteString("        \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\\n\"\n")
		b.WriteString("        : \"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)\n")
		b.WriteString("        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3),\n")
		b.WriteString("          \"r\"(b0), \"r\"(b1),\n")
		b.WriteString("          \"f\"(c0), \"f\"(c1), \"f\"(c2), \"f\"(c3)\n")
		b.WriteString("    );\n")
		b.WriteString("#else\n")
		b.WriteString("    d0 = c0; d1 = c1; d2 = c2; d3 = c3;\n")
		b.WriteString("#endif\n")
		b.WriteString("}\n\n")
	}

	fmt.Fprintf(&b, "__device__ __forceinline__ void %s(\n", funcName)
	b.WriteString("    const float* __restrict__ x,\n")
	b.WriteString("    const float* __restrict__ dy,\n")
	b.WriteString("    const uint16_t* __restrict__ base_w_bf16,\n")
	b.WriteString("    float* __restrict__ a_master,\n")
	b.WriteString("    float* __restrict__ b_master,\n")
	if t.cfg.DoubleBufferedShadow {
		b.WriteString("    uint16_t* __restrict__ A_serve_0,\n")
		b.WriteString("    uint16_t* __restrict__ A_serve_1,\n")
		b.WriteString("    uint16_t* __restrict__ B_serve_0,\n")
		b.WriteString("    uint16_t* __restrict__ B_serve_1,\n")
	} else {
		b.WriteString("    uint16_t* __restrict__ a_work_bf16,\n")
		b.WriteString("    uint16_t* __restrict__ b_work_bf16,\n")
	}
	b.WriteString("    float* __restrict__ y,\n")
	b.WriteString("    float* __restrict__ dx,\n")
	b.WriteString("    float* __restrict__ scratch_h,\n")
	b.WriteString("    int step)\n")
	b.WriteString("{\n")
	fmt.Fprintf(&b, "    const int IN_DIM = %d;\n", t.cfg.InDim)
	fmt.Fprintf(&b, "    const int OUT_DIM = %d;\n", t.cfg.OutDim)
	fmt.Fprintf(&b, "    const int RANK = %d;\n", t.cfg.Rank)
	fmt.Fprintf(&b, "    const float SCALE = %.6ff;\n", t.cfg.Scale())
	fmt.Fprintf(&b, "    const float LR = %.6ff;\n", t.cfg.LearningRate)
	fmt.Fprintf(&b, "    const float DECAY = %.6ff;\n", float32(1.0-float64(t.cfg.LearningRate)*float64(t.cfg.WeightDecay)))

	if t.cfg.DoubleBufferedShadow {
		b.WriteString("    uint16_t* A_serve[2] = { A_serve_0, A_serve_1 };\n")
		b.WriteString("    uint16_t* B_serve[2] = { B_serve_0, B_serve_1 };\n")
		b.WriteString("    const int active_bank = step & 1;\n")
		b.WriteString("    const int next_bank = (step + 1) & 1;\n")
		b.WriteString("    const uint16_t* a_active = A_serve[active_bank];\n")
		b.WriteString("    const uint16_t* b_active = B_serve[active_bank];\n")
		b.WriteString("    uint16_t* a_publish = A_serve[next_bank];\n")
		b.WriteString("    uint16_t* b_publish = B_serve[next_bank];\n")
	} else {
		b.WriteString("    const uint16_t* a_active = a_work_bf16;\n")
		b.WriteString("    const uint16_t* b_active = b_work_bf16;\n")
		b.WriteString("    uint16_t* a_publish = a_work_bf16;\n")
		b.WriteString("    uint16_t* b_publish = b_work_bf16;\n")
	}

	b.WriteString("\n    // Stage 1: Low-rank forward h = x @ A_active^T\n")
	b.WriteString("    for (int r = threadIdx.x; r < RANK; r += blockDim.x) {\n")
	b.WriteString("        float acc = 0.0f;\n")
	b.WriteString("        const uint16_t* a_row = a_active + r * IN_DIM;\n")
	b.WriteString("        for (int i = 0; i < IN_DIM; ++i) {\n")
	fmt.Fprintf(&b, "            acc += x[i] * %s_bf16_to_f32(a_row[i]);\n", funcName)
	b.WriteString("        }\n")
	b.WriteString("        scratch_h[r] = acc;\n")
	b.WriteString("    }\n")
	b.WriteString("    __syncthreads();\n\n")

	b.WriteString("    // Stage 2: Frozen base GEMM + scaled LoRA B projection\n")
	b.WriteString("    for (int o = threadIdx.x; o < OUT_DIM; o += blockDim.x) {\n")
	b.WriteString("        float base_acc = 0.0f;\n")
	b.WriteString("        const uint16_t* w_row = base_w_bf16 + o * IN_DIM;\n")
	b.WriteString("        for (int i = 0; i < IN_DIM; ++i) {\n")
	fmt.Fprintf(&b, "            base_acc += x[i] * %s_bf16_to_f32(w_row[i]);\n", funcName)
	b.WriteString("        }\n")
	b.WriteString("        float lora_acc = 0.0f;\n")
	b.WriteString("        const uint16_t* b_row = b_active + o * RANK;\n")
	b.WriteString("        for (int r = 0; r < RANK; ++r) {\n")
	fmt.Fprintf(&b, "            lora_acc += scratch_h[r] * %s_bf16_to_f32(b_row[r]);\n", funcName)
	b.WriteString("        }\n")
	b.WriteString("        y[o] = base_acc + SCALE * lora_acc;\n")
	b.WriteString("    }\n")
	b.WriteString("    __syncthreads();\n\n")

	b.WriteString("    // Stage 3: Inline LoRA backward + decoupled weight-decay master update\n")
	b.WriteString("    for (int idx = threadIdx.x; idx < RANK * IN_DIM; idx += blockDim.x) {\n")
	b.WriteString("        int r = idx / IN_DIM;\n")
	b.WriteString("        int i = idx % IN_DIM;\n")
	b.WriteString("        float dh_r = 0.0f;\n")
	b.WriteString("        for (int o = 0; o < OUT_DIM; ++o) {\n")
	fmt.Fprintf(&b, "            dh_r += dy[o] * SCALE * %s_bf16_to_f32(b_active[o * RANK + r]);\n", funcName)
	b.WriteString("        }\n")
	b.WriteString("        float grad_a = dh_r * x[i];\n")
	b.WriteString("        float updated_a = a_master[idx] * DECAY - LR * grad_a;\n")
	b.WriteString("        a_master[idx] = updated_a;\n")
	fmt.Fprintf(&b, "        a_publish[idx] = %s_f32_to_bf16_rne(updated_a);\n", funcName)
	b.WriteString("    }\n")
	b.WriteString("    for (int idx = threadIdx.x; idx < OUT_DIM * RANK; idx += blockDim.x) {\n")
	b.WriteString("        int o = idx / RANK;\n")
	b.WriteString("        int r = idx % RANK;\n")
	b.WriteString("        float grad_b = dy[o] * SCALE * scratch_h[r];\n")
	b.WriteString("        float updated_b = b_master[idx] * DECAY - LR * grad_b;\n")
	b.WriteString("        b_master[idx] = updated_b;\n")
	fmt.Fprintf(&b, "        b_publish[idx] = %s_f32_to_bf16_rne(updated_b);\n", funcName)
	b.WriteString("    }\n")
	b.WriteString("    for (int i = threadIdx.x; i < IN_DIM; i += blockDim.x) {\n")
	b.WriteString("        float dx_acc = 0.0f;\n")
	b.WriteString("        for (int o = 0; o < OUT_DIM; ++o) {\n")
	fmt.Fprintf(&b, "            dx_acc += dy[o] * %s_bf16_to_f32(base_w_bf16[o * IN_DIM + i]);\n", funcName)
	b.WriteString("        }\n")
	b.WriteString("        dx[i] = dx_acc;\n")
	b.WriteString("    }\n")
	b.WriteString("    __syncthreads();\n")
	b.WriteString("    __threadfence();\n")
	b.WriteString("}\n")

	return b.String(), nil
}
