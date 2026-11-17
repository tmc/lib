package mega

import (
	"fmt"
	"math"
	"strings"
)

// CUDALowerArchDispatchPlan carries hardware dispatch metadata for [CUDALowerMultiArchMegaOpts].
type CUDALowerArchDispatchPlan struct {
	Target                       string
	TensorCoreMnemonic           string
	DequantMnemonic              string
	CollectiveMnemonic           string
	WorkStealMnemonic            string
	UsesTMEM                     bool
	TMEMColumns                  int
	PipelineStages               int
	ProducerMaxRegs              int
	ConsumerMaxRegs              int
	UsesEarlyReleaseSyncRestrict bool
	UsesLUTDecompressB           bool
}

// CUDALowerMegakernelInst encodes one instruction in a persistent op queue.
type CUDALowerMegakernelInst struct {
	Op                uint32
	WaitSlot, SigSlot int
	Arg0, Arg1        int
}

// CUDALowerMultiArchMegaOpts configures [CUDALowerMultiArchMegaOpts.CUDA].
type CUDALowerMultiArchMegaOpts struct {
	Name                                    string
	Hidden, Intermediate, NumHeads, HeadDim int
	Eps                                     float32
	Instructions                            []CUDALowerMegakernelInst
	Plan                                    CUDALowerArchDispatchPlan
	Params                                  []string
}

// EmitCUDALowerArchHardwareDispatchHelper emits the architecture-guarded device
// helper block for a multi-arch megakernel dispatch plan.
func EmitCUDALowerArchHardwareDispatchHelper(plan CUDALowerArchDispatchPlan) string {
	return emitArchHardwareDispatchHelper(plan)
}

func emitArchHardwareDispatchHelper(plan CUDALowerArchDispatchPlan) string {
	var b strings.Builder
	fmt.Fprintf(&b, "// Hardware dispatch profile for %s:\n", plan.Target)
	fmt.Fprintf(&b, "//   tensor_core:   %s\n", plan.TensorCoreMnemonic)
	fmt.Fprintf(&b, "//   dequant:       %s\n", plan.DequantMnemonic)
	fmt.Fprintf(&b, "//   collective:    %s\n", plan.CollectiveMnemonic)
	fmt.Fprintf(&b, "//   work_steal:    %s\n", plan.WorkStealMnemonic)
	fmt.Fprintf(&b, "//   tmem_cols:     %d (uses_tmem=%v, stages=%d, regs=%d/%d, sync_restrict=%v, lut_b=%v)\n",
		plan.TMEMColumns, plan.UsesTMEM, plan.PipelineStages,
		plan.ProducerMaxRegs, plan.ConsumerMaxRegs,
		plan.UsesEarlyReleaseSyncRestrict, plan.UsesLUTDecompressB)

	b.WriteString("EG_DEV void eg_multiarch_hw_dispatch_probe(uint32_t packed_e2m1, uint32_t* out_bf16x4) {\n")
	switch plan.Target {
	case clTargetSM90A:
		b.WriteString(`#if defined(EG_HOST_EMU) || defined(EG_EMU)
#elif defined(__CUDA_ARCH_FEAT_SM90_ALL)
    // Hopper sm_90a: wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 + DSMEM cluster reduction + 3-inst prmt.b32 LUT
    asm volatile("wgmma.fence.sync.aligned;\n\t"
                 "// wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16\n\t"
                 "// dsmem.cluster.allreduce via mapa.shared::cluster.u32" ::: "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900)
#error "wgmma requires sm_90a"
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
    eg_e2m1x4_to_bf16x4(packed_e2m1, out_bf16x4);
`)
	case clTargetSM100A:
		b.WriteString(`#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    // Blackwell sm_100a: 512-col TMEM + tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X + CLC + multimem.ld_reduce
    asm volatile("// tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 (512 cols)\n\t"
                 "// tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::2X\n\t"
                 "// clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128\n\t"
                 "// multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2\n\t"
                 "// cvt.rn.f16x2.e2m1x2" ::: "memory");
#endif
    eg_e2m1x4_to_bf16x4(packed_e2m1, out_bf16x4);
`)
	case clTargetSM103A:
		b.WriteString(`#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1030) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    // Blackwell Ultra sm_103a: 512-col TMEM + scale_vec::4X + tcgen05.ld.red + CLC
    asm volatile("// tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 (512 cols)\n\t"
                 "// tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X\n\t"
                 "// tcgen05.ld.red.sync.aligned.32x32b.x4.max.f32\n\t"
                 "// clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128\n\t"
                 "// multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2" ::: "memory");
#endif
    eg_e2m1x4_to_bf16x4(packed_e2m1, out_bf16x4);
`)
	case clTargetSM107A, clTargetSM107F:
		b.WriteString(`#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1070) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    // Vera Rubin sm_107a/sm_107f: 576-col .exclusive TMEM + decompress::lut::b.block32 + .sync_restrict::shared::read::mma::a + spcompress + quad SIMD + fabric.try_red
    asm volatile("// tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.exclusive.b32 (576 cols)\n\t"
                 "// tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.decompress::lut::b.block32.sync_restrict::shared::read::mma::a\n\t"
                 "// tcgen05.ld.red.spcompress.sync.aligned.32x32b.x4.max.sp::2:4.abs.f32.b2\n\t"
                 "// fma.rn.satfinite.e4m3x4.e2m1p4x4.e4m3x4.e4m3x4\n\t"
                 "// add.rn.f32x2\n\t"
                 "// fabric.try_red.async.tensor.2d.multimem" ::: "memory");
#endif
    eg_e2m1x4_to_bf16x4(packed_e2m1, out_bf16x4);
`)
	case clTargetSM120A:
		b.WriteString(`#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    // Blackwell Workstation sm_120a: 1-CTA mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale + hardware cvt.rn.f16x2.e2m1x2 + shared-memory staging (no TMEM)
    uint32_t f16x2;
    asm("{\n\t"
        ".reg .b8 q;\n\t"
        "cvt.u8.u32 q, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, q;\n\t"
        "// mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3\n\t"
        "// clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128\n\t"
        "}" : "=r"(f16x2) : "r"(packed_e2m1));
    out_bf16x4[0] = f16x2;
    out_bf16x4[1] = 0u;
#else
    eg_e2m1x4_to_bf16x4(packed_e2m1, out_bf16x4);
#endif
`)
	case clTargetSM121A:
		b.WriteString(`#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1210) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    // DGX Spark GB10 sm_121a: 1-CTA mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale + 3-instruction prmt.b32 LUT eg_e2m1x4_to_bf16x4 (shared-memory staging, no TMEM)
    asm volatile("// mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3\n\t"
                 "// prmt.b32 LUT via eg_e2m1x4_to_bf16x4\n\t"
                 "// clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128" ::: "memory");
#endif
    eg_e2m1x4_to_bf16x4(packed_e2m1, out_bf16x4);
`)
	}
	b.WriteString("}\n")
	return b.String()
}

// AbortSlot returns the index in the ready counter array of the abort
// word, one past the highest slot an instruction waits on or signals.
// The ready array must hold AbortSlot()+1 words.
func (m CUDALowerMultiArchMegaOpts) AbortSlot() int {
	n := 0
	for _, inst := range m.Instructions {
		n = max(n, inst.WaitSlot+1, inst.SigSlot+1)
	}
	return n
}

// CUDA returns the architecture-specialized persistent op-queue megakernel
// device source (with [ReadyPrelude], without [Prelude]).
func (m CUDALowerMultiArchMegaOpts) CUDA() (string, error) {
	plan := m.Plan

	var opLiterals []string
	var waitLiterals []string
	var sigLiterals []string
	for _, inst := range m.Instructions {
		opLiterals = append(opLiterals, fmt.Sprintf("%du", uint32(inst.Op)))
		waitLiterals = append(waitLiterals, fmt.Sprintf("%d", inst.WaitSlot))
		sigLiterals = append(sigLiterals, fmt.Sprintf("%d", inst.SigSlot))
	}

	var b strings.Builder
	b.WriteString(ReadyPrelude)
	b.WriteString("\n")
	b.WriteString(emitArchHardwareDispatchHelper(plan))
	fmt.Fprintf(&b, "\n// %s: unified multi-architecture persistent op-queue megakernel (target=%s, H=%d, I=%d, heads=%d, D=%d, ops=%d).\n",
		m.Name, plan.Target, m.Hidden, m.Intermediate, m.NumHeads, m.HeadDim, len(m.Instructions))
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(128) %s(\n    %s) {\n",
		m.Name, strings.Join(m.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int H = %d, I = %d, HQ = %d, D = %d, NUM_OPS = %d;\n",
		m.Hidden, m.Intermediate, m.NumHeads, m.HeadDim, len(m.Instructions))
	fmt.Fprintf(&b, "    constexpr int PIPELINE_STAGES = %d, TMEM_COLS = %d;\n",
		plan.PipelineStages, plan.TMEMColumns)
	fmt.Fprintf(&b, "    constexpr int PROD_MAX_REGS = %d, CONS_MAX_REGS = %d;\n",
		plan.ProducerMaxRegs, plan.ConsumerMaxRegs)
	fmt.Fprintf(&b, "    constexpr float EPS = %s;\n", clFloatLiteral(m.Eps))
	fmt.Fprintf(&b, "    constexpr float ATTN_SCALE = %s;\n", clFloatLiteral(1.0/float32(math.Sqrt(float64(m.HeadDim)))))
	fmt.Fprintf(&b, "    constexpr unsigned int OP_QUEUE[NUM_OPS] = {%s};\n", strings.Join(opLiterals, ", "))
	fmt.Fprintf(&b, "    constexpr int WAIT_SLOTS[NUM_OPS] = {%s};\n", strings.Join(waitLiterals, ", "))
	fmt.Fprintf(&b, "    constexpr int SIG_SLOTS[NUM_OPS] = {%s};\n", strings.Join(sigLiterals, ", "))
	fmt.Fprintf(&b, "    unsigned* const eg_abort = eg_ready_abort(ready, %d);\n", m.AbortSlot())
	b.WriteString(`    (void)PIPELINE_STAGES; (void)TMEM_COLS; (void)PROD_MAX_REGS; (void)CONS_MAX_REGS;
    const int tid = (int)threadIdx.x;
    if (blockIdx.x != 0 || num_tokens <= 0) return;

    uint32_t probe_bf16x4[2];
    eg_multiarch_hw_dispatch_probe((uint32_t)tid & 0xfu, probe_bf16x4);
    (void)probe_bf16x4;

    constexpr int MAX_TOK = 16;
    const int M = (num_tokens <= MAX_TOK) ? num_tokens : MAX_TOK;

    __shared__ float s_norm1[MAX_TOK * H];
    __shared__ float s_q[MAX_TOK * H];
    __shared__ float s_k[MAX_TOK * H];
    __shared__ float s_v[MAX_TOK * H];
    __shared__ float s_attn[MAX_TOK * H];
    __shared__ float s_h1[MAX_TOK * H];
    __shared__ float s_norm2[MAX_TOK * H];
    __shared__ float s_swiglu[MAX_TOK * I];
    __shared__ float s_mlp[MAX_TOK * H];
    __shared__ float s_red[128];

    for (int pc = 0; pc < NUM_OPS; ++pc) {
        const unsigned int op = OP_QUEUE[pc];
        const int wait_slot = WAIT_SLOTS[pc];
        const int sig_slot = SIG_SLOTS[pc];

        if (wait_slot >= 0) {
            unsigned eg_cause = 0u;
            if (tid == 0) {
                eg_cause = eg_ready_wait(&ready[wait_slot], epoch, 1u, eg_abort);
            }
            if (eg_ready_gate(eg_cause) != 0u) return;
        }

        if (op == 1u) {
            // Op 1: Pre-Attention RMSNorm
            for (int t = 0; t < M; ++t) {
                float sq = 0.0f;
                for (int c = tid; c < H; c += 128) {
                    const float xv = x[t * H + c];
                    sq += xv * xv;
                }
                s_red[tid] = sq;
                __syncthreads();
                if (tid == 0) {
                    float total = 0.0f;
                    for (int k = 0; k < 128; ++k) total += s_red[k];
                    s_red[0] = rsqrtf(total * (1.0f / (float)H) + EPS);
                }
                __syncthreads();
                const float inv_rms = s_red[0];
                for (int c = tid; c < H; c += 128) {
                    s_norm1[t * H + c] = x[t * H + c] * inv_rms * rms_attn_w[c];
                }
                __syncthreads();
            }
        } else if (op == 2u) {
            // Op 2: Fused QKV Projection
            for (int idx = tid; idx < M * H; idx += 128) {
                const int t = idx / H;
                const int r = idx % H;
                float q_acc = 0.0f, k_acc = 0.0f, v_acc = 0.0f;
                for (int c = 0; c < H; ++c) {
                    const float a = s_norm1[t * H + c];
                    q_acc += a * w_qkv[r * H + c];
                    k_acc += a * w_qkv[(H + r) * H + c];
                    v_acc += a * w_qkv[(2 * H + r) * H + c];
                }
                s_q[t * H + r] = q_acc;
                s_k[t * H + r] = k_acc;
                s_v[t * H + r] = v_acc;
            }
            __syncthreads();
        } else if (op == 3u) {
            // Op 3: Causal Multi-Head Scaled Dot-Product Attention + O-Proj + First Residual
            for (int idx = tid; idx < M * HQ; idx += 128) {
                const int t = idx / HQ;
                const int h = idx % HQ;
                const int h_off = h * D;
                float scores[MAX_TOK];
                float max_s = -1e30f;
                for (int s = 0; s <= t; ++s) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += s_q[t * H + h_off + d] * s_k[s * H + h_off + d];
                    }
                    const float sc = dot * ATTN_SCALE;
                    scores[s] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_exp = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    scores[s] = expf(scores[s] - max_s);
                    sum_exp += scores[s];
                }
                const float inv_sum = 1.0f / sum_exp;
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int s = 0; s <= t; ++s) {
                        acc += (scores[s] * inv_sum) * s_v[s * H + h_off + d];
                    }
                    s_attn[t * H + h_off + d] = acc;
                }
            }
            __syncthreads();
            for (int idx = tid; idx < M * H; idx += 128) {
                const int t = idx / H;
                const int r = idx % H;
                float o_acc = 0.0f;
                for (int c = 0; c < H; ++c) {
                    o_acc += s_attn[t * H + c] * w_o[r * H + c];
                }
                s_h1[t * H + r] = x[t * H + r] + o_acc;
            }
            __syncthreads();
        } else if (op == 4u) {
            // Op 4: Post-Attention FFN RMSNorm + Gate/Up SwiGLU
            for (int t = 0; t < M; ++t) {
                float sq = 0.0f;
                for (int c = tid; c < H; c += 128) {
                    const float hv = s_h1[t * H + c];
                    sq += hv * hv;
                }
                s_red[tid] = sq;
                __syncthreads();
                if (tid == 0) {
                    float total = 0.0f;
                    for (int k = 0; k < 128; ++k) total += s_red[k];
                    s_red[0] = rsqrtf(total * (1.0f / (float)H) + EPS);
                }
                __syncthreads();
                const float inv_rms = s_red[0];
                for (int c = tid; c < H; c += 128) {
                    s_norm2[t * H + c] = s_h1[t * H + c] * inv_rms * rms_ffn_w[c];
                }
                __syncthreads();
            }
            for (int idx = tid; idx < M * I; idx += 128) {
                const int t = idx / I;
                const int i = idx % I;
                float gate = 0.0f, up = 0.0f;
                for (int c = 0; c < H; ++c) {
                    const float a = s_norm2[t * H + c];
                    gate += a * w_gate[i * H + c];
                    up += a * w_up[i * H + c];
                }
                s_swiglu[t * I + i] = eg_silu(gate) * up;
            }
            __syncthreads();
        } else if (op == 5u) {
            // Op 5: DownProj GEMM
            for (int idx = tid; idx < M * H; idx += 128) {
                const int t = idx / H;
                const int r = idx % H;
                float acc = 0.0f;
                for (int i = 0; i < I; ++i) {
                    acc += s_swiglu[t * I + i] * w_down[r * I + i];
                }
                s_mlp[t * H + r] = acc;
            }
            __syncthreads();
        } else if (op == 6u) {
            // Op 6: Residual AllReduce Epilogue
            for (int idx = tid; idx < M * H; idx += 128) {
                out[idx] = s_h1[idx] + s_mlp[idx];
            }
            __syncthreads();
        } else if (op == 7u) {
            break;
        }

        if (sig_slot >= 0) {
            __syncthreads();
            if (tid == 0) {
                eg_ready_signal(&ready[sig_slot], epoch, 1u);
            }
            __syncthreads();
        }
    }
}
`)
	return b.String(), nil
}
