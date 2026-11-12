package main

import (
	_ "embed"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
)

//go:embed kernels.cu
var embeddedKernelsCU string

func init() {
	registerSubcommand("plan", runPlanCmd)
	registerSubcommand("compile", runCompileCmd)
}

// KernelsCUSource returns the embedded model-agnostic CUDA C++ megakernel source.
func KernelsCUSource() string {
	return embeddedKernelsCU
}

// KernelNames returns the exported CUDA C++ kernel entrypoint names in kernels.cu.
func KernelNames() []string {
	return []string{
		"mk_gemv_bf16_vec8",
		"mk_gemv_mxfp8_vec16",
		"mk_fused_gate_up_swiglu_bf16",
		"mk_fused_gate_up_act_bf16",
		"mk_mma_m16n8k16_bf16",
		"mk_tcgen05_mxfp8_gemm",
		"mk_grouped_moe_gemm_bf16",
		"mk_grouped_moe_gemm",
		"mk_nvlink_ep_dispatch",
		"mk_nvls_multimem_allreduce_bf16",
		"mk_nvls_multimem_combine",
		"mk_quantize_act_mxfp8_block32",
		"mk_quantize_act_fp8_per_token",
		"mk_grouped_shared_qkv_bf16",
		"mk_grouped_shared_gate_up_swiglu_bf16",
		"mk_grouped_shared_gate_up_swiglu_mxfp8",
		"mk_batched_gemm_small_m_bf16",
		"mk_batched_gemm_small_m_mxfp8",
		"mk_moe_build_compact_worklist",
		"mk_grouped_moe_balanced_bf16",
		"mk_grouped_moe_balanced_mxfp8",
		"mk_proj_argmax_epilogue_bf16",
		"mk_proj_topk_epilogue_bf16",
	}
}

// TMASwizzleMode specifies the shared-memory bank-conflict swizzle pattern for TMA transfers.
type TMASwizzleMode uint8

const (
	SwizzleNone TMASwizzleMode = iota
	Swizzle32B
	Swizzle64B
	Swizzle128B
)

// String returns the canonical PTX/CUDA name of the TMA swizzle mode.
func (s TMASwizzleMode) String() string {
	switch s {
	case SwizzleNone:
		return "SWIZZLE_NONE"
	case Swizzle32B:
		return "SWIZZLE_32B"
	case Swizzle64B:
		return "SWIZZLE_64B"
	case Swizzle128B:
		return "SWIZZLE_128B"
	default:
		return "SWIZZLE_UNKNOWN"
	}
}

// TMAL2Promotion specifies the L2 cache line promotion granularity for TMA bulk loads.
type TMAL2Promotion uint8

const (
	L2PromoNone TMAL2Promotion = iota
	L2Promo64B
	L2Promo128B
	L2Promo256B
)

// TMADescriptor is the 128-byte host representation of a CUtensorMap descriptor.
//
// Byte layout within Raw [128]byte:
//   - [0..7]:    uint64 GlobalAddress (must be 16-byte aligned)
//   - [8]:       uint8  Rank (2 or 3)
//   - [9]:       uint8  ElemBytes (1, 2, or 4)
//   - [10]:      uint8  SwizzleMode (SwizzleNone..Swizzle128B)
//   - [11]:      uint8  L2Promotion (L2PromoNone..L2Promo256B)
//   - [12..15]:  uint32 Magic tag (0x544D4135 = "TMA5")
//   - [16..39]:  3 x uint64 GlobalDims[0..2]
//   - [40..63]:  3 x uint64 GlobalStrides[0..2] (must be 16-byte aligned)
//   - [64..75]:  3 x uint32 BoxDims[0..2] (each in [1, 256])
//   - [76..87]:  3 x uint32 ElemStrides[0..2]
//   - [88..127]: Reserved zero padding to 128 bytes
type TMADescriptor struct {
	Raw [128]byte `json:"raw"`
}

const tmaDescriptorMagic uint32 = 0x544D4135

// BuildTMADescriptor2D constructs and validates a 128-byte 2D CUtensorMap descriptor.
func BuildTMADescriptor2D(
	globalAddr uint64,
	elemBytes uint8,
	dim0, dim1 uint64,
	stride1Bytes uint64,
	box0, box1 uint32,
	swizzle TMASwizzleMode,
	l2Promo TMAL2Promotion,
) (TMADescriptor, error) {
	return buildTMADescriptor(
		2,
		globalAddr,
		elemBytes,
		[3]uint64{dim0, dim1, 1},
		[3]uint64{uint64(elemBytes), stride1Bytes, 0},
		[3]uint32{box0, box1, 1},
		swizzle,
		l2Promo,
	)
}

// BuildTMADescriptor3D constructs and validates a 128-byte 3D CUtensorMap descriptor.
func BuildTMADescriptor3D(
	globalAddr uint64,
	elemBytes uint8,
	dim0, dim1, dim2 uint64,
	stride1Bytes, stride2Bytes uint64,
	box0, box1, box2 uint32,
	swizzle TMASwizzleMode,
	l2Promo TMAL2Promotion,
) (TMADescriptor, error) {
	return buildTMADescriptor(
		3,
		globalAddr,
		elemBytes,
		[3]uint64{dim0, dim1, dim2},
		[3]uint64{uint64(elemBytes), stride1Bytes, stride2Bytes},
		[3]uint32{box0, box1, box2},
		swizzle,
		l2Promo,
	)
}

func buildTMADescriptor(
	rank uint8,
	globalAddr uint64,
	elemBytes uint8,
	dims [3]uint64,
	strides [3]uint64,
	box [3]uint32,
	swizzle TMASwizzleMode,
	l2Promo TMAL2Promotion,
) (TMADescriptor, error) {
	var desc TMADescriptor
	if rank != 2 && rank != 3 {
		return desc, fmt.Errorf("tma descriptor: rank must be 2 or 3, got %d", rank)
	}
	if globalAddr == 0 || globalAddr%16 != 0 {
		return desc, fmt.Errorf("tma descriptor: global address 0x%x must be non-zero and 16-byte aligned", globalAddr)
	}
	if elemBytes != 1 && elemBytes != 2 && elemBytes != 4 {
		return desc, fmt.Errorf("tma descriptor: element byte width must be 1, 2, or 4, got %d", elemBytes)
	}
	if swizzle > Swizzle128B {
		return desc, fmt.Errorf("tma descriptor: invalid swizzle mode %d", swizzle)
	}
	if l2Promo > L2Promo256B {
		return desc, fmt.Errorf("tma descriptor: invalid L2 promotion mode %d", l2Promo)
	}

	for d := uint8(0); d < rank; d++ {
		if dims[d] == 0 {
			return desc, fmt.Errorf("tma descriptor: global dim[%d] must be positive", d)
		}
		if box[d] == 0 || box[d] > 256 {
			return desc, fmt.Errorf("tma descriptor: box dim[%d]=%d must be in [1, 256]", d, box[d])
		}
		if uint64(box[d]) > dims[d] {
			return desc, fmt.Errorf("tma descriptor: box dim[%d]=%d exceeds global dim %d", d, box[d], dims[d])
		}
		if d > 0 {
			minStride := dims[d-1] * strides[d-1]
			if d == 1 {
				minStride = dims[0] * uint64(elemBytes)
			}
			if strides[d] < minStride || strides[d]%16 != 0 {
				return desc, fmt.Errorf("tma descriptor: stride[%d]=%d must be >= %d and 16-byte aligned", d, strides[d], minStride)
			}
		}
	}

	rowBoxBytes := box[0] * uint32(elemBytes)
	if rowBoxBytes%16 != 0 {
		return desc, fmt.Errorf("tma descriptor: inner box byte width (%d) must be a multiple of 16", rowBoxBytes)
	}
	switch swizzle {
	case Swizzle32B:
		if rowBoxBytes < 32 {
			return desc, fmt.Errorf("tma descriptor: Swizzle32B requires inner box >= 32 bytes, got %d", rowBoxBytes)
		}
	case Swizzle64B:
		if rowBoxBytes < 64 {
			return desc, fmt.Errorf("tma descriptor: Swizzle64B requires inner box >= 64 bytes, got %d", rowBoxBytes)
		}
	case Swizzle128B:
		if rowBoxBytes < 128 {
			return desc, fmt.Errorf("tma descriptor: Swizzle128B requires inner box >= 128 bytes, got %d", rowBoxBytes)
		}
	}

	binary.LittleEndian.PutUint64(desc.Raw[0:8], globalAddr)
	desc.Raw[8] = rank
	desc.Raw[9] = elemBytes
	desc.Raw[10] = uint8(swizzle)
	desc.Raw[11] = uint8(l2Promo)
	binary.LittleEndian.PutUint32(desc.Raw[12:16], tmaDescriptorMagic)

	for i := 0; i < 3; i++ {
		binary.LittleEndian.PutUint64(desc.Raw[16+i*8:24+i*8], dims[i])
		binary.LittleEndian.PutUint64(desc.Raw[40+i*8:48+i*8], strides[i])
		binary.LittleEndian.PutUint32(desc.Raw[64+i*4:68+i*4], box[i])
		binary.LittleEndian.PutUint32(desc.Raw[76+i*4:80+i*4], 1)
	}
	return desc, nil
}

// GlobalAddr extracts the encoded 64-bit global base address from the descriptor.
func (d TMADescriptor) GlobalAddr() uint64 {
	return binary.LittleEndian.Uint64(d.Raw[0:8])
}

// Rank returns the tensor rank (2 or 3).
func (d TMADescriptor) Rank() uint8 {
	return d.Raw[8]
}

// ElemBytes returns the element size in bytes.
func (d TMADescriptor) ElemBytes() uint8 {
	return d.Raw[9]
}

// Swizzle returns the encoded TMASwizzleMode.
func (d TMADescriptor) Swizzle() TMASwizzleMode {
	return TMASwizzleMode(d.Raw[10])
}

// L2Promotion returns the encoded TMAL2Promotion mode.
func (d TMADescriptor) L2Promotion() TMAL2Promotion {
	return TMAL2Promotion(d.Raw[11])
}

// BoxDims returns the 3D box dimensions encoded in the descriptor.
func (d TMADescriptor) BoxDims() [3]uint32 {
	return [3]uint32{
		binary.LittleEndian.Uint32(d.Raw[64:68]),
		binary.LittleEndian.Uint32(d.Raw[68:72]),
		binary.LittleEndian.Uint32(d.Raw[72:76]),
	}
}

// GlobalDims returns the 3D global tensor dimensions encoded in the descriptor.
func (d TMADescriptor) GlobalDims() [3]uint64 {
	return [3]uint64{
		binary.LittleEndian.Uint64(d.Raw[16:24]),
		binary.LittleEndian.Uint64(d.Raw[24:32]),
		binary.LittleEndian.Uint64(d.Raw[32:40]),
	}
}

// MaxTMEMColumnsPerCTA is the hardware limit of Tensor Memory (TMEM) columns per CTA on Blackwell.
const MaxTMEMColumnsPerCTA = 512

// TCGen05Plan captures the Blackwell sm_100a / sm_103a 5th-gen Tensor Core TMEM allocation
// and 64-bit instruction descriptor parameters for block-scaled MXFP8 MMA.
type TCGen05Plan struct {
	TargetArch       string `json:"target_arch"`
	M                int    `json:"m"`
	N                int    `json:"n"`
	K                int    `json:"k"`
	TileM            int    `json:"tile_m"`
	TileN            int    `json:"tile_n"`
	TileK            int    `json:"tile_k"`
	CTAGroup         int    `json:"cta_group"`
	AccumColumns     int    `json:"accum_columns"`
	ScaleAColumns    int    `json:"scale_a_columns"`
	ScaleBColumns    int    `json:"scale_b_columns"`
	TotalTMEMColumns int    `json:"total_tmem_columns"`
	SharedMemBytes   int    `json:"shared_mem_bytes"`
	InstDescriptor   uint64 `json:"inst_descriptor"`
	GridX            int    `json:"grid_x"`
	GridY            int    `json:"grid_y"`
}

// PlanTCGen05 computes TMEM column allocations (<= 512 columns/CTA), shared memory staging size,
// and the 64-bit instruction descriptor for Blackwell sm_100a / sm_103a tcgen05 MXFP8 MMA.
func PlanTCGen05(m, n, k, tileM, tileN, tileK int, arch string) (TCGen05Plan, error) {
	var plan TCGen05Plan
	switch arch {
	case "sm_100a", "sm_103a":
	default:
		return plan, fmt.Errorf("tcgen05 requires target arch sm_100a or sm_103a, got %q", arch)
	}
	if m <= 0 || n <= 0 || k <= 0 {
		return plan, fmt.Errorf("tcgen05: dimensions M=%d N=%d K=%d must be positive", m, n, k)
	}
	if k%32 != 0 {
		return plan, fmt.Errorf("tcgen05: K=%d must be a multiple of 32 for MXFP8 E8M0 block scaling", k)
	}
	if tileM != 64 && tileM != 128 {
		return plan, fmt.Errorf("tcgen05: tileM=%d must be 64 or 128", tileM)
	}
	if tileN <= 0 || tileN%32 != 0 || tileN > 256 {
		return plan, fmt.Errorf("tcgen05: tileN=%d must be a multiple of 32 in [32, 256]", tileN)
	}
	if tileK <= 0 || tileK%32 != 0 || tileK > 128 {
		return plan, fmt.Errorf("tcgen05: tileK=%d must be a multiple of 32 in [32, 128]", tileK)
	}

	// Accumulator columns in TMEM: tileN FP32 columns, rounded up to power-of-two allocation granularity (min 32).
	accCols := tileN
	scaleACols := 16
	scaleBCols := 16
	rawCols := accCols + scaleACols + scaleBCols
	allocCols := 32
	for allocCols < rawCols {
		allocCols <<= 1
	}
	if allocCols > MaxTMEMColumnsPerCTA {
		return plan, fmt.Errorf("tcgen05: required TMEM columns %d exceeds hardware limit %d", allocCols, MaxTMEMColumnsPerCTA)
	}

	// Double-buffered SMEM tile capacity for A [tileM, tileK], B [tileN, tileK], and E8M0 scales.
	aBytes := tileM * tileK
	bBytes := tileN * tileK
	scaleBytes := (tileM + tileN) * (tileK / 32)
	smemBytes := 2*(aBytes+bBytes+scaleBytes) + 256 // +256B for mbarrier and TMEM base pointer

	// Encode 64-bit tcgen05 instruction descriptor:
	//   bits [0..7]:   dtype_a = 1 (E4M3), dtype_b = 1 (E4M3), dtype_c = 2 (FP32)
	//   bits [8..15]:  scale_fmt = 0xE8 (UE8M0 block-32)
	//   bits [16..23]: tileM / 16
	//   bits [24..31]: tileN / 8
	//   bits [32..39]: tileK / 32
	//   bits [40..47]: cta_group = 1
	idesc := uint64(0x25) |
		(uint64(0xE8) << 8) |
		(uint64(tileM/16) << 16) |
		(uint64(tileN/8) << 24) |
		(uint64(tileK/32) << 32) |
		(uint64(1) << 40)

	gridX := (n + tileN - 1) / tileN
	gridY := (m + tileM - 1) / tileM

	return TCGen05Plan{
		TargetArch:       arch,
		M:                m,
		N:                n,
		K:                k,
		TileM:            tileM,
		TileN:            tileN,
		TileK:            tileK,
		CTAGroup:         1,
		AccumColumns:     accCols,
		ScaleAColumns:    scaleACols,
		ScaleBColumns:    scaleBCols,
		TotalTMEMColumns: allocCols,
		SharedMemBytes:   smemBytes,
		InstDescriptor:   idesc,
		GridX:            gridX,
		GridY:            gridY,
	}, nil
}

// EmitTCGen05PTX emits syntactically valid PTX 8.8 source targeting sm_100a or sm_103a
// containing cp.async.bulk.tensor, tcgen05.alloc, tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale,
// tcgen05.ld, and tcgen05.dealloc.
func EmitTCGen05PTX(plan TCGen05Plan) (string, error) {
	if plan.TargetArch != "sm_100a" && plan.TargetArch != "sm_103a" {
		return "", fmt.Errorf("emit tcgen05 ptx: unsupported target %q", plan.TargetArch)
	}
	if plan.TotalTMEMColumns <= 0 || plan.TotalTMEMColumns > MaxTMEMColumnsPerCTA {
		return "", fmt.Errorf("emit tcgen05 ptx: invalid TotalTMEMColumns %d", plan.TotalTMEMColumns)
	}

	var b strings.Builder
	fmt.Fprintf(&b, "// Generated by mk compile (model-agnostic Blackwell 5th-gen Tensor Core emitter)\n")
	fmt.Fprintf(&b, "// Qualification: host_simulated (%s)\n", QualStateHardwarePending)
	fmt.Fprintf(&b, "// Tile: [%d, %d, %d], TMEM columns: %d, IDesc: 0x%016x\n",
		plan.TileM, plan.TileN, plan.TileK, plan.TotalTMEMColumns, plan.InstDescriptor)
	b.WriteString(".version 8.8\n")
	fmt.Fprintf(&b, ".target %s\n", plan.TargetArch)
	b.WriteString(".address_size 64\n\n")
	b.WriteString(".visible .entry mk_tcgen05_mxfp8_gemm(\n")
	b.WriteString("    .param .u64 param_tma_a,\n")
	b.WriteString("    .param .u64 param_tma_b,\n")
	b.WriteString("    .param .u64 param_c_out,\n")
	b.WriteString("    .param .u32 param_m,\n")
	b.WriteString("    .param .u32 param_n,\n")
	b.WriteString("    .param .u32 param_k,\n")
	b.WriteString("    .param .u64 param_fault_ptr\n")
	b.WriteString(")\n")
	b.WriteString(".reqntid 128, 1, 1\n")
	b.WriteString("{\n")
	b.WriteString("    .reg .pred %p_fault, %p_is_warp0, %p_is_t0, %p_acc;\n")
	b.WriteString("    .reg .b32 %r<32>;\n")
	b.WriteString("    .reg .b64 %rd<16>;\n")
	fmt.Fprintf(&b, "    .shared .align 128 .b8 smem_stage[%d];\n", plan.SharedMemBytes)
	b.WriteString("    .shared .align 8 .b64 smem_mbar[2];\n")
	b.WriteString("    .shared .align 4 .b32 smem_tmem_addr[1];\n\n")
	b.WriteString("    // Sticky fault check\n")
	b.WriteString("    ld.param.u64 %rd1, [param_fault_ptr];\n")
	b.WriteString("    setp.eq.u64 %p_fault, %rd1, 0;\n")
	b.WriteString("    @%p_fault bra L_after_fault_check;\n")
	b.WriteString("    ld.global.u32 %r1, [%rd1];\n")
	b.WriteString("    setp.ne.u32 %p_fault, %r1, 0;\n")
	b.WriteString("    @%p_fault ret;\n")
	b.WriteString("L_after_fault_check:\n\n")
	b.WriteString("    mov.u32 %r2, %tid.x;\n")
	b.WriteString("    setp.lt.u32 %p_is_warp0, %r2, 32;\n")
	b.WriteString("    setp.eq.u32 %p_is_t0, %r2, 0;\n\n")
	fmt.Fprintf(&b, "    // Allocate %d TMEM columns for CTA group 1\n", plan.TotalTMEMColumns)
	b.WriteString("    mov.u32 %r3, smem_tmem_addr;\n")
	fmt.Fprintf(&b, "    mov.u32 %%r4, %d;\n", plan.TotalTMEMColumns)
	b.WriteString("    @%p_is_warp0 tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%r3], %r4;\n")
	b.WriteString("    bar.sync 0;\n")
	b.WriteString("    ld.shared.u32 %r5, [smem_tmem_addr];\n\n")
	b.WriteString("    // TMA bulk async 2D tensor load into shared memory\n")
	b.WriteString("    ld.param.u64 %rd2, [param_tma_a];\n")
	b.WriteString("    ld.param.u64 %rd3, [param_tma_b];\n")
	b.WriteString("    mov.u32 %r6, smem_stage;\n")
	b.WriteString("    mov.u32 %r7, smem_mbar;\n")
	b.WriteString("    mov.u32 %r8, 0;\n")
	b.WriteString("    mov.u32 %r9, 0;\n")
	b.WriteString("    @%p_is_t0 cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r6], [%rd2, {%r8, %r9}], [%r7];\n\n")
	b.WriteString("    // Issue 5th-gen Tensor Core block-scaled MXFP8 (E4M3 + UE8M0) MMA\n")
	fmt.Fprintf(&b, "    mov.u64 %%rd4, 0x%016x;\n", plan.InstDescriptor)
	b.WriteString("    mov.u64 %rd5, 0;\n")
	b.WriteString("    mov.u64 %rd6, 0;\n")
	fmt.Fprintf(&b, "    add.u32 %%r10, %%r5, %d;\n", plan.AccumColumns)
	fmt.Fprintf(&b, "    add.u32 %%r11, %%r10, %d;\n", plan.ScaleAColumns)
	b.WriteString("    setp.ne.b32 %p_acc, 1, 0;\n")
	b.WriteString("    @%p_is_t0 tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%r5], %rd5, %rd6, %rd4, [%r10], [%r11], %p_acc;\n")
	b.WriteString("    @%p_is_t0 tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%r7];\n")
	b.WriteString("    bar.sync 0;\n\n")
	b.WriteString("    // Load FP32 accumulators from TMEM into registers and wait\n")
	b.WriteString("    tcgen05.ld.sync.aligned.32x32b.x8.b32 {%r16, %r17, %r18, %r19, %r20, %r21, %r22, %r23}, [%r5];\n")
	b.WriteString("    tcgen05.wait::ld.sync.aligned;\n")
	b.WriteString("    bar.sync 0;\n\n")
	b.WriteString("    // Release TMEM allocation before kernel exit\n")
	b.WriteString("    @%p_is_warp0 tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r5, %r4;\n")
	b.WriteString("    ret;\n")
	b.WriteString("}\n")

	return b.String(), nil
}

// MoETileWork represents a single tile assignment in a persistent Grouped MoE GEMM schedule.
type MoETileWork struct {
	ExpertID    int `json:"expert_id"`
	TokenOffset int `json:"token_offset"`
	TokenCount  int `json:"token_count"`
	TileM       int `json:"tile_m"`
	TileN       int `json:"tile_n"`
}

// GroupedMoESchedule describes a persistent CTA worklist over active routed experts.
type GroupedMoESchedule struct {
	TotalRoutedTokens int           `json:"total_routed_tokens"`
	ActiveExperts     int           `json:"active_experts"`
	TileM             int           `json:"tile_m"`
	TileN             int           `json:"tile_n"`
	PersistentCTAs    int           `json:"persistent_ctas"`
	Worklist          []MoETileWork `json:"worklist"`
}

// BuildGroupedMoESchedule constructs a pre-sorted persistent tile worklist from per-expert token histograms.
func BuildGroupedMoESchedule(expertTokenCounts []int, nDim, kDim, tileM, tileN, numSMs int) (GroupedMoESchedule, error) {
	var sched GroupedMoESchedule
	if nDim <= 0 || kDim <= 0 {
		return sched, fmt.Errorf("grouped moe schedule: nDim=%d and kDim=%d must be positive", nDim, kDim)
	}
	if tileM <= 0 || tileN <= 0 {
		return sched, fmt.Errorf("grouped moe schedule: tileM=%d and tileN=%d must be positive", tileM, tileN)
	}
	if numSMs <= 0 {
		numSMs = 148
	}

	var worklist []MoETileWork
	tokenOffset := 0
	activeExperts := 0

	for expID, count := range expertTokenCounts {
		if count < 0 {
			return sched, fmt.Errorf("grouped moe schedule: negative token count %d for expert %d", count, expID)
		}
		if count == 0 {
			continue
		}
		activeExperts++
		for mOff := 0; mOff < count; mOff += tileM {
			for nOff := 0; nOff < nDim; nOff += tileN {
				worklist = append(worklist, MoETileWork{
					ExpertID:    expID,
					TokenOffset: tokenOffset,
					TokenCount:  count,
					TileM:       mOff,
					TileN:       nOff,
				})
			}
		}
		tokenOffset += count
	}

	ctas := numSMs
	if len(worklist) < ctas {
		ctas = len(worklist)
	}
	if ctas == 0 && len(expertTokenCounts) > 0 {
		ctas = 1
	}

	return GroupedMoESchedule{
		TotalRoutedTokens: tokenOffset,
		ActiveExperts:     activeExperts,
		TileM:             tileM,
		TileN:             tileN,
		PersistentCTAs:    ctas,
		Worklist:          worklist,
	}, nil
}

// OpDispatchEntry describes the kernel and hardware mechanism chosen for a single stage in ExecutionPlan.
type OpDispatchEntry struct {
	Stage      string `json:"stage"`
	LayerKind  string `json:"layer_kind"`
	KernelName string `json:"kernel_name"`
	Mechanism  string `json:"mechanism"`
	M          int    `json:"m"`
	N          int    `json:"n"`
	K          int    `json:"k"`
	Grid       [3]int `json:"grid"`
	Block      [3]int `json:"block"`
}

// ExecutionPlan summarizes the end-to-end kernel schedule, TMA descriptors, and optional
// Blackwell tcgen05 TMEM plan for a given Topology, batch/verify size M, and target SM architecture.
type ExecutionPlan struct {
	TargetArch      string             `json:"target_arch"`
	BatchM          int                `json:"batch_m"`
	EPDegree        int                `json:"ep_degree"`
	DType           DType              `json:"dtype"`
	Regime          string             `json:"regime"`
	UsesTMA         bool               `json:"uses_tma"`
	UsesTCGen05     bool               `json:"uses_tcgen05"`
	UsesNVLS        bool               `json:"uses_nvls"`
	TCGen05         *TCGen05Plan       `json:"tcgen05,omitempty"`
	MoESchedule     GroupedMoESchedule `json:"moe_schedule"`
	StageDispatches []OpDispatchEntry  `json:"stage_dispatches"`
}

// BuildExecutionPlan synthesizes the model-agnostic kernel dispatch plan for a Topology,
// token batch/verify count M, EP degree, and target SM architecture.
func BuildExecutionPlan(topo *Topology, m, epDegree int, arch string) (ExecutionPlan, error) {
	var plan ExecutionPlan
	if topo == nil {
		return plan, errors.New("build execution plan: nil topology")
	}
	if err := topo.Validate(); err != nil {
		return plan, fmt.Errorf("build execution plan: %w", err)
	}
	if m <= 0 {
		return plan, fmt.Errorf("build execution plan: M=%d must be positive", m)
	}
	if epDegree <= 0 {
		epDegree = 1
	}
	switch arch {
	case "sm_80", "sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_121a":
	default:
		return plan, fmt.Errorf("build execution plan: unsupported target arch %q", arch)
	}

	isBlackwellTCGen05 := arch == "sm_100a" || arch == "sm_103a"
	isHopperOrNewer := arch == "sm_90a" || isBlackwellTCGen05 || arch == "sm_121a"
	isMXFP8 := topo.DType == DTypeMXFP8

	regime := "decode_gemv"
	if m > 1 && m <= 16 {
		regime = "speculative_verify_tensorcore"
	} else if m > 16 {
		regime = "prefill_tensorcore"
	}

	qDim := topo.NumAttentionHeads * topo.HeadDim
	kvDim := topo.NumKeyValueHeads * topo.HeadDim
	qkvOut := qDim + 2*kvDim

	var stages []OpDispatchEntry

	// 1. Attention QKV projection
	if m == 1 {
		kName := "mk_gemv_bf16_vec8"
		mech := "1-row/CTA 128-thread uint4 (8xBF16) roofline GEMV"
		if isMXFP8 {
			kName = "mk_gemv_mxfp8_vec16"
			mech = "1-row/CTA 128-thread uint4 (16xE4M3 + UE8M0) roofline GEMV"
		}
		stages = append(stages, OpDispatchEntry{
			Stage:      "attn_qkv_proj",
			LayerKind:  "all_layers",
			KernelName: kName,
			Mechanism:  mech,
			M:          1,
			N:          qkvOut,
			K:          topo.HiddenSize,
			Grid:       [3]int{qkvOut, 1, 1},
			Block:      [3]int{128, 1, 1},
		})
	} else if isBlackwellTCGen05 && isMXFP8 {
		stages = append(stages, OpDispatchEntry{
			Stage:      "attn_qkv_proj",
			LayerKind:  "all_layers",
			KernelName: "mk_tcgen05_mxfp8_gemm",
			Mechanism:  "5th-gen Tensor Core tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale + TMA",
			M:          m,
			N:          qkvOut,
			K:          topo.HiddenSize,
			Grid:       [3]int{(qkvOut + 127) / 128, (m + 63) / 64, 1},
			Block:      [3]int{128, 1, 1},
		})
	} else {
		stages = append(stages, OpDispatchEntry{
			Stage:      "attn_qkv_proj",
			LayerKind:  "all_layers",
			KernelName: "mk_mma_m16n8k16_bf16",
			Mechanism:  "Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
			M:          m,
			N:          qkvOut,
			K:          topo.HiddenSize,
			Grid:       [3]int{(qkvOut + 7) / 8, (m + 63) / 64, 1},
			Block:      [3]int{128, 1, 1},
		})
	}

	// 2. Dense FFN Gate+Up+SwiGLU stage
	if topo.NumDenseLayers() > 0 {
		if m == 1 {
			stages = append(stages, OpDispatchEntry{
				Stage:      "dense_ffn_gate_up_act",
				LayerKind:  "dense_layers",
				KernelName: "mk_fused_gate_up_swiglu_bf16",
				Mechanism:  "Single-pass uint4 Gate+Up+SwiGLU with shared x vector load",
				M:          1,
				N:          topo.IntermediateSize,
				K:          topo.HiddenSize,
				Grid:       [3]int{topo.IntermediateSize, 1, 1},
				Block:      [3]int{128, 1, 1},
			})
		} else if isBlackwellTCGen05 && isMXFP8 {
			stages = append(stages, OpDispatchEntry{
				Stage:      "dense_ffn_gate_up_act",
				LayerKind:  "dense_layers",
				KernelName: "mk_tcgen05_mxfp8_gemm",
				Mechanism:  "Blackwell tcgen05 MXFP8 block-scaled FFN projection",
				M:          m,
				N:          topo.IntermediateSize * 2,
				K:          topo.HiddenSize,
				Grid:       [3]int{(topo.IntermediateSize*2 + 127) / 128, (m + 63) / 64, 1},
				Block:      [3]int{128, 1, 1},
			})
		} else {
			stages = append(stages, OpDispatchEntry{
				Stage:      "dense_ffn_gate_up_act",
				LayerKind:  "dense_layers",
				KernelName: "mk_mma_m16n8k16_bf16",
				Mechanism:  "Tensor Core mma.sync m16n8k16 FFN projection",
				M:          m,
				N:          topo.IntermediateSize * 2,
				K:          topo.HiddenSize,
				Grid:       [3]int{(topo.IntermediateSize*2 + 7) / 8, (m + 63) / 64, 1},
				Block:      [3]int{128, 1, 1},
			})
		}
	}

	// 3. MoE Routed Experts + NVLink EP Dispatch / NVLS Combine
	var moeSched GroupedMoESchedule
	if topo.MoE != nil && topo.NumMoELayers() > 0 {
		localExperts := topo.MoE.NumExperts / epDegree
		if localExperts <= 0 {
			localExperts = 1
		}
		counts := make([]int, localExperts)
		totalExpansion := m * topo.MoE.TopK
		for i := 0; i < totalExpansion; i++ {
			counts[i%localExperts]++
		}
		var err error
		moeSched, err = BuildGroupedMoESchedule(counts, topo.MoE.ExpertInterSize, topo.HiddenSize, 16, 64, 148)
		if err != nil {
			return plan, err
		}

		if epDegree > 1 {
			stages = append(stages, OpDispatchEntry{
				Stage:      "moe_ep_dispatch",
				LayerKind:  "moe_layers",
				KernelName: "mk_nvlink_ep_dispatch",
				Mechanism:  "Device-initiated NVLink P2P expert token dispatch",
				M:          totalExpansion,
				N:          topo.HiddenSize,
				K:          topo.HiddenSize,
				Grid:       [3]int{totalExpansion, 1, 1},
				Block:      [3]int{128, 1, 1},
			})
		}

		stages = append(stages, OpDispatchEntry{
			Stage:      "moe_routed_experts",
			LayerKind:  "moe_layers",
			KernelName: "mk_grouped_moe_gemm_bf16",
			Mechanism:  "Persistent tile-scheduled Grouped MoE GEMM over active expert worklist",
			M:          totalExpansion,
			N:          topo.MoE.ExpertInterSize,
			K:          topo.HiddenSize,
			Grid:       [3]int{moeSched.PersistentCTAs, 1, 1},
			Block:      [3]int{128, 1, 1},
		})

		if epDegree > 1 {
			stages = append(stages, OpDispatchEntry{
				Stage:      "moe_ep_combine",
				LayerKind:  "moe_layers",
				KernelName: "mk_nvls_multimem_allreduce_bf16",
				Mechanism:  "NVLS multimem.ld_reduce.global.add.v4.bf16x2 expert combine",
				M:          m,
				N:          topo.HiddenSize,
				K:          topo.HiddenSize,
				Grid:       [3]int{(m*topo.HiddenSize/8 + 127) / 128, 1, 1},
				Block:      [3]int{128, 1, 1},
			})
		}
	}

	var tcPlan *TCGen05Plan
	if isBlackwellTCGen05 && isMXFP8 {
		effM := m
		if effM < 64 {
			effM = 64
		}
		p, err := PlanTCGen05(effM, qkvOut, topo.HiddenSize, 64, 128, 32, arch)
		if err != nil {
			return plan, err
		}
		tcPlan = &p
	}

	return ExecutionPlan{
		TargetArch:      arch,
		BatchM:          m,
		EPDegree:        epDegree,
		DType:           topo.DType,
		Regime:          regime,
		UsesTMA:         isHopperOrNewer,
		UsesTCGen05:     tcPlan != nil,
		UsesNVLS:        epDegree > 1 && isHopperOrNewer,
		TCGen05:         tcPlan,
		MoESchedule:     moeSched,
		StageDispatches: stages,
	}, nil
}

// SimulateVec8GEMV executes a bit-accurate CPU reference of mk_gemv_bf16_vec8:
// each row is reduced across 128 threads reading 8 BF16 elements (uint4) per step,
// followed by a 32-lane warp shuffle tree reduction and 4-warp shared-memory reduction.
func SimulateVec8GEMV(wBF16, xBF16 []uint16, rows, cols int) ([]uint16, error) {
	if rows <= 0 || cols <= 0 {
		return nil, fmt.Errorf("simulate vec8 gemv: invalid dimensions [%d, %d]", rows, cols)
	}
	if len(wBF16) != rows*cols {
		return nil, fmt.Errorf("simulate vec8 gemv: wBF16 length %d != %d", len(wBF16), rows*cols)
	}
	if len(xBF16) != cols {
		return nil, fmt.Errorf("simulate vec8 gemv: xBF16 length %d != %d", len(xBF16), cols)
	}

	const ctaThreads = 128
	kVec8 := cols >> 3
	remStart := kVec8 << 3
	out := make([]uint16, rows)

	for r := 0; r < rows; r++ {
		var threadSums [ctaThreads]float32
		rowBase := r * cols

		for idx := 0; idx < kVec8; idx++ {
			tid := idx % ctaThreads
			base := idx * 8
			var acc float32
			for i := 0; i < 8; i++ {
				wf := DecodeBF16(wBF16[rowBase+base+i])
				xf := DecodeBF16(xBF16[base+i])
				acc = float32(math.FMA(float64(wf), float64(xf), float64(acc)))
			}
			threadSums[tid] += acc
		}

		for k := remStart; k < cols; k++ {
			tid := (k - remStart) % ctaThreads
			wf := DecodeBF16(wBF16[rowBase+k])
			xf := DecodeBF16(xBF16[k])
			threadSums[tid] = float32(math.FMA(float64(wf), float64(xf), float64(threadSums[tid])))
		}

		var smemRed [4]float32
		for w := 0; w < 4; w++ {
			var warpLanes [32]float32
			for l := 0; l < 32; l++ {
				warpLanes[l] = threadSums[w*32+l]
			}
			for offset := 16; offset > 0; offset >>= 1 {
				for l := 0; l < offset; l++ {
					warpLanes[l] += warpLanes[l+offset]
				}
			}
			smemRed[w] = warpLanes[0]
		}

		var finalWarp [32]float32
		for l := 0; l < 4; l++ {
			finalWarp[l] = smemRed[l]
		}
		for offset := 16; offset > 0; offset >>= 1 {
			for l := 0; l < offset; l++ {
				finalWarp[l] += finalWarp[l+offset]
			}
		}
		out[r] = EncodeBF16(finalWarp[0])
	}
	return out, nil
}

// SimulateFusedGateUpSwiGLU executes a bit-accurate CPU reference of mk_fused_gate_up_swiglu_bf16.
func SimulateFusedGateUpSwiGLU(wGateBF16, wUpBF16, xBF16 []uint16, interDim, kCols int) ([]uint16, error) {
	if interDim <= 0 || kCols <= 0 {
		return nil, fmt.Errorf("simulate fused gate/up swiglu: invalid dims [%d, %d]", interDim, kCols)
	}
	if len(wGateBF16) != interDim*kCols || len(wUpBF16) != interDim*kCols {
		return nil, fmt.Errorf("simulate fused gate/up swiglu: weight slice length mismatch")
	}
	if len(xBF16) != kCols {
		return nil, fmt.Errorf("simulate fused gate/up swiglu: x length %d != %d", len(xBF16), kCols)
	}

	gateOut, err := SimulateVec8GEMV(wGateBF16, xBF16, interDim, kCols)
	if err != nil {
		return nil, err
	}
	upOut, err := SimulateVec8GEMV(wUpBF16, xBF16, interDim, kCols)
	if err != nil {
		return nil, err
	}

	out := make([]uint16, interDim)
	for i := 0; i < interDim; i++ {
		g := DecodeBF16(gateOut[i])
		u := DecodeBF16(upOut[i])
		silu := g / float32(1.0+math.Exp(float64(-g)))
		out[i] = EncodeBF16(silu * u)
	}
	return out, nil
}

// SimulateGroupedMoEGEMM executes a CPU reference of mk_grouped_moe_gemm_bf16 over a GroupedMoESchedule.
func SimulateGroupedMoEGEMM(
	tokensInBF16 []uint16,
	expertWeightsBF16 []uint16,
	routingWeights []float32,
	schedule GroupedMoESchedule,
	numExperts, nDim, kDim int,
) ([]uint16, error) {
	if numExperts <= 0 || nDim <= 0 || kDim <= 0 {
		return nil, fmt.Errorf("simulate grouped moe gemm: invalid dimensions experts=%d n=%d k=%d", numExperts, nDim, kDim)
	}
	totalTokens := schedule.TotalRoutedTokens
	if len(tokensInBF16) != totalTokens*kDim {
		return nil, fmt.Errorf("simulate grouped moe gemm: tokensIn length %d != %d", len(tokensInBF16), totalTokens*kDim)
	}
	if len(expertWeightsBF16) != numExperts*nDim*kDim {
		return nil, fmt.Errorf("simulate grouped moe gemm: expertWeights length %d != %d", len(expertWeightsBF16), numExperts*nDim*kDim)
	}
	if len(routingWeights) != 0 && len(routingWeights) != totalTokens {
		return nil, fmt.Errorf("simulate grouped moe gemm: routingWeights length %d != %d", len(routingWeights), totalTokens)
	}

	out := make([]uint16, totalTokens*nDim)
	for _, item := range schedule.Worklist {
		if item.ExpertID < 0 || item.ExpertID >= numExperts {
			return nil, fmt.Errorf("simulate grouped moe gemm: expert id %d out of range [0, %d)", item.ExpertID, numExperts)
		}
		for mLocal := item.TileM; mLocal < item.TileM+schedule.TileM && mLocal < item.TokenCount; mLocal++ {
			tokenRow := item.TokenOffset + mLocal
			rw := float32(1.0)
			if len(routingWeights) > 0 {
				rw = routingWeights[tokenRow]
			}
			for nCol := item.TileN; nCol < item.TileN+schedule.TileN && nCol < nDim; nCol++ {
				var acc float32
				wBase := (item.ExpertID*nDim + nCol) * kDim
				xBase := tokenRow * kDim
				for k := 0; k < kDim; k++ {
					xf := DecodeBF16(tokensInBF16[xBase+k])
					wf := DecodeBF16(expertWeightsBF16[wBase+k])
					acc = float32(math.FMA(float64(xf), float64(wf), float64(acc)))
				}
				out[tokenRow*nDim+nCol] = EncodeBF16(acc * rw)
			}
		}
	}
	return out, nil
}

func runPlanCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("plan", flag.ContinueOnError)
	fs.SetOutput(stderr)

	configPath := fs.String("config", "", "path to model config.json or topology JSON")
	preset := fs.String("preset", "small", "built-in topology preset (small, medium, extended)")
	batchM := fs.Int("m", 1, "active token batch / speculative verify size M")
	epDegree := fs.Int("ep", 1, "expert parallel degree")
	arch, device := targetFlags(fs)
	targetAlias := fs.String("target", "", "alias for -arch")
	jsonOut := fs.Bool("json", false, "emit execution plan as JSON")

	if err := fs.Parse(args); err != nil {
		return err
	}
	targetArch := *arch
	if *targetAlias != "" {
		targetArch = *targetAlias
	}
	targetArch, err := resolveTarget(targetArch, *device)
	if err != nil {
		return err
	}

	topo, err := ResolveTopology(*configPath, *preset)
	if err != nil {
		return err
	}
	plan, err := BuildExecutionPlan(topo, *batchM, *epDegree, targetArch)
	if err != nil {
		return err
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(plan)
	}

	if _, err := fmt.Fprintf(stdout,
		"Execution Plan (arch=%s, M=%d, ep=%d, dtype=%s, regime=%s)\n"+
			"  TMA Enabled    : %v\n"+
			"  TCGen05 Enabled: %v\n"+
			"  NVLS Enabled   : %v\n",
		plan.TargetArch, plan.BatchM, plan.EPDegree, plan.DType, plan.Regime,
		plan.UsesTMA, plan.UsesTCGen05, plan.UsesNVLS,
	); err != nil {
		return err
	}

	if plan.TCGen05 != nil {
		if _, err := fmt.Fprintf(stdout,
			"  TCGen05 TMEM   : %d cols (accum=%d, scaleA=%d, scaleB=%d), SMEM=%d bytes, IDesc=0x%016x\n",
			plan.TCGen05.TotalTMEMColumns, plan.TCGen05.AccumColumns,
			plan.TCGen05.ScaleAColumns, plan.TCGen05.ScaleBColumns,
			plan.TCGen05.SharedMemBytes, plan.TCGen05.InstDescriptor,
		); err != nil {
			return err
		}
	}

	if len(plan.MoESchedule.Worklist) > 0 {
		if _, err := fmt.Fprintf(stdout,
			"  Grouped MoE    : %d active experts, %d routed tokens, %d tiles across %d persistent CTAs\n",
			plan.MoESchedule.ActiveExperts, plan.MoESchedule.TotalRoutedTokens,
			len(plan.MoESchedule.Worklist), plan.MoESchedule.PersistentCTAs,
		); err != nil {
			return err
		}
	}

	for _, st := range plan.StageDispatches {
		if _, err := fmt.Fprintf(stdout,
			"  Stage %-22s -> %-32s [%d, %d, %d] (%s)\n",
			st.Stage, st.KernelName, st.M, st.N, st.K, st.Mechanism,
		); err != nil {
			return err
		}
	}
	return nil
}

func runCompileCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("compile", flag.ContinueOnError)
	fs.SetOutput(stderr)

	configPath := fs.String("config", "", "optional path to model config.json or topology JSON")
	preset := fs.String("preset", "small", "built-in topology preset (small, medium, extended)")
	arch, device := targetFlags(fs)
	targetAlias := fs.String("target", "", "alias for -arch")
	emit := fs.String("emit", "ptx", "artifact format to emit: ptx or cu")
	tileM := fs.Int("tile-m", 64, "MMA tile M dimension")
	tileN := fs.Int("tile-n", 128, "MMA tile N dimension")
	tileK := fs.Int("tile-k", 32, "MMA tile K dimension")
	outPath := fs.String("out", "", "optional output file path (defaults to stdout)")
	native := fs.Bool("native", false, "compile embedded kernels.cu via live NVRTC/NVCC and fail clearly if unavailable")
	sim := fs.Bool("sim", false, "explicitly emit host-simulated PTX with host_simulated qualification labels")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *native && *sim {
		return errors.New("compile: cannot combine -native and -sim")
	}
	targetArch := *arch
	if *targetAlias != "" {
		targetArch = *targetAlias
	}
	targetArch, err := resolveTarget(targetArch, *device)
	if err != nil {
		return err
	}

	topo, err := ResolveTopology(*configPath, *preset)
	if err != nil {
		return err
	}

	var artifact string
	switch strings.ToLower(strings.TrimSpace(*emit)) {
	case "cu", "cuda":
		artifact = KernelsCUSource()
	case "ptx":
		if *native {
			if err := RequireGPULockForNativeCLI(os.Getenv); err != nil {
				return fmt.Errorf("compile -native: %w", err)
			}
			ptxOut, prov, compErr := CompileCUDASourceToPTXNative(KernelsCUSource(), targetArch)
			if compErr != nil {
				return fmt.Errorf("compile -native: %w", compErr)
			}
			artifact = fmt.Sprintf("// Qualification: %s (%s)\n", QualStateNativeMeasured, prov) + ptxOut
		} else {
			ptxArch := targetArch
			if ptxArch != "sm_100a" && ptxArch != "sm_103a" {
				ptxArch = "sm_103a"
			}
			tcPlan, err := PlanTCGen05(maxInt(topo.HiddenSize, 64), topo.IntermediateSize, topo.HiddenSize, *tileM, *tileN, *tileK, ptxArch)
			if err != nil {
				return err
			}
			artifact, err = EmitTCGen05PTX(tcPlan)
			if err != nil {
				return err
			}
		}
	default:
		return fmt.Errorf("compile: unsupported -emit %q (want ptx or cu)", *emit)
	}

	if *outPath != "" {
		return os.WriteFile(*outPath, []byte(artifact), 0o644)
	}
	_, err = io.WriteString(stdout, artifact)
	return err
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
