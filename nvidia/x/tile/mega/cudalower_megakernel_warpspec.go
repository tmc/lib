package mega

import (
	"fmt"
	"strings"
)

// WarpSpecStagePreview summarizes one stage for [EmitCUDALowerWarpSpecPTXPreview].
type WarpSpecStagePreview struct {
	Name         string
	StageKind    string
	ProducerRegs int
	ConsumerRegs int
	TileBytes    int
}

// EmitCUDALowerWarpSpecEntryHeader emits the __launch_bounds__(256) entry signature.
func EmitCUDALowerWarpSpecEntryHeader(name string, params []string) string {
	var b strings.Builder
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n",
		name, strings.Join(params, ",\n    "))
	return b.String()
}

// EmitCUDALowerWarpSpecPrelude emits the warp-specialized megakernel device prelude.
func EmitCUDALowerWarpSpecPrelude(prodWarps, prodRegs, consWarps, consRegs int) string {
	var b strings.Builder
	b.WriteString("#ifndef EG_WARPSPEC_MEGAKERNEL_PRELUDE\n")
	b.WriteString("#define EG_WARPSPEC_MEGAKERNEL_PRELUDE\n\n")
	// setmaxnreg exists in the arch-specific instruction sets (sm_90a, sm_100a,
	// sm_103a, sm_110a, sm_120a, sm_121a) and the Blackwell/Rubin family-specific
	// targets (sm_100f, sm_103f, sm_110f, sm_120f, sm_121f, which define
	// __CUDA_ARCH_FAMILY_SPECIFIC__). Since CUDA 13.0, nvcc -arch=sm_90a also
	// assembles generic compute_90 PTX, where ptxas rejects setmaxnreg, so
	// __CUDA_ARCH__ >= 900 alone is not a sufficient guard.
	b.WriteString(`#if defined(__CUDA_ARCH__) && !defined(EG_HOST_EMU) && !defined(EG_EMU) && \
    (defined(__CUDA_ARCH_FEAT_SM90_ALL) || defined(__CUDA_ARCH_FEAT_SM100_ALL) || \
     defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || \
     (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH__ >= 900)))
#define EG_WS_HAS_SETMAXNREG 1
#else
#define EG_WS_HAS_SETMAXNREG 0
#endif

`)
	fmt.Fprintf(&b, `// Dynamic register handoff between TMA DMA producer warps (%d warps, %d regs)
// and Tensor Core consumer warps (%d warps, %d regs).
template <int R>
EG_DEV void eg_ws_producer_reg_handoff() {
#if EG_WS_HAS_SETMAXNREG
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %%0;\n" :: "n"(R));
#endif
}

template <int R>
EG_DEV void eg_ws_consumer_reg_handoff() {
#if EG_WS_HAS_SETMAXNREG
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %%0;\n" :: "n"(R));
#endif
}

template <int PROD_R, int CONS_R>
EG_DEV void eg_ws_stage_reg_hint(bool is_producer) {
#if EG_WS_HAS_SETMAXNREG
    if (is_producer) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %%0;\n" :: "n"(PROD_R));
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 %%0;\n" :: "n"(CONS_R));
    }
#else
    (void)is_producer;
#endif
}

// Programmatic Dependent Launch (PDL) primitives (sm_90a+).
EG_DEV void eg_ws_griddepcontrol_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

EG_DEV void eg_ws_griddepcontrol_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// N-stage SMEM mbarrier ring buffer primitives overlapping TMA 2D tensor tile
// prefetch for stage s+1 with Tensor Core compute of stage s.
template <int STAGES>
EG_DEV void eg_ws_ring_init(unsigned long long* full_bar, unsigned long long* empty_bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            uint32_t f_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&full_bar[s]));
            uint32_t e_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&empty_bar[s]));
            asm volatile("mbarrier.init.shared.b64 [%%0], %%1;\n" :: "r"(f_ptr), "r"(1u) : "memory");
            asm volatile("mbarrier.init.shared.b64 [%%0], %%1;\n" :: "r"(e_ptr), "r"(1u) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
#else
    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; ++s) {
            full_bar[s] = 0ULL;
            empty_bar[s] = 0ULL;
        }
    }
    __syncthreads();
#endif
}

EG_DEV void eg_ws_tma_load_2d(uint32_t smem_dst, uint64_t tmap_desc, int32_t coord_x, int32_t coord_y, uint32_t mbar_ptr, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    asm volatile(
        "mbarrier.arrive.expect_tx.shared.b64 _, [%%0], %%1;\n\t"
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%%2], [%%3, {%%4, %%5}], [%%0];\n"
        :: "r"(mbar_ptr), "r"(tx_bytes), "r"(smem_dst), "l"(tmap_desc), "r"(coord_x), "r"(coord_y)
        : "memory");
#else
    (void)smem_dst; (void)tmap_desc; (void)coord_x; (void)coord_y; (void)mbar_ptr; (void)tx_bytes;
#endif
}

EG_DEV void eg_ws_mbar_wait_parity(unsigned long long* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(EG_HOST_EMU) && !defined(EG_EMU)
    uint32_t bar_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "EG_WS_MBAR_WAIT_%%=:\n\t"
        "mbarrier.try_wait.parity.shared.b64 p, [%%0], %%1;\n\t"
        "@!p bra EG_WS_MBAR_WAIT_%%=;\n\t"
        "}\n"
        :: "r"(bar_ptr), "r"(parity) : "memory");
#else
    (void)bar; (void)parity;
#endif
}

template <int STAGES>
EG_DEV void eg_ws_ring_step(unsigned long long* full_bar, unsigned long long* empty_bar, int stage_idx, bool is_producer, uint32_t tx_bytes) {
    const int slot = stage_idx %% STAGES;
    const int prefetch_slot = (stage_idx + 1) %% STAGES;
    const uint32_t parity = static_cast<uint32_t>((stage_idx / STAGES) & 1);
    (void)full_bar; (void)empty_bar; (void)slot; (void)prefetch_slot; (void)parity; (void)is_producer; (void)tx_bytes;
}

#endif // EG_WARPSPEC_MEGAKERNEL_PRELUDE
`, prodWarps, prodRegs, consWarps, consRegs)
	return b.String()
}

// EmitCUDALowerWarpSpecPTXPreview emits the PTX preview for a warp-specialized megakernel.
func EmitCUDALowerWarpSpecPTXPreview(
	name string,
	prodWarps, prodRegs, consWarps, consRegs, ringStages int,
	enablePDL, dynamicStageRegs bool,
	stages []WarpSpecStagePreview,
) string {
	var b strings.Builder
	fmt.Fprintf(&b, "// PTX Preview: %s (producer=%dw*%dregs, consumer=%dw*%dregs, ring_stages=%d, pdl=%v)\n",
		name, prodWarps, prodRegs, consWarps, consRegs, ringStages, enablePDL)
	b.WriteString(".version 8.5\n.target sm_90a\n.address_size 64\n\n")
	fmt.Fprintf(&b, ".visible .entry %s() .reqntid 256, 1, 1 {\n", name)
	if enablePDL {
		b.WriteString("    // PDL Prologue: wait on primary grid completion before dependent loads\n")
		b.WriteString("    griddepcontrol.wait;\n\n")
	}
	fmt.Fprintf(&b, "    // %d-stage SMEM mbarrier ring buffer initialization\n", ringStages)
	b.WriteString(`    .reg .u32 %thread;
    .reg .pred %not_first;
    mov.u32 %thread, %tid.x;
    setp.ne.u32 %not_first, %thread, 0;
    @%not_first bra ring_ready;
`)
	for s := 0; s < ringStages; s++ {
		fmt.Fprintf(&b, "    mbarrier.init.shared.b64 [eg_ws_mbar_full+%d], 1;\n", s*8)
		fmt.Fprintf(&b, "    mbarrier.init.shared.b64 [eg_ws_mbar_empty+%d], 1;\n", s*8)
	}
	b.WriteString("    fence.mbarrier_init.release.cluster;\nring_ready:\n    bar.sync 0;\n\n")
	fmt.Fprintf(&b, "    // Warp-specialized dynamic register handoff (producer warps 0..%d vs consumer warps %d..7)\n",
		prodWarps-1, prodWarps)
	fmt.Fprintf(&b, "    setmaxnreg.dec.sync.aligned.u32 %d;\n", prodRegs)
	fmt.Fprintf(&b, "    setmaxnreg.inc.sync.aligned.u32 %d;\n\n", consRegs)

	for i, st := range stages {
		slot := i % ringStages
		nextSlot := (i + 1) % ringStages
		parity := (i / ringStages) & 1
		fmt.Fprintf(&b, "    // Stage %d: %s (%s) [slot=%d, prefetch_slot=%d, parity=%d, prod_regs=%d, cons_regs=%d]\n",
			i, st.Name, st.StageKind, slot, nextSlot, parity, st.ProducerRegs, st.ConsumerRegs)
		if dynamicStageRegs {
			fmt.Fprintf(&b, "    // dynamic stage reg hint: producer=%d consumer=%d\n", st.ProducerRegs, st.ConsumerRegs)
		}
		fmt.Fprintf(&b, "    mbarrier.arrive.expect_tx.shared.b64 _, [eg_ws_mbar_full+%d], %d;\n", nextSlot*8, st.TileBytes)
		fmt.Fprintf(&b, "    cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [smem_stage_%d], [tmap_stage_%d, {coord_x, coord_y}], [eg_ws_mbar_full+%d];\n",
			nextSlot, min(i+1, len(stages)-1), nextSlot*8)
		fmt.Fprintf(&b, "    mbarrier.try_wait.parity.shared.b64 p, [eg_ws_mbar_full+%d], %d;\n\n", slot*8, parity)
	}

	if enablePDL {
		b.WriteString("    // PDL Epilogue: launch dependent grids as soon as final stage's last output tile is ready\n")
		b.WriteString("    griddepcontrol.launch_dependents;\n")
	}
	b.WriteString("    ret;\n}\n")
	return b.String()
}
