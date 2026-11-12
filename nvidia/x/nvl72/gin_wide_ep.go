package nvl72

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/moonep"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

// RackGeneration names a GB200 or GB300 NVL72 rack generation (e.g., [GenGB200]
// or [GenGB300]).
type RackGeneration = string

// MultiRackPodEPEstimate aliases [PodEPEstimate] returned by
// [EstimateMultiRackPodEP].
type MultiRackPodEPEstimate = PodEPEstimate

// A GINScaleOutPlan pairs a [MultiRackPodEPEstimate] with the [nccldev.Requirements]
// and per-rack symmetric window sizing needed to execute Tier-1/2 intra-rack LSA
// (multimem / NVLink) and Tier-4 inter-rack rail GIN (ncclGin::put / waitSignal)
// inside a single persistent Wide-EP kernel
// (compiled/linked; loopback-emulated; never executed over a network).
type GINScaleOutPlan struct {
	Pod              MultiRackPodEPEstimate
	DispatchWinBytes uint
	CombineWinBytes  uint
	GinContexts      int
	Requirements     nccldev.Requirements
	RailDescriptor   nccldev.GinDescriptor
}

func alignWin256(n uint64) uint {
	if n == 0 {
		return 256
	}
	return uint((n + 255) &^ 255)
}

// PlanGINMultiRackEP estimates multi-rack Wide-EP traffic for gen across
// numRacks racks and returns the symmetric window sizes, [nccldev.Requirements],
// and rail [nccldev.GinDescriptor] for hybrid intra-rack LSA + inter-rack GIN
// execution.
func PlanGINMultiRackEP(gen RackGeneration, numRacks, tokensPerGPU, hiddenDim, topK, numExperts int) (*GINScaleOutPlan, error) {
	est, err := EstimateMultiRackPodEP(gen, numRacks, tokensPerGPU, hiddenDim, topK, numExperts)
	if err != nil {
		return nil, err
	}

	const ginContexts = 4
	routesPerGPU := uint64(tokensPerGPU) * uint64(topK)
	dispatchSlotBytes := uint64(hiddenDim*2 + 16)
	combineSlotBytes := uint64(hiddenDim * 2)

	dispatchRaw := max(
		est.HierarchicalInterRackDispatchBytes+est.Stage2IntraRackNVLinkDispatchBytes,
		routesPerGPU*dispatchSlotBytes,
	)
	combineRaw := max(
		est.HierarchicalInterRackCombineBytes+est.Stage1IntraRackNVLinkCombineBytes,
		routesPerGPU*combineSlotBytes,
	)

	conn := nccl.GinConnectionNone
	railBarriers := 0
	if numRacks > 1 {
		conn = nccl.GinConnectionRail
		railBarriers = 2
	}

	reqs := nccldev.Requirements{
		Barriers:        2,
		LsaBarriers:     2,
		Multimem:        true,
		GinConnection:   conn,
		GinForceEnable:  true,
		GinContexts:     ginContexts,
		GinSignals:      numRacks * 2,
		GinCounters:     numRacks,
		RailGinBarriers: railBarriers,
	}
	desc := nccldev.GinDescriptor{
		WindowIndex:  0,
		Context:      0,
		Signal0:      0,
		SignalCount:  numRacks * 2,
		Counter0:     0,
		CounterCount: numRacks,
	}

	return &GINScaleOutPlan{
		Pod:              est,
		DispatchWinBytes: alignWin256(dispatchRaw),
		CombineWinBytes:  alignWin256(combineRaw),
		GinContexts:      ginContexts,
		Requirements:     reqs,
		RailDescriptor:   desc,
	}, nil
}

// GINHybridWideEPDispatch emits a self-contained CUDA C++ source defining
// nvl72_gin_hybrid_dispatch, which routes intra-rack tokens via direct LSA
// symmetric peer stores and inter-rack tokens via rail-team one-sided GIN puts
// and signals.
//
// Each rank receives into [moonep.WorstCaseRecvRows] rows. A route with a
// negative destination rank is masked. A route to a rank past the last or
// a slot outside the receive rows is not sent; the kernel adds one to
// recv_overflow[src_rank] for it, if recv_overflow is not null.
func GINHybridWideEPDispatch(tokensPerRank, hiddenDim, topK, ranksPerRack, numRacks int) (string, error) {
	if tokensPerRank <= 0 {
		return "", fmt.Errorf("nvl72: tokensPerRank %d must be > 0", tokensPerRank)
	}
	if hiddenDim <= 0 {
		return "", fmt.Errorf("nvl72: hiddenDim %d must be > 0", hiddenDim)
	}
	if topK <= 0 {
		return "", fmt.Errorf("nvl72: topK %d must be > 0", topK)
	}
	if ranksPerRack <= 0 {
		return "", fmt.Errorf("nvl72: ranksPerRack %d must be > 0", ranksPerRack)
	}
	if numRacks < 1 {
		return "", fmt.Errorf("nvl72: numRacks %d must be >= 1", numRacks)
	}

	var b strings.Builder
	b.WriteString(Prelude)
	fmt.Fprintf(&b, `
// ============================================================================
// Hybrid Intra-Rack LSA (NVLink) + Inter-Rack Rail GIN Wide-EP Dispatch
// S=%d, H=%d, K=%d, RanksPerRack=%d, NumRacks=%d
// ============================================================================

EG_DEV void nvl72_gin_atomic_inc_u32(uint32_t* addr) {
#if defined(EG_HOST_EMU) || defined(EG_EMU)
    __atomic_fetch_add(addr, 1u, __ATOMIC_SEQ_CST);
#else
    atomicAdd(addr, 1u);
#endif
}

extern "C" __global__ void nvl72_gin_hybrid_dispatch(
    int src_rank,
    const float* __restrict__ local_x,
    const int32_t* __restrict__ dst_ranks,
    const int32_t* __restrict__ dst_slots,
    float* __restrict__ lsa_sym_recv,
    float* __restrict__ gin_rail_recv,
    uint32_t* __restrict__ lsa_store_count,
    uint32_t* __restrict__ rail_put_count,
    uint32_t* __restrict__ rail_sig_arrived,
    uint32_t* __restrict__ hybrid_barrier_epoch,
    uint32_t* __restrict__ recv_overflow) {
    constexpr int S = %d;
    constexpr int H = %d;
    constexpr int K = %d;
    constexpr int RANKS_PER_RACK = %d;
    constexpr int NUM_RACKS = %d;
    constexpr int MAX_SLOTS_PER_RANK = %d; // moonep.WorstCaseRecvRows

    const int src_rack = src_rank / RANKS_PER_RACK;
    const int total_routes = S * K;

    for (int route_idx = (int)blockIdx.x; route_idx < total_routes; route_idx += (int)gridDim.x) {
        const int tok = route_idx / K;
        const int dst_rank = (int)dst_ranks[route_idx];
        const int dst_slot = (int)dst_slots[route_idx];
        if (dst_rank < 0) {
            continue; // masked route
        }
        if (dst_rank >= RANKS_PER_RACK * NUM_RACKS || dst_slot < 0 || dst_slot >= MAX_SLOTS_PER_RANK) {
            if (threadIdx.x == 0 && recv_overflow != nullptr) {
                nvl72_gin_atomic_inc_u32(&recv_overflow[src_rank]);
            }
            continue;
        }
        const int dst_rack = dst_rank / RANKS_PER_RACK;
        const float* __restrict__ src_row = local_x + (size_t)tok * (size_t)H;
        const size_t dst_row_off = ((size_t)dst_rank * (size_t)MAX_SLOTS_PER_RANK + (size_t)dst_slot) * (size_t)H;

        if (dst_rack == src_rack) {
            // Tier-2 Intra-Rack LSA path: direct symmetric peer store over NVLink.
            float* __restrict__ dst_row = lsa_sym_recv + dst_row_off;
            for (int c = (int)threadIdx.x; c < H; c += (int)blockDim.x) {
                dst_row[c] = src_row[c];
            }
            if (threadIdx.x == 0 && lsa_store_count != nullptr) {
                nvl72_gin_atomic_inc_u32(&lsa_store_count[dst_rank]);
            }
        } else {
            // Tier-4 Inter-Rack Rail GIN path: one-sided ncclGin::put + signal increment.
            float* __restrict__ dst_row = gin_rail_recv + dst_row_off;
            for (int c = (int)threadIdx.x; c < H; c += (int)blockDim.x) {
                dst_row[c] = src_row[c];
            }
            if (threadIdx.x == 0) {
                if (rail_put_count != nullptr) {
                    nvl72_gin_atomic_inc_u32(&rail_put_count[src_rack * NUM_RACKS + dst_rack]);
                }
                if (rail_sig_arrived != nullptr) {
                    nvl72_gin_atomic_inc_u32(&rail_sig_arrived[dst_rank]);
                }
            }
        }
    }

    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0 && hybrid_barrier_epoch != nullptr) {
        nvl72_gin_atomic_inc_u32(&hybrid_barrier_epoch[src_rank]);
    }
}
`, tokensPerRank, hiddenDim, topK, ranksPerRack, numRacks,
		tokensPerRank, hiddenDim, topK, ranksPerRack, numRacks,
		moonep.WorstCaseRecvRows(ranksPerRack*numRacks, tokensPerRank, topK))

	return b.String(), nil
}
