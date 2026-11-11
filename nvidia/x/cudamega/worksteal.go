package cudamega

import (
	"errors"
	"fmt"
	"strings"
)

// WorkStealConfig configures dynamic inter-frame SM work-stealing for simulation
// SMs and multi-slot token stream dispatch across serve SMs.
type WorkStealConfig struct {
	EntryName           string
	TotalSMs            int
	TrainSMs            int
	ServeSMs            int
	SimSMs              int
	FrameIntervalNs     int64
	FrameWorkEstimateNs int64
	GuardMarginNs       int64
	ServeSlots          int
}

// Validate checks that the SM partition, frame timing window, serve slot count,
// and entry identifier are valid.
func (c WorkStealConfig) Validate() error {
	if !isValidCIdentifier(c.EntryName) {
		return fmt.Errorf("cudamega: invalid EntryName %q", c.EntryName)
	}
	if c.TotalSMs <= 0 {
		return fmt.Errorf("cudamega: TotalSMs %d must be > 0", c.TotalSMs)
	}
	if c.TrainSMs <= 0 {
		return fmt.Errorf("cudamega: TrainSMs %d must be > 0", c.TrainSMs)
	}
	if c.ServeSMs <= 0 {
		return fmt.Errorf("cudamega: ServeSMs %d must be > 0", c.ServeSMs)
	}
	if c.SimSMs <= 0 {
		return fmt.Errorf("cudamega: SimSMs %d must be > 0", c.SimSMs)
	}
	if sum := c.TrainSMs + c.ServeSMs + c.SimSMs; sum > c.TotalSMs {
		return fmt.Errorf("cudamega: role SM sum %d (%d+%d+%d) exceeds TotalSMs %d", sum, c.TrainSMs, c.ServeSMs, c.SimSMs, c.TotalSMs)
	}
	if c.FrameIntervalNs <= 0 {
		return fmt.Errorf("cudamega: FrameIntervalNs %d must be > 0", c.FrameIntervalNs)
	}
	if c.FrameWorkEstimateNs <= 0 {
		return fmt.Errorf("cudamega: FrameWorkEstimateNs %d must be > 0", c.FrameWorkEstimateNs)
	}
	if c.GuardMarginNs < 0 {
		return fmt.Errorf("cudamega: GuardMarginNs %d must be >= 0", c.GuardMarginNs)
	}
	if c.FrameWorkEstimateNs >= c.FrameIntervalNs-c.GuardMarginNs {
		return fmt.Errorf("cudamega: FrameWorkEstimateNs (%d) + GuardMarginNs (%d) must be < FrameIntervalNs (%d)",
			c.FrameWorkEstimateNs, c.GuardMarginNs, c.FrameIntervalNs)
	}
	if c.ServeSlots < 0 || c.ServeSlots > c.ServeSMs {
		return fmt.Errorf("cudamega: ServeSlots %d must be in 0..%d", c.ServeSlots, c.ServeSMs)
	}
	return nil
}

func (c WorkStealConfig) effectiveServeSlots() int {
	if c.ServeSlots > 0 {
		return c.ServeSlots
	}
	return c.ServeSMs
}

func isValidCIdentifier(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		ch := s[i]
		isAlpha := (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_'
		isDigit := ch >= '0' && ch <= '9'
		if i == 0 && !isAlpha {
			return false
		}
		if !isAlpha && !isDigit {
			return false
		}
	}
	return true
}

// WorkStealStats summarizes the deterministic simulation of dynamic SM
// work-stealing and multi-slot serve dispatch over a run window.
type WorkStealStats struct {
	TotalIntervals     int
	SimFramesRendered  int
	StolenTrainTiles   int
	ActiveServeStreams int
	EffectiveTrainSMs  float64
}

// SimulateWorkSteal computes how many training microbatch tiles the simulation
// SMs steal during inter-frame sleep windows over durationNs and the resulting
// average effective training SM count.
func SimulateWorkSteal(cfg WorkStealConfig, durationNs int64, tileDurationNs int64) (WorkStealStats, error) {
	if err := cfg.Validate(); err != nil {
		return WorkStealStats{}, err
	}
	if durationNs <= 0 {
		return WorkStealStats{}, errors.New("cudamega: durationNs must be > 0")
	}
	if tileDurationNs <= 0 {
		return WorkStealStats{}, errors.New("cudamega: tileDurationNs must be > 0")
	}

	fullIntervals := durationNs / cfg.FrameIntervalNs
	remNs := durationNs % cfg.FrameIntervalNs

	stealWindowPerInterval := cfg.FrameIntervalNs - cfg.FrameWorkEstimateNs - cfg.GuardMarginNs
	tilesPerSMPerInterval := stealWindowPerInterval / tileDurationNs

	totalIntervals := int(fullIntervals)
	simFrames := int(fullIntervals)
	stolenTiles := int(fullIntervals) * cfg.SimSMs * int(tilesPerSMPerInterval)

	if remNs > 0 {
		totalIntervals++
		if remNs >= cfg.FrameWorkEstimateNs {
			simFrames++
			stealEnd := cfg.FrameIntervalNs - cfg.GuardMarginNs
			if remNs < stealEnd {
				stealEnd = remNs
			}
			avail := stealEnd - cfg.FrameWorkEstimateNs
			if avail > 0 {
				stolenTiles += cfg.SimSMs * int(avail/tileDurationNs)
			}
		}
	}

	stolenWorkNs := int64(stolenTiles) * tileDurationNs
	effectiveTrainSMs := float64(cfg.TrainSMs) + float64(stolenWorkNs)/float64(durationNs)

	return WorkStealStats{
		TotalIntervals:     totalIntervals,
		SimFramesRendered:  simFrames,
		StolenTrainTiles:   stolenTiles,
		ActiveServeStreams: cfg.effectiveServeSlots(),
		EffectiveTrainSMs:  effectiveTrainSMs,
	}, nil
}

// EmitWorkStealDispatchSource emits a self-contained CUDA C++/PTX device helper
// header for dynamic SM work-stealing and multi-slot serve stream dispatch.
//
// A simulation CTA calls cudamega_sim_can_steal_tile once before each stolen
// tile, a bounded block of work. It reads the yield word that [RoleBackground]
// reads, and refuses the tile while the word asks for a pause or to leave,
// so that one word asks both background roles and stealing CTAs to give
// their SMs back.
func EmitWorkStealDispatchSource(cfg WorkStealConfig) (string, error) {
	if err := cfg.Validate(); err != nil {
		return "", err
	}
	serveSlots := cfg.effectiveServeSlots()
	stealGuardNs := cfg.FrameWorkEstimateNs + cfg.GuardMarginNs
	serveEndSM := cfg.TrainSMs + cfg.ServeSMs

	var b strings.Builder
	fmt.Fprintf(&b, "// Generated by cudamega.EmitWorkStealDispatchSource for %s\n", cfg.EntryName)
	fmt.Fprintf(&b, "// SM partition: total=%d train=%d serve=%d (slots=%d) sim=%d\n",
		cfg.TotalSMs, cfg.TrainSMs, cfg.ServeSMs, serveSlots, cfg.SimSMs)
	b.WriteString("#pragma once\n")
	b.WriteString("#include <stdint.h>\n")
	b.WriteString(backgroundSource)
	b.WriteString("\n")
	fmt.Fprintf(&b, "#define CUDAMEGA_WS_TOTAL_SMS %du\n", cfg.TotalSMs)
	fmt.Fprintf(&b, "#define CUDAMEGA_WS_TRAIN_SMS %du\n", cfg.TrainSMs)
	fmt.Fprintf(&b, "#define CUDAMEGA_WS_SERVE_SMS %du\n", cfg.ServeSMs)
	fmt.Fprintf(&b, "#define CUDAMEGA_WS_SIM_SMS %du\n", cfg.SimSMs)
	fmt.Fprintf(&b, "#define CUDAMEGA_WS_SERVE_SLOTS %du\n", serveSlots)
	fmt.Fprintf(&b, "#define CUDAMEGA_WS_FRAME_INTERVAL_NS %dULL\n", cfg.FrameIntervalNs)
	fmt.Fprintf(&b, "#define CUDAMEGA_WS_FRAME_WORK_ESTIMATE_NS %dULL\n", cfg.FrameWorkEstimateNs)
	fmt.Fprintf(&b, "#define CUDAMEGA_WS_GUARD_MARGIN_NS %dULL\n", cfg.GuardMarginNs)
	fmt.Fprintf(&b, "#define CUDAMEGA_WS_STEAL_THRESHOLD_NS %dULL\n\n", stealGuardNs)

	b.WriteString("__device__ __forceinline__ uint32_t cudamega_read_smid_ws() {\n")
	b.WriteString("    uint32_t smid;\n")
	b.WriteString("    asm volatile(\"mov.u32 %0, %smid;\" : \"=r\"(smid));\n")
	b.WriteString("    return smid;\n")
	b.WriteString("}\n\n")

	b.WriteString("__device__ __forceinline__ uint64_t cudamega_read_globaltimer_ws() {\n")
	b.WriteString("    uint64_t now_ns;\n")
	b.WriteString("    asm volatile(\"mov.u64 %0, %globaltimer;\" : \"=l\"(now_ns));\n")
	b.WriteString("    return now_ns;\n")
	b.WriteString("}\n\n")

	b.WriteString("__device__ __forceinline__ int cudamega_serve_slot(uint32_t smid) {\n")
	fmt.Fprintf(&b, "    if (smid < %du || smid >= %du) {\n", cfg.TrainSMs, serveEndSM)
	b.WriteString("        return -1;\n")
	b.WriteString("    }\n")
	fmt.Fprintf(&b, "    return (int)((smid - %du) %% %du);\n", cfg.TrainSMs, serveSlots)
	b.WriteString("}\n\n")

	b.WriteString("__device__ __forceinline__ bool cudamega_sim_can_steal_tile(uint64_t now_ns, uint64_t next_frame_tick_ns, const unsigned int* yield) {\n")
	fmt.Fprintf(&b, "    return cudamega_yield_running(cudamega_load_acquire_yield(yield)) && (now_ns + %dULL) < next_frame_tick_ns;\n", stealGuardNs)
	b.WriteString("}\n\n")

	b.WriteString("__device__ __forceinline__ int cudamega_claim_work_tile(int* work_queue_ctr) {\n")
	b.WriteString("    return atomicAdd(work_queue_ctr, 1);\n")
	b.WriteString("}\n")

	return b.String(), nil
}
