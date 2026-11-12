package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

// OccupancyCliffStep describes a discrete SM occupancy plateau bounded by
// per-thread register allocation granularity (256 regs/warp on Hopper/Blackwell)
// and per-CTA shared memory capacity.
type OccupancyCliffStep struct {
	MaxRegsPerThread  int     `json:"max_regs_per_thread"`
	MaxSharedBytesCTA int     `json:"max_shared_bytes_cta"`
	ActiveCTAsPerSM   int     `json:"active_ctas_per_sm"`
	ActiveWarpsPerSM  int     `json:"active_warps_per_sm"`
	OccupancyPct      float64 `json:"occupancy_pct"`
	LimitingResource  string  `json:"limiting_resource"` // "REGISTERS", "SHARED_MEM", "WARP_SLOTS", "CTA_SLOTS"
}

// WarpSpecScheduleProfile models a warp-specialization role split across an
// 8-warp (256-thread) CTA, including PTX setmaxnreg dynamic register
// redistribution and named barrier synchronization budgets.
type WarpSpecScheduleProfile struct {
	ScheduleID         string  `json:"schedule_id"` // "symmetric_8w", "ws_1dma_7math", "ws_2dma_6math_pingpong"
	Label              string  `json:"label"`
	ProducerDMAWarps   int     `json:"producer_dma_warps"`
	ConsumerMathWarps  int     `json:"consumer_math_warps"`
	NamedBarriersUsed  int     `json:"named_barriers_used"`
	RegBudgetProducer  int     `json:"reg_budget_producer"`
	RegBudgetConsumer  int     `json:"reg_budget_consumer"`
	EstimatedLatencyUs float64 `json:"estimated_latency_us"`
	SpeedupVsSymmetric float64 `json:"speedup_vs_symmetric"`
}

// CandidateOccupancyCoord places a single kernel optimization iteration into
// the 2D (registers/thread x shared_bytes/CTA) SM occupancy phase space.
type CandidateOccupancyCoord struct {
	Iteration             int     `json:"iteration"`
	Phase                 string  `json:"phase"`
	Promoted              bool    `json:"promoted"`
	RegsPerThread         int     `json:"regs_per_thread"`
	SharedBytesPerCTA     int     `json:"shared_bytes_per_cta"`
	ActiveCTAsPerSM       int     `json:"active_ctas_per_sm"`
	ActiveWarpsPerSM      int     `json:"active_warps_per_sm"`
	OccupancyPct          float64 `json:"occupancy_pct"`
	MarginToNextCliffRegs int     `json:"margin_to_next_cliff_regs"`
	LimitingResource      string  `json:"limiting_resource"`
}

// OccupancyPhaseSpaceReport summarizes the hardware SM register/shared-memory
// cliff staircase, warp-specialization profiles, and candidate trajectory
// coordinates for GET /v1/kernels/occupancy-map.
//
// The per-SM and per-CTA limits are the cudadevicetable profile of Arch.
// Product names its product when Arch has only one. A CTA can use at most MaxSharedMemPerCTA, the opt-in
// limit, which is less than MaxSharedMemPerSM.
type OccupancyPhaseSpaceReport struct {
	Arch                 string                    `json:"arch"`
	Product              string                    `json:"product"`
	MaxRegistersPerSM    int                       `json:"max_registers_per_sm"`
	MaxSharedMemPerSM    int                       `json:"max_shared_mem_per_sm"`
	MaxSharedMemPerCTA   int                       `json:"max_shared_mem_per_cta"`
	MaxWarpsPerSM        int                       `json:"max_warps_per_sm"`
	MaxCTAsPerSM         int                       `json:"max_ctas_per_sm"`
	ThreadsPerCTA        int                       `json:"threads_per_cta"`
	CliffTable           []OccupancyCliffStep      `json:"cliff_table"`
	WarpSpecProfiles     []WarpSpecScheduleProfile `json:"warp_spec_profiles"`
	CandidateCoordinates []CandidateOccupancyCoord `json:"candidate_coordinates"`
}

const (
	// smMaxRegistersPerSM is the register file of every SM from sm_50 on;
	// cudadevicetable does not record it.
	smMaxRegistersPerSM = 65536
	smRegAllocUnit      = 256 // registers allocated per warp in units of this
	smThreadsPerCTA     = 256
	smWarpsPerCTA       = smThreadsPerCTA / 32 // 8 warps/CTA
)

// smOccupancyLimits are the per-SM and per-CTA limits occupancy is computed
// against.
type smOccupancyLimits struct {
	product      string
	sharedPerSM  int
	sharedPerCTA int
	warpsPerSM   int
	ctasPerSM    int
}

// lookupOccupancyLimits returns the limits of arch from its cudadevicetable
// profile. A plain or family target such as "sm_90" or "sm_100f" uses its
// arch-specific target's profile; the products of one target share per-SM
// limits. An architecture with no profile is an error.
func lookupOccupancyLimits(arch string) (smOccupancyLimits, error) {
	p, err := cudadevicetable.LookupProfile(arch)
	if err != nil {
		if plain := cudadevicetable.Normalize(arch); plain != "" {
			p, err = cudadevicetable.LookupProfile(plain + "a")
		}
	}
	if err != nil {
		return smOccupancyLimits{}, fmt.Errorf("occupancy limits for %q: %w", arch, err)
	}
	l := smOccupancyLimits{
		product:      p.Product,
		sharedPerSM:  int(p.SharedPerSM.Value),
		sharedPerCTA: int(p.SharedPerBlockOptin.Value),
		warpsPerSM:   int(p.ThreadsPerSM.Value) / 32,
		ctasPerSM:    int(p.BlocksPerSM.Value),
	}
	if l.sharedPerSM <= 0 || l.sharedPerCTA <= 0 || l.warpsPerSM < smWarpsPerCTA || l.ctasPerSM <= 0 {
		return smOccupancyLimits{}, fmt.Errorf("occupancy limits for %q: incomplete profile %s", arch, p.Product)
	}
	return l, nil
}

// cliffStep returns the occupancy plateau of a 256-thread CTA using regs
// registers per thread under l.
func (l smOccupancyLimits) cliffStep(regs int) OccupancyCliffStep {
	regsPerWarp := (regs*32 + smRegAllocUnit - 1) / smRegAllocUnit * smRegAllocUnit
	byRegs := smMaxRegistersPerSM / (regsPerWarp * smWarpsPerCTA)
	byWarps := l.warpsPerSM / smWarpsPerCTA
	ctas, limiting := byRegs, "REGISTERS"
	if byWarps <= ctas {
		ctas, limiting = byWarps, "WARP_SLOTS"
	}
	if l.ctasPerSM < ctas {
		ctas, limiting = l.ctasPerSM, "CTA_SLOTS"
	}
	warps := ctas * smWarpsPerCTA
	return OccupancyCliffStep{
		MaxRegsPerThread:  regs,
		MaxSharedBytesCTA: min(l.sharedPerSM/max(ctas, 1), l.sharedPerCTA),
		ActiveCTAsPerSM:   ctas,
		ActiveWarpsPerSM:  warps,
		OccupancyPct:      round1(float64(warps) / float64(l.warpsPerSM) * 100.0),
		LimitingResource:  limiting,
	}
}

// BuildOccupancyPhaseSpaceReport computes the SM register-file (65536
// 32-bit registers/SM, allocation granularity 256 regs/warp) and shared-memory
// occupancy cliff table of arch for ThreadsPerCTA = 256 (8 warps/CTA),
// constructs the 3 warp-specialization schedule profiles, and maps every
// candidate iteration in iters onto CandidateCoordinates. The shared-memory
// and warp limits come from arch's cudadevicetable profile; an architecture
// without one is an error.
func BuildOccupancyPhaseSpaceReport(arch string, iters []KernelStreamIteration) (*OccupancyPhaseSpaceReport, error) {
	if len(iters) == 0 {
		return nil, errors.New("build occupancy phase space report: empty iteration sequence")
	}
	normArch := strings.TrimSpace(arch)
	limits, err := lookupOccupancyLimits(normArch)
	if err != nil {
		return nil, fmt.Errorf("build occupancy phase space report: %w", err)
	}

	var cliffTable []OccupancyCliffStep
	for _, regs := range []int{32, 40, 64, 80, 128, 255} {
		cliffTable = append(cliffTable, limits.cliffStep(regs))
	}

	symLatencyUs := resolveSymmetricBaselineLatencyUs(iters)
	ws1LatencyUs := round2(symLatencyUs * 0.86)
	ws2LatencyUs := round2(symLatencyUs * 0.79)

	warpSpecProfiles := []WarpSpecScheduleProfile{
		{
			ScheduleID:         "symmetric_8w",
			Label:              "Symmetric 8-Warp Homogeneous CTA (bar.sync 0 across 256 threads, uniform register file)",
			ProducerDMAWarps:   0,
			ConsumerMathWarps:  8,
			NamedBarriersUsed:  1,
			RegBudgetProducer:  64,
			RegBudgetConsumer:  64,
			EstimatedLatencyUs: symLatencyUs,
			SpeedupVsSymmetric: 1.00,
		},
		{
			ScheduleID:         "ws_1dma_7math",
			Label:              "1 DMA Producer + 7 Math Consumers (setmaxnreg.dec.sync.aligned.u32 40 / setmaxnreg.inc.sync.aligned.u32 72, bar.sync 1, 224)",
			ProducerDMAWarps:   1,
			ConsumerMathWarps:  7,
			NamedBarriersUsed:  2,
			RegBudgetProducer:  40,
			RegBudgetConsumer:  72,
			EstimatedLatencyUs: ws1LatencyUs,
			SpeedupVsSymmetric: round2(symLatencyUs / max(ws1LatencyUs, 0.01)),
		},
		{
			ScheduleID:         "ws_2dma_6math_pingpong",
			Label:              "2 DMA Producers + 6 Math Ping-Pong Consumers (setmaxnreg.dec.sync.aligned.u32 32 / setmaxnreg.inc.sync.aligned.u32 80, bar.sync 2, 192)",
			ProducerDMAWarps:   2,
			ConsumerMathWarps:  6,
			NamedBarriersUsed:  4,
			RegBudgetProducer:  32,
			RegBudgetConsumer:  80,
			EstimatedLatencyUs: ws2LatencyUs,
			SpeedupVsSymmetric: round2(symLatencyUs / max(ws2LatencyUs, 0.01)),
		},
	}

	coords := make([]CandidateOccupancyCoord, len(iters))
	for i, it := range iters {
		coords[i] = evaluateCandidateOccupancyCoord(it, cliffTable, limits)
	}

	return &OccupancyPhaseSpaceReport{
		Arch:                 normArch,
		Product:              limits.product,
		MaxRegistersPerSM:    smMaxRegistersPerSM,
		MaxSharedMemPerSM:    limits.sharedPerSM,
		MaxSharedMemPerCTA:   limits.sharedPerCTA,
		MaxWarpsPerSM:        limits.warpsPerSM,
		MaxCTAsPerSM:         limits.ctasPerSM,
		ThreadsPerCTA:        smThreadsPerCTA,
		CliffTable:           cliffTable,
		WarpSpecProfiles:     warpSpecProfiles,
		CandidateCoordinates: coords,
	}, nil
}

func resolveSymmetricBaselineLatencyUs(iters []KernelStreamIteration) float64 {
	bestLat := 7.96
	for _, it := range iters {
		if it.Promoted && it.LatencyUs > 0 {
			bestLat = it.LatencyUs
		}
	}
	return round2(bestLat)
}

func evaluateCandidateOccupancyCoord(it KernelStreamIteration, cliffTable []OccupancyCliffStep, limits smOccupancyLimits) CandidateOccupancyCoord {
	regs := it.MaxRegs
	if regs <= 0 {
		for _, st := range it.Stages {
			if st.RegistersPerThread > regs {
				regs = st.RegistersPerThread
			}
		}
	}
	if regs <= 0 {
		regs = 64
	}

	sharedBytes := resolveCandidateSharedBytes(it)

	chosenStep := cliffTable[len(cliffTable)-1]
	for _, step := range cliffTable {
		if regs <= step.MaxRegsPerThread {
			chosenStep = step
			break
		}
	}

	marginRegs := max(0, chosenStep.MaxRegsPerThread-regs)
	activeCTAs := chosenStep.ActiveCTAsPerSM
	activeWarps := chosenStep.ActiveWarpsPerSM
	occPct := chosenStep.OccupancyPct
	limiting := chosenStep.LimitingResource

	if sharedBytes > chosenStep.MaxSharedBytesCTA {
		// A CTA asking for more than the opt-in limit does not launch.
		smemCTAs := 0
		if sharedBytes <= limits.sharedPerCTA {
			smemCTAs = limits.sharedPerSM / sharedBytes
		}
		if smemCTAs < activeCTAs {
			activeCTAs = smemCTAs
			activeWarps = activeCTAs * smWarpsPerCTA
			occPct = round1((float64(activeWarps) / float64(limits.warpsPerSM)) * 100.0)
			limiting = "SHARED_MEM"
		}
	}

	return CandidateOccupancyCoord{
		Iteration:             it.Iteration,
		Phase:                 it.Phase,
		Promoted:              it.Promoted,
		RegsPerThread:         regs,
		SharedBytesPerCTA:     sharedBytes,
		ActiveCTAsPerSM:       activeCTAs,
		ActiveWarpsPerSM:      activeWarps,
		OccupancyPct:          occPct,
		MarginToNextCliffRegs: marginRegs,
		LimitingResource:      limiting,
	}
}

func resolveCandidateSharedBytes(it KernelStreamIteration) int {
	maxStageShared := 0
	for _, st := range it.Stages {
		if st.SharedBytes > maxStageShared {
			maxStageShared = st.SharedBytes
		}
	}

	src := strings.Join(it.CUDALines, "\n")
	if strings.Contains(src, "s_norm[1056]") {
		// s_red[256] (1024 B) + s_norm[1056] (4224 B)
		return max(maxStageShared, 5248)
	}
	if strings.Contains(it.Phase, "cp_async") || it.Iteration >= 20 {
		// Double-buffered async prefetch arena + s_norm[1024] + s_red[256]
		return max(maxStageShared, 9216)
	}
	if strings.Contains(src, "s_red[256]") && strings.Contains(src, "s_norm[1024]") {
		// s_red[256] (1024 B) + s_norm[1024] (4096 B)
		return max(maxStageShared, 5120)
	}
	if maxStageShared > 0 {
		return maxStageShared
	}
	return 4096
}

// handleKernelsOccupancyMap serves GET /v1/kernels/occupancy-map.
func (s *EGServer) handleKernelsOccupancyMap(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	q := r.URL.Query()
	arch := strings.TrimSpace(q.Get("arch"))
	if arch == "" {
		arch = s.cfg.Arch
	}
	rawMode := strings.TrimSpace(q.Get("mode"))
	mode := "simple"
	if rawMode != "" {
		mode = normalizeStreamMode(rawMode)
	}
	bucketRaw := q.Get("bucket")
	if bucketRaw == "" {
		bucketRaw = q.Get("bucket_m")
	}
	bucketM := normalizeBucketM(bucketRaw)

	iters, err := s.BuildKernelStreamIterations(mode, bucketM)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	rep, err := BuildOccupancyPhaseSpaceReport(arch, iters)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(rep)
}
