package egservecmd

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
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
// cliff staircase and the candidates' coordinates in it for
// GET /v1/kernels/occupancy-map.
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
	p, err := devicetable.LookupProfile(arch)
	if err != nil {
		if plain := devicetable.Normalize(arch); plain != "" {
			p, err = devicetable.LookupProfile(plain + "a")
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
		CandidateCoordinates: coords,
	}, nil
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
	sharedBytes := resolveCandidateSharedBytes(it)
	if regs <= 0 {
		// No register count was recorded: the candidate has no place in
		// the staircase.
		return CandidateOccupancyCoord{
			Iteration:         it.Iteration,
			Phase:             it.Phase,
			Promoted:          it.Promoted,
			SharedBytesPerCTA: sharedBytes,
			LimitingResource:  "unknown",
		}
	}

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

// resolveCandidateSharedBytes returns the largest static shared memory any
// stage of it records, or 0 if none does.
func resolveCandidateSharedBytes(it KernelStreamIteration) int {
	n := 0
	for _, st := range it.Stages {
		n = max(n, st.SharedBytes)
	}
	return n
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
