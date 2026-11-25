package lower

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// MatmulScheduleKind classifies the lowering schedule family for a Matmul.
type MatmulScheduleKind string

const (
	ScheduleStandard      MatmulScheduleKind = "standard"
	ScheduleSplitK        MatmulScheduleKind = "split_k"
	ScheduleSwapAB        MatmulScheduleKind = "swap_ab"
	SchedulePersistentCTA MatmulScheduleKind = "persistent_cta"
)

// MatmulScheduleCost summarizes the analytical cost-model metrics of a single
// Matmul lowering schedule targeting EffectiveSMs multiprocessors. Lower Score
// is better.
type MatmulScheduleCost struct {
	EffectiveSMs   int
	Grid           [3]int
	LaunchedCTAs   int
	TotalWorkTiles int
	Waves          int
	RegsPerCTA     int
	MaxOccupancy   int
	WasteRatio     float64
	SMUtilization  float64
	Score          float64
}

// MatmulScheduleCandidate pairs a concrete Matmul schedule configuration with
// its family kind and analytical cost breakdown.
type MatmulScheduleCandidate struct {
	Kind   MatmulScheduleKind
	Matmul Matmul
	Cost   MatmulScheduleCost
}

// chooseSplitKForBase picks a wave-quantized SplitK factor that keeps
// baseCTAs*SplitK <= sms (never overshooting into a 2nd wave) and skips
// splitting when baseCTAs already fills >= 75% of SMs or kTiles < 4.
func chooseSplitKForBase(baseCTAs, kTiles, sms int) int {
	if baseCTAs <= 0 || baseCTAs*4 >= sms*3 || kTiles < 4 {
		return 1
	}
	maxSplit := min(kTiles/2, min(16, sms/baseCTAs))
	if maxSplit < 2 {
		return 1
	}
	bestExact := 0
	bestPow2 := 1
	for d := 2; d <= maxSplit; d++ {
		if kTiles%d == 0 {
			bestExact = d
		}
		if d&(d-1) == 0 {
			bestPow2 = d
		}
	}
	if bestExact > 0 {
		return bestExact
	}
	return bestPow2
}

// swapABBN returns the Swap-AB BN tile extent (which tiles logical M).
// For MXFP8 and BF16 on sm_103, BN is floored at 32 (including M=1) so TMA
// scale/data views and tcgen05 MMA dimensions stay legal and fast.
func swapABBN(dtype string, m int) int {
	switch strings.ToLower(strings.TrimSpace(dtype)) {
	case "mxfp8", "bf16":
		return 32
	default:
		if m <= 16 {
			return 16
		}
		return 32
	}
}

// EstimateMatmulScheduleCost evaluates m's analytical schedule cost on a GPU
// with sms streaming multiprocessors (defaulting to GB300's 152 SMs when
// sms <= 0). Lower Score is better.
func EstimateMatmulScheduleCost(m Matmul, sms int) MatmulScheduleCost {
	if sms <= 0 {
		sms = defaultGB300SMs()
	}
	nm, err := m.norm()
	if err != nil {
		return MatmulScheduleCost{EffectiveSMs: sms, Score: math.Inf(1)}
	}
	grid, err := nm.Grid()
	if err != nil {
		return MatmulScheduleCost{EffectiveSMs: sms, Score: math.Inf(1)}
	}
	tilesM, tilesN := nm.tileCounts()
	splitK := max(1, nm.SplitK)
	totalOutputTiles := tilesM * tilesN
	totalWork := totalOutputTiles * splitK
	launchedCTAs := grid[0] * grid[1] * grid[2]

	regs := EstimateMatmulRegsPerCTA(nm)
	maxOcc := ClampOccupancyHint(4, regs)
	if maxOcc < 1 {
		maxOcc = 1
	}

	waves := (totalWork + sms - 1) / sms
	if waves < 1 {
		waves = 1
	}

	logicalArea := float64(max(1, nm.M)) * float64(max(1, nm.N))
	tileArea := float64(totalOutputTiles) * float64(nm.BM) * float64(nm.BN)
	wasteRatio := tileArea / logicalArea

	activeCTAs := min(launchedCTAs, sms)
	smUtil := float64(activeCTAs) / float64(sms)

	kEff := float64(max(1, nm.K)) / float64(splitK)
	workPerWave := float64(nm.BM) * float64(nm.BN) * kEff

	// Modest latency-hiding credit when multiple CTAs can reside per SM.
	occFactor := 1.0
	if maxOcc >= 2 {
		occFactor = 0.96
	}
	// Register permute overhead for SwapAB (lower when TransposeB elides B permute).
	permutePenalty := 1.0
	if nm.SwapAB {
		if nm.TransposeB {
			permutePenalty = 1.02
		} else {
			permutePenalty = 1.05
		}
	}
	// Split-K reduction overhead: single-launch deterministic last-CTA reduction
	// avoids a second kernel launch while keeping FP32 accumulation exact.
	splitKPenalty := 1.0
	if splitK > 1 {
		coeff := 0.02
		if nm.SplitKWorkspace {
			coeff = 0.04
		} else if nm.NondeterministicAtomics {
			coeff = 0.03
		}
		splitKPenalty = 1.0 + coeff*math.Log2(float64(splitK))
	}
	// Persistent-CTA eliminates inter-wave launch/tail overhead when totalWork > sms.
	persistentFactor := 1.0
	if nm.PersistentCTA {
		if totalWork > sms {
			persistentFactor = 0.95
		} else {
			persistentFactor = 1.01
		}
	}

	score := float64(waves) * workPerWave * occFactor * permutePenalty * splitKPenalty * persistentFactor
	return MatmulScheduleCost{
		EffectiveSMs:   sms,
		Grid:           grid,
		LaunchedCTAs:   launchedCTAs,
		TotalWorkTiles: totalWork,
		Waves:          waves,
		RegsPerCTA:     regs,
		MaxOccupancy:   maxOcc,
		WasteRatio:     wasteRatio,
		SMUtilization:  smUtil,
		Score:          score,
	}
}

// CompareMatmulSchedules builds and scores Standard, SplitK, SwapAB (when
// M <= 32), and PersistentCTA schedule candidates for (dtype, m, n, k) on a
// device with sms SMs (defaulting to GB300's 152 SMs when sms <= 0).
// Candidates are returned sorted by ascending Cost.Score (best first).
func CompareMatmulSchedules(dtype string, m, n, k, sms int) []MatmulScheduleCandidate {
	if sms <= 0 {
		sms = defaultGB300SMs()
	}
	dt := strings.ToLower(strings.TrimSpace(dtype))
	allowTrue := true
	base := Matmul{
		Name:        fmt.Sprintf("sched_%s_m%d_n%d_k%d", dt, m, n, k),
		M:           m,
		N:           n,
		K:           k,
		LoadLatency: 4,
		AllowTMA:    &allowTrue,
		TargetArch:  "sm_103",
		RequireTMA:  true,
	}
	switch dt {
	case "bf16":
		spec := egraph.ScaleSpecBF16()
		base.BM, base.BN, base.BK = 64, 64, 128
		base.Scale = &spec
		base.OutputDType = BF16
	case "mxfp8":
		spec := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
		base.BM, base.BN, base.BK = 128, 64, 128
		base.RuntimeK = true
		base.Scale = &spec
		base.OutputDType = F32
	default:
		base.BM, base.BN, base.BK = 16, 64, 32
		base.OutputDType = F32
	}

	var candidates []MatmulScheduleCandidate
	addCand := func(kind MatmulScheduleKind, mm Matmul) {
		mm.Name = fmt.Sprintf("%s_%s", base.Name, kind)
		candidates = append(candidates, MatmulScheduleCandidate{
			Kind:   kind,
			Matmul: mm,
			Cost:   EstimateMatmulScheduleCost(mm, sms),
		})
	}

	// 1. Standard 2D tiled schedule.
	std := base
	std.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(std))
	addCand(ScheduleStandard, std)

	kTiles := (k + base.BK - 1) / base.BK

	// 2. Split-K schedule when base 2D grid under-utilizes sms (defaults to
	//    single-launch deterministic last-CTA reduction).
	stdM, stdN := std.tileCounts()
	if sk := chooseSplitKForBase(stdM*stdN, kTiles, sms); sk > 1 {
		skMM := base
		skMM.SplitK = sk
		skMM.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(skMM))
		addCand(ScheduleSplitK, skMM)
	}

	// 3. Swap-AB schedule for small-M decode (M <= 32, N > M):
	//    N maps onto hardware BM (>= 64 BF16, >= 128 MXFP8), M maps onto BN (>= 32 for MXFP8/BF16).
	if egraph.SwapABEligible(m, n) {
		sw := base
		sw.SwapAB = true
		sw.BN = swapABBN(dt, m)
		swM, swN := sw.tileCounts()
		if sk := chooseSplitKForBase(swM*swN, kTiles, sms); sk > 1 {
			sw.SplitK = sk
		}
		sw.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(sw))
		addCand(ScheduleSwapAB, sw)
	}

	// 4. Persistent-CTA schedule with grid = min(sms, totalWork) and clamped occupancy.
	pers := base
	pers.PersistentCTA = true
	pers.PersistentSMs = sms
	pers.OccupancyHint = ClampOccupancyHint(2, EstimateMatmulRegsPerCTA(pers))
	addCand(SchedulePersistentCTA, pers)

	sort.SliceStable(candidates, func(i, j int) bool {
		return candidates[i].Cost.Score < candidates[j].Cost.Score
	})
	return candidates
}

// SelectBestMatmulSchedule returns the lowest-cost schedule candidate among
// Standard, SplitK, SwapAB, and PersistentCTA for (dtype, m, n, k) on sms SMs
// (defaulting to GB300's 152 SMs when sms <= 0).
func SelectBestMatmulSchedule(dtype string, m, n, k, sms int) MatmulScheduleCandidate {
	cands := CompareMatmulSchedules(dtype, m, n, k, sms)
	return cands[0]
}
