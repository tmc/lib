package rank

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/timing"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// Hopper SM hardware resource limits used by [FilterVariantsByPTXAS],
// [ResidentCTAsPerSM], and [RankVariants].
const (
	HopperSMRegisters       = 65536
	HopperMaxWarpsPerSM     = 64
	HopperMaxSharedPerSM    = 228 * 1024
	HopperMaxRegistersPerTh = 255
	HopperMaxCTAsPerSM      = 32

	// DefaultMinGain is the campaign promotion threshold: a candidate must
	// exceed a 1.015 median ABBA ratio over the baseline or previous winner
	// to be promoted by [SelectByPairedTiming].
	DefaultMinGain = 1.015
)

// Launch is a variant's tunable launch configuration.
type QualifyLaunch struct {
	Block           int    `json:"block"`
	Warps           int    `json:"warps"`
	Stages          int    `json:"stages,omitempty"`
	TableAhead      int    `json:"table_ahead,omitempty"`
	SplitK          int    `json:"split_k,omitempty"`
	SplitKV         int    `json:"split_kv,omitempty"`
	KVDepth         int    `json:"kv_depth,omitempty"`
	KVHeads         int    `json:"kv_heads,omitempty"`
	DeviceSplits    bool   `json:"device_splits,omitempty"`
	Swizzle         bool   `json:"swizzle,omitempty"`
	ClusterCombine  bool   `json:"cluster_combine,omitempty"`
	BM              int    `json:"bm,omitempty"`
	BN              int    `json:"bn,omitempty"`
	GroupM          int    `json:"group_m,omitempty"`
	StreamK         int    `json:"stream_k,omitempty"`
	Swizzle128B     bool   `json:"swizzle_128b,omitempty"`
	WarpSpecialized bool   `json:"warp_specialized,omitempty"`
	RowsPerBlock    int    `json:"rows_per_block,omitempty"`
	Unroll          int    `json:"unroll,omitempty"`
	Prefetch        int    `json:"prefetch,omitempty"`
	MaxM            int    `json:"max_m,omitempty"` // largest m the entry launches; 0 means any
	MMA             string `json:"mma,omitempty"`
	SharedBytes     int    `json:"shared_bytes,omitempty"`
	Registers       int    `json:"registers,omitempty"`
	PTXASShared     int    `json:"-"`
}

// A Variant is one emitted kernel configuration with the metadata an offline
// tuner needs.
type Variant struct {
	Name   string        `json:"name"`
	Op     string        `json:"op"`
	Key    string        `json:"key"`
	Config string        `json:"config"`
	Launch QualifyLaunch `json:"launch"`
	Entry  string        `json:"entry"`
	Params []string      `json:"params"`
	SHA256 string        `json:"sha256"`
	Source string        `json:"-"`
}

// VariantCandidate is an alias for [Variant].
type VariantCandidate = Variant

// StaticGate specifies the static compiler resource constraints that a
// [Variant] must satisfy in [FilterVariantsByPTXAS].
type StaticGate struct {
	// NoSpills rejects any variant whose entry or device function spills
	// registers to local memory (SpillStores > 0 || SpillLoads > 0).
	// Spills are also rejected by default unless AllowSpills is true.
	NoSpills bool

	// AllowSpills permits register spills when NoSpills is false.
	AllowSpills bool

	// MaxRegisters is the maximum registers per thread (0 defaults to 255).
	MaxRegisters int

	// MinCTAsPerSM is the minimum resident CTAs per SM required on Hopper
	// (0 defaults to 1).
	MinCTAsPerSM int

	// MaxCodeBytes, when positive, is the most code bytes
	// ([StructuralBeamCandidate.CodeBytes]) a beam candidate's cubin may
	// hold; a candidate with no recorded size is rejected too. Zero is no
	// limit, and there is no default: the limit is a device's measured
	// capacity, which the caller supplies.
	//
	// The quantity such a capacity bounds is the distinct code one group
	// of SMs that share it executes in a step, kernels resident together
	// included. CodeBytes is the whole compiled image of one candidate,
	// which is at least what any one group executes of it and more when
	// its stages land in different groups
	// ([cudalower.Megakernel.StageGroups]); it does not count other
	// kernels resident with it. So the gate never passes a candidate
	// that alone is over the limit, and may reject one that fits.
	//
	// Only [FilterStructuralBeamByPTXAS] applies it: the per-variant
	// filters see a ptxas report, which has no code size.
	MaxCodeBytes int
}

// A RejectedVariant is a [Variant] rejected by [FilterVariantsByPTXAS] along
// with its static compiler resource metrics and rejection reasons.
type RejectedVariant struct {
	Variant     Variant          `json:"variant"`
	Reasons     []string         `json:"reasons"`
	Registers   int              `json:"registers,omitempty"`
	SharedBytes int              `json:"shared_bytes,omitempty"`
	SpillStores int              `json:"spill_stores,omitempty"`
	SpillLoads  int              `json:"spill_loads,omitempty"`
	CTAsPerSM   int              `json:"ctas_per_sm"`
	Diagnostics []ptx.Diagnostic `json:"diagnostics,omitempty"`
}

// Reason returns the semicolon-separated rejection reasons.
func (r RejectedVariant) Reason() string {
	return strings.Join(r.Reasons, "; ")
}

// FilterVariantsByPTXAS filters variants against a parsed ptxas -v report for
// arch, rejecting any variant that has no function in report, spills
// registers (unless permitted by gate), triggers wgmma serialization (such
// as C7519), exceeds gate.MaxRegisters, or falls below gate.MinCTAsPerSM
// resident CTAs per SM on Hopper.
//
// Surviving variants have their ptxas register and static shared-memory usage
// attached to their Launch metadata for downstream wave-quantized ranking.
func FilterVariantsByPTXAS(variants []Variant, report ptx.Report, arch string, gate StaticGate) ([]Variant, []RejectedVariant) {
	maxRegs := gate.MaxRegisters
	if maxRegs <= 0 {
		maxRegs = HopperMaxRegistersPerTh
	}
	minCTAs := max(gate.MinCTAsPerSM, 1)
	noSpills := gate.NoSpills || !gate.AllowSpills

	var (
		kept     []Variant
		rejected []RejectedVariant
	)
	for _, v := range variants {
		fns := lookupVariantFunctions(report, v.Name, arch)
		var (
			regs         int
			staticShared int
			spillStores  int
			spillLoads   int
			diags        []ptx.Diagnostic
			serialDiags  []ptx.Diagnostic
			spills       bool
		)
		for _, f := range fns {
			if f.Registers > regs {
				regs = f.Registers
			}
			if f.SharedMem > staticShared {
				staticShared = f.SharedMem
			}
			spillStores += f.SpillStores
			spillLoads += f.SpillLoads
			if f.Spills() {
				spills = true
			}
			diags = append(diags, f.Diagnostics...)
			for _, d := range f.Diagnostics {
				if d.WGMMASerialized() || d.Code == "C7519" {
					serialDiags = append(serialDiags, d)
				}
			}
		}

		targetArch := strings.TrimSpace(arch)
		if targetArch == "" && len(report.Targets) == 1 {
			targetArch = strings.TrimSpace(report.Targets[0].Arch)
		}
		ctasPerSM, ctaErr := ResidentCTAsPerSMForArch(v, regs, staticShared, targetArch)
		var reasons []string
		if len(fns) == 0 {
			reasons = append(reasons, fmt.Sprintf("no ptxas entry for %s", cmp.Or(arch, "any arch")))
		}
		if ctaErr != nil {
			reasons = append(reasons, ctaErr.Error())
		}
		if noSpills && spills {
			reasons = append(reasons, fmt.Sprintf("spills registers (%dB store, %dB load)", spillStores, spillLoads))
		}
		if len(serialDiags) > 0 {
			code := serialDiags[0].Code
			if code == "" {
				code = "C7519"
			}
			reasons = append(reasons, fmt.Sprintf("wgmma serialized (%s)", code))
		}
		if regs > maxRegs {
			reasons = append(reasons, fmt.Sprintf("registers %d > max %d", regs, maxRegs))
		}
		if ctasPerSM < minCTAs {
			reasons = append(reasons, fmt.Sprintf("resident CTAs/SM %d < min %d", ctasPerSM, minCTAs))
		}

		if len(reasons) > 0 {
			rejected = append(rejected, RejectedVariant{
				Variant:     v,
				Reasons:     reasons,
				Registers:   regs,
				SharedBytes: v.Launch.SharedBytes + staticShared,
				SpillStores: spillStores,
				SpillLoads:  spillLoads,
				CTAsPerSM:   ctasPerSM,
				Diagnostics: diags,
			})
			continue
		}
		if regs > 0 {
			v.Launch.Registers = regs
		}
		if staticShared > 0 {
			v.Launch.PTXASShared = staticShared
		}
		kept = append(kept, v)
	}
	return kept, rejected
}

type smOccupancyLimits struct {
	maxWarpsPerSM  int
	maxCTAsPerSM   int
	maxSharedPerSM int
	smRegisters    int
	maxRegsPerTh   int
}

func smLimitsForArch(arch string) (smOccupancyLimits, error) {
	arch = strings.TrimSpace(arch)
	if arch == "" {
		return smOccupancyLimits{}, errors.New("resident CTAs/SM: target arch is required")
	}
	prof, err := devicetable.LookupProfile(arch)
	if err != nil {
		if sm, parseErr := cuda.ParseSM(arch); parseErr == nil {
			if alt := sm.ArchAccelerated().Target(); alt != arch {
				prof, err = devicetable.LookupProfile(alt)
			}
		}
	}
	if err != nil {
		return smOccupancyLimits{}, fmt.Errorf("resident CTAs/SM: lookup %q: %w", arch, err)
	}
	if !prof.ThreadsPerSM.Known() || prof.ThreadsPerSM.Value <= 0 {
		return smOccupancyLimits{}, fmt.Errorf("resident CTAs/SM: %s ThreadsPerSM is unknown", arch)
	}
	if !prof.BlocksPerSM.Known() || prof.BlocksPerSM.Value <= 0 {
		return smOccupancyLimits{}, fmt.Errorf("resident CTAs/SM: %s BlocksPerSM is unknown", arch)
	}
	if !prof.SharedPerSM.Known() || prof.SharedPerSM.Value <= 0 {
		return smOccupancyLimits{}, fmt.Errorf("resident CTAs/SM: %s SharedPerSM is unknown", arch)
	}
	return smOccupancyLimits{
		maxWarpsPerSM:  int(prof.ThreadsPerSM.Value) / 32,
		maxCTAsPerSM:   int(prof.BlocksPerSM.Value),
		maxSharedPerSM: int(prof.SharedPerSM.Value),
		smRegisters:    HopperSMRegisters,
		maxRegsPerTh:   HopperMaxRegistersPerTh,
	}, nil
}

// ResidentCTAsPerSMForArch computes the maximum resident CTAs per SM for arch
// using the per-SM limits from [devicetable.LookupProfile]. It returns an error
// when arch is empty, unknown, or has Unknown SM occupancy limits in
// devicetable.
func ResidentCTAsPerSMForArch(v Variant, regs, staticShared int, arch string) (int, error) {
	lim, err := smLimitsForArch(arch)
	if err != nil {
		return 0, err
	}
	return residentCTAsWithLimits(v, regs, staticShared, lim), nil
}

// ResidentCTAsPerSM computes the maximum resident CTAs per SM on Hopper
// ("sm_90a") from [devicetable.LookupProfile] against v.Launch.Block, regs per
// thread, and v.Launch.SharedBytes + staticShared. Prefer
// [ResidentCTAsPerSMForArch] whenever the target architecture is known.
func ResidentCTAsPerSM(v Variant, regs, staticShared int) int {
	ctas, err := ResidentCTAsPerSMForArch(v, regs, staticShared, "sm_90a")
	if err != nil {
		return 0
	}
	return ctas
}

func residentCTAsWithLimits(v Variant, regs, staticShared int, lim smOccupancyLimits) int {
	threads := v.Launch.Block
	if threads <= 0 {
		threads = max(v.Launch.Warps*32, 128)
	}
	warps := (threads + 31) / 32
	if v.Launch.Warps > warps {
		warps = v.Launch.Warps
	}
	ctas := min(lim.maxCTAsPerSM, lim.maxWarpsPerSM/max(warps, 1))

	if regs > 0 {
		if regs > lim.maxRegsPerTh {
			return 0
		}
		regCTAs := lim.smRegisters / (regs * threads)
		ctas = min(ctas, regCTAs)
	}

	sharedBytes := v.Launch.SharedBytes + staticShared
	if sharedBytes == 0 && v.Op == "paged_attention" {
		if a, ok := reconstructPagedAttention(v); ok {
			sharedBytes = a.sharedBytes()
		}
	}
	if sharedBytes > lim.maxSharedPerSM {
		return 0
	}
	if sharedBytes > 0 {
		smemCTAs := lim.maxSharedPerSM / sharedBytes
		ctas = min(ctas, smemCTAs)
	}
	return max(ctas, 0)
}

func lookupVariantFunctions(report ptx.Report, variantName, arch string) []*ptx.Function {
	var fns []*ptx.Function
	collect := func(matchArch func(string) bool) {
		for _, t := range report.Targets {
			if !matchArch(t.Arch) {
				continue
			}
			for _, f := range t.Functions {
				if MatchesVariantFunction(f.Name, variantName) {
					fns = append(fns, f)
				}
			}
		}
	}
	collect(func(tArch string) bool {
		return arch == "" || tArch == "" || tArch == arch
	})
	if len(fns) == 0 && arch != "" {
		baseArch := strings.TrimSuffix(arch, "a")
		collect(func(tArch string) bool {
			return strings.TrimSuffix(tArch, "a") == baseArch
		})
	}
	return fns
}

// MatchesVariantFunction reports whether a PTXAS function symbol (mangled or
// unmangled) belongs to variantName.
func MatchesVariantFunction(funcName, variantName string) bool {
	if variantName == "" {
		return false
	}
	if funcName == variantName || funcName == variantName+"_launch" || funcName == variantName+"_launch_c" || funcName == variantName+"_wgmma" {
		return true
	}
	mangled := fmt.Sprintf("_Z%d%s", len(variantName), variantName)
	if strings.HasPrefix(funcName, mangled) {
		return true
	}
	mangledWGMMA := fmt.Sprintf("_Z%d%s_wgmma", len(variantName)+6, variantName)
	return strings.HasPrefix(funcName, mangledWGMMA)
}

// TuningShape specifies the concrete runtime dimensions used by [RankVariants]
// to price and rank kernel variants.
type TuningShape struct {
	M       int // activation rows for SkinnyGEMM and TileGEMM
	Batch   int // request batch size for PagedAttention (0 defaults to max(M, 1))
	MaxKeys int // maximum attended sequence length for PagedAttention
	Experts int // active expert count for grouped TileGEMM (0 defaults to 1)
}

// CostConfig describes the hardware ceiling and launch parameters used by
// [RankVariants].
type CostConfig struct {
	Device       string
	Residency    diag.Residency
	Ceiling      diag.Ceiling
	TensorTFLOPS float64
	SMs          int
	LaunchNs     float64
	MaxKeys      int
}

// errNoTensorPeak reports a tensor variant ranked on a device with no tensor peak.
var errNoTensorPeak = errors.New("no tensor peak; set CostConfig.TensorTFLOPS or use a ceiling that has one")

// norm fills c's defaults with [cudalower.CostConfig.Norm]. Ranking needs
// a memory ceiling, an FP32 peak and an SM count; a device that lacks one
// is an error, not priced as another device.
func (c CostConfig) norm() (CostConfig, error) {
	n, err := cudalower.CostConfig{
		Device:       c.Device,
		Residency:    c.Residency,
		Ceiling:      c.Ceiling,
		TensorTFLOPS: c.TensorTFLOPS,
		SMs:          c.SMs,
		LaunchNs:     c.LaunchNs,
		MaxKeys:      c.MaxKeys,
	}.Norm()
	if err != nil {
		return c, err
	}
	out := ToQualifyCost(n)
	name := cmp.Or(out.Device, out.Ceiling.Device, out.Ceiling.Architecture)
	if out.Ceiling.PeakTFLOPS <= 0 {
		return c, fmt.Errorf("no FP32 peak for %s", name)
	}
	if out.SMs <= 0 {
		return c, fmt.Errorf("no SM count for %s; set CostConfig.SMs", name)
	}
	return out, nil
}

// A RankedVariant is a [Variant] scored by [RankVariants] for a concrete
// [TuningShape] and [CostConfig].
type RankedVariant struct {
	Variant           Variant `json:"variant"`
	EstimatedNs       float64 `json:"estimated_ns"`
	NumCTAs           int     `json:"num_ctas"`
	ResidentCTAsPerSM int     `json:"resident_ctas_per_sm"`
	Waves             int     `json:"waves"`
	FractionalWaves   float64 `json:"fractional_waves"`
	WorkloadBytes     uint64  `json:"workload_bytes"`
	CombineBytes      uint64  `json:"combine_bytes"`
	WorkloadFLOPs     uint64  `json:"workload_flops"`
}

// VariantMetrics is an alias for [RankedVariant].
type VariantMetrics = RankedVariant

// RankVariants ranks variants for shape under cfg using a wave-quantized
// analytical model and returns them sorted from lowest EstimatedNs to highest.
func RankVariants(variants []Variant, shape TuningShape, cfg CostConfig) ([]RankedVariant, error) {
	normCfg, err := cfg.norm()
	if err != nil {
		return nil, fmt.Errorf("rank variants: %w", err)
	}
	if shape.MaxKeys <= 0 && normCfg.MaxKeys > 0 {
		shape.MaxKeys = normCfg.MaxKeys
	}

	ranked := make([]RankedVariant, len(variants))
	for i, v := range variants {
		rv, err := scoreVariant(v, shape, normCfg)
		if err != nil {
			return nil, fmt.Errorf("rank variants: %s: %w", v.Name, err)
		}
		ranked[i] = rv
	}
	slices.SortFunc(ranked, func(a, b RankedVariant) int {
		if a.EstimatedNs < b.EstimatedNs {
			return -1
		}
		if a.EstimatedNs > b.EstimatedNs {
			return 1
		}
		return strings.Compare(a.Variant.Name, b.Variant.Name)
	})
	return ranked, nil
}

const (
	headDim     = 64
	clusterSize = 8
	attnGroup   = 16
)

func scoreVariant(v Variant, shape TuningShape, cfg CostConfig) (RankedVariant, error) {
	regs := v.Launch.Registers
	staticShared := v.Launch.PTXASShared
	if regs <= 0 {
		regs = defaultVariantRegisters(v)
	}
	var resCTAs int
	if arch := cmp.Or(cfg.Device, cfg.Ceiling.Architecture); arch != "" {
		c, err := ResidentCTAsPerSMForArch(v, regs, staticShared, arch)
		if err != nil {
			return RankedVariant{}, err
		}
		resCTAs = max(c, 1)
	} else {
		resCTAs = max(ResidentCTAsPerSM(v, regs, staticShared), 1)
	}
	slots := max(cfg.SMs*resCTAs, 1)

	rv := RankedVariant{
		Variant:           v,
		ResidentCTAsPerSM: resCTAs,
	}

	bw := cfg.Ceiling.PeakMemoryGBps
	tflops := cfg.Ceiling.PeakTFLOPS

	switch v.Op {
	case "skinny_gemm":
		meta := parseGEMMKey(v.Key)
		m := max(shape.M, 1)
		maxM := v.Launch.MaxM
		rowsPerBlock := max(v.Launch.RowsPerBlock, 1)
		splitK := max(v.Launch.SplitK, 1)
		rv.NumCTAs = max(((meta.n+rowsPerBlock-1)/rowsPerBlock)*splitK, 1)
		rv.FractionalWaves, rv.Waves = sass.Waves(rv.NumCTAs, slots)

		wBytes := weightFormatBytes(meta.weight, meta.n, meta.k)
		xBytes := uint64(m*meta.k*2) * uint64(splitK)
		extraBytes := extraTrafficBytes(meta.extras, m, meta.n)
		outBytes := uint64(m * meta.n * meta.outBits / 8)
		if splitK > 1 {
			rv.CombineBytes = uint64(2*splitK*m*meta.n*4 + 4*(meta.n/rowsPerBlock))
		}
		rv.WorkloadBytes = wBytes + xBytes + extraBytes + outBytes + rv.CombineBytes
		rv.WorkloadFLOPs = uint64(2*m*meta.n*meta.k + m*meta.n*max(len(meta.extras)*2, 1))

		if v.Launch.Prefetch > 0 {
			bw *= 1.15
		}
		baseBytes := rv.WorkloadBytes - rv.CombineBytes
		workNs := max(float64(baseBytes)/bw, float64(rv.WorkloadFLOPs)/(tflops*1000.0))
		waveFactor := float64(rv.Waves) / rv.FractionalWaves
		combineNs := float64(rv.CombineBytes) / bw
		rv.EstimatedNs = workNs*waveFactor + combineNs + cfg.LaunchNs
		if maxM > 0 && m > maxM {
			rv.EstimatedNs += 1e12
		}
		return rv, nil

	case "tile_gemm":
		meta := parseGEMMKey(v.Key)
		m := max(shape.M, 1)
		experts := max(shape.Experts, 1)
		bm := max(v.Launch.BM, 128)
		bn := max(v.Launch.BN, 128)
		tilesM := max((m+bm-1)/bm, 1)
		tilesN := max((meta.n+bn-1)/bn, 1)
		totalTiles := tilesM * tilesN * experts

		if v.Launch.StreamK > 0 {
			rv.NumCTAs = v.Launch.StreamK
		} else {
			rv.NumCTAs = totalTiles
		}
		rv.FractionalWaves, rv.Waves = sass.Waves(rv.NumCTAs, slots)

		nout := meta.n
		if meta.glu {
			nout = meta.n / 2
		}
		wBytes := uint64(experts) * weightFormatBytes(meta.weight, meta.n, meta.k)
		xElem := 2
		if meta.weight == "e4m3" {
			xElem = 1
		}
		xBytes := uint64(m * meta.k * xElem)
		if meta.gather {
			xBytes += uint64(m * 4)
		}
		if meta.grouped {
			xBytes += uint64((experts + 1) * 4)
		}
		extraBytes := extraTrafficBytes(meta.extras, m, nout)
		outBytes := uint64(m * nout * meta.outBits / 8)
		if meta.sumSq {
			outBytes += uint64(m * max(nout/32, 1) * 4)
		}
		if v.Launch.StreamK > 0 {
			splitTiles := min(totalTiles, v.Launch.StreamK)
			rv.CombineBytes = uint64(2*splitTiles*bm*bn*4 + 4*v.Launch.StreamK)
		}
		rv.WorkloadBytes = wBytes + xBytes + extraBytes + outBytes + rv.CombineBytes
		paddedM := tilesM * bm
		epiFlops := 2
		if meta.glu {
			epiFlops += 4
		}
		if meta.sumSq {
			epiFlops += 2
		}
		rv.WorkloadFLOPs = uint64(2*paddedM*meta.n*meta.k + m*nout*epiFlops)

		tflops = cfg.TensorTFLOPS
		if tflops <= 0 {
			return rv, errNoTensorPeak
		}
		if v.Launch.MMA != "wgmma" {
			tflops *= 0.65
		}
		if v.Launch.Swizzle128B {
			bw *= 1.10
		}
		if v.Launch.GroupM > 1 {
			bw *= 1.10
		}
		if v.Launch.WarpSpecialized {
			bw *= 1.05
			tflops *= 1.05
		}

		baseBytes := rv.WorkloadBytes - rv.CombineBytes
		workNs := max(float64(baseBytes)/bw, float64(rv.WorkloadFLOPs)/(tflops*1000.0))
		waveFactor := float64(rv.Waves) / rv.FractionalWaves
		if v.Launch.StreamK > 0 {
			smFrac, smWaves := sass.Waves(rv.NumCTAs, max(cfg.SMs, 1))
			waveFactor = float64(smWaves) / smFrac
		}
		combineNs := float64(rv.CombineBytes) / bw
		rv.EstimatedNs = workNs*waveFactor + combineNs + cfg.LaunchNs
		return rv, nil

	case "paged_attention":
		a, _ := reconstructPagedAttention(v)
		batch := shape.Batch
		if batch <= 0 {
			batch = max(shape.M, 1)
		}
		qlen := max(a.QLen, 1)
		maxKeys := shape.MaxKeys
		if maxKeys <= 0 {
			if a.Window > 0 {
				maxKeys = a.Window + qlen - 1
			} else {
				maxKeys = 1024
			}
		}
		hpb := max(a.KVHeadsPerBlock, 1)
		var splits int
		if a.DeviceSplits {
			_, splits = a.planSplits(batch, maxKeys, slots)
		} else {
			splits = a.splits(maxKeys)
		}
		splits = max(splits, 1)
		rv.NumCTAs = max(batch*(a.Hkv/hpb)*splits, 1)
		rv.FractionalWaves, rv.Waves = sass.Waves(rv.NumCTAs, slots)

		tokens := batch * qlen
		qBytes := uint64(tokens * a.Hq * headDim * a.QBits / 8)
		kvBytes := uint64(batch * maxKeys * a.Hkv * headDim * 2)
		var gateBytes uint64
		if a.Gate {
			gateBytes = uint64(tokens * a.Hq * headDim * 2)
		}
		outBytes := uint64(tokens * a.Hq * headDim * a.OutBits / 8)
		if splits > 1 {
			rv.CombineBytes = 2 * uint64(a.workspaceBytes(batch, maxKeys))
		}
		rv.WorkloadBytes = qBytes + kvBytes + gateBytes + outBytes + rv.CombineBytes
		rv.WorkloadFLOPs = uint64(tokens * a.Hq * maxKeys * 4 * headDim)
		if a.Gate {
			rv.WorkloadFLOPs += uint64(tokens * a.Hq * headDim * 6)
		}

		tflops = cfg.TensorTFLOPS
		if tflops <= 0 {
			return rv, errNoTensorPeak
		}
		if v.Launch.Swizzle {
			bw *= 1.10
		}
		if v.Launch.TableAhead >= 2 {
			bw *= 1.05
		}
		if a.QKFP8 {
			tflops *= 1.05
		}
		baseBytes := rv.WorkloadBytes - rv.CombineBytes
		workNs := max(float64(baseBytes)/bw, float64(rv.WorkloadFLOPs)/(tflops*1000.0))
		waveFactor := float64(rv.Waves) / rv.FractionalWaves
		combineNs := float64(rv.CombineBytes) / bw
		rv.EstimatedNs = workNs*waveFactor + combineNs + cfg.LaunchNs
		return rv, nil
	}

	rv.NumCTAs = 1
	rv.FractionalWaves, rv.Waves = sass.Waves(rv.NumCTAs, slots)
	rv.EstimatedNs = cfg.LaunchNs
	return rv, nil
}

func defaultVariantRegisters(v Variant) int {
	switch v.Op {
	case "skinny_gemm":
		if v.Launch.Prefetch > 0 {
			return 96
		}
		return 64
	case "tile_gemm":
		if v.Launch.MMA == "wgmma" && v.Launch.BN >= 256 {
			return 192
		}
		return 128
	case "paged_attention":
		if v.Launch.KVDepth >= 2 {
			return 160
		}
		return 128
	default:
		return 128
	}
}

type extraOperandMeta struct {
	name      string
	bits      int
	broadcast string // "col", "row", "full"
}

type gemmKeyMeta struct {
	n, k                        int
	weight                      string
	outBits                     int
	grouped, gather, glu, sumSq bool
	extras                      []extraOperandMeta
}

func parseGEMMKey(key string) gemmKeyMeta {
	m := gemmKeyMeta{
		n:       128,
		k:       128,
		weight:  "bf16",
		outBits: 16,
	}
	for _, part := range strings.Split(key, "/") {
		switch {
		case strings.HasPrefix(part, "N="):
			if v, err := strconv.Atoi(part[2:]); err == nil && v > 0 {
				m.n = v
			}
		case strings.HasPrefix(part, "K="):
			if v, err := strconv.Atoi(part[2:]); err == nil && v > 0 {
				m.k = v
			}
		case strings.HasPrefix(part, "w="):
			m.weight = strings.ToLower(part[2:])
		case strings.HasPrefix(part, "out="):
			m.outBits = parseDTypeBits(part[4:])
		case strings.HasPrefix(part, "epi="):
			fields := strings.Split(part[4:], ",")
			for _, f := range fields[1:] {
				toks := strings.Split(f, ":")
				if len(toks) == 3 {
					m.extras = append(m.extras, extraOperandMeta{
						name:      toks[0],
						bits:      parseDTypeBits(toks[1]),
						broadcast: strings.ToLower(toks[2]),
					})
				}
			}
		case part == "grouped=true":
			m.grouped = true
		case part == "gather=true":
			m.gather = true
		case part == "glu":
			m.glu = true
		case part == "sumsq":
			m.sumSq = true
		}
	}
	return m
}

func weightFormatBytes(f string, n, k int) uint64 {
	switch f {
	case "bf16":
		return uint64(n * k * 2)
	case "bf16hilo":
		return uint64(n * k * 4)
	case "nvfp4":
		return uint64(n*k/2 + n*k/16 + 4)
	case "e4m3":
		return uint64(n * k)
	}
	return uint64(n * k * 2)
}

func parseDTypeBits(s string) int {
	switch strings.ToLower(s) {
	case "f32", "i32":
		return 32
	case "bf16", "f16":
		return 16
	case "e4m3", "u8":
		return 8
	case "e2m1", "nvfp4":
		return 4
	case "i64":
		return 64
	default:
		return 16
	}
}

func extraTrafficBytes(extras []extraOperandMeta, m, n int) uint64 {
	var total uint64
	for _, e := range extras {
		elems := n
		switch e.broadcast {
		case "row":
			elems = m
		case "full":
			elems = m * n
		}
		total += uint64(elems * e.bits / 8)
	}
	return total
}

type pagedAttnMeta struct {
	Hq              int
	Hkv             int
	QLen            int
	Window          int
	Page            int
	QBits           int
	OutBits         int
	Chunk           int
	Depth           int
	Stages          int
	TableAhead      int
	KVHeadsPerBlock int
	DeviceSplits    bool
	Swizzle         bool
	ClusterCombine  bool
	QKFP8           bool
	WGMMA           bool
	Gate            bool
	GateStride      int
	GateOffset      int
}

func reconstructPagedAttention(v Variant) (pagedAttnMeta, bool) {
	if v.Op != "paged_attention" {
		return pagedAttnMeta{}, false
	}
	a := pagedAttnMeta{
		Hq:              16,
		Hkv:             2,
		QLen:            1,
		Page:            1,
		QBits:           8,
		OutBits:         32,
		Chunk:           v.Launch.SplitKV,
		Depth:           max(v.Launch.KVDepth, 1),
		Stages:          v.Launch.Stages,
		TableAhead:      max(v.Launch.TableAhead, 1),
		KVHeadsPerBlock: max(v.Launch.KVHeads, 1),
		DeviceSplits:    v.Launch.DeviceSplits,
		Swizzle:         v.Launch.Swizzle,
		ClusterCombine:  v.Launch.ClusterCombine,
		WGMMA:           v.Launch.MMA == "wgmma",
	}
	for _, part := range strings.Split(v.Key, "/") {
		switch {
		case strings.HasPrefix(part, "Hq="):
			if n, err := strconv.Atoi(part[3:]); err == nil && n > 0 {
				a.Hq = n
			}
		case strings.HasPrefix(part, "Hkv="):
			if n, err := strconv.Atoi(part[4:]); err == nil && n > 0 {
				a.Hkv = n
			}
		case strings.HasPrefix(part, "qlen="):
			if n, err := strconv.Atoi(part[5:]); err == nil && n > 0 {
				a.QLen = n
			}
		case strings.HasPrefix(part, "window="):
			if n, err := strconv.Atoi(part[7:]); err == nil && n >= 0 {
				a.Window = n
			}
		case strings.HasPrefix(part, "page="):
			if n, err := strconv.Atoi(part[5:]); err == nil && n > 0 {
				a.Page = n
			}
		case strings.HasPrefix(part, "q="):
			a.QBits = parseDTypeBits(part[2:])
		case strings.HasPrefix(part, "out="):
			a.OutBits = parseDTypeBits(part[4:])
		case part == "qkfp8":
			a.QKFP8 = true
		case strings.HasPrefix(part, "gate="):
			a.Gate = true
			toks := strings.Split(part[5:], ":")
			if len(toks) >= 2 {
				a.GateStride, _ = strconv.Atoi(toks[0])
				a.GateOffset, _ = strconv.Atoi(toks[1])
			}
		}
	}
	if a.Chunk == 0 {
		a.Chunk = 256
		if a.DeviceSplits {
			a.Chunk = 128
		}
	}
	if a.Stages == 0 {
		_, _, _, kw, _, rb := a.geom()
		stageBytes := 2 * 16 * kw * a.Depth * rb
		a.Stages = max(2, min(4, 40<<10/max(stageBytes, 1)))
	}
	return a, true
}

func (a pagedAttnMeta) geom() (G, rows, mrows, kw, hpb, rb int) {
	G = a.Hq / max(a.Hkv, 1)
	hpb = max(a.KVHeadsPerBlock, 1)
	rows = hpb * G * max(a.QLen, 1)
	if a.WGMMA {
		return G, rows, 64, 4, hpb, 64
	}
	mt := 4
	switch {
	case hpb == 2 || rows <= 16:
		mt = 1
	case rows <= 32:
		mt = 2
	}
	mrows, kw = 16*mt, 4/mt
	rb = 64*hpb + 16
	if a.Swizzle {
		rb = 64 * hpb
	}
	return G, rows, mrows, kw, hpb, rb
}

func (a pagedAttnMeta) sharedBytes() int {
	if a.Hkv < 1 || a.Hq%a.Hkv != 0 || a.QLen < 1 {
		return 0
	}
	_, _, mrows, kw, hpb, rb := a.geom()
	depth := max(a.Depth, 1)
	stageBytes := 2 * 16 * kw * depth * rb
	stages := a.Stages
	if stages == 0 {
		stages = max(2, min(4, 40<<10/stageBytes))
	}
	effKW := kw
	if a.WGMMA {
		effKW = 1
	}
	ring := max(stages*stageBytes, 4*effKW*mrows*headDim)
	if a.WGMMA {
		sqBytes := 64 * 64
		if a.Swizzle {
			sqBytes = 64 * 128
		}
		return sqBytes + 8*mrows + 4 + ring
	}
	qStride := 64*hpb + 8
	if a.QKFP8 {
		qStride = 32*hpb + 8
	}
	return 2*mrows*qStride + 8*kw*mrows + 4 + ring
}

func (a pagedAttnMeta) splits(maxKeys int) int {
	if maxKeys < 1 {
		return 0
	}
	chunk := max(a.Chunk, 64)
	s := (maxKeys + chunk - 1) / chunk
	if a.ClusterCombine {
		s = (s + clusterSize - 1) / clusterSize * clusterSize
	}
	return s
}

func (a pagedAttnMeta) planSplits(batch, maxKeys, slots int) (chunk, splits int) {
	if batch < 1 || maxKeys < 1 {
		return 0, 0
	}
	_, _, _, _, hpb, _ := a.geom()
	per := max(1, slots/max(batch*a.Hkv/hpb, 1))
	chunk = max(a.Chunk, ((maxKeys+per-1)/per+63)/64*64)
	splits = (maxKeys + chunk - 1) / chunk
	if a.ClusterCombine {
		splits = (splits + clusterSize - 1) / clusterSize * clusterSize
	}
	return chunk, splits
}

func (a pagedAttnMeta) workspaceBytes(batch, maxKeys int) int {
	_, rows, _, _, hpb, _ := a.geom()
	s := a.splits(maxKeys)
	if a.ClusterCombine {
		s /= clusterSize
	}
	ng := (s + attnGroup - 1) / attnGroup
	units := batch * a.Hkv / hpb
	return 4*units*(1+ng) + 4*units*(s+ng)*rows*(2+headDim)
}

// SelectByPairedTiming evaluates ABBA paired timing blocks for candidate
// variants against a baseline using [pairedtiming.Analyze] and the campaign
// selection screen rule (a candidate is promoted when its median ABBA ratio
// is at least [DefaultMinGain], all blocks are finite and above intercept, and
// it does not regress on blocks).
func SelectByPairedTiming(variants []Variant, timings map[string][]timing.Block, intercept float64) (Variant, timing.Summary, error) {
	return SelectByPairedTimingWithGain(variants, timings, intercept, DefaultMinGain)
}

// SelectByPairedTimingWithGain is like [SelectByPairedTiming] with a custom
// minimum ABBA promotion gain threshold.
func SelectByPairedTimingWithGain(variants []Variant, timings map[string][]timing.Block, intercept, minGain float64) (Variant, timing.Summary, error) {
	if len(variants) == 0 {
		return Variant{}, timing.Summary{}, errors.New("select by paired timing: no variants")
	}
	if len(timings) == 0 {
		return Variant{}, timing.Summary{}, errors.New("select by paired timing: no timing blocks")
	}
	if math.IsNaN(intercept) || math.IsInf(intercept, 0) || intercept < 0 {
		return Variant{}, timing.Summary{}, fmt.Errorf("select by paired timing: invalid intercept %v", intercept)
	}
	if minGain <= 0 {
		minGain = DefaultMinGain
	}

	var (
		haveWinner  bool
		winner      Variant
		winnerSum   timing.Summary
		haveBase    bool
		baseVariant Variant
		baseSum     timing.Summary
		validCount  int
		lastErr     error
	)

	if _, ok := timings[variants[0].Name]; !ok {
		haveBase = true
		baseVariant = variants[0]
		baseSum = timing.Summary{
			Result: timing.Result{
				Ratio:    1.0,
				MinRatio: 1.0,
			},
		}
	}

	for _, v := range variants {
		blocks, ok := timings[v.Name]
		if !ok || len(blocks) == 0 {
			continue
		}
		sum, err := timing.Analyze(blocks, intercept)
		if err != nil {
			lastErr = fmt.Errorf("variant %s: %w", v.Name, err)
			continue
		}
		validCount++

		if !haveBase && math.Abs(sum.Ratio-1.0) <= 1e-9 && math.Abs(sum.MinRatio-1.0) <= 1e-9 {
			haveBase = true
			baseVariant = v
			baseSum = sum
			continue
		}

		if sum.Ratio < minGain {
			continue
		}
		if sum.Wins <= sum.Losses || sum.MinRatio < 1.0 {
			continue
		}
		if !haveWinner || sum.Ratio > winnerSum.Ratio {
			haveWinner = true
			winner = v
			winnerSum = sum
		}
	}

	if haveWinner {
		return winner, winnerSum, nil
	}
	if validCount == 0 && lastErr != nil {
		return Variant{}, timing.Summary{}, fmt.Errorf("select by paired timing: %w", lastErr)
	}
	if haveBase && validCount > 0 {
		return baseVariant, baseSum, nil
	}
	return Variant{}, timing.Summary{}, fmt.Errorf("select by paired timing: no variant met minimum gain %.4f", minGain)
}

// ShapeBucket binds a runtime M bound (Max == 0 means unbounded fallback) to a
// winning [Variant].
type ShapeBucket struct {
	Max     int
	Variant Variant
}

// Route is an alias for [ShapeBucket].
type Route = ShapeBucket

// ShapeDispatcher holds a generated C++ shape-routing dispatcher translation unit.
type ShapeDispatcher struct {
	FuncName string
	Buckets  []ShapeBucket
	Source   string
}

// BuildShapeDispatcher emits a self-contained C++ translation unit embedding
// the distinct winning variants across runtime batch/row buckets shapes and a
// shape-routing entry function funcName (plus extern "C" <funcName>_c) that
// dispatches each runtime m to its winning variant.
//
// Shape 0 is the route for every m above the largest bucket; without it,
// the largest bucket's winner takes that route. The variant on that route
// must accept any m (Launch.MaxM == 0), and each bucket's winner must
// accept the bucket's bound.
func BuildShapeDispatcher(funcName string, shapes []int, winners map[int]Variant) (string, error) {
	if !cIdent(funcName) {
		return "", fmt.Errorf("build shape dispatcher: bad function name %q", funcName)
	}
	if len(shapes) == 0 || len(winners) == 0 {
		return "", fmt.Errorf("build shape dispatcher %s: empty shapes or winners", funcName)
	}

	seen := make(map[int]bool, len(shapes))
	var buckets []int
	hasUnbounded := false
	for _, s := range shapes {
		if s < 0 {
			return "", fmt.Errorf("build shape dispatcher %s: negative shape %d", funcName, s)
		}
		if s == 0 {
			hasUnbounded = true
			continue
		}
		if !seen[s] {
			seen[s] = true
			buckets = append(buckets, s)
		}
	}
	slices.Sort(buckets)
	if _, ok := winners[0]; ok {
		hasUnbounded = true
	}
	if len(buckets) == 0 && !hasUnbounded {
		return "", fmt.Errorf("build shape dispatcher %s: no valid shape buckets", funcName)
	}

	var routes []Route
	for i, s := range buckets {
		v, ok := winners[s]
		if !ok {
			return "", fmt.Errorf("build shape dispatcher %s: missing winner for shape %d", funcName, s)
		}
		if v.Name == "" || v.Entry == "" || v.Source == "" {
			return "", fmt.Errorf("build shape dispatcher %s: incomplete winner variant for shape %d", funcName, s)
		}
		maxBound := s
		if i == len(buckets)-1 && !hasUnbounded {
			maxBound = 0
		}
		routes = append(routes, Route{Max: maxBound, Variant: v})
	}
	if hasUnbounded {
		v, ok := winners[0]
		if !ok {
			return "", fmt.Errorf("build shape dispatcher %s: missing unbounded winner for shape 0", funcName)
		}
		if v.Name == "" || v.Entry == "" || v.Source == "" {
			return "", fmt.Errorf("build shape dispatcher %s: incomplete unbounded winner variant", funcName)
		}
		routes = append(routes, Route{Max: 0, Variant: v})
	}
	return Dispatcher(funcName, routes)
}

// Dispatcher emits a C++ translation unit holding every routed variant and a
// shape-routing entry function name (and extern "C" <name>_c).
//
// The last route must be unbounded, so every m reaches a kernel, and a
// variant with a Launch.MaxM bound may only take a route whose Max is
// within it.
func Dispatcher(name string, routes []Route) (string, error) {
	if !cIdent(name) || len(routes) == 0 {
		return "", fmt.Errorf("dispatcher %q: bad name or no routes", name)
	}
	if last := routes[len(routes)-1]; last.Max != 0 {
		return "", fmt.Errorf("dispatcher %s: last route %s is bounded at %d; m > %d would launch nothing", name, last.Variant.Name, last.Max, last.Max)
	}
	for _, r := range routes {
		if !r.Variant.launches(r.Max) {
			return "", fmt.Errorf("dispatcher %s: variant %s launches m <= %d, not %s", name, r.Variant.Name, r.Variant.Launch.MaxM, boundString(r.Max))
		}
	}
	var params []string
	for _, r := range routes {
		if len(r.Variant.Params) > len(params) {
			params = r.Variant.Params
		}
	}
	names := paramNames(params)
	var b strings.Builder
	seen := make(map[string]bool)
	for _, r := range routes {
		if !seen[r.Variant.Name] {
			seen[r.Variant.Name] = true
			fmt.Fprintf(&b, "// variant %s %s %s sha256=%s\n", r.Variant.Name, r.Variant.Key, r.Variant.Config, r.Variant.SHA256)
			b.WriteString(r.Variant.Source)
		}
	}
	fmt.Fprintf(&b, "\ninline void %s(%s, cudaStream_t stream) {\n", name, strings.Join(params, ", "))
	for i, r := range routes {
		args, err := subsequence(r.Variant.Params, params, names)
		if err != nil {
			return "", fmt.Errorf("dispatcher %s: variant %s: %w", name, r.Variant.Name, err)
		}
		call := fmt.Sprintf("%s(%s, stream); return;", r.Variant.Entry, strings.Join(args, ", "))
		if r.Max > 0 {
			fmt.Fprintf(&b, "    if (%s <= %d) { %s }\n", names[0], r.Max, call)
		} else {
			fmt.Fprintf(&b, "    %s\n", call)
			if i != len(routes)-1 {
				return "", fmt.Errorf("dispatcher %s: unbounded route %s is not last", name, r.Variant.Name)
			}
		}
	}
	b.WriteString("}\n")
	fmt.Fprintf(&b, "extern \"C\" void %s_c(%s, cudaStream_t stream) {\n    %s(%s, stream);\n}\n",
		name, strings.Join(params, ", "), name, strings.Join(names, ", "))
	return b.String(), nil
}

// launches reports whether v's entry launches every m <= bound, where
// bound 0 means any m.
func (v Variant) launches(bound int) bool {
	return v.Launch.MaxM <= 0 || bound > 0 && bound <= v.Launch.MaxM
}

func boundString(bound int) string {
	if bound == 0 {
		return "any m"
	}
	return fmt.Sprintf("m <= %d", bound)
}

func paramNames(params []string) []string {
	names := make([]string, len(params))
	for i, p := range params {
		f := strings.Fields(p)
		names[i] = f[len(f)-1]
	}
	return names
}

func subsequence(sub, full, names []string) ([]string, error) {
	var args []string
	j := 0
	for _, p := range sub {
		for j < len(full) && full[j] != p {
			j++
		}
		if j == len(full) {
			return nil, fmt.Errorf("parameter %q not in dispatcher parameters", p)
		}
		args = append(args, names[j])
		j++
	}
	return args, nil
}

func cIdent(s string) bool {
	if s == "" {
		return false
	}
	for i, c := range s {
		if !(c == '_' || 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z' || i > 0 && '0' <= c && c <= '9') {
			return false
		}
	}
	return true
}

// TunerConfig is an alias for [Tuner].
type TunerConfig = Tuner

// TuningResult holds the output of a closed-loop [Tuner.TuneShapes] run.
type TuningResult struct {
	DispatcherSource string
	Winners          map[int]Variant
	Rejected         []RejectedVariant
}

// A Tuner combines static ptxas filtering, wave-quantized analytical ranking,
// ABBA paired-timing selection, and multi-bucket shape dispatcher generation.
type Tuner struct {
	Arch      string
	Gate      StaticGate
	Cost      CostConfig
	MinGain   float64
	Intercept float64
}

// Filter runs [FilterVariantsByPTXAS] with t.Arch and t.Gate.
func (t Tuner) Filter(variants []Variant, report ptx.Report) ([]Variant, []RejectedVariant) {
	return FilterVariantsByPTXAS(variants, report, t.Arch, t.Gate)
}

// Rank runs [RankVariants] with t.Cost.
func (t Tuner) Rank(variants []Variant, shape TuningShape) ([]RankedVariant, error) {
	return RankVariants(variants, shape, t.Cost)
}

// Select runs [SelectByPairedTimingWithGain] with t.Intercept and t.MinGain.
func (t Tuner) Select(variants []Variant, timings map[string][]timing.Block) (Variant, timing.Summary, error) {
	return SelectByPairedTimingWithGain(variants, timings, t.Intercept, t.MinGain)
}

// BuildDispatcher runs [BuildShapeDispatcher].
func (t Tuner) BuildDispatcher(funcName string, shapes []int, winners map[int]Variant) (string, error) {
	return BuildShapeDispatcher(funcName, shapes, winners)
}

// TuneShapes filters variants against report, ranks surviving variants at
// each bucket in shapes, and emits a shape-routed C++ dispatcher for
// funcName. A variant report does not mention is rejected, so an empty
// report leaves no surviving variants.
//
// A bucket's candidates are the variants that launch every m up to its
// bound; the route for m above the largest bucket (shape 0, or the largest
// bucket when shapes has no 0) takes only variants that launch any m.
// Shape 0 is ranked at one more than the largest bucket.
func (t Tuner) TuneShapes(funcName string, variants []Variant, report ptx.Report, shapes []int) (string, map[int]Variant, []RejectedVariant, error) {
	surviving, rejected := t.Filter(variants, report)
	if len(surviving) == 0 {
		return "", nil, rejected, fmt.Errorf("tune shapes %s: no surviving variants", funcName)
	}
	largest, hasZero := 0, false
	for _, s := range shapes {
		largest = max(largest, s)
		hasZero = hasZero || s == 0
	}
	winners := make(map[int]Variant, len(shapes))
	for _, s := range shapes {
		bound, m := s, s
		switch {
		case s == 0:
			m = largest + 1
		case s == largest && !hasZero:
			bound = 0
		}
		var fit []Variant
		for _, v := range surviving {
			if v.launches(bound) {
				fit = append(fit, v)
			}
		}
		ranked, err := t.Rank(fit, TuningShape{M: m, Batch: m})
		if err != nil {
			return "", nil, rejected, fmt.Errorf("tune shapes %s: %w", funcName, err)
		}
		if len(ranked) == 0 {
			return "", nil, rejected, fmt.Errorf("tune shapes %s: no surviving variant launches %s for shape %d", funcName, boundString(bound), s)
		}
		winners[s] = ranked[0].Variant
	}
	src, err := t.BuildDispatcher(funcName, shapes, winners)
	if err != nil {
		return "", nil, rejected, err
	}
	return src, winners, rejected, nil
}
