package qualify

import (
	"strings"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// A RejectedHopperVariant is a [cudalower.Variant] rejected by
// [FilterHopperVariantsByPTXAS] along with its static compiler resource
// metrics and rejection reasons.
type RejectedHopperVariant struct {
	Variant     cudalower.Variant      `json:"variant"`
	Reasons     []string               `json:"reasons"`
	Registers   int                    `json:"registers,omitempty"`
	SharedBytes int                    `json:"shared_bytes,omitempty"`
	SpillStores int                    `json:"spill_stores,omitempty"`
	SpillLoads  int                    `json:"spill_loads,omitempty"`
	CTAsPerSM   int                    `json:"ctas_per_sm"`
	Diagnostics []ptxasinfo.Diagnostic `json:"diagnostics,omitempty"`
}

// Reason returns the semicolon-separated rejection reasons.
func (r RejectedHopperVariant) Reason() string {
	return strings.Join(r.Reasons, "; ")
}

// A RankedHopperVariant is a [cudalower.Variant] scored by [RankHopperVariants]
// for a concrete [TuningShape] and [cudalower.CostConfig].
type RankedHopperVariant struct {
	Variant           cudalower.Variant `json:"variant"`
	EstimatedNs       float64           `json:"estimated_ns"`
	NumCTAs           int               `json:"num_ctas"`
	ResidentCTAsPerSM int               `json:"resident_ctas_per_sm"`
	Waves             int               `json:"waves"`
	FractionalWaves   float64           `json:"fractional_waves"`
	WorkloadBytes     uint64            `json:"workload_bytes"`
	CombineBytes      uint64            `json:"combine_bytes"`
	WorkloadFLOPs     uint64            `json:"workload_flops"`
}

// FilterHopperVariantsByPTXAS filters cudalower variants against a parsed ptxas -v
// report for arch, rejecting any variant that spills registers (unless
// permitted by gate), triggers wgmma serialization (such as C7519), exceeds
// gate.MaxRegisters, or falls below gate.MinCTAsPerSM resident CTAs per SM on
// Hopper.
func FilterHopperVariantsByPTXAS(variants []cudalower.Variant, report ptxasinfo.Report, arch string, gate StaticGate) ([]cudalower.Variant, []RejectedHopperVariant) {
	qKept, qRejected := FilterVariantsByPTXAS(ToQualifyVariants(variants), report, arch, gate)
	kept := make([]cudalower.Variant, len(qKept))
	for i, qv := range qKept {
		kept[i] = FromQualifyVariant(qv)
	}
	rejected := make([]RejectedHopperVariant, len(qRejected))
	for i, qr := range qRejected {
		rejected[i] = RejectedHopperVariant{
			Variant:     FromQualifyVariant(qr.Variant),
			Reasons:     qr.Reasons,
			Registers:   qr.Registers,
			SharedBytes: qr.SharedBytes,
			SpillStores: qr.SpillStores,
			SpillLoads:  qr.SpillLoads,
			CTAsPerSM:   qr.CTAsPerSM,
			Diagnostics: qr.Diagnostics,
		}
	}
	return kept, rejected
}

// ResidentHopperCTAsPerSM computes the maximum resident CTAs per SM on Hopper
// for a [cudalower.Variant].
func ResidentHopperCTAsPerSM(v cudalower.Variant, regs, staticShared int) int {
	return ResidentCTAsPerSM(ToQualifyVariant(v), regs, staticShared)
}

// RankHopperVariants ranks cudalower variants for shape under cfg using a
// wave-quantized analytical model and returns them sorted from lowest
// EstimatedNs to highest.
func RankHopperVariants(variants []cudalower.Variant, shape TuningShape, cfg cudalower.CostConfig) ([]RankedHopperVariant, error) {
	qRanked, err := RankVariants(ToQualifyVariants(variants), shape, ToQualifyCost(cfg))
	if err != nil {
		return nil, err
	}
	out := make([]RankedHopperVariant, len(qRanked))
	for i, qr := range qRanked {
		out[i] = RankedHopperVariant{
			Variant:           FromQualifyVariant(qr.Variant),
			EstimatedNs:       qr.EstimatedNs,
			NumCTAs:           qr.NumCTAs,
			ResidentCTAsPerSM: qr.ResidentCTAsPerSM,
			Waves:             qr.Waves,
			FractionalWaves:   qr.FractionalWaves,
			WorkloadBytes:     qr.WorkloadBytes,
			CombineBytes:      qr.CombineBytes,
			WorkloadFLOPs:     qr.WorkloadFLOPs,
		}
	}
	return out, nil
}

// SelectHopperByPairedTiming evaluates ABBA paired timing blocks for candidate
// cudalower variants against a baseline using [pairedtiming.Analyze].
func SelectHopperByPairedTiming(variants []cudalower.Variant, timings map[string][]pairedtiming.Block, intercept float64) (cudalower.Variant, pairedtiming.Summary, error) {
	qv, sum, err := SelectByPairedTiming(ToQualifyVariants(variants), timings, intercept)
	if err != nil {
		return cudalower.Variant{}, pairedtiming.Summary{}, err
	}
	return FromQualifyVariant(qv), sum, nil
}

// BuildHopperShapeDispatcher emits a self-contained C++ translation unit
// embedding the distinct winning cudalower variants across runtime batch/row
// buckets shapes and a shape-routing entry function funcName.
func BuildHopperShapeDispatcher(funcName string, shapes []int, winners map[int]cudalower.Variant) (string, error) {
	qWinners := make(map[int]Variant, len(winners))
	for k, v := range winners {
		qWinners[k] = ToQualifyVariant(v)
	}
	return BuildShapeDispatcher(funcName, shapes, qWinners)
}

// A HopperTuner combines static ptxas filtering, wave-quantized analytical
// ranking, ABBA paired-timing selection, and multi-bucket shape dispatcher
// generation for [cudalower.Variant] candidates.
type HopperTuner struct {
	Arch      string
	Gate      StaticGate
	Cost      cudalower.CostConfig
	MinGain   float64
	Intercept float64
}

// Filter runs [FilterHopperVariantsByPTXAS] with t.Arch and t.Gate.
func (t HopperTuner) Filter(variants []cudalower.Variant, report ptxasinfo.Report) ([]cudalower.Variant, []RejectedHopperVariant) {
	return FilterHopperVariantsByPTXAS(variants, report, t.Arch, t.Gate)
}

// Rank runs [RankHopperVariants] with t.Cost.
func (t HopperTuner) Rank(variants []cudalower.Variant, shape TuningShape) ([]RankedHopperVariant, error) {
	return RankHopperVariants(variants, shape, t.Cost)
}

// Select runs [SelectHopperByPairedTiming] with t.Intercept and t.MinGain.
func (t HopperTuner) Select(variants []cudalower.Variant, timings map[string][]pairedtiming.Block) (cudalower.Variant, pairedtiming.Summary, error) {
	qv, sum, err := SelectByPairedTimingWithGain(ToQualifyVariants(variants), timings, t.Intercept, t.MinGain)
	if err != nil {
		return cudalower.Variant{}, pairedtiming.Summary{}, err
	}
	return FromQualifyVariant(qv), sum, nil
}

// BuildDispatcher runs [BuildHopperShapeDispatcher].
func (t HopperTuner) BuildDispatcher(funcName string, shapes []int, winners map[int]cudalower.Variant) (string, error) {
	return BuildHopperShapeDispatcher(funcName, shapes, winners)
}

// TuneShapes filters variants against report, ranks surviving variants at each
// bucket in shapes, and emits a shape-routed C++ dispatcher for funcName.
func (t HopperTuner) TuneShapes(funcName string, variants []cudalower.Variant, report ptxasinfo.Report, shapes []int) (string, map[int]cudalower.Variant, []RejectedHopperVariant, error) {
	qt := Tuner{
		Arch:      t.Arch,
		Gate:      t.Gate,
		Cost:      ToQualifyCost(t.Cost),
		MinGain:   t.MinGain,
		Intercept: t.Intercept,
	}
	src, qWinners, qRejected, err := qt.TuneShapes(funcName, ToQualifyVariants(variants), report, shapes)
	rejected := make([]RejectedHopperVariant, len(qRejected))
	for i, qr := range qRejected {
		rejected[i] = RejectedHopperVariant{
			Variant:     FromQualifyVariant(qr.Variant),
			Reasons:     qr.Reasons,
			Registers:   qr.Registers,
			SharedBytes: qr.SharedBytes,
			SpillStores: qr.SpillStores,
			SpillLoads:  qr.SpillLoads,
			CTAsPerSM:   qr.CTAsPerSM,
			Diagnostics: qr.Diagnostics,
		}
	}
	if err != nil {
		return "", nil, rejected, err
	}
	winners := make(map[int]cudalower.Variant, len(qWinners))
	for k, qv := range qWinners {
		winners[k] = FromQualifyVariant(qv)
	}
	return src, winners, rejected, nil
}

// ToQualifyVariant converts a [cudalower.Variant] into a [Variant].
func ToQualifyVariant(v cudalower.Variant) Variant {
	return Variant{
		Name:   v.Name,
		Op:     v.Op,
		Key:    v.Key,
		Config: v.Config,
		Launch: Launch{
			Block:           v.Launch.Block,
			Warps:           v.Launch.Warps,
			Stages:          v.Launch.Stages,
			TableAhead:      v.Launch.TableAhead,
			SplitK:          v.Launch.SplitK,
			SplitKV:         v.Launch.SplitKV,
			KVDepth:         v.Launch.KVDepth,
			KVHeads:         v.Launch.KVHeads,
			DeviceSplits:    v.Launch.DeviceSplits,
			Swizzle:         v.Launch.Swizzle,
			ClusterCombine:  v.Launch.ClusterCombine,
			BM:              v.Launch.BM,
			BN:              v.Launch.BN,
			GroupM:          v.Launch.GroupM,
			StreamK:         v.Launch.StreamK,
			Swizzle128B:     v.Launch.Swizzle128B,
			WarpSpecialized: v.Launch.WarpSpecialized,
			RowsPerBlock:    v.Launch.RowsPerBlock,
			Unroll:          v.Launch.Unroll,
			Prefetch:        v.Launch.Prefetch,
			MaxM:            v.Launch.MaxM,
			MMA:             v.Launch.MMA,
			SharedBytes:     v.Launch.SharedBytes,
			Registers:       v.Launch.Registers,
			PTXASShared:     v.Launch.PTXASSharedBytes(),
		},
		Entry:  v.Entry,
		Params: v.Params,
		SHA256: v.SHA256,
		Source: v.Source,
	}
}

// FromQualifyVariant converts a [Variant] into a [cudalower.Variant].
func FromQualifyVariant(v Variant) cudalower.Variant {
	out := cudalower.Variant{
		Name:   v.Name,
		Op:     v.Op,
		Key:    v.Key,
		Config: v.Config,
		Launch: cudalower.Launch{
			Block:           v.Launch.Block,
			Warps:           v.Launch.Warps,
			Stages:          v.Launch.Stages,
			TableAhead:      v.Launch.TableAhead,
			SplitK:          v.Launch.SplitK,
			SplitKV:         v.Launch.SplitKV,
			KVDepth:         v.Launch.KVDepth,
			KVHeads:         v.Launch.KVHeads,
			DeviceSplits:    v.Launch.DeviceSplits,
			Swizzle:         v.Launch.Swizzle,
			ClusterCombine:  v.Launch.ClusterCombine,
			BM:              v.Launch.BM,
			BN:              v.Launch.BN,
			GroupM:          v.Launch.GroupM,
			StreamK:         v.Launch.StreamK,
			Swizzle128B:     v.Launch.Swizzle128B,
			WarpSpecialized: v.Launch.WarpSpecialized,
			RowsPerBlock:    v.Launch.RowsPerBlock,
			Unroll:          v.Launch.Unroll,
			Prefetch:        v.Launch.Prefetch,
			MaxM:            v.Launch.MaxM,
			MMA:             v.Launch.MMA,
			SharedBytes:     v.Launch.SharedBytes,
			Registers:       v.Launch.Registers,
		},
		Entry:  v.Entry,
		Params: v.Params,
		SHA256: v.SHA256,
		Source: v.Source,
	}
	out.Launch.SetPTXASSharedBytes(v.Launch.PTXASShared)
	return out
}

// ToQualifyVariants converts a slice of [cudalower.Variant] into [Variant].
func ToQualifyVariants(vs []cudalower.Variant) []Variant {
	out := make([]Variant, len(vs))
	for i, v := range vs {
		out[i] = ToQualifyVariant(v)
	}
	return out
}

// ToQualifyCost converts a [cudalower.CostConfig] into a [CostConfig].
func ToQualifyCost(c cudalower.CostConfig) CostConfig {
	return CostConfig{
		Device:       c.Device,
		Residency:    c.Residency,
		Ceiling:      c.Ceiling,
		TensorTFLOPS: c.TensorTFLOPS,
		SMs:          c.SMs,
		LaunchNs:     c.LaunchNs,
		MaxKeys:      c.MaxKeys,
	}
}
