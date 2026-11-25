package advise

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// HardwareDiagnosisKind classifies why a tray or rank is slower than the fleet
// median (or confirms it is healthy or workload-incomparable).
type HardwareDiagnosisKind string

const (
	// HardwareDiagnosisHealthy indicates the tray or rank falls within the
	// fleet noise floor across compute classes, clocks, and collectives.
	HardwareDiagnosisHealthy HardwareDiagnosisKind = "healthy"

	// HardwareDiagnosisWorkloadSplitBatch indicates a collective or decode-step
	// count mismatch (such as a split-batch run) that must be excluded from the
	// hardware baseline rather than blamed on slower GPUs.
	HardwareDiagnosisWorkloadSplitBatch HardwareDiagnosisKind = "workload-split-batch"

	// HardwareDiagnosisClockCap indicates compute-bound kernels (gemm/attention)
	// ran slower than the fleet median AND phase_receipt SM or memory clocks
	// were measurably below the fleet median.
	HardwareDiagnosisClockCap HardwareDiagnosisKind = "clock-cap"

	// HardwareDiagnosisNVLinkLaneSuspect indicates collective kernel time or
	// IKET active transfer time was elevated above the fleet median, distinct
	// from IKET spin wait caused by a slow peer.
	HardwareDiagnosisNVLinkLaneSuspect HardwareDiagnosisKind = "nvlink-lane-suspect"

	// HardwareDiagnosisHostOrOther indicates the tray or rank is slow even
	// though compute classes match the fleet median with no clock cap or NVLink
	// transfer degradation.
	HardwareDiagnosisHostOrOther HardwareDiagnosisKind = "host-or-other-slowdown"
)

const (
	// DefaultHardwareSlowdownPct is the minimum relative slowdown (%) above the
	// fleet median required before flagging a compute class, collective, or
	// tray window as degraded.
	DefaultHardwareSlowdownPct = 5.0

	// DefaultClockDropPct is the minimum relative drop (%) below the fleet
	// median SM or memory clock required to corroborate a clock-cap diagnosis.
	DefaultClockDropPct = 5.0

	// DefaultIKETTransferElevPct is the minimum relative increase (%) in IKET
	// active transfer time above the fleet median required to flag an NVLink
	// lane suspect.
	DefaultIKETTransferElevPct = 10.0
)

// FleetKernelClasses is the canonical display order of per-kernel-class GPU
// compute buckets stored in [FleetSample.ComputeByClass].
var FleetKernelClasses = []string{"gemm", "attention", "moe", "kv_write", "kv_meta", "kv_io", "elementwise", "collective", "other"}

var computeBoundClasses = []string{"gemm", "attention"}

// fleetKernelClass maps a kernel or memcpy timeline event into one of the nine
// canonical hardware-diagnosis classes: collective, kv_write, kv_meta, kv_io,
// moe, attention, gemm, elementwise, or other.
func fleetKernelClass(ev timeline.Event) string {
	return fleetKernelClassWithMap(ev, nil)
}

func fleetKernelClassWithMap(ev timeline.Event, fm *FamilyMap) string {
	if fm != nil && strings.EqualFold(ev.Subtype, "kernel") {
		if fam, ok := fm.Lookup(ev.Name); ok {
			return fam
		}
	}
	if commKind(ev) != "" {
		return "collective"
	}
	if kv := ClassifyKVEvent(ev); kv != KVClassNone {
		return string(kv)
	}
	n := strings.ToLower(ev.Name)
	switch {
	case strings.Contains(n, "moe") || strings.Contains(n, "expert") ||
		strings.Contains(n, "topk_gating") || strings.Contains(n, "grouped_gemm"):
		return "moe"
	case strings.Contains(n, "attention") || strings.Contains(n, "attn") ||
		strings.Contains(n, "flash_fwd") || strings.Contains(n, "flash_bwd") ||
		strings.Contains(n, "fa2_") || strings.Contains(n, "_fa2") ||
		strings.Contains(n, "fa3_") || strings.Contains(n, "_fa3") ||
		strings.Contains(n, "fa4_") || strings.Contains(n, "_fa4") ||
		strings.Contains(n, "fmha") || strings.Contains(n, "sdpa") ||
		strings.Contains(n, "mla_") || strings.Contains(n, "decode_mla"):
		return "attention"
	case strings.Contains(n, "gemm") || strings.Contains(n, "matmul") ||
		strings.Contains(n, "matvec") || strings.Contains(n, "gemv") ||
		strings.Contains(n, "mul_mat") || strings.Contains(n, "nvjet") ||
		strings.Contains(n, "cublas") || strings.Contains(n, "cutlass") ||
		strings.Contains(n, "tcgen05") || strings.Contains(n, "wgmma") ||
		strings.Contains(n, "mma_") ||
		strings.Contains(n, "fp8_blockwise") || strings.Contains(n, "marlin"):
		return "gemm"
	case isElementwise(ev) || isNormKernel(ev.Name) || isQuantKernel(ev.Name) ||
		strings.Contains(n, "rope") || strings.Contains(n, "rotary") ||
		strings.Contains(n, "softmax") || strings.Contains(n, "embedding") ||
		strings.Contains(n, "transpose") || strings.Contains(n, "permute") ||
		strings.Contains(n, "concat") || strings.Contains(n, "slice") ||
		strings.Contains(n, "clamp") || strings.Contains(n, "fill"):
		return "elementwise"
	default:
		return "other"
	}
}

// extractFleetClocks parses SM and memory clock telemetry from capture-status.json
// across ranks (supporting phase_receipt.edges[].gpu.devices[],
// phase_receipt.start_clocks/end_clocks, and system_info).
func extractFleetClocks(ranks []Rank, summaries []RankSummary, primaryDev []uint32, hasDev []bool) (
	traySM, trayMem float64, rankSM, rankMem map[string]float64,
) {
	type parsedStatusClocks struct {
		devSM   map[uint32][]float64
		devMem  map[uint32][]float64
		flatSM  []float64
		flatMem []float64
	}
	parseStatus := func(raw []byte) parsedStatusClocks {
		out := parsedStatusClocks{
			devSM:  make(map[uint32][]float64),
			devMem: make(map[uint32][]float64),
		}
		var env struct {
			Status struct {
				PhaseReceipt *struct {
					Edges []struct {
						GPU *struct {
							Devices []struct {
								Index       uint32  `json:"index"`
								SMClockMHz  *uint32 `json:"sm_clock_mhz"`
								MemClockMHz *uint32 `json:"mem_clock_mhz"`
							} `json:"devices"`
						} `json:"gpu"`
					} `json:"edges"`
					StartClocks *struct {
						SMMHz  float64 `json:"sm_mhz"`
						MemMHz float64 `json:"mem_mhz"`
					} `json:"start_clocks"`
					EndClocks *struct {
						SMMHz  float64 `json:"sm_mhz"`
						MemMHz float64 `json:"mem_mhz"`
					} `json:"end_clocks"`
				} `json:"phase_receipt"`
				SystemInfo *struct {
					StartSMClockMHz uint32 `json:"start_sm_clock_mhz"`
					EndSMClockMHz   uint32 `json:"end_sm_clock_mhz"`
				} `json:"system_info"`
			} `json:"status"`
		}
		if json.Unmarshal(raw, &env) != nil {
			return out
		}
		if pr := env.Status.PhaseReceipt; pr != nil {
			for _, edge := range pr.Edges {
				if edge.GPU == nil {
					continue
				}
				for _, d := range edge.GPU.Devices {
					if d.SMClockMHz != nil && *d.SMClockMHz > 0 {
						out.devSM[d.Index] = append(out.devSM[d.Index], float64(*d.SMClockMHz))
					}
					if d.MemClockMHz != nil && *d.MemClockMHz > 0 {
						out.devMem[d.Index] = append(out.devMem[d.Index], float64(*d.MemClockMHz))
					}
				}
			}
			if pr.StartClocks != nil {
				if pr.StartClocks.SMMHz > 0 {
					out.flatSM = append(out.flatSM, pr.StartClocks.SMMHz)
				}
				if pr.StartClocks.MemMHz > 0 {
					out.flatMem = append(out.flatMem, pr.StartClocks.MemMHz)
				}
			}
			if pr.EndClocks != nil {
				if pr.EndClocks.SMMHz > 0 {
					out.flatSM = append(out.flatSM, pr.EndClocks.SMMHz)
				}
				if pr.EndClocks.MemMHz > 0 {
					out.flatMem = append(out.flatMem, pr.EndClocks.MemMHz)
				}
			}
		}
		if len(out.devSM) == 0 && len(out.flatSM) == 0 && env.Status.SystemInfo != nil {
			if env.Status.SystemInfo.StartSMClockMHz > 0 {
				out.flatSM = append(out.flatSM, float64(env.Status.SystemInfo.StartSMClockMHz))
			}
			if env.Status.SystemInfo.EndSMClockMHz > 0 {
				out.flatSM = append(out.flatSM, float64(env.Status.SystemInfo.EndSMClockMHz))
			}
		}
		return out
	}

	rSM := make(map[string]float64)
	rMem := make(map[string]float64)
	var allSM, allMem []float64

	for i, r := range ranks {
		if r.Capture == nil || len(r.Capture.Files) == 0 {
			continue
		}
		raw, ok := r.Capture.Files["capture-status.json"]
		if !ok || len(raw) == 0 {
			continue
		}
		parsed := parseStatus(raw)
		rankName := r.Name
		if i < len(summaries) && summaries[i].Name != "" {
			rankName = summaries[i].Name
		}

		var smVals, memVals []float64
		if i < len(hasDev) && hasDev[i] {
			smVals = parsed.devSM[primaryDev[i]]
			memVals = parsed.devMem[primaryDev[i]]
		}
		if len(smVals) == 0 && len(parsed.devSM) == 1 {
			for _, vs := range parsed.devSM {
				smVals = vs
			}
		}
		if len(memVals) == 0 && len(parsed.devMem) == 1 {
			for _, vs := range parsed.devMem {
				memVals = vs
			}
		}
		if len(smVals) == 0 {
			smVals = parsed.flatSM
		}
		if len(memVals) == 0 {
			memVals = parsed.flatMem
		}

		if len(smVals) > 0 {
			m := medianFloat64(smVals)
			if rankName != "" {
				rSM[rankName] = m
			}
			allSM = append(allSM, m)
		}
		if len(memVals) > 0 {
			m := medianFloat64(memVals)
			if rankName != "" {
				rMem[rankName] = m
			}
			allMem = append(allMem, m)
		}
	}

	if len(allSM) > 0 {
		traySM = medianFloat64(allSM)
	}
	if len(allMem) > 0 {
		trayMem = medianFloat64(allMem)
	}
	if len(rSM) > 0 {
		rankSM = rSM
	}
	if len(rMem) > 0 {
		rankMem = rMem
	}
	return traySM, trayMem, rankSM, rankMem
}

// FleetHardwareBaseline holds the fleet-median reference values computed across
// comparable (non-split-batch) trays.
type FleetHardwareBaseline struct {
	WindowMS          float64            `json:"window_ms,omitempty"`
	MeanRankComputeMS float64            `json:"mean_rank_compute_ms,omitempty"`
	ComputeByClass    map[string]float64 `json:"compute_by_class,omitempty"`
	SMClockMHz        float64            `json:"sm_clock_mhz,omitempty"`
	MemClockMHz       float64            `json:"mem_clock_mhz,omitempty"`
	IKETTransferMS    float64            `json:"iket_transfer_ms,omitempty"`
	IKETSpinMS        float64            `json:"iket_spin_ms,omitempty"`
}

// RankHardwareDiagnosis is the hardware vs workload classification for one rank
// inside a tray.
type RankHardwareDiagnosis struct {
	Tray             string                `json:"tray"`
	Rank             string                `json:"rank"`
	Diagnosis        HardwareDiagnosisKind `json:"diagnosis"`
	SMClockMHz       float64               `json:"sm_clock_mhz,omitempty"`
	SMClockDeltaPct  float64               `json:"sm_clock_delta_pct,omitempty"`
	MemClockMHz      float64               `json:"mem_clock_mhz,omitempty"`
	MemClockDeltaPct float64               `json:"mem_clock_delta_pct,omitempty"`
	ClassDeltaPct    map[string]float64    `json:"class_delta_pct,omitempty"`
	IKETTransferMS   float64               `json:"iket_transfer_ms,omitempty"`
	IKETTransferPct  float64               `json:"iket_transfer_delta_pct,omitempty"`
	IKETSpinMS       float64               `json:"iket_spin_ms,omitempty"`
	Detail           string                `json:"detail"`
}

// TrayHardwareDiagnosis is the hardware vs workload classification for one tray
// and any diagnosed ranks within it.
type TrayHardwareDiagnosis struct {
	Tray             string                  `json:"tray"`
	Diagnosis        HardwareDiagnosisKind   `json:"diagnosis"`
	Straggler        string                  `json:"straggler,omitempty"`
	SMClockMHz       float64                 `json:"sm_clock_mhz,omitempty"`
	SMClockDeltaPct  float64                 `json:"sm_clock_delta_pct,omitempty"`
	MemClockMHz      float64                 `json:"mem_clock_mhz,omitempty"`
	MemClockDeltaPct float64                 `json:"mem_clock_delta_pct,omitempty"`
	ClassDeltaPct    map[string]float64      `json:"class_delta_pct,omitempty"`
	IKETTransferMS   float64                 `json:"iket_transfer_ms,omitempty"`
	IKETTransferPct  float64                 `json:"iket_transfer_delta_pct,omitempty"`
	IKETSpinMS       float64                 `json:"iket_spin_ms,omitempty"`
	WindowDeltaPct   float64                 `json:"window_delta_pct,omitempty"`
	Ranks            []RankHardwareDiagnosis `json:"ranks,omitempty"`
	Detail           string                  `json:"detail"`
}

// FleetHardwareDiagnosis summarizes hardware vs workload slowdown diagnoses
// across a fleet of tray captures.
type FleetHardwareDiagnosis struct {
	Trays             int                     `json:"trays"`
	BaselineTrays     int                     `json:"baseline_trays"`
	ExcludedTrays     []string                `json:"excluded_trays,omitempty"`
	Baseline          FleetHardwareBaseline   `json:"baseline"`
	Findings          []TrayHardwareDiagnosis `json:"findings"`
	CountsByDiagnosis map[string]int          `json:"counts_by_diagnosis,omitempty"`
}

// DiagnoseFleetHardware compares each tray (and rank within each tray) against
// the fleet median across comparable trays, separating workload/split-batch
// mismatches from GPU clock caps, NVLink lane suspects, and host/other slowdowns.
func DiagnoseFleetHardware(samples []FleetSample) FleetHardwareDiagnosis {
	out := FleetHardwareDiagnosis{
		Trays:             len(samples),
		Findings:          make([]TrayHardwareDiagnosis, 0, len(samples)),
		CountsByDiagnosis: make(map[string]int),
	}
	if len(samples) == 0 {
		return out
	}

	// 1. Identify workload/split-batch incomparable trays BEFORE computing the
	// hardware baseline so a split-batch capture never pollutes fleet medians.
	splitBatchReasons := findSplitBatchOutliers(samples)
	var baselineSamples []FleetSample
	for i, s := range samples {
		if _, excluded := splitBatchReasons[i]; excluded {
			out.ExcludedTrays = append(out.ExcludedTrays, s.Name)
			continue
		}
		baselineSamples = append(baselineSamples, s)
	}
	if len(baselineSamples) == 0 {
		baselineSamples = samples
	}
	out.BaselineTrays = len(baselineSamples)

	// 2. Compute robust fleet medians and MAD-based noise floors over comparable trays.
	base := computeHardwareBaseline(baselineSamples)
	out.Baseline = base.summary

	// 3. Classify each tray and its ranks.
	for i, s := range samples {
		if reason, excluded := splitBatchReasons[i]; excluded {
			finding := TrayHardwareDiagnosis{
				Tray:           s.Name,
				Diagnosis:      HardwareDiagnosisWorkloadSplitBatch,
				Straggler:      s.Straggler,
				SMClockMHz:     s.SMClockMHz,
				MemClockMHz:    s.MemClockMHz,
				IKETTransferMS: s.IKETTransferMS,
				IKETSpinMS:     s.IKETSpinMS,
				Detail:         reason,
			}
			if base.summary.WindowMS > 0 && s.WindowNanos > 0 {
				finding.WindowDeltaPct = pctDelta(float64(s.WindowNanos)/1e6, base.summary.WindowMS)
			}
			out.Findings = append(out.Findings, finding)
			out.CountsByDiagnosis[string(finding.Diagnosis)]++
			continue
		}

		finding := diagnoseTray(s, base)
		out.Findings = append(out.Findings, finding)
		out.CountsByDiagnosis[string(finding.Diagnosis)]++
	}

	return out
}

type robustMetricRef struct {
	median     float64
	noisePct   float64
	sampleSize int
}

func computeRobustRef(vals []float64) robustMetricRef {
	if len(vals) == 0 {
		return robustMetricRef{}
	}
	med := medianFloat64(vals)
	ref := robustMetricRef{median: med, sampleSize: len(vals)}
	if med > 0 && len(vals) >= 3 {
		absDevs := make([]float64, len(vals))
		for i, v := range vals {
			absDevs[i] = math.Abs(v - med)
		}
		mad := medianFloat64(absDevs)
		// 1.4826 * MAD is the consistent normal-scale estimator; 2x gives a
		// tight robust noise floor that is unaffected by a single outlier tray.
		ref.noisePct = (1.4826 * mad / med) * 100
	}
	return ref
}

func (r robustMetricRef) slowdownThresholdPct(minPct float64) float64 {
	return max(minPct, 2.0*r.noisePct)
}

type hardwareBaselineStats struct {
	summary FleetHardwareBaseline

	windowRef       robustMetricRef
	meanComputeRef  robustMetricRef
	maxComputeRef   robustMetricRef
	collWaitRef     robustMetricRef
	classRef        map[string]robustMetricRef
	rankClassRef    map[string]robustMetricRef
	smClockRef      robustMetricRef
	memClockRef     robustMetricRef
	rankSMClockRef  robustMetricRef
	rankMemClockRef robustMetricRef
	iketXferRef     robustMetricRef
	iketSpinRef     robustMetricRef
	rankIKETXferRef robustMetricRef
	rankIKETSpinRef robustMetricRef
}

func computeHardwareBaseline(samples []FleetSample) hardwareBaselineStats {
	st := hardwareBaselineStats{
		classRef:     make(map[string]robustMetricRef),
		rankClassRef: make(map[string]robustMetricRef),
	}
	var (
		winVals, meanCompVals, maxCompVals, waitVals []float64
		smVals, memVals, rankSMVals, rankMemVals     []float64
		iketXferVals, iketSpinVals                   []float64
		rankIKETXferVals, rankIKETSpinVals           []float64
		classVals                                    = make(map[string][]float64)
		rankClassVals                                = make(map[string][]float64)
	)
	for _, s := range samples {
		if s.WindowNanos > 0 {
			winVals = append(winVals, float64(s.WindowNanos)/1e6)
		}
		if s.MeanRankComputeNanos > 0 {
			meanCompVals = append(meanCompVals, float64(s.MeanRankComputeNanos)/1e6)
		}
		if s.MaxRankComputeNanos > 0 {
			maxCompVals = append(maxCompVals, float64(s.MaxRankComputeNanos)/1e6)
		}
		if s.MeanCollectiveWaitNanos > 0 {
			waitVals = append(waitVals, float64(s.MeanCollectiveWaitNanos)/1e6)
		}
		for cls, v := range s.ComputeByClass {
			if v > 0 {
				classVals[cls] = append(classVals[cls], v)
			}
		}
		for _, rMap := range s.RankComputeByClass {
			for cls, v := range rMap {
				if v > 0 {
					rankClassVals[cls] = append(rankClassVals[cls], v)
				}
			}
		}
		if s.SMClockMHz > 0 {
			smVals = append(smVals, s.SMClockMHz)
		}
		if s.MemClockMHz > 0 {
			memVals = append(memVals, s.MemClockMHz)
		}
		for _, v := range s.RankSMClockMHz {
			if v > 0 {
				rankSMVals = append(rankSMVals, v)
			}
		}
		for _, v := range s.RankMemClockMHz {
			if v > 0 {
				rankMemVals = append(rankMemVals, v)
			}
		}
		if s.HasIKET || s.IKETTransferMS > 0 || s.IKETSpinMS > 0 {
			if s.IKETTransferMS > 0 {
				iketXferVals = append(iketXferVals, s.IKETTransferMS)
			}
			if s.IKETSpinMS > 0 {
				iketSpinVals = append(iketSpinVals, s.IKETSpinMS)
			}
		}
		for _, v := range s.RankIKETTransferMS {
			if v > 0 {
				rankIKETXferVals = append(rankIKETXferVals, v)
			}
		}
		for _, v := range s.RankIKETSpinMS {
			if v > 0 {
				rankIKETSpinVals = append(rankIKETSpinVals, v)
			}
		}
	}

	st.windowRef = computeRobustRef(winVals)
	st.meanComputeRef = computeRobustRef(meanCompVals)
	st.maxComputeRef = computeRobustRef(maxCompVals)
	st.collWaitRef = computeRobustRef(waitVals)
	st.smClockRef = computeRobustRef(smVals)
	st.memClockRef = computeRobustRef(memVals)
	st.rankSMClockRef = computeRobustRef(rankSMVals)
	if st.rankSMClockRef.sampleSize == 0 {
		st.rankSMClockRef = st.smClockRef
	}
	st.rankMemClockRef = computeRobustRef(rankMemVals)
	if st.rankMemClockRef.sampleSize == 0 {
		st.rankMemClockRef = st.memClockRef
	}
	st.iketXferRef = computeRobustRef(iketXferVals)
	st.iketSpinRef = computeRobustRef(iketSpinVals)
	st.rankIKETXferRef = computeRobustRef(rankIKETXferVals)
	if st.rankIKETXferRef.sampleSize == 0 {
		st.rankIKETXferRef = st.iketXferRef
	}
	st.rankIKETSpinRef = computeRobustRef(rankIKETSpinVals)
	if st.rankIKETSpinRef.sampleSize == 0 {
		st.rankIKETSpinRef = st.iketSpinRef
	}

	st.summary = FleetHardwareBaseline{
		WindowMS:          st.windowRef.median,
		MeanRankComputeMS: st.meanComputeRef.median,
		SMClockMHz:        st.smClockRef.median,
		MemClockMHz:       st.memClockRef.median,
		IKETTransferMS:    st.iketXferRef.median,
		IKETSpinMS:        st.iketSpinRef.median,
	}
	if len(classVals) > 0 {
		st.summary.ComputeByClass = make(map[string]float64, len(classVals))
		for cls, vs := range classVals {
			ref := computeRobustRef(vs)
			st.classRef[cls] = ref
			st.summary.ComputeByClass[cls] = ref.median
		}
	}
	for cls, vs := range rankClassVals {
		st.rankClassRef[cls] = computeRobustRef(vs)
	}
	for cls, ref := range st.classRef {
		if _, ok := st.rankClassRef[cls]; !ok {
			st.rankClassRef[cls] = ref
		}
	}
	return st
}

// findSplitBatchOutliers flags sample indices whose collective or step counts
// deviate from the fleet median by more than DefaultCountDriftPct.
func findSplitBatchOutliers(samples []FleetSample) map[int]string {
	if len(samples) < 2 {
		return nil
	}
	reasons := make(map[int][]string)

	// 1. Decode steps (when recorded on any sample).
	hasSteps := false
	for _, s := range samples {
		if s.Steps > 0 {
			hasSteps = true
			break
		}
	}
	if hasSteps {
		medSteps := medianInt(samples, func(s FleetSample) int { return s.Steps })
		for i, s := range samples {
			if diff := relCountDiffPct(s.Steps, medSteps); diff > DefaultCountDriftPct {
				reasons[i] = append(reasons[i], fmt.Sprintf("steps %d vs fleet median %d (%+.1f%%)",
					s.Steps, medSteps, signedPctDelta(float64(s.Steps), float64(medSteps))))
			}
		}
	}

	// 2. Total collectives.
	medColl := medianInt(samples, func(s FleetSample) int { return s.Collectives })
	if medColl > 0 {
		for i, s := range samples {
			if diff := relCountDiffPct(s.Collectives, medColl); diff > DefaultCountDriftPct {
				reasons[i] = append(reasons[i], fmt.Sprintf("collectives %d vs fleet median %d (%+.1f%%)",
					s.Collectives, medColl, signedPctDelta(float64(s.Collectives), float64(medColl))))
			}
		}
	}

	// 3. Per-kernel collective counts.
	for _, k := range collectKernelNames(samples) {
		medK := medianInt(samples, func(s FleetSample) int { return s.CollectiveByKernel[k] })
		for i, s := range samples {
			got := s.CollectiveByKernel[k]
			if diff := relCountDiffPct(got, medK); diff > DefaultCountDriftPct {
				reasons[i] = append(reasons[i], fmt.Sprintf("%s %d vs median %d", k, got, medK))
			}
		}
	}

	if len(reasons) == 0 {
		return nil
	}
	out := make(map[int]string, len(reasons))
	for i, parts := range reasons {
		out[i] = strings.Join(parts, "; ") + " (excluded from hardware baseline)"
	}
	return out
}

func diagnoseTray(s FleetSample, base hardwareBaselineStats) TrayHardwareDiagnosis {
	out := TrayHardwareDiagnosis{
		Tray:           s.Name,
		Diagnosis:      HardwareDiagnosisHealthy,
		Straggler:      s.Straggler,
		SMClockMHz:     s.SMClockMHz,
		MemClockMHz:    s.MemClockMHz,
		IKETTransferMS: s.IKETTransferMS,
		IKETSpinMS:     s.IKETSpinMS,
	}

	if base.smClockRef.median > 0 && s.SMClockMHz > 0 {
		out.SMClockDeltaPct = pctDelta(s.SMClockMHz, base.smClockRef.median)
	}
	if base.memClockRef.median > 0 && s.MemClockMHz > 0 {
		out.MemClockDeltaPct = pctDelta(s.MemClockMHz, base.memClockRef.median)
	}
	if base.iketXferRef.median > 0 && s.IKETTransferMS > 0 {
		out.IKETTransferPct = pctDelta(s.IKETTransferMS, base.iketXferRef.median)
	}
	if base.windowRef.median > 0 && s.WindowNanos > 0 {
		out.WindowDeltaPct = pctDelta(float64(s.WindowNanos)/1e6, base.windowRef.median)
	}
	if len(s.ComputeByClass) > 0 {
		out.ClassDeltaPct = make(map[string]float64, len(s.ComputeByClass))
		for cls, v := range s.ComputeByClass {
			if ref, ok := base.classRef[cls]; ok && ref.median > 0 {
				out.ClassDeltaPct[cls] = pctDelta(v, ref.median)
			}
		}
	}

	// Diagnose per-rank signals when per-rank data is present.
	rankNames := collectSampleRankNames(s)
	for _, rk := range rankNames {
		out.Ranks = append(out.Ranks, diagnoseRank(s, rk, base))
	}

	// Classify at the tray level first.
	trayDiag, trayDetail := classifyEntity(entityMetrics{
		classVals:    s.ComputeByClass,
		classRefs:    base.classRef,
		smClockMHz:   s.SMClockMHz,
		smClockRef:   base.smClockRef,
		memClockMHz:  s.MemClockMHz,
		memClockRef:  base.memClockRef,
		hasIKET:      s.HasIKET || s.IKETTransferMS > 0 || s.IKETSpinMS > 0,
		iketXferMS:   s.IKETTransferMS,
		iketXferRef:  base.iketXferRef,
		iketSpinMS:   s.IKETSpinMS,
		iketSpinRef:  base.iketSpinRef,
		windowMS:     float64(s.WindowNanos) / 1e6,
		windowRef:    base.windowRef,
		computeMS:    float64(s.MeanRankComputeNanos) / 1e6,
		computeRef:   base.meanComputeRef,
		maxComputeMS: float64(s.MaxRankComputeNanos) / 1e6,
		maxCompRef:   base.maxComputeRef,
		collWaitMS:   float64(s.MeanCollectiveWaitNanos) / 1e6,
		collWaitRef:  base.collWaitRef,
	})

	// Roll up any concrete per-rank hardware diagnosis (for example a single
	// clock-capped or NVLink-degraded rank on an otherwise healthy tray).
	bestRankDiag := HardwareDiagnosisHealthy
	var rankNotes []string
	for _, rd := range out.Ranks {
		if rd.Diagnosis == HardwareDiagnosisHealthy {
			continue
		}
		if diagnosisPriority(rd.Diagnosis) > diagnosisPriority(bestRankDiag) {
			bestRankDiag = rd.Diagnosis
		}
		rankNotes = append(rankNotes, fmt.Sprintf("%s: %s (%s)", rd.Rank, rd.Diagnosis, rd.Detail))
	}

	if diagnosisPriority(bestRankDiag) > diagnosisPriority(trayDiag) {
		out.Diagnosis = bestRankDiag
		out.Detail = strings.Join(rankNotes, "; ")
	} else {
		out.Diagnosis = trayDiag
		out.Detail = trayDetail
		if len(rankNotes) > 0 && trayDiag != HardwareDiagnosisHealthy {
			out.Detail += "; ranks: " + strings.Join(rankNotes, "; ")
		}
	}
	return out
}

func diagnoseRank(s FleetSample, rank string, base hardwareBaselineStats) RankHardwareDiagnosis {
	classVals := s.RankComputeByClass[rank]
	sm := s.RankSMClockMHz[rank]
	if sm == 0 {
		sm = s.SMClockMHz
	}
	mem := s.RankMemClockMHz[rank]
	if mem == 0 {
		mem = s.MemClockMHz
	}
	xfer, hasXfer := s.RankIKETTransferMS[rank]
	spin, hasSpin := s.RankIKETSpinMS[rank]
	hasIKET := hasXfer || hasSpin

	rd := RankHardwareDiagnosis{
		Tray:           s.Name,
		Rank:           rank,
		Diagnosis:      HardwareDiagnosisHealthy,
		SMClockMHz:     sm,
		MemClockMHz:    mem,
		IKETTransferMS: xfer,
		IKETSpinMS:     spin,
	}
	if base.rankSMClockRef.median > 0 && sm > 0 {
		rd.SMClockDeltaPct = pctDelta(sm, base.rankSMClockRef.median)
	}
	if base.rankMemClockRef.median > 0 && mem > 0 {
		rd.MemClockDeltaPct = pctDelta(mem, base.rankMemClockRef.median)
	}
	if base.rankIKETXferRef.median > 0 && xfer > 0 {
		rd.IKETTransferPct = pctDelta(xfer, base.rankIKETXferRef.median)
	}
	if len(classVals) > 0 {
		rd.ClassDeltaPct = make(map[string]float64, len(classVals))
		for cls, v := range classVals {
			if ref, ok := base.rankClassRef[cls]; ok && ref.median > 0 {
				rd.ClassDeltaPct[cls] = pctDelta(v, ref.median)
			}
		}
	}

	diag, detail := classifyEntity(entityMetrics{
		classVals:   classVals,
		classRefs:   base.rankClassRef,
		smClockMHz:  sm,
		smClockRef:  base.rankSMClockRef,
		memClockMHz: mem,
		memClockRef: base.rankMemClockRef,
		hasIKET:     hasIKET,
		iketXferMS:  xfer,
		iketXferRef: base.rankIKETXferRef,
		iketSpinMS:  spin,
		iketSpinRef: base.rankIKETSpinRef,
		isStraggler: s.Straggler != "" && s.Straggler == rank &&
			base.windowRef.median > 0 && float64(s.WindowNanos)/1e6 > base.windowRef.median*(1+base.windowRef.slowdownThresholdPct(DefaultHardwareSlowdownPct)/100),
	})
	rd.Diagnosis = diag
	rd.Detail = detail
	return rd
}

type entityMetrics struct {
	classVals    map[string]float64
	classRefs    map[string]robustMetricRef
	smClockMHz   float64
	smClockRef   robustMetricRef
	memClockMHz  float64
	memClockRef  robustMetricRef
	hasIKET      bool
	iketXferMS   float64
	iketXferRef  robustMetricRef
	iketSpinMS   float64
	iketSpinRef  robustMetricRef
	windowMS     float64
	windowRef    robustMetricRef
	computeMS    float64
	computeRef   robustMetricRef
	maxComputeMS float64
	maxCompRef   robustMetricRef
	collWaitMS   float64
	collWaitRef  robustMetricRef
	isStraggler  bool
}

func classifyEntity(m entityMetrics) (HardwareDiagnosisKind, string) {
	// Check compute-bound classes (gemm, attention; fall back to moe if neither present).
	var slowComputeParts []string
	checkClasses := computeBoundClasses
	hasPrimaryCompute := false
	for _, cls := range computeBoundClasses {
		if m.classVals[cls] > 0 && m.classRefs[cls].median > 0 {
			hasPrimaryCompute = true
			break
		}
	}
	if !hasPrimaryCompute && m.classVals["moe"] > 0 && m.classRefs["moe"].median > 0 {
		checkClasses = []string{"moe"}
	}
	for _, cls := range checkClasses {
		v := m.classVals[cls]
		ref := m.classRefs[cls]
		if v <= 0 || ref.median <= 0 {
			continue
		}
		delta := pctDelta(v, ref.median)
		if delta >= ref.slowdownThresholdPct(DefaultHardwareSlowdownPct) {
			slowComputeParts = append(slowComputeParts, fmt.Sprintf("%s %+.1f%% (%.2f vs %.2f ms)", cls, delta, v, ref.median))
		}
	}

	// Check SM and memory clock drop against fleet median.
	var clockDropParts []string
	if m.smClockMHz > 0 && m.smClockRef.median > 0 {
		drop := (m.smClockRef.median - m.smClockMHz) / m.smClockRef.median * 100
		if drop >= DefaultClockDropPct {
			clockDropParts = append(clockDropParts, fmt.Sprintf("SM clock %.0f vs %.0f MHz (-%.1f%%)", m.smClockMHz, m.smClockRef.median, drop))
		}
	}
	if m.memClockMHz > 0 && m.memClockRef.median > 0 {
		drop := (m.memClockRef.median - m.memClockMHz) / m.memClockRef.median * 100
		if drop >= DefaultClockDropPct {
			clockDropParts = append(clockDropParts, fmt.Sprintf("mem clock %.0f vs %.0f MHz (-%.1f%%)", m.memClockMHz, m.memClockRef.median, drop))
		}
	}

	// 1. clock-cap: compute-bound class slower AND SM/mem clock below fleet median.
	if len(slowComputeParts) > 0 && len(clockDropParts) > 0 {
		return HardwareDiagnosisClockCap, strings.Join(slowComputeParts, ", ") + "; " + strings.Join(clockDropParts, ", ")
	}

	// 2. nvlink-lane-suspect: IKET active transfer elevated (distinct from IKET spin wait)
	// OR collective class slower when not explained purely by IKET spin wait.
	iketXferElevated := false
	iketXferDesc := ""
	if m.hasIKET && m.iketXferMS > 0 && m.iketXferRef.median > 0 {
		delta := pctDelta(m.iketXferMS, m.iketXferRef.median)
		if delta >= m.iketXferRef.slowdownThresholdPct(DefaultIKETTransferElevPct) {
			iketXferElevated = true
			iketXferDesc = fmt.Sprintf("IKET transfer %+.1f%% (%.2f vs %.2f ms)", delta, m.iketXferMS, m.iketXferRef.median)
		}
	}
	iketSpinElevated := false
	iketSpinDesc := ""
	if m.hasIKET && m.iketSpinMS > 0 && m.iketSpinRef.median > 0 {
		delta := pctDelta(m.iketSpinMS, m.iketSpinRef.median)
		if delta >= m.iketSpinRef.slowdownThresholdPct(DefaultIKETTransferElevPct) {
			iketSpinElevated = true
			iketSpinDesc = fmt.Sprintf("IKET spin %+.1f%% (%.2f vs %.2f ms)", delta, m.iketSpinMS, m.iketSpinRef.median)
		}
	}
	collSlow := false
	collDesc := ""
	if v := m.classVals["collective"]; v > 0 {
		if ref := m.classRefs["collective"]; ref.median > 0 {
			delta := pctDelta(v, ref.median)
			if delta >= ref.slowdownThresholdPct(DefaultHardwareSlowdownPct) {
				collSlow = true
				collDesc = fmt.Sprintf("collective %+.1f%% (%.2f vs %.2f ms)", delta, v, ref.median)
			}
		}
	}

	if iketXferElevated {
		detail := iketXferDesc
		if collSlow {
			detail += "; " + collDesc
		}
		return HardwareDiagnosisNVLinkLaneSuspect, detail
	}
	// If collective kernel time is elevated and IKET is absent (or IKET does not
	// attribute the collective slowdown purely to peer spin wait), flag NVLink.
	if collSlow && (!m.hasIKET || !iketSpinElevated) {
		return HardwareDiagnosisNVLinkLaneSuspect, collDesc
	}

	// 3. host-or-other-slowdown: compute classes match fleet median (no clock cap,
	// no NVLink transfer degradation), yet tray/rank is slow.
	var otherSlowParts []string
	for _, cls := range []string{"elementwise", "other", "moe"} {
		if cls == "moe" && !hasPrimaryCompute {
			continue
		}
		v := m.classVals[cls]
		ref := m.classRefs[cls]
		if v > 0 && ref.median > 0 {
			delta := pctDelta(v, ref.median)
			if delta >= ref.slowdownThresholdPct(DefaultHardwareSlowdownPct) {
				otherSlowParts = append(otherSlowParts, fmt.Sprintf("%s %+.1f%% (%.2f vs %.2f ms)", cls, delta, v, ref.median))
			}
		}
	}
	if m.windowMS > 0 && m.windowRef.median > 0 {
		if delta := pctDelta(m.windowMS, m.windowRef.median); delta >= m.windowRef.slowdownThresholdPct(DefaultHardwareSlowdownPct) {
			otherSlowParts = append(otherSlowParts, fmt.Sprintf("window %+.1f%% (%.2f vs %.2f ms)", delta, m.windowMS, m.windowRef.median))
		}
	}
	if m.computeMS > 0 && m.computeRef.median > 0 {
		if delta := pctDelta(m.computeMS, m.computeRef.median); delta >= m.computeRef.slowdownThresholdPct(DefaultHardwareSlowdownPct) {
			otherSlowParts = append(otherSlowParts, fmt.Sprintf("mean compute %+.1f%% (%.2f vs %.2f ms)", delta, m.computeMS, m.computeRef.median))
		}
	}
	if m.maxComputeMS > 0 && m.maxCompRef.median > 0 {
		if delta := pctDelta(m.maxComputeMS, m.maxCompRef.median); delta >= m.maxCompRef.slowdownThresholdPct(DefaultHardwareSlowdownPct) {
			otherSlowParts = append(otherSlowParts, fmt.Sprintf("max compute %+.1f%% (%.2f vs %.2f ms)", delta, m.maxComputeMS, m.maxCompRef.median))
		}
	}
	if m.collWaitMS > 0 && m.collWaitRef.median > 0 {
		if delta := pctDelta(m.collWaitMS, m.collWaitRef.median); delta >= m.collWaitRef.slowdownThresholdPct(DefaultHardwareSlowdownPct) {
			otherSlowParts = append(otherSlowParts, fmt.Sprintf("coll wait %+.1f%% (%.2f vs %.2f ms)", delta, m.collWaitMS, m.collWaitRef.median))
		}
	}
	if iketSpinElevated {
		otherSlowParts = append(otherSlowParts, iketSpinDesc+" (transfer normal; waiting on peer/host)")
	}
	if len(slowComputeParts) > 0 {
		// Compute-bound class was slower without a measured clock drop.
		otherSlowParts = append(slowComputeParts, otherSlowParts...)
	}
	if m.isStraggler && len(otherSlowParts) == 0 {
		otherSlowParts = append(otherSlowParts, "dominant straggler rank with normal compute/clocks")
	}
	if len(otherSlowParts) > 0 {
		return HardwareDiagnosisHostOrOther, strings.Join(otherSlowParts, "; ")
	}

	return HardwareDiagnosisHealthy, "within fleet noise floor"
}

func diagnosisPriority(k HardwareDiagnosisKind) int {
	switch k {
	case HardwareDiagnosisWorkloadSplitBatch:
		return 4
	case HardwareDiagnosisClockCap:
		return 3
	case HardwareDiagnosisNVLinkLaneSuspect:
		return 2
	case HardwareDiagnosisHostOrOther:
		return 1
	default:
		return 0
	}
}

func collectSampleRankNames(s FleetSample) []string {
	seen := make(map[string]bool)
	for rk := range s.RankComputeByClass {
		seen[rk] = true
	}
	for rk := range s.RankSMClockMHz {
		seen[rk] = true
	}
	for rk := range s.RankMemClockMHz {
		seen[rk] = true
	}
	for rk := range s.RankIKETTransferMS {
		seen[rk] = true
	}
	for rk := range s.RankIKETSpinMS {
		seen[rk] = true
	}
	if len(seen) == 0 {
		return nil
	}
	out := make([]string, 0, len(seen))
	for rk := range seen {
		out = append(out, rk)
	}
	sort.Strings(out)
	return out
}

func medianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := append([]float64(nil), vals...)
	sort.Float64s(cp)
	return quantileFloat64(cp, 0.50)
}

func pctDelta(val, base float64) float64 {
	if base == 0 {
		return 0
	}
	return (val - base) / math.Abs(base) * 100
}

func signedPctDelta(val, base float64) float64 {
	if base == 0 {
		return 0
	}
	return (val - base) / base * 100
}

// Table renders the hardware diagnosis report as an aligned plain-text table.
func (d FleetHardwareDiagnosis) Table() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Fleet hardware diagnosis (%d tray(s); %d in baseline", d.Trays, d.BaselineTrays)
	if len(d.ExcludedTrays) > 0 {
		fmt.Fprintf(&sb, ", %d excluded: %s", len(d.ExcludedTrays), strings.Join(d.ExcludedTrays, ", "))
	}
	sb.WriteString(")\n")

	var baseParts []string
	for _, cls := range FleetKernelClasses {
		if v := d.Baseline.ComputeByClass[cls]; v > 0 {
			baseParts = append(baseParts, fmt.Sprintf("%s=%.2fms", cls, v))
		}
	}
	if d.Baseline.SMClockMHz > 0 {
		baseParts = append(baseParts, fmt.Sprintf("sm_clock=%.0fMHz", d.Baseline.SMClockMHz))
	}
	if d.Baseline.MemClockMHz > 0 {
		baseParts = append(baseParts, fmt.Sprintf("mem_clock=%.0fMHz", d.Baseline.MemClockMHz))
	}
	if d.Baseline.IKETTransferMS > 0 {
		baseParts = append(baseParts, fmt.Sprintf("iket_xfer=%.2fms", d.Baseline.IKETTransferMS))
	}
	if len(baseParts) > 0 {
		fmt.Fprintf(&sb, "Baseline medians: %s\n", strings.Join(baseParts, ", "))
	}
	sb.WriteString("\n")

	tw := tabwriter.NewWriter(&sb, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "TRAY\tDIAGNOSIS\tSTRAGGLER\tSM CLOCK\tGEMM Δ\tATTN Δ\tCOLL Δ\tIKET XFER Δ\tDETAIL")
	for _, f := range d.Findings {
		strag := f.Straggler
		if strag == "" {
			strag = "-"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			f.Tray,
			f.Diagnosis,
			strag,
			fmtClockCell(f.SMClockMHz, f.SMClockDeltaPct),
			fmtOptPctCell(f.ClassDeltaPct, "gemm"),
			fmtOptPctCell(f.ClassDeltaPct, "attention"),
			fmtOptPctCell(f.ClassDeltaPct, "collective"),
			fmtOptFloatPctCell(f.IKETTransferMS > 0, f.IKETTransferPct),
			f.Detail,
		)
	}
	tw.Flush()

	var rankOutliers []RankHardwareDiagnosis
	for _, f := range d.Findings {
		for _, r := range f.Ranks {
			if r.Diagnosis != HardwareDiagnosisHealthy {
				rankOutliers = append(rankOutliers, r)
			}
		}
	}
	if len(rankOutliers) > 0 {
		sb.WriteString("\nPer-rank outlier diagnoses:\n")
		rtw := tabwriter.NewWriter(&sb, 0, 0, 2, ' ', 0)
		fmt.Fprintln(rtw, "TRAY\tRANK\tDIAGNOSIS\tSM CLOCK\tGEMM Δ\tATTN Δ\tCOLL Δ\tIKET XFER Δ\tDETAIL")
		for _, r := range rankOutliers {
			fmt.Fprintf(rtw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
				r.Tray,
				r.Rank,
				r.Diagnosis,
				fmtClockCell(r.SMClockMHz, r.SMClockDeltaPct),
				fmtOptPctCell(r.ClassDeltaPct, "gemm"),
				fmtOptPctCell(r.ClassDeltaPct, "attention"),
				fmtOptPctCell(r.ClassDeltaPct, "collective"),
				fmtOptFloatPctCell(r.IKETTransferMS > 0, r.IKETTransferPct),
				r.Detail,
			)
		}
		rtw.Flush()
	}

	return sb.String()
}

func fmtClockCell(mhz, deltaPct float64) string {
	if mhz <= 0 {
		return "-"
	}
	if math.Abs(deltaPct) >= 0.5 {
		return fmt.Sprintf("%.0fMHz (%+.1f%%)", mhz, deltaPct)
	}
	return fmt.Sprintf("%.0fMHz", mhz)
}

func fmtOptPctCell(m map[string]float64, key string) string {
	v, ok := m[key]
	if !ok {
		return "-"
	}
	return fmt.Sprintf("%+.1f%%", v)
}

func fmtOptFloatPctCell(ok bool, v float64) string {
	if !ok {
		return "-"
	}
	return fmt.Sprintf("%+.1f%%", v)
}
