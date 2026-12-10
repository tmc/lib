package limiter

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

// Thresholds of the decision. They follow Nsight Compute's guided analysis,
// which calls a unit's throughput high from 60% of peak and treats a kernel
// whose busiest unit is below that as latency-bound.
const (
	// highThroughput is the fraction of peak from which a unit limits.
	highThroughput = 0.60

	// coLimited is the throughput gap under which two units are reported
	// as sharing the limit; the verdict's confidence drops with it.
	coLimited = 0.15

	// barrierShare is the share of stall samples at barriers and fences
	// from which barriers, not dependencies, limit a latency-bound kernel.
	barrierShare = 0.30

	// lowSMActive is the fraction of elapsed cycles with an SM busy under
	// which the grid leaves SMs idle.
	lowSMActive = 0.60

	// lowOccupancy is the achieved fraction of the SM's warp slots under
	// which too few warps are resident to hide latency.
	lowOccupancy = 0.20

	// maxPct is the largest percent-of-peak reading Diagnose accepts. A
	// counter a little over 100 is rounding; one well over it measured
	// something other than its name says, and is refused.
	maxPct = 110

	// overCeiling is the fraction of the measured memory ceiling above
	// which L2-miss traffic cannot all be memory traffic.
	overCeiling = 1.05
)

// Native metric names Diagnose reads, in order of preference.
var (
	durationMetrics  = []string{"gpu__time_duration.sum", "gpu__time_duration.avg"}
	dramBytesMetrics = []string{"dram__bytes.sum"}
	dramReadWrite    = []string{"dram__bytes_read.sum", "dram__bytes_write.sum"}
	dramPctMetrics   = []string{"dram__throughput.avg.pct_of_peak_sustained_elapsed"}

	// l2MissMetric counts L2 sectors that missed. On a coherent SoC such as
	// GB10 there is no dram__ unit, and 32 bytes per missed sector stands
	// in for memory traffic. It is an upper bound: on GB10 a working set
	// that fits in L2 still misses at more than the measured memory
	// bandwidth, so some misses are served without reaching memory.
	l2MissMetric    = "lts__t_sectors_srcunit_tex_lookup_miss.sum"
	l2MissReadWrite = []string{
		"lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
		"lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum",
	}

	l2PctMetrics = []string{
		"lts__t_sectors.avg.pct_of_peak_sustained_elapsed",
		"lts__throughput.avg.pct_of_peak_sustained_elapsed",
	}
	issueMetrics  = []string{"smsp__issue_active.avg.pct_of_peak_sustained_active"}
	tensorMetrics = []string{
		"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
		"sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
		"sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active",
		"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
	}
	occupancyMetric   = "sm__warps_active.avg.pct_of_peak_sustained_active"
	theoreticalMetric = "sm__maximum_warps_per_active_cycle_pct"
	smActiveMetric    = "sm__cycles_active.avg"
	smElapsedMetric   = "sm__cycles_elapsed.avg"
	loadEffMetric     = "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct"
	threadsPerInst    = "smsp__thread_inst_executed_per_inst_executed.ratio"
)

// Diagnose names the limiter of the launch in. It decides in two stages:
//
//  1. Throughput. Memory bandwidth, L2, issue and the tensor pipe each give
//     a fraction of peak. If the largest is at least 0.60, that unit is the
//     limiter. Memory bandwidth is judged against the measured ceiling for
//     the device and residency when there is one.
//  2. Latency. Otherwise warps are waiting. If at least 0.30 of stall
//     samples, and more than dependency stalls, are at barriers or fences,
//     the limiter is Barrier. Else, if SMs idle (the grid has fewer blocks
//     than SMs, or SMs are active under 0.60 of elapsed cycles) or under
//     0.20 of warp slots are occupied, it is Occupancy. Else it is Latency.
//
// Diagnose returns an error only for an input it cannot read: no kernel
// name, or no metrics. Too little evidence yields Unknown.
func Diagnose(in Input) (*Verdict, error) {
	if strings.TrimSpace(in.Kernel) == "" {
		return nil, errors.New("diagnose: empty kernel name")
	}
	if len(in.Metrics) == 0 {
		return nil, fmt.Errorf("diagnose %s: no metrics", in.Kernel)
	}
	s := readSignals(in)
	v := &Verdict{
		Kernel:      in.Kernel,
		Evidence:    s.evidence,
		Unavailable: s.unavailable,
		Notes:       s.notes,
	}
	decide(v, s)
	v.Actions = actions(v.Limiter, s)
	return v, nil
}

// signals are the quantities the decision reads. A negative fraction is
// unknown.
type signals struct {
	in       Input
	duration float64

	dram, l2, issue, tensor float64
	smActive, occupancy     float64
	loadEff, threadsPerInst float64

	stalls      map[string]uint64 // by group
	stallTotal  uint64            // stall samples, excluding issued ones
	sampleTotal uint64

	evidence    []Evidence
	unavailable []string
	notes       []string
}

func (s *signals) add(e Evidence) { s.evidence = append(s.evidence, e) }

func (s *signals) missing(name string) { s.unavailable = append(s.unavailable, name) }

func readSignals(in Input) *signals {
	s := &signals{in: in, dram: -1, l2: -1, issue: -1, tensor: -1, smActive: -1, occupancy: -1, loadEff: -1, threadsPerInst: -1}
	m := in.Metrics
	if name, v, ok := first(m, durationMetrics); ok {
		s.duration = v
		s.add(Evidence{Name: "duration", Value: v, Unit: "ns", Metrics: []string{name}})
	} else {
		s.missing("duration")
	}
	s.readDRAM()
	if name, v, ok := s.firstPct(l2PctMetrics); ok {
		s.l2 = v / 100
		s.add(Evidence{Name: "l2_throughput", Value: v, Unit: "%", Fraction: s.l2, Basis: BasisCounterPeak, Metrics: []string{name}})
	} else {
		s.missing("l2_throughput")
	}
	if name, v, ok := s.firstPct(issueMetrics); ok {
		s.issue = v / 100
		s.add(Evidence{Name: "issue_active", Value: v, Unit: "%", Fraction: s.issue, Basis: BasisCounterPeak, Metrics: []string{name}})
	} else {
		s.missing("issue_active")
	}
	if name, v, ok := s.firstPct(tensorMetrics); ok {
		s.tensor = v / 100
		s.add(Evidence{Name: "tensor_pipe", Value: v, Unit: "%", Fraction: s.tensor, Basis: BasisCounterPeak, Metrics: []string{name}})
	}
	if _, v, ok := s.firstPct([]string{occupancyMetric}); ok {
		s.occupancy = v / 100
		e := Evidence{Name: "achieved_occupancy", Value: v, Unit: "%", Fraction: s.occupancy, Basis: BasisCounterPeak, Metrics: []string{occupancyMetric}}
		s.add(e)
	} else {
		s.missing("achieved_occupancy")
	}
	if _, v, ok := s.firstPct([]string{theoreticalMetric}); ok {
		s.add(Evidence{Name: "theoretical_occupancy", Value: v, Unit: "%", Fraction: v / 100, Basis: BasisCounterPeak, Metrics: []string{theoreticalMetric}})
	}
	active, okA := m[smActiveMetric]
	elapsed, okE := m[smElapsedMetric]
	if okA && okE && valid(active) && elapsed > 0 {
		s.smActive = min(active/elapsed, 1)
		s.add(Evidence{Name: "sm_active", Value: s.smActive * 100, Unit: "%", Fraction: s.smActive, Basis: BasisCounterPeak, Metrics: []string{smActiveMetric, smElapsedMetric}})
	}
	if _, v, ok := s.firstPct([]string{loadEffMetric}); ok {
		s.loadEff = v / 100
		s.add(Evidence{Name: "global_load_efficiency", Value: v, Unit: "%", Fraction: s.loadEff, Basis: BasisCounterPeak, Metrics: []string{loadEffMetric}})
	}
	if v, ok := m[threadsPerInst]; ok && valid(v) {
		s.threadsPerInst = v
		s.add(Evidence{Name: "threads_per_instruction", Value: v, Unit: "threads", Fraction: v / 32, Basis: BasisCounterPeak, Metrics: []string{threadsPerInst}})
	}
	l := in.Launch
	if ctas := l.CTAs(); ctas > 0 && l.SMs > 0 {
		s.add(Evidence{Name: "ctas_per_sm", Value: float64(ctas) / float64(l.SMs), Unit: "ctas", Basis: BasisLaunch})
	}
	s.readStalls()
	return s
}

// readDRAM reads device memory bandwidth as a fraction of the ceiling.
func (s *signals) readDRAM() {
	m := s.in.Metrics
	var bytes float64
	var from []string
	var fromL2Miss bool
	if name, v, ok := first(m, dramBytesMetrics); ok {
		bytes, from = v, []string{name}
	} else {
		_, read, haveRead := first(m, dramReadWrite[:1])
		_, write, haveWrite := first(m, dramReadWrite[1:])
		switch {
		case haveRead && haveWrite:
			bytes, from = read+write, dramReadWrite
		case !haveRead && !haveWrite:
			if v, ok := m[l2MissMetric]; ok && valid(v) {
				bytes, from, fromL2Miss = 32*v, []string{l2MissMetric}, true
			} else {
				_, readMisses, haveReadMisses := first(m, l2MissReadWrite[:1])
				_, writeMisses, haveWriteMisses := first(m, l2MissReadWrite[1:])
				if haveReadMisses && haveWriteMisses {
					bytes, from, fromL2Miss = 32*(readMisses+writeMisses), l2MissReadWrite, true
				}
			}
		}
	}
	if from == nil || s.duration <= 0 {
		if name, v, ok := s.firstPct(dramPctMetrics); ok {
			s.dram = v / 100
			s.add(Evidence{Name: "dram_bandwidth", Value: v, Unit: "%", Fraction: s.dram, Basis: BasisCounterPeak, Metrics: []string{name}})
			return
		}
		s.missing("dram_bandwidth")
		return
	}
	gbps := bytes / s.duration // bytes per ns is GB/s
	e := Evidence{Name: "dram_bandwidth", Value: gbps, Unit: "GB/s", Metrics: from}
	c, ok := s.ceiling()
	switch {
	case ok:
		e.Ceiling = c.PeakMemoryGBps
		e.Fraction = gbps / c.PeakMemoryGBps
		e.Basis = BasisUnverified
		if c.MemoryProvenance == obsmodel.Measured {
			e.Basis = BasisMeasured
		}
		s.dram = e.Fraction
		if !fromL2Miss {
			break
		}
		if e.Fraction > overCeiling {
			// Not all of it reached memory: report it as L2-miss traffic
			// and leave memory bandwidth unknown.
			e.Name = "l2_miss_bandwidth"
			s.dram = -1
			s.missing("dram_bandwidth")
			s.notes = append(s.notes, fmt.Sprintf("L2 misses moved %.1f GB/s, above the %.1f GB/s memory ceiling: some were served without reaching memory (the working set is likely L2-resident), so memory bandwidth is unknown",
				gbps, c.PeakMemoryGBps))
			break
		}
		s.notes = append(s.notes, "dram_bandwidth counts L2-miss sectors, an upper bound on memory traffic")
	default:
		if name, v, ok := s.firstPct(dramPctMetrics); ok {
			e.Fraction, e.Basis = v/100, BasisCounterPeak
			e.Metrics = append(e.Metrics, name)
			s.dram = e.Fraction
		} else {
			s.notes = append(s.notes, "no memory ceiling for this device: dram_bandwidth has no fraction")
		}
	}
	s.add(e)
}

// ceiling returns the memory ceiling for the input's device and residency.
func (s *signals) ceiling() (obsmodel.Ceiling, bool) {
	in := s.in
	if in.Ceiling != nil {
		return *in.Ceiling, in.Ceiling.PeakMemoryGBps > 0
	}
	r := in.Residency
	if r == "" {
		r = obsmodel.DeviceResident
	}
	c, err := obsmodel.LookupDeviceCeiling(in.Device, r)
	if err != nil {
		if c, err = obsmodel.LookupCeiling(in.Arch, r); err != nil {
			return obsmodel.Ceiling{}, false
		}
	}
	if in.Residency == "" {
		s.notes = append(s.notes, "residency unknown: memory bandwidth judged against the device-resident ceiling")
	}
	return c, c.PeakMemoryGBps > 0
}

// Stall groups.
const (
	groupIssued     = "selected"
	groupBarrier    = "barrier"
	groupMemory     = "memory_dependency"
	groupExec       = "exec_dependency"
	groupPipe       = "pipe_busy"
	groupNotSel     = "not_selected"
	groupFrontEnd   = "front_end"
	groupOther      = "other"
	stallNamePrefix = "stall."
)

// ReasonName returns the short name of a PC sampling stall reason: its
// native name without the "smsp__pcsamp_warps_issue_stalled_" or "stall_"
// prefix, and "selected" for an issued sample. It reports false for a
// companion "_not_issued" count, which repeats part of another reason's.
func ReasonName(native string) (string, bool) {
	short, _, ok := stallGroup(native)
	return short, ok
}

// stallGroup maps a stall reason to its group. It reports false for a
// companion "_not_issued" count, which is a subset of another reason's.
func stallGroup(reason string) (short, group string, ok bool) {
	r := strings.ToLower(strings.TrimSpace(reason))
	for _, p := range []string{"smsp__pcsamp_warps_issue_stalled_", "pcsamp_warps_issue_stalled_", "stall_"} {
		r = strings.TrimPrefix(r, p)
	}
	if strings.HasSuffix(r, "_not_issued") {
		return r, "", false
	}
	switch {
	case r == "not_selected":
		return r, groupNotSel, true
	case r == "selected" || r == "issued" || r == "active":
		return "selected", groupIssued, true
	case strings.Contains(r, "barrier") || strings.Contains(r, "membar") || r == "sync":
		return r, groupBarrier, true
	case strings.Contains(r, "long_scoreboard") || strings.Contains(r, "lg_throttle") ||
		strings.Contains(r, "mio_throttle") || strings.Contains(r, "tex_throttle") ||
		strings.Contains(r, "imc") || strings.Contains(r, "drain"):
		return r, groupMemory, true
	case strings.Contains(r, "short_scoreboard") || r == "wait" || strings.Contains(r, "dispatch"):
		return r, groupExec, true
	case strings.Contains(r, "math") || strings.Contains(r, "pipe_throttle") || strings.Contains(r, "tensor"):
		return r, groupPipe, true
	case strings.Contains(r, "no_instruction") || strings.Contains(r, "branch"):
		return r, groupFrontEnd, true
	}
	return r, groupOther, true
}

func (s *signals) readStalls() {
	if len(s.in.Stalls) == 0 {
		s.missing("stalls")
		return
	}
	s.stalls = make(map[string]uint64)
	byReason := make(map[string]uint64)
	for reason, n := range s.in.Stalls {
		short, g, ok := stallGroup(reason)
		if !ok || n == 0 {
			continue
		}
		s.stalls[g] += n
		byReason[short] += n
		s.sampleTotal += n
		if g != groupIssued {
			s.stallTotal += n
		}
	}
	if s.sampleTotal == 0 {
		s.missing("stalls")
		s.stalls = nil
		return
	}
	reasons := make([]string, 0, len(byReason))
	for r := range byReason {
		reasons = append(reasons, r)
	}
	sort.Slice(reasons, func(i, j int) bool {
		a, b := byReason[reasons[i]], byReason[reasons[j]]
		if a != b {
			return a > b
		}
		return reasons[i] < reasons[j]
	})
	for _, r := range reasons {
		n := byReason[r]
		s.add(Evidence{Name: stallNamePrefix + r, Value: float64(n), Unit: "samples",
			Fraction: float64(n) / float64(s.sampleTotal), Basis: BasisSampled})
	}
}

// share returns group's share of stall samples, or 0 without any.
func (s *signals) share(group string) float64 {
	if s.stallTotal == 0 {
		return 0
	}
	return float64(s.stalls[group]) / float64(s.stallTotal)
}

// starved reports whether SMs sit idle or too few warps are resident, with
// how severe it is in [0, 1].
func (s *signals) starved() (bool, float64) {
	l := s.in.Launch
	var deficit float64
	low := false
	if ctas := l.CTAs(); ctas > 0 && l.SMs > 0 && ctas < l.SMs {
		low = true
		deficit = max(deficit, 1-float64(ctas)/float64(l.SMs))
	}
	if s.smActive >= 0 && s.smActive < lowSMActive {
		low = true
		deficit = max(deficit, 1-s.smActive)
	}
	if s.occupancy >= 0 && s.occupancy < lowOccupancy {
		low = true
		deficit = max(deficit, 1-s.occupancy/lowOccupancy)
	}
	return low, min(deficit, 1)
}

// completeness is the fraction of the decision's inputs that were present.
func (s *signals) completeness() float64 {
	have := 0
	for _, ok := range []bool{
		s.duration > 0, s.dram >= 0, s.l2 >= 0, s.issue >= 0,
		s.occupancy >= 0 || s.smActive >= 0, s.stallTotal > 0,
	} {
		if ok {
			have++
		}
	}
	return float64(have) / 6
}

func decide(v *Verdict, s *signals) {
	throughput := []Score{
		{MemoryBandwidth, s.dram}, {L2, s.l2}, {Issue, s.issue}, {TensorPipe, s.tensor},
	}
	throughput = slices.DeleteFunc(throughput, func(sc Score) bool { return sc.Score < 0 })
	sortScores(throughput)

	low, deficit := s.starved()
	latency := []Score{
		{Barrier, s.share(groupBarrier)},
		{Latency, s.share(groupMemory) + s.share(groupExec)},
		{Occupancy, deficit},
	}
	sortScores(latency)
	v.Scores = append(slices.Clone(throughput), latency...)

	if len(throughput) == 0 && s.stallTotal == 0 {
		v.Limiter = Unknown
		return
	}
	complete := s.completeness()
	var peak float64
	if len(throughput) > 0 {
		peak = throughput[0].Score
	}
	if peak >= highThroughput {
		top := throughput[0]
		v.Limiter = top.Limiter
		strength := 0.6 + 0.4*clamp((top.Score-highThroughput)/0.25)
		margin := 1.0
		if len(throughput) > 1 && top.Score-throughput[1].Score < coLimited {
			margin = 0.75
			v.Notes = append(v.Notes, fmt.Sprintf("co-limited: %s at %.0f%% of peak is within %.0f points of %s",
				throughput[1].Limiter, 100*throughput[1].Score, 100*coLimited, top.Limiter))
		}
		v.Confidence = round(complete * strength * margin)
		return
	}

	// Latency stage: no unit is near its peak.
	strength := 0.5 + 0.5*clamp((highThroughput-peak)/0.4)
	barrier := s.share(groupBarrier)
	dependency := s.share(groupMemory) + s.share(groupExec)
	switch {
	case s.stallTotal > 0 && barrier >= barrierShare && barrier >= dependency:
		v.Limiter = Barrier
		strength *= clamp(barrier / 0.5)
		if barrier-dependency < 0.1 {
			strength *= 0.75
		}
	case low:
		v.Limiter = Occupancy
		strength *= 0.5 + 0.5*deficit
	default:
		v.Limiter = Latency
		if s.stallTotal > 0 {
			strength *= 0.5 + 0.5*clamp(dependency/0.6)
		} else {
			strength *= 0.5
		}
	}
	if s.stallTotal == 0 {
		v.Notes = append(v.Notes, "no PC samples: barrier and dependency stalls are unmeasured")
	}
	v.Confidence = round(complete * strength)
}

func sortScores(s []Score) {
	sort.SliceStable(s, func(i, j int) bool { return s[i].Score > s[j].Score })
	for i := range s {
		s[i].Score = round(s[i].Score)
	}
}

func first(m map[string]float64, names []string) (string, float64, bool) {
	for _, n := range names {
		if v, ok := m[n]; ok && valid(v) {
			return n, v, true
		}
	}
	return "", 0, false
}

// firstPct is first for percent-of-peak metrics: it refuses, with a note,
// a reading above maxPct.
func (s *signals) firstPct(names []string) (string, float64, bool) {
	name, v, ok := first(s.in.Metrics, names)
	if ok && v > maxPct {
		s.notes = append(s.notes, fmt.Sprintf("%s reads %.1f%%, above 100%% of its peak: refused", name, v))
		return "", 0, false
	}
	return name, v, ok
}

func valid(v float64) bool { return v >= 0 && !math.IsNaN(v) && !math.IsInf(v, 0) }

func clamp(x float64) float64 { return max(0, min(1, x)) }

func round(x float64) float64 { return math.Round(x*1000) / 1000 }
