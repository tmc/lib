package advise

import (
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	// microKernelMedianNs is the median kernel duration below which a sequence
	// is short enough for per-launch host cost to be worth testing for.
	microKernelMedianNs = 10000
	// lowDutyCyclePct is the GPU duty cycle below which a sequence's device
	// span is mostly idle.
	lowDutyCyclePct = 75.0
	// hostBehindFraction is the minimum share of sequenced gap transitions
	// with late host entry for a Cost finding. Such a finding requires
	// usable timing across the sequence.
	hostBehindFraction = 0.75
	// warpSize is the hardware warp width, constant across every CUDA
	// architecture cudaprof supports.
	warpSize = 32
)

// sequenceDutyCycle returns the percentage of the sequence's device span spent
// executing its kernels. ok is false when the capture does not carry usable
// timestamps for every kernel in the sequence.
func sequenceDutyCycle(seq []timeline.Event) (pct float64, ok bool) {
	if len(seq) == 0 {
		return 0, false
	}
	var busy, first, last uint64
	for _, ev := range seq {
		if ev.Start == 0 || ev.End < ev.Start {
			return 0, false
		}
		busy += ev.DurationNs
		if first == 0 || ev.Start < first {
			first = ev.Start
		}
		if ev.End > last {
			last = ev.End
		}
	}
	span := last - first
	if span == 0 {
		return 0, false
	}
	return float64(busy) * 100.0 / float64(span), true
}

type sequenceLaunchTiming struct {
	late, queued, crossing, unmatched, untimed int
	hostWait, queuedGap                        time.Duration
}

// measureSequenceLaunches classifies positive inter-kernel gaps on one stream.
// Late API entry bounds the time waiting to enter the host launch call. A call
// that returned by the previous kernel's end puts the gap after API return.
// Neither observation says when the next kernel became runnable.
func measureSequenceLaunches(seq []timeline.Event, apis map[uint32]timeline.APICall) sequenceLaunchTiming {
	var timing sequenceLaunchTiming
	for i := 1; i < len(seq); i++ {
		prevEnd, nextStart := seq[i-1].End, seq[i].Start
		if prevEnd == 0 || nextStart <= prevEnd {
			continue
		}
		call, ok := apis[seq[i].Correlation]
		switch {
		case !ok:
			timing.unmatched++
		case call.Start == 0 || call.End < call.Start || call.Start > nextStart:
			timing.untimed++
		case call.Start > prevEnd:
			timing.late++
			timing.hostWait += time.Duration(call.Start - prevEnd)
		case call.End <= prevEnd:
			timing.queued++
			timing.queuedGap += time.Duration(nextStart - prevEnd)
		default:
			timing.crossing++
		}
	}
	return timing
}

func shortSequenceFinding(seq []timeline.Event, detail string, duty float64, apis map[uint32]timeline.APICall) Item {
	t := measureSequenceLaunches(seq, apis)
	measured := t.late + t.queued + t.crossing
	total := measured + t.unmatched + t.untimed
	item := Item{
		Rule:            "short-sequence",
		Severity:        SeverityContext,
		Category:        CategoryArchitectureDispatch,
		EvidenceLevel:   EvidenceObserved,
		Location:        Location{Kernel: seq[0].Name},
		Finding:         fmt.Sprintf("Low GPU duty cycle across a short-kernel sequence: %s. Its kernels occupy %.1f%% of the sequence device span (< %.0f%%).", detail, duty, lowDutyCyclePct),
		NextMeasurement: "paired wall-clock timing and matching-window cudaprof gaps --diff_base",
	}
	if measured == 0 {
		item.EvidenceLevel = EvidenceUnmeasured
	} else if measured < total {
		item.EvidenceLevel = EvidenceSuspected
	}
	if measured > 0 && measured == total && float64(t.late) >= hostBehindFraction*float64(total) {
		item.Severity = SeverityCost
		item.Finding = "Host launch calls started late. " + item.Finding
	}
	item.Finding += fmt.Sprintf(" Launch API timing on %d of %d positive stream gaps.", measured, total)
	if measured > 0 {
		item.Finding += fmt.Sprintf(" Of the joined calls, %d started after the preceding kernel ended, %d had already returned (%s of gaps after API return), and %d were still in progress when the preceding kernel ended. The wait before API entry on joined gaps was at least %s.",
			t.late, t.queued, t.queuedGap, t.crossing, t.hostWait)
	}
	if measured < total {
		item.Finding += fmt.Sprintf(" %d had no matching call and %d had unusable call timestamps.", t.unmatched, t.untimed)
	}
	switch {
	case len(apis) == 0:
		item.Finding += " No host launch records were found in the timing index."
		item.ActionableRecommendation = "Capture launch API records with kernel correlations and clock alignment before restructuring dispatch."
		item.NextMeasurement = "aligned launch API start and end timestamps with kernel correlations"
	case t.untimed > 0:
		item.ActionableRecommendation = "Recover valid call timestamps on the activity clock for the unresolved gaps."
		item.NextMeasurement = "aligned launch API start and end timestamps for unresolved gaps"
	case t.unmatched > 0:
		item.ActionableRecommendation = "Use the retained launch records to recover missing correlation links before recapturing."
		item.NextMeasurement = "resolve unmatched launch correlations in retained records"
	case item.Severity == SeverityCost:
		item.ActionableRecommendation = "Compare this sequence with a CUDA Graph (cudaGraphLaunch) to measure the effect of earlier submission."
	default:
		item.ActionableRecommendation = "Compare matched eager and graph runs and inspect changes in stream dependencies, synchronization, and gaps after API return."
	}
	return item
}

func auditStreamKernelSequences(cap *obsprofcore.Capture, report *Report) {
	if cap == nil {
		return
	}

	streamEvents, _ := timeline.Events(cap)
	if len(streamEvents) == 0 {
		return
	}
	apis := timeline.APIRecords(cap)
	seenDutyUnmeasured := make(map[uint32]bool)

	streams := make([]uint32, 0, len(streamEvents))
	for s := range streamEvents {
		streams = append(streams, s)
	}
	sort.Slice(streams, func(i, j int) bool { return streams[i] < streams[j] })

	for _, streamID := range streams {
		events := streamEvents[streamID]
		if len(events) == 0 {
			continue
		}

		// Graph nodes share a host launch. Older journals may only
		// identify those nodes by their shared launch correlation.
		correlations := make(map[uint32]int)
		for _, ev := range events {
			if ev.Correlation != 0 && (ev.Subtype == "" || strings.EqualFold(ev.Subtype, "kernel")) {
				correlations[ev.Correlation]++
			}
		}
		directKernel := func(ev timeline.Event) bool {
			return ev.GraphID == 0 && correlations[ev.Correlation] <= 1 &&
				(ev.Subtype == "" || strings.EqualFold(ev.Subtype, "kernel"))
		}

		// Stream-wide direct micro-kernel telemetry (< 10 µs)
		var streamMicroCount int
		var streamMicroTotalNs uint64
		streamMicroKernelCounts := make(map[string]int)
		for _, ev := range events {
			if directKernel(ev) && ev.DurationNs < microKernelMedianNs && ev.DurationNs > 0 {
				streamMicroCount++
				streamMicroTotalNs += ev.DurationNs
				streamMicroKernelCounts[cleanKernelName(ev.Name)]++
			}
		}

		// 1. Heuristic 4: CUDA Graph Launch Sequence Candidates
		var kernelSeq []timeline.Event
		checkGraphCandidate := func() {
			if len(kernelSeq) >= 5 {
				durations := make([]uint64, len(kernelSeq))
				for i, k := range kernelSeq {
					durations[i] = k.DurationNs
				}
				sort.Slice(durations, func(i, j int) bool { return durations[i] < durations[j] })
				median := uint64(timing.Median(durations))

				if median < microKernelMedianNs {
					detail := fmt.Sprintf("sequence of %d consecutive kernels on stream %d has median duration %.2f µs (< %d µs)", len(kernelSeq), streamID, float64(median)/1000.0, microKernelMedianNs/1000)
					if streamMicroCount >= 5 {
						detail += fmt.Sprintf(" (stream totals %d micro-kernels accumulating %.2f ms)", streamMicroCount, float64(streamMicroTotalNs)/1e6)
					}
					if streamMicroCount >= 10 {
						type kCount struct {
							name  string
							count int
						}
						var sortedK []kCount
						for k, c := range streamMicroKernelCounts {
							sortedK = append(sortedK, kCount{name: k, count: c})
						}
						sort.Slice(sortedK, func(i, j int) bool {
							if sortedK[i].count != sortedK[j].count {
								return sortedK[i].count > sortedK[j].count
							}
							return sortedK[i].name < sortedK[j].name
						})
						var topList []string
						for i := 0; i < len(sortedK) && i < 3; i++ {
							topList = append(topList, fmt.Sprintf("%s (%dx)", sortedK[i].name, sortedK[i].count))
						}
						detail += fmt.Sprintf(" [top micro-kernels: %s]", strings.Join(topList, ", "))
					}

					// A short kernel does not imply that the host cannot keep the
					// device fed. Report submission overhead only where the device
					// is measurably idle and the host is measurably behind it.
					duty, dutyOK := sequenceDutyCycle(kernelSeq)
					switch {
					case !dutyOK:
						if !seenDutyUnmeasured[streamID] {
							seenDutyUnmeasured[streamID] = true
							report.Items = append(report.Items, Item{
								Rule:          "unmeasured-sequence",
								Severity:      SeverityContext,
								Category:      CategoryArchitectureDispatch,
								EvidenceLevel: EvidenceUnmeasured,
								Location: Location{
									Kernel: kernelSeq[0].Name,
								},
								Finding:                  fmt.Sprintf("Short-kernel dispatch sequence with unmeasured GPU duty cycle: %s, but the timestamps this reader could reach carry no activity start and end, so neither device idle time nor host submission was measured%s", detail, journalRemedy(cap)),
								ActionableRecommendation: recaptureOrRead(cap),
								NextMeasurement:          "activity start/end timestamps in profile or capture-status.json",
							})
						}
					case duty >= lowDutyCyclePct:
						// The device is busy across the sequence span; per-launch
						// host cost is not costing device time here.
					default:
						report.Items = append(report.Items, shortSequenceFinding(kernelSeq, detail, duty, apis))
					}
				}
			}
			kernelSeq = kernelSeq[:0]
		}

		for _, ev := range events {
			sub := strings.ToLower(ev.Subtype)
			nameLower := strings.ToLower(ev.Name)
			if sub == "memcpy" || strings.Contains(nameLower, "memcpy") ||
				sub == "synchronization" || sub == "sync" || strings.Contains(nameLower, "synchroniz") ||
				ev.GraphID != 0 || sub == "graph_trace" || correlations[ev.Correlation] > 1 {
				checkGraphCandidate()
				continue
			}
			if directKernel(ev) {
				kernelSeq = append(kernelSeq, ev)
			}
		}
		checkGraphCandidate()

		// 1b. Repeated fine-grained host loop dispatch detection
		consecutiveKernelCounts := make(map[string]int)
		var maxConsecutive int
		var maxKernel string
		var curRun int
		var curK string
		for _, ev := range events {
			if directKernel(ev) {
				kClean := cleanKernelName(ev.Name)
				if kClean == curK {
					curRun++
				} else {
					curK = kClean
					curRun = 1
				}
				if curRun > consecutiveKernelCounts[kClean] {
					consecutiveKernelCounts[kClean] = curRun
				}
				if curRun > maxConsecutive {
					maxConsecutive = curRun
					maxKernel = curK
				}
			} else {
				curK = ""
				curRun = 0
			}
		}

		if maxConsecutive >= 50 && maxKernel != "" {
			report.Items = append(report.Items, Item{
				Rule:          "host-loop",
				Severity:      SeverityCost,
				Category:      CategoryArchitectureDispatch,
				EvidenceLevel: EvidenceObserved,
				Location: Location{
					Kernel: maxKernel,
				},
				Finding:                  fmt.Sprintf("Repeated fine-grained host loop dispatch: kernel %q was launched %d consecutive times on stream %d. This indicates an unbatched host-side token or row loop.", maxKernel, maxConsecutive, streamID),
				ActionableRecommendation: "Restructure caller to batch loop iterations into a single multi-row or multi-token cooperative grid launch, or capture the host loop into a CUDA Graph.",
				NextMeasurement:          "A/B wall-clock timing with batched dispatches or CUDA Graph",
			})
		}

		// 2. Heuristic 5: Pointwise Producer-Consumer Fusion & Sequential Misses
		type pairStat struct {
			count    int
			totalDur uint64
			ev1      timeline.Event
			ev2      timeline.Event
		}
		var pairKeys []string
		pairStats := make(map[string]*pairStat)
		for i := 0; i < len(events)-1; i++ {
			ev1 := events[i]
			ev2 := events[i+1]
			sub1 := strings.ToLower(ev1.Subtype)
			sub2 := strings.ToLower(ev2.Subtype)
			if (sub1 != "kernel" && sub1 != "") || (sub2 != "kernel" && sub2 != "") {
				continue
			}
			k1 := cleanKernelName(ev1.Name)
			k2 := cleanKernelName(ev2.Name)
			key := fmt.Sprintf("%s->%s:%d", k1, k2, streamID)
			ps := pairStats[key]
			if ps == nil {
				ps = &pairStat{ev1: ev1, ev2: ev2}
				pairStats[key] = ps
				pairKeys = append(pairKeys, key)
			}
			ps.count++
			ps.totalDur += ev1.DurationNs + ev2.DurationNs
		}

		seenFusion := make(map[string]bool)
		for _, key := range pairKeys {
			ps := pairStats[key]
			ev1 := ps.ev1
			ev2 := ps.ev2
			cleanName1 := cleanKernelName(ev1.Name)
			cleanName2 := cleanKernelName(ev2.Name)

			// Elementwise producer-consumer fusion
			if isElementwise(ev1) && isElementwise(ev2) && matchingShapesOrBuffers(ev1, ev2) {
				seenFusion[key] = true
				finding := fmt.Sprintf("Possible intermediate-tensor round-trip: sequential elementwise kernels (%s followed by %s) on stream %d operate on matching tensors; captured pair runtime is not an estimate of removable time", ev1.Name, ev2.Name, streamID)
				if ps.count > 1 {
					finding += fmt.Sprintf(" (occurred %d times", ps.count)
					if ps.totalDur > 0 {
						finding += fmt.Sprintf(", pair runtime %s", time.Duration(ps.totalDur).String())
					}
					finding += ")"
				}
				rec := fmt.Sprintf("Check the intermediate tensor's bytes and measured DRAM bandwidth before estimating a gain; if material, fuse %s + %s.", cleanName1, cleanName2)

				report.Items = append(report.Items, Item{
					Rule:          "round-trip",
					Severity:      SeverityContext,
					Category:      CategoryMemoryCompute,
					EvidenceLevel: EvidenceUnmeasured,
					Location: Location{
						Kernel: fmt.Sprintf("%s -> %s", ev1.Name, ev2.Name),
					},
					Finding:                  finding,
					ActionableRecommendation: rec,
					NextMeasurement:          "intermediate tensor bytes and achieved DRAM bandwidth, followed by A/B wall-clock timing",
					// The pair runtime is the only duration the finding names,
					// so the item carries it for JSON consumers, but the header
					// says what it is: the saving is the intermediate traffic,
					// a fraction of it.
					DeviceTimeNanos: int64(ps.totalDur),
					magnitude:       pairRuntime(int64(ps.totalDur)),
				})
				if a, b := explicitDType(ev1.Name), explicitDType(ev2.Name); a != "" || b != "" {
					if a == "" || b == "" {
						known := a
						if known == "" {
							known = b
						}
						report.Items = append(report.Items, Item{
							Rule:     "dtype-untyped",
							Severity: SeverityContext, Category: CategoryMemoryCompute, EvidenceLevel: EvidenceObserved,
							Location:                 Location{Kernel: fmt.Sprintf("%s -> %s", ev1.Name, ev2.Name)},
							Finding:                  fmt.Sprintf("Adjacent elementwise pair contains an explicitly typed %s kernel and an untyped kernel", known),
							ActionableRecommendation: "Check the producer-consumer tensor dtype against the intended training precision, including any implicit cast.",
							NextMeasurement:          "inspect tensor dtype at the producer-consumer boundary",
						})
					} else if a != b {
						report.Items = append(report.Items, Item{
							Rule:     "dtype-mismatch",
							Severity: SeverityContext, Category: CategoryMemoryCompute, EvidenceLevel: EvidenceObserved,
							Location:                 Location{Kernel: fmt.Sprintf("%s -> %s", ev1.Name, ev2.Name)},
							Finding:                  fmt.Sprintf("Adjacent elementwise kernels use different explicit dtypes (%s then %s)", a, b),
							ActionableRecommendation: "Check whether the conversion is required and whether both stages preserve the intended training dtype.",
							NextMeasurement:          "inspect tensor dtype at the producer-consumer boundary",
						})
					}
				}
			}

			// Sequential RMSNorm -> Block Quantization Fusion
			if isNormKernel(ev1.Name) && isQuantKernel(ev2.Name) {
				seenFusion[key] = true
				finding := fmt.Sprintf("Possible normalized-activation round-trip: %s is followed by %s on stream %d; captured pair runtime is not an estimate of removable time", ev1.Name, ev2.Name, streamID)
				if ps.count > 1 {
					finding += fmt.Sprintf(" (occurred %d times", ps.count)
					if ps.totalDur > 0 {
						finding += fmt.Sprintf(", pair runtime %s", time.Duration(ps.totalDur).String())
					}
					finding += ")"
				}
				rec := fmt.Sprintf("Measure the normalized tensor bytes and achieved DRAM bandwidth first; if material, fuse %s + %s to avoid the intermediate write and read.", cleanName1, cleanName2)

				report.Items = append(report.Items, Item{
					Rule:          "round-trip",
					Severity:      SeverityContext,
					Category:      CategoryMemoryCompute,
					EvidenceLevel: EvidenceUnmeasured,
					Location: Location{
						Kernel: fmt.Sprintf("%s -> %s", ev1.Name, ev2.Name),
					},
					Finding:                  finding,
					ActionableRecommendation: rec,
					NextMeasurement:          "intermediate tensor bytes and achieved DRAM bandwidth, followed by A/B wall-clock timing",
					// The pair runtime is the only duration the finding names,
					// so the item carries it for JSON consumers, but the header
					// says what it is: the saving is the intermediate traffic,
					// a fraction of it.
					DeviceTimeNanos: int64(ps.totalDur),
					magnitude:       pairRuntime(int64(ps.totalDur)),
				})
			}

			// Dual-GEMV Paired Projections
			if isGEMVKernel(ev1.Name) && isGEMVKernel(ev2.Name) {
				n1 := strings.ToLower(ev1.Name)
				n2 := strings.ToLower(ev2.Name)
				isPaired := (ev1.Buffer != "" && ev1.Buffer == ev2.Buffer) ||
					(ev1.Shape != "" && ev1.Shape == ev2.Shape) ||
					(strings.Contains(n1, "qa") && strings.Contains(n2, "kv")) ||
					(strings.Contains(n1, "gate") && strings.Contains(n2, "up")) ||
					(strings.Contains(n1, "q_proj") && strings.Contains(n2, "k_proj"))
				if isPaired {
					seenFusion[key] = true
					finding := fmt.Sprintf("Redundant activation DRAM traffic: sequential GEMVs (%s and %s) on stream %d independently load the identical input activation vector", ev1.Name, ev2.Name, streamID)
					if ps.count > 1 {
						finding += fmt.Sprintf(" (occurred %d times", ps.count)
						if ps.totalDur > 0 {
							finding += fmt.Sprintf(", accumulating %s", time.Duration(ps.totalDur).String())
						}
						finding += ")"
					}
					rec := fmt.Sprintf("Fuse into a paired dual-GEMV dispatch (e.g. fused %s + %s) that loads the activation vector into shared memory once and accumulates dual projection outputs.", cleanName1, cleanName2)

					report.Items = append(report.Items, Item{
						Rule:          "shared-activation",
						Severity:      SeverityContext,
						Category:      CategoryMemoryCompute,
						EvidenceLevel: EvidenceSuspected,
						// The pair is the unit of device time here, so the item carries the
						// sum the finding already names. Without it the item reaches a
						// consumer with neither device_time_nanos nor share_of_profile --
						// Location.Kernel is "A -> B", which is no kernel in the profile, so
						// the fill-in below looks it up and finds nothing. Pairs overlap, so
						// these shares do not sum with the per-kernel ones.
						DeviceTimeNanos: int64(ps.totalDur),
						Location: Location{
							Kernel: fmt.Sprintf("%s + %s", ev1.Name, ev2.Name),
						},
						Finding:                  finding,
						ActionableRecommendation: rec,
						NextMeasurement:          "A/B wall-clock timing with paired GEMV dispatch",
					})
				}
			}
		}
	}
}

// journalRemedy and recaptureOrRead keep a diagnosis of missing timestamps
// from turning into a recommendation to produce a file that already exists.
//
// A re-capture costs a run under GPU lock. Telling someone to pay it for a
// capture whose journal is attached is the most expensive thing this tool can
// say, and it was saying it whenever the pprof projection -- which is an
// aggregate and carries no timestamps by construction -- was all that had been
// read.
func captureHasJournal(cap *obsprofcore.Capture) bool {
	if cap == nil {
		return false
	}
	for name, data := range cap.Files {
		if obsprofcore.IsJournalName(name) && len(data) > 0 {
			return true
		}
	}
	return false
}

func journalRemedy(cap *obsprofcore.Capture) string {
	if !captureHasJournal(cap) {
		return ""
	}
	return ". This capture does carry a per-record journal, which holds them"
}

func recaptureOrRead(cap *obsprofcore.Capture) string {
	if captureHasJournal(cap) {
		return "Read the journal already in this capture rather than re-running the workload: cudaprof gaps <capture> reports the duty cycle, the idle attribution and the gap distribution from it."
	}
	return "Re-capture with activity timestamps and host launch API records so duty cycle and submission latency can be measured before restructuring dispatch."
}

// pairRuntime labels a round-trip finding's device time as the pair's
// runtime, which bounds the removable intermediate traffic from above.
func pairRuntime(d int64) string {
	if d <= 0 {
		return ""
	}
	return fmt.Sprintf("pair runtime %.2f ms, not removable time", float64(d)/1e6)
}
