package main

import (
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const (
	// missingWorkCommMinDropPerStep is the minimum per-step collective launch
	// drop that triggers a missing-work finding.
	missingWorkCommMinDropPerStep = 1.0
	// missingWorkCommMinDropPct is the minimum relative drop (%) in collective
	// launches or collective bytes per step that triggers missing-work.
	missingWorkCommMinDropPct = 5.0
	// missingWorkComputeMinDropPct is the minimum relative drop (%) in a major
	// compute family (gemm, attention, moe) launches per step that triggers
	// missing-work.
	missingWorkComputeMinDropPct = 20.0
	// missingWorkComputeMinBasePerStep avoids triggering on tiny 1-launch noise
	// in a compute family.
	missingWorkComputeMinBasePerStep = 2.0
)

// FamilyCountDelta compares per-step launch counts (and collective bytes when
// measured) for one semantic kernel family between base and target captures.
type FamilyCountDelta struct {
	Family          string  `json:"family"`
	BaseCount       int     `json:"base_count"`
	TargetCount     int     `json:"target_count"`
	BasePerStep     float64 `json:"base_per_step"`
	TargetPerStep   float64 `json:"target_per_step"`
	DeltaPerStep    float64 `json:"delta_per_step"`
	DeltaPct        float64 `json:"delta_pct"`
	BaseCommBytes   uint64  `json:"base_comm_bytes,omitempty"`
	TargetCommBytes uint64  `json:"target_comm_bytes,omitempty"`
}

// familyTotals aggregates launch counts, collective bytes, and per-kernel
// launch counts for one semantic family on one side of a comparison.
type familyTotals struct {
	count     int
	commBytes uint64
	kernels   map[string]int
}

// classifyActivityFamily assigns a device activity to a semantic kernel family
// for per-step launch count and collective byte diffing. Non-peer memcpy and
// memset records are excluded so kernel launch counts stay clean.
func classifyActivityFamily(a timeline.Activity, fm *advise.FamilyMap) (family string, commBytes uint64, label string, ok bool) {
	switch a.Subtype {
	case "kernel":
		label = demangleKernelName(a.Name)
		if label == "" {
			label = "(unnamed)"
		}
		if fm != nil {
			if fam, matched := fm.Lookup(a.Name, label); matched {
				var cb uint64
				if fam == "comm" {
					cb = a.Bytes
				}
				return fam, cb, label, true
			}
		}
		if advise.CommKindName(a.Name) != "" || advise.CommKindName(label) != "" {
			return "comm", a.Bytes, label, true
		}
		fam := classifyKernelFamilyWithMap(a.Subtype, a.Name, fm)
		if fam == "comm" {
			return "comm", a.Bytes, label, true
		}
		return fam, 0, label, true
	case "memcpy":
		isPeer := cupti.ActivityMemcpyKind(a.CopyKind) == cupti.ActivityMemcpyKindPtop ||
			(a.HasPeerDevices && a.SrcDevice != a.DstDevice) ||
			classifyKernelFamilyWithMap(a.Subtype, a.Name, fm) == "comm"
		if !isPeer {
			return "", 0, "", false
		}
		label = demangleKernelName(a.Name)
		if label == "" {
			label = "peer copy"
		}
		return "comm", a.Bytes, label, true
	default:
		return "", 0, "", false
	}
}

func addFamilyActivity(families map[string]*familyTotals, a timeline.Activity, fm *advise.FamilyMap) {
	fam, commBytes, label, ok := classifyActivityFamily(a, fm)
	if !ok {
		return
	}
	ft := families[fam]
	if ft == nil {
		ft = &familyTotals{kernels: make(map[string]int)}
		families[fam] = ft
	}
	ft.count++
	ft.commBytes += commBytes
	ft.kernels[label]++
}

func compareSideSteps(s *CompareSide) int {
	if s == nil {
		return 1
	}
	if s.Steps != nil && s.Steps.Steps > 0 {
		return s.Steps.Steps
	}
	if s.Iterations > 0 {
		return s.Iterations
	}
	return 1
}

// computeFamilyCountDiff computes per-step launch count and collective byte
// deltas across all semantic kernel families present on either side.
func computeFamilyCountDiff(base, target map[string]*familyTotals, baseSteps, targetSteps int) []FamilyCountDelta {
	if baseSteps < 1 {
		baseSteps = 1
	}
	if targetSteps < 1 {
		targetSteps = 1
	}
	seen := make(map[string]bool, len(kernelFamilyOrder))
	ordered := make([]string, 0, len(kernelFamilyOrder))
	for _, fam := range kernelFamilyOrder {
		seen[fam] = true
		ordered = append(ordered, fam)
	}
	var extra []string
	for fam := range base {
		if !seen[fam] {
			seen[fam] = true
			extra = append(extra, fam)
		}
	}
	for fam := range target {
		if !seen[fam] {
			seen[fam] = true
			extra = append(extra, fam)
		}
	}
	sort.Strings(extra)
	ordered = append(ordered, extra...)

	var out []FamilyCountDelta
	for _, fam := range ordered {
		bf, tf := base[fam], target[fam]
		var bc, tc int
		var bb, tb uint64
		if bf != nil {
			bc, bb = bf.count, bf.commBytes
		}
		if tf != nil {
			tc, tb = tf.count, tf.commBytes
		}
		if bc == 0 && tc == 0 && bb == 0 && tb == 0 {
			continue
		}
		bPer := float64(bc) / float64(baseSteps)
		tPer := float64(tc) / float64(targetSteps)
		dPer := tPer - bPer
		var dPct float64
		if bPer > 0 {
			dPct = math.Round((dPer/bPer)*1000.0) / 10.0
		}
		out = append(out, FamilyCountDelta{
			Family:          fam,
			BaseCount:       bc,
			TargetCount:     tc,
			BasePerStep:     bPer,
			TargetPerStep:   tPer,
			DeltaPerStep:    dPer,
			DeltaPct:        dPct,
			BaseCommBytes:   bb,
			TargetCommBytes: tb,
		})
	}
	return out
}

func isMajorComputeFamily(fam string) bool {
	switch fam {
	case "gemm", "attention", "moe":
		return true
	default:
		return false
	}
}

type droppedKernel struct {
	name      string
	basePer   float64
	targetPer float64
	deltaPer  float64
}

func droppedKernelsForFamily(base, target *familyTotals, baseSteps, targetSteps int) []droppedKernel {
	if base == nil || len(base.kernels) == 0 {
		return nil
	}
	var out []droppedKernel
	for name, bc := range base.kernels {
		tc := 0
		if target != nil {
			tc = target.kernels[name]
		}
		bPer := float64(bc) / float64(baseSteps)
		tPer := float64(tc) / float64(targetSteps)
		if tPer+1e-9 < bPer {
			out = append(out, droppedKernel{
				name:      name,
				basePer:   bPer,
				targetPer: tPer,
				deltaPer:  tPer - bPer,
			})
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].deltaPer != out[j].deltaPer {
			return out[i].deltaPer < out[j].deltaPer
		}
		return out[i].name < out[j].name
	})
	return out
}

func formatStepCount(v float64) string {
	if math.Abs(v-math.Round(v)) < 1e-6 {
		return fmt.Sprintf("%.0f", math.Round(v))
	}
	return fmt.Sprintf("%.1f", v)
}

func formatStepDelta(v float64) string {
	if math.Abs(v-math.Round(v)) < 1e-6 {
		return fmt.Sprintf("%+.0f", math.Round(v))
	}
	return fmt.Sprintf("%+.1f", v)
}

func formatBytesShort(b float64) string {
	switch {
	case b >= 1<<30:
		return fmt.Sprintf("%.2f GiB", b/float64(1<<30))
	case b >= 1<<20:
		return fmt.Sprintf("%.2f MiB", b/float64(1<<20))
	case b >= 1<<10:
		return fmt.Sprintf("%.1f KiB", b/float64(1<<10))
	default:
		return fmt.Sprintf("%.0f B", b)
	}
}

// detectMissingWork inspects per-step family launch counts and collective
// bytes between base and target, emitting a hard SeverityReadFirst
// "missing-work" finding whenever collectives drop, or (within the same
// engine) whenever a major compute family drops significantly.
func detectMissingWork(diff []FamilyCountDelta, base, target map[string]*familyTotals, baseSteps, targetSteps int, baseStepNanos, targetStepNanos int64, crossEngine bool) []advise.Item {
	if baseSteps < 1 {
		baseSteps = 1
	}
	if targetSteps < 1 {
		targetSteps = 1
	}

	var reasons []string
	var commKernelDesc []string
	var computeKernelDesc []string
	var primaryKernel string
	commDropped := false

	for _, d := range diff {
		if d.Family == "comm" {
			countDrop := d.BasePerStep > 0 && d.TargetPerStep < d.BasePerStep &&
				((d.BasePerStep-d.TargetPerStep) >= missingWorkCommMinDropPerStep || (-d.DeltaPct) >= missingWorkCommMinDropPct)
			if countDrop {
				commDropped = true
				reasons = append(reasons, fmt.Sprintf("comm: %s -> %s launches/step (%s, %.1f%%)",
					formatStepCount(d.BasePerStep), formatStepCount(d.TargetPerStep), formatStepDelta(d.DeltaPerStep), d.DeltaPct))
				dropped := droppedKernelsForFamily(base["comm"], target["comm"], baseSteps, targetSteps)
				for i, dk := range dropped {
					if i == 0 && primaryKernel == "" {
						primaryKernel = dk.name
					}
					if i == 5 {
						commKernelDesc = append(commKernelDesc, fmt.Sprintf("+%d more", len(dropped)-5))
						break
					}
					commKernelDesc = append(commKernelDesc, fmt.Sprintf("%s (%s -> %s/step, %s)",
						dk.name, formatStepCount(dk.basePer), formatStepCount(dk.targetPer), formatStepDelta(dk.deltaPer)))
				}
			}
			if d.BaseCommBytes > 0 {
				bBytesPer := float64(d.BaseCommBytes) / float64(baseSteps)
				tBytesPer := float64(d.TargetCommBytes) / float64(targetSteps)
				if tBytesPer < bBytesPer {
					bytesDropPct := (bBytesPer - tBytesPer) / bBytesPer * 100.0
					if bytesDropPct >= missingWorkCommMinDropPct {
						commDropped = true
						reasons = append(reasons, fmt.Sprintf("comm: %s -> %s bytes/step (-%.1f%%)",
							formatBytesShort(bBytesPer), formatBytesShort(tBytesPer), bytesDropPct))
						if primaryKernel == "" && base["comm"] != nil {
							for name := range base["comm"].kernels {
								if primaryKernel == "" || name < primaryKernel {
									primaryKernel = name
								}
							}
						}
					}
				}
			}
			continue
		}

		if !crossEngine && isMajorComputeFamily(d.Family) &&
			d.BasePerStep >= missingWorkComputeMinBasePerStep &&
			(-d.DeltaPct) >= missingWorkComputeMinDropPct {
			reasons = append(reasons, fmt.Sprintf("%s: %s -> %s launches/step (%s, %.1f%%)",
				d.Family, formatStepCount(d.BasePerStep), formatStepCount(d.TargetPerStep), formatStepDelta(d.DeltaPerStep), d.DeltaPct))
			dropped := droppedKernelsForFamily(base[d.Family], target[d.Family], baseSteps, targetSteps)
			for i, dk := range dropped {
				if i == 0 && primaryKernel == "" {
					primaryKernel = dk.name
				}
				if i == 3 {
					computeKernelDesc = append(computeKernelDesc, fmt.Sprintf("+%d more", len(dropped)-3))
					break
				}
				computeKernelDesc = append(computeKernelDesc, fmt.Sprintf("%s (%s -> %s/step, %s)",
					dk.name, formatStepCount(dk.basePer), formatStepCount(dk.targetPer), formatStepDelta(dk.deltaPer)))
			}
		}
	}

	if len(reasons) == 0 {
		return nil
	}

	var b strings.Builder
	fmt.Fprintf(&b, "Missing work between baseline and candidate: %s.", strings.Join(reasons, "; "))
	if len(commKernelDesc) > 0 {
		fmt.Fprintf(&b, " Dropped collective kernels: %s.", strings.Join(commKernelDesc, ", "))
	}
	if len(computeKernelDesc) > 0 {
		fmt.Fprintf(&b, " Dropped compute kernels: %s.", strings.Join(computeKernelDesc, ", "))
	}
	if baseStepNanos > 0 && targetStepNanos > 0 && targetStepNanos < baseStepNanos {
		speedupPct := float64(baseStepNanos-targetStepNanos) / float64(baseStepNanos) * 100.0
		workKind := "compute work"
		if commDropped {
			workKind = "collective work"
		}
		fmt.Fprintf(&b, " Apparent speedup (%.1f%% faster per step: %.3f -> %.3f ms/step) may be silently dropped %s rather than a real optimization.",
			speedupPct, float64(baseStepNanos)/1e6, float64(targetStepNanos)/1e6, workKind)
	}

	cat := advise.CategoryCompute
	if commDropped {
		cat = advise.CategoryCommunication
	}

	item := advise.Item{
		Rule:                     "missing-work",
		Severity:                 advise.SeverityReadFirst,
		Category:                 cat,
		EvidenceLevel:            advise.EvidenceObserved,
		Location:                 advise.Location{Kernel: primaryKernel},
		Finding:                  b.String(),
		ActionableRecommendation: "Do not trust an apparent speedup until per-step collective and compute launch counts match the baseline. Verify numerical output parity (logits/tokens), check module wrappers/overlays for accidentally bypassed all_reduce or EP hooks, and confirm TP/EP world size and layer counts.",
		NextMeasurement:          "Run output-parity verification against the baseline and inspect per-layer kernel sequences with cudaprof compare -stages or cudaprof diff.",
	}
	return []advise.Item{item}
}

// collectDeltaRunFamilies aggregates per-step family counts and collective
// bytes from a DeltaCaptureRun's steady decode steps.
func collectDeltaRunFamilies(run *DeltaCaptureRun, fm *advise.FamilyMap) (map[string]*familyTotals, int) {
	if run == nil || len(run.steadyDecodeIndices) == 0 || len(run.steps) == 0 {
		return nil, 0
	}
	families := make(map[string]*familyTotals)
	steps := 0
	for _, idx := range run.steadyDecodeIndices {
		if idx < 0 || idx >= len(run.steps) {
			continue
		}
		steps++
		for _, r := range run.steps[idx].WinRecords {
			addFamilyActivity(families, r.act.Activity, fm)
		}
	}
	if steps == 0 {
		return nil, 0
	}
	return families, steps
}

// writeFamilyCountDiff prints the per-step kernel count and collective byte
// table grouped by semantic family.
func writeFamilyCountDiff(w io.Writer, diff []FamilyCountDelta, baseSteps, targetSteps int) error {
	if len(diff) == 0 {
		return nil
	}
	fmt.Fprintf(w, "\nper-step kernel counts by family (base %d step(s), target %d step(s)):\n", max(1, baseSteps), max(1, targetSteps))
	hasBytes := false
	for _, d := range diff {
		if d.BaseCommBytes > 0 || d.TargetCommBytes > 0 {
			hasBytes = true
			break
		}
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	if hasBytes {
		fmt.Fprintln(tw, "base\ttarget\tbase/step\ttarget/step\tΔ/step\tΔ%\tcomm bytes (base -> target)\t  family")
	} else {
		fmt.Fprintln(tw, "base\ttarget\tbase/step\ttarget/step\tΔ/step\tΔ%\t  family")
	}
	for _, d := range diff {
		pct := "-"
		if d.BasePerStep > 0 {
			pct = fmt.Sprintf("%+.1f%%", d.DeltaPct)
		}
		if hasBytes {
			bytesCell := "-"
			if d.BaseCommBytes > 0 || d.TargetCommBytes > 0 {
				bytesCell = fmt.Sprintf("%s -> %s", formatBytesShort(float64(d.BaseCommBytes)), formatBytesShort(float64(d.TargetCommBytes)))
			}
			fmt.Fprintf(tw, "%d\t%d\t%s\t%s\t%s\t%s\t%s\t  %s\n",
				d.BaseCount, d.TargetCount, formatStepCount(d.BasePerStep), formatStepCount(d.TargetPerStep),
				formatStepDelta(d.DeltaPerStep), pct, bytesCell, d.Family)
		} else {
			fmt.Fprintf(tw, "%d\t%d\t%s\t%s\t%s\t%s\t  %s\n",
				d.BaseCount, d.TargetCount, formatStepCount(d.BasePerStep), formatStepCount(d.TargetPerStep),
				formatStepDelta(d.DeltaPerStep), pct, d.Family)
		}
	}
	return tw.Flush()
}
