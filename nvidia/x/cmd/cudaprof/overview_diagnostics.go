package main

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// overviewDiagnostics bundles the four capture diagnostic categories surfaced
// in the collapsible Diagnostics panel of `cudaprof overview -html`.
type overviewDiagnostics struct {
	HostStraggler *diagHostStraggler          `json:"host_straggler,omitempty"`
	LateStartComm *diagLateStartComm          `json:"late_start_comm,omitempty"`
	PMSampling    *timeline.PMSamplingSummary `json:"pm_sampling,omitempty"`
	Overhead      *advise.OverheadReport      `json:"overhead,omitempty"`
}

type diagHostStraggler struct {
	Summary        *advise.HostStragglerSummary `json:"summary"`
	Severity       string                       `json:"severity,omitempty"`
	EvidenceLevel  string                       `json:"evidence_level,omitempty"`
	Finding        string                       `json:"finding,omitempty"`
	Recommendation string                       `json:"recommendation,omitempty"`
}

type diagLateStartComm struct {
	Summary          *advise.LateStartCommSummary    `json:"summary"`
	ClockUncertainty *advise.ClockUncertaintySummary `json:"clock_uncertainty,omitempty"`
	Severity         string                          `json:"severity,omitempty"`
	EvidenceLevel    string                          `json:"evidence_level,omitempty"`
	Finding          string                          `json:"finding,omitempty"`
	Recommendation   string                          `json:"recommendation,omitempty"`
}

func (d *overviewDiagnostics) HasHostStraggler() bool {
	return d != nil && d.HostStraggler != nil && d.HostStraggler.Summary != nil && d.HostStraggler.Summary.LateArrivals > 0
}

func (d *overviewDiagnostics) HasLateStartComm() bool {
	return d != nil && d.LateStartComm != nil && d.LateStartComm.Summary != nil && len(d.LateStartComm.Summary.Ranks) > 0
}

func (d *overviewDiagnostics) HasPMSampling() bool {
	return d != nil && d.PMSampling != nil && (d.PMSampling.Samples > 0 || d.PMSampling.Overhead != nil)
}

func (d *overviewDiagnostics) HasOverhead() bool {
	return d != nil && d.Overhead != nil && (len(d.Overhead.Ranks) > 0 || d.Overhead.Summary.TotalRecords > 0 || d.Overhead.Summary.RankCount > 0)
}

func (d *overviewDiagnostics) ActiveCount() int {
	n := 0
	if d.HasHostStraggler() {
		n++
	}
	if d.HasLateStartComm() {
		n++
	}
	if d.HasPMSampling() {
		n++
	}
	if d.HasOverhead() {
		n++
	}
	return n
}

func (d *overviewDiagnostics) HasAny() bool {
	return d.ActiveCount() > 0
}

// buildOverviewDiagnostics computes the four diagnostic sections from cap and
// its decoded timeline records. Any section whose inputs are absent or refused
// is omitted cleanly without failing the overview command.
func buildOverviewDiagnostics(cap *cudaprof.Capture, records timeline.Records, maxRecords, journalBytes int64) *overviewDiagnostics {
	d := &overviewDiagnostics{
		PMSampling: records.PMSamplingSummary(),
	}
	if cap != nil {
		if rep, err := advise.AnalyzeOverhead(cap, advise.OverheadOptions{
			MaxRecords:   maxRecords,
			JournalBytes: journalBytes,
		}); err == nil && rep != nil {
			d.Overhead = rep
		}
		if ranks := overviewDiagRanks(cap); len(ranks) >= 2 {
			if report, err := advise.AnalyzeRanks(ranks, advise.AlignClock); err == nil && report != nil && report.Ranks != nil {
				var hsItem, lsItem *advise.Item
				for i := range report.Items {
					switch report.Items[i].Rule {
					case "host-straggler-cause":
						if hsItem == nil {
							hsItem = &report.Items[i]
						}
					case "late-start-comm-kernel":
						if lsItem == nil {
							lsItem = &report.Items[i]
						}
					}
				}
				if hs := report.Ranks.HostStraggler; hs != nil && hs.LateArrivals > 0 {
					entry := &diagHostStraggler{Summary: hs}
					if hsItem != nil {
						entry.Severity = string(hsItem.Severity)
						entry.EvidenceLevel = string(hsItem.EvidenceLevel)
						entry.Finding = hsItem.Finding
						entry.Recommendation = hsItem.ActionableRecommendation
					}
					d.HostStraggler = entry
				}
				if ls := report.Ranks.LateStartComm; ls != nil && len(ls.Ranks) > 0 {
					entry := &diagLateStartComm{
						Summary:          ls,
						ClockUncertainty: report.Ranks.ClockUncertainty,
					}
					if lsItem != nil {
						entry.Severity = string(lsItem.Severity)
						entry.EvidenceLevel = string(lsItem.EvidenceLevel)
						entry.Finding = lsItem.Finding
						entry.Recommendation = lsItem.ActionableRecommendation
					}
					d.LateStartComm = entry
				}
			}
		}
	}
	if !d.HasAny() {
		return nil
	}
	return d
}

// overviewDiagRanks splits a multi-process capture into advise ranks using
// human-readable unique command names when available (falling back to pidP / pidP.G).
func overviewDiagRanks(cap *cudaprof.Capture) []advise.Rank {
	procs, err := timeline.SplitProcesses(cap)
	if err != nil || len(procs) < 2 {
		return nil
	}
	commands := captureGenerationCommands(cap)
	// Count command occurrences so we only adopt a command name when unique.
	cmdCounts := make(map[string]int, len(procs))
	for _, p := range procs {
		cmd := strings.TrimSpace(commands[[2]uint64{p.Process, p.Generation}])
		if cmd != "" {
			cmdCounts[cmd]++
		}
	}
	ranks := make([]advise.Rank, 0, len(procs))
	seen := make(map[string]bool, len(procs))
	for _, p := range procs {
		cmd := strings.TrimSpace(commands[[2]uint64{p.Process, p.Generation}])
		name := ""
		if cmd != "" && cmdCounts[cmd] == 1 && len(cmd) <= 48 {
			name = cmd
		}
		if name == "" || seen[name] {
			name = fmt.Sprintf("pid%d", p.Process)
			if p.Generation > 1 {
				name = fmt.Sprintf("pid%d.%d", p.Process, p.Generation)
			}
		}
		seen[name] = true
		ranks = append(ranks, advise.Rank{Name: name, Capture: p.Capture})
	}
	return ranks
}

func formatDiagNS(ns int64) string {
	switch {
	case ns <= 0:
		return "0 ns"
	case ns < 1_000:
		return fmt.Sprintf("%d ns", ns)
	case ns < 1_000_000:
		return fmt.Sprintf("%.1f us", float64(ns)/1e3)
	case ns < 1_000_000_000:
		return fmt.Sprintf("%.2f ms", float64(ns)/1e6)
	default:
		return fmt.Sprintf("%.3f s", float64(ns)/1e9)
	}
}

func formatDiagUintNS(ns uint64) string {
	return formatDiagNS(int64(ns))
}

func formatDiagRate(v float64) string {
	switch {
	case v <= 0:
		return "0/s"
	case v >= 1_000_000:
		return fmt.Sprintf("%.2fM/s", v/1e6)
	case v >= 10_000:
		return fmt.Sprintf("%.1fk/s", v/1e3)
	default:
		return fmt.Sprintf("%.0f/s", v)
	}
}

func formatDiagTaxClass(level string) string {
	switch strings.ToLower(strings.TrimSpace(level)) {
	case "high":
		return "diag-badge-danger"
	case "moderate":
		return "diag-badge-warn"
	case "low":
		return "diag-badge-ok"
	default:
		return "diag-badge-muted"
	}
}
