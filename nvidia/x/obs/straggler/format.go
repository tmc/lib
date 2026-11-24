package straggler

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"text/tabwriter"
)

// DefaultUnflaggedRows is the default number of healthy GPU rows shown when
// showAll is false.
const DefaultUnflaggedRows = 12

// FormatReport writes a human-readable summary of rep to w, including the
// node-vs-median-node table, the per-GPU telemetry table, and an RMA summary
// listing flagged GPUs by UUID, serial, and PCI bus ID.
// When showAll is false, at most [DefaultUnflaggedRows] healthy GPUs are shown.
func FormatReport(w io.Writer, rep *Report, showAll bool) error {
	limit := DefaultUnflaggedRows
	if showAll {
		limit = -1
	}
	return FormatReportWithLimit(w, rep, limit)
}

// FormatReportWithLimit formats rep to w, showing all flagged GPUs plus at
// most unflaggedLimit healthy GPUs (negative means unlimited).
func FormatReportWithLimit(w io.Writer, rep *Report, unflaggedLimit int) error {
	if rep == nil {
		return fmt.Errorf("straggler: nil report")
	}

	if len(rep.Nodes) > 1 || rep.BaselineNodeCount > 0 {
		if _, err := fmt.Fprintln(w, "Nodes vs median node (p90 delta %):"); err != nil {
			return err
		}
		tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
		fmt.Fprintln(tw, "node\tGPUs\tstep\tmatmul\tcopy\tstream\tstatus")
		for _, n := range rep.Nodes {
			status := ""
			if len(n.Flags) > 0 {
				var parts []string
				for _, f := range n.Flags {
					parts = append(parts, fmt.Sprintf("%s %s (+%.2f%%)", f.Workload, f.Detail, f.P90Pct))
				}
				status = "<-- slow_node: " + strings.Join(parts, "; ")
			}
			fmt.Fprintf(tw, "%s\t%d\t%s\t%s\t%s\t%s\t%s\n",
				n.Node, n.GPUCount,
				formatNodeDelta(n.Workloads, WorkloadStep),
				formatNodeDelta(n.Workloads, WorkloadMatmul),
				formatNodeDelta(n.Workloads, WorkloadCopy),
				formatNodeDelta(n.Workloads, WorkloadStream),
				status,
			)
		}
		if err := tw.Flush(); err != nil {
			return err
		}
		fmt.Fprintln(w)
	}

	if _, err := fmt.Fprintln(w, "Per-GPU summary:"); err != nil {
		return err
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "node\tGPU\tstep ms\tstep\tmatmul\tcopy\tstream\tstep MHz\tmatmul MHz\tpower W\tmax C\tpower-capped%\tother limits\t")

	var flagged, healthy []GPUSummary
	for _, g := range rep.GPUs {
		if len(g.Flags) > 0 {
			flagged = append(flagged, g)
		} else {
			healthy = append(healthy, g)
		}
	}
	shownHealthy := healthy
	omitted := 0
	if unflaggedLimit >= 0 && len(healthy) > unflaggedLimit {
		shownHealthy = healthy[:unflaggedLimit]
		omitted = len(healthy) - unflaggedLimit
	}
	rows := make([]GPUSummary, 0, len(flagged)+len(shownHealthy))
	rows = append(rows, flagged...)
	rows = append(rows, shownHealthy...)

	for _, g := range rows {
		stepSt, hasStep := g.Workloads[WorkloadStep]
		mmSt, hasMM := g.Workloads[WorkloadMatmul]
		stepMS := "-"
		stepMHz := "-"
		if hasStep {
			stepMS = fmt.Sprintf("%.1f", stepSt.MedianDurationMS)
			if stepSt.MedianClockMHz > 0 {
				stepMHz = fmt.Sprintf("%d", stepSt.MedianClockMHz)
			}
		}
		mmMHz := "-"
		if hasMM && mmSt.MedianClockMHz > 0 {
			mmMHz = fmt.Sprintf("%d", mmSt.MedianClockMHz)
		}
		powerW, maxTemp, capPct, limits := aggregateTelemetry(g.Workloads)
		powerStr := "-"
		if powerW > 0 {
			powerStr = fmt.Sprintf("%.0f", powerW)
		}
		tempStr := "-"
		if maxTemp > 0 {
			tempStr = fmt.Sprintf("%d", maxTemp)
		}
		capStr := fmt.Sprintf("%.1f%%", capPct)
		note := formatGPUFlags(g.Flags)
		fmt.Fprintf(tw, "%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			g.Device.Node, g.Device.GPU,
			stepMS,
			formatGPUWorkload(g.Workloads, WorkloadStep),
			formatGPUWorkload(g.Workloads, WorkloadMatmul),
			formatGPUWorkload(g.Workloads, WorkloadCopy),
			formatGPUWorkload(g.Workloads, WorkloadStream),
			stepMHz, mmMHz, powerStr, tempStr, capStr, formatLimits(limits), note,
		)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	if omitted > 0 {
		fmt.Fprintf(w, "... (%d more healthy GPUs omitted; use -unflagged-rows=-1 to show all)\n", omitted)
	}

	fmt.Fprintln(w)
	if len(rep.FlaggedGPUs) == 0 && len(rep.FlaggedNodes) == 0 {
		_, err := fmt.Fprintln(w, "RMA summary: no stragglers detected.")
		return err
	}

	fmt.Fprintln(w, "RMA summary (flagged GPUs):")
	if len(rep.FlaggedGPUs) == 0 {
		fmt.Fprintln(w, "  (none; see slow_node flags above)")
		return nil
	}
	rtw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(rtw, "node\tGPU\tUUID\tserial\tpci\tworkload\treason\tp90%\tz")
	for _, f := range rep.FlaggedGPUs {
		fmt.Fprintf(rtw, "%s\t%d\t%s\t%s\t%s\t%s\t%s\t+%.2f%%\t%.2f\n",
			f.Device.Node, f.Device.GPU,
			orDash(f.Device.UUID), orDash(f.Device.Serial), orDash(f.Device.PCIBusID),
			f.Workload, f.Reason, f.P90Pct, f.ModifiedZ,
		)
	}
	return rtw.Flush()
}

// FormatConsensus writes a concise summary of a multi-repeat [ConsensusReport].
func FormatConsensus(w io.Writer, c *ConsensusReport) error {
	if c == nil {
		return fmt.Errorf("straggler: nil consensus report")
	}
	fmt.Fprintf(w, "Consensus across %d repeats:\n", c.Repeats)
	if len(c.ConfirmedGPUs) == 0 && len(c.ConfirmedNodes) == 0 {
		fmt.Fprintln(w, "  Confirmed stragglers: none")
	} else {
		for _, g := range c.ConfirmedGPUs {
			fmt.Fprintf(w, "  CONFIRMED GPU %s:%d uuid=%s serial=%s pci=%s workload=%s reason=%s (%d/%d, mean p90 +%.2f%%, mean z=%.2f)\n",
				g.Device.Node, g.Device.GPU, orDash(g.Device.UUID), orDash(g.Device.Serial), orDash(g.Device.PCIBusID),
				g.Workload, g.Reason, g.FlagCount, g.Repeats, g.MeanP90Pct, g.MeanZ)
		}
		for _, n := range c.ConfirmedNodes {
			fmt.Fprintf(w, "  CONFIRMED NODE %s workload=%s (%d/%d, mean p90 +%.2f%%)\n",
				n.Node, n.Workload, n.FlagCount, n.Repeats, n.MeanP90Pct)
		}
	}
	if len(c.TransientGPUs) > 0 {
		fmt.Fprintf(w, "  Transient (not in all %d repeats): %d GPU flag(s)\n", c.Repeats, len(c.TransientGPUs))
	}
	return nil
}

// WriteJSON encodes snap as indented JSON to w.
func WriteJSON(w io.Writer, snap *JSONSnapshot) error {
	if snap == nil {
		return fmt.Errorf("straggler: nil snapshot")
	}
	if snap.Version == 0 {
		snap.Version = 1
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(snap)
}

// WriteJSONFile writes snap to path atomically via a temporary file rename.
func WriteJSONFile(path string, snap *JSONSnapshot) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("straggler: create json output: %w", err)
	}
	if err := WriteJSON(f, snap); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// ReadBaselineJSON decodes a [JSONSnapshot] previously written by [WriteJSON].
func ReadBaselineJSON(r io.Reader) (*JSONSnapshot, error) {
	var snap JSONSnapshot
	if err := json.NewDecoder(r).Decode(&snap); err != nil {
		return nil, fmt.Errorf("straggler: decode baseline json: %w", err)
	}
	return &snap, nil
}

// ReadBaselineFile reads and decodes a [JSONSnapshot] from path.
func ReadBaselineFile(path string) (*JSONSnapshot, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("straggler: open baseline %s: %w", path, err)
	}
	defer f.Close()
	return ReadBaselineJSON(f)
}

func formatNodeDelta(m map[Workload]NodeWorkloadStats, w Workload) string {
	st, ok := m[w]
	if !ok {
		return "-"
	}
	return fmt.Sprintf("%+.2f%%", st.DeltaVsMedianNodePct)
}

func formatGPUWorkload(m map[Workload]WorkloadStats, w Workload) string {
	st, ok := m[w]
	if !ok {
		return "-"
	}
	if st.UnsteadyPct > st.SlowPct {
		return fmt.Sprintf("%+.2f%% (u%+.2f%%)", st.SlowPct, st.UnsteadyPct)
	}
	return fmt.Sprintf("%+.2f%%", st.SlowPct)
}

func formatGPUFlags(flags []FlaggedGPU) string {
	if len(flags) == 0 {
		return ""
	}
	parts := make([]string, 0, len(flags))
	for _, f := range flags {
		parts = append(parts, fmt.Sprintf("%s:%s(+%.2f%%,z=%.1f)", f.Workload, f.Reason, f.P90Pct, f.ModifiedZ))
	}
	return "<-- straggler: " + strings.Join(parts, ", ")
}

func aggregateTelemetry(m map[Workload]WorkloadStats) (meanPower float64, maxTemp uint32, maxCapPct float64, limits []string) {
	var sumPower float64
	var powerN int
	var mask uint64
	for _, st := range m {
		if st.MeanPowerW > 0 {
			sumPower += st.MeanPowerW
			powerN++
		}
		if st.MaxTempC > maxTemp {
			maxTemp = st.MaxTempC
		}
		if st.PowerCappedPct > maxCapPct {
			maxCapPct = st.PowerCappedPct
		}
		mask |= st.ThrottleMask
	}
	if powerN > 0 {
		meanPower = sumPower / float64(powerN)
	}
	limits = DecodeOtherLimits(mask)
	sort.Strings(limits)
	return meanPower, maxTemp, maxCapPct, limits
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}
