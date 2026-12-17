package main

import (
	"fmt"
	"math"
	"strings"
)

// The manifest may supply a byte model, an external measurement, or
// both. An operation name identifies a row and "*" the whole section.
type summaryBandwidthInput struct {
	EstimatedBytes map[string]int64 `json:"estimated_bytes,omitempty"`
	Measured       map[string]struct {
		GBps   float64 `json:"gbps"`
		Source string  `json:"source"`
	} `json:"measured,omitempty"`
}

type summaryBandwidth struct {
	MeasuredStatus         string  `json:"measured_status"`
	MeasuredGBps           float64 `json:"measured_gbps,omitempty"`
	MeasuredSource         string  `json:"measured_source,omitempty"`
	EstimatedBytes         int64   `json:"estimated_bytes,omitempty"`
	EstimatedTargetGBps    float64 `json:"estimated_target_gbps,omitempty"`
	EstimatedBaseGBps      float64 `json:"estimated_base_gbps,omitempty"`
	EstimatedTargetPctPeak float64 `json:"estimated_target_pct_peak,omitempty"`
}

// addBandwidth applies the same declared byte count to the exclusive
// kernel time of each implementation. Exclusive time excludes overlaps.
// It cannot establish the transfer rate of a copy or a hardware counter.
func (t *summaryTable) addBandwidth(in *summaryBandwidthInput, peak float64) error {
	if in == nil {
		return nil
	}
	if len(in.EstimatedBytes) == 0 && len(in.Measured) == 0 {
		return fmt.Errorf("bandwidth requires estimated_bytes or measured")
	}
	rows := make(map[string]*summaryRow)
	for i := range t.Rows {
		row := &t.Rows[i]
		rows[row.Name] = row
	}
	lookup := func(name string) (*summaryBandwidth, []float64, error) {
		if name == "*" {
			return &t.Bandwidth, t.TotalKernelMS, nil
		}
		row := rows[name]
		if row == nil {
			return nil, nil, fmt.Errorf("bandwidth for unknown operation %q", name)
		}
		if row.Bandwidth == nil {
			row.Bandwidth = &summaryBandwidth{MeasuredStatus: "unmeasured"}
		}
		return row.Bandwidth, row.MS, nil
	}
	for name, n := range in.EstimatedBytes {
		if n <= 0 {
			return fmt.Errorf("estimated_bytes[%q] must be positive", name)
		}
		b, ms, err := lookup(name)
		if err != nil {
			return err
		}
		target, base := ms[len(ms)-2], ms[len(ms)-1]
		if target == 0 && base == 0 {
			return fmt.Errorf("no target or base kernel time for %q", name)
		}
		b.EstimatedBytes = n
		if target > 0 {
			b.EstimatedTargetGBps = float64(n) / (target * 1e6)
			if peak > 0 {
				b.EstimatedTargetPctPeak = 100 * b.EstimatedTargetGBps / peak
				if math.IsInf(b.EstimatedTargetPctPeak, 0) {
					return fmt.Errorf("peak_gbps too small for %q", name)
				}
			}
		}
		if base > 0 {
			b.EstimatedBaseGBps = float64(n) / (base * 1e6)
		}
	}
	for name, v := range in.Measured {
		if v.GBps <= 0 || !validSummaryName(v.Source) {
			return fmt.Errorf("measured[%q] requires positive gbps and a source", name)
		}
		b, ms, err := lookup(name)
		if err != nil {
			return err
		}
		if ms[len(ms)-2] == 0 {
			return fmt.Errorf("no target kernel time for measured operation %q", name)
		}
		b.MeasuredStatus = "measured"
		b.MeasuredGBps = v.GBps
		b.MeasuredSource = v.Source
	}
	return nil
}

func (bw summaryBandwidth) write(b *strings.Builder, name string) {
	fmt.Fprintf(b, "  %s", name)
	if bw.EstimatedBytes > 0 {
		fmt.Fprintf(b, "   estimated from %d bytes", bw.EstimatedBytes)
		if bw.EstimatedTargetGBps > 0 {
			fmt.Fprintf(b, "   target %.4g GB/s", bw.EstimatedTargetGBps)
			if bw.EstimatedTargetPctPeak > 0 {
				fmt.Fprintf(b, " (%.3g%% of reference peak)", bw.EstimatedTargetPctPeak)
			}
		}
		if bw.EstimatedBaseGBps > 0 {
			fmt.Fprintf(b, "   base %.4g GB/s", bw.EstimatedBaseGBps)
		}
	}
	if bw.MeasuredGBps > 0 {
		fmt.Fprintf(b, "   measured target %.4g GB/s (%s)", bw.MeasuredGBps, bw.MeasuredSource)
	} else {
		fmt.Fprint(b, "   target bandwidth unmeasured")
	}
	fmt.Fprintln(b)
}
