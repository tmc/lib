package paretobench

import (
	"bytes"
	"encoding/json"
	"encoding/xml"
	"fmt"
	"io"
	"math"
	"slices"
	"strings"
)

var enginePalette = []string{
	"#1f77b4",
	"#d62728",
	"#2ca02c",
	"#9467bd",
	"#ff7f0e",
	"#17becf",
}

// WriteSVG renders a deterministic, self-contained SVG plot of analysis in the
// chosen 2D projection, highlighting the non-dominated Pareto frontier.
func WriteSVG(w io.Writer, analysis Analysis, proj Projection, title string) error {
	var (
		xLabel   string
		yLabel   = "Cost ($ / 1M output tokens)"
		subtitle string
		frontier []Point
		getX     func(Point) float64
		getY     = func(p Point) float64 { return p.CostPer1MTokUSD }
	)
	switch proj {
	case ProjCostVsTTFT:
		xLabel = "TTFT p99 (ms)"
		subtitle = "Better: lower-left (lower latency, lower cost)"
		frontier = analysis.FrontierCostVsTTFT
		getX = func(p Point) float64 { return p.TTFTP99MS }
	case ProjCostVsThroughput:
		xLabel = "Output throughput (tok/s)"
		subtitle = "Better: lower-right (higher throughput, lower cost)"
		frontier = analysis.FrontierCostVsThroughput
		getX = func(p Point) float64 { return p.OutputTokPerS }
	default:
		return fmt.Errorf("write svg: unsupported projection %q", proj)
	}

	const (
		width  = 860.0
		height = 520.0
		left   = 88.0
		right  = 200.0
		top    = 62.0
		bottom = 66.0
	)
	plotW := width - left - right
	plotH := height - top - bottom

	// Collect sorted unique engine names for deterministic colors & shapes.
	engSeen := make(map[string]bool)
	var engines []string
	for _, p := range analysis.SLOFeasible {
		if !engSeen[p.Engine] {
			engSeen[p.Engine] = true
			engines = append(engines, p.Engine)
		}
	}
	slices.Sort(engines)
	engineIdx := make(map[string]int, len(engines))
	for i, e := range engines {
		engineIdx[e] = i
	}

	var buf bytes.Buffer
	fmt.Fprintf(&buf, `<?xml version="1.0" encoding="UTF-8"?>`+"\n")
	fmt.Fprintf(&buf, `<svg xmlns="http://www.w3.org/2000/svg" width="%.0f" height="%.0f" viewBox="0 0 %.0f %.0f" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif">`+"\n", width, height, width, height)
	fmt.Fprintf(&buf, `<rect x="0" y="0" width="%.0f" height="%.0f" fill="#ffffff"/>`+"\n", width, height)

	if strings.TrimSpace(title) == "" {
		title = "Pareto Frontier (" + string(proj) + ")"
	}
	fmt.Fprintf(&buf, `<text x="%.1f" y="28" text-anchor="middle" font-size="16" font-weight="600" fill="#111827">%s</text>`+"\n", left+plotW/2, xmlEscape(title))
	fmt.Fprintf(&buf, `<text x="%.1f" y="47" text-anchor="middle" font-size="11" fill="#4b5563">%s</text>`+"\n", left+plotW/2, xmlEscape(subtitle))

	// Plot frame.
	fmt.Fprintf(&buf, `<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="#f9fafb" stroke="#d1d5db" stroke-width="1"/>`+"\n", left, top, plotW, plotH)

	if len(analysis.SLOFeasible) == 0 {
		fmt.Fprintf(&buf, `<text x="%.1f" y="%.1f" text-anchor="middle" font-size="13" fill="#6b7280">No SLO-feasible valid points</text>`+"\n", left+plotW/2, top+plotH/2)
		fmt.Fprintf(&buf, `</svg>`+"\n")
		_, err := w.Write(buf.Bytes())
		return err
	}

	minX, maxX := math.Inf(1), math.Inf(-1)
	minY, maxY := math.Inf(1), math.Inf(-1)
	for _, p := range analysis.SLOFeasible {
		x, y := getX(p), getY(p)
		if x < minX {
			minX = x
		}
		if x > maxX {
			maxX = x
		}
		if y < minY {
			minY = y
		}
		if y > maxY {
			maxY = y
		}
	}
	xLo, xHi := padRange(minX, maxX)
	yLo, yHi := padRange(minY, maxY)

	sx := func(x float64) float64 {
		return left + ((x-xLo)/(xHi-xLo))*plotW
	}
	sy := func(y float64) float64 {
		return top + plotH - ((y-yLo)/(yHi-yLo))*plotH
	}

	// Gridlines & ticks (5 intervals).
	const ticks = 5
	for i := 0; i <= ticks; i++ {
		frac := float64(i) / float64(ticks)
		xv := xLo + frac*(xHi-xLo)
		xp := sx(xv)
		fmt.Fprintf(&buf, `<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f" stroke="#e5e7eb" stroke-width="1"/>`+"\n", xp, top, xp, top+plotH)
		fmt.Fprintf(&buf, `<text x="%.2f" y="%.2f" text-anchor="middle" font-size="11" fill="#374151">%s</text>`+"\n", xp, top+plotH+18, formatTick(xv))

		yv := yLo + frac*(yHi-yLo)
		yp := sy(yv)
		fmt.Fprintf(&buf, `<line x1="%.2f" y1="%.2f" x2="%.2f" y2="%.2f" stroke="#e5e7eb" stroke-width="1"/>`+"\n", left, yp, left+plotW, yp)
		fmt.Fprintf(&buf, `<text x="%.2f" y="%.2f" text-anchor="end" font-size="11" fill="#374151">%s</text>`+"\n", left-8, yp+4, formatTick(yv))
	}

	// Axis labels.
	fmt.Fprintf(&buf, `<text x="%.1f" y="%.1f" text-anchor="middle" font-size="12" font-weight="600" fill="#111827">%s</text>`+"\n", left+plotW/2, height-16, xmlEscape(xLabel))
	fmt.Fprintf(&buf, `<text x="22" y="%.1f" text-anchor="middle" font-size="12" font-weight="600" fill="#111827" transform="rotate(-90 22 %.1f)">%s</text>`+"\n", top+plotH/2, top+plotH/2, xmlEscape(yLabel))

	// Pareto frontier polyline.
	if len(frontier) >= 2 {
		var pts strings.Builder
		for i, p := range frontier {
			if i > 0 {
				pts.WriteByte(' ')
			}
			fmt.Fprintf(&pts, "%.2f,%.2f", sx(getX(p)), sy(getY(p)))
		}
		fmt.Fprintf(&buf, `<polyline points="%s" fill="none" stroke="#111827" stroke-width="2.2" stroke-dasharray="6,4"/>`+"\n", pts.String())
	}

	// Mark frontier points with halo rings.
	frontierSet := make(map[pointKey]bool, len(frontier))
	for _, p := range frontier {
		frontierSet[makePointKey(p)] = true
		cx, cy := sx(getX(p)), sy(getY(p))
		fmt.Fprintf(&buf, `<circle cx="%.2f" cy="%.2f" r="9.5" fill="none" stroke="#111827" stroke-width="1.5" opacity="0.85"/>`+"\n", cx, cy)
	}

	// Plot all SLO-feasible points.
	for _, p := range analysis.SLOFeasible {
		idx := engineIdx[p.Engine]
		color := enginePalette[idx%len(enginePalette)]
		cx, cy := sx(getX(p)), sy(getY(p))
		tip := fmt.Sprintf("%s c=%d | cost=$%.4f/1M | ttft_p99=%.1fms | out=%.1f tok/s | %s",
			p.Engine, p.Concurrency, p.CostPer1MTokUSD, p.TTFTP99MS, p.OutputTokPerS, p.EvidenceLabel)
		writeMarker(&buf, idx%4, cx, cy, 5.5, color, tip)
		if frontierSet[makePointKey(p)] {
			fmt.Fprintf(&buf, `<text x="%.2f" y="%.2f" font-size="10" fill="#111827">c=%d</text>`+"\n", cx+11, cy-7, p.Concurrency)
		}
	}

	// Legend on right side.
	legX := left + plotW + 18
	legY := top + 14
	fmt.Fprintf(&buf, `<text x="%.1f" y="%.1f" font-size="12" font-weight="600" fill="#111827">Engines</text>`+"\n", legX, legY)
	for i, eng := range engines {
		y := legY + 22 + float64(i)*22
		color := enginePalette[i%len(enginePalette)]
		writeMarker(&buf, i%4, legX+6, y-4, 5.0, color, eng)
		fmt.Fprintf(&buf, `<text x="%.1f" y="%.1f" font-size="11" fill="#111827">%s</text>`+"\n", legX+18, y, xmlEscape(eng))
	}

	fy := legY + 28 + float64(len(engines))*22
	fmt.Fprintf(&buf, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#111827" stroke-width="2.2" stroke-dasharray="5,3"/>`+"\n", legX, fy-4, legX+22, fy-4)
	fmt.Fprintf(&buf, `<text x="%.1f" y="%.1f" font-size="11" fill="#111827">Pareto frontier</text>`+"\n", legX+28, fy)

	if len(analysis.RejectedPoints) > 0 {
		fmt.Fprintf(&buf, `<text x="%.1f" y="%.1f" font-size="10" fill="#b91c1c">Excluded: %d invalid/contended</text>`+"\n", legX, fy+22, len(analysis.RejectedPoints))
	}

	fmt.Fprintf(&buf, `</svg>`+"\n")
	_, err := w.Write(buf.Bytes())
	return err
}

// WriteMarkdown renders a deterministic Markdown teardown report covering the
// sealed plan metadata, validity warnings, hypothesis verdicts, 3D Pareto
// frontier, all valid operating points, and rejected/contended points.
func WriteMarkdown(w io.Writer, report Report) error {
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "# %s\n\n", report.Plan.Title)
	fmt.Fprintf(&buf, "> Local-only benchmark teardown artifact. Verify evidence labels before citing.\n\n")

	fmt.Fprintf(&buf, "## Campaign Metadata\n\n")
	fmt.Fprintf(&buf, "- **Model**: `%s`\n", report.Plan.Model)
	fmt.Fprintf(&buf, "- **DType**: `%s`\n", report.Plan.DType)
	fmt.Fprintf(&buf, "- **GPU**: `%s`\n", report.Plan.GPU)
	fmt.Fprintf(&buf, "- **Workload SHA-256**: `%s`\n", report.Plan.WorkloadHash)
	fmt.Fprintf(&buf, "- **Hardware Rate**: %dx `%s` @ `$%.2f/hr` (source: `%s`)",
		report.Plan.Rate.GPUCount, report.Plan.Rate.SKU, report.Plan.Rate.HourlyUSD, report.Plan.Rate.RateSource)
	if report.Plan.Rate.TDPWatts > 0 {
		fmt.Fprintf(&buf, ", TDP `%.0fW`", report.Plan.Rate.TDPWatts)
	}
	fmt.Fprintln(&buf)
	if report.Plan.SLO != nil {
		fmt.Fprintf(&buf, "- **SLO**: max TTFT p99 `%.1f ms`, max TPOT p99 `%.1f ms`, min output `%.1f tok/s`\n",
			report.Plan.SLO.MaxTTFTP99MS, report.Plan.SLO.MaxTPOTP99MS, report.Plan.SLO.MinOutputTokPerS)
	}
	fmt.Fprintf(&buf, "- **Plan SHA-256**: `%s`\n", report.Plan.PlanSHA256)
	fmt.Fprintf(&buf, "- **Campaign Valid**: `%v`\n\n", report.CampaignValid)

	if len(report.ComparabilityErrors) > 0 || len(report.ContentionErrors) > 0 {
		fmt.Fprintf(&buf, "## Validity Warnings\n\n")
		for _, e := range report.ComparabilityErrors {
			fmt.Fprintf(&buf, "- **Comparability**: %s\n", e)
		}
		for _, e := range report.ContentionErrors {
			fmt.Fprintf(&buf, "- **Contention**: %s\n", e)
		}
		fmt.Fprintln(&buf)
	}

	fmt.Fprintf(&buf, "## Preregistered Hypothesis Verdicts\n\n")
	fmt.Fprintf(&buf, "| ID | Claim | Arms (A vs B) | Metric | Direction | Min Ratio | Value A | Value B | Observed | Verdict | Reason |\n")
	fmt.Fprintf(&buf, "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |\n")
	for _, r := range report.Results {
		valA, valB, obs := "-", "-", "-"
		if r.PointA != nil && r.PointB != nil {
			valA = fmt.Sprintf("%.4g", r.ValueA)
			valB = fmt.Sprintf("%.4g", r.ValueB)
			obs = fmt.Sprintf("%.3fx", r.ObservedRatio)
		}
		fmt.Fprintf(&buf, "| %s | %s | `%s` vs `%s` | `%s` | `%s` | %.2fx | %s | %s | %s | **%s** | %s |\n",
			mdCell(r.Hypothesis.ID),
			mdCell(r.Hypothesis.Claim),
			mdCell(r.Hypothesis.EngineA),
			mdCell(r.Hypothesis.EngineB),
			mdCell(r.Hypothesis.Metric),
			mdCell(r.Hypothesis.Direction),
			r.Hypothesis.MinRatio,
			valA, valB, obs,
			r.Verdict,
			mdCell(r.Reason),
		)
	}
	fmt.Fprintln(&buf)

	fmt.Fprintf(&buf, "## 3D Pareto Frontier (Cost vs TTFT p99 vs Throughput)\n\n")
	if len(report.Analysis.Frontier3D) == 0 {
		fmt.Fprintf(&buf, "_No SLO-feasible valid operating points._\n\n")
	} else {
		fmt.Fprintf(&buf, "| Engine | Config | Concurrency | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p99 (ms) | Output (tok/s) | Cost ($/1M tok) | Evidence |\n")
		fmt.Fprintf(&buf, "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |\n")
		for _, p := range report.Analysis.Frontier3D {
			fmt.Fprintf(&buf, "| %s | %s | %d | %.2f | %.2f | %.2f | %.1f | %.4f | `%s` |\n",
				mdCell(p.Engine), mdCell(p.ConfigLabel), p.Concurrency,
				p.TTFTP50MS, p.TTFTP99MS, p.TPOTP99MS, p.OutputTokPerS, p.CostPer1MTokUSD,
				mdCell(p.EvidenceLabel))
		}
		fmt.Fprintln(&buf)
	}

	fmt.Fprintf(&buf, "## All Valid Operating Points\n\n")
	if len(report.Analysis.ValidPoints) == 0 {
		fmt.Fprintf(&buf, "_No valid operating points._\n\n")
	} else {
		frontier3D := make(map[pointKey]bool, len(report.Analysis.Frontier3D))
		for _, p := range report.Analysis.Frontier3D {
			frontier3D[makePointKey(p)] = true
		}
		feasible := make(map[pointKey]bool, len(report.Analysis.SLOFeasible))
		for _, p := range report.Analysis.SLOFeasible {
			feasible[makePointKey(p)] = true
		}
		fmt.Fprintf(&buf, "| Engine | Config | Concurrency | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p99 (ms) | Output (tok/s) | Cost ($/1M tok) | SLO | Frontier | Evidence |\n")
		fmt.Fprintf(&buf, "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |\n")
		for _, p := range report.Analysis.ValidPoints {
			k := makePointKey(p)
			sloMark := "no"
			if feasible[k] {
				sloMark = "yes"
			}
			frontMark := "no"
			if frontier3D[k] {
				frontMark = "yes"
			}
			fmt.Fprintf(&buf, "| %s | %s | %d | %.2f | %.2f | %.2f | %.1f | %.4f | %s | %s | `%s` |\n",
				mdCell(p.Engine), mdCell(p.ConfigLabel), p.Concurrency,
				p.TTFTP50MS, p.TTFTP99MS, p.TPOTP99MS, p.OutputTokPerS, p.CostPer1MTokUSD,
				sloMark, frontMark, mdCell(p.EvidenceLabel))
		}
		fmt.Fprintln(&buf)
	}

	if len(report.Analysis.RejectedPoints) > 0 {
		fmt.Fprintf(&buf, "## Rejected / Contended Points\n\n")
		fmt.Fprintf(&buf, "| Engine | Concurrency | Contended | Evidence | Reason |\n")
		fmt.Fprintf(&buf, "| --- | ---: | --- | --- | --- |\n")
		for _, p := range report.Analysis.RejectedPoints {
			fmt.Fprintf(&buf, "| %s | %d | %v | `%s` | %s |\n",
				mdCell(p.Engine), p.Concurrency, p.Contended, mdCell(p.EvidenceLabel), mdCell(p.InvalidReason))
		}
		fmt.Fprintln(&buf)
	}

	_, err := w.Write(buf.Bytes())
	return err
}

// WriteJSON writes report as deterministic indented JSON followed by a newline.
func WriteJSON(w io.Writer, report Report) error {
	b, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return fmt.Errorf("write json: %w", err)
	}
	b = append(b, '\n')
	_, err = w.Write(b)
	return err
}

type pointKey struct {
	engine string
	config string
	conc   int
	cost   uint64
	ttft   uint64
	thru   uint64
}

func makePointKey(p Point) pointKey {
	return pointKey{
		engine: p.Engine,
		config: p.ConfigLabel,
		conc:   p.Concurrency,
		cost:   math.Float64bits(p.CostPer1MTokUSD),
		ttft:   math.Float64bits(p.TTFTP99MS),
		thru:   math.Float64bits(p.OutputTokPerS),
	}
}

func padRange(lo, hi float64) (float64, float64) {
	if lo == hi {
		delta := math.Abs(lo) * 0.15
		if delta == 0 {
			delta = 1
		}
		return math.Max(0, lo-delta), hi + delta
	}
	pad := (hi - lo) * 0.10
	outLo := lo - pad
	if lo >= 0 && outLo < 0 {
		outLo = 0
	}
	return outLo, hi + pad
}

func formatTick(v float64) string {
	av := math.Abs(v)
	switch {
	case av >= 1000:
		return fmt.Sprintf("%.0f", v)
	case av >= 10:
		return fmt.Sprintf("%.1f", v)
	case av >= 1:
		return fmt.Sprintf("%.2f", v)
	default:
		return fmt.Sprintf("%.3f", v)
	}
}

func writeMarker(buf *bytes.Buffer, shape int, cx, cy, r float64, color, tip string) {
	escapedTip := xmlEscape(tip)
	switch shape {
	case 0: // circle
		fmt.Fprintf(buf, `<circle cx="%.2f" cy="%.2f" r="%.2f" fill="%s" stroke="#ffffff" stroke-width="1"><title>%s</title></circle>`+"\n",
			cx, cy, r, color, escapedTip)
	case 1: // square
		fmt.Fprintf(buf, `<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s" stroke="#ffffff" stroke-width="1"><title>%s</title></rect>`+"\n",
			cx-r, cy-r, 2*r, 2*r, color, escapedTip)
	case 2: // triangle
		fmt.Fprintf(buf, `<polygon points="%.2f,%.2f %.2f,%.2f %.2f,%.2f" fill="%s" stroke="#ffffff" stroke-width="1"><title>%s</title></polygon>`+"\n",
			cx, cy-r*1.2, cx-r*1.1, cy+r*0.9, cx+r*1.1, cy+r*0.9, color, escapedTip)
	default: // diamond
		fmt.Fprintf(buf, `<polygon points="%.2f,%.2f %.2f,%.2f %.2f,%.2f %.2f,%.2f" fill="%s" stroke="#ffffff" stroke-width="1"><title>%s</title></polygon>`+"\n",
			cx, cy-r*1.2, cx+r*1.2, cy, cx, cy+r*1.2, cx-r*1.2, cy, color, escapedTip)
	}
}

func xmlEscape(s string) string {
	var buf bytes.Buffer
	_ = xml.EscapeText(&buf, []byte(s))
	return buf.String()
}

func mdCell(s string) string {
	s = strings.ReplaceAll(s, "|", `\|`)
	s = strings.ReplaceAll(s, "\n", " ")
	return s
}
