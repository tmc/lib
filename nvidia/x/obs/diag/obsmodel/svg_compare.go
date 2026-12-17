// Copyright 2026 The Authors. All rights reserved.

package obsmodel

import (
	"bytes"
	"fmt"
	"html"
	"io"
	"math"

	"github.com/tmc/lib/nvidia/internal/cudareport"
)

// ArmSeries groups evaluated phases for one implementation arm (for example
// "Go" vs "PyTorch") on a multi-arm roofline plot.
type ArmSeries struct {
	Name   string
	Color  string
	Phases []PhaseSOL
}

// PhaseHint attaches a static-to-dynamic kernel diagnostic (for example a
// sasslint finding correlated with CUPTI PC-sampling stalls) to one phase in
// an HTML roofline report.
type PhaseHint struct {
	Kernel      string  `json:"kernel,omitempty"`
	RuleID      string  `json:"rule_id"`
	Severity    string  `json:"severity,omitempty"`
	StallReason string  `json:"stall_reason,omitempty"`
	StallPct    float64 `json:"stall_pct,omitempty"`
	Summary     string  `json:"summary"`
	Suggestion  string  `json:"suggestion"`
}

func phaseAchievedGBps(ph PhaseSOL) float64 {
	if ph.AchievedAlgGBps > 0 {
		return ph.AchievedAlgGBps
	}
	if ph.MeasuredMs > 0 {
		b := ph.AlgBytes
		if b <= 0 {
			b = ph.MinBytes
		}
		if b > 0 {
			return b / (ph.MeasuredMs * 1e6)
		}
	}
	return 0
}

func ceilingSecondaryBWs(c Ceiling) (triadGBps, copyGBps, l2GBps float64) {
	copyGBps = c.DRAMCopyGBps
	l2GBps = c.L2BandwidthGBps
	if c.DeviceRecord != nil {
		if c.DeviceRecord.DRAMTriad.Value > 0 {
			triadGBps = c.DeviceRecord.DRAMTriad.Value
		}
		if copyGBps <= 0 && c.DeviceRecord.DRAMCopy.Value > 0 {
			copyGBps = c.DeviceRecord.DRAMCopy.Value
		}
		if l2GBps <= 0 && c.DeviceRecord.L2Read.Value > 0 {
			l2GBps = c.DeviceRecord.L2Read.Value
		}
	}
	return triadGBps, copyGBps, l2GBps
}

// placePointLabel chooses an (x, y, text-anchor) placement for a phase label so
// that right-edge points flip left and never clip past width.
func placePointLabel(cx, cy float64, label string, padL, padT, plotH, width float64) (x, y float64, anchor string) {
	const (
		charW       = 6.2
		rightMargin = 8.0
	)
	estW := float64(len(label)) * charW
	x = cx + 8
	anchor = "start"
	if x+estW > width-rightMargin {
		x = cx - 8
		anchor = "end"
		if x-estW < padL+4 {
			x = width - rightMargin
		}
	}
	y = cy - 6
	if y < padT+14 {
		y = cy + 14
	}
	if y > padT+plotH-4 {
		y = padT + plotH - 4
	}
	return x, y, anchor
}

// RenderStepRooflineSVG renders a standalone log-log SVG roofline chart showing
// m's measured memory slope (plus optional DRAM triad/copy and L2 secondary
// slopes) and compute plateau for precision p, with one point per phase across
// arms (plotting MinIntensity as a solid circle and, when AlgBytes > MinBytes,
// AlgIntensity as a hollow circle linked by a dashed line to make traffic
// inflation visible).
func RenderStepRooflineSVG(w io.Writer, title string, m *Model, p Precision, arms []ArmSeries) error {
	if m == nil {
		return fmt.Errorf("cudaroofline: nil model")
	}
	if p == "" {
		p = FP32
	}
	peakTFLOPS, _, err := m.PeakTFLOPSFor(p)
	if err != nil {
		return err
	}
	bwGBps := m.Ceiling.PeakMemoryGBps
	if bwGBps <= 0 {
		return fmt.Errorf("cudaroofline: PeakMemoryGBps must be positive")
	}
	ridge := (peakTFLOPS * 1000.0) / bwGBps
	triadGBps, copyGBps, l2GBps := ceilingSecondaryBWs(m.Ceiling)

	const (
		width  = 920.0
		height = 540.0
		padL   = 80.0
		padR   = 40.0
		padT   = 60.0
		padB   = 75.0
	)
	plotW := width - padL - padR
	plotH := height - padT - padB

	minXLog, maxXLog := -1.0, 4.5 // 0.1 .. ~31600 FLOP/B
	minYLog, maxYLog := -1.0, math.Ceil(math.Log10(peakTFLOPS*2.0))
	if maxYLog < 2.0 {
		maxYLog = 2.0
	}

	mapX := func(ai float64) float64 {
		if ai <= 0 {
			return padL
		}
		lx := math.Log10(ai)
		if lx < minXLog {
			lx = minXLog
		}
		if lx > maxXLog {
			lx = maxXLog
		}
		return padL + (lx-minXLog)/(maxXLog-minXLog)*plotW
	}
	mapY := func(tf float64) float64 {
		if tf <= 0 {
			return padT + plotH
		}
		ly := math.Log10(tf)
		if ly < minYLog {
			ly = minYLog
		}
		if ly > maxYLog {
			ly = maxYLog
		}
		return padT + plotH - (ly-minYLog)/(maxYLog-minYLog)*plotH
	}

	var b bytes.Buffer
	fmt.Fprintf(&b, `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %.0f %.0f" width="%.0f" height="%.0f" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">`, width, height, width, height)
	b.WriteString("\n")
	fmt.Fprintf(&b, `<rect width="%.0f" height="%.0f" fill="#ffffff"/>`, width, height)
	b.WriteString("\n")

	if title == "" {
		title = fmt.Sprintf("Roofline — %s (%s, %s)", m.Ceiling.Device, m.Ceiling.Architecture, p)
	}
	fmt.Fprintf(&b, `<text x="%.0f" y="30" font-size="16" font-weight="bold" fill="#111827">%s</text>`, padL, html.EscapeString(title))
	subtitle := fmt.Sprintf("Peak %s: %.2f TFLOP/s | DRAM BW: %.2f GB/s", string(p), peakTFLOPS, bwGBps)
	if triadGBps > 0 {
		subtitle += fmt.Sprintf(" | Triad: %.2f GB/s", triadGBps)
	}
	if copyGBps > 0 {
		subtitle += fmt.Sprintf(" | Copy: %.2f GB/s", copyGBps)
	}
	if l2GBps > 0 {
		subtitle += fmt.Sprintf(" | L2: %.1f GB/s", l2GBps)
	}
	subtitle += fmt.Sprintf(" | Ridge: %.1f FLOP/B", ridge)
	fmt.Fprintf(&b, `<text x="%.0f" y="48" font-size="11" fill="#4b5563">%s</text>`, padL, html.EscapeString(subtitle))

	// Gridlines
	for lx := int(math.Ceil(minXLog)); lx <= int(math.Floor(maxXLog)); lx++ {
		v := math.Pow10(lx)
		x := mapX(v)
		fmt.Fprintf(&b, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#e5e7eb" stroke-width="1"/>`, x, padT, x, padT+plotH)
		fmt.Fprintf(&b, `<text x="%.1f" y="%.1f" text-anchor="middle" font-size="10" fill="#6b7280">10^%d</text>`, x, padT+plotH+18, lx)
	}
	for ly := int(math.Ceil(minYLog)); ly <= int(math.Floor(maxYLog)); ly++ {
		v := math.Pow10(ly)
		y := mapY(v)
		fmt.Fprintf(&b, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#e5e7eb" stroke-width="1"/>`, padL, y, padL+plotW, y)
		fmt.Fprintf(&b, `<text x="%.1f" y="%.1f" text-anchor="end" font-size="10" fill="#6b7280">10^%d</text>`, padL-8, y+4, ly)
	}

	// Axes
	fmt.Fprintf(&b, `<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="none" stroke="#9ca3af" stroke-width="1.2"/>`, padL, padT, plotW, plotH)
	fmt.Fprintf(&b, `<text x="%.1f" y="%.1f" text-anchor="middle" font-size="12" fill="#111827">Arithmetic Intensity (FLOP / Byte)</text>`, padL+plotW/2, height-22)
	fmt.Fprintf(&b, `<text x="22" y="%.1f" text-anchor="middle" font-size="12" fill="#111827" transform="rotate(-90 22 %.1f)">Throughput (TFLOP/s)</text>`, padT+plotH/2, padT+plotH/2)

	xMinAI := math.Pow(10, minXLog)
	minY := math.Pow(10, minYLog)
	xMaxAI := math.Pow(10, maxXLog)

	// Secondary memory roof slopes (L2, DRAM triad, DRAM copy) when populated.
	drawSecondarySlope := func(slopeGBps float64, stroke, dash string, strokeW float64, label string, labelFrac, dy float64) {
		if slopeGBps <= 0 {
			return
		}
		sRidge := (peakTFLOPS * 1000.0) / slopeGBps
		startX := math.Max(xMinAI, minY/(slopeGBps/1000.0))
		if startX >= sRidge {
			return
		}
		startY := startX * (slopeGBps / 1000.0)
		x1, y1 := mapX(startX), mapY(startY)
		x2, y2 := mapX(sRidge), mapY(peakTFLOPS)
		fmt.Fprintf(&b, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-dasharray="%s" stroke-width="%.1f"><title>%s</title></line>`,
			x1, y1, x2, y2, stroke, dash, strokeW, html.EscapeString(label))
		lx := x1 + (x2-x1)*labelFrac
		ly := y1 + (y2-y1)*labelFrac + dy
		fmt.Fprintf(&b, `<text x="%.1f" y="%.1f" font-size="9" fill="%s">%s</text>`, lx, ly, stroke, html.EscapeString(label))
	}
	if l2GBps > bwGBps*1.05 {
		drawSecondarySlope(l2GBps, "#0891b2", "6,3", 1.6, fmt.Sprintf("L2 %.1f GB/s", l2GBps), 0.55, -6)
	}
	if triadGBps > 0 && math.Abs(triadGBps-bwGBps) > 1.0 {
		drawSecondarySlope(triadGBps, "#64748b", "5,3", 1.4, fmt.Sprintf("Triad %.1f GB/s", triadGBps), 0.28, 12)
	}
	if copyGBps > 0 && math.Abs(copyGBps-bwGBps) > 1.0 && math.Abs(copyGBps-triadGBps) > 1.0 {
		drawSecondarySlope(copyGBps, "#94a3b8", "2,3", 1.2, fmt.Sprintf("Copy %.1f GB/s", copyGBps), 0.14, 24)
	}

	// Primary roofline curve: memory slope up to ridge, then compute plateau.
	primStartX := math.Max(xMinAI, minY/(bwGBps/1000.0))
	primStartY := primStartX * (bwGBps / 1000.0)
	fmt.Fprintf(&b, `<polyline fill="none" stroke="#111827" stroke-width="2.5" points="%.1f,%.1f %.1f,%.1f %.1f,%.1f"/>`,
		mapX(primStartX), mapY(primStartY), mapX(ridge), mapY(peakTFLOPS), mapX(xMaxAI), mapY(peakTFLOPS))
	fmt.Fprintf(&b, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#9ca3af" stroke-dasharray="4,4" stroke-width="1"/>`,
		mapX(ridge), mapY(peakTFLOPS), mapX(ridge), padT+plotH)

	palette := []string{"#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706"}
	for ai, arm := range arms {
		col := arm.Color
		if col == "" {
			col = palette[ai%len(palette)]
		}
		// Legend entry
		lx := padL + 14 + float64(ai)*170
		ly := padT + 18
		fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="5" fill="%s"/>`, lx, ly, col)
		fmt.Fprintf(&b, `<text x="%.1f" y="%.1f" font-size="11" fill="#111827">%s</text>`, lx+10, ly+4, html.EscapeString(arm.Name))

		for _, ph := range arm.Phases {
			if ph.AchievedTFLOPS <= 0 || ph.MinIntensity <= 0 {
				continue
			}
			cx := mapX(ph.MinIntensity)
			cy := mapY(ph.AchievedTFLOPS)
			achGBps := phaseAchievedGBps(ph)
			pctDRAM := 100.0 * achGBps / bwGBps
			bwNote := fmt.Sprintf("%.1f%% DRAM BW", pctDRAM)
			if triadGBps > 0 {
				bwNote += fmt.Sprintf(" / %.1f%% triad", 100.0*achGBps/triadGBps)
			}
			gapMs := ph.MeasuredMs - ph.SOLMs
			tooltip := fmt.Sprintf("%s (%s, %s peak %.2f TFLOP/s): %.2f TFLOP/s, %.1f GB/s (%s), %.1f ms (%.2fx SOL, gap %+.1f ms)",
				ph.Name, arm.Name, ph.Precision, ph.PeakTFLOPS, ph.AchievedTFLOPS, achGBps, bwNote, ph.MeasuredMs, ph.MeasuredOverSOL, gapMs)

			if ph.AlgIntensity > 0 && ph.AlgBytes > ph.MinBytes*1.01 {
				ax := mapX(ph.AlgIntensity)
				fmt.Fprintf(&b, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-dasharray="3,3" stroke-width="1.2"/>`, ax, cy, cx, cy, col)
				fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="4.5" fill="#ffffff" stroke="%s" stroke-width="1.8"><title>%s (alg AI %.1f FLOP/B)</title></circle>`,
					ax, cy, col, html.EscapeString(tooltip), ph.AlgIntensity)
			}
			fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="5.5" fill="%s" stroke="#ffffff" stroke-width="1.2"><title>%s</title></circle>`,
				cx, cy, col, html.EscapeString(tooltip))
			// The curve uses p, but each ratio uses the phase's own peak.
			name := ph.Name
			if ph.Precision != "" && ph.Precision != p {
				name += " [" + string(ph.Precision) + "]"
			}
			label := fmt.Sprintf("%s (%.2fx)", name, ph.MeasuredOverSOL)
			tx, ty, anchor := placePointLabel(cx, cy, label, padL, padT, plotH, width)
			fmt.Fprintf(&b, `<text x="%.1f" y="%.1f" text-anchor="%s" font-size="10" fill="%s">%s</text>`,
				tx, ty, anchor, col, html.EscapeString(label))
		}
	}

	b.WriteString("</svg>\n")
	_, err = w.Write(b.Bytes())
	return err
}

// RenderStepRooflineHTML writes a standalone HTML report embedding the
// roofline SVG alongside the whole-step SOL, bandwidth, and traffic-inflation
// table.
func RenderStepRooflineHTML(w io.Writer, title string, m *Model, p Precision, rep *StepSOLReport, arms []ArmSeries) error {
	return RenderStepRooflineHTMLWithHints(w, title, m, p, rep, arms, nil)
}

// RenderStepRooflineHTMLWithHints writes a standalone HTML report embedding the
// roofline SVG alongside the whole-step SOL, bandwidth, gap-to-SOL visual bar,
// and optional per-phase SASS-to-stall hint drawers keyed by phase name.
func RenderStepRooflineHTMLWithHints(w io.Writer, title string, m *Model, p Precision, rep *StepSOLReport, arms []ArmSeries, hints map[string][]PhaseHint) error {
	var svg bytes.Buffer
	if err := RenderStepRooflineSVG(&svg, title, m, p, arms); err != nil {
		return err
	}
	if title == "" {
		title = "cudaprof Roofline Report"
	}
	bwGBps := m.Ceiling.PeakMemoryGBps
	triadGBps, _, _ := ceilingSecondaryBWs(m.Ceiling)

	hasHints := false
	for _, list := range hints {
		if len(list) > 0 {
			hasHints = true
			break
		}
	}

	var b bytes.Buffer
	fmt.Fprintf(&b, `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>%s</title>
<style>
.scroll{overflow:auto}
th:first-child,td:first-child{position:sticky;left:0;background:#f3f6fa;min-width:9rem}
.sub{line-height:1.4}
table{border-collapse:collapse;margin-top:18px;font-size:12px}
th,td{border:1px solid #d1d5db;padding:6px 10px;text-align:right;vertical-align:top}
th:first-child,td:first-child{text-align:left}
th{background:#f3f4f6}.warn{color:#b91c1c;font-weight:bold}
.bw-sat{color:#0f766e;font-weight:bold}.sub{color:#6b7280;font-size:10px;font-weight:normal}
.gap-cell{display:flex;flex-direction:column;align-items:flex-end;gap:3px;min-width:92px}
.bar-track{width:88px;height:6px;background:#e5e7eb;border-radius:3px;overflow:hidden}
.bar-fill{height:100%%;background:#2563eb;border-radius:3px}
.hint-cell{text-align:left;max-width:340px}
.hint-badge{display:inline-block;padding:1px 6px;border-radius:3px;font-size:10px;font-weight:bold;background:#fef3c7;color:#92400e;border:1px solid #f59e0b}
.hint-badge.sev-error{background:#fee2e2;color:#991b1b;border-color:#ef4444}
.hint-badge.sev-info{background:#e0f2fe;color:#075985;border-color:#0284c7}
details.hint-drawer summary{cursor:pointer;list-style:none}
details.hint-drawer ul{margin:6px 0 0 0;padding-left:16px;text-align:left;font-size:11px}
details.hint-drawer li{margin-bottom:4px}%s</style></head><body>
<div class="report-head"><strong>cudaprof</strong><span>Roofline</span></div>
<h1>%s</h1>
<div class="scroll" tabindex="0" aria-label="Roofline chart">%s</div>
`, html.EscapeString(title), cudareport.CSS, html.EscapeString(title), svg.String())

	if rep != nil {
		maxGapMs := 0.0
		for _, ph := range rep.Ranked {
			if g := ph.MeasuredMs - ph.SOLMs; g > maxGapMs {
				maxGapMs = g
			}
		}
		fmt.Fprintf(&b, `<p><strong>Step Wall:</strong> %.2f ms | <strong>Step SOL:</strong> %.2f ms | <strong>Gap to SOL:</strong> %.2f ms | <strong>Measured / SOL:</strong> %.2fx | <strong>Residual:</strong> %.2f ms</p>`,
			rep.WallMs, rep.StepSOLMs, rep.WallMs-rep.StepSOLMs, rep.StepMeasuredOverSOL, rep.ResidualMs)
		b.WriteString(`<div class="scroll" tabindex="0" aria-label="Phase measurements"><table><thead><tr><th>Phase</th><th>Precision</th><th>Min Bytes (GB)</th><th>Alg Bytes (GB)</th><th>Inflation</th><th>SOL (ms)</th><th>Measured (ms)</th><th>Meas/SOL</th><th>Gap to SOL (ms)</th><th>Achieved TF/s</th><th>Achieved GB/s</th><th>% Peak DRAM BW</th><th>Limiter</th><th>Recoverable (ms)</th>`)
		if hasHints {
			b.WriteString(`<th>SASS Hints</th>`)
		}
		b.WriteString(`</tr></thead><tbody>`)
		for _, ph := range rep.Ranked {
			cls := ""
			if ph.AboveCeiling {
				cls = ` class="warn"`
			}
			gapMs := ph.MeasuredMs - ph.SOLMs
			barPct := 0.0
			if maxGapMs > 0 && gapMs > 0 {
				barPct = 100.0 * gapMs / maxGapMs
			}
			achGBps := phaseAchievedGBps(ph)
			pctDRAM := 0.0
			if bwGBps > 0 {
				pctDRAM = 100.0 * achGBps / bwGBps
			}
			bwCell := fmt.Sprintf("%.1f%%", pctDRAM)
			bwCls := ""
			if pctDRAM >= 75.0 {
				bwCls = ` class="bw-sat"`
			}
			if triadGBps > 0 {
				pctTriad := 100.0 * achGBps / triadGBps
				if pctTriad >= 75.0 {
					bwCls = ` class="bw-sat"`
				}
				bwCell = fmt.Sprintf(`%.1f%% <span class="sub">(%.1f%% triad)</span>`, pctDRAM, pctTriad)
			}

			fmt.Fprintf(&b, `<tr%s><td>%s</td><td>%s</td><td>%.2f</td><td>%.2f</td><td>%.1fx</td><td>%.2f</td><td>%.2f</td><td>%.2fx</td><td><div class="gap-cell"><span>%.2f</span><div class="bar-track"><div class="bar-fill" style="width:%.1f%%"></div></div></div></td><td>%.2f</td><td>%.1f</td><td%s>%s</td><td>%s</td><td>%.2f</td>`,
				cls, html.EscapeString(ph.Name), html.EscapeString(string(ph.Precision)), ph.MinBytes/1e9, ph.AlgBytes/1e9, ph.TrafficInflation,
				ph.SOLMs, ph.MeasuredMs, ph.MeasuredOverSOL, gapMs, barPct,
				ph.AchievedTFLOPS, achGBps, bwCls, bwCell, html.EscapeString(string(ph.Limiter)), ph.RecoverableMs)
			if hasHints {
				phHints := hints[ph.Name]
				if len(phHints) == 0 {
					b.WriteString(`<td class="hint-cell">-</td>`)
				} else {
					topSev := phHints[0].Severity
					for _, h := range phHints {
						if h.Severity == "error" {
							topSev = "error"
							break
						}
					}
					sevCls := ""
					if topSev == "error" || topSev == "info" {
						sevCls = " sev-" + topSev
					}
					fmt.Fprintf(&b, `<td class="hint-cell"><details class="hint-drawer"><summary><span class="hint-badge%s">%d SASS hint(s)</span></summary><ul>`, sevCls, len(phHints))
					for _, h := range phHints {
						stallTag := ""
						if h.StallReason != "" {
							stallTag = fmt.Sprintf(" [%s %.1f%%]", h.StallReason, h.StallPct)
						}
						kernelTag := ""
						if h.Kernel != "" {
							kernelTag = h.Kernel + ": "
						}
						fmt.Fprintf(&b, `<li><strong>%s%s</strong>%s — %s &rarr; <em>%s</em></li>`,
							html.EscapeString(kernelTag), html.EscapeString(h.RuleID), html.EscapeString(stallTag),
							html.EscapeString(h.Summary), html.EscapeString(h.Suggestion))
					}
					b.WriteString(`</ul></details></td>`)
				}
			}
			b.WriteString(`</tr>`)
		}
		if hasHints {
			fmt.Fprintf(&b, `<tr><td><strong>Residual (wall - sum)</strong></td><td>-</td><td>-</td><td>-</td><td>-</td><td><strong>%.2f</strong></td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>`, rep.ResidualMs)
			fmt.Fprintf(&b, `<tr><td><strong>Total Step</strong></td><td>-</td><td>-</td><td>-</td><td><strong>%.2f</strong></td><td><strong>%.2f</strong></td><td><strong>%.2fx</strong></td><td><strong>%.2f</strong></td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>`, rep.StepSOLMs, rep.WallMs, rep.StepMeasuredOverSOL, rep.WallMs-rep.StepSOLMs)
		} else {
			fmt.Fprintf(&b, `<tr><td><strong>Residual (wall - sum)</strong></td><td>-</td><td>-</td><td>-</td><td>-</td><td><strong>%.2f</strong></td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>`, rep.ResidualMs)
			fmt.Fprintf(&b, `<tr><td><strong>Total Step</strong></td><td>-</td><td>-</td><td>-</td><td><strong>%.2f</strong></td><td><strong>%.2f</strong></td><td><strong>%.2fx</strong></td><td><strong>%.2f</strong></td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr>`, rep.StepSOLMs, rep.WallMs, rep.StepMeasuredOverSOL, rep.WallMs-rep.StepSOLMs)
		}
		b.WriteString("</tbody></table></div>")
	}
	b.WriteString("</body></html>\n")
	_, err := w.Write(b.Bytes())
	return err
}
