package overview

import (
	"bytes"
	"fmt"
	"html"
	"html/template"
	"math"
	"strconv"
	"strings"
)

var opColorPalette = map[string]string{
	"gemm_mxfp8":          "#38bdf8",
	"moe_gemm":            "#a78bfa",
	"attention":           "#34d399",
	"attention_ml4":       "#10b981",
	"allreduce":           "#fb7185",
	"staging_copy":        "#f43f5e",
	"moe_route":           "#f59e0b",
	"gemm_bf16":           "#60a5fa",
	"gemm_qkvg":           "#22d3ee",
	"gemm_o":              "#818cf8",
	"rmsnorm":             "#fbbf24",
	"swiglu_act":          "#c084fc",
	"act_quant":           "#f97316",
	"kv_write":            "#2dd4bf",
	"kv_metadata":         "#94a3b8",
	"rope":                "#4ade80",
	"attn_gate":           "#a3e635",
	"sampling":            "#e879f9",
	"spec_decode":         "#f472b6",
	"elementwise":         "#64748b",
	"embedding":           "#cbd5e1",
	"ep_dispatch_combine": "#fb923c",
	"megakernel_decode":   "#06b6d4",
	"graph_pdl_step":      "#0ea5e9",
	"decode":              "#38bdf8",
}

func opColor(op string) string {
	if c, ok := opColorPalette[op]; ok {
		return c
	}
	fallback := []string{"#38bdf8", "#a78bfa", "#34d399", "#f59e0b", "#fb7185", "#22d3ee", "#c084fc", "#f97316"}
	var h uint32
	for i := 0; i < len(op); i++ {
		h = h*31 + uint32(op[i])
	}
	return fallback[int(h)%len(fallback)]
}

func formatIntComma(n int64) string {
	neg := n < 0
	if neg {
		n = -n
	}
	s := strconv.FormatInt(n, 10)
	if len(s) <= 3 {
		if neg {
			return "-" + s
		}
		return s
	}
	var out strings.Builder
	if neg {
		out.WriteByte('-')
	}
	rem := len(s) % 3
	if rem > 0 {
		out.WriteString(s[:rem])
		if len(s) > rem {
			out.WriteByte(',')
		}
	}
	for i := rem; i < len(s); i += 3 {
		if i > rem {
			out.WriteByte(',')
		}
		out.WriteString(s[i : i+3])
	}
	return out.String()
}

func labelOrDefault(name, id, fallback string) string {
	if s := strings.TrimSpace(name); s != "" {
		return s
	}
	if s := strings.TrimSpace(id); s != "" {
		return s
	}
	return fallback
}

func buildCompareStackedBarSVG(base, target ProfileSummary) template.HTML {
	const (
		width   = 860
		barX    = 195
		barW    = 550
		barH    = 30
		row1Y   = 24
		row2Y   = 78
		legendY = 128
	)
	maxUs := math.Max(base.SummedKernelUs, target.SummedKernelUs)
	if maxUs <= 0 {
		maxUs = math.Max(base.StepUs, target.StepUs)
	}
	if maxUs <= 0 {
		maxUs = 1
	}

	legendOps := make([]string, 0, 10)
	seen := make(map[string]struct{})
	addLegend := func(ops []OpBreakdown) {
		for _, o := range ops {
			if len(legendOps) >= 10 {
				return
			}
			if _, ok := seen[o.Op]; ok || o.UsPerStep <= 0 {
				continue
			}
			seen[o.Op] = struct{}{}
			legendOps = append(legendOps, o.Op)
		}
	}
	addLegend(base.Ops)
	addLegend(target.Ops)

	legendRows := (len(legendOps) + 4) / 5
	if legendRows < 1 {
		legendRows = 1
	}
	svgH := legendY + legendRows*22 + 12

	var b strings.Builder
	fmt.Fprintf(&b, `<svg viewBox="0 0 %d %d" width="100%%" style="max-height:%dpx;display:block;" role="img" aria-label="Stacked proportional op breakdown">`, width, svgH, svgH+16)
	fmt.Fprintf(&b, `<rect x="0" y="0" width="%d" height="%d" rx="8" fill="#0a101d" stroke="#233047"/>`, width, svgH)

	drawRow := func(y int, label, sub string, ops []OpBreakdown, totalUs float64, badgeColor string) {
		label = truncateRunes(label, 22)
		fmt.Fprintf(&b, `<text x="14" y="%d" fill="#e6edf7" font-size="12" font-weight="600" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">%s</text>`, y+13, html.EscapeString(label))
		fmt.Fprintf(&b, `<text x="14" y="%d" fill="#94a3b8" font-size="10.5" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">%s</text>`, y+27, html.EscapeString(sub))
		fmt.Fprintf(&b, `<rect x="%d" y="%d" width="%d" height="%d" rx="5" fill="#131c2e" stroke="#233047"/>`, barX, y, barW, barH)

		cx := float64(barX)
		for _, o := range ops {
			if o.UsPerStep <= 0 {
				continue
			}
			w := (o.UsPerStep / maxUs) * float64(barW)
			if w < 1.2 {
				w = 1.2
			}
			if cx+w > float64(barX+barW) {
				w = math.Max(0, float64(barX+barW)-cx)
			}
			if w <= 0 {
				continue
			}
			col := opColor(o.Op)
			fmt.Fprintf(&b, `<g><title>%s: %.1f us/step (%.1f%%)</title><rect x="%.1f" y="%d" width="%.1f" height="%d" fill="%s"/>`,
				html.EscapeString(o.Op), o.UsPerStep, o.SharePct, cx, y, w, barH, col)
			if w >= 54 {
				fmt.Fprintf(&b, `<text x="%.1f" y="%d" fill="#06101d" font-size="10" font-weight="700" text-anchor="middle" font-family="ui-monospace,Menlo,monospace">%s</text>`,
					cx+w/2, y+19, html.EscapeString(o.Op))
			}
			b.WriteString(`</g>`)
			cx += w
		}
		fmt.Fprintf(&b, `<text x="%d" y="%d" fill="%s" font-size="12" font-weight="700" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">%.2f ms</text>`,
			barX+barW+12, y+19, badgeColor, totalUs/1000.0)
	}

	baseLabel := labelOrDefault(base.Name, base.ID, "Baseline")
	targetLabel := labelOrDefault(target.Name, target.ID, "Target")
	drawRow(row1Y, baseLabel, fmt.Sprintf("step %.2f ms · sum %.2f ms", base.StepUs/1000.0, base.SummedKernelUs/1000.0), base.Ops, base.SummedKernelUs, "#fb7185")
	drawRow(row2Y, targetLabel, fmt.Sprintf("step %.2f ms · sum %.2f ms", target.StepUs/1000.0, target.SummedKernelUs/1000.0), target.Ops, target.SummedKernelUs, "#34d399")

	for i, op := range legendOps {
		col := i % 5
		row := i / 5
		lx := 14 + col*168
		ly := legendY + row*22
		fmt.Fprintf(&b, `<rect x="%d" y="%d" width="10" height="10" rx="2" fill="%s"/>`, lx, ly, opColor(op))
		fmt.Fprintf(&b, `<text x="%d" y="%d" fill="#cbd5e1" font-size="11" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">%s</text>`, lx+15, ly+9, html.EscapeString(op))
	}

	b.WriteString(`</svg>`)
	return template.HTML(b.String())
}

func truncateRunes(s string, maxRunes int) string {
	if maxRunes <= 0 {
		return ""
	}
	runes := []rune(s)
	if len(runes) <= maxRunes {
		return s
	}
	if maxRunes == 1 {
		return "…"
	}
	return string(runes[:maxRunes-1]) + "…"
}

func buildSingleOpBarSVG(sum ProfileSummary) template.HTML {
	ops := sum.Ops
	if len(ops) > 12 {
		ops = ops[:12]
	}
	const (
		width = 860
		barX  = 170
		barW  = 530
		rowH  = 26
		padY  = 16
	)
	svgH := padY*2 + max(len(ops), 1)*rowH
	maxUs := 0.0
	for _, o := range ops {
		if o.UsPerStep > maxUs {
			maxUs = o.UsPerStep
		}
	}
	if maxUs <= 0 {
		maxUs = 1
	}

	var b strings.Builder
	fmt.Fprintf(&b, `<svg viewBox="0 0 %d %d" width="100%%" style="max-height:%dpx;display:block;" role="img" aria-label="Op class breakdown chart">`, width, svgH, svgH+20)
	fmt.Fprintf(&b, `<rect x="0" y="0" width="%d" height="%d" rx="8" fill="#0a101d" stroke="#233047"/>`, width, svgH)

	if len(ops) == 0 {
		fmt.Fprintf(&b, `<text x="20" y="34" fill="#94a3b8" font-size="12" font-family="ui-monospace,Menlo,monospace">No kernel op samples recorded.</text>`)
	}
	for i, o := range ops {
		y := padY + i*rowH
		w := (o.UsPerStep / maxUs) * float64(barW)
		if w < 2 && o.UsPerStep > 0 {
			w = 2
		}
		fmt.Fprintf(&b, `<text x="14" y="%d" fill="#e6edf7" font-size="11.5" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">%s</text>`, y+15, html.EscapeString(o.Op))
		fmt.Fprintf(&b, `<rect x="%d" y="%d" width="%d" height="16" rx="4" fill="#131c2e"/>`, barX, y+3, barW)
		fmt.Fprintf(&b, `<rect x="%d" y="%d" width="%.1f" height="16" rx="4" fill="%s"><title>%s: %.2f us/step (%.1f%%)</title></rect>`,
			barX, y+3, w, opColor(o.Op), html.EscapeString(o.Op), o.UsPerStep, o.SharePct)
		fmt.Fprintf(&b, `<text x="%d" y="%d" fill="#cbd5e1" font-size="11" font-family="ui-monospace,SFMono-Regular,Menlo,monospace">%.1f µs (%.1f%%)</text>`,
			barX+barW+12, y+15, o.UsPerStep, o.SharePct)
	}
	b.WriteString(`</svg>`)
	return template.HTML(b.String())
}

func buildLaunchModeBarSVG(sum ProfileSummary) template.HTML {
	const (
		width = 860
		svgH  = 54
		barX  = 16
		barW  = 828
	)
	total := sum.GraphedLaunches + sum.EagerLaunches
	gPct, ePct := 0.0, 0.0
	if total > 0 {
		gPct = 100.0 * float64(sum.GraphedLaunches) / float64(total)
		ePct = 100.0 * float64(sum.EagerLaunches) / float64(total)
	}
	gw := float64(barW) * gPct / 100.0
	ew := float64(barW) - gw

	var b strings.Builder
	fmt.Fprintf(&b, `<svg viewBox="0 0 %d %d" width="100%%" style="max-height:64px;display:block;" role="img" aria-label="Graphed vs eager kernel launches">`, width, svgH)
	fmt.Fprintf(&b, `<rect x="0" y="0" width="%d" height="%d" rx="8" fill="#0a101d" stroke="#233047"/>`, width, svgH)
	fmt.Fprintf(&b, `<rect x="%d" y="10" width="%.1f" height="16" rx="3" fill="#10b981"/>`, barX, gw)
	fmt.Fprintf(&b, `<rect x="%.1f" y="10" width="%.1f" height="16" rx="3" fill="#f59e0b"/>`, float64(barX)+gw, math.Max(0, ew))
	fmt.Fprintf(&b, `<text x="%d" y="43" fill="#6ee7b7" font-size="11" font-family="ui-monospace,Menlo,monospace">Graphed: %s (%.1f%%)</text>`,
		barX, formatIntComma(sum.GraphedLaunches), gPct)
	fmt.Fprintf(&b, `<text x="340" y="43" fill="#fcd34d" font-size="11" font-family="ui-monospace,Menlo,monospace">Eager: %s (%.1f%%)</text>`,
		formatIntComma(sum.EagerLaunches), ePct)
	stagingColor := "#6ee7b7"
	if sum.StagingMemcpy > 0 {
		stagingColor = "#fda4af"
	}
	fmt.Fprintf(&b, `<text x="620" y="43" fill="%s" font-size="11" font-family="ui-monospace,Menlo,monospace">Staging memcpy: %s</text>`,
		stagingColor, formatIntComma(sum.StagingMemcpy))
	b.WriteString(`</svg>`)
	return template.HTML(b.String())
}

type compareDeltaViewRow struct {
	OpDelta
	Color     string
	BarWidth  float64
	IsGood    bool
	IsBad     bool
	DeltaText string
	PctText   string
}

type compareHTMLData struct {
	Title          string
	BaselineLabel  string
	TargetLabel    string
	Report         CompareReport
	StackedBarSVG  template.HTML
	DeltaRows      []compareDeltaViewRow
	UnmatchedCnt   int
	BaseStepMs     string
	TargetStepMs   string
	BaseSumMs      string
	TargetSumMs    string
	BaseEagerPct   string
	TargetEagerPct string
	BaseStaging    string
	TargetStaging  string
	BaseLaunches   string
	TargetLaunches string
	OverlapX       string
	TopTarget      []KernelRow
	TopBase        []KernelRow
}

// RenderOverviewHTML renders a self-contained, zero-CDN HTML comparison report
// containing inline SVG stacked proportional op breakdown, per-op delta bars,
// staging memcpy callout, top kernels tables, optional reload history, and
// SHA-256 provenance footer.
func RenderOverviewHTML(report CompareReport) string {
	maxAbsDelta := 1.0
	for _, d := range report.PerOpDeltas {
		if a := math.Abs(d.DeltaUs); a > maxAbsDelta {
			maxAbsDelta = a
		}
	}
	rows := make([]compareDeltaViewRow, 0, len(report.PerOpDeltas))
	for _, d := range report.PerOpDeltas {
		pctText := fmt.Sprintf("%+.1f%%", d.DeltaPct)
		if d.BaselineUs == 0 && d.TargetUs > 0 {
			pctText = "new"
		}
		rows = append(rows, compareDeltaViewRow{
			OpDelta:   d,
			Color:     opColor(d.Op),
			BarWidth:  math.Min(100, math.Abs(d.DeltaUs)/maxAbsDelta*100.0),
			IsGood:    d.DeltaUs < 0,
			IsBad:     d.DeltaUs > 0,
			DeltaText: fmt.Sprintf("%+.1f", d.DeltaUs),
			PctText:   pctText,
		})
	}

	pctOf := func(part, total int64) string {
		if total <= 0 {
			return "0.0%"
		}
		return fmt.Sprintf("%.1f%%", 100.0*float64(part)/float64(total))
	}
	overlap := "—"
	if report.Target.StepUs > 0 && report.Target.SummedKernelUs > 0 {
		overlap = fmt.Sprintf("%.2f×", report.Target.SummedKernelUs/report.Target.StepUs)
	}
	topTarget := report.Target.TopKernels
	if len(topTarget) > 15 {
		topTarget = topTarget[:15]
	}
	topBase := report.Baseline.TopKernels
	if len(topBase) > 15 {
		topBase = topBase[:15]
	}

	baseLabel := labelOrDefault(report.Baseline.Name, report.Baseline.ID, "Baseline")
	targetLabel := labelOrDefault(report.Target.Name, report.Target.ID, "Target")
	title := strings.TrimSpace(report.Title)
	if title == "" {
		title = fmt.Sprintf("cudaprof Overview — %s vs. %s", baseLabel, targetLabel)
	}

	data := compareHTMLData{
		Title:          title,
		BaselineLabel:  baseLabel,
		TargetLabel:    targetLabel,
		Report:         report,
		StackedBarSVG:  buildCompareStackedBarSVG(report.Baseline, report.Target),
		DeltaRows:      rows,
		UnmatchedCnt:   len(report.Baseline.UnmatchedKernels) + len(report.Target.UnmatchedKernels),
		BaseStepMs:     fmt.Sprintf("%.2f ms", report.Baseline.StepUs/1000.0),
		TargetStepMs:   fmt.Sprintf("%.2f ms", report.Target.StepUs/1000.0),
		BaseSumMs:      fmt.Sprintf("%.2f ms", report.Baseline.SummedKernelUs/1000.0),
		TargetSumMs:    fmt.Sprintf("%.2f ms", report.Target.SummedKernelUs/1000.0),
		BaseEagerPct:   pctOf(report.Baseline.EagerLaunches, report.Baseline.TotalLaunches),
		TargetEagerPct: pctOf(report.Target.EagerLaunches, report.Target.TotalLaunches),
		BaseStaging:    formatIntComma(report.Baseline.StagingMemcpy),
		TargetStaging:  formatIntComma(report.Target.StagingMemcpy),
		BaseLaunches:   formatIntComma(report.Baseline.TotalLaunches),
		TargetLaunches: formatIntComma(report.Target.TotalLaunches),
		OverlapX:       overlap,
		TopTarget:      topTarget,
		TopBase:        topBase,
	}

	var buf bytes.Buffer
	_ = compareHTMLTmpl.Execute(&buf, data)
	return buf.String()
}

type singleHTMLData struct {
	Label         string
	Summary       ProfileSummary
	OpBarSVG      template.HTML
	LaunchBarSVG  template.HTML
	StepMs        string
	SumMs         string
	TotalLaunches string
	GraphedStr    string
	EagerStr      string
	StagingStr    string
	UnmatchedCnt  int
}

// RenderSingleHTML renders a self-contained, zero-CDN HTML overview for a single ProfileSummary.
func RenderSingleHTML(sum ProfileSummary) string {
	data := singleHTMLData{
		Label:         labelOrDefault(sum.Name, sum.ID, "Profile"),
		Summary:       sum,
		OpBarSVG:      buildSingleOpBarSVG(sum),
		LaunchBarSVG:  buildLaunchModeBarSVG(sum),
		StepMs:        fmt.Sprintf("%.2f ms", sum.StepUs/1000.0),
		SumMs:         fmt.Sprintf("%.2f ms", sum.SummedKernelUs/1000.0),
		TotalLaunches: formatIntComma(sum.TotalLaunches),
		GraphedStr:    formatIntComma(sum.GraphedLaunches),
		EagerStr:      formatIntComma(sum.EagerLaunches),
		StagingStr:    formatIntComma(sum.StagingMemcpy),
		UnmatchedCnt:  len(sum.UnmatchedKernels),
	}
	var buf bytes.Buffer
	_ = singleHTMLTmpl.Execute(&buf, data)
	return buf.String()
}

const overviewCSS = `
:root {
  --bg: #0b0f17;
  --elev: #111827;
  --panel: #131c2e;
  --input: #0a101d;
  --border: #233047;
  --text: #e6edf7;
  --muted: #94a3b8;
  --dim: #64748b;
  --accent: #38bdf8;
  --green: #10b981;
  --green-bg: rgba(16, 185, 129, 0.14);
  --red: #f43f5e;
  --red-bg: rgba(244, 63, 94, 0.14);
  --amber: #f59e0b;
  --amber-bg: rgba(245, 158, 11, 0.14);
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 13px; line-height: 1.45; }
.wrap { max-width: 1280px; margin: 0 auto; padding: 14px 16px 24px; }
.hdr { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding-bottom: 12px; border-bottom: 1px solid var(--border); margin-bottom: 14px; }
.hdr h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
.sub { color: var(--muted); font-size: 12px; font-family: var(--mono); margin-top: 2px; }
.badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.pill { display: inline-flex; align-items: center; gap: 5px; padding: 3px 9px; border-radius: 999px; font-size: 11.5px; font-family: var(--mono); background: var(--panel); border: 1px solid var(--border); color: var(--muted); }
.pill.green { color: #6ee7b7; border-color: rgba(16,185,129,0.4); background: var(--green-bg); }
.pill.red { color: #fda4af; border-color: rgba(244,63,94,0.4); background: var(--red-bg); }
.pill.amber { color: #fde68a; border-color: rgba(245,158,11,0.4); background: var(--amber-bg); }
.pill.accent { color: #7dd3fc; border-color: rgba(56,189,248,0.4); background: rgba(56,189,248,0.12); }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-bottom: 14px; }
.kpi { background: var(--elev); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; }
.kpi-label { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--dim); font-family: var(--mono); }
.kpi-val { font-size: 19px; font-weight: 700; font-family: var(--mono); margin-top: 3px; }
.kpi-val.good { color: #34d399; }
.kpi-val.warn { color: #fbbf24; }
.kpi-val.bad { color: #fb7185; }
.kpi-sub { font-size: 11px; color: var(--muted); font-family: var(--mono); margin-top: 2px; }
.section { background: var(--elev); border: 1px solid var(--border); border-radius: 9px; padding: 12px 14px; margin-bottom: 14px; }
.section h2 { margin: 0 0 10px; font-size: 13px; font-weight: 600; color: var(--text); display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.callout { padding: 10px 12px; border-radius: 8px; border: 1px solid rgba(245,158,11,0.38); background: var(--amber-bg); color: #fde68a; font-size: 12px; margin-bottom: 14px; font-family: var(--mono); }
.callout.good { border-color: rgba(16,185,129,0.38); background: var(--green-bg); color: #a7f3d0; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th { text-align: left; padding: 7px 8px; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--dim); border-bottom: 1px solid var(--border); background: var(--input); font-family: var(--mono); }
td { padding: 6px 8px; border-bottom: 1px solid rgba(35,48,71,0.6); font-family: var(--mono); vertical-align: middle; }
td.num, th.num { text-align: right; white-space: nowrap; }
.op-dot { display: inline-block; width: 9px; height: 9px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
.d-good { color: #34d399; }
.d-bad { color: #fb7185; }
.bar-track { width: 110px; height: 10px; background: var(--input); border-radius: 4px; overflow: hidden; display: inline-block; vertical-align: middle; }
.bar-fill { height: 100%; border-radius: 4px; }
.bar-fill.good { background: #10b981; }
.bar-fill.bad { background: #f43f5e; }
.two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; }
.kern-name { max-width: 300px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.footer { margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); color: var(--dim); font-family: var(--mono); font-size: 11px; display: flex; flex-wrap: wrap; gap: 14px; justify-content: space-between; }
`

var compareHTMLTmpl = template.Must(template.New("overview_compare").Funcs(template.FuncMap{
	"opColor":   opColor,
	"formatInt": formatIntComma,
}).Parse(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{.Title}}</title>
<style>` + overviewCSS + `</style>
</head>
<body>
<div class="wrap">
  <header class="hdr">
    <div>
      <h1>{{.Title}}</h1>
      <div class="sub">{{.BaselineLabel}}  vs.  {{.TargetLabel}}</div>
    </div>
    <div class="badges">
      <span class="pill green">{{printf "%.2f× speedup" .Report.SpeedupX}}</span>
      {{if .Report.Target.Source}}<span class="pill accent">source: {{.Report.Target.Source}}</span>{{end}}
      {{if eq .UnmatchedCnt 0}}
        <span class="pill green">0 unmatched ops</span>
      {{else}}
        <span class="pill red">{{.UnmatchedCnt}} unmatched ops</span>
      {{end}}
    </div>
  </header>

  <section class="kpis">
    <div class="kpi">
      <div class="kpi-label">Step Latency</div>
      <div class="kpi-val good">{{.TargetStepMs}}</div>
      <div class="kpi-sub">vs {{.BaseStepMs}} ({{printf "%+.1f%%" .Report.StepDeltaPct}})</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Speedup</div>
      <div class="kpi-val good">{{printf "%.2f×" .Report.SpeedupX}}</div>
      <div class="kpi-sub">delta {{printf "%+.1f" .Report.StepDeltaUs}} µs/step</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Summed Kernel / Step</div>
      <div class="kpi-val">{{.TargetSumMs}}</div>
      <div class="kpi-sub">base {{.BaseSumMs}} · overlap {{.OverlapX}}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Launches / Step</div>
      <div class="kpi-val good">{{printf "%.0f" .Report.Target.StepLaunches}}</div>
      <div class="kpi-sub">vs {{printf "%.0f" .Report.Baseline.StepLaunches}} ({{printf "%.2f× fewer" .Report.LaunchReductionX}})</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Staging Memcpy</div>
      <div class="kpi-val {{if eq .Report.Target.StagingMemcpy 0}}good{{else}}bad{{end}}">{{.TargetStaging}}</div>
      <div class="kpi-sub">vs {{.BaseStaging}} baseline (saved {{formatInt .Report.StagingSaved}})</div>
    </div>
  </section>

  {{if gt .Report.Baseline.StagingMemcpy 0}}
  <div class="callout">
    <strong>Staging Memcpy &amp; Eager-Launch Callout:</strong>
    Baseline <code>{{.BaselineLabel}}</code> issued <strong>{{.BaseStaging}}</strong> staging memcpy launches
    and <strong>{{formatInt .Report.Baseline.EagerLaunches}}</strong> eager launches ({{.BaseEagerPct}} of {{.BaseLaunches}} total).
    Target <code>{{.TargetLabel}}</code> emits <strong>{{.TargetStaging}}</strong> staging copies (saved <strong>{{formatInt .Report.StagingSaved}}</strong>).
  </div>
  {{else}}
  <div class="callout good">
    <strong>CUDA Graph &amp; Staging Cleanliness:</strong>
    Target <code>{{.TargetLabel}}</code> runs <strong>{{printf "%.0f" .Report.Target.StepLaunches}}</strong> launches/step across {{.Report.Target.UniqueKernels}} unique kernels with <strong>{{.TargetStaging}}</strong> staging memcpy launches (vs {{printf "%.0f" .Report.Baseline.StepLaunches}} launches/step across {{.Report.Baseline.UniqueKernels}} kernels in {{.BaselineLabel}}).
  </div>
  {{end}}

  <section class="section">
    <h2>
      <span>Stacked Proportional Op Breakdown</span>
      <span class="pill">{{len .DeltaRows}} op classes</span>
    </h2>
    {{.StackedBarSVG}}
  </section>

  <section class="section">
    <h2>
      <span>Per-Op Step Delta Table (sorted by |delta µs/step|)</span>
      <span class="pill">{{len .DeltaRows}} op classes</span>
    </h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Op Class</th>
            <th class="num">Baseline (µs/step)</th>
            <th class="num">Target (µs/step)</th>
            <th class="num">Delta (µs)</th>
            <th class="num">Delta %</th>
            <th>Impact</th>
            <th class="num">Launches/step</th>
          </tr>
        </thead>
        <tbody>
          {{range .DeltaRows}}
          <tr>
            <td><span class="op-dot" style="background:{{.Color}};"></span>{{.Op}}</td>
            <td class="num">{{printf "%.1f" .BaselineUs}}</td>
            <td class="num">{{printf "%.1f" .TargetUs}}</td>
            <td class="num {{if .IsGood}}d-good{{else if .IsBad}}d-bad{{end}}">{{.DeltaText}}</td>
            <td class="num {{if .IsGood}}d-good{{else if .IsBad}}d-bad{{end}}">{{.PctText}}</td>
            <td>
              <span class="bar-track"><span class="bar-fill {{if .IsGood}}good{{else}}bad{{end}}" style="width:{{printf "%.1f" .BarWidth}}%;"></span></span>
            </td>
            <td class="num">{{printf "%.0f → %.0f" .BaselineLaunches .TargetLaunches}}</td>
          </tr>
          {{end}}
        </tbody>
      </table>
    </div>
  </section>

  {{if .Report.History}}
  <section class="section">
    <h2><span>Reload Generation History</span><span class="pill">{{len .Report.History}} points</span></h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Gen</th>
            <th>Outcome</th>
            <th class="num">ms/step</th>
            <th class="num">Delta Prev (ms)</th>
            <th class="num">Speedup</th>
            <th>Note</th>
          </tr>
        </thead>
        <tbody>
          {{range .Report.History}}
          <tr>
            <td>#{{.Gen}}</td>
            <td><span class="pill {{if eq .Outcome "kept"}}green{{else if eq .Outcome "refused"}}red{{end}}">{{.Outcome}}</span></td>
            <td class="num">{{printf "%.2f" .MsPerStep}}</td>
            <td class="num">{{printf "%+.2f" .DeltaPrevMs}}</td>
            <td class="num">{{printf "%.2f×" .SpeedupX}}</td>
            <td>{{.Note}}</td>
          </tr>
          {{end}}
        </tbody>
      </table>
    </div>
  </section>
  {{end}}

  <div class="two-col">
    <section class="section">
      <h2><span>Top Kernels — {{.TargetLabel}} ({{.Report.Target.UniqueKernels}} unique)</span>{{if .Report.Target.Source}}<span class="pill accent">{{.Report.Target.Source}}</span>{{end}}</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Kernel</th>
              <th>Op</th>
              <th class="num">Launches</th>
              <th class="num">Total µs</th>
              <th class="num">Mean µs</th>
              <th class="num">Share</th>
            </tr>
          </thead>
          <tbody>
            {{range .TopTarget}}
            <tr>
              <td class="kern-name" title="{{.Kernel}}">{{.Kernel}}</td>
              <td><span class="op-dot" style="background:{{opColor .Op}};"></span>{{.Op}}</td>
              <td class="num">{{formatInt .Launches}}</td>
              <td class="num">{{printf "%.1f" .TotalUs}}</td>
              <td class="num">{{printf "%.1f" .MeanUs}}</td>
              <td class="num">{{printf "%.1f%%" .SharePct}}</td>
            </tr>
            {{end}}
          </tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <h2><span>Top Kernels — {{.BaselineLabel}} ({{.Report.Baseline.UniqueKernels}} unique)</span>{{if .Report.Baseline.ID}}<span class="pill">{{.Report.Baseline.ID}}</span>{{end}}</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Kernel</th>
              <th>Op</th>
              <th class="num">Launches</th>
              <th class="num">Total µs</th>
              <th class="num">Mean µs</th>
              <th class="num">Share</th>
            </tr>
          </thead>
          <tbody>
            {{range .TopBase}}
            <tr>
              <td class="kern-name" title="{{.Kernel}}">{{.Kernel}}</td>
              <td><span class="op-dot" style="background:{{opColor .Op}};"></span>{{.Op}}</td>
              <td class="num">{{formatInt .Launches}}</td>
              <td class="num">{{printf "%.1f" .TotalUs}}</td>
              <td class="num">{{printf "%.1f" .MeanUs}}</td>
              <td class="num">{{printf "%.1f%%" .SharePct}}</td>
            </tr>
            {{end}}
          </tbody>
        </table>
      </div>
    </section>
  </div>

  <footer class="footer">
    <span>baseline={{.BaselineLabel}} sha256={{.Report.Baseline.SHA256}}</span>
    <span>target={{.TargetLabel}} sha256={{.Report.Target.SHA256}}</span>
  </footer>
</div>
</body>
</html>
`))

var singleHTMLTmpl = template.Must(template.New("overview_single").Funcs(template.FuncMap{
	"opColor":   opColor,
	"formatInt": formatIntComma,
}).Parse(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>cudaprof Overview — {{.Label}}</title>
<style>` + overviewCSS + `</style>
</head>
<body>
<div class="wrap">
  <header class="hdr">
    <div>
      <h1>cudaprof Overview — {{.Label}}</h1>
      <div class="sub">{{if .Summary.ID}}profile={{.Summary.ID}}{{end}}{{if .Summary.SourceName}} · capture={{.Summary.SourceName}}{{end}}</div>
    </div>
    <div class="badges">
      {{if .Summary.Source}}<span class="pill accent">source: {{.Summary.Source}}</span>{{end}}
      <span class="pill">replays/steps: {{.Summary.Replays}}</span>
      {{if eq .UnmatchedCnt 0}}
        <span class="pill green">0 unmatched ops</span>
      {{else}}
        <span class="pill red">{{.UnmatchedCnt}} unmatched ops</span>
      {{end}}
    </div>
  </header>

  <section class="kpis">
    <div class="kpi">
      <div class="kpi-label">Step Wall Latency</div>
      <div class="kpi-val good">{{.StepMs}}</div>
      <div class="kpi-sub">{{printf "%.1f" .Summary.StepUs}} µs / step</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Summed Kernel / Step</div>
      <div class="kpi-val">{{.SumMs}}</div>
      <div class="kpi-sub">{{printf "%.1f" .Summary.SummedKernelUs}} µs / step</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Total Launches</div>
      <div class="kpi-val">{{.TotalLaunches}}</div>
      <div class="kpi-sub">{{printf "%.0f" .Summary.StepLaunches}} launches/step</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Unique Kernels</div>
      <div class="kpi-val">{{.Summary.UniqueKernels}}</div>
      <div class="kpi-sub">{{len .Summary.Ops}} op classes</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Staging Memcpy</div>
      <div class="kpi-val {{if eq .Summary.StagingMemcpy 0}}good{{else}}bad{{end}}">{{.StagingStr}}</div>
      <div class="kpi-sub">graphed {{.GraphedStr}} · eager {{.EagerStr}}</div>
    </div>
  </section>

  <section class="section">
    <h2><span>CUDA Graph vs. Eager Launch Breakdown</span><span class="pill">{{.TotalLaunches}} total launches</span></h2>
    {{.LaunchBarSVG}}
  </section>

  <section class="section">
    <h2><span>Op-Class Breakdown (µs / step)</span><span class="pill">{{len .Summary.Ops}} op classes</span></h2>
    {{.OpBarSVG}}
  </section>

  <section class="section">
    <h2><span>Top Kernels ({{len .Summary.TopKernels}})</span><span class="pill">demangled keys</span></h2>
    <div style="overflow-x:auto;">
      <table>
        <thead>
          <tr>
            <th>Kernel</th>
            <th>Op Class</th>
            <th>Mode</th>
            <th class="num">Launches</th>
            <th class="num">Total µs</th>
            <th class="num">Mean µs</th>
            <th class="num">Share</th>
          </tr>
        </thead>
        <tbody>
          {{range .Summary.TopKernels}}
          <tr>
            <td class="kern-name" title="{{.Kernel}}">{{.Kernel}}</td>
            <td><span class="op-dot" style="background:{{opColor .Op}};"></span>{{.Op}}</td>
            <td><span class="pill {{if eq .LaunchMode "graphed"}}green{{else if eq .LaunchMode "eager"}}amber{{end}}">{{.LaunchMode}}</span></td>
            <td class="num">{{formatInt .Launches}}</td>
            <td class="num">{{printf "%.1f" .TotalUs}}</td>
            <td class="num">{{printf "%.2f" .MeanUs}}</td>
            <td class="num">{{printf "%.1f%%" .SharePct}}</td>
          </tr>
          {{end}}
        </tbody>
      </table>
    </div>
  </section>

  <footer class="footer">
    <span>profile={{.Label}} · source={{.Summary.Source}}{{if .Summary.SourceName}} · origin={{.Summary.SourceName}}{{end}}</span>
    <span>sha256={{.Summary.SHA256}}</span>
  </footer>
</div>
</body>
</html>
`))
