package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"html/template"
	"io"
	"os"
	"regexp"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

type overviewRawRecord struct {
	Sequence        uint64             `json:"raw_record_sequence,omitempty"`
	Reference       cudaprof.Reference `json:"reference"`
	Name            string             `json:"name"`
	Start           int64              `json:"start_ns"`
	End             int64              `json:"end_ns"`
	Process, Thread uint32
}

type overviewResult struct {
	Validity         Validity                `json:"validity"`
	Isolation        cudaprof.Result         `json:"gpu_isolation"`
	Version          int                     `json:"version"`
	Capture          string                  `json:"capture"`
	SHA256           string                  `json:"capture_sha256"`
	Completeness     string                  `json:"collector_completeness"`
	CollectorReceipt *captureResult          `json:"collector_receipt,omitempty"`
	Stationarity     string                  `json:"stationarity"`
	Correctness      string                  `json:"correctness"`
	Domain           string                  `json:"api_domain"`
	Overview         cudaprof.OverviewReport `json:"overview"`
	Submission       []timeline.Correlation  `json:"submission_context"`
	Raw              []overviewRawRecord     `json:"referenced_raw_records"`
	Diagnostics      *overviewDiagnostics    `json:"diagnostics,omitempty"`
	KernelFeatures   []kernelFeatureRow      `json:"kernel_features,omitempty"`
	timeline         *overviewTimeline
}

func runOverviewCommand(args []string) error { return runOverview(args, os.Stdout) }

func runOverview(args []string, out io.Writer) error {
	args, limits, err := parseReadLimits(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("overview", flag.ContinueOnError)
	fs.SetOutput(os.Stdout)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "Usage: cudaprof overview [-html overview.html] [-src DIR] [-iteration-marker RE] capture.pprof")
		fs.PrintDefaults()
	}
	htmlPath := fs.String("html", "", "write standalone token and hierarchy HTML")
	srcDir := fs.String("src", "", "optional source directory for Go/Python code snippets in HTML")
	domain := fs.String("domain", "driver", "submission API domain: driver or runtime")
	pattern := fs.String("iteration-marker", "", "raw kernel regex for separately labeled inferred intervals")
	maxRecords := fs.Int64("max-records", 0, "journal record limit")
	journalBytes := fs.Int64("journal-bytes", 0, "decompressed journal byte limit")
	if err = fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 1 || *maxRecords < 0 || *journalBytes < 0 || (*domain != "driver" && *domain != "runtime") {
		return fmt.Errorf("usage: cudaprof overview [-html FILE] [-iteration-marker RE] capture.pprof")
	}
	var inferred *regexp.Regexp
	if *pattern != "" {
		inferred, err = regexp.Compile(*pattern)
		if err != nil {
			return fmt.Errorf("overview: iteration marker: %w", err)
		}
	}
	cap, sha, err := readAlignmentCapture(fs.Arg(0), limits)
	if err != nil {
		return err
	}
	result := overviewResult{Validity: BuildValidity(cap), Isolation: captureIsolation(cap), Version: 1, Capture: fs.Arg(0), SHA256: sha, Completeness: "unknown", Stationarity: "unassessed", Correctness: "unverified", Domain: *domain}
	if data, ok := cap.Files["capture-status.json"]; ok {
		var envelope struct {
			Status captureResult `json:"status"`
		}
		if err = json.Unmarshal(data, &envelope); err != nil {
			return fmt.Errorf("overview: collector receipt: %w", err)
		}
		result.CollectorReceipt = &envelope.Status
		result.Completeness = envelope.Status.RunCompleteness
		if result.Completeness == "" {
			s := envelope.Status
			result.Completeness = runCompletenessOf(s.TransportReady, s.CollectorFinalized, s.UnqualifiedGenerations, s.DroppedRecords, s.ActivityRecords)
		}
	}
	journals, analysisErr := requireJournals(cap)
	var records timeline.Records
	if analysisErr == nil {
		*maxRecords, *journalBytes = decodeLimits(cap, *maxRecords, *journalBytes)
		records, analysisErr = timeline.Decode(journals, *maxRecords, *journalBytes)
		if analysisErr != nil {
			records = timeline.Records{}
			analysisErr = decodeRemedy(cap, analysisErr, *maxRecords, *journalBytes)
		}
	}
	result.Overview = cudaprof.AnalyzeOverview(records, *domain, inferred)
	result.Overview.Limits = append(result.Overview.Limits, "overview is diagnostic: collector status, target outcome, stationarity and correctness remain separate; missing journal records cannot be reconstructed")
	if analysisErr != nil {
		result.Overview.Limits = append(result.Overview.Limits, "timeline reconstruction refused: "+analysisErr.Error())
	}
	result.Submission = timeline.Correlations(records, *domain)
	result.Raw = overviewRaw(records, result.Overview)
	var hostData *overviewHostData
	if analysisErr == nil {
		hostData = resolveOverviewHost(cap, records, *srcDir)
	}
	tl := buildOverviewTimelineWithCapture(cap, records, result.Overview, result.Submission, hostData)
	result.timeline = &tl
	result.Diagnostics = buildOverviewDiagnostics(cap, records, *maxRecords, *journalBytes)
	result.KernelFeatures = buildKernelFeatureRows(cap)
	if *htmlPath != "" {
		f, e := os.Create(*htmlPath)
		if e != nil {
			return fmt.Errorf("overview: create HTML: %w", e)
		}
		e = errors.Join(writeOverviewHTML(f, result), f.Close())
		if e != nil {
			return fmt.Errorf("overview: write HTML: %w", e)
		}
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	return errors.Join(analysisErr, enc.Encode(result))
}

func overviewRaw(records timeline.Records, report cudaprof.OverviewReport) []overviewRawRecord {
	refs := map[cudaprof.Reference]bool{}
	var walk func(*cudaprof.OverviewNode)
	walk = func(n *cudaprof.OverviewNode) {
		for _, ref := range n.References {
			refs[ref] = true
		}
		for _, c := range n.Children {
			walk(c)
		}
	}
	walk(report.Hierarchy)
	for _, tokens := range [][]cudaprof.Token{report.Tokens, report.Inferred} {
		for _, t := range tokens {
			for _, items := range [][]cudaprof.Reference{t.References, t.Crossing, t.Materialization} {
				for _, ref := range items {
					refs[ref] = true
				}
			}
		}
	}
	out := []overviewRawRecord{}
	for ref := range refs {
		r := overviewRawRecord{Reference: ref}
		switch ref.Kind {
		case "activity":
			a := records.Activities[ref.Index]
			r.Sequence = a.Sequence
			r.Name = a.Name
			r.Start = a.Start
			r.End = a.End
		case "range":
			a := records.Ranges[ref.Index]
			r.Name = a.Name
			r.Start = a.Start
			r.End = a.End
			r.Process = a.Process
			r.Thread = a.Thread
		case "call":
			a := records.Calls[ref.Index]
			r.Sequence = a.Sequence
			r.Name = a.Name()
			r.Start = a.Start
			r.End = a.End
			r.Process = a.Process
			r.Thread = a.Thread
		case "marker":
			a := records.Markers[ref.Index]
			r.Sequence = a.Sequence
			r.Name = a.Name
			r.Start = a.Time
			r.End = a.Time
			r.Process = a.Process
			r.Thread = a.Thread
		}
		out = append(out, r)
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := out[i].Reference, out[j].Reference
		if a.Journal != b.Journal {
			return a.Journal < b.Journal
		}
		if a.Kind != b.Kind {
			return a.Kind < b.Kind
		}
		return a.Index < b.Index
	})
	return out
}
func overviewRefID(r cudaprof.Reference) string {
	sum := sha256.Sum256([]byte(fmt.Sprintf("%s\x00%s\x00%d", r.Journal, r.Kind, r.Index)))
	return "raw-" + hex.EncodeToString(sum[:12])
}

type overviewHTMLData struct {
	overviewResult
	Timeline       overviewTimeline
	TimelineJSON   template.JS
	Diagnostics    *overviewDiagnostics
	BoundHierarchy *htmlOverviewNode
	BoundTokens    []htmlOverviewToken
	BoundInferred  []htmlOverviewToken
	BoundRaw       []overviewRawRecord
	OmittedRaw     int
}

type relSpan struct {
	OK    bool
	Start int64
	End   int64
}

func metricsRelSpan(origin int64, m cudaprof.Metrics) relSpan {
	s, e, ok := metricsBounds(m)
	if !ok || e <= s {
		return relSpan{}
	}
	return relSpan{OK: true, Start: s - origin, End: e - origin}
}

var overviewHTML = template.Must(template.New("overview").Funcs(template.FuncMap{
	"refID":          overviewRefID,
	"relNS":          func(origin, ts int64) int64 { return ts - origin },
	"pct":            func(v float64) string { return fmt.Sprintf("%.1f%%", v) },
	"pct2":           func(v float64) string { return fmt.Sprintf("%.2f%%", v) },
	"fmtNS":          formatDiagNS,
	"fmtUintNS":      formatDiagUintNS,
	"fmtRate":        formatDiagRate,
	"fmtF1":          func(v float64) string { return fmt.Sprintf("%.1f", v) },
	"fmtF2":          func(v float64) string { return fmt.Sprintf("%.2f", v) },
	"fmtG3":          func(v float64) string { return fmt.Sprintf("%.3g", v) },
	"joinStr":        strings.Join,
	"taxClass":       formatDiagTaxClass,
	"metricsRelSpan": metricsRelSpan,
	"demangle":       demangleText,
}).Parse(`<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{{.Capture}} · Overview</title>
<style>
body{font:15px system-ui,-apple-system,sans-serif;margin:2rem auto;max-width:1440px;padding:0 1rem;color:#111827;background:#fff}
table{border-collapse:collapse;width:100%;font-size:13px}
td,th{border:1px solid #d1d5db;padding:.4rem;text-align:left;overflow-wrap:anywhere}
details{margin:.5rem;padding:.4rem;border-left:2px solid #d1d5db}
code{overflow-wrap:anywhere}
.gates{background:#fff2cc;padding:.75rem 1rem;border-radius:6px;margin:.6rem 0}
.limits-box{margin:.5rem 0;padding:.35rem .75rem;border:1px solid #e5e7eb;border-left:3px solid #9ca3af;border-radius:6px;background:#f9fafb;font-size:13px}
.limits-box summary{cursor:pointer;color:#374151;font-weight:500}
.limits-box ul{margin:.4rem 0 .2rem;padding-left:1.25rem}
.tl-status{font-size:12px;color:#92400e;background:#fffbeb;border:1px solid #fcd34d;border-radius:5px;padding:.35rem .6rem;margin-top:.5rem;display:none}
.tl-pill-go{background:#ecfeff;border-color:#67e8f9;color:#155e75}
.tl-pill-py{background:#eef2ff;border-color:#a5b4fc;color:#3730a3}
.tl-pill-rank{background:#f0fdf4;border-color:#86efac;color:#166534}
.tl-pill-skew{background:#fff1f2;border-color:#fda4af;color:#9f1239}
.tl-rank-bar{display:flex;flex-wrap:wrap;gap:.45rem;margin:-.25rem 0 .75rem}
.tl-src-drawer{margin-top:.75rem;border:1px solid #cbd5e1;border-radius:6px;background:#fff;display:none;overflow:hidden}
.tl-src-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.5rem;padding:.5rem .75rem;background:#f1f5f9;border-bottom:1px solid #cbd5e1;font-size:12px}
.tl-src-loc{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-weight:600;color:#0f172a}
.tl-src-badge{display:inline-block;padding:.1rem .45rem;border-radius:999px;font-size:11px;font-weight:600}
.tl-src-badge-dyn{background:#dcfce7;color:#166534;border:1px solid #86efac}
.tl-src-badge-wall{background:#ede9fe;color:#5b21b6;border:1px solid #c4b5fd}
.tl-src-badge-stat{background:#dbeafe;color:#1e40af;border:1px solid #93c5fd}
.tl-src-badge-amb{background:#fef3c7;color:#92400e;border:1px solid #fcd34d}
.tl-src-stack{padding:.35rem .75rem;font:11px ui-monospace,SFMono-Regular,Menlo,monospace;color:#475569;background:#f8fafc;border-bottom:1px solid #e2e8f0;white-space:pre-wrap;display:none}
.tl-src-code{margin:0;padding:.4rem 0;overflow-x:auto;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;background:#fff;color:#1e293b}
.tl-src-line{display:flex;padding:0 .75rem}
.tl-src-line-focus{background:#fef3c7;border-left:3px solid #d97706;padding-left:calc(.75rem - 3px)}
.tl-src-lno{min-width:42px;color:#94a3b8;user-select:none;text-align:right;padding-right:.75rem}
.tl-src-txt{white-space:pre}
.tl-section h2{margin-top:0}
.tl-section{margin:1.25rem 0 1.75rem;padding:1rem;border:1px solid #d1d5db;border-radius:8px;background:#f9fafb}
.tl-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.75rem;margin-bottom:.75rem}
.tl-pills{display:flex;flex-wrap:wrap;gap:.45rem}
.tl-pill{display:inline-flex;align-items:center;gap:.35rem;padding:.25rem .6rem;border-radius:999px;font-size:12px;background:#fff;border:1px solid #d1d5db;color:#1f2937}
.tl-pill strong{font-weight:600}
.tl-pill-warn{background:#fef2f2;border-color:#fca5a5;color:#991b1b}
.tl-controls{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem}
.tl-btn,.tl-select{font:12px system-ui,sans-serif;padding:.3rem .6rem;border:1px solid #cbd5e1;border-radius:5px;background:#fff;color:#1f2937;cursor:pointer}
.tl-btn:hover:not(:disabled){background:#f1f5f9}
.tl-btn:disabled{opacity:.45;cursor:default}
.tl-wrap{position:relative;border:1px solid #cbd5e1;border-radius:6px;background:#fff;overflow:hidden}
#tl-canvas{display:block;width:100%;cursor:grab}
#tl-canvas.dragging{cursor:grabbing}
.tl-legend{display:flex;flex-wrap:wrap;gap:.75rem;margin-top:.6rem;font-size:12px;color:#374151}
.tl-leg-item{display:inline-flex;align-items:center;gap:.3rem}
.tl-swatch{display:inline-block;width:11px;height:11px;border-radius:2px}
.tl-swatch-gap{background:rgba(220,38,38,.2);border:1px dashed #dc2626}
.tl-note{font-size:12px;color:#4b5563;margin:.4rem 0 0}
.tl-tooltip{position:fixed;z-index:1000;pointer-events:none;display:none;max-width:min(420px,90vw);box-sizing:border-box;padding:.55rem .7rem;border-radius:6px;background:#111827;color:#f9fafb;font-size:12px;line-height:1.4;box-shadow:0 6px 20px rgba(0,0,0,.22)}
.tl-tooltip-title{font-weight:600;word-break:break-word;margin-bottom:.2rem}
.tl-tooltip-meta{color:#d1d5db;white-space:pre-line}
tr.raw-row{cursor:pointer}
tr.raw-row:hover{background:#f3f4f6}
tr.tl-highlight,details.tl-highlight{background:#fef3c7 !important;outline:2px solid #d97706}
.tl-zoom-link{margin-left:.5rem;font:11px system-ui,sans-serif;padding:.1rem .4rem;border:1px solid #cbd5e1;border-radius:4px;background:#fff;color:#1d4ed8;cursor:pointer}
.tl-zoom-link:hover{background:#eff6ff}
.diag-panel{margin:1.25rem 0 1.75rem;padding:.85rem 1rem;border:1px solid #d1d5db;border-left:3px solid #2563eb;border-radius:8px;background:#f9fafb}
.diag-panel>summary{cursor:pointer;list-style:none;display:flex;flex-wrap:wrap;align-items:center;gap:.5rem;font-size:16px;font-weight:600;color:#111827}
.diag-panel>summary::-webkit-details-marker{display:none}
.diag-panel>summary::before{content:"\25B6";font-size:11px;color:#64748b;transition:transform .12s ease}
.diag-panel[open]>summary::before{transform:rotate(90deg)}
.diag-grid > *{min-width:0;overflow-x:auto}
.diag-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:.85rem;margin-top:.85rem}
.diag-card{background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:.75rem .9rem}
.diag-card-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:.4rem;margin-bottom:.45rem}
.diag-card-head h3{margin:0;font-size:14px;color:#0f172a}
.diag-badge{display:inline-block;padding:.1rem .45rem;border-radius:999px;font-size:11px;font-weight:600;border:1px solid transparent}
.diag-badge-ok{background:#dcfce7;color:#166534;border-color:#86efac}
.diag-badge-warn{background:#fef3c7;color:#92400e;border-color:#fcd34d}
.diag-badge-danger{background:#fee2e2;color:#991b1b;border-color:#fca5a5}
.diag-badge-info{background:#dbeafe;color:#1e40af;border-color:#93c5fd}
.diag-badge-muted{background:#f1f5f9;color:#475569;border-color:#cbd5e1}
.diag-finding{margin:.35rem 0;font-size:13px;line-height:1.45;color:#1f2937}
.diag-rec{margin:.35rem 0 .5rem;font-size:12px;line-height:1.45;color:#334155;background:#f8fafc;border-left:2px solid #94a3b8;padding:.35rem .55rem;border-radius:0 4px 4px 0}
.diag-empty{margin:.25rem 0 0;font-size:12px;color:#64748b}
.diag-pills{display:flex;flex-wrap:wrap;gap:.35rem;margin:.35rem 0 .5rem}
.diag-table{font-size:12px;margin-top:.4rem}
.diag-table th{background:#f8fafc;color:#334155;font-weight:600}
.diag-num{text-align:right;font-variant-numeric:tabular-nums}
.diag-list{margin:.35rem 0 0;padding-left:1.2rem;font-size:12px;color:#334155}
#evidence-nav{display:flex;gap:4px;flex-wrap:wrap;border-bottom:1px solid #bdcbd2;margin-top:16px}
#evidence-nav a{font-weight:500;color:#35454e;padding:8px 12px;text-decoration:none;border-bottom:3px solid transparent}
#evidence-nav a:hover{background:#f1f6f7}
#evidence-nav [aria-current]{border-color:#007d9c;color:#006d85}
.evidence-pane{scroll-margin-top:58px}
.evidence-pane h2{margin:12px 0 6px}
.evidence-pane p{margin:6px 0;line-height:1.45}
.evidence-pane details{margin:0;padding:6px 10px;border:0;border-bottom:1px solid #dae2e6}
.evidence-pane details[open]{border-left:2px solid #007d9c}
.evidence-pane summary:hover{background:#eef6f8}
.evidence-pane details details{margin-left:6px}
.evidence-pane a{color:#006d85}
.tree-label{font:13px ui-monospace,monospace}
.tree-kind{font-weight:600;color:#465b66}
.tree-time{font-variant-numeric:tabular-nums;color:#006d85;margin-right:12px;float:right}
.tree-origin{font-size:12px;color:#54636b}
.tree-nodes,.raw-scroll,#tokens{max-height:56vh;overflow:auto;overscroll-behavior:contain}
.raw-scroll{border:1px solid #d6dfe4;scroll-padding-top:46px}
.raw-scroll table{table-layout:fixed;min-width:810px}
.raw-scroll td,.raw-scroll th{border:0;border-bottom:1px solid #dde5e9;padding:7px 9px;vertical-align:top}
.raw-scroll th{position:sticky;top:0;background:#edf3f6;z-index:1}
.raw-scroll th:first-child{width:17%}
.raw-scroll th:nth-child(3){width:32%}
.raw-scroll td:nth-child(3){font:12px/1.5 ui-monospace,monospace}
.raw-scroll tr:nth-child(even){background:#f8fafb}
.raw-scroll tr:target td,.raw-scroll tr.tl-highlight td{background:#fff2c6}
.record-tools:not([hidden]){display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:10px 0}
.record-tools input{flex:1;min-width:155px;max-width:420px;border:1px solid #aabac2;padding:6px;font:inherit}
.record-tools output{color:#53636d}
@media(max-width:680px){
  #evidence-nav a{padding:6px 8px;font-size:13px}
  .tree-time{display:block;float:none}
  .evidence-pane details details{margin-left:0;padding-right:0}
  .raw-scroll table{min-width:0}
  .raw-scroll thead{position:absolute;clip-path:inset(50%);height:1px;overflow:hidden}
  .raw-scroll tr:not([hidden]){display:grid;grid-template-columns:1fr 1fr;padding:8px;border-bottom:1px solid #ccd7dc}
  .raw-scroll td{border:0;padding:3px 4px;font-size:12px}
  .raw-scroll td:nth-child(3){grid-column:1/-1;grid-row:1;color:#006d85;font-weight:600}
  .raw-scroll td[data-label]::before{content:attr(data-label);display:block;color:#52636c;font-size:11px}
}
.feat-section{margin:1.25rem 0 1.75rem;padding:.85rem 1rem;border:1px solid #d1d5db;border-radius:8px;background:#f9fafb}
.feat-pills{display:flex;flex-wrap:wrap;gap:.3rem}
.feat-used{background:#dcfce7;color:#166534;border-color:#86efac}
.feat-avail{background:#f1f5f9;color:#475569;border-color:#cbd5e1}
.feat-unused{background:#fef3c7;color:#92400e;border-color:#fcd34d}
` + reportCSS + `</style>
<body>
<div class="report-head"><strong>cudaprof</strong><span>Overview</span></div>
<h1>Token and operation overview</h1><p>Capture: <code>{{.Capture}}</code><br>SHA-256: <code>{{.SHA256}}</code><br>Timestamp domain: {{.Overview.TimestampDomain}}</p>
<p class="gates">GPU isolation: <strong>{{.Isolation.State}}</strong>; {{.Isolation.Limits}}<br>Collector completeness: <strong>{{.Completeness}}</strong>; stationarity: {{.Stationarity}}; correctness: {{.Correctness}}. Summary generation establishes no causal attribution or workload qualification.</p>
{{with .CollectorReceipt}}<p>Target outcome: {{.Outcome}}; exit code: {{.TargetExitCode}}{{if .TargetSignal}}; signal: {{.TargetSignal}}{{end}}; collector finalized: {{.CollectorFinalized}}; dropped records: {{.DroppedRecords}}.</p>{{else}}<p>No retained collector receipt.</p>{{end}}
<details class="limits-box"><summary>Diagnostic scope &amp; limits ({{len .Overview.Limits}} notes; unmatched activity records: {{len .Overview.Unmatched}}; unpaired markers: {{.Overview.UnpairedMarkers}})</summary><ul>{{range .Overview.Limits}}<li>{{.}}</li>{{end}}</ul></details>
<section class="tl-section" id="overview-timeline">
<h2>Timeline</h2>
{{if .Timeline.Empty}}
<p class="tl-note">No timeline intervals recorded (empty or refused capture).</p>
{{else}}
<div class="tl-head">
  <div class="tl-pills">
    <span class="tl-pill">Span <strong>{{.Timeline.Summary.SpanText}}</strong></span>
    {{if .Timeline.Summary.HasGPUUtilization}}
    <span class="tl-pill">GPU active <strong>{{pct .Timeline.Summary.GPUActivePct}}</strong></span>
    <span class="tl-pill">GPU idle <strong>{{pct .Timeline.Summary.GPUIdlePct}}</strong></span>
    {{else if gt (len .Timeline.Ranks) 1}}
    <span class="tl-pill tl-pill-rank">TP={{.Timeline.WorldSize}} <strong>{{len .Timeline.Ranks}} GPUs</strong></span>
    {{if gt .Timeline.Summary.SkewBarrierCount 0}}<span class="tl-pill tl-pill-skew">Max skew <strong>{{.Timeline.Summary.MaxSkewText}}</strong> (straggler: {{.Timeline.Summary.MaxSkewStraggler}})</span>{{end}}
    {{else if .Timeline.MultiDevice}}
    <span class="tl-pill">Multi-device <strong>per-device lanes</strong></span>
    {{end}}
    <span class="tl-pill{{if gt .Timeline.Summary.SignificantGaps 0}} tl-pill-warn{{end}}">Largest gap <strong>{{.Timeline.Summary.LargestGapText}}</strong>{{if gt .Timeline.Summary.SignificantGaps 0}} ({{.Timeline.Summary.SignificantGaps}} &ge;1 ms){{end}}</span>
    <span class="tl-pill">Tokens <strong>{{.Timeline.Summary.TokenCount}}</strong></span>
    <span class="tl-pill">Batches <strong>{{.Timeline.Summary.BatchCount}}</strong></span>
    {{with .Timeline.Summary}}
    {{if .Launches}}<span class="tl-pill">Kernels <strong>{{.Launches}}</strong></span>{{end}}
    {{if .Copies}}<span class="tl-pill">Copies <strong>{{.Copies}}</strong></span>{{end}}
    {{if .OtherActivities}}<span class="tl-pill">Other activities <strong>{{.OtherActivities}}</strong></span>{{end}}
    <span class="tl-pill">Device activities <strong>{{.KernelCount}}</strong></span>
    {{end}}
    {{with .Timeline.GoBuild}}<span class="tl-pill tl-pill-go">Go <strong>{{.GoVersion}}</strong>{{if .MainModule}} &middot; {{.MainModule}}{{end}}</span>{{end}}
    {{if or (eq .Timeline.HostLang "python") (eq .Timeline.HostLang "mixed")}}<span class="tl-pill tl-pill-py">Python <strong>{{len .Timeline.Sources}}</strong> sites</span>{{end}}
    {{if gt (len .Timeline.HostProcesses) 1}}<span class="tl-pill">PIDs <strong>{{len .Timeline.HostProcesses}}</strong> ({{range $i, $p := .Timeline.HostProcesses}}{{if $i}}, {{end}}{{$p.Role}}{{end}})</span>{{end}}
  </div>
  <div class="tl-controls">
    <button type="button" class="tl-btn" id="tl-reset">Reset zoom</button>
    {{if gt (len .Timeline.SkewEvents) 0}}<button type="button" class="tl-btn" id="tl-max-skew">Zoom to max skew</button>{{end}}
    <button type="button" class="tl-btn" id="tl-largest-gap"{{if eq (len .Timeline.Gaps) 0}} disabled{{end}}>Zoom to largest gap</button>
    <button type="button" class="tl-btn" id="tl-prev-gap"{{if eq (len .Timeline.Gaps) 0}} disabled{{end}}>&lsaquo; Gap</button>
    <button type="button" class="tl-btn" id="tl-next-gap"{{if eq (len .Timeline.Gaps) 0}} disabled{{end}}>Gap &rsaquo;</button>
    <select class="tl-select" id="tl-token-select" aria-label="Zoom to token"{{if eq (len .Timeline.Tokens) 0}} disabled{{end}}>
      <option value="">Zoom to token&hellip;</option>
      {{range $i, $t := .Timeline.Tokens}}<option value="{{$i}}">{{$t.Label}}</option>{{end}}
    </select>
  </div>
</div>
{{if gt (len .Timeline.Ranks) 1}}
<div class="tl-rank-bar">
  {{range .Timeline.Ranks}}<span class="tl-pill tl-pill-rank"><strong>{{.Label}}</strong> duty {{pct .DutyPct}} &middot; NVLink {{pct .ExposedCommPct}}{{if .GPUUUID}} &middot; <code>{{.GPUUUID}}</code>{{end}}</span>{{end}}
</div>
{{end}}
<div class="tl-wrap"><canvas tabindex="0" aria-label="Timeline. Plus and minus zoom, arrows pan, Home resets." id="tl-canvas" height="220"></canvas></div>
<div class="tl-legend">
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#c2410c"></i>NVTX batch</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#0284c7"></i>NVTX token</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#0f766e"></i>NVTX phase</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#6b7280"></i>NVTX other</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#2563eb"></i>GEMM / MatMul (cuBLAS/CUTLASS)</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#7c3aed"></i>FlashInfer / Attention</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#0891b2"></i>Triton</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#16a34a"></i>RoPE / RMSNorm</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#db2777"></i>Sampling / Top-K</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#65a30d"></i>Elementwise / Reduce</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#d97706"></i>Collective / NVLink</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#475569"></i>Memory</span>
  <span class="tl-leg-item"><i class="tl-swatch" style="background:#38bdf8"></i>Other kernel</span>
  <span class="tl-leg-item"><i class="tl-swatch tl-swatch-gap"></i>GPU idle gap (&ge;1 ms)</span>
  {{if gt (len .Timeline.SkewEvents) 0}}<span class="tl-leg-item"><i class="tl-swatch" style="background:#e11d48"></i>Cross-Rank Skew</span>{{end}}
  {{if eq .Timeline.HostLang "go"}}<span class="tl-leg-item"><i class="tl-swatch" style="background:#0d9488"></i>Host &middot; Go call site</span><span class="tl-leg-item"><i class="tl-swatch" style="background:#ea580c"></i>Blocking host API (&ge;1 ms)</span>{{else if or (eq .Timeline.HostLang "python") (eq .Timeline.HostLang "mixed")}}<span class="tl-leg-item"><i class="tl-swatch" style="background:#0d9488"></i>Scheduler</span><span class="tl-leg-item"><i class="tl-swatch" style="background:#8b5cf6"></i>Tokenizer</span><span class="tl-leg-item"><i class="tl-swatch" style="background:#e11d48"></i>ZMQ/IPC</span><span class="tl-leg-item"><i class="tl-swatch" style="background:#d97706"></i>GIL/Wait</span><span class="tl-leg-item"><i class="tl-swatch" style="background:#0284c7"></i>PyTorch Dispatch</span><span class="tl-leg-item"><i class="tl-swatch" style="background:#ea580c"></i>Blocking host API (&ge;1 ms)</span>{{end}}
</div>
<p class="tl-note">Wheel or +/− to zoom, drag or use arrow keys to pan, double-click or press Home to reset. Click any bar to highlight its raw record below{{if gt (len .Timeline.Sources) 0}} and inspect its source{{end}}; click any table row to zoom the timeline.{{if .Timeline.Downsampled}} Dense intervals coalesced for responsiveness ({{.Timeline.Summary.RenderedKernels}}/{{.Timeline.Summary.KernelCount}} activity bands, {{.Timeline.Summary.RenderedScopes}}/{{.Timeline.Summary.ScopeCount}} scopes).{{end}}</p>
<div class="tl-status" id="tl-status"></div>
{{if gt (len .Timeline.Sources) 0}}
<div class="tl-src-drawer" id="tl-src-drawer">
  <div class="tl-src-head">
    <div><span class="tl-src-loc" id="tl-src-loc"></span> <span id="tl-src-func"></span> <span class="tl-src-badge" id="tl-src-badge"></span></div>
    <button type="button" class="tl-btn" id="tl-src-close">Close</button>
  </div>
  <div class="tl-src-stack" id="tl-src-stack"></div>
  <div class="tl-src-code" id="tl-src-code"></div>
</div>
{{end}}
<div class="tl-tooltip" id="tl-tooltip"><div class="tl-tooltip-title" id="tl-tt-title"></div><div class="tl-tooltip-meta" id="tl-tt-meta"></div></div>
{{end}}
</section>
<nav id="evidence-nav" aria-label="Capture details">
  <a href="#diagnostics">Diagnostics</a>
  <a href="#tokens">Tokens</a>
  <a href="#hierarchy">Hierarchy</a>
  <a href="#records">Raw records ({{len .BoundRaw}})</a>
  <a href="#overview-timeline">↑ Timeline</a>
</nav>
<section id="diagnostics" class="evidence-pane">
{{template "diagnostics" .Diagnostics}}
{{if .KernelFeatures}}
<section class="feat-section" id="overview-arch-features">
  <h2>Hardware feature audit</h2>
  <table class="diag-table">
    <tr><th>Kernel</th><th>SM</th><th>Used</th><th>Available</th><th>Unused</th><th>Evidence</th></tr>
    {{range .KernelFeatures}}
    <tr>
      <td><code>{{.Kernel}}</code></td>
      <td><code>{{.SM}}</code></td>
      <td><div class="feat-pills">{{range .Used}}<span class="diag-badge feat-used">{{.}}</span>{{else}}&ndash;{{end}}</div></td>
      <td><div class="feat-pills">{{range .Available}}<span class="diag-badge feat-avail">{{.}}</span>{{else}}&ndash;{{end}}</div></td>
      <td><div class="feat-pills">{{range .Unused}}<span class="diag-badge feat-unused">{{.}}</span>{{else}}&ndash;{{end}}</div></td>
      <td>{{if .Evidence}}<code>{{.Evidence}}</code>{{else}}&ndash;{{end}}</td>
    </tr>
    {{end}}
  </table>
</section>
{{end}}
</section>
<section id="tokens" class="evidence-pane">
<h2>Observed tokens</h2>{{$origin := .Timeline.OriginNanos}}{{range .BoundTokens}}<details{{if .RelSpan.OK}} data-rel-start="{{.RelSpan.Start}}" data-rel-end="{{.RelSpan.End}}"{{end}}><summary>{{.Journal}} {{.Phase}} token {{.Index}} [{{.Provenance}}]{{if .RelSpan.OK}} <button type="button" class="tl-zoom-link" data-rel-start="{{.RelSpan.Start}}" data-rel-end="{{.RelSpan.End}}">zoom</button>{{end}}</summary>{{template "metrics" .BoundMetrics}}<p>Delivered timestamp: {{with .Delivery}}{{.}}{{else}}unavailable{{end}}; host scope to delivery: {{with .DeliveryLatency}}{{.}} ns{{else}}unavailable{{end}}; termination: {{.EndReason}}</p><p>Unavailable: {{range .Availability}}{{.}}; {{end}}</p><p>Sources: {{template "refs" .BoundReferences}}{{if gt .OmittedReferences 0}}<em>+{{.OmittedReferences}} more in JSON</em>{{end}}</p><p>Work crossing host/inferred boundary: {{template "refs" .BoundCrossing}}{{if gt .OmittedCrossing 0}}<em>+{{.OmittedCrossing}} more in JSON</em>{{end}}</p><p>Observed host materialization-scope union (not GPU completion): {{range .MaterializationRanges}}{{.Journal}} {{.Start}}–{{.End}} ns; {{else}}unavailable{{end}}</p><p>Materialization sources: {{template "refs" .BoundMatRefs}}{{if gt .OmittedMatRefs 0}}<em>+{{.OmittedMatRefs}} more in JSON</em>{{end}}</p></details>{{else}}<p>No intervals with this provenance.</p>{{end}}
<h2>Inferred kernel-marker intervals</h2><p>These are separate diagnostic intervals, with no observed delivery or materialization.</p>{{range .BoundInferred}}<details{{if .RelSpan.OK}} data-rel-start="{{.RelSpan.Start}}" data-rel-end="{{.RelSpan.End}}"{{end}}><summary>{{.Journal}} {{.Phase}} token {{.Index}} [{{.Provenance}}]{{if .RelSpan.OK}} <button type="button" class="tl-zoom-link" data-rel-start="{{.RelSpan.Start}}" data-rel-end="{{.RelSpan.End}}">zoom</button>{{end}}</summary>{{template "metrics" .BoundMetrics}}<p>Delivered timestamp: {{with .Delivery}}{{.}}{{else}}unavailable{{end}}; host scope to delivery: {{with .DeliveryLatency}}{{.}} ns{{else}}unavailable{{end}}; termination: {{.EndReason}}</p><p>Unavailable: {{range .Availability}}{{.}}; {{end}}</p><p>Sources: {{template "refs" .BoundReferences}}{{if gt .OmittedReferences 0}}<em>+{{.OmittedReferences}} more in JSON</em>{{end}}</p><p>Work crossing host/inferred boundary: {{template "refs" .BoundCrossing}}{{if gt .OmittedCrossing 0}}<em>+{{.OmittedCrossing}} more in JSON</em>{{end}}</p><p>Observed host materialization-scope union (not GPU completion): {{range .MaterializationRanges}}{{.Journal}} {{.Start}}–{{.End}} ns; {{else}}unavailable{{end}}</p><p>Materialization sources: {{template "refs" .BoundMatRefs}}{{if gt .OmittedMatRefs 0}}<em>+{{.OmittedMatRefs}} more in JSON</em>{{end}}</p></details>{{else}}<p>No intervals with this provenance.</p>{{end}}
</section>
<section id="hierarchy" class="evidence-pane">
<h2>Phase → token → layer → operation → activity</h2><p>Each parent computes unique contributing records; do not sum parents and children. Activity union intervals remain separate by device and journal.</p><div class="record-tools" hidden>
  <label for="tree-filter">Find in hierarchy</label>
  <input type="search" id="tree-filter" placeholder="Operation, kernel or provenance">
  <output id="tree-count" for="tree-filter"></output>
</div>
<div class="tree-nodes">{{template "node" .BoundHierarchy}}</div>
</section>
<section id="records" class="evidence-pane">
<h2>Referenced raw records</h2>{{if gt .OmittedRaw 0}}<p class="tl-note">Showing {{len .BoundRaw}} of {{len .Raw}} referenced raw records (all ranges plus longest activities; {{.OmittedRaw}} omitted from HTML, full set retained in JSON output).</p>{{end}}
<div class="record-tools" hidden>
  <label for="record-filter">Find records</label>
  <input type="search" id="record-filter" placeholder="Name, journal, sequence or timestamp">
  <output id="record-count" for="record-filter"></output>
</div>
<div class="raw-scroll" tabindex="0" aria-label="Referenced raw records">
<table><thead><tr><th>Journal / kind / index</th><th>Raw record sequence</th><th>Name / original metadata</th><th>Start ns</th><th>End ns</th><th>Process / thread</th></tr></thead><tbody>{{range .BoundRaw}}<tr id="{{refID .Reference}}" class="raw-row" data-ref-id="{{refID .Reference}}" data-rel-start="{{relNS $origin .Start}}" data-rel-end="{{relNS $origin .End}}"><td>{{.Reference.Journal}} / {{.Reference.Kind}} / {{.Reference.Index}}</td><td>{{if .Sequence}}{{.Sequence}}{{else}}unavailable for derived range{{end}}</td><td>{{.Name}}</td><td>{{.Start}}</td><td>{{.End}}</td><td>{{.Process}} / {{.Thread}}</td></tr>{{end}}</tbody></table></div>
</section>
{{define "refs"}}{{range .}}<a href="#{{refID .}}">{{.Journal}}:{{.Kind}}:{{.Index}}</a> {{end}}{{end}}
{{define "metrics"}}<p>Summed kernel work: {{.KernelSumNanos}} ns / {{.KernelCount}} kernels; sum of per-journal host unions: {{.HostUnionNanos}} ns. {{with .GPUSpan}}Single-device/journal GPU span: {{.Start}}–{{.End}} ns.{{else}}Single-device/journal GPU span unavailable.{{end}}</p><details><summary>Recorded activity unions and host intervals</summary>{{range $device,$spans:=.GPUUnion}}<p>Device {{$device}}: {{range $spans}}{{.Journal}} {{.Start}}–{{.End}} ns; {{end}}</p>{{end}}{{if gt .OmittedUnions 0}}<p class="tl-note">+{{.OmittedUnions}} additional activity union spans omitted from HTML (retained in JSON).</p>{{end}}<p>Host scopes: {{range .HostRanges}}{{.Journal}} {{.Start}}–{{.End}} ns; {{end}}</p>{{if gt .OmittedHost 0}}<p class="tl-note">+{{.OmittedHost}} additional host intervals omitted from HTML (retained in JSON).</p>{{end}}</details>{{end}}
{{define "node"}}<details class="tree-node"><summary>
<span class="tree-time">{{fmtNS .Metrics.KernelSumNanos}} summed</span>
<span class="tree-kind">{{.Kind}}</span> <span class="tree-label">{{.Label}}</span> <span class="tree-origin">[{{.Provenance}}]</span>
</summary>{{template "metrics" .Metrics}}<p>Sources: {{template "refs" .References}}{{if gt .OmittedReferences 0}}<em>+{{.OmittedReferences}} more in JSON</em>{{end}}</p>{{if gt .OmittedChildren 0}}<p class="tl-note">Showing top {{len .Children}} children by duration ({{.OmittedChildren}} omitted from HTML, full hierarchy retained in JSON).</p>{{end}}{{range .Children}}{{template "node" .}}{{end}}</details>{{end}}
{{define "diagnostics"}}
<details class="diag-panel" id="overview-diagnostics"{{if .HasAny}} open{{end}}>
  <summary>
    <span>Diagnostics</span>
    <span class="diag-badge {{if .HasAny}}diag-badge-info{{else}}diag-badge-muted{{end}}">{{.ActiveCount}}/4 active</span>
    {{if .HasHostStraggler}}<span class="diag-badge diag-badge-warn">host-straggler-cause</span>{{end}}
    {{if .HasLateStartComm}}<span class="diag-badge {{if .LateStartComm.Summary.Straggler}}diag-badge-warn{{else}}diag-badge-ok{{end}}">late-start-comm-kernel</span>{{end}}
    {{if .HasPMSampling}}<span class="diag-badge diag-badge-info">pm-sampling</span>{{end}}
    {{if .HasOverhead}}<span class="diag-badge {{taxClass .Overhead.Summary.TaxLevel}}">overhead: {{.Overhead.Summary.TaxLevel}}</span>{{end}}
  </summary>
  <div class="diag-grid">
    <section class="diag-card" id="diag-host-straggler">
      <div class="diag-card-head">
        <h3>Host straggler cause</h3>
        {{if .HasHostStraggler}}
        <span class="diag-badge diag-badge-warn">{{.HostStraggler.Summary.LateArrivals}} late arrivals &middot; {{fmtNS .HostStraggler.Summary.TotalLagNanos}}</span>
        {{else}}
        <span class="diag-badge diag-badge-muted">none detected</span>
        {{end}}
      </div>
      {{if .HasHostStraggler}}
      {{if .HostStraggler.Finding}}<p class="diag-finding">{{demangle .HostStraggler.Finding}}</p>{{end}}
      {{if .HostStraggler.Recommendation}}<p class="diag-rec">{{demangle .HostStraggler.Recommendation}}</p>{{end}}
      {{if gt (len .HostStraggler.Summary.Causes) 0}}
      <table class="diag-table">
        <tr><th>Cause</th><th class="diag-num">Attributed lag</th><th class="diag-num">Share</th><th class="diag-num">Arrivals</th><th>Top names</th></tr>
        {{range .HostStraggler.Summary.Causes}}<tr><td><code>{{.Kind}}</code></td><td class="diag-num">{{fmtNS .AttributedLagNanos}}</td><td class="diag-num">{{pct .SharePct}}</td><td class="diag-num">{{.ArrivalCount}}</td><td>{{if gt (len .TopNames) 0}}<code>{{demangle (joinStr .TopNames ", ")}}</code>{{else}}&ndash;{{end}}</td></tr>{{end}}
      </table>
      {{end}}
      {{if gt (len .HostStraggler.Summary.ByRank) 0}}
      <div class="diag-pills">
        {{range .HostStraggler.Summary.ByRank}}<span class="tl-pill"><strong>{{.Name}}</strong> {{.LateArrivals}} late ({{fmtNS .TotalLagNanos}}){{if gt .RunqueueWaitNanos 0}} &middot; runq {{fmtNS .RunqueueWaitNanos}}{{end}}</span>{{end}}
      </div>
      {{end}}
      {{else}}
      <p class="diag-empty">None detected (requires a multi-rank capture with &ge;50 us pre-collective arrival lag).</p>
      {{end}}
    </section>

    <section class="diag-card" id="diag-late-start-comm">
      <div class="diag-card-head">
        <h3>Late-start comm kernel</h3>
        {{if .HasLateStartComm}}
          {{if .LateStartComm.Summary.Straggler}}
          <span class="diag-badge diag-badge-warn">straggler: {{.LateStartComm.Summary.Straggler}} ({{.LateStartComm.Summary.Agreement}})</span>
          {{else}}
          <span class="diag-badge diag-badge-ok">no consistent straggler</span>
          {{end}}
        {{else}}
        <span class="diag-badge diag-badge-muted">none detected</span>
        {{end}}
      </div>
      {{if .HasLateStartComm}}
      <div class="diag-pills">
        <span class="tl-pill">Matched <strong>{{.LateStartComm.Summary.MatchedCollectives}}</strong></span>
        <span class="tl-pill">Significant (&ge;{{fmtNS .LateStartComm.Summary.MinDelayNanos}}) <strong>{{.LateStartComm.Summary.SignificantCollectives}}</strong></span>
        {{with .LateStartComm.ClockUncertainty}}<span class="tl-pill">Max clock uncertainty <strong>{{fmtF1 .MaxUncertaintyUs}} us</strong></span>{{end}}
      </div>
      {{if .LateStartComm.Finding}}<p class="diag-finding">{{.LateStartComm.Finding}}</p>{{end}}
      {{if .LateStartComm.Recommendation}}<p class="diag-rec">{{.LateStartComm.Recommendation}}</p>{{end}}
      <table class="diag-table">
        <tr><th>Rank</th><th class="diag-num">Late-start</th><th class="diag-num">Share</th><th class="diag-num">Mean delay</th><th class="diag-num">P95 delay</th><th class="diag-num">Max delay</th></tr>
        {{range .LateStartComm.Summary.Ranks}}<tr><td>{{.Name}}</td><td class="diag-num">{{.LateStartCount}}</td><td class="diag-num">{{pct .LastSharePct}}</td><td class="diag-num">{{fmtNS .MeanStartDelayNanos}}</td><td class="diag-num">{{fmtNS .P95StartDelayNanos}}</td><td class="diag-num">{{fmtNS .MaxStartDelayNanos}}</td></tr>{{end}}
      </table>
      {{else}}
      <p class="diag-empty">None detected (requires a multi-rank capture with matched collective kernels).</p>
      {{end}}
    </section>

    <section class="diag-card" id="diag-pm-sampling">
      <div class="diag-card-head">
        <h3>PM sampling</h3>
        {{if .HasPMSampling}}
        <span class="diag-badge diag-badge-info">{{.PMSampling.AlignedSamples}}/{{.PMSampling.Samples}} aligned samples</span>
        {{else}}
        <span class="diag-badge diag-badge-muted">not collected</span>
        {{end}}
      </div>
      {{if .HasPMSampling}}
      <div class="diag-pills">
        {{with .PMSampling.SMActivePct}}<span class="tl-pill">SM active <strong>{{pct .Mean}}</strong> (p95 {{pct .P95}}, max {{pct .Max}})</span>{{end}}
        {{with .PMSampling.TensorPipePct}}<span class="tl-pill">Tensor pipe <strong>{{pct .Mean}}</strong> (p95 {{pct .P95}}, max {{pct .Max}})</span>{{end}}
        {{with .PMSampling.NVLinkThroughputGBps}}<span class="tl-pill">NVLink <strong>{{fmtF2 .}} GB/s</strong></span>{{end}}
      </div>
      {{if gt (len .PMSampling.Metrics) 0}}
      <table class="diag-table">
        <tr><th>Metric</th><th class="diag-num">Samples</th><th class="diag-num">Mean</th><th class="diag-num">P50</th><th class="diag-num">P95</th><th class="diag-num">Max</th></tr>
        {{range .PMSampling.Metrics}}<tr><td><code>{{.Name}}</code></td><td class="diag-num">{{.Samples}}</td><td class="diag-num">{{fmtG3 .Mean}}</td><td class="diag-num">{{fmtG3 .P50}}</td><td class="diag-num">{{fmtG3 .P95}}</td><td class="diag-num">{{fmtG3 .Max}}</td></tr>{{end}}
      </table>
      {{end}}
      {{with .PMSampling.Overhead}}
      <p class="diag-empty">Collector: active={{.Active}}{{if gt .IntervalUS 0}} &middot; interval {{.IntervalUS}} us{{end}}{{if gt .DecodeNanos 0}} &middot; decode {{fmtUintNS .DecodeNanos}}{{end}}{{if gt .CollectionNanos 0}} &middot; collection {{fmtUintNS .CollectionNanos}}{{end}}{{if gt .Dropped 0}} &middot; {{.Dropped}} dropped{{end}}{{if gt .Overflows 0}} &middot; {{.Overflows}} overflows{{end}}{{if .Error}} &middot; error: {{.Error}}{{end}}</p>
      {{end}}
      {{else}}
      <p class="diag-empty">Not collected (opt-in <code>--pm-sampling</code> was disabled for this capture).</p>
      {{end}}
    </section>

    <section class="diag-card" id="diag-overhead">
      <div class="diag-card-head">
        <h3>Profiler overhead</h3>
        {{if .HasOverhead}}
        <span class="diag-badge {{taxClass .Overhead.Summary.TaxLevel}}">tax: {{.Overhead.Summary.TaxLevel}}</span>
        {{else}}
        <span class="diag-badge diag-badge-muted">not collected</span>
        {{end}}
      </div>
      {{if .HasOverhead}}
      <div class="diag-pills">
        <span class="tl-pill">Graph trace <strong>{{.Overhead.Summary.GraphTraceMode}}</strong></span>
        <span class="tl-pill">Ranks <strong>{{.Overhead.Summary.RankCount}}</strong></span>
        <span class="tl-pill">Records <strong>{{.Overhead.Summary.TotalRecords}}</strong> ({{fmtRate .Overhead.Summary.RecordsPerSec}})</span>
        <span class="tl-pill{{if gt .Overhead.Summary.DroppedRecords 0}} tl-pill-warn{{end}}">Dropped <strong>{{.Overhead.Summary.DroppedRecords}}</strong> ({{pct2 .Overhead.Summary.DropRatePct}})</span>
        {{if gt .Overhead.Summary.FlushCount 0}}<span class="tl-pill">Flushes <strong>{{.Overhead.Summary.FlushCount}}</strong> (tot {{fmtUintNS .Overhead.Summary.FlushTotalNanos}}, max {{fmtUintNS .Overhead.Summary.FlushMaxNanos}})</span>{{end}}
        {{if gt .Overhead.Summary.BufferFillMaxPct 0.0}}<span class="tl-pill">Max buf fill <strong>{{pct .Overhead.Summary.BufferFillMaxPct}}</strong></span>{{end}}
      </div>
      {{if gt (len .Overhead.Ranks) 0}}
      <table class="diag-table">
        <tr><th>Rank</th><th>Mode</th><th class="diag-num">Records</th><th class="diag-num">Rate</th><th class="diag-num">Dropped</th><th class="diag-num">Flushes</th><th class="diag-num">Flush max</th><th class="diag-num">Buf fill</th><th>Tax</th></tr>
        {{range .Overhead.Ranks}}<tr><td>{{.Rank}}</td><td><code>{{.GraphTraceMode}}</code></td><td class="diag-num">{{.TotalRecords}}</td><td class="diag-num">{{fmtRate .RecordsPerSec}}</td><td class="diag-num">{{.DroppedRecords}} ({{pct2 .DropRatePct}})</td><td class="diag-num">{{if gt .Flush.Count 0}}{{.Flush.Count}}{{else}}&ndash;{{end}}</td><td class="diag-num">{{if gt .Flush.MaxNanos 0}}{{fmtUintNS .Flush.MaxNanos}}{{else}}&ndash;{{end}}</td><td class="diag-num">{{if gt .Buffer.Buffers 0}}{{.Buffer.HighWater}}/{{.Buffer.Buffers}} ({{pct .Buffer.FillPct}}){{else}}&ndash;{{end}}</td><td><span class="diag-badge {{taxClass .TaxLevel}}">{{.TaxLevel}}</span></td></tr>{{end}}
      </table>
      {{end}}
      {{if gt (len .Overhead.Summary.Recommendations) 0}}
      <ul class="diag-list">{{range .Overhead.Summary.Recommendations}}<li>{{.}}</li>{{end}}</ul>
      {{end}}
      {{else}}
      <p class="diag-empty">Not collected (no journal or status overhead metadata available).</p>
      {{end}}
    </section>
  </div>
</details>
{{end}}
<script type="text/javascript">
(function(){
  const nav = document.getElementById("evidence-nav");
  const filter = document.getElementById("record-filter");
  const rows = Array.from(document.querySelectorAll("tr.raw-row"));
  const labels = ["Journal / kind / index", "Sequence", "", "Start (ns)", "End (ns)", "Process / thread"];
  const text = rows.map(row => {
    Array.from(row.cells).forEach((cell, i) => {
      if (labels[i]) cell.dataset.label = labels[i];
    });
    return row.textContent.toLowerCase();
  });
  function update() {
    const q = filter.value.trim().toLowerCase();
    let count = 0;
    rows.forEach((row, i) => {
      row.hidden = !text[i].includes(q);
      if (!row.hidden) count++;
    });
    document.getElementById("record-count").textContent = count + " of " + rows.length;
  }
  filter.parentElement.hidden = false;
  filter.addEventListener("input", update);
  update();

  // The hierarchy and raw table have independent size limits.
  for (const link of document.querySelectorAll('.evidence-pane a[href^="#raw-"]')) {
    if (!document.getElementById(link.hash.slice(1))) {
      link.replaceWith(link.textContent + " (omitted from HTML)");
    }
  }

  const treeFilter = document.getElementById("tree-filter");
  const nodes = Array.from(document.querySelectorAll(".tree-node"));
  const names = nodes.map(node => node.firstElementChild.textContent.toLowerCase());
  treeFilter.parentElement.hidden = !nodes.length;
  treeFilter.addEventListener("input", () => {
    const q = treeFilter.value.trim().toLowerCase();
    let count = 0;
    nodes.forEach((node, i) => {
      node.hidden = !names[i].includes(q);
      if (!node.hidden) count++;
    });
    // Work up from each match, opening just the path to it.
    for (let i = nodes.length - 1; q && i >= 0; i--) {
      const parent = nodes[i].parentElement.closest(".tree-node");
      if (!nodes[i].hidden && parent) {
        parent.hidden = false;
        parent.open = true;
      }
    }
    document.getElementById("tree-count").textContent = q ? count + " matches" : "";
  });

  function showPane(id) {
    for (const pane of document.querySelectorAll(".evidence-pane")) pane.hidden = pane.id !== id;
    for (const a of nav.querySelectorAll("a")) {
      if (a.hash === "#" + id) a.setAttribute("aria-current", "location");
      else a.removeAttribute("aria-current");
    }
  }
  function follow() {
    const target = document.getElementById(location.hash.slice(1));
    const pane = target?.closest(".evidence-pane");
    if (!pane) return;
    showPane(pane.id);
    if (target.matches(".raw-row")) {
      if (target.hidden) { filter.value = ""; update(); }
      target.scrollIntoView({block:"center"});
    } else nav.scrollIntoView({block:"start"});
  }
  showPane("diagnostics");
  window.addEventListener("hashchange", follow);
  nav.addEventListener("click", event => {
    if (event.target.hash === "#overview-timeline") return;
    if (event.target.hash === location.hash) { event.preventDefault(); follow(); }
  });
  follow();
{{if not .Timeline.Empty}}
(function(){
  "use strict";
  var DATA = {{.TimelineJSON}};
  var canvas = document.getElementById("tl-canvas");
  if (!canvas || !DATA || DATA.empty) return;
  var ctx = canvas.getContext("2d");
  var tooltip = document.getElementById("tl-tooltip");
  var ttTitle = document.getElementById("tl-tt-title");
  var ttMeta = document.getElementById("tl-tt-meta");
  var statusBox = document.getElementById("tl-status");
  var srcDrawer = document.getElementById("tl-src-drawer");
  var srcLoc = document.getElementById("tl-src-loc");
  var srcFunc = document.getElementById("tl-src-func");
  var srcBadge = document.getElementById("tl-src-badge");
  var srcStack = document.getElementById("tl-src-stack");
  var srcCode = document.getElementById("tl-src-code");
  var srcClose = document.getElementById("tl-src-close");

  var ranks = DATA.ranks || [];
  var skewEvents = DATA.skew_events || [];
  var streamsInit = DATA.streams || [];
  var hasProcStreams = streamsInit.some(function(s) { return s && (s.process || s.process_name); });
  var LABEL_W;
  var AXIS_H = 26;
  var ROW_H = 22;
  var ROW_GAP = 4;
  var SECTION_GAP = 8;

  var SCOPE_COLORS = {batch:"#c2410c",token:"#0284c7",phase:"#0f766e",nvtx:"#6b7280"};
  var HOST_COLORS = {go_launch:"#0d9488",py_launch:"#059669",py_scheduler:"#0d9488",py_tokenizer:"#8b5cf6",py_zmq:"#e11d48",py_gil:"#d97706",py_dispatch:"#0284c7",py_wall:"#475569",api_stall:"#ea580c"};
  var KERNEL_COLORS = {gemm:"#2563eb",attn:"#7c3aed",triton:"#0891b2",norm:"#16a34a",sample:"#db2777",elem:"#65a30d",comm:"#d97706",mem:"#475569",other:"#38bdf8"};

  var totalSpan = Math.max(1, DATA.span_ns || 1);
  var viewStart = 0;
  var viewEnd = totalSpan;
  var selectedRef = "";
  var selectedRange = null;
  var gapIdx = -1;
  var hoverX = -1;
  var hoverItem = null;
  var hitBoxes = [];

  var scopeRows = DATA.max_depth || 0;
  var hostSpans = DATA.host_spans || [];
  var hostRows = DATA.host_max_depth || 0;
  var hostLaneLabels = DATA.host_lane_labels || [];
  var sources = DATA.sources || {};
  var kernelToSite = {};
  Object.keys(sources).forEach(function(sid) {
    var s = sources[sid];
    if (s && s.kernel && !kernelToSite[s.kernel]) kernelToSite[s.kernel] = sid;
  });
  var streams = DATA.streams || [];
  var gaps = DATA.gaps || [];
  var scopes = DATA.scopes || [];
  var tokens = DATA.tokens || [];

  var totalH = AXIS_H + 10;
  if (scopeRows > 0) totalH += scopeRows * (ROW_H + ROW_GAP) + SECTION_GAP;
  if (skewEvents.length > 0) totalH += (ROW_H + ROW_GAP) + SECTION_GAP;
  if (hostRows > 0) totalH += hostRows * (ROW_H + ROW_GAP) + SECTION_GAP;
  if (streams.length > 0) totalH += streams.length * (ROW_H + ROW_GAP) + SECTION_GAP;
  if (totalH < 90) totalH = 90;

  function fmtDur(ns) {
    if (ns <= 0) return "0 ns";
    if (ns < 1e3) return Math.round(ns) + " ns";
    if (ns < 1e6) return (ns / 1e3).toFixed(1) + " \u00b5s";
    if (ns < 1e9) return (ns / 1e6).toFixed(2) + " ms";
    return (ns / 1e9).toFixed(2) + " s";
  }

  function fmtTick(ns, span) {
    if (span < 2e3) return Math.round(ns) + " ns";
    if (span < 2e6) return (ns / 1e3).toFixed(1) + " \u00b5s";
    if (span < 2e9) return (ns / 1e6).toFixed(2) + " ms";
    return (ns / 1e9).toFixed(2) + " s";
  }

  function clampView(s, e) {
    var minW = Math.min(totalSpan, 100);
    var w = Math.max(minW, Math.min(totalSpan, e - s));
    s = Math.max(0, s);
    e = s + w;
    if (e > totalSpan) { e = totalSpan; s = Math.max(0, totalSpan - w); }
    viewStart = s;
    viewEnd = e;
  }

  function zoomTo(s, e, refID) {
    var dur = Math.max(1, e - s);
    var pad = Math.max(dur * 0.15, 50);
    clampView(s - pad, e + pad);
    selectedRange = {start: s, end: e};
    if (refID !== undefined) selectedRef = refID;
    draw();
  }

  function firstVisibleIndex(arr, startNs) {
    var lo = 0, hi = arr.length;
    while (lo < hi) {
      var mid = (lo + hi) >> 1;
      if (arr[mid].end_ns < startNs) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }

  function draw() {
    var dpr = window.devicePixelRatio || 1;
    var cssW = canvas.parentElement.clientWidth || 900;
    LABEL_W = Math.min(Math.floor(cssW / 3), (ranks.length >= 2 || hasProcStreams) ? 220 : 168);
    canvas.style.height = totalH + "px";
    canvas.width = Math.floor(cssW * dpr);
    canvas.height = Math.floor(totalH * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    var plotW = Math.max(100, cssW - LABEL_W - 12);
    var span = Math.max(1, viewEnd - viewStart);
    var toX = function(ns) { return LABEL_W + ((ns - viewStart) / span) * plotW; };
    hitBoxes = [];

    // Background
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cssW, totalH);
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(0, 0, LABEL_W, totalH);
    ctx.strokeStyle = "#e2e8f0";
    ctx.beginPath();
    ctx.moveTo(LABEL_W, 0);
    ctx.lineTo(LABEL_W, totalH);
    ctx.stroke();

    // Time axis ticks
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(0, 0, cssW, AXIS_H);
    ctx.strokeStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(0, AXIS_H);
    ctx.lineTo(cssW, AXIS_H);
    ctx.stroke();

    var tickCount = Math.max(1, Math.min(10, Math.floor(plotW / 110)));
    var tickEnd = LABEL_W;
    ctx.font = "11px system-ui,sans-serif";
    ctx.textBaseline = "middle";
    for (var ti = 0; ti <= tickCount; ti++) {
      var t = viewStart + (span * ti) / tickCount;
      var tx = Math.round(toX(t)) + 0.5;
      ctx.strokeStyle = "#e2e8f0";
      ctx.beginPath();
      ctx.moveTo(tx, AXIS_H);
      ctx.lineTo(tx, totalH);
      ctx.stroke();
      ctx.fillStyle = "#475569";
      var lbl = fmtTick(t, span);
      var width = ctx.measureText(lbl).width;
      var lx = Math.min(cssW - width - 4, Math.max(LABEL_W + 2, tx - width/2));
      if (lx < tickEnd) continue;
      tickEnd = lx + width + 6;
      ctx.fillText(lbl, lx, AXIS_H / 2);
    }

    // Selected interval highlight band
    if (selectedRange) {
      var sx1 = Math.max(LABEL_W, toX(selectedRange.start));
      var sx2 = Math.min(LABEL_W + plotW, toX(selectedRange.end));
      if (sx2 > sx1) {
        ctx.fillStyle = "rgba(217, 119, 6, 0.12)";
        ctx.fillRect(sx1, AXIS_H, Math.max(2, sx2 - sx1), totalH - AXIS_H);
      }
    }

    var y = AXIS_H + 6;
    var gpuTopY = y;

    // NVTX / Scope lanes
    if (scopeRows > 0) {
      for (var d = 0; d < scopeRows; d++) {
        var ry = y + d * (ROW_H + ROW_GAP);
        ctx.fillStyle = "#334155";
        ctx.font = "11px system-ui,sans-serif";
        ctx.fillText(d === 0 ? "NVTX / Scopes" : "  depth " + d, 8, ry + ROW_H / 2);
      }
      for (var si = 0; si < scopes.length; si++) {
        var sc = scopes[si];
        if (sc.end_ns < viewStart || sc.start_ns > viewEnd) continue;
        var x1 = Math.max(LABEL_W, toX(sc.start_ns));
        var x2 = Math.min(LABEL_W + plotW, toX(sc.end_ns));
        var w = Math.max(1.5, x2 - x1);
        var sy = y + sc.depth * (ROW_H + ROW_GAP);
        ctx.fillStyle = SCOPE_COLORS[sc.kind] || SCOPE_COLORS.nvtx;
        ctx.fillRect(x1, sy, w, ROW_H);
        if (selectedRef && sc.ref_id === selectedRef) {
          ctx.strokeStyle = "#f59e0b";
          ctx.lineWidth = 2;
          ctx.strokeRect(x1 + 0.5, sy + 0.5, Math.max(1, w - 1), ROW_H - 1);
          ctx.lineWidth = 1;
        }
        if (w >= 34) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(x1 + 3, sy, w - 6, ROW_H);
          ctx.clip();
          ctx.fillStyle = "#ffffff";
          ctx.font = "11px system-ui,sans-serif";
          ctx.fillText(sc.label || sc.name, x1 + 4, sy + ROW_H / 2);
          ctx.restore();
        }
        hitBoxes.push({x: x1, y: sy, w: w, h: ROW_H, type: "scope", item: sc});
      }
      y += scopeRows * (ROW_H + ROW_GAP) + SECTION_GAP;
      gpuTopY = y;
      ctx.strokeStyle = "#cbd5e1";
      ctx.beginPath();
      ctx.moveTo(0, y - SECTION_GAP / 2);
      ctx.lineTo(cssW, y - SECTION_GAP / 2);
      ctx.stroke();
    }

    // Pinned Cross-Rank Skew track for multi-rank collective barriers
    if (skewEvents.length > 0) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(4, y, LABEL_W - 8, ROW_H);
      ctx.clip();
      ctx.fillStyle = "#9f1239";
      ctx.font = "600 11px system-ui,sans-serif";
      ctx.fillText("Cross-Rank Skew", 8, y + ROW_H / 2);
      ctx.restore();

      for (var ski = 0; ski < skewEvents.length; ski++) {
        var sk = skewEvents[ski];
        if (sk.end_ns < viewStart || sk.start_ns > viewEnd) continue;
        var skX1 = Math.max(LABEL_W, toX(sk.start_ns));
        var skMaxX = Math.min(LABEL_W + plotW, toX(sk.max_start_ns));
        var skEndX = Math.min(LABEL_W + plotW, toX(sk.end_ns));
        var barrierW = Math.max(4, skEndX - skX1);
        var skewW = Math.max(4, skMaxX - skX1);
        ctx.fillStyle = "rgba(217, 119, 6, 0.22)";
        ctx.fillRect(skX1, y, barrierW, ROW_H);
        ctx.fillStyle = "#e11d48";
        ctx.fillRect(skX1, y, skewW, ROW_H);
        ctx.strokeStyle = "#9f1239";
        ctx.strokeRect(skX1 + 0.5, y + 0.5, Math.max(3, barrierW - 1), ROW_H - 1);
        var lblX = skX1 + skewW + 5;
        if (lblX + 60 < LABEL_W + plotW) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(lblX, y, (LABEL_W + plotW) - lblX - 2, ROW_H);
          ctx.clip();
          ctx.fillStyle = "#881337";
          ctx.font = "600 11px system-ui,sans-serif";
          ctx.fillText(sk.label, lblX, y + ROW_H / 2);
          ctx.restore();
        }
        hitBoxes.push({x: skX1, y: y, w: Math.max(barrierW, skewW + 120), h: ROW_H, type: "skew", item: sk});
      }
      y += (ROW_H + ROW_GAP) + SECTION_GAP;
      gpuTopY = y;
      ctx.strokeStyle = "#cbd5e1";
      ctx.beginPath();
      ctx.moveTo(0, y - SECTION_GAP / 2);
      ctx.lineTo(cssW, y - SECTION_GAP / 2);
      ctx.stroke();
    }

    // Conditional Host track (Host · Go or Host · Python) aligned directly above GPU Idle Canyons
    if (hostRows > 0) {
      for (var hd = 0; hd < hostRows; hd++) {
        var hry = y + hd * (ROW_H + ROW_GAP);
        var hLbl = hostLaneLabels[hd] || (hd === 0 ? (DATA.host_label || "Host") : ("  lane " + hd));
        ctx.save();
        ctx.beginPath();
        ctx.rect(4, hry, LABEL_W - 8, ROW_H);
        ctx.clip();
        ctx.fillStyle = DATA.host_lang === "python" ? "#3730a3" : "#0f766e";
        ctx.font = (hd === 0 || hLbl.indexOf("PID ") >= 0) ? "600 11px system-ui,sans-serif" : "11px system-ui,sans-serif";
        ctx.fillText(hLbl, 8, hry + ROW_H / 2);
        ctx.restore();
      }
      for (var hi = 0; hi < hostSpans.length; hi++) {
        var hs = hostSpans[hi];
        if (hs.end_ns < viewStart || hs.start_ns > viewEnd) continue;
        var hx1 = Math.max(LABEL_W, toX(hs.start_ns));
        var hx2 = Math.min(LABEL_W + plotW, toX(hs.end_ns));
        var hw = Math.max(2, hx2 - hx1);
        var hsy = y + (hs.depth || 0) * (ROW_H + ROW_GAP);
        ctx.fillStyle = HOST_COLORS[hs.kind] || "#0d9488";
        ctx.fillRect(hx1, hsy, hw, ROW_H);
        if (hw >= 36) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(hx1 + 3, hsy, hw - 6, ROW_H);
          ctx.clip();
          ctx.fillStyle = "#ffffff";
          ctx.font = "11px system-ui,sans-serif";
          ctx.fillText(hs.label, hx1 + 4, hsy + ROW_H / 2);
          ctx.restore();
        }
        hitBoxes.push({x: hx1, y: hsy, w: hw, h: ROW_H, type: "host", item: hs});
      }
      y += hostRows * (ROW_H + ROW_GAP) + SECTION_GAP;
      gpuTopY = y;
      ctx.strokeStyle = "#cbd5e1";
      ctx.beginPath();
      ctx.moveTo(0, y - SECTION_GAP / 2);
      ctx.lineTo(cssW, y - SECTION_GAP / 2);
      ctx.stroke();
    }

    // GPU idle gap canyons (drawn per-device row when multi-device, or across GPU lanes)
    var gpuBotY = gpuTopY + streams.length * (ROW_H + ROW_GAP);
    var devRowBounds = {};
    for (var dbi = 0; dbi < streams.length; dbi++) {
      var dDev = streams[dbi].device;
      var dTop = y + dbi * (ROW_H + ROW_GAP);
      var dBot = dTop + ROW_H;
      if (!devRowBounds[dDev]) {
        devRowBounds[dDev] = {top: dTop, bot: dBot};
      } else {
        if (dTop < devRowBounds[dDev].top) devRowBounds[dDev].top = dTop;
        if (dBot > devRowBounds[dDev].bot) devRowBounds[dDev].bot = dBot;
      }
    }
    if (streams.length > 0 && gaps.length > 0) {
      for (var gi = 0; gi < gaps.length; gi++) {
        var g = gaps[gi];
        if (g.end_ns < viewStart || g.start_ns > viewEnd) continue;
        var gx1 = Math.max(LABEL_W, toX(g.start_ns));
        var gx2 = Math.min(LABEL_W + plotW, toX(g.end_ns));
        var gw = Math.max(2, gx2 - gx1);
        var gTop = gpuTopY - 2;
        var gBot = gpuBotY;
        if (DATA.multi_device && devRowBounds[g.device]) {
          gTop = devRowBounds[g.device].top;
          gBot = devRowBounds[g.device].bot;
        }
        ctx.fillStyle = gw >= 6 ? "rgba(220, 38, 38, 0.14)" : "rgba(220, 38, 38, 0.10)";
        ctx.fillRect(gx1, gTop, gw, Math.max(ROW_H, gBot - gTop));
        if (gw >= 6) {
          ctx.save();
          ctx.setLineDash([4, 3]);
          ctx.strokeStyle = "rgba(220, 38, 38, 0.65)";
          ctx.beginPath();
          ctx.moveTo(gx1 + 0.5, gTop);
          ctx.lineTo(gx1 + 0.5, gBot);
          ctx.moveTo(gx1 + gw - 0.5, gTop);
          ctx.lineTo(gx1 + gw - 0.5, gBot);
          ctx.stroke();
          ctx.restore();
        }
        if (gw >= 44) {
          ctx.fillStyle = "#991b1b";
          ctx.font = "600 11px system-ui,sans-serif";
          var gText = fmtDur(g.duration_ns);
          ctx.fillText(gText, gx1 + 4, gTop + ROW_H / 2);
        }
        hitBoxes.push({x: gx1, y: gTop, w: gw, h: Math.max(ROW_H, gBot - gTop), type: "gap", item: g});
      }
    }

    // GPU stream kernel lanes with client-side sub-pixel coalescing
    for (var sti = 0; sti < streams.length; sti++) {
      var st = streams[sti];
      var ky = y + sti * (ROW_H + ROW_GAP);
      ctx.save();
      ctx.beginPath();
      ctx.rect(4, ky, LABEL_W - 8, ROW_H);
      ctx.clip();
      ctx.fillStyle = "#1e293b";
      ctx.font = "11px system-ui,sans-serif";
      ctx.fillText(st.label, 8, ky + ROW_H / 2);
      ctx.restore();

      var ks = st.kernels || [];
      var idx = firstVisibleIndex(ks, viewStart);
      var bin = null;
      var flushBin = function() {
        if (!bin) return;
        var bw = Math.max(1.5, bin.x2 - bin.x1);
        ctx.fillStyle = KERNEL_COLORS[bin.family] || KERNEL_COLORS.other;
        ctx.fillRect(bin.x1, ky, bw, ROW_H);
        hitBoxes.push({
          x: bin.x1, y: ky, w: bw, h: ROW_H, type: "kernel",
          streamLabel: st.label,
          item: {
            name: bin.count > 1 ? (bin.count + " activities (" + bin.family + ")") : bin.first.name,
            family: bin.family,
            start_ns: bin.start_ns,
            end_ns: bin.end_ns,
            count: bin.count,
            parent: bin.first.parent,
            ref_id: bin.first.ref_id,
            site_id: bin.site_id || bin.first.site_id
          }
        });
        bin = null;
      };

      for (var ki = idx; ki < ks.length; ki++) {
        var k = ks[ki];
        if (k.start_ns > viewEnd) break;
        var kx1 = Math.max(LABEL_W, toX(k.start_ns));
        var kx2 = Math.min(LABEL_W + plotW, toX(k.end_ns));
        var kw = kx2 - kx1;
        if (kw < 1.5) {
          if (bin && kx1 - bin.x2 <= 1.0) {
            bin.x2 = Math.max(bin.x2, kx2);
            bin.end_ns = Math.max(bin.end_ns, k.end_ns);
            bin.count += (k.count || 1);
            if (bin.family !== k.family) bin.family = "other";
            if (!bin.site_id && k.site_id) bin.site_id = k.site_id;
          } else {
            flushBin();
            bin = {x1: kx1, x2: Math.max(kx1 + 1.5, kx2), start_ns: k.start_ns, end_ns: k.end_ns, count: k.count || 1, family: k.family, first: k, site_id: k.site_id || ""};
          }
          continue;
        }
        flushBin();
        ctx.fillStyle = KERNEL_COLORS[k.family] || KERNEL_COLORS.other;
        ctx.fillRect(kx1, ky, kw, ROW_H);
        if (k.site_id) {
          ctx.fillStyle = "#14b8a6";
          ctx.fillRect(kx1, ky, kw, 2.5);
        }
        if (selectedRef && k.ref_id === selectedRef) {
          ctx.strokeStyle = "#f59e0b";
          ctx.lineWidth = 2;
          ctx.strokeRect(kx1 + 0.5, ky + 0.5, Math.max(1, kw - 1), ROW_H - 1);
          ctx.lineWidth = 1;
        } else if (kw >= 4) {
          ctx.strokeStyle = "rgba(255,255,255,0.45)";
          ctx.strokeRect(kx1 + 0.5, ky + 0.5, kw - 1, ROW_H - 1);
        }
        if (kw >= 36) {
          ctx.save();
          ctx.beginPath();
          ctx.rect(kx1 + 3, ky, kw - 6, ROW_H);
          ctx.clip();
          ctx.fillStyle = "#ffffff";
          ctx.font = "11px system-ui,sans-serif";
          ctx.fillText(k.name, kx1 + 4, ky + ROW_H / 2);
          ctx.restore();
        }
        hitBoxes.push({x: kx1, y: ky, w: kw, h: ROW_H, type: "kernel", streamLabel: st.label, item: k});
      }
      flushBin();
    }

    // Hover crosshair
    if (hoverX >= LABEL_W && hoverX <= LABEL_W + plotW) {
      ctx.strokeStyle = "rgba(15, 23, 42, 0.35)";
      ctx.beginPath();
      ctx.moveTo(hoverX + 0.5, AXIS_H);
      ctx.lineTo(hoverX + 0.5, totalH);
      ctx.stroke();
    }
  }

  function findHit(mx, my) {
    // Search reverse so foreground items (kernels/scopes) win over background gaps.
    for (var i = hitBoxes.length - 1; i >= 0; i--) {
      var b = hitBoxes[i];
      if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) {
        return b;
      }
    }
    return null;
  }

  function showTooltip(hit, clientX, clientY) {
    if (!hit) {
      tooltip.style.display = "none";
      return;
    }
    var it = hit.item;
    var lines = [];
    if (hit.type === "scope") {
      ttTitle.textContent = it.name || it.label;
      lines.push("Scope: " + it.kind + " (depth " + it.depth + ")");
      lines.push("Start: +" + fmtDur(it.start_ns) + "  |  Duration: " + fmtDur(it.end_ns - it.start_ns));
      if (it.process || it.thread) lines.push("Process / thread: " + (it.process || 0) + " / " + (it.thread || 0));
      if (it.parent) lines.push("Parent: " + it.parent);
      if (it.ref_id) lines.push("Click to jump to raw record");
    } else if (hit.type === "host") {
      ttTitle.textContent = it.label;
      var kindLabel = it.category || (it.kind === "api_stall" ? "Blocking CUDA API" : (DATA.host_label || "Host call site"));
      lines.push((DATA.host_label || "Host track") + ": " + kindLabel + (it.provenance ? " [" + it.provenance + "]" : ""));
      lines.push("Start: +" + fmtDur(it.start_ns) + "  |  Duration: " + fmtDur(it.end_ns - it.start_ns));
      if (it.process || it.thread) {
        var procTxt = it.process_role ? (it.process_role + " (PID " + (it.process || 0) + ")") : ("PID " + (it.process || 0));
        lines.push("Process / thread: " + procTxt + " / TID " + (it.thread || 0));
      }
      if (it.site_id && sources[it.site_id]) {
        var hs = sources[it.site_id];
        var langLbl = hs.lang === "python" ? "Python" : "Go";
        lines.push(langLbl + " source: " + hs.file + ":" + hs.line + " (" + hs.func + ")");
        lines.push("Click to inspect " + langLbl + " source");
      }
    } else if (hit.type === "kernel") {
      ttTitle.textContent = it.name;
      lines.push("Family: " + it.family + "  |  " + hit.streamLabel);
      lines.push("Start: +" + fmtDur(it.start_ns) + "  |  Duration: " + fmtDur(it.end_ns - it.start_ns));
      if (it.count && it.count > 1) lines.push("Coalesced activities: " + it.count);
      if (it.parent) lines.push("Parent scope: " + it.parent);
      if (it.site_id && sources[it.site_id]) {
        var ks = sources[it.site_id];
        var kLang = ks.lang === "python" ? "Python" : "Go";
        lines.push(kLang + " site: " + ks.func + " (" + ks.file + ":" + ks.line + ") [" + ks.provenance + "]");
      }
      if (it.ref_id) lines.push("Click to inspect" + (it.site_id ? " source & raw record" : " raw record"));
    } else if (hit.type === "skew") {
      ttTitle.textContent = it.label;
      lines.push("Barrier: " + it.kernel + " (" + it.participating_ranks + "/" + (it.world_size || it.participating_ranks) + " ranks)");
      lines.push("Arrival skew: " + it.skew_text + " (Earliest: Rank " + it.early_rank + " \u2192 Straggler: " + it.straggler_label + ")");
      lines.push("Window: +" + fmtDur(it.start_ns) + " \u2013 +" + fmtDur(it.end_ns));
      if (it.straggler_host_label) lines.push("Straggler Host: " + it.straggler_host_label);
      if (it.straggler_idle_ns) lines.push("Straggler pre-barrier idle: " + fmtDur(it.straggler_idle_ns));
      lines.push("Click to zoom & inspect straggler stall");
    } else if (hit.type === "gap") {
      ttTitle.textContent = it.label || ("GPU idle " + fmtDur(it.duration_ns));
      lines.push("Device " + it.device + " idle canyon");
      lines.push("Start: +" + fmtDur(it.start_ns) + "  |  Duration: " + fmtDur(it.duration_ns));
      lines.push("Click to zoom to gap");
    }
    ttMeta.textContent = lines.join("\n");
    tooltip.style.display = "block";
    var tw = tooltip.offsetWidth || 260;
    var th = tooltip.offsetHeight || 80;
    var left = Math.min(window.innerWidth - tw - 12, clientX + 14);
    var top = Math.min(window.innerHeight - th - 12, clientY + 14);
    tooltip.style.left = Math.max(8, left) + "px";
    tooltip.style.top = Math.max(8, top) + "px";
  }

  function setStatus(msg) {
    if (!statusBox) return;
    if (!msg) {
      statusBox.style.display = "none";
      statusBox.textContent = "";
      return;
    }
    statusBox.textContent = msg;
    statusBox.style.display = "block";
  }

  function openSourceDrawer(siteID) {
    if (!srcDrawer || !siteID || !sources[siteID]) return false;
    var s = sources[siteID];
    srcLoc.textContent = s.file + ":" + s.line;
    srcFunc.textContent = s.func ? (" \u2014 " + s.func) : "";
    srcBadge.textContent = s.provenance || "static_source";
    srcBadge.className = "tl-src-badge " + (s.provenance === "dynamic_stack" ? "tl-src-badge-dyn" : (s.provenance === "wall_stack_snapshot" ? "tl-src-badge-wall" : (s.provenance === "static_source_ambiguous" ? "tl-src-badge-amb" : "tl-src-badge-stat")));
    var metaLines = [];
    if (s.category) metaLines.push("Category: " + s.category);
    if (s.kernel) metaLines.push("Matched symbol: " + s.kernel);
    if (s.stack && s.stack.length) metaLines.push("Stack: " + s.stack.join(" \u2192 "));
    if (s.ambiguous && s.ambiguous.length) metaLines.push("Other candidate sites: " + s.ambiguous.join(", "));
    if (metaLines.length) {
      srcStack.textContent = metaLines.join("\n");
      srcStack.style.display = "block";
    } else {
      srcStack.textContent = "";
      srcStack.style.display = "none";
    }
    while (srcCode.firstChild) srcCode.removeChild(srcCode.firstChild);
    if (s.snippet && s.snippet.lines && s.snippet.lines.length) {
      for (var i = 0; i < s.snippet.lines.length; i++) {
        var lno = s.snippet.start_line + i;
        var row = document.createElement("div");
        row.className = "tl-src-line" + (lno === s.snippet.focus_line ? " tl-src-line-focus" : "");
        var num = document.createElement("span");
        num.className = "tl-src-lno";
        num.textContent = String(lno);
        var txt = document.createElement("span");
        txt.className = "tl-src-txt";
        txt.textContent = s.snippet.lines[i];
        row.appendChild(num);
        row.appendChild(txt);
        srcCode.appendChild(row);
      }
    } else {
      var emptyRow = document.createElement("div");
      emptyRow.className = "tl-src-line";
      emptyRow.textContent = "(source snippet unavailable)";
      srcCode.appendChild(emptyRow);
    }
    srcDrawer.style.display = "block";
    return true;
  }

  if (srcClose) {
    srcClose.addEventListener("click", function() {
      if (srcDrawer) srcDrawer.style.display = "none";
    });
  }

  function highlightRow(refID, item) {
    if (!refID) return;
    var prev = document.querySelectorAll(".tl-highlight");
    for (var i = 0; i < prev.length; i++) prev[i].classList.remove("tl-highlight");
    var el = document.getElementById(refID);
    if (!el) {
      if (item) {
        setStatus("Selected: " + (item.name || item.label || refID) + " (+" + fmtDur(item.start_ns) + ", " + fmtDur(item.end_ns - item.start_ns) + ") — raw row omitted from capped HTML table (retained in JSON output).");
      }
      return;
    }
    setStatus("");
    if (location.hash !== "#" + refID) history.replaceState(null, "", "#" + refID);
    follow();

    var p = el.parentElement;
    while (p) {
      if (p.tagName === "DETAILS") p.open = true;
      p = p.parentElement;
    }
    el.classList.add("tl-highlight");

  }

  // Mouse interactions: wheel zoom, drag pan, hover tooltip, click highlight
  var dragging = false, moved = false, dragStartX = 0, dragViewStart = 0, dragViewEnd = 0;

  canvas.addEventListener("keydown", function(ev) {
    var span = viewEnd - viewStart;
    var center = (viewStart + viewEnd) / 2;
    switch (ev.key) {
    case "Home": document.getElementById("tl-reset").click(); break;
    case "ArrowLeft": clampView(viewStart - span/4, viewEnd - span/4); break;
    case "ArrowRight": clampView(viewStart + span/4, viewEnd + span/4); break;
    case "+": case "=": case "-":
      var half = Math.min(totalSpan, Math.max(100, span * (ev.key === "-" ? 1.5 : 0.65))) / 2;
      clampView(center - half, center + half);
      break;
    default: return;
    }
    ev.preventDefault();
    draw();
  });

  canvas.addEventListener("wheel", function(ev) {
    ev.preventDefault();
    var rect = canvas.getBoundingClientRect();
    var mx = ev.clientX - rect.left;
    var plotW = Math.max(100, rect.width - LABEL_W - 12);
    var frac = Math.max(0, Math.min(1, (mx - LABEL_W) / plotW));
    var anchor = viewStart + frac * (viewEnd - viewStart);
    var factor = ev.deltaY < 0 ? 0.78 : 1.28;
    var newSpan = Math.max(Math.min(totalSpan, 100), Math.min(totalSpan, (viewEnd - viewStart) * factor));
    clampView(anchor - frac * newSpan, anchor + (1 - frac) * newSpan);
    draw();
  }, {passive: false});

  canvas.addEventListener("mousedown", function(ev) {
    if (ev.button !== 0) return;
    dragging = true;
    moved = false;
    dragStartX = ev.clientX;
    dragViewStart = viewStart;
    dragViewEnd = viewEnd;
    canvas.classList.add("dragging");
  });

  window.addEventListener("mousemove", function(ev) {
    var rect = canvas.getBoundingClientRect();
    if (dragging) {
      var dx = ev.clientX - dragStartX;
      if (Math.abs(dx) > 4) moved = true;
      var plotW = Math.max(100, rect.width - LABEL_W - 12);
      var dt = -(dx / plotW) * (dragViewEnd - dragViewStart);
      clampView(dragViewStart + dt, dragViewEnd + dt);
      tooltip.style.display = "none";
      draw();
      return;
    }
    if (ev.clientX >= rect.left && ev.clientX <= rect.right && ev.clientY >= rect.top && ev.clientY <= rect.bottom) {
      var mx = ev.clientX - rect.left;
      var my = ev.clientY - rect.top;
      hoverX = mx;
      hoverItem = findHit(mx, my);
      showTooltip(hoverItem, ev.clientX, ev.clientY);
      draw();
    } else if (hoverX >= 0) {
      hoverX = -1;
      hoverItem = null;
      tooltip.style.display = "none";
      draw();
    }
  });

  window.addEventListener("mouseup", function(ev) {
    if (!dragging) return;
    dragging = false;
    canvas.classList.remove("dragging");
    if (!moved) {
      var rect = canvas.getBoundingClientRect();
      var hit = findHit(ev.clientX - rect.left, ev.clientY - rect.top);
      if (hit) {
        if (hit.type === "gap") {
          zoomTo(hit.item.start_ns, hit.item.end_ns, "");
        } else if (hit.type === "skew") {
          var skS = hit.item.start_ns;
          if (hit.item.straggler_host_start_ns && hit.item.straggler_host_start_ns < skS) skS = hit.item.straggler_host_start_ns;
          if (hit.item.straggler_gap_start_ns && hit.item.straggler_gap_start_ns < skS) skS = hit.item.straggler_gap_start_ns;
          zoomTo(skS, hit.item.end_ns, hit.item.straggler_ref_id || "");
          if (hit.item.straggler_site_id) openSourceDrawer(hit.item.straggler_site_id);
          var skMsg = hit.item.label;
          if (hit.item.straggler_host_label) skMsg += " \u2014 linked to " + hit.item.straggler_label + " Host: " + hit.item.straggler_host_label;
          else if (hit.item.straggler_idle_ns) skMsg += " \u2014 pre-barrier GPU idle: " + fmtDur(hit.item.straggler_idle_ns);
          setStatus(skMsg);
        } else if (hit.type === "host") {
          selectedRange = {start: hit.item.start_ns, end: hit.item.end_ns};
          draw();
          if (hit.item.site_id) openSourceDrawer(hit.item.site_id);
          if (hit.item.ref_id) highlightRow(hit.item.ref_id, hit.item);
        } else if (hit.item) {
          if (hit.item.site_id) openSourceDrawer(hit.item.site_id);
          if (hit.item.ref_id) {
            selectedRef = hit.item.ref_id;
            selectedRange = {start: hit.item.start_ns, end: hit.item.end_ns};
            draw();
            highlightRow(hit.item.ref_id, hit.item);
          }
        }
      }
    }
  });

  canvas.addEventListener("dblclick", function() {
    selectedRange = null;
    clampView(0, totalSpan);
    draw();
  });

  // Buttons & dropdown controls
  document.getElementById("tl-reset").addEventListener("click", function() {
    selectedRange = null;
    selectedRef = "";
    gapIdx = -1;
    clampView(0, totalSpan);
    draw();
  });

  var maxSkewBtn = document.getElementById("tl-max-skew");
  if (maxSkewBtn) {
    maxSkewBtn.addEventListener("click", function() {
      if (!skewEvents.length) return;
      var best = skewEvents[0];
      for (var i = 1; i < skewEvents.length; i++) {
        if (skewEvents[i].skew_ns > best.skew_ns) best = skewEvents[i];
      }
      var s = best.start_ns;
      if (best.straggler_host_start_ns && best.straggler_host_start_ns < s) s = best.straggler_host_start_ns;
      if (best.straggler_gap_start_ns && best.straggler_gap_start_ns < s) s = best.straggler_gap_start_ns;
      zoomTo(s, best.end_ns, best.straggler_ref_id || "");
      if (best.straggler_site_id) openSourceDrawer(best.straggler_site_id);
      setStatus(best.label + (best.straggler_host_label ? (" \u2014 linked to " + best.straggler_label + " Host: " + best.straggler_host_label) : ""));
    });
  }

  document.getElementById("tl-largest-gap").addEventListener("click", function() {
    if (!gaps.length) return;
    var best = 0;
    for (var i = 1; i < gaps.length; i++) {
      if (gaps[i].duration_ns > gaps[best].duration_ns) best = i;
    }
    gapIdx = best;
    zoomTo(gaps[best].start_ns, gaps[best].end_ns, "");
  });

  document.getElementById("tl-prev-gap").addEventListener("click", function() {
    if (!gaps.length) return;
    gapIdx = gapIdx <= 0 ? gaps.length - 1 : gapIdx - 1;
    zoomTo(gaps[gapIdx].start_ns, gaps[gapIdx].end_ns, "");
  });

  document.getElementById("tl-next-gap").addEventListener("click", function() {
    if (!gaps.length) return;
    gapIdx = (gapIdx + 1) % gaps.length;
    zoomTo(gaps[gapIdx].start_ns, gaps[gapIdx].end_ns, "");
  });

  document.getElementById("tl-token-select").addEventListener("change", function(ev) {
    var v = ev.target.value;
    if (v === "") return;
    var tok = tokens[Number(v)];
    if (tok) zoomTo(tok.start_ns, tok.end_ns, tok.ref_id || "");
  });

  // Clicking a table row or token zoom button zooms the timeline to that interval
  var rows = document.querySelectorAll("tr.raw-row");
  for (var ri = 0; ri < rows.length; ri++) {
    rows[ri].tabIndex = 0;
    rows[ri].addEventListener("keydown", function(ev) {
      if (ev.key === "Enter") this.click();
    });
    rows[ri].addEventListener("click", function() {
      var s = Number(this.getAttribute("data-rel-start"));
      var e = Number(this.getAttribute("data-rel-end"));
      var id = this.getAttribute("data-ref-id") || "";
      if (isFinite(s) && isFinite(e) && e > s) {
        var prev = document.querySelectorAll(".tl-highlight");
        for (var j = 0; j < prev.length; j++) prev[j].classList.remove("tl-highlight");
        this.classList.add("tl-highlight");
        zoomTo(s, Math.max(e, s + 1), id);
        var sec = document.getElementById("overview-timeline");
        if (sec) sec.scrollIntoView({behavior: "smooth", block: "nearest"});
        var nameCell = this.cells && this.cells[2] ? this.cells[2].textContent : "";
        if (nameCell && kernelToSite[nameCell]) {
          openSourceDrawer(kernelToSite[nameCell]);
        }
      }
    });
  }

  var zbtns = document.querySelectorAll(".tl-zoom-link");
  for (var zi = 0; zi < zbtns.length; zi++) {
    zbtns[zi].addEventListener("click", function(ev) {
      ev.stopPropagation();
      ev.preventDefault();
      var s = Number(this.getAttribute("data-rel-start"));
      var e = Number(this.getAttribute("data-rel-end"));
      if (isFinite(s) && isFinite(e) && e > s) {
        zoomTo(s, e, "");
        var sec = document.getElementById("overview-timeline");
        if (sec) sec.scrollIntoView({behavior: "smooth", block: "nearest"});
        var nameCell = this.cells && this.cells[2] ? this.cells[2].textContent : "";
        if (nameCell && kernelToSite[nameCell]) {
          openSourceDrawer(kernelToSite[nameCell]);
        }
      }
    });
  }

  window.addEventListener("resize", draw);
  draw();
})();
{{end}}
})();
</script>
</html>`))

func writeOverviewHTML(w io.Writer, result overviewResult) error {
	var tl overviewTimeline
	if result.timeline != nil {
		tl = *result.timeline
	} else {
		tl = buildOverviewTimelineFromResult(result)
	}
	tlJSON, err := marshalTimelineJSON(tl)
	if err != nil {
		return err
	}
	boundRaw, omittedRaw := boundRawForHTML(result.Raw)
	diag := result.Diagnostics
	if diag == nil && tl.PMSampling != nil {
		diag = &overviewDiagnostics{PMSampling: tl.PMSampling}
	}
	return overviewHTML.Execute(w, overviewHTMLData{
		overviewResult: result,
		Timeline:       tl,
		TimelineJSON:   tlJSON,
		Diagnostics:    diag,
		BoundHierarchy: boundNodeForHTML(result.Overview.Hierarchy),
		BoundTokens:    boundTokensForHTML(tl.OriginNanos, result.Overview.Tokens),
		BoundInferred:  boundTokensForHTML(tl.OriginNanos, result.Overview.Inferred),
		BoundRaw:       boundRaw,
		OmittedRaw:     omittedRaw,
	})
}
