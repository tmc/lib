package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"html/template"
	"io"
	"maps"
	"os"
	"regexp"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

type traceViewResult struct {
	Version        int               `json:"version"`
	Consumer       buildStamp        `json:"consumer"`
	Options        map[string]any    `json:"options,omitempty"`
	Schema         string            `json:"schema"`
	Input          string            `json:"input"`
	SHA256         string            `json:"sha256"`
	Kind           string            `json:"detected_type"`
	Backend        string            `json:"backend"`
	View           string            `json:"view"`
	State          string            `json:"state"`
	Validity       Validity          `json:"validity"`
	Qualifications map[string]string `json:"qualifications,omitempty"`
	Evidence       any               `json:"evidence"`
	Limits         []string          `json:"limits"`
}

func runTraceSummaryCommand(args []string) error { return runTraceSummary(args, os.Stdout) }
func runTraceSummary(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("trace summary", flag.ContinueOnError)
	fs.SetOutput(out)
	resourceLimits := registerTraceViewLimits(fs)
	jsonOutput := fs.Bool("json", false, "write versioned JSON")
	htmlPath := fs.String("html", "", "write standalone escaped HTML")
	shapePath := fs.String("shape", "", "bound shape receipt and original captures for comparison view")
	campaignPath := fs.String("campaign", "", "bound campaign receipt and retained controls for comparison view")
	view := fs.String("view", "overview", "overview (compact), detailed, tokens, operations, gaps, dependencies or comparison")
	top := fs.Int("top", 10, "maximum compact request, operation, shape and delta-group rows (1-100)")
	processor := fs.String("perfetto", "", "optional local Trace Processor v58.2 executable for exported trace summaries")
	domain := fs.String("domain", "driver", "submission API domain: driver or runtime")
	pattern := fs.String("iteration-marker", "", "raw kernel regex for separately inferred intervals")
	fs.Usage = func() {
		fmt.Fprintln(out, "Usage: cudaprof trace summary [-json] [-html FILE] [-view overview|detailed|tokens|operations|gaps|dependencies|comparison] [-domain driver|runtime] [-iteration-marker RE] INPUT")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if err := resourceLimits.validate(); err != nil {
		return err
	}
	out = &limitedExportWriter{Writer: out, remaining: resourceLimits.outputBytes}
	if fs.NArg() != 1 {
		return errors.New("usage: cudaprof trace summary [options] INPUT")
	}
	switch *view {
	case "overview", "detailed", "tokens", "operations", "gaps", "dependencies", "comparison":
	default:
		return fmt.Errorf("trace summary: invalid view %q", *view)
	}
	if *top < 1 || *top > 100 {
		return errors.New("trace summary: -top must be between 1 and 100")
	}
	if (*shapePath != "" || *campaignPath != "") && *view != "comparison" {
		return errors.New("trace summary: -shape and -campaign require -view comparison")
	}
	if *campaignPath != "" && *shapePath == "" {
		return errors.New("trace summary: -campaign requires -shape")
	}
	var inferred *regexp.Regexp
	var err error
	if *pattern != "" {
		inferred, err = regexp.Compile(*pattern)
		if err != nil {
			return fmt.Errorf("trace summary: iteration marker: %w", err)
		}
	}
	input, err := loadTraceSessionLimits(fs.Arg(0), *domain, resourceLimits.input)
	if err != nil {
		return err
	}
	if (*shapePath != "" || *campaignPath != "") && input.Kind != "comparison_archive" {
		return errors.New("trace summary: bound comparison evidence requires a comparison archive")
	}
	result := traceViewResult{Consumer: currentBuild(), Options: map[string]any{"resource_limits": resourceLimits.receipt(), "api_domain": *domain, "iteration_marker": *pattern, "view": *view, "top": *top, "shape_receipt": *shapePath, "campaign_receipt": *campaignPath}, Version: 1, Schema: "cudaprof.trace-summary.v1", Input: input.Path, SHA256: input.SHA256, Kind: input.Kind, Backend: "native", View: *view, State: "observed", Validity: BuildValidity(input.Capture), Limits: []string{"collector, correctness, workload coverage, stationarity, shape and dependency completeness are independent", "native v1 markers lack request identity; native v2 request metrics require validated lifecycle endpoints and counters"}}
	var failure error
	var backendFailure error
	if input.Kind == "comparison_archive" && *view == "comparison" {
		var bound bool
		result.Evidence, bound, failure = traceComparisonView(input)
		result.State = "partial"
		result.Backend = "native_receipts"
		if !bound {
			result.State = "unavailable"
		} else if *shapePath != "" {
			result.Evidence, result.Qualifications, err = qualifiedTraceComparison(input, *shapePath, *campaignPath, resourceLimits.input)
			if err != nil {
				return err
			}
		}

	} else if input.Capture == nil {
		result.State = "unavailable"
		result.Backend = "trace_processor_v58.2"
		name := "inventory"
		if *view == "gaps" {
			name = "recorded-gaps"
		}
		if *view != "overview" && *view != "detailed" && *view != "gaps" {
			result.Evidence = map[string]string{"reason": "view requires native metadata/dependency/bound comparison receipts"}
			failure = errors.New("trace summary: native evidence unavailable")
		} else {
			sql, err := cudaprof.SQL(name)
			if err != nil {
				return err
			}
			receipt, backendError := queryTraceProcessorLimits(input.Data, *processor, sql, resourceLimits.backend)
			result.Evidence = receipt
			result.Qualifications = map[string]string{"collector": "unavailable: unbound exported provenance", "correctness": "unverified", "stationarity": "unassessed", "dependency": "partial", "request_scope": "unavailable"}
			if backendError != nil {
				failure = backendError
				var unavailable *traceBackendUnavailable
				if !errors.As(backendError, &unavailable) {
					backendFailure = backendError
				}
			} else if len(receipt.Rows) <= 1 {
				failure = errors.New("trace summary: required role schema unavailable")
			} else {
				result.State = "partial"
				result.Limits = append(result.Limits, "exported overview is role inventory only; native token/operation views require retained metadata and bound receipts")
			}
		}
	} else {
		options := cudaprof.TraceAnalysisOptions{CollectorComplete: input.CollectorError == nil, Domain: *domain, IterationMarker: inferred}
		if input.CollectorError != nil {
			options.CollectorFailure = input.CollectorError.Error()
			failure = input.CollectorError
			result.State = "unavailable"
		}
		session, err := cudaprof.NewTraceAnalysisSession(input.Records, options)
		if err != nil {
			return err
		}
		summary := session.Summary()
		result.Qualifications = summary.Gates
		switch *view {
		case "overview":
			result.Version = 2
			result.Schema = "cudaprof.trace-summary.v2"
			var shapes cudaprof.KernelShapes
			if raw, queryErr := session.Query("kernel-shapes"); queryErr == nil {
				shapes, _ = raw.(cudaprof.KernelShapes)
			}
			result.Evidence = compactTraceSummary(summary, shapes, *top)
		case "detailed":
			result.Evidence = summary
		case "tokens":
			result.Evidence = struct {
				Observed  any `json:"observed_tokens"`
				Inferred  any `json:"inferred_intervals"`
				Endpoints any `json:"observed_endpoints"`
				Gates     any `json:"qualifications"`
			}{summary.Overview.Tokens, summary.Overview.Inferred, summary.Endpoints, summary.Gates}
		case "operations":
			result.Evidence = summary.Overview.Hierarchy
		case "gaps":
			result.Evidence = summary.Windows
		case "dependencies":
			result.Evidence = summary.Dependencies
		case "comparison":
			result.State = "unavailable"
			result.Evidence = map[string]string{"reason": "comparison requires two bound arm identities and qualified comparison/campaign receipts; individual capture is not a comparison"}
			failure = errors.New("trace summary: comparison evidence unavailable")
		}
	}
	if failure != nil {
		result.Limits = append(result.Limits, failure.Error())
	}
	if result.Qualifications == nil {
		result.Qualifications = map[string]string{}
	}
	if _, exists := result.Qualifications["isolation"]; !exists {
		result.Qualifications["isolation"] = "unchecked: no bound native observer receipt"
	}
	if input.Capture != nil {
		observed := captureIsolation(input.Capture)
		result.Qualifications["isolation"] = observed.State + ": " + strings.Join(observed.Reasons, "; ")
	}
	if *htmlPath != "" {
		if err := writeTraceSummaryHTML(*htmlPath, result, resourceLimits.outputBytes); err != nil {
			return err
		}
	}
	if err := writeTraceView(out, result, *jsonOutput); err != nil {
		return err
	}
	return backendFailure
}
func writeTraceView(out io.Writer, result traceViewResult, jsonOutput bool) error {
	if jsonOutput {
		encoder := json.NewEncoder(out)
		encoder.SetIndent("", "  ")
		return encoder.Encode(result)
	}
	if _, err := fmt.Fprintf(out, "%s v%d: %s\ninput: %s\nsha256: %s\nbackend: %s (%s)\nValidity:\n%s", result.Schema, result.Version, result.State, result.Input, result.SHA256, result.Backend, result.Kind, result.Validity.FormatLines("  ")); err != nil {
		return err
	}
	for _, name := range slices.Sorted(maps.Keys(result.Qualifications)) {
		if _, err := fmt.Fprintf(out, "  %s: %s\n", name, result.Qualifications[name]); err != nil {
			return err
		}
	}
	for _, limit := range result.Limits {
		if _, err := fmt.Fprintf(out, "Limit: %s\n", limit); err != nil {
			return err
		}
	}
	encoder := json.NewEncoder(out)
	encoder.SetIndent("", "  ")
	return encoder.Encode(result.Evidence)
}
func writeTraceSummaryHTML(path string, result traceViewResult, limits ...int64) error {
	outputBytes := defaultExportBytes
	if len(limits) > 0 {
		outputBytes = limits[0]
	}
	data, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return err
	}
	compact, ok := result.Evidence.(compactSummary)
	return atomicExport(path, []string{result.Input}, outputBytes, func(file io.Writer) error {
		return tracePage.Execute(file, struct {
			traceViewResult
			Compact  compactSummary
			Observed bool
			JSON     string
		}{result, compact, ok && strings.HasPrefix(compact.NumericEvidence, "observed:"), string(data)})
	})
}

var tracePage = template.Must(template.New("trace").Parse(`<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{.Input}} · Trace summary · {{.View}} · {{.State}}</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17263a}

header span{color:#53636d}
h1{margin:.3rem 0}
h2{font-size:1.1rem;margin:1.5rem 0 .35rem}
code,pre{font:13px/1.55 ui-monospace,monospace;white-space:pre-wrap}
pre,details{background:#f2f6fa;padding:.75rem;border-radius:6px}
details{margin:.6rem 0}
summary{font-weight:600}
.notice{background:#fff5dd;color:#673900;border-left:3px solid #d18a12;padding:.65rem 1rem}
dl{display:grid;grid-template-columns:minmax(7rem,22%) 1fr;margin:.4rem 0}
dt,dd{border-bottom:1px solid #dae3ea;padding:.4rem;margin:0}
dt{font-weight:600}
table{width:100%;border-collapse:collapse;text-align:right}
td:first-child,th:first-child{text-align:left;width:42%}
@media(max-width:680px){
  body .report-table table{min-width:0}
  .report-table tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}
  .report-table tr:has(>:nth-child(5)){grid-template-columns:repeat(4,minmax(0,1fr))}
  .report-table tr>*:first-child{grid-column:1/-1;grid-row:1;width:auto}
  .report-table tr>*:not(:first-child){grid-row:2}
  body .report-table td,body .report-table th{padding:.35rem .25rem;font-size:12px}
}
` + reportCSS + `</style>
<body>
<div class="report-head"><strong>cudaprof</strong><span>Trace summary</span></div>
<header><h1>{{.View}} — {{.State}}</h1>
<span>{{.Backend}} · {{.Kind}} · </span>
<code>{{.Input}}</code></header>
{{with .Compact.NumericEvidence}}<p{{if not $.Observed}} class="notice"{{end}}>Numeric evidence · {{.}}</p>{{end}}
{{range .Limits}}<p class="notice">{{.}}</p>{{end}}
{{if .Observed}}
{{with .Compact.Windows}}
<h2>Recorded device activity</h2>
<div class="report-table" tabindex="0"><table>
<tr><th>Journal</th><th>Device</th><th>Busy intervals</th><th>Gaps</th><th>Busy union (ns)</th></tr>
{{range .}}<tr><td>{{.Journal.Text}}{{if .Journal.OmittedBytes}}…{{end}}</td><td>{{.Device}}</td><td>{{.BusyIntervals}}</td><td>{{.GapIntervals}}</td><td>{{.UnionNS}}</td></tr>{{end}}
</table></div>{{with $.Compact.OmittedWindows}}<p>{{.}} more windows omitted</p>{{end}}{{end}}
{{with .Compact.Requests}}
<h2>Request delivery</h2>
<div class="report-table" tabindex="0"><table>
<tr><th>Journal / process / request / role</th><th>Delivered</th><th>First delivery (ns)</th><th>Median spacing (ns)</th></tr>
{{range .}}<tr><td>{{.Journal.Text}}{{if .Journal.OmittedBytes}}…{{end}} / {{.Process}} / {{.ID.Text}}{{if .ID.OmittedBytes}}…{{end}} / {{.Role}}
{{range .Unavailable}}<br>{{.Text}}{{if .OmittedBytes}}…{{end}}{{end}}</td><td>{{.Delivered}}</td><td>{{with .FirstDelivery}}{{.}}{{else}}Unavailable{{end}}</td><td>{{with .AllSpacing}}{{.Median}}{{else}}Unavailable{{end}}</td></tr>{{end}}
</table></div>{{with $.Compact.OmittedRequests}}<p>{{.}} more requests omitted</p>{{end}}{{end}}
{{with .Compact.Operations}}
<h2>Operations</h2>
<p>Kernel durations add across overlapping launches. They exclude idle time.</p>
<div class="report-table" tabindex="0"><table>
<tr><th>Operation</th><th>Source</th><th>Kernels</th><th>Sum (ns)</th></tr>
{{range .}}<tr><td>{{.Label.Text}}{{if .Label.OmittedBytes}}…{{end}}</td><td>{{.Provenance}}</td><td>{{.KernelCount}}</td><td>{{.KernelSum}}</td></tr>{{end}}
</table></div>{{with $.Compact.OmittedOperations}}<p>{{.}} more operations omitted</p>{{end}}{{end}}
{{with .Compact.Shapes}}
<h2>Kernel shapes</h2>
<div class="report-table" tabindex="0"><table>
<tr><th>Journal · kernel · grid / block</th><th>Device</th><th>Count</th><th>Median (ns)</th><th>Sum (ns)</th></tr>
{{range .}}<tr><td><code>{{.Journal.Text}}{{if .Journal.OmittedBytes}}…{{end}}<br>{{.Symbol.Text}}{{if .Symbol.OmittedBytes}}…{{end}}<br>{{.Grid}} / {{.Block}}</code></td><td>{{.Device}}</td><td>{{.Count}}</td><td>{{.Median}}</td><td>{{.Sum}}</td></tr>{{end}}
</table></div>{{with $.Compact.OmittedShapes}}<p>{{.}} more shapes omitted</p>{{end}}{{end}}
{{end}}
<h2>Evidence checks</h2>
<dl>{{range $name,$value := .Qualifications}}<dt>{{$name}}</dt><dd>{{$value}}</dd>{{end}}</dl>
<p>Collector completeness does not establish workload coverage, correctness, stationarity or dependency completeness.</p>
<details open><summary>Capture validity</summary><pre>{{.Validity.FormatLines ""}}</pre></details>
<details{{if not .Compact.NumericEvidence}} open{{end}}><summary>Full evidence and raw references</summary><pre>{{.JSON}}</pre></details>
<p>SHA256: <code>{{.SHA256}}</code></p></html>`))
