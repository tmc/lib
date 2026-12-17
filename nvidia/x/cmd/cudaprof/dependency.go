package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"html/template"
	"io"
	"os"
	"slices"

	"github.com/tmc/lib/nvidia/internal/cudaevidence"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

type dependencyEndpoint struct {
	Record   string            `json:"record"`
	Journal  string            `json:"journal"`
	Process  uint32            `json:"process"`
	Thread   uint32            `json:"thread"`
	Time     int64             `json:"time_ns"`
	Metadata cudaprof.Metadata `json:"metadata"`
	Status   string            `json:"status"`
	Reason   string            `json:"reason,omitempty"`
}

type dependencyResult struct {
	SampleEvidence cudaevidence.Panels           `json:"-"`
	Version        int                           `json:"version"`
	Capture        string                        `json:"capture"`
	SHA256         string                        `json:"capture_sha256"`
	Completeness   string                        `json:"collector_completeness"`
	Dependency     cudaprof.DependencyReport     `json:"dependency"`
	Submission     []timeline.Correlation        `json:"submission_context"`
	Ranges         []timeline.Range              `json:"application_ranges"`
	Endpoints      []dependencyEndpoint          `json:"delivery_endpoint_observations"`
	Limits         string                        `json:"limits"`
	Isolation      cudaprof.Result               `json:"gpu_isolation"`
	Invariant      *cudaprof.DependencySelection `json:"controlled_request_invariant,omitempty"`
}

// runDependencyCommand inventories retained nodes without manufacturing edges
// from timestamp adjacency, graph membership or submission correlations.
func runDependencyCommand(args []string) error {
	args, limits, err := parseReadLimits(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("dependency", flag.ContinueOnError)
	fs.SetOutput(os.Stdout)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "Usage: cudaprof dependency [-html report.html] [-perfetto trace.pftrace] capture.pprof")
		fs.PrintDefaults()
	}
	perfettoPath := fs.String("perfetto", "", "write raw timeline and explicit dependency evidence to Perfetto")
	htmlPath := fs.String("html", "", "write standalone dependency inventory HTML")
	maxRecords := fs.Int64("max-records", 0, "journal record limit")
	journalBytes := fs.Int64("journal-bytes", 0, "decompressed journal byte limit")
	token := fs.Int("token", -1, "select one controlled delivered token with a unique scoped marker")
	expectedActivities := fs.Int("expected-activities", 0, "independent device-record invariant for the complete selected request")
	if err = fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 1 || *maxRecords < 0 || *journalBytes < 0 || *token < -1 || *expectedActivities < 0 || (*token >= 0) != (*expectedActivities > 0) {
		return fmt.Errorf("usage: cudaprof dependency capture.pprof")
	}
	cap, sha, err := readAlignmentCapture(fs.Arg(0), limits)
	if err != nil {
		return err
	}
	status, records, err := decodeCompleteCapture(cap, *maxRecords, *journalBytes)
	if err != nil {
		return err
	}
	if note := remainNote(status.Metrics); note != "" {
		fmt.Fprintln(os.Stderr, "note:", note)
	}
	graph, endpoints := dependencyInventory(records)
	var invariant *cudaprof.DependencySelection
	if *token >= 0 {
		for _, endpoint := range endpoints {
			if endpoint.Status != "observed" || endpoint.Metadata.Event != "delivered" || endpoint.Metadata.Token == nil || *endpoint.Metadata.Token != *token {
				continue
			}
			if invariant != nil {
				return fmt.Errorf("dependency: selected token has multiple scoped delivery markers")
			}
			invariant = &cudaprof.DependencySelection{Journal: endpoint.Journal, Process: endpoint.Process, Thread: endpoint.Thread, Token: *token, ExpectedActivities: *expectedActivities}
		}
		if invariant == nil {
			return fmt.Errorf("dependency: selected token lacks a scoped delivered marker")
		}
		graph = cudaprof.Delivery(records, *invariant)
		if status.RunCompleteness != runComplete {
			graph.Complete = false
			graph.Missing = append(graph.Missing, "collector completeness does not qualify the controlled request")
		}
	}
	report, err := cudaprof.AnalyzeDependency(graph)
	if err != nil {
		return err
	}
	result := dependencyResult{nil, 1, fs.Arg(0), sha, status.RunCompleteness, report, timeline.Correlations(records, "driver"), records.Ranges, endpoints, "native dependency edges require successful paired callbacks and explicit identities; a qualified critical path applies only to the selected controlled request and independent count, not application-wide coverage or engine causal attribution", captureIsolation(cap), invariant}
	if *htmlPath != "" {
		f, err := os.Create(*htmlPath)
		if err != nil {
			return fmt.Errorf("dependency: create HTML: %w", err)
		}
		result.SampleEvidence.Add("Capture", cap)
		renderErr := writeDependencyHTML(f, result)
		if err := errors.Join(renderErr, f.Close()); err != nil {
			return fmt.Errorf("dependency: write HTML: %w", err)
		}
	}
	if *perfettoPath != "" {
		journals, err := requireJournals(cap)
		if err != nil {
			return err
		}
		recordsLimit, bytesLimit := decodeLimits(cap, *maxRecords, *journalBytes)
		raw, _, _, err := decodeTraceJournals(journals, recordsLimit, bytesLimit, false)
		if err != nil {
			return err
		}
		f, err := os.Create(*perfettoPath)
		if err != nil {
			return fmt.Errorf("dependency: create Perfetto: %w", err)
		}
		writeErr := writeDependencyTrace(f, raw, result)
		if err := errors.Join(writeErr, f.Close()); err != nil {
			return fmt.Errorf("dependency: write Perfetto: %w", err)
		}
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	return enc.Encode(result)
}

func dependencyInventory(records timeline.Records) (cudaprof.DependencyGraph, []dependencyEndpoint) {
	graph := cudaprof.Observe(records)
	endpoints := []dependencyEndpoint{}
	observed := 0
	for i, m := range records.Markers {
		metadata, err := cudaprof.ParseRange(m.Name)
		if err != nil || metadata.Event == "" {
			continue
		}
		endpoint := dependencyEndpoint{Record: fmt.Sprintf("%s:marker:%d", m.Journal, i), Journal: m.Journal, Process: m.Process, Thread: m.Thread, Time: m.Time, Metadata: metadata, Status: "observed"}
		if m.Journal == "" || m.Process == 0 || m.Thread == 0 || m.Time < 0 {
			endpoint.Status = "unsupported"
			endpoint.Reason = "marker lacks valid journal, process, thread or timestamp identity"
		} else if m.Flags != timeline.MarkerInstantaneous {
			endpoint.Status = "unsupported"
			endpoint.Reason = "delivery event is not an instantaneous marker"
		} else {
			observed++
		}
		endpoints = append(endpoints, endpoint)
	}
	if observed == 0 {
		graph.Missing = append(graph.Missing, "no scoped instantaneous delivery endpoint is retained")
	} else {
		graph.Missing = append(graph.Missing, "delivery observations do not establish token dependency completeness or a selected delivery endpoint")
	}
	return graph, endpoints
}

var dependencyHTML = template.Must(template.New("dependency").Funcs(template.FuncMap{
	"groups": func(nodes []cudaprof.DependencyNode) [][]cudaprof.DependencyNode {
		return slices.Collect(slices.Chunk(nodes, 500))
	},
}).Parse(`<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{{.Capture}} · Dependencies</title>
<style>
table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccc;padding:.4rem;text-align:left;overflow-wrap:anywhere}code{overflow-wrap:anywhere}
.nodes{max-height:55vh;overflow:auto}
.nodes summary{padding:7px 10px;border-bottom:1px solid #dbe3ec;background:#f5f8fa}
.nodes summary:hover{background:#e2f2f6}
.nodes th{position:sticky;top:0}
.nodes .report-table{max-height:45vh}
` + reportCSS + `</style>
<body>
<div class="report-head"><strong>cudaprof</strong><span>Dependencies</span></div>
{{.SampleEvidence.HTML}}
<h1>Delivery dependency inventory</h1><p>Capture: <code>{{.Capture}}</code><br>SHA-256: <code>{{.SHA256}}</code><br>Collector completeness: {{.Completeness}}<br>GPU isolation: {{.Isolation.State}}; {{.Isolation.Limits}}</p>
<p class="notice">Dependency state: <strong>{{.Dependency.State}}</strong>. {{if .Dependency.CriticalPath}}Longest serial work path: {{.Dependency.WorkNS}} ns (excludes waiting gaps).{{else}}No complete critical path is established.{{end}}</p>
<p>{{.Limits}}</p><h2>Coverage and missing evidence</h2><ul>{{range .Dependency.Reasons}}<li>{{.}}</li>{{end}}</ul>
<h2>Nodes and raw sources</h2>
<div class="nodes">
{{$groups := groups .Dependency.Graph.Nodes}}
{{range $i, $nodes := $groups}}
{{if gt (len $groups) 1}}<details><summary>{{(index $nodes 0).ID}} · {{len $nodes}} nodes</summary>{{end}}
<div class="report-table" tabindex="0"><table><tr><th>Node</th><th>Raw record</th><th>Clock identity</th><th>Start ns</th><th>End ns</th></tr>{{range $nodes}}<tr><td>{{.ID}}</td><td>{{.Record}}</td><td>{{.Clock}}</td><td>{{.Start}}</td><td>{{.End}}</td></tr>{{end}}</table></div>
{{if gt (len $groups) 1}}</details>{{end}}
{{else}}<p>No nodes retained.</p>{{end}}
</div>
<h2>Explicit dependency edges</h2><div class="report-table" tabindex="0"><table><tr><th>From</th><th>To</th><th>Kind</th><th>Raw ordering evidence</th></tr>{{range .Dependency.Graph.Edges}}<tr><td>{{.From}}</td><td>{{.To}}</td><td>{{.Kind}}</td><td>{{.Record}}</td></tr>{{else}}<tr><td colspan="4">No explicit dependency edges are retained.</td></tr>{{end}}</table></div>
<h2>Delivery endpoint observations</h2><p>Endpoint observations alone do not establish dependency coverage.</p><div class="report-table" tabindex="0"><table><tr><th>Raw marker</th><th>Event</th><th>Token</th><th>Time ns</th><th>Process / thread</th><th>Status</th></tr>{{range .Endpoints}}<tr><td>{{.Record}}</td><td>{{.Metadata.Event}}</td><td>{{.Metadata.Token}}</td><td>{{.Time}}</td><td>{{.Process}} / {{.Thread}}</td><td>{{.Status}} {{.Reason}}</td></tr>{{else}}<tr><td colspan="6">No delivery endpoint observations.</td></tr>{{end}}</table></div>
</html>`))

func writeDependencyHTML(w io.Writer, result dependencyResult) error {
	return dependencyHTML.Execute(w, result)
}
