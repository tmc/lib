package main

import (
	"cmp"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"slices"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

type checkDiagnostic struct {
	File      string `json:"file"`
	URI       string `json:"uri"`
	Language  string `json:"language"`
	Line      int    `json:"line"`
	Column    int    `json:"column"`
	EndLine   int    `json:"end_line"`
	EndColumn int    `json:"end_column"`
	Severity  string `json:"severity"`
	Code      string `json:"code,omitempty"`
	Source    string `json:"source,omitempty"`
	Message   string `json:"message"`
}

type checkSummary struct {
	Errors   int `json:"errors"`
	Warnings int `json:"warnings"`
	Info     int `json:"info"`
	Hints    int `json:"hints"`
	Total    int `json:"total"`
}

type checkReport struct {
	Files       []string          `json:"files"`
	Diagnostics []checkDiagnostic `json:"diagnostics"`
	Summary     checkSummary      `json:"summary"`
}

func runCheck(args []string, stdout, stderr io.Writer) int {
	var (
		asJSON  bool
		profile string
	)
	f := flag.NewFlagSet("cudalsp check", flag.ContinueOnError)
	f.SetOutput(stderr)
	f.BoolVar(&asJSON, "json", false, "emit diagnostics as JSON")
	f.StringVar(&profile, "profile", "", "cudaprof/advise JSON report to attach")
	var opts cudalsp.EngineOptions
	analysisFlags(f, &opts)
	if err := f.Parse(args); err != nil {
		return handleFlagError(err, stderr)
	}
	if f.NArg() == 0 {
		fmt.Fprintln(stderr, "cudalsp check: at least one input file is required")
		return exitError
	}

	eng := cudalsp.NewEngine(opts)
	displayPath := make(map[string]string, f.NArg())
	loadedURIs := make([]string, 0, f.NArg())
	seen := make(map[string]bool, f.NArg())

	for _, arg := range f.Args() {
		uri, _, err := loadFileIntoEngine(eng, arg)
		if err != nil {
			fmt.Fprintf(stderr, "cudalsp check: %v\n", err)
			return exitError
		}
		if !seen[uri] {
			seen[uri] = true
			loadedURIs = append(loadedURIs, uri)
			displayPath[uri] = arg
		}
	}

	if profile != "" {
		if _, _, err := attachProfileFile(eng, profile); err != nil {
			fmt.Fprintf(stderr, "cudalsp check: %v\n", err)
			return exitError
		}
	}

	snap := eng.Snapshot()
	report := buildCheckReport(snap, loadedURIs, displayPath)

	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			fmt.Fprintf(stderr, "cudalsp check: encode json: %v\n", err)
			return exitError
		}
	} else {
		for _, d := range report.Diagnostics {
			tag := d.Code
			if d.Source != "" && d.Code != "" {
				tag = d.Source + "/" + d.Code
			} else if d.Source != "" {
				tag = d.Source
			}
			if tag != "" {
				fmt.Fprintf(stdout, "%s:%d:%d: %s: [%s] %s\n", d.File, d.Line, d.Column, d.Severity, tag, d.Message)
			} else {
				fmt.Fprintf(stdout, "%s:%d:%d: %s: %s\n", d.File, d.Line, d.Column, d.Severity, d.Message)
			}
		}
	}

	if report.Summary.Errors > 0 {
		return exitCheck
	}
	return exitOK
}

func buildCheckReport(snap *cudalsp.Snapshot, loadedURIs []string, displayPath map[string]string) checkReport {
	uris := snap.URIs()
	if len(uris) == 0 {
		uris = loadedURIs
	}
	report := checkReport{
		Files:       make([]string, 0, len(uris)),
		Diagnostics: []checkDiagnostic{},
	}

	for _, uri := range uris {
		doc := snap.Document(uri)
		if doc == nil {
			continue
		}
		name := displayPath[uri]
		if name == "" {
			name = doc.Path
		}
		if name == "" {
			name = uri
		}
		report.Files = append(report.Files, name)

		diags := snap.Diagnostics(uri)
		slices.SortStableFunc(diags, compareDiagnostics)
		for _, d := range diags {
			switch d.Severity {
			case cudalsp.SeverityError:
				report.Summary.Errors++
			case cudalsp.SeverityWarning:
				report.Summary.Warnings++
			case cudalsp.SeverityInformation:
				report.Summary.Info++
			case cudalsp.SeverityHint:
				report.Summary.Hints++
			}
			report.Summary.Total++
			report.Diagnostics = append(report.Diagnostics, checkDiagnostic{
				File:      name,
				URI:       uri,
				Language:  string(doc.Language),
				Line:      d.Range.Start.Line + 1,
				Column:    d.Range.Start.Character + 1,
				EndLine:   d.Range.End.Line + 1,
				EndColumn: d.Range.End.Character + 1,
				Severity:  severityString(d.Severity),
				Code:      d.Code,
				Source:    d.Source,
				Message:   d.Message,
			})
		}
	}
	return report
}

func compareDiagnostics(a, b cudalsp.Diagnostic) int {
	return cmp.Or(
		cmp.Compare(a.Range.Start.Line, b.Range.Start.Line),
		cmp.Compare(a.Range.Start.Character, b.Range.Start.Character),
		cmp.Compare(a.Severity, b.Severity),
		cmp.Compare(a.Source, b.Source),
		cmp.Compare(a.Code, b.Code),
		cmp.Compare(a.Message, b.Message),
	)
}
