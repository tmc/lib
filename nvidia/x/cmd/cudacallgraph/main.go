// Command cudacallgraph inspects CUDA artifacts and cudaprof captures.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "cudacallgraph:", err)
		os.Exit(1)
	}
}

func run(args []string, out, stderr io.Writer) error {
	fs := flag.NewFlagSet("cudacallgraph", flag.ContinueOnError)
	fs.SetOutput(stderr)
	format := fs.String("format", "text", "output format: text, json, dot, or digraph")
	goPackages := fs.Bool("go", false, "treat positional arguments as Go package patterns")
	profile := fs.String("profile", "", "read a cudaprof capture")
	var profileLimits cudaprof.Limits
	fs.Func("capture-file-bytes", "maximum embedded file size in bytes", captureLimit(&profileLimits.FileBytes))
	fs.Func("capture-total-bytes", "maximum embedded total size in bytes", captureLimit(&profileLimits.TotalBytes))
	scopes := fs.String("scopes", "", "report kernel counts for process/range pairs in a JSON file")
	coverage := fs.Bool("coverage", false, "report kernel sample coverage by process")
	expected := fs.String("expected-processes", "", "comma-separated process IDs expected in coverage")
	collapse := fs.Bool("collapse-ffi", false, "omit CUDA launch and cgo transition frames")
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return nil
		}
		return err
	}
	if *profile == "" && fs.NArg() == 0 {
		return fmt.Errorf("specify an artifact, -profile, or -go with a package")
	}
	g := new(cudacallgraph.Graph)
	files := fs.Args()
	if *goPackages {
		var err error
		g, err = readGoPackages(files)
		if err != nil {
			return err
		}
		files = nil
	}
	for _, name := range files {
		child, err := cudacallgraph.ReadFile(name)
		if err != nil {
			return err
		}
		if err := g.Merge(child); err != nil {
			return err
		}
	}
	if *profile != "" {
		f, err := os.Open(*profile)
		if err != nil {
			return err
		}
		defer f.Close()
		if profileLimits.TotalBytes > cudaprof.MaxCaptureInputBytes {
			profileLimits.InputBytes = profileLimits.TotalBytes
		}
		child, err := cudacallgraph.ReadProfileLimits(*profile, f, *collapse, profileLimits)
		if err != nil {
			return err
		}
		if err := g.Merge(child); err != nil {
			return err
		}
	}
	if *scopes != "" {
		f, err := os.Open(*scopes)
		if err != nil {
			return err
		}
		defer f.Close()
		var wanted []cudacallgraph.Scope
		dec := json.NewDecoder(f)
		dec.DisallowUnknownFields()
		if err := dec.Decode(&wanted); err != nil {
			return err
		}
		return json.NewEncoder(out).Encode(g.CountScopes(wanted))
	}
	if *coverage {
		var ids []string
		for id := range strings.SplitSeq(*expected, ",") {
			if id = strings.TrimSpace(id); id != "" {
				ids = append(ids, id)
			}
		}
		return json.NewEncoder(out).Encode(g.Coverage(ids))
	}
	switch *format {
	case "json":
		return g.WriteJSON(out)
	case "text":
		for _, l := range g.Launches {
			fmt.Fprintf(out, "%s -> %s\n", l.Caller, l.KernelName)
		}
		for _, k := range g.Kernels {
			fmt.Fprintf(out, "%s %s:%d\n", k.Name, k.Pos.File, k.Pos.Line)
		}
		for _, u := range g.Unknowns {
			fmt.Fprintf(out, "unknown %s: %s\n", u.Subject, u.Reason)
		}
	case "dot", "digraph":
		if *format == "dot" {
			fmt.Fprintln(out, "digraph cuda {")
		}
		for _, k := range g.Kernels {
			if *format == "dot" {
				fmt.Fprintf(out, "  %q [label=%q];\n", k.ID, k.Name)
			}
		}
		for _, l := range g.Launches {
			if *format == "dot" {
				fmt.Fprintf(out, "  %q [label=%q];\n", l.ID, l.Caller)
			}
		}
		for _, e := range g.Edges {
			if *format == "dot" {
				fmt.Fprintf(out, "  %q -> %q;\n", e.From, e.To)
			} else {
				fmt.Fprintf(out, "%q %q\n", e.From, e.To)
			}
		}
		if *format == "dot" {
			fmt.Fprintln(out, "}")
		}
	default:
		return fmt.Errorf("unknown format %q", *format)
	}
	return nil
}

func captureLimit(dst *int64) func(string) error {
	return func(value string) error {
		n, err := strconv.ParseInt(value, 10, 64)
		if err != nil || n <= 0 {
			return fmt.Errorf("invalid capture limit %q", value)
		}
		*dst = n
		return nil
	}
}
