package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

func runCorrelate(args []string, stdout, stderr io.Writer) int {
	var (
		asJSON  bool
		profile string
	)
	f := flag.NewFlagSet("cudalsp correlate", flag.ContinueOnError)
	f.SetOutput(stderr)
	f.BoolVar(&asJSON, "json", false, "emit correlation result as JSON")
	f.StringVar(&profile, "profile", "", "cudaprof/advise JSON report to attach")
	if err := f.Parse(args); err != nil {
		return handleFlagError(err, stderr)
	}
	if f.NArg() == 0 {
		fmt.Fprintln(stderr, "cudalsp correlate: target file:line[:col] is required")
		return exitError
	}

	targetFile, line1, col1, err := parseTargetSpec(f.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "cudalsp correlate: %v\n", err)
		return exitError
	}

	eng := cudalsp.NewEngine(cudalsp.EngineOptions{})
	targetURI, _, err := loadFileIntoEngine(eng, targetFile)
	if err != nil {
		fmt.Fprintf(stderr, "cudalsp correlate: %v\n", err)
		return exitError
	}
	for _, ctxFile := range f.Args()[1:] {
		if _, _, err := loadFileIntoEngine(eng, ctxFile); err != nil {
			fmt.Fprintf(stderr, "cudalsp correlate: %v\n", err)
			return exitError
		}
	}
	if profile != "" {
		if _, _, err := attachProfileFile(eng, profile); err != nil {
			fmt.Fprintf(stderr, "cudalsp correlate: %v\n", err)
			return exitError
		}
	}

	pos := cudalsp.Position{Line: line1 - 1, Character: col1 - 1}
	res := eng.Snapshot().Correlate(targetURI, pos)
	if err := writeCorrelation(stdout, res, asJSON); err != nil {
		fmt.Fprintf(stderr, "cudalsp correlate: %v\n", err)
		return exitError
	}
	return exitOK
}

// parseTargetSpec parses a 1-based "file:line" or "file:line:col" coordinate.
func parseTargetSpec(spec string) (file string, line, col int, err error) {
	idx := strings.LastIndexByte(spec, ':')
	if idx <= 0 || idx == len(spec)-1 {
		return "", 0, 0, fmt.Errorf("invalid target %q: want file:line[:col]", spec)
	}
	lastNum, err := strconv.Atoi(spec[idx+1:])
	if err != nil {
		return "", 0, 0, fmt.Errorf("invalid target %q: line/column must be a positive integer", spec)
	}
	prefix := spec[:idx]

	if idx2 := strings.LastIndexByte(prefix, ':'); idx2 > 0 && idx2 < len(prefix)-1 {
		if midNum, err2 := strconv.Atoi(prefix[idx2+1:]); err2 == nil {
			file = prefix[:idx2]
			line = midNum
			col = lastNum
		} else {
			file = prefix
			line = lastNum
			col = 1
		}
	} else {
		file = prefix
		line = lastNum
		col = 1
	}

	if strings.TrimSpace(file) == "" {
		return "", 0, 0, fmt.Errorf("invalid target %q: empty file path", spec)
	}
	if line < 1 {
		return "", 0, 0, fmt.Errorf("invalid target %q: line %d must be >= 1", spec, line)
	}
	if col < 1 {
		return "", 0, 0, fmt.Errorf("invalid target %q: column %d must be >= 1", spec, col)
	}
	return file, line, col, nil
}

func writeCorrelation(w io.Writer, res cudalsp.CorrelationResult, asJSON bool) error {
	if asJSON {
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		if err := enc.Encode(res); err != nil {
			return fmt.Errorf("encode json: %w", err)
		}
		return nil
	}

	fmt.Fprintf(w, "origin: %s %s:%d:%d", res.Origin.Layer, displayLocationURI(res.Origin.URI), res.Origin.Range.Start.Line+1, res.Origin.Range.Start.Character+1)
	if res.Origin.Symbol != "" {
		fmt.Fprintf(w, " symbol=%s", res.Origin.Symbol)
	}
	if res.Origin.PC != 0 {
		fmt.Fprintf(w, " pc=0x%x", res.Origin.PC)
	}
	if res.Origin.Digest != "" {
		fmt.Fprintf(w, " sha256=%s", shortHash(res.Origin.Digest))
	}
	fmt.Fprintln(w)

	layers := []struct {
		name  string
		sites []cudalsp.CorrelatedSite
	}{
		{"go", res.Go},
		{"cuda", res.CUDA},
		{"tileir", res.TileIR},
		{"ptx", res.PTX},
		{"sass", res.SASS},
		{"profile", res.Profile},
	}
	for _, layer := range layers {
		for _, site := range layer.sites {
			fmt.Fprintf(w, "  %s: %s:%d:%d", layer.name, displayLocationURI(site.URI), site.Range.Start.Line+1, site.Range.Start.Character+1)
			if site.Symbol != "" {
				fmt.Fprintf(w, " symbol=%s", site.Symbol)
			}
			if site.PC != 0 {
				fmt.Fprintf(w, " pc=0x%x", site.PC)
			}
			if site.EvidenceClass != "" {
				fmt.Fprintf(w, " evidence=%s", site.EvidenceClass)
			}
			if site.Provenance != "" {
				fmt.Fprintf(w, " provenance=%s", site.Provenance)
			}
			if site.Detail != "" {
				fmt.Fprintf(w, " detail=%q", site.Detail)
			}
			fmt.Fprintln(w)
		}
	}

	if len(res.UnresolvedReasons) > 0 {
		fmt.Fprintln(w, "unresolved:")
		for _, u := range res.UnresolvedReasons {
			fmt.Fprintf(w, "  %s: %s\n", u.Layer, u.Reason)
		}
	}
	return nil
}

func displayLocationURI(uri string) string {
	if strings.HasPrefix(uri, "file://") {
		if p := cudalsp.PathFromURI(uri); p != "" {
			return p
		}
	}
	return uri
}

func shortHash(h string) string {
	if len(h) > 12 {
		return h[:12]
	}
	return h
}
