package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"path/filepath"
	"regexp"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

const overheadUsage = "usage: cudaprof overhead [-rank-pattern RE] [-max-records=N] [-journal-bytes=N] [--capture-file-bytes=N] [--capture-total-bytes=N] [-json] capture.pprof"

func runOverheadCommand(rawArgs []string, stdout io.Writer) error {
	args, limits, err := parseReadLimits(rawArgs)
	if err != nil {
		return fmt.Errorf("overhead: %w", err)
	}
	var (
		rankPattern  string
		jsonOut      bool
		maxRecords   int64
		journalBytes int64
	)
	fs := flag.NewFlagSet("overhead", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&rankPattern, "rank-pattern", "", "regexp applied to each generation's command line to name ranks (first submatch or whole match)")
	fs.BoolVar(&jsonOut, "json", false, "write the report as JSON")
	fs.Int64Var(&maxRecords, "max-records", 0, fmt.Sprintf("maximum journal records to decode (default: the larger of %d and what the capture records)", controllerMaxJournalRecords))
	fs.Int64Var(&journalBytes, "journal-bytes", 0, fmt.Sprintf("maximum decompressed bytes per journal (default: the larger of %d and what the capture records)", cudaprof.MaxCaptureInputBytes))

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, overheadUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil
		}
		return fmt.Errorf("overhead: %w\n%s", err, overheadUsage)
	}
	if fs.NArg() != 1 {
		return errors.New(overheadUsage)
	}

	var pattern *regexp.Regexp
	if rankPattern != "" {
		re, err := regexp.Compile(rankPattern)
		if err != nil {
			return fmt.Errorf("overhead: -rank-pattern: %w", err)
		}
		pattern = re
	}

	path, err := filepath.Abs(fs.Arg(0))
	if err != nil {
		return err
	}
	cap, err := readCapturePathLimits(path, limits)
	if err != nil {
		return fmt.Errorf("overhead: read capture: %w", err)
	}

	report, err := analyzeCaptureOverhead(cap, fs.Arg(0), pattern, maxRecords, journalBytes)
	if err != nil {
		return fmt.Errorf("overhead: %w", err)
	}

	if jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}
	return advise.FormatOverheadTable(stdout, report)
}

func analyzeCaptureOverhead(cap *cudaprof.Capture, displayPath string, pattern *regexp.Regexp, maxRecords, journalBytes int64) (*advise.OverheadReport, error) {
	decMaxRecords, decJournalBytes := decodeLimits(cap, maxRecords, journalBytes)
	var rankNames map[[2]uint64]string
	if pattern != nil {
		commands := captureGenerationCommands(cap)
		rankNames = make(map[[2]uint64]string, len(commands))
		seen := make(map[string]uint64, len(commands))
		for key, cmd := range commands {
			m := pattern.FindStringSubmatch(cmd)
			if m == nil {
				continue
			}
			name := m[0]
			if len(m) > 1 {
				name = m[1]
			}
			if other, dup := seen[name]; dup && other != key[0] {
				return nil, fmt.Errorf("processes %d and %d are both named rank %q", other, key[0], name)
			}
			seen[name] = key[0]
			rankNames[key] = name
		}
	}
	report, err := advise.AnalyzeOverhead(cap, advise.OverheadOptions{
		MaxRecords:   decMaxRecords,
		JournalBytes: decJournalBytes,
		RankNames:    rankNames,
	})
	if err != nil {
		return nil, err
	}
	if pattern != nil {
		// Verify every reported rank matched -rank-pattern so a typo fails loudly.
		for _, rk := range report.Ranks {
			key := [2]uint64{rk.Process, rk.Generation}
			if _, ok := rankNames[key]; !ok {
				if rk.Command == "" {
					return nil, fmt.Errorf("process %d generation %d has no recorded command, so -rank-pattern cannot name it", rk.Process, rk.Generation)
				}
				return nil, fmt.Errorf("process %d generation %d: command %q does not match -rank-pattern %q", rk.Process, rk.Generation, rk.Command, pattern)
			}
		}
	}
	report.Capture = displayPath
	return report, nil
}
