package otlpsendcmd

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"unicode"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

type stepsModeOptions struct {
	align       string
	rankPattern string
	windowSpec  string
	windowFile  string
	autoWarmup  bool
	outPath     string
}

func buildMultiRankStepSpans(paths []string, opts stepsModeOptions) ([]cudaprof.Span, error) {
	if len(paths) == 0 {
		return nil, errors.New("otlpsend: -steps requires one multi-process capture or two or more rank captures")
	}

	var align advise.Alignment
	switch strings.ToLower(strings.TrimSpace(opts.align)) {
	case "", "collective":
		align = advise.AlignCollective
	case "clock":
		align = advise.AlignClock
	default:
		return nil, fmt.Errorf("otlpsend: -align must be collective or clock, not %q", opts.align)
	}

	var rankRE *regexp.Regexp
	if opts.rankPattern != "" {
		var err error
		rankRE, err = regexp.Compile(opts.rankPattern)
		if err != nil {
			return nil, fmt.Errorf("otlpsend: -rank-pattern: %w", err)
		}
	}

	var (
		ranks      []advise.Rank
		primaryCap *cudaprof.Capture
		captureID  string
	)
	if len(paths) == 1 {
		cap, err := cudaprof.Open(paths[0])
		if err != nil {
			return nil, fmt.Errorf("otlpsend: open %s: %w", paths[0], err)
		}
		primaryCap = cap
		captureID = strings.TrimSuffix(filepath.Base(paths[0]), filepath.Ext(paths[0]))
		ranks, err = splitCaptureRanks(cap, rankRE)
		if err != nil {
			return nil, fmt.Errorf("otlpsend: %w", err)
		}
	} else {
		captureID = strings.TrimSuffix(filepath.Base(paths[0]), filepath.Ext(paths[0]))
		ranks = make([]advise.Rank, 0, len(paths))
		for _, p := range paths {
			cap, err := cudaprof.Open(p)
			if err != nil {
				return nil, fmt.Errorf("otlpsend: open %s: %w", p, err)
			}
			if primaryCap == nil {
				primaryCap = cap
			}
			name := strings.TrimSuffix(filepath.Base(p), filepath.Ext(p))
			ranks = append(ranks, advise.Rank{Name: name, Capture: cap})
		}
	}

	stepOpts := advise.StepOptions{
		AutoWarmup: opts.autoWarmup,
	}
	report, err := advise.AnalyzeRankSteps(ranks, align, stepOpts)
	if err != nil {
		return nil, fmt.Errorf("otlpsend: %w", err)
	}

	windowLabel := strings.TrimSpace(opts.windowSpec)
	if windowLabel != "" {
		windows, err := resolveStepWindows(primaryCap, windowLabel, opts.windowFile)
		if err != nil {
			return nil, fmt.Errorf("otlpsend: %w", err)
		}
		report.Steps = filterStepsByWindows(report.Steps, windows)
		if len(report.Steps) == 0 {
			return nil, fmt.Errorf("otlpsend: -window %q matched no decode steps", windowLabel)
		}
	} else if opts.autoWarmup {
		windowLabel = "steady"
	}

	spans, err := report.OTLPSpans(&advise.RankStepOTLPOptions{
		CaptureID: captureID,
		Window:    windowLabel,
	})
	if err != nil {
		return nil, fmt.Errorf("otlpsend: build step spans: %w", err)
	}
	return spans, nil
}

func splitCaptureRanks(cap *cudaprof.Capture, pattern *regexp.Regexp) ([]advise.Rank, error) {
	procs, err := timeline.SplitProcesses(cap)
	if err != nil {
		return nil, err
	}
	if len(procs) < 2 {
		return nil, fmt.Errorf("capture has %d process generation(s) with device activity; -steps needs at least two ranks", len(procs))
	}
	commands := readCaptureCommands(cap)

	ranks := make([]advise.Rank, 0, len(procs))
	seen := make(map[string]uint64, len(procs))

	titleCounts := make(map[string]int, len(procs))
	for _, p := range procs {
		cmd := commands[[2]uint64{p.Process, p.Generation}]
		if isSingleTokenName(cmd) {
			titleCounts[cmd]++
		}
	}

	for _, p := range procs {
		cmd := commands[[2]uint64{p.Process, p.Generation}]
		var name string
		if pattern != nil {
			m := pattern.FindStringSubmatch(cmd)
			switch {
			case m == nil && cmd == "":
				return nil, fmt.Errorf("process %d generation %d has no recorded command, so -rank-pattern cannot name it", p.Process, p.Generation)
			case m == nil:
				return nil, fmt.Errorf("process %d generation %d: command %q does not match -rank-pattern %q", p.Process, p.Generation, cmd, pattern)
			case len(m) > 1:
				name = m[1]
			default:
				name = m[0]
			}
		} else if isSingleTokenName(cmd) && titleCounts[cmd] == 1 {
			name = cmd
		} else if p.Generation > 1 {
			name = fmt.Sprintf("pid%d.%d", p.Process, p.Generation)
		} else {
			name = fmt.Sprintf("pid%d", p.Process)
		}
		if other, dup := seen[name]; dup {
			return nil, fmt.Errorf("processes %d and %d are both named rank %q", other, p.Process, name)
		}
		seen[name] = p.Process
		ranks = append(ranks, advise.Rank{Name: name, Capture: p.Capture})
	}
	return ranks, nil
}

func readCaptureCommands(cap *cudaprof.Capture) map[[2]uint64]string {
	out := make(map[[2]uint64]string)
	if cap == nil {
		return out
	}
	data, ok := cap.Files["capture-status.json"]
	if !ok || len(data) == 0 {
		return out
	}
	var env struct {
		Status struct {
			ProcessCompleteness *struct {
				Generations []struct {
					Process    uint64 `json:"process"`
					Generation uint64 `json:"generation"`
					Command    string `json:"command"`
				} `json:"generations"`
			} `json:"process_completeness"`
			WorkerGenerations []struct {
				Process    uint64 `json:"process"`
				Generation uint64 `json:"generation"`
				Command    string `json:"command"`
			} `json:"worker_generations"`
		} `json:"status"`
	}
	if err := json.Unmarshal(data, &env); err != nil {
		return out
	}
	if pc := env.Status.ProcessCompleteness; pc != nil {
		for _, g := range pc.Generations {
			if g.Command != "" {
				out[[2]uint64{g.Process, g.Generation}] = g.Command
			}
		}
	}
	for _, g := range env.Status.WorkerGenerations {
		k := [2]uint64{g.Process, g.Generation}
		if g.Command != "" && out[k] == "" {
			out[k] = g.Command
		}
	}
	return out
}

func isSingleTokenName(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

func resolveStepWindows(cap *cudaprof.Capture, spec, windowFile string) ([]cudaprof.LaunchWindow, error) {
	if left, right, ok := strings.Cut(spec, ":"); ok && left != "" && right != "" {
		s, err1 := strconv.ParseInt(left, 10, 64)
		e, err2 := strconv.ParseInt(right, 10, 64)
		if err1 == nil && err2 == nil {
			if s < 0 || e <= s {
				return nil, fmt.Errorf("-window %q: want start:end with 0 <= start < end", spec)
			}
			return []cudaprof.LaunchWindow{{Start: s, End: e}}, nil
		}
	}

	var supplied cudaprof.Set
	if windowFile != "" {
		f, err := os.Open(windowFile)
		if err != nil {
			return nil, fmt.Errorf("-window-file: %w", err)
		}
		defer f.Close()
		supplied, err = cudaprof.ParseWindow(f)
		if err != nil {
			return nil, fmt.Errorf("-window-file %s: %w", windowFile, err)
		}
	}

	var nvtxSet cudaprof.Set
	if cap != nil {
		if journals, err := timeline.Journals(cap); err == nil {
			if recs, err := timeline.Decode(journals, timeline.MaxRecords, cudaprof.MaxCaptureInputBytes); err == nil {
				nvtxSet = cudaprof.FromRanges(recs.Ranges)
			}
		}
	}

	set := cudaprof.Merge(nvtxSet, supplied)
	sel, err := set.Select(spec)
	if err != nil {
		return nil, fmt.Errorf("-window: %w", err)
	}
	return sel.Windows, nil
}

func filterStepsByWindows(steps []advise.StepBreakdown, windows []cudaprof.LaunchWindow) []advise.StepBreakdown {
	var out []advise.StepBreakdown
	for _, step := range steps {
		if len(step.Ranks) == 0 {
			continue
		}
		lo, hi := step.Ranks[0].StartNanos, step.Ranks[0].EndNanos
		for _, rm := range step.Ranks[1:] {
			lo = min(lo, rm.StartNanos)
			hi = max(hi, rm.EndNanos)
		}
		for _, w := range windows {
			if lo >= w.Start && hi <= w.End {
				out = append(out, step)
				break
			}
		}
	}
	return out
}

func writeSpansJSONLFile(path string, spans []cudaprof.Span) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("otlpsend: create %s: %w", path, err)
	}
	err = cudaprof.WriteSpansJSONL(f, spans)
	closeErr := f.Close()
	if err != nil {
		return fmt.Errorf("otlpsend: write %s: %w", path, err)
	}
	if closeErr != nil {
		return fmt.Errorf("otlpsend: close %s: %w", path, closeErr)
	}
	return nil
}
