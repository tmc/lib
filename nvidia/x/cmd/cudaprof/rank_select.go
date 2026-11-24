package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// rankSelector selects one process generation from a multi-process capture.
// At most one of process or rank/rankPattern may be set.
type rankSelector struct {
	process     uint64
	processSet  bool
	rank        string
	rankPattern string
}

// selectedRank describes the process generation a rankSelector chose.
type selectedRank struct {
	Process    uint64
	Generation uint64
	Command    string
	Label      string
}

func (s rankSelector) active() bool {
	return s.processSet || s.process != 0 || s.rank != "" || s.rankPattern != ""
}

func (s *rankSelector) register(fs *flag.FlagSet) {
	fs.Uint64Var(&s.process, "process", 0, "select only the process generation with this `PID` from a multi-process capture")
	fs.StringVar(&s.rank, "rank", "", "select only the process generation matching rank `NAME` (token in command line / setproctitle such as TP2, or PID)")
	fs.StringVar(&s.rankPattern, "rank-pattern", "", "select only the process generation whose command line matches `RE` (or extract the rank token for -rank)")
}

func (s *rankSelector) registerSide(fs *flag.FlagSet, side string) {
	fs.Uint64Var(&s.process, side+"-process", 0, fmt.Sprintf("select only the %s process generation with this `PID`", side))
	fs.StringVar(&s.rank, side+"-rank", "", fmt.Sprintf("select only the %s process generation matching rank `NAME` (token such as TP2, or PID)", side))
}

func (s *rankSelector) noteSet(set map[string]bool, prefix string) {
	if set[prefix+"process"] {
		s.processSet = true
	}
}

func (s rankSelector) validate(prefix string) error {
	procFlag := "-" + prefix + "process"
	rankFlag := "-" + prefix + "rank"
	if s.processSet && s.process == 0 {
		return fmt.Errorf("invalid %s 0", procFlag)
	}
	if (s.processSet || s.process != 0) && (s.rank != "" || s.rankPattern != "") {
		return fmt.Errorf("%s cannot be combined with %s or -rank-pattern", procFlag, rankFlag)
	}
	if s.rankPattern != "" {
		if _, err := regexp.Compile(s.rankPattern); err != nil {
			return fmt.Errorf("-rank-pattern: %w", err)
		}
	}
	return nil
}

func (s rankSelector) describe(prefix string) string {
	switch {
	case s.process != 0:
		return fmt.Sprintf("-%sprocess %d", prefix, s.process)
	case s.rank != "" && s.rankPattern != "":
		return fmt.Sprintf("-%srank %q (-rank-pattern %q)", prefix, s.rank, s.rankPattern)
	case s.rank != "":
		return fmt.Sprintf("-%srank %q", prefix, s.rank)
	case s.rankPattern != "":
		return fmt.Sprintf("-rank-pattern %q", s.rankPattern)
	default:
		return ""
	}
}

func formatSelectedRank(process uint64, rank string) string {
	switch {
	case rank != "" && process != 0:
		return fmt.Sprintf("%s (pid %d)", rank, process)
	case rank != "":
		return rank
	case process != 0:
		return fmt.Sprintf("pid %d", process)
	default:
		return ""
	}
}

type rankCandidate struct {
	gen     processGeneration
	journal string
}

func (c rankCandidate) summary() string {
	if c.gen.Command != "" {
		return fmt.Sprintf("pid %d (%s)", c.gen.Process, c.gen.Command)
	}
	if c.gen.Generation != 0 {
		return fmt.Sprintf("pid %d gen %d", c.gen.Process, c.gen.Generation)
	}
	return fmt.Sprintf("pid %d", c.gen.Process)
}

func isJournalMember(name string) bool {
	return strings.HasSuffix(strings.TrimSuffix(name, ".gz"), "capture.journal")
}

// filterCaptureByRank returns a shallow copy of cap whose journal members are
// restricted to the single process generation selected by sel. When sel is
// inactive, cap is returned unchanged.
func filterCaptureByRank(cap *cudaprof.Capture, sel rankSelector) (*cudaprof.Capture, selectedRank, error) {
	return filterCaptureByRankPrefix(cap, sel, "")
}

func filterCaptureByRankPrefix(cap *cudaprof.Capture, sel rankSelector, prefix string) (*cudaprof.Capture, selectedRank, error) {
	if !sel.active() {
		return cap, selectedRank{}, nil
	}
	if err := sel.validate(prefix); err != nil {
		return nil, selectedRank{}, err
	}
	if cap == nil {
		return nil, selectedRank{}, errors.New("nil capture")
	}
	candidates := discoverRankCandidates(cap)
	if len(candidates) == 0 {
		return nil, selectedRank{}, fmt.Errorf("%s: capture lists no process generations", sel.describe(prefix))
	}
	matches, err := matchRankCandidates(candidates, sel)
	if err != nil {
		return nil, selectedRank{}, err
	}
	switch len(matches) {
	case 0:
		return nil, selectedRank{}, fmt.Errorf("%s matched no process generation (available: %s)", sel.describe(prefix), formatRankCandidates(candidates))
	case 1:
	default:
		return nil, selectedRank{}, fmt.Errorf("ambiguous %s: matches %d process generations (%s); disambiguate with -%sprocess PID or -rank-pattern RE",
			sel.describe(prefix), len(matches), formatRankCandidates(matches), prefix)
	}
	chosen := matches[0]
	if chosen.journal == "" {
		return nil, selectedRank{}, fmt.Errorf("%s selected %s, which has no journal member in the capture", sel.describe(prefix), chosen.summary())
	}

	filtered := *cap
	filtered.Files = make(map[string][]byte, len(cap.Files))
	for name, data := range cap.Files {
		if isJournalMember(name) && name != chosen.journal {
			continue
		}
		filtered.Files[name] = data
	}
	label := sel.rank
	if label == "" {
		label = chosen.gen.Command
	}
	return &filtered, selectedRank{
		Process:    chosen.gen.Process,
		Generation: chosen.gen.Generation,
		Command:    chosen.gen.Command,
		Label:      label,
	}, nil
}

func discoverRankCandidates(cap *cudaprof.Capture) []rankCandidate {
	var status captureResult
	if data, ok := cap.Files["capture-status.json"]; ok {
		var env struct {
			Status captureResult `json:"status"`
		}
		if json.Unmarshal(data, &env) == nil {
			status = env.Status
		}
	}
	pc := status.ProcessCompleteness
	if pc == nil && (len(status.WorkerGenerations) > 0 || status.TargetPID > 0) {
		pc = deriveProcessCompleteness(status)
	}

	var journals []string
	for name := range cap.Files {
		if isJournalMember(name) {
			journals = append(journals, name)
		}
	}
	sort.Strings(journals)

	if pc != nil && len(pc.Generations) > 0 {
		out := make([]rankCandidate, 0, len(pc.Generations))
		for _, g := range pc.Generations {
			if !g.Selected {
				continue
			}
			j := findGenerationJournal(g, status.TargetPID, cap.Files, journals)
			out = append(out, rankCandidate{gen: g, journal: j})
		}
		return out
	}

	// Fallback when capture-status.json has no process_completeness block:
	// discover worker generations from journal member names.
	var out []rankCandidate
	for _, name := range journals {
		if pid, gen, ok := parseWorkerJournalName(name); ok {
			out = append(out, rankCandidate{
				gen:     processGeneration{Process: pid, Generation: gen, Role: "child", Selected: true},
				journal: name,
			})
			continue
		}
		if (name == "capture.journal" || name == "capture.journal.gz") && status.TargetPID > 0 {
			out = append(out, rankCandidate{
				gen:     processGeneration{Process: uint64(status.TargetPID), Role: "target", Selected: true},
				journal: name,
			})
		}
	}
	return out
}

func findGenerationJournal(g processGeneration, targetPID int, files map[string][]byte, journals []string) string {
	base := fmt.Sprintf("worker-process-%d-%d-capture.journal", g.Process, g.Generation)
	if _, ok := files[base]; ok {
		return base
	}
	if _, ok := files[base+".gz"]; ok {
		return base + ".gz"
	}
	if g.Role == "target" || (targetPID > 0 && g.Process == uint64(targetPID)) {
		if _, ok := files["capture.journal"]; ok {
			return "capture.journal"
		}
		if _, ok := files["capture.journal.gz"]; ok {
			return "capture.journal.gz"
		}
	}
	// If generation was not recorded (0), match a unique worker journal for this PID.
	if g.Generation == 0 {
		prefix := fmt.Sprintf("worker-process-%d-", g.Process)
		var matched string
		for _, name := range journals {
			if strings.HasPrefix(name, prefix) {
				if matched != "" {
					return ""
				}
				matched = name
			}
		}
		return matched
	}
	return ""
}

func parseWorkerJournalName(name string) (pid, gen uint64, ok bool) {
	trimmed := strings.TrimSuffix(name, ".gz")
	if !strings.HasPrefix(trimmed, "worker-process-") || !strings.HasSuffix(trimmed, "-capture.journal") {
		return 0, 0, false
	}
	mid := strings.TrimSuffix(strings.TrimPrefix(trimmed, "worker-process-"), "-capture.journal")
	pStr, gStr, found := strings.Cut(mid, "-")
	if !found {
		return 0, 0, false
	}
	p, err1 := strconv.ParseUint(pStr, 10, 64)
	g, err2 := strconv.ParseUint(gStr, 10, 64)
	if err1 != nil || err2 != nil || p == 0 {
		return 0, 0, false
	}
	return p, g, true
}

func matchRankCandidates(candidates []rankCandidate, sel rankSelector) ([]rankCandidate, error) {
	var matches []rankCandidate
	switch {
	case sel.process != 0:
		for _, c := range candidates {
			if c.gen.Process == sel.process {
				matches = append(matches, c)
			}
		}
		return matches, nil

	case sel.rankPattern != "":
		re, err := regexp.Compile(sel.rankPattern)
		if err != nil {
			return nil, fmt.Errorf("-rank-pattern: %w", err)
		}
		for _, c := range candidates {
			if c.gen.Command == "" {
				continue
			}
			if sel.rank == "" {
				if re.MatchString(c.gen.Command) {
					matches = append(matches, c)
				}
				continue
			}
			m := re.FindStringSubmatch(c.gen.Command)
			if m == nil {
				continue
			}
			tok := m[0]
			if len(m) > 1 {
				tok = m[1]
			}
			if strings.EqualFold(tok, sel.rank) {
				matches = append(matches, c)
			}
		}
		return matches, nil

	case sel.rank != "":
		re, err := regexp.Compile(`(?i)(?:^|[^A-Za-z0-9])` + regexp.QuoteMeta(sel.rank) + `(?:$|[^A-Za-z0-9])`)
		if err != nil {
			return nil, fmt.Errorf("-rank: %w", err)
		}
		for _, c := range candidates {
			if c.gen.Command != "" && re.MatchString(c.gen.Command) {
				matches = append(matches, c)
			}
		}
		if len(matches) == 0 {
			if pid, err := strconv.ParseUint(sel.rank, 10, 64); err == nil && pid > 0 {
				for _, c := range candidates {
					if c.gen.Process == pid {
						matches = append(matches, c)
					}
				}
			}
		}
		return matches, nil
	}
	return nil, nil
}

func formatRankCandidates(candidates []rankCandidate) string {
	parts := make([]string, len(candidates))
	for i, c := range candidates {
		parts[i] = c.summary()
	}
	return strings.Join(parts, ", ")
}
