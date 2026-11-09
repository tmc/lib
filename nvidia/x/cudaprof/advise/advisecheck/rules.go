package advisecheck

import (
	_ "embed"
	"fmt"
	"strconv"
	"strings"
)

//go:embed rules.tsv
var rulesTSV string

// Output kinds of a rule.
const (
	OutputFlag       = "flag"       // names a pattern; predicts nothing
	OutputBound      = "bound"      // states an upper bound on a saving
	OutputPrediction = "prediction" // states a numeric saving or modeled time
	OutputAggregate  = "aggregate"  // holds other rules' findings
)

// A Rule is one row of the frozen rule table.
type Rule struct {
	ID       string
	Sites    int    // emit sites in the source that can produce ID
	Group    string // static, integrity, geometry, stall, timeline, ...
	Output   string // OutputFlag, OutputBound, OutputPrediction or OutputAggregate
	Severity string // severities the emit site sets, joined by "|"
	Inputs   string // capture data the rule reads
	// Thresholds lists name=value[S] file:line, separated by "; ", with S
	// the source of the value: H hardware specification, M a measured case
	// cited in the code, R follows from a definition, U unexplained. A
	// threshold with no named constant quotes its code in backquotes. The
	// cited line holds the quoted code, or the constant's name or value.
	Thresholds string
	// Plant is the planted cause that should fire the rule, or
	// "NOT_PLANTABLE: reason".
	Plant string
}

// Plantable reports whether r has a planted cause.
func (r Rule) Plantable() bool {
	return !strings.HasPrefix(r.Plant, "NOT_PLANTABLE")
}

var ruleColumns = []string{"id", "sites", "group", "output", "severity", "inputs", "thresholds", "plant"}

// Rules parses the frozen rule table.
func Rules() ([]Rule, error) {
	return parseRules(rulesTSV)
}

func parseRules(text string) ([]Rule, error) {
	lines := strings.Split(strings.TrimRight(text, "\n"), "\n")
	if len(lines) == 0 || lines[0] != strings.Join(ruleColumns, "\t") {
		return nil, fmt.Errorf("rules.tsv: header is not %q", strings.Join(ruleColumns, "\t"))
	}
	var rules []Rule
	seen := make(map[string]bool)
	for i, line := range lines[1:] {
		f := strings.Split(line, "\t")
		if len(f) != len(ruleColumns) {
			return nil, fmt.Errorf("rules.tsv:%d: %d fields, want %d", i+2, len(f), len(ruleColumns))
		}
		n, err := strconv.Atoi(f[1])
		if err != nil || n < 1 {
			return nil, fmt.Errorf("rules.tsv:%d: bad site count %q", i+2, f[1])
		}
		r := Rule{ID: f[0], Sites: n, Group: f[2], Output: f[3], Severity: f[4], Inputs: f[5], Thresholds: f[6], Plant: f[7]}
		switch r.Output {
		case OutputFlag, OutputBound, OutputPrediction, OutputAggregate:
		default:
			return nil, fmt.Errorf("rules.tsv:%d: unknown output %q", i+2, r.Output)
		}
		if r.ID == "" || seen[r.ID] {
			return nil, fmt.Errorf("rules.tsv:%d: empty or duplicate id %q", i+2, r.ID)
		}
		if r.Plant == "" {
			return nil, fmt.Errorf("rules.tsv:%d: rule %s has no planted cause and no NOT_PLANTABLE reason", i+2, r.ID)
		}
		seen[r.ID] = true
		rules = append(rules, r)
	}
	return rules, nil
}
