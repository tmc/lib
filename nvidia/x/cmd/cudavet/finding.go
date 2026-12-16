package main

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudacallgraph"
)

// Severities of a [Finding].
const (
	// SeverityError is a defect the check proved.
	SeverityError = "error"
	// SeverityWarning is a performance or architecture-feature gap that does
	// not prove a correctness defect.
	SeverityWarning = "warning"
	// SeverityUnknown is a question the check could not decide. It is a
	// gap in the analysis, not a defect, and does not fail a run.
	SeverityUnknown = "unknown"
)

// A Finding is one result of a cubin check.
//
// Posn names the place: file:kernel+0xPC for an instruction, file:kernel
// for a kernel, or file for the whole cubin. In package mode the same
// check names appear as the diagnostic category.
type Finding struct {
	Posn         string                    `json:"posn"`
	Check        string                    `json:"check"`
	Severity     string                    `json:"severity"`
	Kernel       string                    `json:"kernel,omitempty"`
	PC           string                    `json:"pc,omitempty"`
	Reachability cudacallgraph.ReachStatus `json:"reachability,omitempty"`
	Message      string                    `json:"message"`

	// UndecidedShared lists the accesses represented by a shared-bounds
	// unknown summary. The text report still prints one summary.
	UndecidedShared []SharedAccessWitness `json:"undecided_shared,omitempty"`
}

// SharedAccessWitness describes an access whose shared bound is unknown.
type SharedAccessWitness struct {
	PC     string `json:"pc"`
	Opcode string `json:"opcode"`
	Bytes  int    `json:"bytes"`
	Reason string `json:"reason"`
}

func (f Finding) String() string {
	s := f.Posn + ": " + f.Check + ": " + f.Message
	switch f.Severity {
	case SeverityUnknown:
		s += " (unknown)"
	case SeverityWarning:
		s += " (warning)"
	}
	return s
}

// A checkSet is the set of checks selected with -checks. The nil set
// selects every check.
type checkSet map[string]bool

// parseChecks parses a comma-separated -checks value against the known
// check names.
func parseChecks(s string, known []string) (checkSet, error) {
	if strings.TrimSpace(s) == "" || s == "all" {
		return nil, nil
	}
	set := make(checkSet)
	for _, name := range strings.Split(s, ",") {
		name = strings.TrimSpace(name)
		if !slices.Contains(known, name) {
			return nil, fmt.Errorf("unknown check %q (have %s)", name, strings.Join(known, ", "))
		}
		set[name] = true
	}
	return set, nil
}

// has reports whether the check named name is selected.
func (s checkSet) has(name string) bool { return s == nil || s[name] }
