package faultbench

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise/advisecheck"
)

// Tools scored by the benchmark.
const (
	ToolAdvise = "advise" // cudaprof advise --format=json
	ToolITL    = "itl"    // the lane 58 ITL tail classifier, itltail
)

//go:embed causes.tsv
var causesTSV []byte

// A CauseMap translates each tool's cause names to the fault classes they
// name. A cause that names no fault class, such as a capture-integrity
// finding, maps to the empty set. A cause mapped to two or more classes
// cannot tell them apart, and naming it is never correct.
type CauseMap struct {
	SHA256 string // of the map's text
	causes map[string]map[string][]Class
}

// DefaultCauseMap returns the map in causes.tsv. It was written from the
// advise rule table's inputs and the lane 58 cause definitions, before any
// benchmark output existed.
func DefaultCauseMap() *CauseMap {
	m, err := ParseCauseMap(causesTSV)
	if err != nil {
		panic(err) // causes.tsv is checked by TestDefaultCauseMap
	}
	return m
}

// ParseCauseMap parses a cause map: a header line "tool\tcause\tclasses"
// and one line per cause, with classes a comma-separated list or "-" for
// none. Every advise rule in the advisecheck rule table must be listed,
// and no other, so that no advise finding maps by default.
func ParseCauseMap(data []byte) (*CauseMap, error) {
	sum := sha256.Sum256(data)
	m := &CauseMap{SHA256: hex.EncodeToString(sum[:]), causes: make(map[string]map[string][]Class)}
	lines := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	if lines[0] != "tool\tcause\tclasses" {
		return nil, fmt.Errorf("cause map: bad header %q", lines[0])
	}
	for n, line := range lines[1:] {
		f := strings.Split(line, "\t")
		if len(f) != 3 || f[0] == "" || f[1] == "" {
			return nil, fmt.Errorf("cause map: line %d: want tool, cause and classes", n+2)
		}
		tool, cause := f[0], f[1]
		if tool != ToolAdvise && tool != ToolITL {
			return nil, fmt.Errorf("cause map: line %d: unknown tool %q", n+2, tool)
		}
		if m.causes[tool] == nil {
			m.causes[tool] = make(map[string][]Class)
		}
		if _, dup := m.causes[tool][cause]; dup {
			return nil, fmt.Errorf("cause map: line %d: %s %s listed twice", n+2, tool, cause)
		}
		classes := []Class{}
		if f[2] != "-" {
			for _, c := range strings.Split(f[2], ",") {
				if !knownClass(Class(c)) || Class(c) == NoFault {
					return nil, fmt.Errorf("cause map: line %d: unknown class %q", n+2, c)
				}
				classes = append(classes, Class(c))
			}
		}
		m.causes[tool][cause] = classes
	}
	rules, err := advisecheck.Rules()
	if err != nil {
		return nil, fmt.Errorf("cause map: %w", err)
	}
	var ids []string
	for _, r := range rules {
		ids = append(ids, r.ID)
		if _, ok := m.causes[ToolAdvise][r.ID]; !ok {
			return nil, fmt.Errorf("cause map: advise rule %s is not mapped", r.ID)
		}
	}
	for cause := range m.causes[ToolAdvise] {
		if !slices.Contains(ids, cause) {
			return nil, fmt.Errorf("cause map: advise rule %s is not in the rule table", cause)
		}
	}
	return m, nil
}

// Classes returns the classes tool's cause names, and whether the map
// lists the cause at all.
func (m *CauseMap) Classes(tool, cause string) ([]Class, bool) {
	c, ok := m.causes[tool][cause]
	return c, ok
}
