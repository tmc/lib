package main

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"
)

// servePTXModule is what kernelSandbox compares between two serve.cu
// compilations: the module-scope variables, by name, with each one's
// declaration less its name and initializer, and a digest of each entry
// point's text.
type servePTXModule struct {
	globals map[string]string
	entries map[string][32]byte
}

var ptxBlockComment = regexp.MustCompile(`(?s)/\*.*?\*/`)
var ptxLineComment = regexp.MustCompile(`//[^\n]*`)
var ptxEntryName = regexp.MustCompile(`\.entry\s+([A-Za-z_$%][\w$]*)`)

// ptxModuleDirective matches the module directives that end at the line,
// not at a semicolon.
var ptxModuleDirective = regexp.MustCompile(`(?m)^\s*\.(version|target|address_size)\b[^\n]*$`)

// parseServePTX scans ptx's module-scope statements. A .global or .const
// statement declares a variable; an .entry statement and its body make an
// entry point. Function bodies are skipped, so shared and local variables
// declared inside them are not globals.
func parseServePTX(ptx string) (servePTXModule, error) {
	m := servePTXModule{globals: map[string]string{}, entries: map[string][32]byte{}}
	text := ptxLineComment.ReplaceAllString(ptxBlockComment.ReplaceAllString(ptx, " "), "")
	text = ptxModuleDirective.ReplaceAllString(text, "")
	var stmt strings.Builder
	init := 0 // depth of initializer braces in stmt
	for i := 0; i < len(text); i++ {
		c := text[i]
		switch {
		case c == '{' && init == 0 && !strings.Contains(stmt.String(), "="):
			// A function body: find its end.
			depth, j := 1, i+1
			for ; j < len(text) && depth > 0; j++ {
				switch text[j] {
				case '{':
					depth++
				case '}':
					depth--
				}
			}
			if depth != 0 {
				return m, errors.New("ptx: unterminated function body")
			}
			head := stmt.String()
			if e := ptxEntryName.FindStringSubmatch(head); e != nil {
				if _, dup := m.entries[e[1]]; dup {
					return m, fmt.Errorf("ptx: entry %s defined twice", e[1])
				}
				m.entries[e[1]] = sha256.Sum256([]byte(head + text[i:j]))
			}
			stmt.Reset()
			i = j - 1
		case c == '{':
			init++
			stmt.WriteByte(c)
		case c == '}':
			if init == 0 {
				return m, errors.New("ptx: unbalanced brace")
			}
			init--
			stmt.WriteByte(c)
		case c == ';' && init == 0:
			if err := m.declare(stmt.String()); err != nil {
				return m, err
			}
			stmt.Reset()
		default:
			stmt.WriteByte(c)
		}
	}
	if strings.TrimSpace(stmt.String()) != "" {
		return m, errors.New("ptx: unterminated statement")
	}
	return m, nil
}

// declare records stmt if it declares a module-scope variable.
func (m servePTXModule) declare(stmt string) error {
	decl, _, _ := strings.Cut(stmt, "=")
	f := strings.Fields(decl)
	global := false
	for _, w := range f {
		if w == ".global" || w == ".const" {
			global = true
		}
	}
	if !global || len(f) < 2 {
		return nil
	}
	name, dims, _ := strings.Cut(f[len(f)-1], "[")
	if dims != "" {
		dims = "[" + dims
	}
	if _, dup := m.globals[name]; dup {
		return fmt.Errorf("ptx: global %s declared twice", name)
	}
	m.globals[name] = strings.Join(f[:len(f)-1], " ") + dims
	return nil
}

// serveSandboxGlobals are the serve.cu module variables the host writes.
// A swap carries their values into the new module.
var serveSandboxGlobals = []string{"serve_hold_ns", "serve_iket_prof"}

// checkServeGlobals refuses a candidate whose module-scope variables differ
// from the serving module's in name, state space, alignment, type or size.
// A new variable would start at zero in the new module while the host
// never writes it, and a changed one would take the wrong bytes.
func checkServeGlobals(serving, candidate servePTXModule) error {
	for name, decl := range candidate.globals {
		was, ok := serving.globals[name]
		switch {
		case !ok:
			return fmt.Errorf("candidate declares global %s (%s), which the serving module lacks", name, decl)
		case was != decl:
			return fmt.Errorf("candidate changes global %s from %q to %q", name, was, decl)
		}
	}
	for name := range serving.globals {
		if _, ok := candidate.globals[name]; !ok {
			return fmt.Errorf("candidate drops global %s", name)
		}
	}
	return nil
}

// changedServeEntries returns the entries of names whose text differs
// between the two modules.
func changedServeEntries(serving, candidate servePTXModule, names []string) []string {
	var changed []string
	for _, name := range names {
		if serving.entries[name] != candidate.entries[name] {
			changed = append(changed, name)
		}
	}
	return changed
}

// sandboxCandidate names an installed generation.
type sandboxCandidate struct {
	Version uint64 `json:"version"`
	Label   string `json:"label"`
	Source  string `json:"source"` // hex sha256 of the source passed to Install
}

// sandboxReport is the result of Check, and of Time. Durations are host wall clock;
// step timings are host wall clock of whole serve steps, which wait for
// the device.
type sandboxReport struct {
	Candidate sandboxCandidate     `json:"candidate"`
	Passed    bool                 `json:"passed"`
	Reason    string               `json:"reason,omitempty"`  // first failed requirement
	Changed   []string             `json:"changed,omitempty"` // entries whose PTX differs from the serving generation
	Worst     float64              `json:"worst_logit_diff"`
	Deep      bool                 `json:"deep,omitempty"`   // CheckDeep, not Check
	Positions int                  `json:"positions"`        // the longest context the probe attended
	Shapes    []sandboxShapeTiming `json:"shapes,omitempty"` // set by Time
	Compile   time.Duration        `json:"compile_ns"`
	Probe     time.Duration        `json:"probe_ns"`
	Timing    time.Duration        `json:"timing_ns,omitempty"`
}

// sandboxShapeTiming compares one step shape on the two generations.
type sandboxShapeTiming struct {
	Rows      int           `json:"rows"`
	Kernels   []string      `json:"kernels"` // changed entries the shape launches
	Serving   time.Duration `json:"serving_ns"`
	Candidate time.Duration `json:"candidate_ns"`
}

// sandboxState reports the serving and installed generations and the
// last swap.
type sandboxState struct {
	Serving     sandboxCandidate  `json:"serving"` // Version 0 is the original generation
	Installed   *sandboxCandidate `json:"installed,omitempty"`
	Recaptured  int               `json:"recaptured"`
	SwapPause   time.Duration     `json:"swap_pause_ns"` // longest time one step's lock was held by the last swap
	RolledBack  bool              `json:"rolled_back,omitempty"`
	RollbackErr string            `json:"rollback_error,omitempty"`
}

// kernelSwapResult reports a serve.cu candidate the candidate controller
// ran through a kernelSandbox: its check, absent for a rollback, and the
// state after the swap.
type kernelSwapResult struct {
	Check *sandboxReport `json:"check,omitempty"`
	State sandboxState   `json:"state"`
}
