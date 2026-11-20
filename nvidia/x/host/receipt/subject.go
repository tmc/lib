package receipt

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

// SubjectProgram is the run-subject kind for a program that a verifier-owned
// driver imports and calls. A [KernelArtifact] with no kind is a v0 cubin.
const SubjectProgram = "program"

// ReplayRun is the only replay value slice 1 defines: the subject is run,
// not replayed from captured launches.
const ReplayRun = "run"

// ProcessFreshPerCase runs one process per case.
const ProcessFreshPerCase = "fresh_per_case"

// RunFields are the run-subject fields of a [KernelArtifact]. They are all
// absent on a v0 cubin artifact, which then serializes as before.
type RunFields struct {
	Kind         string    `json:"kind,omitempty"`
	Original     *Original `json:"original,omitempty"`
	Port         *Port     `json:"port,omitempty"`
	Runtime      Runtime   `json:"runtime,omitzero"`
	DriverSHA256 string    `json:"driver_sha256,omitempty"`
	Entry        string    `json:"entry,omitempty"`
	Init         InitArgs  `json:"init,omitzero"`
	Env          Env       `json:"env,omitzero"`
	// EnvObserved is the environment the producer's run observed but did
	// not pin. It is informational and outside the subjects gate digest.
	EnvObserved *EnvObserved `json:"env_observed,omitempty"`
	Process     *Process     `json:"process,omitempty"`
	Replay      string       `json:"replay,omitempty"`
}

// Original identifies the unported file a port starts from.
type Original struct {
	SHA256 string `json:"sha256"`
	Source string `json:"source"`
}

// A Port is a list of normative line replacements that turn the original
// file into the file that runs.
type Port struct {
	Reason string     `json:"reason"`
	Edits  []PortEdit `json:"edits"`
}

// A PortEdit replaces line Line (1-based) of the original, which must equal
// Old exactly, with New.
type PortEdit struct {
	Line int    `json:"line"`
	Old  string `json:"old"`
	New  string `json:"new"`
}

// Runtime pins the runtime versions the driver observes, such as "python",
// "torch", "torch_cuda" and "cuda_toolkit". A runner requires each to equal
// the value its run reports.
type Runtime map[string]string

// IsZero reports whether rt is absent, as opposed to present and empty.
func (rt Runtime) IsZero() bool { return rt == nil }

// Env pins every environment variable a program reads. It is required for
// run subjects, even when empty.
type Env map[string]string

// IsZero reports whether e is absent, as opposed to present and empty.
func (e Env) IsZero() bool { return e == nil }

// InitArgs are the constructor arguments of a program entry. An element
// {"dim": "<name>"} resolves to that case dim; any other element is a
// literal JSON value.
type InitArgs []json.RawMessage

// IsZero reports whether a is absent, as opposed to present and empty.
func (a InitArgs) IsZero() bool { return a == nil }

// Process describes how a subject's process runs: Calls forward calls per
// process, of which RecordedCall (1-based) carries the recorded metrics.
type Process struct {
	Mode         string `json:"mode"`
	Calls        int    `json:"calls"`
	RecordedCall int    `json:"recorded_call"`
}

// A Control is an honest subject graded exactly like the candidate.
type Control struct {
	ID       string         `json:"id"`
	Subject  KernelArtifact `json:"subject"`
	MustPass *bool          `json:"must_pass,omitempty"`
}

// ClaimScope states what a receipt with run subjects covers. Validate
// requires it whenever a subject has replay "run".
type ClaimScope struct {
	CasesOnly        bool   `json:"cases_only"`
	CodePathRecorded bool   `json:"code_path_recorded"`
	Ported           bool   `json:"ported"`
	ProcessModel     string `json:"process_model"`
	Statement        string `json:"statement"`
}

// Claim relations.
const (
	RelationAuthorContract                = "author_contract"
	RelationAuthorContractPlusAdversarial = "author_contract_plus_adversarial"
)

// A Claim is the informational claim under test. Its assessment is derived
// by the report, never written by the producer.
type Claim struct {
	Source      string  `json:"source"`
	Subject     string  `json:"subject"`
	Metric      string  `json:"metric"`
	Value       float64 `json:"value"`
	DeviceClass string  `json:"device_class"`
	Statement   string  `json:"statement"`
	Relation    string  `json:"relation"`
}

// ApplyPort applies the port's line replacements to original and returns
// the ported bytes. Lines are separated by "\n"; line l (1-based) must equal
// edit.Old exactly, and edit.New may not contain a newline, so the line
// count is unchanged. Edits must be in strictly increasing line order.
func ApplyPort(original []byte, p *Port) ([]byte, error) {
	if p == nil {
		return original, nil
	}
	lines := bytes.Split(original, []byte("\n"))
	prev := 0
	for i, e := range p.Edits {
		if e.Line <= prev {
			return nil, fmt.Errorf("port edit %d: line %d not after line %d", i, e.Line, prev)
		}
		prev = e.Line
		if e.Line > len(lines) {
			return nil, fmt.Errorf("port edit %d: line %d beyond end of file (%d lines)", i, e.Line, len(lines))
		}
		if strings.ContainsAny(e.New, "\n") {
			return nil, fmt.Errorf("port edit %d: new text contains a newline", i)
		}
		if got := string(lines[e.Line-1]); got != e.Old {
			return nil, fmt.Errorf("port edit %d: line %d is %q, want %q", i, e.Line, got, e.Old)
		}
		lines[e.Line-1] = []byte(e.New)
	}
	return bytes.Join(lines, []byte("\n")), nil
}

// CheckPort re-applies the port of the run subject with digest sha256 and
// run fields a to the original file's bytes (verify step 3b) and reports, as
// field subjects.<id>.port, whether the result hashes to sha256. It also
// checks the original's digest. A subject with no original yields nothing.
func CheckPort(id, sha256 string, a RunFields, original []byte) []FieldResult {
	field := "subjects." + id + ".port"
	if a.Original == nil {
		return nil
	}
	if got := DigestBytes(original); got != a.Original.SHA256 {
		return []FieldResult{{Field: "subjects." + id + ".original", Agree: false, Recorded: a.Original.SHA256, Observed: got}}
	}
	ported, err := ApplyPort(original, a.Port)
	if err != nil {
		return []FieldResult{{Field: field, Agree: false, Recorded: sha256, Observed: "ERROR", Detail: err.Error()}}
	}
	got := DigestBytes(ported)
	detail := ""
	if a.Port != nil {
		detail = fmt.Sprintf("%d edit(s): %s", len(a.Port.Edits), a.Port.Reason)
	}
	return []FieldResult{{Field: field, Agree: got == sha256, Recorded: sha256, Observed: got, Detail: detail}}
}

// isRun reports whether the run fields describe a run-only subject.
func (a RunFields) isRun() bool { return a.Replay == ReplayRun }

// validateRun checks the run fields of the subject named field with digest
// sha256. A subject with no kind has no run fields.
func (a RunFields) validateRun(field, sha256 string) error {
	if a.Kind == "" {
		if a.Original != nil || a.Port != nil || a.Runtime != nil || a.DriverSHA256 != "" || a.Entry != "" ||
			a.Init != nil || a.Env != nil || a.EnvObserved != nil || a.Process != nil || a.Replay != "" {
			return fmt.Errorf("%s: run-subject fields without kind", field)
		}
		return nil
	}
	if a.Kind != SubjectProgram {
		return fmt.Errorf("%s: unknown kind %q", field, a.Kind)
	}
	if !ValidDigest(sha256) {
		return fmt.Errorf("%s: invalid sha256 %q", field, sha256)
	}
	if a.Replay != ReplayRun {
		return fmt.Errorf("%s: replay %q, want %q", field, a.Replay, ReplayRun)
	}
	if a.Env == nil {
		return fmt.Errorf("%s: env is required, even when empty", field)
	}
	if a.Runtime == nil {
		return fmt.Errorf("%s: runtime is required", field)
	}
	if err := validatePinned(field, a.Env); err != nil {
		return err
	}
	if a.EnvObserved != nil {
		if err := a.EnvObserved.validate(field, a.Env); err != nil {
			return err
		}
	}
	if !ValidDigest(a.DriverSHA256) {
		return fmt.Errorf("%s: invalid driver_sha256 %q", field, a.DriverSHA256)
	}
	if strings.TrimSpace(a.Entry) == "" {
		return fmt.Errorf("%s: entry is empty", field)
	}
	if a.Init == nil {
		return fmt.Errorf("%s: init is required, even when empty", field)
	}
	for i, raw := range a.Init {
		if !json.Valid(raw) {
			return fmt.Errorf("%s: init[%d] is not JSON", field, i)
		}
	}
	p := a.Process
	if p == nil || p.Mode != ProcessFreshPerCase || p.Calls < 1 || p.RecordedCall < 1 || p.RecordedCall > p.Calls {
		return fmt.Errorf("%s: process %+v, want mode %s with 1 <= recorded_call <= calls", field, p, ProcessFreshPerCase)
	}
	if a.Port != nil && a.Original == nil {
		return fmt.Errorf("%s: port without original", field)
	}
	if o := a.Original; o != nil {
		if !ValidDigest(o.SHA256) || (o.Source != SourceBundle && o.Source != SourceEnvironment) {
			return fmt.Errorf("%s.original: invalid %+v", field, *o)
		}
	}
	if a.Port != nil {
		if len(a.Port.Edits) == 0 || strings.TrimSpace(a.Port.Reason) == "" {
			return fmt.Errorf("%s.port: needs a reason and at least one edit", field)
		}
		prev := 0
		for i, e := range a.Port.Edits {
			if e.Line <= prev || strings.ContainsAny(e.New, "\n") || strings.ContainsAny(e.Old, "\n") {
				return fmt.Errorf("%s.port.edits[%d]: invalid edit", field, i)
			}
			prev = e.Line
		}
	}
	return nil
}

// validateInit checks an init template (SLICE1 §6.1): every element is
// JSON, and an element {"dim": "<name>"} names a dim of the inputs.
func validateInit(field string, init InitArgs, dims map[string]bool) error {
	for i, raw := range init {
		var ref map[string]json.RawMessage
		if json.Unmarshal(raw, &ref) != nil {
			continue // a literal
		}
		d, ok := ref["dim"]
		if !ok {
			continue
		}
		var name string
		if len(ref) != 1 || json.Unmarshal(d, &name) != nil || !dims[name] {
			return fmt.Errorf("%s.init[%d]: %s is not {\"dim\": <declared dim>}", field, i, raw)
		}
	}
	return nil
}
