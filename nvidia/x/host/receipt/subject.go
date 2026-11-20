package receipt

import "encoding/json"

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
	Process      *Process  `json:"process,omitempty"`
	Replay       string    `json:"replay,omitempty"`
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
