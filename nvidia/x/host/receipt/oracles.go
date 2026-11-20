package receipt

// Oracle roles, origins, program sources and agreement rules.
const (
	OracleRolePrimary    = "primary"
	OracleRoleCrossCheck = "cross_check"

	OriginAuthor  = "author"
	OriginChecker = "checker"

	SourceBundle      = "bundle"
	SourceEnvironment = "environment"

	OracleAgreementAllVerdicts = "all_verdicts"
)

// An Oracle is a reference program whose outputs the subjects are graded
// against. Outputs maps case id to the oracle's output tensors.
type Oracle struct {
	ID         string                    `json:"id"`
	Role       string                    `json:"role"`
	Origin     string                    `json:"origin"`
	Precision  DType                     `json:"precision"`
	Program    Program                   `json:"program"`
	Device     string                    `json:"device"`
	Outputs    map[string][]TensorRecord `json:"outputs"`
	RerunBound map[string]RerunBound     `json:"rerun_bound,omitempty"`
	// RerunMaskRows is how many elements of a mask built from this
	// oracle's re-run outputs may differ from the mask built from its
	// pinned outputs. The default is 0.
	RerunMaskRows int64 `json:"rerun_mask_rows,omitempty"`
}

// A Program identifies a program file by digest. Source "bundle" means the
// bytes ship in the bundle; "environment" means the verifier supplies them
// and their digest must match. Init holds the constructor arguments of a
// class entry, resolved like a subject's.
type Program struct {
	SHA256 string   `json:"sha256"`
	Hint   string   `json:"hint,omitempty"`
	Source string   `json:"source"`
	Entry  string   `json:"entry"`
	Init   InitArgs `json:"init,omitzero"`
}

// A RerunBound bounds how far a re-run oracle output may be from the pinned
// one, elementwise.
type RerunBound struct {
	MaxAbs float64 `json:"max_abs"`
}
