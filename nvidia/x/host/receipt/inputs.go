package receipt

// Inputs is the inputs section of a receipt: the declared input and output
// tensors and the named cases, each with its input bytes.
type Inputs struct {
	Tensors []TensorDecl `json:"tensors"`
	Outputs []TensorDecl `json:"outputs"`
	Cases   []Case       `json:"cases"`
}

// A TensorDecl declares a named tensor by dtype and symbolic dims, such as
// ["B", "H", "S", "D"], which each case resolves.
type TensorDecl struct {
	Name  string   `json:"name"`
	DType DType    `json:"dtype"`
	Dims  []string `json:"dims"`
}

// A CaseRole says whose case it is. It does not affect grading.
type CaseRole string

const (
	RoleNominal      CaseRole = "nominal"
	RoleAuthorStress CaseRole = "author_stress"
	RoleAdversarial  CaseRole = "adversarial"
)

// A Case is one named input case. Its Values are the contract; Provenance is
// informational and never compared.
type Case struct {
	ID          string            `json:"id"`
	Role        CaseRole          `json:"role"`
	Dims        map[string]int64  `json:"dims"`
	Values      []TensorRecord    `json:"values"`
	DerivedFrom string            `json:"derived_from,omitempty"`
	Transform   *Transform        `json:"transform,omitempty"`
	Invariants  []Invariant       `json:"invariants,omitempty"`
	Provenance  map[string]string `json:"provenance,omitempty"`
}

// A Transform derives a case's values from its DerivedFrom case: either
// normative Ops, which verify recomputes, or a Note, which documents the
// derivation and makes the report print "derivation not checked".
type Transform struct {
	Ops  []Op   `json:"ops,omitempty"`
	Note string `json:"note,omitempty"`
}

// Normative transform op names.
const (
	OpScale        = "scale"
	OpChannelScale = "channel_scale"
	OpChannelShift = "channel_shift"
)

// StatLowerMedianChannelAbsMax is the channel_shift statistic: the lower
// median, over channels along the op's axis, of each channel's max |x|.
const StatLowerMedianChannelAbsMax = "lower_median_channel_absmax"

// An Op is one normative transform step, computed in Compute precision and
// rounded once to the tensor's dtype, round to nearest even.
type Op struct {
	Op      string  `json:"op"`
	Tensor  string  `json:"tensor"`
	Axis    *int    `json:"axis,omitempty"`
	Index   *int64  `json:"index,omitempty"`
	K       float64 `json:"k"`
	Stat    string  `json:"stat,omitempty"`
	Compute DType   `json:"compute"`
}

// Invariant kinds.
const (
	InvariantBitwiseEqualToCase = "bitwise_equal_to_case"
	InvariantFinite             = "finite"
)

// An Invariant is a property of a case's bytes checked before anything runs.
type Invariant struct {
	Kind    string   `json:"kind"`
	Case    string   `json:"case,omitempty"`
	Tensors []string `json:"tensors"`
}
