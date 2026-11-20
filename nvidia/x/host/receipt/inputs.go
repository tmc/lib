package receipt

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
)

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

// ApplyOps applies normative ops, in order, to the named tensors of values
// and returns the resulting tensors; tensors no op names are returned
// unchanged. Each op computes in its Compute precision (f32 or f64): every
// element of the tensor is converted to that precision, each arithmetic
// step rounds to it (no fused multiply-add), and the result is rounded once
// to the tensor's dtype, round to nearest even.
func ApplyOps(ops []Op, values map[string]Tensor) (map[string]Tensor, error) {
	out := make(map[string]Tensor, len(values))
	for k, v := range values {
		out[k] = v
	}
	for i, op := range ops {
		t, ok := out[op.Tensor]
		if !ok {
			return nil, fmt.Errorf("op %d (%s): no tensor %q", i, op.Op, op.Tensor)
		}
		nt, err := applyOp(op, t)
		if err != nil {
			return nil, fmt.Errorf("op %d (%s %s): %w", i, op.Op, op.Tensor, err)
		}
		out[op.Tensor] = nt
	}
	return out, nil
}

func applyOp(op Op, t Tensor) (Tensor, error) {
	n, err := NumElements(t.Shape)
	if err != nil {
		return Tensor{}, err
	}
	x, err := DecodeF64(t.DType, t.Data, n)
	if err != nil {
		return Tensor{}, err
	}
	// Each step is an f64 operation on two values of the compute precision,
	// rounded to it. For f32 that is the correctly rounded f32 result:
	// f64 has more than 2·24+2 significand bits, so double rounding is
	// innocuous for +, - and ×.
	var round func(float64) float64
	switch op.Compute {
	case DTypeF32:
		round = func(v float64) float64 { return float64(float32(v)) }
	case DTypeF64:
		round = func(v float64) float64 { return v }
	default:
		return Tensor{}, fmt.Errorf("unsupported compute precision %q", op.Compute)
	}
	for i := range x {
		x[i] = round(x[i])
	}
	k := round(op.K)
	// onAxis reports whether flat element i is at op.Index along op.Axis.
	var onAxis func(i int) bool
	var axisLen, inner int64
	if op.Op == OpChannelScale || op.Op == OpChannelShift {
		if op.Axis == nil || op.Index == nil {
			return Tensor{}, errors.New("axis and index are required")
		}
		ax := *op.Axis
		if ax < 0 {
			ax += len(t.Shape)
		}
		if ax < 0 || ax >= len(t.Shape) {
			return Tensor{}, fmt.Errorf("axis %d out of range for rank %d", *op.Axis, len(t.Shape))
		}
		axisLen = t.Shape[ax]
		if *op.Index < 0 || *op.Index >= axisLen {
			return Tensor{}, fmt.Errorf("index %d out of range [0, %d)", *op.Index, axisLen)
		}
		inner = 1
		for _, d := range t.Shape[ax+1:] {
			inner *= d
		}
		idx := *op.Index
		onAxis = func(i int) bool { return int64(i)/inner%axisLen == idx }
	}
	switch op.Op {
	case OpScale:
		for i := range x {
			x[i] = round(x[i] * k)
		}
	case OpChannelScale:
		for i := range x {
			if onAxis(i) {
				x[i] = round(x[i] * k)
			}
		}
	case OpChannelShift:
		if op.Stat != StatLowerMedianChannelAbsMax {
			return Tensor{}, fmt.Errorf("unknown stat %q", op.Stat)
		}
		absmax := make([]float64, axisLen)
		for i, v := range x {
			c := int64(i) / inner % axisLen
			absmax[c] = max(absmax[c], math.Abs(v))
		}
		for _, v := range absmax {
			if math.IsNaN(v) {
				return Tensor{}, errors.New("NaN in channel absmax")
			}
		}
		slices.Sort(absmax)
		shift := round(k * absmax[(len(absmax)-1)/2])
		for i := range x {
			if onAxis(i) {
				x[i] = round(x[i] + shift)
			}
		}
	default:
		return Tensor{}, fmt.Errorf("unknown op %q", op.Op)
	}
	data, err := EncodeF64(t.DType, x)
	if err != nil {
		return Tensor{}, err
	}
	return Tensor{Name: t.Name, DType: t.DType, Shape: t.Shape, Data: data}, nil
}

// caseByID returns the case with the given id and its index.
func (in *Inputs) caseByID(id string) (*Case, int) {
	for i := range in.Cases {
		if in.Cases[i].ID == id {
			return &in.Cases[i], i
		}
	}
	return nil, -1
}

func (c *Case) value(name string) (TensorRecord, bool) {
	for _, v := range c.Values {
		if v.Name == name {
			return v, true
		}
	}
	return TensorRecord{}, false
}

// dims returns the dim names the inputs declare.
func (in *Inputs) dims() map[string]bool {
	out := make(map[string]bool)
	for _, ds := range [][]TensorDecl{in.Tensors, in.Outputs} {
		for _, d := range ds {
			for _, n := range d.Dims {
				out[n] = true
			}
		}
	}
	return out
}

// InputBlobs returns the digests of the input blobs case id needs for step
// 3b: its own values and those of every case on its derived_from chain.
func (in *Inputs) InputBlobs(id string) []string {
	var out []string
	for seen := map[string]bool{}; id != "" && !seen[id]; {
		seen[id] = true
		c, _ := in.caseByID(id)
		if c == nil {
			break
		}
		for _, v := range c.Values {
			if !slices.Contains(out, v.SHA256) {
				out = append(out, v.SHA256)
			}
		}
		id = c.DerivedFrom
	}
	return out
}

// CheckInputs re-derives the inputs of the listed cases (verify step 3b):
// it recomputes each normative transform from the derived_from case's bytes
// and compares every value's digest, and checks each invariant on the
// bytes. It returns one result per check. A missing blob is an error.
func CheckInputs(in *Inputs, b *Bundle, cases []string) ([]FieldResult, error) {
	var res []FieldResult
	add := func(field string, agree bool, rec, obs, detail string) {
		res = append(res, FieldResult{Field: field, Agree: agree, Recorded: rec, Observed: obs, Detail: detail})
	}
	for _, id := range cases {
		c, _ := in.caseByID(id)
		if c == nil {
			return nil, fmt.Errorf("check inputs: no case %q", id)
		}
		if c.Transform != nil && c.DerivedFrom != "" {
			if len(c.Transform.Ops) == 0 {
				add("inputs."+id+".transform", true, "note", "not checked", "derivation not checked")
			} else {
				base, _ := in.caseByID(c.DerivedFrom)
				if base == nil {
					return nil, fmt.Errorf("check inputs: case %s: no case %q", id, c.DerivedFrom)
				}
				vals := make(map[string]Tensor)
				for _, v := range base.Values {
					t, err := b.OpenTensor(v)
					if err != nil {
						return nil, fmt.Errorf("check inputs: case %s: %w", c.DerivedFrom, err)
					}
					vals[v.Name] = t
				}
				got, err := ApplyOps(c.Transform.Ops, vals)
				if err != nil {
					add("inputs."+id+".transform", false, "", "ERROR", err.Error())
					continue
				}
				for _, v := range c.Values {
					t, ok := got[v.Name]
					if !ok {
						add("inputs."+id+"."+v.Name, false, v.SHA256, "absent", "not in "+c.DerivedFrom)
						continue
					}
					obs := DigestBytes(t.Data)
					add("inputs."+id+"."+v.Name, obs == v.SHA256, v.SHA256, obs, "recomputed from "+c.DerivedFrom)
				}
			}
		}
		for i, inv := range c.Invariants {
			field := fmt.Sprintf("inputs.%s.invariants[%d]", id, i)
			switch inv.Kind {
			case InvariantBitwiseEqualToCase:
				other, _ := in.caseByID(inv.Case)
				if other == nil {
					add(field, false, inv.Case, "absent", "no such case")
					continue
				}
				for _, name := range inv.Tensors {
					a, ok1 := c.value(name)
					o, ok2 := other.value(name)
					if !ok1 || !ok2 {
						add(field, false, name, "absent", "tensor missing")
						continue
					}
					// Blobs are content addressed, so equal digests are
					// equal bytes; open both so a missing blob is an error.
					if _, err := b.Open(a.SHA256); err != nil {
						return nil, fmt.Errorf("check inputs: case %s: %w", id, err)
					}
					if _, err := b.Open(o.SHA256); err != nil {
						return nil, fmt.Errorf("check inputs: case %s: %w", inv.Case, err)
					}
					add(field, a.SHA256 == o.SHA256, o.SHA256, a.SHA256, fmt.Sprintf("%s bitwise equal to %s", name, inv.Case))
				}
			case InvariantFinite:
				for _, name := range inv.Tensors {
					rec, ok := c.value(name)
					if !ok {
						add(field, false, name, "absent", "tensor missing")
						continue
					}
					t, err := b.OpenTensor(rec)
					if err != nil {
						return nil, fmt.Errorf("check inputs: case %s: %w", id, err)
					}
					d, err := decodeTensor(t)
					if err != nil {
						return nil, fmt.Errorf("check inputs: case %s: %w", id, err)
					}
					bad := slices.IndexFunc(d.v, func(x float64) bool { return math.IsNaN(x) || math.IsInf(x, 0) })
					obs := "finite"
					if bad >= 0 {
						obs = fmt.Sprintf("non-finite at element %d", bad)
					}
					add(field, bad < 0, "finite", obs, name)
				}
			default:
				add(field, false, inv.Kind, "unknown", "unknown invariant kind")
			}
		}
	}
	return res, nil
}

// maxExactInt is 2^53, the largest integer every JSON reader holds exactly.
const maxExactInt = 1 << 53

// validate checks the inputs section: unique names, resolvable dims, one
// value per declared input with the declared dtype and resolved shape,
// backward-only references, and known ops and invariants.
func (in *Inputs) validate() error {
	names := make(map[string]TensorDecl)
	for _, list := range [][]TensorDecl{in.Tensors, in.Outputs} {
		for _, d := range list {
			if strings.TrimSpace(d.Name) == "" {
				return errors.New("inputs: tensor with empty name")
			}
			if _, dup := names[d.Name]; dup {
				return fmt.Errorf("inputs: duplicate tensor name %q", d.Name)
			}
			if !d.DType.Valid() {
				return fmt.Errorf("inputs: tensor %s: unknown dtype %q", d.Name, d.DType)
			}
			names[d.Name] = d
		}
	}
	if len(in.Tensors) == 0 || len(in.Outputs) == 0 || len(in.Cases) == 0 {
		return errors.New("inputs: tensors, outputs and cases must be non-empty")
	}
	seen := make(map[string]int)
	for i, c := range in.Cases {
		if strings.TrimSpace(c.ID) == "" {
			return fmt.Errorf("inputs.cases[%d]: empty id", i)
		}
		if _, dup := seen[c.ID]; dup {
			return fmt.Errorf("inputs: duplicate case %q", c.ID)
		}
		switch c.Role {
		case RoleNominal, RoleAuthorStress, RoleAdversarial:
		default:
			return fmt.Errorf("inputs.%s: unknown role %q", c.ID, c.Role)
		}
		for k, v := range c.Dims {
			if v <= 0 || v > maxExactInt {
				return fmt.Errorf("inputs.%s: dim %s=%d out of range", c.ID, k, v)
			}
		}
		resolve := func(d TensorDecl) ([]int64, error) {
			shape := make([]int64, len(d.Dims))
			for j, dim := range d.Dims {
				v, ok := c.Dims[dim]
				if !ok {
					return nil, fmt.Errorf("inputs.%s: dim %q of %s unresolved", c.ID, dim, d.Name)
				}
				shape[j] = v
			}
			if _, err := ByteSize(d.DType, shape); err != nil {
				return nil, fmt.Errorf("inputs.%s.%s: %w", c.ID, d.Name, err)
			}
			return shape, nil
		}
		for _, d := range in.Outputs {
			if _, err := resolve(d); err != nil {
				return err
			}
		}
		if len(c.Values) != len(in.Tensors) {
			return fmt.Errorf("inputs.%s: %d values, want one per declared input (%d)", c.ID, len(c.Values), len(in.Tensors))
		}
		for _, d := range in.Tensors {
			v, ok := c.value(d.Name)
			if !ok {
				return fmt.Errorf("inputs.%s: no value for input %s", c.ID, d.Name)
			}
			shape, err := resolve(d)
			if err != nil {
				return err
			}
			if v.DType != d.DType || !slices.Equal(v.Shape, shape) {
				return fmt.Errorf("inputs.%s.%s: %s%v, want %s%v", c.ID, d.Name, v.DType, v.Shape, d.DType, shape)
			}
			if !ValidDigest(v.SHA256) {
				return fmt.Errorf("inputs.%s.%s: invalid sha256 %q", c.ID, d.Name, v.SHA256)
			}
		}
		earlier := func(ref string) error {
			if _, ok := seen[ref]; !ok {
				return fmt.Errorf("inputs.%s: %q is not an earlier case", c.ID, ref)
			}
			return nil
		}
		if c.DerivedFrom != "" {
			if err := earlier(c.DerivedFrom); err != nil {
				return err
			}
			if c.Transform == nil {
				return fmt.Errorf("inputs.%s: derived_from without transform", c.ID)
			}
		}
		if t := c.Transform; t != nil {
			if c.DerivedFrom == "" {
				return fmt.Errorf("inputs.%s: transform without derived_from", c.ID)
			}
			if (len(t.Ops) == 0) == (t.Note == "") {
				return fmt.Errorf("inputs.%s: transform must have exactly one of ops or note", c.ID)
			}
			for j, op := range t.Ops {
				if err := op.validate(names); err != nil {
					return fmt.Errorf("inputs.%s.transform.ops[%d]: %w", c.ID, j, err)
				}
			}
		}
		for j, inv := range c.Invariants {
			switch inv.Kind {
			case InvariantBitwiseEqualToCase:
				if err := earlier(inv.Case); err != nil {
					return fmt.Errorf("invariants[%d]: %w", j, err)
				}
			case InvariantFinite:
			default:
				return fmt.Errorf("inputs.%s.invariants[%d]: unknown kind %q", c.ID, j, inv.Kind)
			}
			if len(inv.Tensors) == 0 {
				return fmt.Errorf("inputs.%s.invariants[%d]: no tensors", c.ID, j)
			}
			for _, n := range inv.Tensors {
				if _, ok := c.value(n); !ok {
					return fmt.Errorf("inputs.%s.invariants[%d]: unknown tensor %q", c.ID, j, n)
				}
			}
		}
		seen[c.ID] = i
	}
	return nil
}

func (op Op) validate(names map[string]TensorDecl) error {
	d, ok := names[op.Tensor]
	if !ok {
		return fmt.Errorf("unknown tensor %q", op.Tensor)
	}
	switch d.DType {
	case DTypeF64, DTypeF32, DTypeF16, DTypeBF16:
	default:
		return fmt.Errorf("op on %s tensor %s", d.DType, op.Tensor)
	}
	if op.Compute != DTypeF32 && op.Compute != DTypeF64 {
		return fmt.Errorf("unsupported compute %q", op.Compute)
	}
	if math.IsNaN(op.K) || math.IsInf(op.K, 0) {
		return fmt.Errorf("non-finite k %v", op.K)
	}
	switch op.Op {
	case OpScale:
		if op.Axis != nil || op.Index != nil || op.Stat != "" {
			return errors.New("scale takes no axis, index or stat")
		}
	case OpChannelScale, OpChannelShift:
		if op.Axis == nil || op.Index == nil {
			return fmt.Errorf("%s requires axis and index", op.Op)
		}
		if op.Op == OpChannelShift && op.Stat != StatLowerMedianChannelAbsMax {
			return fmt.Errorf("unknown stat %q", op.Stat)
		}
		if op.Op == OpChannelScale && op.Stat != "" {
			return errors.New("channel_scale takes no stat")
		}
	default:
		return fmt.Errorf("unknown op %q", op.Op)
	}
	return nil
}
