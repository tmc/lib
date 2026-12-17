package tileir

import (
	"errors"
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// A Target is what a module is compiled for: a bytecode version and,
// optionally, a chip.
type Target struct {
	Version BytecodeVersion

	// Arch is the chip as the assembler's --gpu-name spells it, such as
	// "sm_121". An empty Arch is any chip: no chip restriction is
	// checked.
	Arch string
}

func (t Target) String() string {
	if t.Arch == "" {
		return "Tile IR " + t.Version.String()
	}
	return "Tile IR " + t.Version.String() + " on " + t.Arch
}

// ParseBytecodeVersion parses a version written as "13.4".
func ParseBytecodeVersion(s string) (BytecodeVersion, error) {
	major, minor, ok := strings.Cut(s, ".")
	a, err1 := strconv.ParseUint(major, 10, 8)
	b, err2 := strconv.ParseUint(minor, 10, 8)
	if !ok || err1 != nil || err2 != nil {
		return BytecodeVersion{}, fmt.Errorf("bad Tile IR version %q; write it as in 13.4", s)
	}
	return BytecodeVersion{Major: uint8(a), Minor: uint8(b)}, nil
}

// Chips is a set of chips, each named by the number of its architecture:
// 121 for sm_121. The zero Chips is every chip.
type Chips struct {
	Min  int   // if nonzero, only chips numbered Min or more
	Only []int // if not empty, only these chips
}

// Has reports whether sm is in the set.
func (c Chips) Has(sm int) bool {
	if len(c.Only) > 0 && !slices.Contains(c.Only, sm) {
		return false
	}
	return sm >= c.Min
}

func (c Chips) String() string {
	switch {
	case len(c.Only) > 0:
		names := make([]string, len(c.Only))
		for i, sm := range c.Only {
			names[i] = fmt.Sprintf("sm_%d", sm)
		}
		return strings.Join(names, ", ")
	case c.Min > 0:
		return fmt.Sprintf("sm_%d or later", c.Min)
	}
	return "any"
}

// The kinds of [Feature].
const (
	FeatureChip      = "chip"
	FeatureOp        = "operation"
	FeatureAttribute = "attribute"
	FeatureValue     = "value"
	FeatureType      = "type"
)

// A Feature is one thing a module may use that some target lacks.
type Feature struct {
	Kind string // one of the Feature constants
	Name string // "cuda_tile.fpowi", "cuda_tile.ftoi saturating", "f4E2M1FN", "sm_107"

	// Since is the first bytecode version with the feature. For a chip
	// it is the first version that may name the chip.
	Since BytecodeVersion

	// Chips is the chips with the feature, and ChipSource is where that
	// restriction is recorded. Unverified says the restriction is copied
	// from another front end and nothing here confirms it.
	Chips      Chips
	ChipSource string
	Unverified bool
}

// chips is the chips Tile IR names and the first bytecode version that
// may name each (cuda-tile AttrDefs.td:681-692). The --gpu-name lists
// of tileiras 13.1 to 13.5 agree with it.
var chips = map[int]BytecodeVersion{
	80:  {Major: 13, Minor: 2},
	86:  {Major: 13, Minor: 2},
	87:  {Major: 13, Minor: 2},
	88:  {Major: 13, Minor: 2},
	89:  {Major: 13, Minor: 2},
	90:  {Major: 13, Minor: 3},
	100: {Major: 13, Minor: 1},
	103: {Major: 13, Minor: 1},
	107: {Major: 13, Minor: 4},
	110: {Major: 13, Minor: 1},
	120: {Major: 13, Minor: 1},
	121: {Major: 13, Minor: 1},
}

const cutileRS = "cutile-rs cutile-ir/src/requirements.rs"

// A restriction is the chips with a feature and where that is recorded.
type restriction struct {
	chips      Chips
	source     string
	unverified bool
}

// opChips holds the operations only some chips have.
var opChips = map[string]restriction{
	"cuda_tile.mmaf_scaled":                   {Chips{Min: 100}, "cuda-tile Ops.td:1678", false},
	"cuda_tile.multimem_load_reduce_view_tko": {Chips{Only: []int{100, 103, 107}}, "cuda-tile Ops.td:5892", false},
	"cuda_tile.multimem_reduce_view_tko":      {Chips{Only: []int{100, 103, 107}}, "cuda-tile Ops.td:6040", false},
	"cuda_tile.multimem_store_view_tko":       {Chips{Only: []int{100, 103, 107}}, "cuda-tile Ops.td:6172", false},
}

// typeFeatures holds the element types newer than the dialect or that
// only some chips have (cuda-tile Types.td:42, 68-70).
var typeFeatures = map[string]Feature{
	"i4":        {Since: BytecodeVersion{Major: 13, Minor: 3}},
	"f8E4M3FN":  {Since: BytecodeVersion{Major: 13, Minor: 1}, Chips: Chips{Min: 90}},
	"f8E5M2":    {Since: BytecodeVersion{Major: 13, Minor: 1}, Chips: Chips{Min: 90}},
	"f8E8M0FNU": {Since: BytecodeVersion{Major: 13, Minor: 2}, Chips: Chips{Min: 100}},
	"f4E2M1FN":  {Since: BytecodeVersion{Major: 13, Minor: 3}, Chips: Chips{Min: 100}},
	"f8E5M3FNU": {Since: BytecodeVersion{Major: 13, Minor: 4}, Chips: Chips{Min: 107}},
}

func opFeature(op string) Feature {
	r := opChips[op]
	return Feature{Kind: FeatureOp, Name: op, Since: opSpecs[op].Since, Chips: r.chips, ChipSource: r.source, Unverified: r.unverified}
}

func attrFeature(op string, a attrSpec) Feature {
	return Feature{Kind: FeatureAttribute, Name: op + " " + a.Name, Since: a.Since}
}

func valueFeature(attr, value string) Feature {
	return Feature{Kind: FeatureValue, Name: attr + " = " + value, Since: astEnumSince[attr][value]}
}

func typeFeature(name string) Feature {
	f := typeFeatures[name]
	f.Kind, f.Name = FeatureType, name
	if f.Chips.Min > 0 {
		f.ChipSource, f.Unverified = cutileRS, true
	}
	return f
}

// ptrAttrFeature returns the feature of the pointer classification attr.
func ptrAttrFeature(attr string) Feature {
	return Feature{Kind: FeatureType, Name: "ptr_attr<" + attr + ">", Since: ptrAttrSince(attr)}
}

// f4OddViewFeature is the feature of a 4-bit floating-point tensor view whose
// unit-stride packing dimension has an odd extent: accepted by tileiras 13.5
// (V13.5.37) and refused by tileiras 13.3 (V13.3.36) and 13.4 (V13.4.59).
var f4OddViewFeature = Feature{
	Kind:  FeatureType,
	Name:  "tensor_view odd f4E2M1FN packing extent",
	Since: f4OddViewSinceVersion,
}

func chipFeature(sm int) Feature {
	return Feature{Kind: FeatureChip, Name: fmt.Sprintf("sm_%d", sm), Since: chips[sm]}
}

// Features returns the features [Module.CheckTarget] knows: every chip,
// every operation, every attribute and attribute value newer than its
// operation, and every element type that is newer than the dialect or
// restricted to some chips. Versions are those of the cuda-tile TableGen
// sources. The list is sorted by kind, then name.
//
// Note: f8E8M0FNU is present since bytecode 13.2, but tileiras V13.2.86 refuses
// ftof to f8E8M0FNU with rounding_mode zero or positive_inf; use tileiras 13.3
// or later. Also, tileiras 13.4 (Cuda compilation tools, release 13.4,
// V13.4.59) fails (exit status 5) on direct cuda_tile.ftoi from f8E4M3FN,
// f8E5M2 or f8E8M0FNU and traps (SIGTRAP) on cuda_tile.load_view_tko of a
// gather_scatter_view of f8E8M0FNU; tileiras 13.5 (V13.5.37) accepts both.
func Features() []Feature {
	var fs []Feature
	for sm := range chips {
		fs = append(fs, chipFeature(sm))
	}
	for name, spec := range opSpecs {
		fs = append(fs, opFeature(name))
		for _, a := range spec.Attributes {
			if a.Since != spec.Since {
				fs = append(fs, attrFeature(name, a))
			}
		}
	}
	for attr, values := range astEnumSince {
		for v := range values {
			fs = append(fs, valueFeature(attr, v))
		}
	}
	for name := range typeFeatures {
		fs = append(fs, typeFeature(name))
	}
	for _, attr := range PtrAttrs {
		fs = append(fs, ptrAttrFeature(attr))
	}
	fs = append(fs, f4OddViewFeature)
	sort.Slice(fs, func(i, j int) bool {
		if fs[i].Kind != fs[j].Kind {
			return fs[i].Kind < fs[j].Kind
		}
		return fs[i].Name < fs[j].Name
	})
	return fs
}

// ErrTarget matches, under [errors.Is], every error [Target.Validate] and
// [Module.CheckTarget] report.
var ErrTarget = errors.New("tileir: target lacks a feature")

// A FeatureError reports a feature a target lacks.
type FeatureError struct {
	Target  Target
	Feature Feature

	// Func and Op are the function and operation that use the feature.
	// Op is nil for the type of a parameter and for the target itself.
	Func string
	Op   *Operation
}

func (e *FeatureError) Error() string {
	var b strings.Builder
	if e.Func != "" {
		b.WriteString(e.Func + ": ")
	}
	b.WriteString(e.Need())
	return b.String()
}

// Need returns the error without the function: what the feature needs
// and what the target is.
func (e *FeatureError) Need() string {
	f := e.Feature
	if !versionAtLeast(e.Target.Version, f.Since) {
		return fmt.Sprintf("%s %s needs Tile IR %s; the target is Tile IR %s", f.Kind, f.Name, f.Since, e.Target.Version)
	}
	s := fmt.Sprintf("%s %s needs %s; the target is %s", f.Kind, f.Name, f.Chips, e.Target.Arch)
	if f.Unverified {
		s += " (restriction from " + f.ChipSource + ", unverified)"
	}
	return s
}

func (e *FeatureError) Is(target error) bool { return target == ErrTarget }

// sm returns the number of the chip t names, or 0 if it names none.
func (t Target) sm() (int, error) {
	if t.Arch == "" {
		return 0, nil
	}
	digits, ok := strings.CutPrefix(t.Arch, "sm_")
	n, err := strconv.Atoi(digits)
	if _, known := chips[n]; !ok || err != nil || !known {
		names := make([]string, 0, len(chips))
		for _, f := range Features() {
			if f.Kind == FeatureChip {
				names = append(names, f.Name)
			}
		}
		return 0, fmt.Errorf("%w: unknown chip %q; Tile IR names %s", ErrTarget, t.Arch, strings.Join(names, ", "))
	}
	return n, nil
}

// Validate reports whether t is a target [Module.EncodeBytecodeVersion]
// can write for: its version is one of [ASTBytecodeVersions], and its
// chip, if any, is one Tile IR names at that version.
func (t Target) Validate() error {
	if !astVersion(t.Version) {
		var names []string
		for _, v := range astVersions {
			names = append(names, v.String())
		}
		return fmt.Errorf("%w: unsupported Tile IR version %s; the versions are %s", ErrTarget, t.Version, strings.Join(names, ", "))
	}
	sm, err := t.sm()
	if err != nil {
		return err
	}
	if sm != 0 && !versionAtLeast(t.Version, chips[sm]) {
		return &FeatureError{Target: t, Feature: chipFeature(sm)}
	}
	return nil
}

// CheckTarget reports a [FeatureError] for every use in m of a feature
// that t lacks: an operation, attribute, attribute value or element type
// newer than t.Version, or one that t.Arch does not have. A required
// attribute newer than t.Version may have its default value, which the
// encoder leaves out. If t itself is not valid, CheckTarget returns the
// error of [Target.Validate].
//
// CheckTarget agrees with [Module.CheckOpTableVersion] about versions,
// and reports what that cannot: which feature, and where. It does not
// check anything else about m.
func (m *Module) CheckTarget(t Target) error {
	if err := t.Validate(); err != nil {
		return err
	}
	sm, _ := t.sm()
	c := &targetCheck{t: t, sm: sm, globals: m.Globals}
	for _, fn := range m.Functions {
		if fn == nil {
			continue
		}
		c.fn = fn.Name
		for _, p := range fn.Params {
			if p != nil {
				c.typ(nil, p.TypeVal, p.Type)
			}
		}
		c.ops(fn.Operations)
	}
	return errors.Join(c.errs...)
}

type targetCheck struct {
	t       Target
	sm      int
	fn      string
	globals []*Global
	errs    []error
}

// global checks the attributes of the global that op, a get_global,
// names, which a global has outside every function: the error is at
// the operation that uses it.
func (c *targetCheck) global(op *Operation) {
	attrs, err := astAttributes(op.Attributes)
	if err != nil {
		return
	}
	name, ok := symbolName(attrs["name"])
	if !ok {
		return
	}
	for _, g := range c.globals {
		if g == nil {
			continue
		}
		def, ok := symbolName("@" + g.Name)
		if !ok || def != name {
			continue
		}
		for _, a := range opSpecs["cuda_tile.global"].Attributes {
			if a.Name == "constant" && g.Constant || a.Name == "symbol_visibility" && g.Private {
				c.need(op, attrFeature("cuda_tile.global", a))
			}
		}
	}
}

func (c *targetCheck) need(op *Operation, f Feature) {
	if versionAtLeast(c.t.Version, f.Since) && (c.sm == 0 || f.Chips.Has(c.sm)) {
		return
	}
	for _, e := range c.errs {
		if e := e.(*FeatureError); e.Op == op && e.Func == c.fn && e.Feature.Name == f.Name {
			return
		}
	}
	c.errs = append(c.errs, &FeatureError{Target: c.t, Feature: f, Func: c.fn, Op: op})
}

func (c *targetCheck) ops(ops []*Operation) {
	for _, op := range ops {
		if op == nil {
			continue
		}
		c.typ(op, op.TypeVal, op.Type)
		for _, r := range op.Regions {
			if r == nil {
				continue
			}
			for _, blk := range r.Blocks {
				if blk == nil {
					continue
				}
				for _, a := range blk.Args {
					if a != nil {
						c.typ(op, a.TypeVal, a.Type)
					}
				}
				c.ops(blk.Operations)
			}
		}
		spec, ok := opSpecs[op.OpCode]
		if !ok {
			continue
		}
		c.need(op, opFeature(op.OpCode))
		if op.OpCode == "cuda_tile.get_global" {
			c.global(op)
		}
		attrs, err := astAttributes(op.Attributes)
		if err != nil {
			continue
		}
		for _, a := range spec.Attributes {
			value, ok := attrs[a.Name]
			if !ok {
				continue
			}
			if !omittable(op.OpCode, a, value) {
				c.need(op, attrFeature(op.OpCode, a))
			}
			if _, ok := astEnumSince[a.Name][value]; ok {
				c.need(op, valueFeature(a.Name, value))
			}
		}
	}
}

// ptrAttr checks the pointer classification attr, if there is one.
func (c *targetCheck) ptrAttr(op *Operation, attr string) {
	if attr != "" {
		c.need(op, ptrAttrFeature(attr))
	}
}

// typ checks the element types of t, or of the type text spells if t is
// nil.
func (c *targetCheck) typ(op *Operation, t Type, text string) {
	if t == nil {
		if text == "" {
			return
		}
		var err error
		if t, err = ParseType(text); err != nil {
			return
		}
	}
	switch t := t.(type) {
	case PrimitiveType:
		if _, ok := typeFeatures[t.String()]; ok {
			c.need(op, typeFeature(t.String()))
		}
	case *PointerType:
		c.ptrAttr(op, t.Attr)
		c.typ(op, t.Pointee, "")
	case *TileType:
		c.typ(op, t.ElementType, "")
	case *TensorViewType:
		c.ptrAttr(op, t.Attr)
		if hasOddF4PackingExtent(t) {
			c.need(op, f4OddViewFeature)
		}
		c.typ(op, t.ElementType, "")
	case *PartitionViewType:
		if t.View != nil {
			c.typ(op, t.View, "")
		}
	case *StridedViewType:
		if t.View != nil {
			c.typ(op, t.View, "")
		}
	case *GatherScatterViewType:
		if t.View != nil {
			c.typ(op, t.View, "")
		}
	case *FunctionType:
		for _, u := range slices.Concat(t.Inputs, t.Results) {
			c.typ(op, u, "")
		}
	}
}
