package tileir

import (
	"fmt"
	"slices"
	"strings"
)

// Location represents a source code coordinate attached to an operation or function.
type Location struct {
	File   string // resolved source file path
	Line   int    // 1-based source line
	Column int    // 1-based source column
	Scope  string // subprogram or lexical block name
}

func (l Location) String() string {
	if l.File == "" && l.Line == 0 {
		return ""
	}
	if l.Column > 0 {
		return fmt.Sprintf("%s:%d:%d", l.File, l.Line, l.Column)
	}
	return fmt.Sprintf("%s:%d", l.File, l.Line)
}

// Module represents a parsed or decoded Tile IR translation unit.
type Module struct {
	Name      string
	Producer  string
	Functions []*Function
	Globals   []*Global
	Comments  []string
	Locations map[string]Location
}

// FindFunction returns the function with the given symbol name, or nil if not found.
func (m *Module) FindFunction(name string) *Function {
	if m == nil {
		return nil
	}
	name = strings.TrimPrefix(name, "@")
	for _, fn := range m.Functions {
		if fn.Name == name {
			return fn
		}
	}
	return nil
}

// AllOperations returns a slice of all operations across all functions in the module.
func (m *Module) AllOperations() []*Operation {
	if m == nil {
		return nil
	}
	var ops []*Operation
	for _, fn := range m.Functions {
		ops = append(ops, fn.AllOperations()...)
	}
	return ops
}

// Function represents a kernel entry point or device function in Tile IR.
type Function struct {
	Name       string
	Entry      bool // true for kernel entry points (cuda_tile.entry)
	Params     []*Param
	Returns    []string
	Blocks     []*Block
	Operations []*Operation
	Loc        Location
	LocRef     string // raw location symbol, e.g. "#loc1"
	StartLine  int
	EndLine    int
	OptHints   string
	Remarks    []Remark
}

// AllOperations returns the operations of f in program order, each
// followed by the operations of its regions: f.Operations holds only the
// top level, so the body of a cuda_tile.for is reached only through it.
func (f *Function) AllOperations() []*Operation {
	if f == nil {
		return nil
	}
	var ops []*Operation
	var walk func([]*Operation)
	walk = func(list []*Operation) {
		for _, op := range list {
			if op == nil {
				continue
			}
			ops = append(ops, op)
			for _, r := range op.Regions {
				if r == nil {
					continue
				}
				for _, b := range r.Blocks {
					if b != nil {
						walk(b.Operations)
					}
				}
			}
		}
	}
	walk(f.Operations)
	return ops
}

// OperationAtLine returns the operation, at any depth of nesting, located
// on the given line number, or nil.
func (f *Function) OperationAtLine(line int) *Operation {
	if f == nil {
		return nil
	}
	for _, op := range f.AllOperations() {
		if op.Line == line {
			return op
		}
	}
	return nil
}

// FilterOps returns the operations, at any depth of nesting, matching a
// predicate function.
func (f *Function) FilterOps(predicate func(*Operation) bool) []*Operation {
	if f == nil {
		return nil
	}
	var res []*Operation
	for _, op := range f.AllOperations() {
		if predicate(op) {
			res = append(res, op)
		}
	}
	return res
}

// Param represents a function parameter.
type Param struct {
	Name    string // e.g. "%arg0"
	Type    string // e.g. "tile<ptr<f32>>"
	TypeVal Type   // parsed type representation if available
}

// Block represents a basic block within a function.
type Block struct {
	Name       string
	Operations []*Operation
}

// A Global is memory of the module, cuda_tile.global (Ops.td:2550-2611):
// a rank-one tile of elements, set to Value when the module is loaded,
// that a kernel reaches through the pointer cuda_tile.get_global
// returns. It prints as
//
//	cuda_tile.global @name {alignment = 4, value = dense<"0x...">} : !cuda_tile.tile<4xf32>
//
// with the unit attribute constant and symbol_visibility = private in
// the dictionary when they are set.
type Global struct {
	Name      string // the symbol, without the @
	Type      string // the type of Value, a rank-one tile
	TypeVal   Type   // parsed Type, if resolved
	Value     string // the elements, as a constant prints them: dense<"0x...">
	Alignment int64  // of the memory in bytes, or 0 for the element's
	Constant  bool   // no kernel writes the memory (Tile IR 13.3)
	Private   bool   // the host does not reach the memory (Tile IR 13.3)
	Loc       Location
}

// Operation represents an individual SSA statement in Tile IR.
type Operation struct {
	Line       int       // 1-based line number in Tile IR text
	Results    []string  // SSA result value names, e.g. ["%cst_16_i32"]
	OpCode     string    // mnemonic or opcode, e.g. "cuda_tile.mmaf" or "constant"
	Operands   []string  // operand value names, e.g. ["%arg0", "%arg1"]
	Type       string    // result type string, e.g. "tile<16x16xf32>"
	TypeVal    Type      // parsed type value if resolved
	Attributes string    // inline attributes, e.g. "{inbounds = true}"
	Loc        Location  // resolved source location
	LocRef     string    // raw location symbol, e.g. "#loc10"
	Raw        string    // full raw text of the operation line
	Remarks    []Remark  // compiler remarks attached to this operation
	Regions    []*Region // nested regions, e.g. the body of cuda_tile.for
}

// IsTMA reports whether this operation represents an asynchronous TMA memory transfer.
func (op *Operation) IsTMA() bool {
	if op == nil {
		return false
	}
	code := strings.ToLower(op.OpCode)
	return strings.Contains(code, "load_view_tko") ||
		strings.Contains(code, "store_view_tko") ||
		strings.Contains(code, "make_tensor_view") ||
		strings.Contains(code, "make_partition_view")
}

// IsMMA reports whether this operation represents a Tensor Core matrix multiplication.
func (op *Operation) IsMMA() bool {
	if op == nil {
		return false
	}
	code := strings.ToLower(op.OpCode)
	return strings.Contains(code, "mmaf") ||
		strings.Contains(code, "mmai") ||
		strings.Contains(code, "mmaf_scaled")
}

// IsConstant reports whether this operation creates a constant value.
func (op *Operation) IsConstant() bool {
	if op == nil {
		return false
	}
	return strings.Contains(op.OpCode, "constant")
}

// String returns op as one line of Tile IR text. It returns op.Raw, trimmed,
// only when Raw parses to op's results, opcode, operands, attributes, type
// and location; otherwise it prints those fields, which are what the
// encoder reads. Text and bytecode therefore never describe different
// operations, and an operation read by the parser and left alone prints as
// it was read.
//
// An operation with regions prints on several lines, from its fields and
// never from Raw: the fields, " {", each region's blocks, and "}".
func (op *Operation) String() string {
	return op.text("")
}

func (op *Operation) text(scope string) string {
	if op == nil {
		return ""
	}
	if len(op.Regions) > 0 {
		return op.regionString(scope)
	}
	if op.Raw != "" && op.rawAgrees() {
		return strings.TrimSpace(op.Raw)
	}
	return op.statement() + locationSuffix(op.LocRef, op.Loc, scope)
}

// fields prints the fields of an operation without regions.
func (op *Operation) fields() string {
	return op.statement() + locationSuffix(op.LocRef, op.Loc, "")
}

// statement prints the part before any regions or location.
func (op *Operation) statement() string {
	var b strings.Builder
	if len(op.Results) > 0 {
		b.WriteString(strings.Join(op.Results, ", "))
		b.WriteString(" = ")
	}
	b.WriteString(op.OpCode)
	args := slices.Clone(op.Operands)
	if op.Attributes != "" {
		args = append(args, op.Attributes)
	}
	if len(args) > 0 {
		b.WriteString(" ")
		b.WriteString(strings.Join(args, ", "))
	}
	if op.Type != "" {
		b.WriteString(" : ")
		b.WriteString(op.Type)
	}
	return b.String()
}

// rawAgrees reports whether op.Raw parses to op's fields.
func (op *Operation) rawAgrees() bool {
	p := parseOperation(strings.TrimSpace(op.Raw), op.Line)
	if op.TypeVal != nil && (p.TypeVal == nil || p.TypeVal.String() != op.TypeVal.String()) {
		return false
	}
	return slices.Equal(p.Results, op.Results) && p.OpCode == op.OpCode &&
		slices.Equal(p.Operands, op.Operands) && p.Attributes == op.Attributes &&
		p.Type == op.Type && p.LocRef == op.LocRef && (op.LocRef != "" || p.Loc == op.Loc)
}
