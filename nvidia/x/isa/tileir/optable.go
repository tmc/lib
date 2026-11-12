package tileir

import (
	"errors"
	"fmt"
	"strings"
)

// ErrOpTable matches, under [errors.Is], every error [Module.CheckOpTable]
// reports.
var ErrOpTable = errors.New("tileir: operation does not match the cuda-tile operation table")

// CheckOpTable is [Module.CheckOpTableVersion] at [DefaultBytecodeVersion].
func (m *Module) CheckOpTable() error {
	return m.CheckOpTableVersion(DefaultBytecodeVersion)
}

// CheckOpTableVersion reports an error for every operation, attribute or
// type in m that NVIDIA's operation table does not define for bytecode
// version v. The table is opSpecs, generated from the cuda-tile TableGen
// sources (see nvidia/internal/cmd/gentileops).
//
// An operation must be spelled "cuda_tile.<mnemonic>", name an opSpecs
// entry, and exist at v. Its attributes must be a dictionary whose keys
// are attributes of that operation that exist at v, and it must set every
// attribute the table requires at v. A required attribute newer than v
// may be set to its default, which a reader of version v supplies. Its
// result count must be the
// table's, and its operand count must lie between the operation's plain
// operands and its plain plus optional operands (with no upper bound for a
// variadic operand). Every parameter and result type must parse.
//
// An operation's regions, if it has any, must number the table's count,
// and each must hold one nonempty block that ends in a terminator and has
// no other; the operations inside are checked like any other. For
// cuda_tile.for, the results, the iteration block arguments after the
// induction variable and the cuda_tile.continue operands must each number
// the init values. For cuda_tile.reduce, the results and the
// cuda_tile.yield operands must each number the operands, and the block
// arguments twice that. An operation written without its regions is
// checked as before; the encoder refuses it.
//
// CheckOpTableVersion checks the table only. It does not check attribute
// values, operand types or SSA dominance, and passing it does not mean the
// module encodes or computes anything in particular. Every error matches
// [ErrOpTable].
func (m *Module) CheckOpTableVersion(v BytecodeVersion) error {
	if m == nil {
		return fmt.Errorf("%w: nil module", ErrOpTable)
	}
	var errs []error
	for _, fn := range m.Functions {
		if fn == nil {
			errs = append(errs, fmt.Errorf("%w: nil function", ErrOpTable))
			continue
		}
		for _, p := range fn.Params {
			if p == nil {
				errs = append(errs, fmt.Errorf("%w: %s: nil parameter", ErrOpTable, fn.Name))
				continue
			}
			if p.TypeVal == nil {
				if _, err := ParseType(p.Type); err != nil {
					errs = append(errs, fmt.Errorf("%w: %s: parameter %s type %q: %v", ErrOpTable, fn.Name, p.Name, p.Type, err))
				}
			}
		}
		for i, op := range fn.Operations {
			if err := checkOpTable(op, v); err != nil {
				errs = append(errs, fmt.Errorf("%w: %s op %d: %v", ErrOpTable, fn.Name, i, err))
			}
		}
	}
	return errors.Join(errs...)
}

func checkOpTable(op *Operation, v BytecodeVersion) error {
	if op == nil {
		return errors.New("nil operation")
	}
	spec, ok := opSpecs[op.OpCode]
	if !ok || !strings.HasPrefix(op.OpCode, "cuda_tile.") {
		return fmt.Errorf("operation %q is not in the cuda-tile operation table", op.OpCode)
	}
	if !versionAtLeast(v, spec.Since) {
		return fmt.Errorf("%s requires bytecode version %s, checking %s", op.OpCode, spec.Since, v)
	}
	attrs := map[string]string{}
	if op.Attributes != "" {
		var err error
		attrs, err = astAttributes(op.Attributes)
		if err != nil {
			return fmt.Errorf("%s attributes %q: %v", op.OpCode, op.Attributes, err)
		}
	}
	for name := range attrs {
		i := attrIndex(spec, name)
		if i < 0 {
			return fmt.Errorf("%s has no attribute %q in the cuda-tile operation table", op.OpCode, name)
		}
		if a := spec.Attributes[i]; !versionAtLeast(v, a.Since) && !omittable(op.OpCode, a, attrs[name]) {
			return fmt.Errorf("%s attribute %q requires bytecode version %s, checking %s", op.OpCode, name, a.Since, v)
		}
		if since, ok := astEnumSince[name][attrs[name]]; ok && !versionAtLeast(v, since) {
			return fmt.Errorf("%s attribute %q = %s requires bytecode version %s, checking %s", op.OpCode, name, attrs[name], since, v)
		}
	}
	for _, a := range spec.Attributes {
		// The vendor's parser reads an absent dense bool array as all
		// false (Ops.td:3014), and so does the encoder for the
		// operations it writes.
		if o, encoded := lookupBodyOp(strings.TrimPrefix(op.OpCode, "cuda_tile.")); encoded && o.groups != nil && astBoolArrays[a.Name] {
			continue
		}
		if _, ok := attrs[a.Name]; !ok && !a.Optional && versionAtLeast(v, a.Since) {
			return fmt.Errorf("%s is missing required attribute %q", op.OpCode, a.Name)
		}
	}
	if op.TypeVal == nil && op.Type != "" {
		if _, err := ParseType(op.Type); err != nil {
			return fmt.Errorf("%s type %q: %v", op.OpCode, op.Type, err)
		}
	}
	if !spec.VariadicResults && len(op.Results) != spec.NumResults {
		return fmt.Errorf("%s has %d results, want %d", op.OpCode, len(op.Results), spec.NumResults)
	}
	lo, hi, variadic := 0, 0, false
	for _, k := range spec.Operands {
		switch k {
		case operandPlain:
			lo++
			hi++
		case operandOptional:
			hi++
		case operandVariadic:
			variadic = true
		}
	}
	switch n := len(op.Operands); {
	case variadic && n < lo:
		return fmt.Errorf("%s has %d operands, want at least %d", op.OpCode, n, lo)
	case !variadic && (n < lo || n > hi):
		return fmt.Errorf("%s has %d operands, want %d to %d", op.OpCode, n, lo, hi)
	}
	return checkRegions(op, spec, v)
}

// astEnumSince holds the bytecode version of each enum value newer than
// its enum (AttrDefs.td:847). The encoder writes no operation with one.
var astEnumSince = map[string]map[string]BytecodeVersion{
	"rounding_mode": {"nearest_away": {Major: 13, Minor: 4}},
}

func attrIndex(spec opSpec, name string) int {
	for i, a := range spec.Attributes {
		if a.Name == name {
			return i
		}
	}
	return -1
}
