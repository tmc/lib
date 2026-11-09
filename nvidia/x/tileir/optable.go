package tileir

import (
	"errors"
	"fmt"
	"strings"
)

// CheckOpTable reports an error for every operation, attribute or type in m
// that NVIDIA's operation table does not define. The table is opSpecs,
// generated from the cuda-tile TableGen sources (see internal/gentileops).
//
// An operation must be spelled "cuda_tile.<mnemonic>" and name an opSpecs
// entry. Its attributes must be a dictionary whose keys are attributes of
// that operation. Every parameter and result type must parse.
//
// CheckOpTable checks names only. Passing it does not mean the module
// encodes, verifies or computes anything in particular.
func (m *Module) CheckOpTable() error {
	if m == nil {
		return errors.New("tileir: nil module")
	}
	var errs []error
	for _, fn := range m.Functions {
		if fn == nil {
			errs = append(errs, errors.New("tileir: nil function"))
			continue
		}
		for _, p := range fn.Params {
			if p == nil {
				errs = append(errs, fmt.Errorf("tileir: %s: nil parameter", fn.Name))
				continue
			}
			if p.TypeVal == nil {
				if _, err := ParseType(p.Type); err != nil {
					errs = append(errs, fmt.Errorf("tileir: %s: parameter %s type %q: %v", fn.Name, p.Name, p.Type, err))
				}
			}
		}
		for i, op := range fn.Operations {
			if err := checkOpTable(op); err != nil {
				errs = append(errs, fmt.Errorf("tileir: %s op %d: %w", fn.Name, i, err))
			}
		}
	}
	return errors.Join(errs...)
}

func checkOpTable(op *Operation) error {
	if op == nil {
		return errors.New("nil operation")
	}
	spec, ok := opSpecs[op.OpCode]
	if !ok || !strings.HasPrefix(op.OpCode, "cuda_tile.") {
		return fmt.Errorf("operation %q is not in the cuda-tile operation table", op.OpCode)
	}
	if op.Attributes != "" {
		attrs, err := astAttributes(op.Attributes)
		if err != nil {
			return fmt.Errorf("%s attributes %q: %v", op.OpCode, op.Attributes, err)
		}
		for name := range attrs {
			found := false
			for _, a := range spec.Attributes {
				found = found || a.Name == name
			}
			if !found {
				return fmt.Errorf("%s has no attribute %q in the cuda-tile operation table", op.OpCode, name)
			}
		}
	}
	if op.TypeVal == nil && op.Type != "" {
		if _, err := ParseType(op.Type); err != nil {
			return fmt.Errorf("%s type %q: %v", op.OpCode, op.Type, err)
		}
	}
	return nil
}
