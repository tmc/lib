package modelfacts

import (
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
)

// A Use says what a lowering does with one fact.
type Use int

const (
	// Lowered means the lowering reads the fact and accepts any valid value.
	Lowered Use = iota + 1
	// Ignored means the fact cannot change what the lowering produces, for
	// example a checkpoint tensor name in a lowering that binds weights by
	// slot. Cap.Why must say why.
	Ignored
	// Refused means the lowering accepts only the values in Cap.Allow. A
	// refused pointer fact must be nil.
	Refused
)

// A Cap is what one lowering does with one fact.
type Cap struct {
	Use   Use
	Allow []any
	Why   string
}

// Lower returns the Cap of a fact the lowering reads.
func Lower() Cap { return Cap{Use: Lowered} }

// Ignore returns the Cap of a fact that cannot change the lowering's
// result, for the reason why.
func Ignore(why string) Cap { return Cap{Use: Ignored, Why: why} }

// Only returns the Cap of a fact the lowering accepts only at one of
// values, which must have the fact's Go type. For a pointer fact, values
// is empty and only nil is accepted.
func Only(values ...any) Cap { return Cap{Use: Refused, Allow: values} }

// Caps records what one lowering does with every fact of a [Model], keyed
// by fact path: the JSON names from the Model down, joined by dots, with
// slices and embedded structs transparent. The attention window of every
// layer is "layers.attention.sliding_window"; the experts block is
// "layers.mlp.experts", and its fields "layers.mlp.experts.count" and so
// on. A pointer fact has a path of its own; its fields need entries only
// when it is Lowered.
//
// A lowering calls [Caps.Check] before it reads a Model, and its tests
// call [Caps.Coverage], which fails when a field is added to Model
// without a decision.
type Caps struct {
	// Name prefixes Check's errors, for example "arch config".
	Name   string
	Fields map[string]Cap
}

// A fact is one field of the Model type tree.
type fact struct {
	path  string
	field reflect.StructField
	ptr   bool // a pointer to a struct, with facts of its own
}

// walkType calls f for every fact path of t, in declaration order.
func walkType(t reflect.Type, prefix string, f func(fact)) {
	for i := range t.NumField() {
		sf := t.Field(i)
		if !sf.IsExported() {
			continue
		}
		path := prefix + jsonName(sf)
		ft := sf.Type
		switch {
		case ft.Kind() == reflect.Struct:
			walkType(ft, path+".", f)
		case ft.Kind() == reflect.Slice && ft.Elem().Kind() == reflect.Struct:
			walkType(ft.Elem(), path+".", f)
		case ft.Kind() == reflect.Pointer && ft.Elem().Kind() == reflect.Struct:
			f(fact{path, sf, true})
			walkType(ft.Elem(), path+".", f)
		default:
			f(fact{path, sf, false})
		}
	}
}

func jsonName(sf reflect.StructField) string {
	name, _, _ := strings.Cut(sf.Tag.Get("json"), ",")
	if name == "" {
		return sf.Name
	}
	return name
}

var modelType = reflect.TypeFor[Model]()

// Paths returns every fact path of [Model], in declaration order.
func Paths() []string {
	var paths []string
	walkType(modelType, "", func(f fact) { paths = append(paths, f.path) })
	return paths
}

// Coverage reports every problem with c: a fact path with no entry and no
// refused or ignored pointer above it, an entry naming no fact, an Ignored
// entry without a reason, or an Allow value of the wrong type.
func (c *Caps) Coverage() error {
	known := make(map[string]bool)
	var errs []error
	covered := func(path string) bool {
		for p := range c.Fields {
			if c.Fields[p].Use != Lowered && strings.HasPrefix(path, p+".") {
				return true
			}
		}
		return false
	}
	walkType(modelType, "", func(f fact) {
		known[f.path] = true
		cp, ok := c.Fields[f.path]
		switch {
		case covered(f.path):
		case !ok:
			errs = append(errs, fmt.Errorf("%s: fact %s is neither lowered, ignored nor refused", c.Name, f.path))
		case cp.Use == Ignored && cp.Why == "":
			errs = append(errs, fmt.Errorf("%s: ignored fact %s gives no reason", c.Name, f.path))
		case cp.Use == Refused && f.ptr && len(cp.Allow) > 0:
			errs = append(errs, fmt.Errorf("%s: refused pointer fact %s allows values other than nil", c.Name, f.path))
		case cp.Use == Refused:
			for _, v := range cp.Allow {
				if reflect.TypeOf(v) != f.field.Type {
					errs = append(errs, fmt.Errorf("%s: fact %s is %s, but allows %T", c.Name, f.path, f.field.Type, v))
				}
			}
		case cp.Use != Lowered && cp.Use != Ignored:
			errs = append(errs, fmt.Errorf("%s: fact %s has no use", c.Name, f.path))
		}
	})
	for _, p := range slices.Sorted(maps.Keys(c.Fields)) {
		if !known[p] {
			errs = append(errs, fmt.Errorf("%s: %s is not a fact path", c.Name, p))
		}
	}
	return errors.Join(errs...)
}

// Check reports every fact of m that c refuses or has no entry for, each
// once, at the first layer where it occurs. It does not validate m; see
// [Model.Validate].
func (c *Caps) Check(m *Model) error {
	var errs []error
	seen := make(map[string]bool)
	c.check(reflect.ValueOf(m).Elem(), "", -1, func(path string, err error) {
		if !seen[path] {
			seen[path] = true
			errs = append(errs, err)
		}
	})
	return errors.Join(errs...)
}

func (c *Caps) check(v reflect.Value, prefix string, layer int, report func(path string, err error)) {
	t := v.Type()
	for i := range t.NumField() {
		sf := t.Field(i)
		if !sf.IsExported() {
			continue
		}
		path := prefix + jsonName(sf)
		fv := v.Field(i)
		switch {
		case sf.Type.Kind() == reflect.Struct:
			c.check(fv, path+".", layer, report)
			continue
		case sf.Type.Kind() == reflect.Slice && sf.Type.Elem().Kind() == reflect.Struct:
			for j := range fv.Len() {
				c.check(fv.Index(j), path+".", j, report)
			}
			continue
		}
		cp, ok := c.Fields[path]
		if !ok {
			report(path, c.errorf(layer, "fact %s is neither lowered, ignored nor refused", path))
			continue
		}
		switch cp.Use {
		case Lowered:
			if sf.Type.Kind() == reflect.Pointer && !fv.IsNil() {
				c.check(fv.Elem(), path+".", layer, report)
			}
		case Ignored:
		case Refused:
			if sf.Type.Kind() == reflect.Pointer {
				if !fv.IsNil() {
					report(path, c.errorf(layer, "%s is not lowered", path))
				}
				continue
			}
			if !slices.ContainsFunc(cp.Allow, func(a any) bool { return reflect.DeepEqual(a, fv.Interface()) }) {
				report(path, c.errorf(layer, "%s %v is not lowered", path, fv.Interface()))
			}
		default:
			report(path, c.errorf(layer, "fact %s has no use", path))
		}
	}
}

func (c *Caps) errorf(layer int, format string, args ...any) error {
	msg := fmt.Sprintf(format, args...)
	if layer >= 0 {
		return fmt.Errorf("%s: layer %d: %s", c.Name, layer, msg)
	}
	return fmt.Errorf("%s: %s", c.Name, msg)
}

// Set assigns v to the fact at path in m, in every layer for a layer
// fact, allocating pointer facts on the way. It is for tests that show a
// lowering reads what its Caps say it lowers: change a Lowered fact, and
// the lowering's result must change or be an error.
func Set(m *Model, path string, v any) error {
	n, err := set(reflect.ValueOf(m).Elem(), strings.Split(path, "."), reflect.ValueOf(v))
	if err != nil {
		return fmt.Errorf("modelfacts: set %s: %w", path, err)
	}
	if n == 0 {
		return fmt.Errorf("modelfacts: set %s: no layers", path)
	}
	return nil
}

func set(v reflect.Value, path []string, x reflect.Value) (int, error) {
	if v.Kind() == reflect.Slice {
		n := 0
		for i := range v.Len() {
			k, err := set(v.Index(i), path, x)
			if err != nil {
				return 0, err
			}
			n += k
		}
		return n, nil
	}
	if v.Kind() == reflect.Pointer {
		if v.IsNil() {
			v.Set(reflect.New(v.Type().Elem()))
		}
		v = v.Elem()
	}
	t := v.Type()
	for i := range t.NumField() {
		sf := t.Field(i)
		if !sf.IsExported() || jsonName(sf) != path[0] {
			continue
		}
		fv := v.Field(i)
		if len(path) > 1 {
			return set(fv, path[1:], x)
		}
		if !x.IsValid() {
			fv.SetZero()
			return 1, nil
		}
		if x.Type() != fv.Type() {
			return 0, fmt.Errorf("value is %s, fact is %s", x.Type(), fv.Type())
		}
		fv.Set(x)
		return 1, nil
	}
	return 0, errors.New("no such fact")
}

// Hold checks that lower treats the fact at path as c says. Lower
// returns the lowering's result as text, or an error when it refuses
// the record. Edit changes the fact in a fresh base record; for a nil
// edit, [Set] assigns v to the fact instead. Then:
//
//   - a Lowered fact must change the result and not be refused;
//   - an Ignored fact must leave the result as it was;
//   - a Refused fact must be refused with an error naming path, while
//     each value its Cap allows must lower, each to a different result.
//
// A lowering's tests call Hold for every entry of its Caps, so that a
// fact the lowering reads but calls ignored, or drops but calls lowered,
// fails a test.
func (c *Caps) Hold(path string, base func() *Model, edit func(*Model) error, v any, lower func(*Model) (string, error)) error {
	cp, ok := c.Fields[path]
	if !ok {
		return fmt.Errorf("%s: no entry for %s", c.Name, path)
	}
	want, err := lower(base())
	if err != nil {
		return fmt.Errorf("%s: base record refused: %w", c.Name, err)
	}
	m := base()
	if edit == nil {
		edit = func(m *Model) error { return Set(m, path, v) }
	}
	if err := edit(m); err != nil {
		return err
	}
	if err := m.Validate(); err != nil {
		return fmt.Errorf("%s: edited record: %w", c.Name, err)
	}
	got, err := lower(m)
	switch cp.Use {
	case Lowered:
		if err != nil {
			return fmt.Errorf("%s: %s is lowered, but the edited record is refused: %w", c.Name, path, err)
		}
		if got == want {
			return fmt.Errorf("%s: %s is lowered, but changing it does not change the result", c.Name, path)
		}
	case Ignored:
		if err != nil {
			return fmt.Errorf("%s: %s is ignored, but the edited record is refused: %w", c.Name, path, err)
		}
		if got != want {
			return fmt.Errorf("%s: %s is ignored (%s), but changing it changes the result", c.Name, path, cp.Why)
		}
	case Refused:
		if err == nil || !strings.Contains(err.Error(), path) {
			return fmt.Errorf("%s: %s is refused, but lowering the edited record gives error %v, want one naming it", c.Name, path, err)
		}
		seen := make(map[string]any)
		for _, a := range cp.Allow {
			m := base()
			if err := Set(m, path, a); err != nil {
				return err
			}
			got, err := lower(m)
			if err != nil {
				return fmt.Errorf("%s: %s allows %v, but the record is refused: %w", c.Name, path, a, err)
			}
			if prev, ok := seen[got]; ok {
				return fmt.Errorf("%s: %s allows %v and %v, but they lower alike", c.Name, path, prev, a)
			}
			seen[got] = a
		}
	default:
		return fmt.Errorf("%s: fact %s has no use", c.Name, path)
	}
	return nil
}
