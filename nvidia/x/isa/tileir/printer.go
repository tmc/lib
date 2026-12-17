package tileir

import (
	"bytes"
	"fmt"
	"io"
	"path"
	"sort"
	"strings"
)

// String formats the entire Module into canonical textual Tile IR MLIR.
func (m *Module) String() string {
	var buf bytes.Buffer
	_, _ = m.WriteTo(&buf)
	return buf.String()
}

// WriteTo formats and writes the Module into w.
func (m *Module) WriteTo(w io.Writer) (int64, error) {
	var total int64

	writeStr := func(s string) error {
		n, err := io.WriteString(w, s)
		total += int64(n)
		return err
	}

	for _, c := range m.Comments {
		if err := writeStr(fmt.Sprintf("// %s\n", c)); err != nil {
			return total, err
		}
	}

	// A di_loc names the subprogram of its function. Rebuild that scope
	// from the function's own source coordinate, keeping the display and
	// linkage names distinct. No operation supplies a missing function line.
	scopes := make(map[*Function]string)
	aliasScopes := make(map[string]string)
	for i, fn := range m.Functions {
		loc := fn.Loc
		if loc.Scope == "" || loc.File == "" || loc.Line <= 0 {
			continue
		}
		prefix := fmt.Sprintf("tileir%d_", i)
		for {
			_, file := m.Locations[prefix+"file"]
			_, unit := m.Locations[prefix+"unit"]
			_, sub := m.Locations[prefix+"sub"]
			if !file && !unit && !sub {
				break
			}
			prefix += "_"
		}
		dir, base := path.Split(loc.File)
		file, unit, sub := "#"+prefix+"file", "#"+prefix+"unit", "#"+prefix+"sub"
		if err := writeStr(fmt.Sprintf("%s = #cuda_tile.di_file<%q in %q>\n", file, base, dir)); err != nil {
			return total, err
		}
		if err := writeStr(fmt.Sprintf("%s = #cuda_tile.di_compile_unit<file = %s>\n", unit, file)); err != nil {
			return total, err
		}
		if err := writeStr(fmt.Sprintf("%s = #cuda_tile.di_subprogram<file = %s, line = %d, name = %q, linkageName = %q, compileUnit = %s, scopeLine = %d>\n", sub, file, loc.Line, loc.Scope, fn.Name, unit, loc.Line)); err != nil {
			return total, err
		}
		scopes[fn] = sub
		if fn.LocRef != "" {
			aliasScopes[strings.TrimPrefix(fn.LocRef, "#")] = sub
		}
		for _, op := range fn.AllOperations() {
			if op.LocRef != "" {
				aliasScopes[strings.TrimPrefix(op.LocRef, "#")] = sub
			}
		}
	}

	modName := m.Name
	if modName == "" {
		modName = "kernels"
	}
	if err := writeStr(fmt.Sprintf("cuda_tile.module @%s {\n", modName)); err != nil {
		return total, err
	}

	for _, g := range m.Globals {
		if err := writeStr("  " + g.String() + "\n"); err != nil {
			return total, err
		}
	}

	for _, fn := range m.Functions {
		kind := "func"
		if fn.Entry {
			kind = "entry"
		}

		var params []string
		for _, p := range fn.Params {
			if p.Type != "" {
				params = append(params, fmt.Sprintf("%s: %s", p.Name, p.Type))
			} else {
				params = append(params, p.Name)
			}
		}

		sig := fmt.Sprintf("  cuda_tile.%s @%s(%s)", kind, fn.Name, strings.Join(params, ", "))
		if len(fn.Returns) > 0 {
			sig += fmt.Sprintf(" -> (%s)", strings.Join(fn.Returns, ", "))
		}
		if fn.OptHints != "" {
			sig += " optimization_hints = " + fn.OptHints
		}
		sig += " {\n"
		if err := writeStr(sig); err != nil {
			return total, err
		}

		scope := scopes[fn]
		for _, op := range fn.Operations {
			line := "    " + strings.ReplaceAll(op.text(scope), "\n", "\n    ") + "\n"
			if err := writeStr(line); err != nil {
				return total, err
			}
		}

		if err := writeStr("  }" + locationSuffix(fn.LocRef, fn.Loc, scope) + "\n"); err != nil {
			return total, err
		}
	}

	if err := writeStr("}\n"); err != nil {
		return total, err
	}

	if len(m.Locations) > 0 {
		if err := writeStr("\n"); err != nil {
			return total, err
		}
		syms := make([]string, 0, len(m.Locations))
		for sym := range m.Locations {
			syms = append(syms, sym)
		}
		sort.Strings(syms)
		for _, sym := range syms {
			if err := writeStr("#" + sym + " = " + locationAttr(m.Locations[sym], aliasScopes[sym]) + "\n"); err != nil {
				return total, err
			}
		}
	}

	return total, nil
}

func locationSuffix(ref string, loc Location, scope string) string {
	if ref != "" {
		if strings.HasPrefix(ref, "loc(") {
			return " " + ref
		}
		return " loc(#" + strings.TrimPrefix(ref, "#") + ")"
	}
	if loc == (Location{}) {
		return ""
	}
	attr := locationAttr(loc, scope)
	if strings.HasPrefix(attr, "#") {
		return " loc(" + attr + ")"
	}
	return " " + attr
}

func locationAttr(loc Location, scope string) string {
	if loc.File == "" {
		return "loc(unknown)"
	}
	s := fmt.Sprintf("%q", loc.File)
	if loc.Line > 0 {
		s += fmt.Sprintf(":%d", loc.Line)
		if loc.Column > 0 {
			s += fmt.Sprintf(":%d", loc.Column)
		}
	}
	s = "loc(" + s + ")"
	if loc.Scope != "" && scope != "" {
		s = "#cuda_tile.di_loc<" + s + " in " + scope + ">"
	}
	return s
}
