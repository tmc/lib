package tileir

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

var (
	locRefRe    = regexp.MustCompile(`^loc\(#([a-zA-Z0-9_]+)\)$`)
	inlineLocRe = regexp.MustCompile(`^loc\(("(?:[^"\\]|\\.)*")(?::([0-9]+)(?::([0-9]+))?)?\)$`)
	diLocRe     = regexp.MustCompile(`^#cuda_tile\.di_loc<\s*(#[a-zA-Z0-9_]+|loc\(.*\))\s+in\s+#([a-zA-Z0-9_]+)\s*>$`)
)

// endQuote skips a quoted string, returning len(s) for an unclosed one.
func endQuote(s string, start int) int {
	for i := start + 1; i < len(s); i++ {
		switch s[i] {
		case '"':
			return i
		case '\\':
			i++
		}
	}
	return len(s)
}

func withoutComment(s string) string {
	for i := 0; i < len(s); i++ {
		if s[i] == '"' {
			i = endQuote(s, i)
		} else if strings.HasPrefix(s[i:], "//") {
			s = s[:i]
			break
		}
	}
	return strings.TrimSpace(s)
}

// splitLocation separates the outer loc(...) suffix from a statement.
// A di_loc may itself contain a loc(...), and filenames can contain
// parentheses. Ignore lookalikes inside quoted strings and comments.
func splitLocation(s string) (stmt, suffix string) {
	if !strings.Contains(s, "loc(") {
		return s, ""
	}
	start, depth := -1, 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '"':
			i = endQuote(s, i)
		case '/':
			if strings.HasPrefix(s[i:], "//") {
				return s, ""
			}
		case 'l':
			if start < 0 && (i == 0 || s[i-1] == ' ' || s[i-1] == '\t') && strings.HasPrefix(s[i:], "loc(") {
				start = i
			}
		case '(':
			if start >= 0 {
				depth++
			}
		case ')':
			if start >= 0 {
				depth--
				if depth == 0 {
					tail := strings.TrimSpace(s[i+1:])
					if tail == "" || strings.HasPrefix(tail, "//") {
						return strings.TrimSpace(s[:start]), s[start : i+1]
					}
					start = -1
				}
			}
		}
	}
	return s, ""
}

// parseLocation leaves a symbolic reference or an inline debug attribute
// for resolveLocations, which sees definitions following the module too.
func parseLocation(text string) (string, Location) {
	if text == "" || text == "loc(unknown)" {
		return "", Location{}
	}
	if m := locRefRe.FindStringSubmatch(text); m != nil {
		return m[1], Location{}
	}
	if m := inlineLocRe.FindStringSubmatch(text); m != nil {
		file, err := strconv.Unquote(m[1])
		line, errLine := strconv.Atoi(m[2])
		col, errCol := strconv.Atoi(m[3])
		if err == nil && (m[2] == "" || errLine == nil) && (m[3] == "" || errCol == nil) {
			return "", Location{File: file, Line: line, Column: col}
		}
	}
	return text, Location{}
}

// resolveLocations keeps named locations in the AST. A scoped source
// coordinate is the file location in di_loc, not the declaration line
// in di_subprogram or the line of the operation in the IR listing.
func resolveLocations(mod *Module, defs map[string]string) error {
	type subprogram struct{ name, linkage string }
	programs := make(map[string]subprogram)
	for sym, text := range defs {
		fields, ok := strings.CutPrefix(text, "#cuda_tile.di_subprogram<")
		if !ok {
			continue
		}
		var p subprogram
		for _, field := range SplitOperands(strings.TrimSuffix(fields, ">")) {
			key, raw, _ := strings.Cut(field, "=")
			key = strings.TrimSpace(key)
			if key == "flags" {
				// Location cannot represent a declaration.
				p.name = ""
				break
			}
			if key != "name" && key != "linkageName" {
				continue
			}
			value, err := strconv.Unquote(strings.TrimSpace(raw))
			if err != nil {
				return fmt.Errorf("tileir: subprogram #%s: %w", sym, err)
			}
			if key == "name" {
				p.name = value
			} else {
				p.linkage = value
			}
		}
		if p.name != "" {
			programs[sym] = p
		}
	}

	// The file coordinate may itself be given by an alias. Only a
	// di_subprogram can be represented by Location.Scope.
	scoped := func(attr string) (Location, string, bool) {
		m := diLocRe.FindStringSubmatch(attr)
		if m == nil {
			return Location{}, "", false
		}
		p, ok := programs[m[2]]
		if !ok {
			return Location{}, "", false
		}
		base := m[1]
		if strings.HasPrefix(base, "#") {
			base = defs[base[1:]]
		}
		ref, loc := parseLocation(base)
		if ref != "" || loc.File == "" {
			return Location{}, "", false
		}
		loc.Scope = p.name
		return loc, m[2], true
	}
	scopes := make(map[string]string)
	for sym, text := range defs {
		if loc, scope, ok := scoped(text); ok {
			mod.Locations[sym] = loc
			scopes[sym] = scope
		} else if ref, loc := parseLocation(text); ref == "" && text != "" {
			mod.Locations[sym] = loc
		}
	}

	resolve := func(ref *string, loc *Location) string {
		if *ref == "" {
			return ""
		}
		if strings.HasPrefix(*ref, "loc(") {
			if l, scope, ok := scoped((*ref)[4 : len(*ref)-1]); ok {
				*loc, *ref = l, ""
				return scope
			}
		}
		if l, ok := mod.Locations[*ref]; ok {
			*loc = l
		}
		return scopes[*ref]
	}
	for _, fn := range mod.Functions {
		scope := resolve(&fn.LocRef, &fn.Loc)
		if link := programs[scope].linkage; link != "" && link != fn.Name {
			return fmt.Errorf("tileir: function %s has debug linkage name %s", fn.Name, link)
		}
		for _, op := range fn.AllOperations() {
			if s := resolve(&op.LocRef, &op.Loc); s != "" && s != scope {
				return fmt.Errorf("tileir: function %s: %s has a different debug scope", fn.Name, op.OpCode)
			}
		}
	}
	return nil
}
