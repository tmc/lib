package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/examples/internal/servesettings"
)

// testSettingsValues returns the bootstrap settings that the native tests'
// environment selects, read through lookup. Each registered setting's
// TestEnv names are consulted in order, and the first that is set and
// not empty wins; a value that does not parse as the setting's type is an
// error. Then the settings that depend on others are made consistent:
// the burst prefill budget covers the prefill rows, the allocation covers
// the burst, and an IKET output turns on IKET with substages.
func testSettingsValues(lookup func(string) (string, bool)) (map[string]any, error) {
	values := make(map[string]any)
	for _, spec := range servesettings.Specs() {
		for _, name := range spec.TestEnv {
			raw, ok := lookup(name)
			if !ok || raw == "" {
				continue
			}
			v, err := parseTestSetting(spec.Type, raw)
			if err != nil {
				return nil, fmt.Errorf("test setting %s=%q for %s: %w", name, raw, spec.Key, err)
			}
			values[spec.Key] = v
			break
		}
	}
	if rows, ok := values["serve.prefill_rows"].(int); ok {
		if burst, ok := values["serve.burst_prefill_tokens"].(int); !ok || burst < rows {
			values["serve.burst_prefill_tokens"] = rows
		}
	}
	if burst, ok := values["serve.burst_prefill_tokens"].(int); ok && burst > 512 {
		values["serve.max_alloc_rows"] = min(4096, max(512, (burst+31)&^31))
	}
	if values["trace.iket_otlp_out"] != nil || values["trace.iket_perfetto_out"] != nil {
		values["trace.iket_enabled"] = true
		values["trace.iket_substages"] = true
	}
	return values, nil
}

// parseTestSetting parses raw as a setting of type typ. Booleans are 1,
// 0, true or false in any case.
func parseTestSetting(typ, raw string) (any, error) {
	switch typ {
	case "bool":
		switch {
		case raw == "1" || strings.EqualFold(raw, "true"):
			return true, nil
		case raw == "0" || strings.EqualFold(raw, "false"):
			return false, nil
		}
		return nil, fmt.Errorf("want 1, 0, true or false")
	case "int":
		return strconv.Atoi(raw)
	case "string":
		return raw, nil
	}
	return nil, fmt.Errorf("type %s has no test environment form", typ)
}

// testEnvName matches the environment names the native tests may route
// through the registry.
var testEnvName = regexp.MustCompile(`^(LLAMA_SERVE_[A-Z0-9_]+|LLAMA_CUBLASLT_AUTOTUNE)$`)

// unroutedTestEnv returns, for the Go test sources in files, each string
// literal that is a serving environment name but is neither a registered
// TestEnv name, which the fixture translates, nor read directly by a test
// with os.Getenv or os.LookupEnv. Setting such a name changes nothing.
// It also returns how many such names it found in all.
func unroutedTestEnv(files map[string][]byte) ([]string, int, error) {
	routed := make(map[string]bool)
	for _, spec := range servesettings.Specs() {
		for _, name := range spec.TestEnv {
			routed[name] = true
		}
	}
	type use struct {
		name string
		pos  token.Position
	}
	var uses []use
	fset := token.NewFileSet()
	names := make([]string, 0, len(files))
	for name := range files {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		f, err := parser.ParseFile(fset, name, files[name], 0)
		if err != nil {
			return nil, 0, err
		}
		ast.Inspect(f, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.CallExpr:
				sel, ok := n.Fun.(*ast.SelectorExpr)
				if !ok || len(n.Args) != 1 {
					return true
				}
				if id, ok := sel.X.(*ast.Ident); !ok || id.Name != "os" || sel.Sel.Name != "Getenv" && sel.Sel.Name != "LookupEnv" {
					return true
				}
				if lit, ok := n.Args[0].(*ast.BasicLit); ok && lit.Kind == token.STRING {
					v, _ := strconv.Unquote(lit.Value)
					routed[v] = true
				}
			case *ast.BasicLit:
				if n.Kind != token.STRING {
					return true
				}
				if v, err := strconv.Unquote(n.Value); err == nil && testEnvName.MatchString(v) {
					uses = append(uses, use{v, fset.Position(n.Pos())})
				}
			}
			return true
		})
	}
	var bad []string
	for _, u := range uses {
		if !routed[u.name] {
			bad = append(bad, fmt.Sprintf("%s: %s is neither a TestEnv name of a registered setting nor read by a test", u.pos, u.name))
		}
	}
	return bad, len(uses), nil
}
