package main

import (
	"fmt"
	"go/ast"
	"go/build/constraint"
	"go/parser"
	"go/token"
	"io/fs"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

type settingsInput struct {
	kind, name string
	pos        token.Position
}

func settingsInputs(fset *token.FileSet, f *ast.File) ([]settingsInput, []error) {
	imports := make(map[string]string)
	var errors []error
	for _, imp := range f.Imports {
		path, err := strconv.Unquote(imp.Path.Value)
		if err != nil || path != "flag" && path != "os" && path != "github.com/tmc/lib/examples/internal/servesettings" {
			continue
		}
		name := filepath.Base(path)
		if imp.Name != nil {
			name = imp.Name.Name
		}
		if name == "." {
			errors = append(errors, fmt.Errorf("%s: dot import of %s hides settings reads", fset.Position(imp.Pos()), path))
		}
		imports[name] = path
	}
	sets := make(map[string]bool)
	for _, decl := range f.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Type.Params == nil {
			continue
		}
		for _, param := range fn.Type.Params.List {
			pointer, ok := param.Type.(*ast.StarExpr)
			if !ok {
				continue
			}
			selector, ok := pointer.X.(*ast.SelectorExpr)
			if !ok || selector.Sel.Name != "FlagSet" {
				continue
			}
			pkg, ok := selector.X.(*ast.Ident)
			if !ok || imports[pkg.Name] != "flag" {
				continue
			}
			for _, name := range param.Names {
				sets[name.Name] = true
			}
		}
	}
	// Local FlagSets carry the same inventory requirement as package flags.
	ast.Inspect(f, func(n ast.Node) bool {
		a, ok := n.(*ast.AssignStmt)
		if !ok {
			return true
		}
		for i, rhs := range a.Rhs {
			call, ok := rhs.(*ast.CallExpr)
			if !ok || i >= len(a.Lhs) {
				continue
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok || sel.Sel.Name != "NewFlagSet" {
				continue
			}
			pkg, ok := sel.X.(*ast.Ident)
			if !ok || imports[pkg.Name] != "flag" {
				continue
			}
			if id, ok := a.Lhs[i].(*ast.Ident); ok {
				sets[id.Name] = true
			}
		}
		return true
	})
	// A captured reader hides the environment name at its eventual call site.
	// Direct calls remain checkable, including parenthesized callees.
	callee := make(map[*ast.SelectorExpr]bool)
	unparen := func(e ast.Expr) ast.Expr { return ast.Unparen(e) }
	osReader := func(sel *ast.SelectorExpr) bool {
		id, ok := sel.X.(*ast.Ident)
		return ok && id.Obj == nil && imports[id.Name] == "os" && (sel.Sel.Name == "Getenv" || sel.Sel.Name == "LookupEnv")
	}
	ast.Inspect(f, func(n ast.Node) bool {
		if call, ok := n.(*ast.CallExpr); ok {
			if sel, ok := unparen(call.Fun).(*ast.SelectorExpr); ok {
				callee[sel] = true
			}
		}
		return true
	})
	ast.Inspect(f, func(n ast.Node) bool {
		if sel, ok := n.(*ast.SelectorExpr); ok && osReader(sel) && !callee[sel] {
			errors = append(errors, fmt.Errorf("%s: environment reader value cannot be checked against settings registry", fset.Position(sel.Pos())))
		}
		return true
	})
	var inputs []settingsInput
	ast.Inspect(f, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := unparen(call.Fun).(*ast.SelectorExpr)
		if !ok {
			return true
		}
		kind, arg := "", 0
		if id, ok := sel.X.(*ast.Ident); ok {
			switch {
			case osReader(sel):
				kind = "env"
			case imports[id.Name] == "os" && sel.Sel.Name == "ExpandEnv":
				if len(call.Args) == 1 {
					if lit, ok := call.Args[0].(*ast.BasicLit); ok && lit.Kind == token.STRING {
						value, _ := strconv.Unquote(lit.Value)
						if strings.Contains(value, "$HOME") || strings.Contains(value, "${HOME}") {
							inputs = append(inputs, settingsInput{"env", "HOME", fset.Position(call.Pos())})
						}
					}
				}
			case imports[id.Name] == "flag" || sets[id.Name]:
				kind, arg = settingsFlagRegistration(sel.Sel.Name)
			}
		} else if target, ok := sel.X.(*ast.SelectorExpr); ok {
			if pkg, ok := target.X.(*ast.Ident); ok && imports[pkg.Name] == "flag" && target.Sel.Name == "CommandLine" {
				kind, arg = settingsFlagRegistration(sel.Sel.Name)
			}
		}
		if kind == "" {
			return true
		}
		if len(call.Args) <= arg {
			errors = append(errors, fmt.Errorf("%s: missing %s name", fset.Position(call.Pos()), kind))
			return true
		}
		if kind == "flag" && registryFlagArgument(f, call, call.Args[arg], imports) {
			for _, spec := range servesettings.Specs() {
				if spec.Flag != "" {
					inputs = append(inputs, settingsInput{"flag", spec.Flag, fset.Position(call.Pos())})
				}
			}
			return true
		}
		lit, ok := call.Args[arg].(*ast.BasicLit)
		if !ok || lit.Kind != token.STRING {
			errors = append(errors, fmt.Errorf("%s: dynamic %s name cannot be checked against settings registry", fset.Position(call.Pos()), kind))
			return true
		}
		name, err := strconv.Unquote(lit.Value)
		if err != nil {
			errors = append(errors, err)
			return true
		}
		inputs = append(inputs, settingsInput{kind, name, fset.Position(call.Pos())})
		return true
	})
	return inputs, errors
}

// A dynamic flag name is checkable only when it is the Flag field of an
// element obtained directly from the settings registry.
func registryFlagArgument(f *ast.File, call *ast.CallExpr, arg ast.Expr, imports map[string]string) bool {
	selector, ok := arg.(*ast.SelectorExpr)
	if !ok || selector.Sel.Name != "Flag" {
		return false
	}
	item, ok := selector.X.(*ast.Ident)
	if !ok {
		return false
	}
	found := false
	ast.Inspect(f, func(n ast.Node) bool {
		loop, ok := n.(*ast.RangeStmt)
		if !ok || call.Pos() < loop.Body.Pos() || call.End() > loop.Body.End() {
			return true
		}
		value, ok := loop.Value.(*ast.Ident)
		if !ok || value.Name != item.Name {
			return true
		}
		source, ok := loop.X.(*ast.CallExpr)
		if !ok || len(source.Args) != 0 {
			return true
		}
		method, ok := source.Fun.(*ast.SelectorExpr)
		if !ok || method.Sel.Name != "Specs" {
			return true
		}
		pkg, ok := method.X.(*ast.Ident)
		if ok && imports[pkg.Name] == "github.com/tmc/lib/examples/internal/servesettings" {
			found = true
		}
		return true
	})
	return found
}

func settingsFlagRegistration(name string) (string, int) {
	switch name {
	case "Bool", "Duration", "Float64", "Int", "Int64", "String", "Uint", "Uint64", "Func", "BoolFunc", "Text":
		return "flag", 0
	case "BoolVar", "DurationVar", "Float64Var", "IntVar", "Int64Var", "StringVar", "UintVar", "Uint64Var", "TextVar", "Var":
		return "flag", 1
	}
	return "", 0
}

func unregisteredSettingsInputs(inputs []settingsInput) []string {
	flags, env := make(map[string]bool), make(map[string]bool)
	for _, s := range servesettings.Specs() {
		if s.Flag != "" {
			flags[s.Flag] = true
		}
		for _, name := range s.Env {
			env[name] = true
		}
	}
	// The standalone Qwen command has its own flag parser and does not
	// populate the unified server's settings record. Keep its distinct
	// option names inventoried at that command's path.
	qwenFlags := map[string]bool{
		"model-name": true, "parity": true, "addr": true, "max-tokens": true,
		"max-batch": true, "max-seq": true, "device": true, "graph": true, "exact-replay": true, "batch-invariant": true,
	}
	// Each offline command parses its own FlagSet before serving bootstrap.
	commandFlags := map[string]map[string]bool{
		"batch_argmax_campaign.go": {
			"artifact-sha256s":      true,
			"candidate-source":      true,
			"cubin":                 true,
			"emit-candidate-source": true,
			"max-registers":         true,
			"oracle":                true,
			"output-digest-file":    true,
			"pilot-baseline-sha256": true,
			"prepare-baseline-only": true,
			"prepare-dir":           true,
			"source-recipe":         true,
			"vocab":                 true,
		},
		"batch_argmax_manifest.go": {
			"candidate-source":          true,
			"candidate-source-sha256":   true,
			"kernel-receipt":            true,
			"optimizer-allowed-signers": true,
			"optimizer-authorization":   true,
			"optimizer-principal":       true,
			"optimizer-signature":       true,
			"stage-receipt":             true,
			"stage-receipt-sha256":      true,
		},
		"batch_argmax_receipt.go": {
			"artifact-sha256s": true,
			"base":             true,
			"candidate":        true,
			"min-speedup":      true,
			"out-dir":          true,
			"rounds":           true,
			"seed":             true,
			"vocab":            true,
			"warmup":           true,
		},
		"batch_argmax_stage_prepare.go": {
			"build-dir":             true,
			"compiler":              true,
			"compiler-sha256":       true,
			"cuda-toolkit":          true,
			"kernel-receipt":        true,
			"kernel-receipt-sha256": true,
		},
		"serve_gpuvis_pair.go": {
			"counter-journal-dir":     true,
			"counter-metrics-dir":     true,
			"counter-timeline":        true,
			"counter-timeline-sha256": true,
			"pc-journal-dir":          true,
			"pc-timeline":             true,
			"pc-timeline-sha256":      true,
		},
		"serve_gpuvis_prepare.go": {
			"capture":      true,
			"counter-only": true,
			"device":       true,
			"entry":        true,
			"inventory":    true,
			"module":       true,
			"ordinal":      true,
			"out-dir":      true,
			"period":       true,
			"session":      true,
		},
		"serve_gpuvis_retain.go": {
			"cubin-sha256": true,
			"device":       true,
			"generation":   true,
			"metrics-dir":  true,
			"mode":         true,
			"out-dir":      true,
			"pid":          true,
			"producer-dir": true,
			"server":       true,
			"session":      true,
			"timeout":      true,
		},
	}
	var missing []string
	for _, in := range inputs {
		path := filepath.ToSlash(in.pos.Filename)
		if in.kind == "env" && in.name == cudaprof.CompletionMarkerEnv && (path == "batch_argmax_campaign_linux.go" || path == "batch_argmax_receipt_linux.go") {
			continue
		}
		if in.kind == "flag" && commandFlags[path][in.name] {
			continue
		}
		if in.kind == "flag" && filepath.ToSlash(in.pos.Filename) == "cmd/qwen35-serve/main.go" && qwenFlags[in.name] {
			continue
		}
		if in.kind == "env" && strings.HasPrefix(in.name, "LLAMA_SERVE_") {
			missing = append(missing, fmt.Sprintf("%s: serving environment read %q must use the settings registry", in.pos, in.name))
			continue
		}
		if in.kind == "flag" && !flags[in.name] || in.kind == "env" && !env[in.name] {
			missing = append(missing, fmt.Sprintf("%s: unregistered %s %q", in.pos, in.kind, in.name))
		}
	}
	return missing
}

// faultbenchOnly reports whether src builds only with the faultbench tag.
// Such a file is benchmark harness, in no serving build, and reads its
// hook file outside the settings registry on purpose: a registered setting
// would appear in the settings every run records, and its name would void
// every run of the blinded benchmark.
func faultbenchOnly(src []byte) bool {
	for _, line := range strings.Split(string(src), "\n") {
		line = strings.TrimSpace(line)
		if constraint.IsGoBuild(line) {
			expr, err := constraint.Parse(line)
			return err == nil && requiresTag(expr, "faultbench")
		}
		if line != "" && !strings.HasPrefix(line, "//") {
			return false
		}
	}
	return false
}

// requiresTag reports whether e is false whenever tag is unset.
func requiresTag(e constraint.Expr, tag string) bool {
	switch e := e.(type) {
	case *constraint.TagExpr:
		return e.Tag == tag
	case *constraint.AndExpr:
		return requiresTag(e.X, tag) || requiresTag(e.Y, tag)
	}
	return false
}

func TestFaultbenchOnly(t *testing.T) {
	tests := []struct {
		src  string
		want bool
	}{
		{"//go:build faultbench && !llamaaot && !tpu\n\npackage main\n", true},
		{"// Copyright\n//go:build !tpu && faultbench\n\npackage main\n", true},
		{"//go:build !faultbench && !tpu\n\npackage main\n", false},
		{"//go:build faultbench || linux\n\npackage main\n", false},
		{"//go:build !(faultbench)\n\npackage main\n", false},
		{"package main\n\n//go:build faultbench\n", false},
		{"//go:build linux\n\npackage main\n", false},
	}
	for _, tt := range tests {
		if got := faultbenchOnly([]byte(tt.src)); got != tt.want {
			t.Errorf("faultbenchOnly(%q) = %v, want %v", tt.src, got, tt.want)
		}
	}
}

func TestSettingsInventoryComplete(t *testing.T) {
	for _, root := range []string{".", "../internal/continuousbatch"} {
		err := filepath.WalkDir(root, func(path string, entry fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if entry.IsDir() {
				if entry.Name() == "cmd" {
					return fs.SkipDir
				}
				return nil
			}
			if !strings.HasSuffix(path, ".go") || strings.HasSuffix(path, "_test.go") {
				return nil
			}
			src, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			if faultbenchOnly(src) {
				return nil
			}
			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, path, src, 0)
			if err != nil {
				return err
			}
			inputs, errors := settingsInputs(fset, f)
			for _, err := range errors {
				t.Error(err)
			}
			for _, missing := range unregisteredSettingsInputs(inputs) {
				t.Error(missing)
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
}

func TestSettingsInventoryScanner(t *testing.T) {
	for _, tt := range []struct {
		name, source            string
		wantMissing, wantErrors int
	}{
		{"aliases", `package p;import(f "flag";o "os");var x=f.String("serve-step-budget-ms","","");var y=o.LookupEnv("LLAMA_INFER_FP8_KV")`, 0, 0},
		{"unregistered flag mutant", `package p;import "flag";var x=flag.Bool("unregistered-policy-mutant",false,"")`, 1, 0},
		{"serving env forbidden even registered", `package p;import "os";var x=os.Getenv("LLAMA_SERVE_DTYPE")`, 1, 0},
		{"registry flags", `package p;import("flag";"github.com/tmc/lib/examples/internal/servesettings");func f(fs *flag.FlagSet){for _,spec:=range servesettings.Specs(){fs.Var(nil,spec.Flag,"")}}`, 0, 0},
		{"unregistered env mutant", `package p;import "os";var x=os.Getenv("LLAMA_UNREGISTERED_MUTANT")`, 1, 0},
		{"dynamic env", `package p;import "os";func f(k string)string{return os.Getenv(k)}`, 0, 1},
		{"flag set", `package p;import "flag";func f(){fs:=flag.NewFlagSet("p",flag.ContinueOnError);fs.String("unregistered-policy-mutant","","")}`, 1, 0},
		{"command line var", `package p;import "flag";var x string;func f(){flag.CommandLine.StringVar(&x,"unregistered-policy-mutant","","")}`, 1, 0},
		{"parse is not registration", `package p;import "flag";func f(){flag.Parse()}`, 0, 0},
		{"dot import rejected", `package p;import . "os";var x=Getenv("hidden")`, 0, 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, "mutant.go", tt.source, 0)
			if err != nil {
				t.Fatal(err)
			}
			inputs, errors := settingsInputs(fset, f)
			missing := unregisteredSettingsInputs(inputs)
			if len(missing) != tt.wantMissing || len(errors) != tt.wantErrors {
				t.Fatalf("missing=%v errors=%v;want %d missing %d errors", missing, errors, tt.wantMissing, tt.wantErrors)
			}
		})
	}
}

func TestSettingsRegistryFields(t *testing.T) {
	snapshot := reflect.TypeOf(servesettings.Snapshot{})
	registered := make(map[string]bool)
	keys, flags, env := make(map[string]bool), make(map[string]bool), make(map[string]bool)
	testEnv := make(map[string]string)
	for _, spec := range servesettings.Specs() {
		if keys[spec.Key] {
			t.Errorf("duplicate settings key %s", spec.Key)
		}
		keys[spec.Key] = true
		if spec.Flag != "" {
			if flags[spec.Flag] {
				t.Errorf("duplicate settings flag %s", spec.Flag)
			}
			flags[spec.Flag] = true
		}
		for _, name := range spec.Env {
			if strings.HasPrefix(name, "LLAMA_SERVE_") || name == "LLAMA_CUBLASLT_AUTOTUNE" {
				t.Errorf("serving setting %s retains environment alias %s", spec.Key, name)
			}
			if env[name] {
				t.Errorf("duplicate settings env %s", name)
			}
			env[name] = true
		}
		for _, name := range spec.TestEnv {
			if !testEnvName.MatchString(name) {
				t.Errorf("setting %s: test environment name %s is not LLAMA_SERVE_*", spec.Key, name)
			}
			if testEnv[name] != "" {
				t.Errorf("test environment name %s selects both %s and %s", name, testEnv[name], spec.Key)
			}
			testEnv[name] = spec.Key
			if _, err := parseTestSetting(spec.Type, ""); err != nil && strings.Contains(err.Error(), "no test environment form") {
				t.Errorf("setting %s: type %s cannot be set from the test environment", spec.Key, spec.Type)
			}
		}
		resource, ok := snapshot.FieldByName(strings.ToUpper(spec.Resource[:1]) + spec.Resource[1:])
		if !ok {
			t.Errorf("settings resource %s missing", spec.Resource)
			continue
		}
		if _, ok := resource.Type.FieldByName(spec.Field); !ok {
			t.Errorf("settings field %s.%s missing", spec.Resource, spec.Field)
		}
		field := spec.Resource + "." + spec.Field
		if registered[field] {
			t.Errorf("duplicate settings field %s", field)
		}
		registered[field] = true
		if spec.Type == "" || spec.Range == "" || spec.GraphImpact == "" {
			t.Errorf("incomplete settings metadata %s", spec.Key)
		}
		switch spec.Mutability {
		case "live_next_step", "live_next_request":
		case "restart_only":
			if spec.RestartReason == "" {
				t.Errorf("missing restart reason %s", spec.Key)
			}
		default:
			t.Errorf("invalid settings mutability %s", spec.Key)
		}
	}
	for _, name := range []string{"Scheduler", "Prefill", "Admission", "Tracing", "Sampling", "Model", "Server", "Compiler"} {
		resource, _ := snapshot.FieldByName(name)
		for i := 0; i < resource.Type.NumField(); i++ {
			field := resource.Type.Field(i)
			if field.Name == "Version" {
				continue
			}
			if !registered[strings.ToLower(name)+"."+field.Name] {
				t.Errorf("typed field %s.%s has no settings registry entry", name, field.Name)
			}
		}
	}
}

func TestSettingsInventoryDocComplete(t *testing.T) {
	raw, err := os.ReadFile("settings_inventory.md")
	if err != nil {
		t.Fatal(err)
	}
	doc := string(raw)
	for _, spec := range servesettings.Specs() {
		if !strings.Contains(doc, "`"+spec.Key+"`") {
			t.Errorf("settings_inventory.md missing key %s", spec.Key)
		}
		if spec.Flag != "" && !strings.Contains(doc, "`-"+spec.Flag+"`") {
			t.Errorf("settings_inventory.md missing flag -%s for %s", spec.Flag, spec.Key)
		}
	}
}
