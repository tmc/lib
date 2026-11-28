package instrument

import (
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"testing"
)

// described lists the hardware descriptions whose fields are values: the
// package, the struct type, and which fields count. A Profile field is a
// value if it is a devicetable.Value; a field of the others if it is a
// number.
var described = []struct {
	pkg, typ string
	field    func(ast.Expr) bool
}{
	{"x/isa/devicetable", "Profile", isIdent("Value")},
	{"x/tile/tcgen05", "GB300Spec", isNumber},
	{"x/fabric/nvl72", "NVLinkFabric", isNumber},
	{"x/fabric/nvl72", "C2CHybridConfig", isNumber},
	{"x/fabric/nvl72", "PodSpec", isNumber},
}

// constPackages are the packages whose numeric constants and variables are
// values, unless notHardware says otherwise.
var constPackages = []string{"x/fabric/nvl72"}

// notHardware names the numbers in described types and constPackages that
// describe no hardware, and says what they are instead. An entry naming a
// number the source no longer has fails the test, so the list cannot
// outlive what it excuses.
var notHardware = map[string]string{
	"nvl72.C2CHybridConfig.ExpertWeightMB":      "model shape: one expert's weights",
	"nvl72.C2CHybridConfig.WeightBytesPerParam": "model precision",
	"nvl72.C2CHybridConfig.HiddenDim":           "model shape",
	"nvl72.C2CHybridConfig.OutputBytesPerElem":  "model precision",
	"nvl72.C2CDoorbellSlotBytes":                "layout of a doorbell slot this package defines",
	"nvl72.C2CSlotSeqNo":                        "layout of a doorbell slot",
	"nvl72.C2CSlotTaskKind":                     "layout of a doorbell slot",
	"nvl72.C2CSlotNumTokens":                    "layout of a doorbell slot",
	"nvl72.C2CSlotInputAddr":                    "layout of a doorbell slot",
	"nvl72.C2CSlotWeightAddr":                   "layout of a doorbell slot",
	"nvl72.C2CSlotOutputAddr":                   "layout of a doorbell slot",
	"nvl72.C2CSlotCompletionSeq":                "layout of a doorbell slot",
	"nvl72.C2CSplitCompletionOffset":            "layout of a split doorbell slot",
	"nvl72.C2CSplitSlotBytes":                   "layout of a split doorbell slot",
	"nvl72.cpTMEMScores":                        "Tensor Memory column assignment of a kernel",
	"nvl72.cpTMEMOutAcc":                        "Tensor Memory column assignment of a kernel",
	"nvl72.cpTMEMCols":                          "Tensor Memory column assignment of a kernel",
	"nvl72.SinkhornIterations":                  "algorithm parameter",
	"nvl72.CoordinatorTraceVersion":             "file format version",
	"nvl72.RouterStatusOK":                      "status code",
	"nvl72.RouterStatusNonFinite":               "status code",
	"nvl72.maxRackEPRacks":                      "planner bound on the racks a rack EP megakernel spans",
	"nvl72.nvmlCCFeatureDisabled":               "NVML enumeration value",
	"nvl72.nvmlCCFeatureEnabled":                "NVML enumeration value",
	"nvl72.nvmlMultiGPUNone":                    "NVML enumeration value",
	"nvl72.nvmlMultiGPUPPCIE":                   "NVML enumeration value",
	"nvl72.nvmlMultiGPUNVLE":                    "NVML enumeration value",
	"nvl72.replayWindow":                        "protocol parameter: the replay window of a sequence-numbered channel",
}

// wantMissing is the set of values with no instrument. Building one
// removes its value here; a new value without one must be added here,
// knowingly.
var wantMissing = []string{
	"nvl72.NVLinkFabric.HBMEfficiency",
	"nvl72.PodSpec.FP4DensePFLOPS",
	"nvl72.VeraRubinFP4DensePFLOPS",
	"tcgen05.GB300Spec.DenseFP4TFLOPS",
}

func TestEveryValueHasAMeasure(t *testing.T) {
	values := hardwareValues(t, moduleRoot(t))
	if len(values) < 50 {
		t.Fatalf("found %d values; the source scan is broken", len(values))
	}
	have := map[string]bool{}
	for _, m := range All() {
		have[m.Value] = true
	}
	found := map[string]bool{}
	for _, v := range values {
		found[v] = true
		if _, ok := notHardware[v]; ok {
			continue
		}
		if !have[v] {
			t.Errorf("%s has no Measure: add one to all, naming its instrument, or a Missing or NotMeasurable entry with a reason", v)
		}
	}
	for v := range notHardware {
		if !found[v] {
			t.Errorf("notHardware lists %s, which the source no longer has", v)
		}
		if have[v] {
			t.Errorf("%s is both measured and listed as not hardware", v)
		}
	}
	for v := range have {
		if !found[v] {
			t.Errorf("Measure of %s, which the source no longer has", v)
		}
	}
	t.Logf("%d values, %d not hardware, %d measures", len(values), len(notHardware), len(have))
}

func TestMeasuresAreWellFormed(t *testing.T) {
	seen := map[string]bool{}
	for _, m := range all {
		if seen[m.Value] {
			t.Errorf("%s: two measures", m.Value)
		}
		seen[m.Value] = true
		if m.Scope < OneGPU || m.Scope > NotMeasurable || m.Kind < Reading || m.Kind > Timed {
			t.Errorf("%s: scope %d, kind %d", m.Value, m.Scope, m.Kind)
		}
		switch {
		case m.Scope == NotMeasurable || m.Missing:
			if m.Reason == "" || m.Package != "" || m.Symbol != "" || m.Run != "" {
				t.Errorf("%s: a value with no instrument needs a reason and names no instrument", m.Value)
			}
			if m.Scope == NotMeasurable && m.Missing {
				t.Errorf("%s: missing and not measurable", m.Value)
			}
		default:
			if m.Package == "" || m.Symbol == "" || m.Run == "" || m.Reads == "" || m.Reason != "" {
				t.Errorf("%s: an instrument needs a package, symbol, command and what it reads, and no reason", m.Value)
			}
		}
	}
}

func TestInstrumentsExist(t *testing.T) {
	root := moduleRoot(t)
	n := 0
	for _, m := range all {
		if m.Package == "" {
			continue
		}
		n++
		if err := findSymbol(filepath.Join(root, filepath.FromSlash(m.Package)), m.Symbol); err != nil {
			t.Errorf("%s: instrument %s %s: %v", m.Value, m.Package, m.Symbol, err)
		}
	}
	if n == 0 {
		t.Fatal("no instrument checked")
	}
	t.Logf("%d instruments found in the source", n)
}

func TestMissingSet(t *testing.T) {
	var got []string
	for _, m := range All() {
		if m.Missing {
			got = append(got, m.Value)
		}
	}
	if !slices.Equal(got, wantMissing) {
		t.Errorf("missing instruments:\ngot  %q\nwant %q", got, wantMissing)
	}
}

func TestFindSymbol(t *testing.T) {
	dir := t.TempDir()
	write := func(name, s string) {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(s), 0o666); err != nil {
			t.Fatal(err)
		}
	}
	write("a.go", "package a\n\ntype meter struct{}\n\nfunc (m *meter) Read() {}\n\nfunc Run() {}\n\nvar probes = 1\n")
	write("a_test.go", "package a\n\nimport \"testing\"\n\nfunc TestRate(t *testing.T) {}\n")
	write("run.sh", "#!/bin/sh\nnic_rate() {\n\t:\n}\n")
	tests := []struct {
		symbol string
		ok     bool
	}{
		{"Run", true},
		{"probes", true},
		{"meter.Read", true},
		{"TestRate", true},
		{"run.sh:nic_rate", true},
		{"Read", false},
		{"meter.Write", false},
		{"Walk", false},
		{"run.sh:facts", false},
		{"other.sh:nic_rate", false},
	}
	for _, tt := range tests {
		if err := findSymbol(dir, tt.symbol); (err == nil) != tt.ok {
			t.Errorf("findSymbol(%q) = %v, want ok %v", tt.symbol, err, tt.ok)
		}
	}
}

// moduleRoot returns the directory of the nvidia module.
func moduleRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		data, err := os.ReadFile(filepath.Join(dir, "go.mod"))
		if err == nil && goModPath(data) == "github.com/tmc/lib/nvidia" {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("no nvidia module above the test's directory")
		}
		dir = parent
	}
}

// goModPath returns the module path declared in the go.mod file data,
// or "" if it declares none. Comments may precede the module directive.
func goModPath(data []byte) string {
	for _, line := range strings.Split(string(data), "\n") {
		if rest, ok := strings.CutPrefix(strings.TrimSpace(line), "module "); ok {
			if f := strings.Fields(rest); len(f) > 0 {
				return f[0]
			}
		}
	}
	return ""
}

// hardwareValues returns the names of the fields of the described types
// and of the numeric constants and variables of constPackages, as Measure
// spells them.
func hardwareValues(t *testing.T, root string) []string {
	t.Helper()
	var out []string
	for _, d := range described {
		files := parseDir(t, filepath.Join(root, d.pkg))
		found := false
		for _, f := range files {
			for _, decl := range f.Decls {
				g, ok := decl.(*ast.GenDecl)
				if !ok || g.Tok != token.TYPE {
					continue
				}
				for _, spec := range g.Specs {
					ts := spec.(*ast.TypeSpec)
					st, ok := ts.Type.(*ast.StructType)
					if !ok || ts.Name.Name != d.typ {
						continue
					}
					found = true
					for _, field := range st.Fields.List {
						if !d.field(field.Type) {
							continue
						}
						for _, n := range field.Names {
							out = append(out, path.Base(d.pkg)+"."+d.typ+"."+n.Name)
						}
					}
				}
			}
		}
		if !found {
			t.Errorf("%s has no struct type %s", d.pkg, d.typ)
		}
	}
	for _, pkg := range constPackages {
		numeric := map[string]bool{}
		for _, f := range parseDir(t, filepath.Join(root, pkg)) {
			for _, decl := range f.Decls {
				g, ok := decl.(*ast.GenDecl)
				if !ok || (g.Tok != token.CONST && g.Tok != token.VAR) {
					continue
				}
				for _, spec := range g.Specs {
					vs := spec.(*ast.ValueSpec)
					for i, n := range vs.Names {
						if i >= len(vs.Values) {
							continue
						}
						switch v := vs.Values[i].(type) {
						case *ast.BasicLit:
							numeric[n.Name] = v.Kind == token.INT || v.Kind == token.FLOAT
						case *ast.Ident:
							numeric[n.Name] = v.Name != "iota" && v.Name != "true" && v.Name != "false"
						}
					}
				}
			}
		}
		for name, ok := range numeric {
			if ok {
				out = append(out, path.Base(pkg)+"."+name)
			}
		}
	}
	sort.Strings(out)
	return out
}

// parseDir parses the non-test Go files of dir.
func parseDir(t *testing.T, dir string) []*ast.File {
	t.Helper()
	names, err := filepath.Glob(filepath.Join(dir, "*.go"))
	if err != nil || len(names) == 0 {
		t.Fatalf("no Go files in %s", dir)
	}
	var files []*ast.File
	fset := token.NewFileSet()
	for _, name := range names {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, name, nil, parser.SkipObjectResolution)
		if err != nil {
			t.Fatal(err)
		}
		files = append(files, f)
	}
	return files
}

func isIdent(name string) func(ast.Expr) bool {
	return func(e ast.Expr) bool {
		id, ok := e.(*ast.Ident)
		return ok && id.Name == name
	}
}

func isNumber(e ast.Expr) bool {
	id, ok := e.(*ast.Ident)
	if !ok {
		return false
	}
	switch id.Name {
	case "int", "int32", "int64", "uint", "uint32", "uint64", "float32", "float64":
		return true
	}
	return false
}

// findSymbol reports whether dir declares symbol: a top-level function,
// type, constant or variable, a method "Type.Method", a test function in a
// _test.go file, or, for "file:name", a shell function name defined in
// file.
func findSymbol(dir, symbol string) error {
	if file, name, ok := strings.Cut(symbol, ":"); ok {
		data, err := os.ReadFile(filepath.Join(dir, file))
		if err != nil {
			return err
		}
		if !regexp.MustCompile(`(?m)^` + regexp.QuoteMeta(name) + `\(\) *\{`).Match(data) {
			return errNotFound
		}
		return nil
	}
	decls, err := declarations(dir)
	if err != nil {
		return err
	}
	if !decls[symbol] {
		return errNotFound
	}
	return nil
}

// parsed caches declarations by directory.
var parsed = map[string]map[string]bool{}

// declarations returns the names dir's Go files declare at top level, as
// findSymbol spells them: "Name", or "Type.Method" for a method.
func declarations(dir string) (map[string]bool, error) {
	if d, ok := parsed[dir]; ok {
		return d, nil
	}
	names, err := filepath.Glob(filepath.Join(dir, "*.go"))
	if err != nil {
		return nil, err
	}
	if len(names) == 0 {
		return nil, errNoPackage
	}
	decls := map[string]bool{}
	fset := token.NewFileSet()
	for _, file := range names {
		f, err := parser.ParseFile(fset, file, nil, parser.SkipObjectResolution)
		if err != nil {
			return nil, err
		}
		for _, decl := range f.Decls {
			switch d := decl.(type) {
			case *ast.FuncDecl:
				if d.Recv != nil {
					decls[receiver(d)+"."+d.Name.Name] = true
				} else {
					decls[d.Name.Name] = true
				}
			case *ast.GenDecl:
				for _, spec := range d.Specs {
					switch s := spec.(type) {
					case *ast.TypeSpec:
						decls[s.Name.Name] = true
					case *ast.ValueSpec:
						for _, n := range s.Names {
							decls[n.Name] = true
						}
					}
				}
			}
		}
	}
	parsed[dir] = decls
	return decls, nil
}

// receiver returns the name of d's receiver type, without a pointer.
func receiver(d *ast.FuncDecl) string {
	e := d.Recv.List[0].Type
	if s, ok := e.(*ast.StarExpr); ok {
		e = s.X
	}
	if id, ok := e.(*ast.Ident); ok {
		return id.Name
	}
	return ""
}

var (
	errNotFound  = errors.New("not declared")
	errNoPackage = errors.New("no Go files")
)
