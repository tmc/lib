package main

import (
	"fmt"
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"strings"

	"golang.org/x/tools/go/analysis"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// cudakernelCanonicalPath is the import path of the package that owns the
// parameter layout model. A composite literal is a kernel parameter
// declaration only if its type comes from here.
const cudakernelCanonicalPath = "github.com/tmc/lib/nvidia/x/cuda/kernel"

func isCudakernelPkg(path string) bool {
	return path == cudakernelCanonicalPath
}

// kernelParamsMarker opts a Go struct type into the parameter block check.
// A struct carrying it is laid out by the Go compiler but read by the device
// as a kernel parameter bank, so the two layouts have to agree. This is the
// shape of the bug where a 12-byte struct crosses a foreign-function bridge
// as 8 bytes and the tail is silently zero.
const kernelParamsMarker = "cuda:kernelparams"

// newSchema is the single authority on kernel parameter alignment. cargalign
// performs no alignment arithmetic; every offset and size it reports is read
// out of the Schema this returns. Tests replace it to show that: under a
// perturbed authority the reported offsets move, which an analyzer consulting
// its own arithmetic would not do.
var newSchema = kernel.NewSchema

// reportUnsupported makes cargalign name the parameter layouts it cannot
// check instead of passing over them. Layouts assembled at run time out of
// non-constant values have no offsets at compile time, so they are outside
// the check rather than clean.
var reportUnsupported bool

var cargalignAnalyzer = &analysis.Analyzer{
	Name: "cargalign",
	Doc: `check kernel parameter layouts against cudakernel.Schema

cargalign compares every kernel parameter layout written in source against
the layout cudakernel.NewSchema computes for the same parameters, and reports
the ones that disagree. It checks three constructs:

	cudakernel.NewSchema(...) calls with constant Param literals,
	cudakernel.Schema composite literals built without NewSchema,
	struct types marked //cuda:kernelparams, whose Go layout must match.

Parameter lists assembled from non-constant values are outside the check;
-cargalign.unsupported reports them rather than leaving them silent.`,
	Run: runCargalign,
}

func init() {
	cargalignAnalyzer.Flags.BoolVar(&reportUnsupported, "unsupported", false,
		"report parameter layouts that cannot be checked at compile time")
}

func runCargalign(pass *analysis.Pass) (any, error) {
	for _, file := range pass.Files {
		ast.Inspect(file, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.CallExpr:
				checkNewSchemaCall(pass, n)
			case *ast.CompositeLit:
				checkSchemaLit(pass, n)
			case *ast.GenDecl:
				checkParamStructs(pass, n)
			}
			return true
		})
	}
	return nil, nil
}

// checkNewSchemaCall checks a cudakernel.NewSchema call whose parameters are
// written out as constant literals. A declared Offset that the authority does
// not agree with is reported even though NewSchema recomputes it: the value is
// a second, wrong statement of the same fact.
func checkNewSchemaCall(pass *analysis.Pass, call *ast.CallExpr) {
	if !isCudakernelFunc(pass, call.Fun, "NewSchema") {
		return
	}
	args := call.Args
	if call.Ellipsis.IsValid() {
		if len(args) != 1 {
			reportUncheckable(pass, call.Pos(), "variadic parameters are not a single literal slice")
			return
		}
		arg := ast.Unparen(args[0])
		if pass.TypesInfo.Types[arg].IsNil() {
			checkLayout(pass, call.Pos(), nil, nil, nil, 0)
			return
		}
		lit, ok := arg.(*ast.CompositeLit)
		if !ok {
			reportUncheckable(pass, call.Pos(), "parameters are not written as literals")
			return
		}
		args = lit.Elts
	}
	params, offsets, ok := paramsFromExprs(pass, args)
	if !ok {
		reportUncheckable(pass, call.Pos(), "parameters are not written as constant literals")
		return
	}
	checkLayout(pass, call.Pos(), params, offsets, nil, 0)
}

// checkSchemaLit checks a cudakernel.Schema assembled as a composite literal,
// which is the one way to reach the device with offsets the authority never
// computed.
func checkSchemaLit(pass *analysis.Pass, lit *ast.CompositeLit) {
	if !isCudakernelType(pass.TypesInfo.TypeOf(lit), "Schema") {
		return
	}
	var (
		paramsLit *ast.CompositeLit
		totalExpr ast.Expr = lit
		total     int
	)
	for _, elt := range lit.Elts {
		kv, ok := elt.(*ast.KeyValueExpr)
		if !ok {
			reportUncheckable(pass, lit.Pos(), "schema fields are not keyed literals")
			return
		}
		key, ok := kv.Key.(*ast.Ident)
		if !ok {
			reportUncheckable(pass, lit.Pos(), "schema fields are not named")
			return
		}
		switch key.Name {
		case "Params":
			value := ast.Unparen(kv.Value)
			if pass.TypesInfo.Types[value].IsNil() {
				continue
			}
			if paramsLit, ok = value.(*ast.CompositeLit); !ok {
				reportUncheckable(pass, lit.Pos(), "parameters are not written as constant literals")
				return
			}
		case "TotalParamBytes":
			v, ok := constInt(pass, kv.Value)
			if !ok {
				reportUncheckable(pass, lit.Pos(), "total parameter bytes are not constant")
				return
			}
			totalExpr, total = kv.Value, v
		}
	}
	if paramsLit == nil {
		checkLayout(pass, lit.Pos(), nil, nil, totalExpr, total)
		return
	}
	params, offsets, ok := paramsFromExprs(pass, paramsLit.Elts)
	if !ok {
		reportUncheckable(pass, lit.Pos(), "parameters are not written as constant literals")
		return
	}
	// A raw Schema stores an omitted Offset as zero. Unlike NewSchema,
	// it never computes that field, so check it at the parameter literal.
	for i, off := range offsets {
		if off == nil {
			offsets[i] = ast.Unparen(paramsLit.Elts[i])
		}
	}
	checkLayout(pass, lit.Pos(), params, offsets, totalExpr, total)
}

// checkLayout reports where a written layout disagrees with the authority.
// offsets holds the expression each parameter's Offset was written as, the
// parameter literal for an implicit zero in a raw Schema, or nil for an
// offset NewSchema computes. totalExpr is the written TotalParamBytes, or nil.
func checkLayout(pass *analysis.Pass, pos token.Pos, params []kernel.Param, offsets []ast.Expr, totalExpr ast.Expr, total int) {
	computed, err := newSchema(params...)
	if err != nil {
		pass.Reportf(pos, "cudakernel.NewSchema rejects these parameters: %v", err)
		return
	}
	for i, off := range offsets {
		if off == nil {
			continue
		}
		want := computed.Params[i].Offset
		if params[i].Offset == want {
			continue
		}
		d := analysis.Diagnostic{
			Pos:     off.Pos(),
			Message: fmt.Sprintf("parameter %s declares offset %d; cudakernel.Schema places it at offset %d", params[i].Name, params[i].Offset, want),
		}
		if lit, ok := off.(*ast.CompositeLit); ok {
			// An implicit zero Offset: write the field.
			if edit, ok := appendElt(pass, lit, fmt.Sprintf("Offset: %d", want)); ok {
				d.SuggestedFixes = fix(fmt.Sprintf("Add Offset: %d", want), edit)
			}
		} else {
			d.SuggestedFixes = fix(fmt.Sprintf("Set offset to %d", want), replace(off, fmt.Sprint(want)))
		}
		pass.Report(d)
	}
	if totalExpr != nil && total != computed.TotalParamBytes {
		d := analysis.Diagnostic{
			Pos:     totalExpr.Pos(),
			Message: fmt.Sprintf("layout declares %d total parameter bytes; cudakernel.Schema computes %d", total, computed.TotalParamBytes),
		}
		if _, ok := totalExpr.(*ast.CompositeLit); !ok {
			d.SuggestedFixes = fix(fmt.Sprintf("Set TotalParamBytes to %d", computed.TotalParamBytes), replace(totalExpr, fmt.Sprint(computed.TotalParamBytes)))
		}
		pass.Report(d)
	}
}

// checkParamStructs checks struct types marked //cuda:kernelparams. The Go
// compiler lays such a struct out for the host; the device reads it as a
// parameter bank laid out by the authority. Where the two differ the bytes on
// the device are not the bytes the program wrote.
func checkParamStructs(pass *analysis.Pass, decl *ast.GenDecl) {
	if decl.Tok != token.TYPE {
		return
	}
	for _, spec := range decl.Specs {
		spec, ok := spec.(*ast.TypeSpec)
		if !ok || !hasMarker(decl.Doc, spec.Doc) {
			continue
		}
		typ := pass.TypesInfo.TypeOf(spec.Name)
		if typ == nil {
			continue
		}
		st, ok := typ.Underlying().(*types.Struct)
		if !ok {
			pass.Reportf(spec.Pos(), "%s is marked %s but is not a struct type", spec.Name.Name, kernelParamsMarker)
			continue
		}
		checkParamStruct(pass, spec, typ, st)
	}
}

func checkParamStruct(pass *analysis.Pass, spec *ast.TypeSpec, typ types.Type, st *types.Struct) {
	params := make([]kernel.Param, 0, st.NumFields())
	fields := make([]*types.Var, 0, st.NumFields())
	all := make([]*types.Var, st.NumFields())
	var goOffsets []int64 // of fields, in the struct with its padding
	supported := true
	for i := range st.NumFields() {
		all[i] = st.Field(i)
	}
	allOffsets := pass.TypesSizes.Offsetsof(all)
	for i, f := range all {
		if f.Name() == "_" {
			continue // padding: it moves later fields but is no parameter
		}
		p, ok := paramForGoType(f.Name(), f.Type())
		if !ok {
			pass.Reportf(f.Pos(), "kernel parameter %s has Go type %s, which has no device parameter type",
				f.Name(), f.Type())
			supported = false
			continue
		}
		params = append(params, p)
		fields = append(fields, f)
		goOffsets = append(goOffsets, allOffsets[i])
	}
	if !supported || len(params) == 0 {
		return
	}
	computed, err := newSchema(params...)
	if err != nil {
		pass.Reportf(spec.Pos(), "cudakernel.NewSchema rejects these parameters: %v", err)
		return
	}
	misplaced := false
	for i, f := range fields {
		if want := int64(computed.Params[i].Offset); goOffsets[i] != want {
			pass.Reportf(f.Pos(), "kernel parameter %s is at Go offset %d; cudakernel.Schema places it at offset %d",
				f.Name(), goOffsets[i], want)
			misplaced = true
		}
	}
	if size := pass.TypesSizes.Sizeof(typ); size != int64(computed.TotalParamBytes) {
		d := analysis.Diagnostic{
			Pos:     spec.Pos(),
			Message: fmt.Sprintf("kernel parameter block %s is %d bytes in Go; cudakernel.Schema computes %d total parameter bytes", spec.Name.Name, size, computed.TotalParamBytes),
		}
		// Tail padding, when the fields are where the device reads them.
		if sl, ok := spec.Type.(*ast.StructType); ok && !misplaced && size < int64(computed.TotalParamBytes) {
			if edit, ok := padBefore(pass, sl.Fields.Closing, int64(computed.TotalParamBytes)-size); ok {
				d.SuggestedFixes = fix(fmt.Sprintf("Pad %s to %d bytes", spec.Name.Name, computed.TotalParamBytes), edit)
			}
		}
		pass.Report(d)
	}
}

// paramForGoType returns the kernel parameter a Go field of type t stands for.
// Types whose width is not fixed by the language, such as int and uint, have
// no device parameter type: the device ABI is fixed-width.
func paramForGoType(name string, t types.Type) (kernel.Param, bool) {
	if _, ok := t.Underlying().(*types.Pointer); ok {
		return kernel.Param{Name: name, Type: "ptr", IsPointer: true}, true
	}
	basic, ok := t.Underlying().(*types.Basic)
	if !ok {
		return kernel.Param{}, false
	}
	switch basic.Kind() {
	case types.UnsafePointer, types.Uintptr:
		return kernel.Param{Name: name, Type: "ptr", IsPointer: true}, true
	}
	ptx, ok := map[types.BasicKind]string{
		types.Bool:    "bool",
		types.Uint8:   "u8",
		types.Int8:    "s8",
		types.Uint16:  "u16",
		types.Int16:   "s16",
		types.Uint32:  "u32",
		types.Int32:   "s32",
		types.Uint64:  "u64",
		types.Int64:   "s64",
		types.Float32: "f32",
		types.Float64: "f64",
	}[basic.Kind()]
	if !ok {
		return kernel.Param{}, false
	}
	return kernel.Param{Name: name, Type: ptx}, true
}

// paramsFromExprs reads a list of cudakernel.Param literals. It reports ok
// only when every parameter is a keyed literal of constants, since a layout
// with a value the analyzer cannot see has no compile-time offsets.
func paramsFromExprs(pass *analysis.Pass, exprs []ast.Expr) (params []kernel.Param, offsets []ast.Expr, ok bool) {
	if len(exprs) == 0 {
		return nil, nil, true
	}
	for _, e := range exprs {
		lit, ok := ast.Unparen(e).(*ast.CompositeLit)
		if !ok {
			return nil, nil, false
		}
		p, off, ok := paramFromLit(pass, lit)
		if !ok {
			return nil, nil, false
		}
		params = append(params, p)
		offsets = append(offsets, off)
	}
	return params, offsets, true
}

func paramFromLit(pass *analysis.Pass, lit *ast.CompositeLit) (p kernel.Param, offset ast.Expr, ok bool) {
	if !isCudakernelType(pass.TypesInfo.TypeOf(lit), "Param") {
		return p, nil, false
	}
	for _, elt := range lit.Elts {
		kv, ok := elt.(*ast.KeyValueExpr)
		if !ok {
			return p, nil, false
		}
		key, ok := kv.Key.(*ast.Ident)
		if !ok {
			return p, nil, false
		}
		tv, ok := pass.TypesInfo.Types[kv.Value]
		if !ok || tv.Value == nil {
			return p, nil, false
		}
		switch key.Name {
		case "Name":
			p.Name = constant.StringVal(tv.Value)
		case "Type":
			p.Type = constant.StringVal(tv.Value)
		case "ByteWidth":
			if p.ByteWidth, ok = constInt(pass, kv.Value); !ok {
				return p, nil, false
			}
		case "Alignment":
			if p.Alignment, ok = constInt(pass, kv.Value); !ok {
				return p, nil, false
			}
		case "IsPointer":
			p.IsPointer = constant.BoolVal(tv.Value)
		case "Offset":
			if p.Offset, ok = constInt(pass, kv.Value); !ok {
				return p, nil, false
			}
			offset = kv.Value
		default:
			return p, nil, false
		}
	}
	return p, offset, true
}

func constInt(pass *analysis.Pass, e ast.Expr) (int, bool) {
	tv, ok := pass.TypesInfo.Types[e]
	if !ok || tv.Value == nil {
		return 0, false
	}
	v, exact := constant.Int64Val(constant.ToInt(tv.Value))
	if !exact {
		return 0, false
	}
	return int(v), true
}

func reportUncheckable(pass *analysis.Pass, pos token.Pos, why string) {
	if reportUnsupported {
		pass.Reportf(pos, "kernel parameter layout not checked: %s", why)
	}
}

func isCudakernelFunc(pass *analysis.Pass, fun ast.Expr, name string) bool {
	var obj types.Object
	switch fun := ast.Unparen(fun).(type) {
	case *ast.SelectorExpr:
		obj = pass.TypesInfo.Uses[fun.Sel]
	case *ast.Ident:
		obj = pass.TypesInfo.Uses[fun]
	default:
		return false
	}
	fn, ok := obj.(*types.Func)
	return ok && fn.Name() == name && fn.Pkg() != nil && isCudakernelPkg(fn.Pkg().Path())
}

func isCudakernelType(t types.Type, name string) bool {
	named, ok := types.Unalias(t).(*types.Named)
	if !ok {
		return false
	}
	obj := named.Obj()
	return obj.Name() == name && obj.Pkg() != nil && isCudakernelPkg(obj.Pkg().Path())
}

func hasMarker(groups ...*ast.CommentGroup) bool {
	for _, g := range groups {
		if g == nil {
			continue
		}
		for _, c := range g.List {
			if strings.TrimPrefix(c.Text, "//") == kernelParamsMarker {
				return true
			}
		}
	}
	return false
}

func fix(msg string, edits ...analysis.TextEdit) []analysis.SuggestedFix {
	return []analysis.SuggestedFix{{Message: msg, TextEdits: edits}}
}

func replace(e ast.Expr, text string) analysis.TextEdit {
	return analysis.TextEdit{Pos: e.Pos(), End: e.End(), NewText: []byte(text)}
}

// appendElt returns the edit that adds the keyed element elt to the end of
// lit, written on one line.
func appendElt(pass *analysis.Pass, lit *ast.CompositeLit, elt string) (analysis.TextEdit, bool) {
	if len(lit.Elts) == 0 {
		return analysis.TextEdit{Pos: lit.Rbrace, End: lit.Rbrace, NewText: []byte(elt)}, true
	}
	tf := pass.Fset.File(lit.Pos())
	if tf == nil || tf.Line(lit.Lbrace) != tf.Line(lit.Rbrace) {
		return analysis.TextEdit{}, false
	}
	last := lit.Elts[len(lit.Elts)-1].End()
	return analysis.TextEdit{Pos: last, End: last, NewText: []byte(", " + elt)}, true
}

// padBefore returns the edit that adds a blank field of n bytes on its own
// line before the closing brace of a struct type at pos, which must start
// its line.
func padBefore(pass *analysis.Pass, pos token.Pos, n int64) (analysis.TextEdit, bool) {
	tf := pass.Fset.File(pos)
	if tf == nil || pass.ReadFile == nil {
		return analysis.TextEdit{}, false
	}
	src, err := pass.ReadFile(tf.Name())
	if err != nil {
		return analysis.TextEdit{}, false
	}
	start := tf.LineStart(tf.Line(pos))
	indent := string(src[tf.Offset(start):tf.Offset(pos)])
	if strings.TrimLeft(indent, " \t") != "" {
		return analysis.TextEdit{}, false
	}
	text := fmt.Sprintf("%s\t_ [%d]byte\n", indent, n)
	return analysis.TextEdit{Pos: start, End: start, NewText: []byte(text)}, true
}
