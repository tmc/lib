package main

import (
	"bytes"
	"encoding/hex"
	"errors"
	"fmt"
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"reflect"
	"strings"

	"golang.org/x/tools/go/analysis"

	"github.com/tmc/lib/nvidia/x/cuda"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
)

var cubinAlignAnalyzer = &analysis.Analyzer{
	Name: "cubinalign",
	Doc:  "check launch pointer arguments against the alignment the kernel's SASS needs",
	Run:  runCubinAlign,
}

// cubinalign follows a launch into the cubin it runs. A struct of kernel
// handles names its cubin with a directive,
//
//	//cuda:cubin align.cubin
//	type kernels struct {
//		Scale4 driver.Function `cuda:"scale4"`
//	}
//
// and a launch through one of its fields,
//
//	cuda.RawKernel(k.Scale4).Grid(g, 1, 1).Block(256, 1, 1).Launch(in.Slice(1, n), out, a, n4)
//
// passes each cuda.Slice argument as one kernel parameter. Where the slice
// starts a constant number of bytes past its allocation and the kernel
// reaches a global access that needs more alignment than that offset has,
// with no branch that keeps a misaligned pointer away (see
// [cudasass.AlignedAccesses]), the launch faults with a misaligned address,
// and cubinalign reports the access.
//
// The cubin may be raw or, with a .hex suffix, hex text. Its SASS is read
// from the file beside it with the .cubin or .cubin.hex suffix replaced by
// .sass, which nvdisasm -hex writes; without that file cubinalign decodes the
// cubin natively (falling back to nvdisasm on unsupported pre-SM90 targets). A
// listing whose encodings differ from the cubin's code is reported as stale.
//
// Allocations are at least 256-byte aligned, and a slice whose origin is not
// visible in the function is taken to start one, so only offsets cubinalign
// can compute are checked.
func runCubinAlign(pass *analysis.Pass) (any, error) {
	refs := make(map[*types.Var]kernelRef)
	for _, f := range pass.Files {
		dir := filepath.Dir(pass.Fset.File(f.Pos()).Name())
		for _, d := range f.Decls {
			gd, ok := d.(*ast.GenDecl)
			if !ok || gd.Tok != token.TYPE {
				continue
			}
			for _, spec := range gd.Specs {
				ts := spec.(*ast.TypeSpec)
				path, pos, ok := cubinDirective(dir, gd.Doc, ts.Doc)
				if !ok {
					continue
				}
				st, ok := ts.Type.(*ast.StructType)
				if !ok {
					continue
				}
				for _, fld := range st.Fields.List {
					for _, name := range fld.Names {
						v, _ := pass.TypesInfo.Defs[name].(*types.Var)
						if v == nil {
							continue
						}
						kn := name.Name
						if fld.Tag != nil {
							if t := reflect.StructTag(strings.Trim(fld.Tag.Value, "`")).Get("cuda"); t != "" {
								kn = t
							}
						}
						refs[v] = kernelRef{cubin: path, kernel: kn, directive: pos}
					}
				}
			}
		}
	}
	if len(refs) == 0 {
		return nil, nil
	}
	cubins := make(map[string]*cubinSASS)
	load := func(r kernelRef) *cubinSASS {
		c, ok := cubins[r.cubin]
		if !ok {
			var err error
			c, err = loadCubinSASS(r.cubin)
			if err != nil {
				pass.Reportf(r.directive, "cubinalign: %v", err)
			}
			cubins[r.cubin] = c
		}
		return c
	}
	for _, f := range pass.Files {
		defs := singleDefs(pass, f)
		ast.Inspect(f, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			ref, ok := launchedKernel(pass, call, refs)
			if !ok {
				return true
			}
			c := load(ref)
			if c == nil {
				return true
			}
			acc, ok := c.accesses[ref.kernel]
			if !ok {
				pass.Reportf(call.Pos(), "cubinalign: kernel %s is not in %s", ref.kernel, filepath.Base(ref.cubin))
				return true
			}
			for i, arg := range call.Args {
				off, ok := sliceOffset(pass, defs, arg)
				if !ok {
					continue
				}
				for _, a := range acc {
					if a.ParamOrdinal != i || a.Guarded || off%int64(a.Width) == 0 {
						continue
					}
					pass.Reportf(arg.Pos(), "cubinalign: %s starts %d bytes into its allocation, but %s needs param %d %d-byte aligned: %s at %s+%#x in %s",
						types.ExprString(arg), off, ref.kernel, i, a.Width, a.Opcode, ref.kernel, a.Address, filepath.Base(ref.cubin))
					break
				}
			}
			return true
		})
	}
	return nil, nil
}

// A kernelRef is a kernel handle field and the cubin its directive names.
type kernelRef struct {
	cubin, kernel string
	directive     token.Pos
}

// cubinDirective returns the cubin a //cuda:cubin directive in either
// comment group names, resolved against dir.
func cubinDirective(dir string, docs ...*ast.CommentGroup) (string, token.Pos, bool) {
	for _, cg := range docs {
		if cg == nil {
			continue
		}
		for _, c := range cg.List {
			rest, ok := strings.CutPrefix(c.Text, "//cuda:cubin ")
			if !ok {
				continue
			}
			fields := strings.Fields(rest)
			if len(fields) == 0 {
				continue
			}
			p := fields[0]
			if !filepath.IsAbs(p) {
				p = filepath.Join(dir, p)
			}
			return p, c.Pos(), true
		}
	}
	return "", token.NoPos, false
}

// A cubinSASS is the aligned accesses of each kernel in one cubin.
type cubinSASS struct {
	accesses map[string][]cudasass.AlignedAccess
}

// readCubin reads a cubin, decoding it if its name ends in .hex.
func readCubin(path string) ([]byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if strings.HasSuffix(path, ".hex") {
		if data, err = hex.DecodeString(strings.TrimSpace(string(data))); err != nil {
			return nil, fmt.Errorf("decode %s: %w", filepath.Base(path), err)
		}
	}
	return data, nil
}

func loadCubinSASS(path string) (*cubinSASS, error) {
	base := filepath.Base(path)
	data, err := readCubin(path)
	if err != nil {
		return nil, err
	}
	ef, err := elfinspect.OpenCubin(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", base, err)
	}
	defer ef.Close()
	ks, err := elfinspect.Kernels(ef)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", base, err)
	}
	var d *cudasass.Disassembly
	listing := strings.TrimSuffix(strings.TrimSuffix(path, ".hex"), ".cubin") + ".sass"
	if text, err := os.ReadFile(listing); err == nil {
		if d, err = cudasass.ParseString(string(text)); err != nil {
			return nil, fmt.Errorf("parse %s: %w", filepath.Base(listing), err)
		}
	} else {
		d, err = cudasass.Native.DisassembleCUBIN(data)
		if errors.Is(err, cuda.ErrUnsupported) {
			d, err = (cudasass.NvdisasmSource{}).DisassembleCUBIN(data)
		}
		if err != nil {
			return nil, fmt.Errorf("disassemble %s: %w (or write %s with nvdisasm -hex)", base, err, filepath.Base(listing))
		}
	}
	c := &cubinSASS{accesses: make(map[string][]cudasass.AlignedAccess)}
	for _, k := range ks {
		fn := d.Function(k.Name)
		if fn == nil {
			return nil, fmt.Errorf("%s has no SASS for kernel %s", filepath.Base(listing), k.Name)
		}
		if err := checkEncodings(ef.Section(".text."+k.Name), fn); err != nil {
			return nil, fmt.Errorf("%s does not match %s: %w", filepath.Base(listing), base, err)
		}
		acc, err := cudasass.AlignedAccesses(fn, k)
		if err != nil {
			return nil, err
		}
		c.accesses[k.Name] = acc
	}
	return c, nil
}

// sectionData is the part of an ELF section checkEncodings reads.
type sectionData interface{ Data() ([]byte, error) }

// checkEncodings reports an instruction whose listed encoding differs from
// the bytes at its address in the kernel's code section. Instructions listed
// without an encoding are not checked.
func checkEncodings(sec sectionData, fn *cudasass.Function) error {
	if sec == nil {
		return fmt.Errorf("no code section for %s", fn.Name)
	}
	code, err := sec.Data()
	if err != nil {
		return err
	}
	for _, in := range fn.Instructions {
		if !in.Encoding.Present() {
			continue
		}
		b := in.Encoding.Bytes()
		if in.Address+16 > uint64(len(code)) || !bytes.Equal(code[in.Address:in.Address+16], b[:]) {
			return fmt.Errorf("%s+%#x: listed %s", fn.Name, in.Address, in.Encoding)
		}
	}
	return nil
}

// launchedKernel reports the kernel a call of Launch on a *cuda.Launcher
// runs, when the launcher chain starts at cuda.RawKernel of a field in refs.
func launchedKernel(pass *analysis.Pass, call *ast.CallExpr, refs map[*types.Var]kernelRef) (kernelRef, bool) {
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok || sel.Sel.Name != "Launch" || !isCudaType(pass.TypesInfo.TypeOf(sel.X), "Launcher") {
		return kernelRef{}, false
	}
	x := sel.X
	for {
		c, ok := ast.Unparen(x).(*ast.CallExpr)
		if !ok {
			return kernelRef{}, false
		}
		switch fn := ast.Unparen(c.Fun).(type) {
		case *ast.SelectorExpr:
			if obj, ok := pass.TypesInfo.Uses[fn.Sel].(*types.Func); ok && obj.Name() == "RawKernel" && isCudaPkg(obj.Pkg()) {
				if len(c.Args) != 1 {
					return kernelRef{}, false
				}
				arg, ok := ast.Unparen(c.Args[0]).(*ast.SelectorExpr)
				if !ok {
					return kernelRef{}, false
				}
				v, _ := pass.TypesInfo.Uses[arg.Sel].(*types.Var)
				ref, ok := refs[v]
				return ref, ok
			}
			if !isCudaType(pass.TypesInfo.TypeOf(fn.X), "Launcher") {
				return kernelRef{}, false
			}
			x = fn.X
		default:
			return kernelRef{}, false
		}
	}
}

// sliceOffset returns how many bytes past the start of its allocation a
// cuda.Slice expression begins, when that is a constant.
func sliceOffset(pass *analysis.Pass, defs map[*types.Var]ast.Expr, e ast.Expr) (int64, bool) {
	e = ast.Unparen(e)
	t := pass.TypesInfo.TypeOf(e)
	if !isCudaType(t, "Slice") {
		return 0, false
	}
	switch e := e.(type) {
	case *ast.Ident:
		v, _ := pass.TypesInfo.Uses[e].(*types.Var)
		if d, ok := defs[v]; ok {
			return sliceOffset(pass, defs, d)
		}
		return 0, true
	case *ast.CallExpr:
		sel, ok := e.Fun.(*ast.SelectorExpr)
		if !ok || sel.Sel.Name != "Slice" || len(e.Args) != 2 {
			return 0, false
		}
		base, ok := sliceOffset(pass, defs, sel.X)
		if !ok {
			return 0, false
		}
		lo := pass.TypesInfo.Types[e.Args[0]].Value
		if lo == nil {
			return 0, false
		}
		n, ok := constant.Int64Val(lo)
		if !ok {
			return 0, false
		}
		elem := t.(*types.Named).TypeArgs().At(0)
		return base + n*pass.TypesSizes.Sizeof(elem), true
	}
	return 0, false
}

// singleDefs maps each local variable assigned exactly once in f, by := or
// var, to its value.
func singleDefs(pass *analysis.Pass, f *ast.File) map[*types.Var]ast.Expr {
	defs := make(map[*types.Var]ast.Expr)
	count := make(map[*types.Var]int)
	note := func(id *ast.Ident, val ast.Expr) {
		v, _ := pass.TypesInfo.ObjectOf(id).(*types.Var)
		if v == nil {
			return
		}
		count[v]++
		defs[v] = val
	}
	ast.Inspect(f, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.AssignStmt:
			for i, l := range n.Lhs {
				id, ok := l.(*ast.Ident)
				if !ok {
					continue
				}
				var val ast.Expr
				if len(n.Rhs) == len(n.Lhs) {
					val = n.Rhs[i]
				}
				note(id, val)
			}
		case *ast.ValueSpec:
			for i, id := range n.Names {
				var val ast.Expr
				if len(n.Values) == len(n.Names) {
					val = n.Values[i]
				}
				note(id, val)
			}
		case *ast.UnaryExpr:
			// &v lets anything write v.
			if id, ok := n.X.(*ast.Ident); ok && n.Op == token.AND {
				if v, _ := pass.TypesInfo.ObjectOf(id).(*types.Var); v != nil {
					count[v] += 2
				}
			}
		}
		return true
	})
	for v, n := range count {
		if n != 1 || defs[v] == nil {
			delete(defs, v)
		}
	}
	return defs
}

func isCudaPkg(p *types.Package) bool {
	return p != nil && p.Path() == "github.com/tmc/lib/nvidia/x/cuda"
}

// isCudaType reports whether t is x/cuda's type name, or a pointer to it.
func isCudaType(t types.Type, name string) bool {
	if p, ok := t.(*types.Pointer); ok {
		t = p.Elem()
	}
	n, ok := t.(*types.Named)
	return ok && n.Obj().Name() == name && isCudaPkg(n.Obj().Pkg())
}
