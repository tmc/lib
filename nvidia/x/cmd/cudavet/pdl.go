package main

import (
	"crypto/sha256"
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacallgraph/launchgo"
	"golang.org/x/tools/go/analysis"
)

var pdlAnalyzer = &analysis.Analyzer{
	Name: "pdl",
	Doc: `check programmatic dependent launch (PDL) kernel synchronization contracts

When a kernel is launched with programmatic stream serialization enabled
(WithProgrammaticStreamSerialization(true), ProgrammaticStreamSerializationAttr(true),
or LaunchAttributeProgrammaticStreamSerialization), the GPU may start it before
the previous kernel in the stream finishes if that predecessor executes
griddepcontrol.launch_dependents. A dependent kernel that reads memory written
by its predecessor without first executing griddepcontrol.wait (or
cudaGridDependencySynchronize) races silently on device memory.

pdl checks:

  - Launch-site contract: a PDL-enabled launch whose target CUDA or PTX kernel
    is statically resolved in the package (from Go string constants/variables,
    //go:embed .cu/.ptx files, or sibling .cu/.ptx files) must contain
    griddepcontrol.wait or cudaGridDependencySynchronize, unless it is a
    primary kernel emitting griddepcontrol.launch_dependents.
  - Kernel-internal safety for resolved CUDA/PTX kernels in the package:
    - inline asm griddepcontrol.wait missing a "memory" clobber;
    - PTX st.global before griddepcontrol.wait.`,
	Run: runPDL,
}

type pdlKernelKind int

const (
	pdlKernelCUDA pdlKernelKind = iota + 1
	pdlKernelPTX
)

// pdlKernel describes the PDL synchronization properties of one CUDA __global__
// or PTX .entry kernel parsed from source.
type pdlKernel struct {
	name            string
	kind            pdlKernelKind
	pos             token.Pos // Go source position (string literal or //go:embed var)
	fromSibling     bool      // true if loaded from a sibling .cu/.ptx file, not Go source
	hasWait         bool
	hasLaunchDeps   bool
	unclobberedWait bool // inline asm griddepcontrol.wait without "memory" clobber
	storeBeforeWait bool // PTX st.global precedes first griddepcontrol.wait
}

func runPDL(pass *analysis.Pass) (any, error) {
	kernels := collectPackageKernels(pass)
	resolved := launchgo.NewResolver(pass.Fset, pass.Files, pass.TypesInfo)

	// Report kernel-internal hazards on kernels declared in Go source or //go:embed.
	reportedKernel := make(map[string]bool)
	for _, k := range kernels {
		if k.fromSibling || !k.pos.IsValid() {
			continue
		}
		key := k.name + ":" + strconv.Itoa(int(k.pos))
		if reportedKernel[key] {
			continue
		}
		reportedKernel[key] = true
		if k.unclobberedWait {
			pass.Reportf(k.pos, "kernel %s uses inline asm griddepcontrol.wait without a memory clobber", k.name)
		}
		if k.storeBeforeWait {
			pass.Reportf(k.pos, "PTX kernel %s executes st.global before griddepcontrol.wait", k.name)
		}
	}

	// Build package-wide kernel name bindings from struct tags and field assignments.
	fieldNames := collectKernelFieldNames(pass)

	// Inspect each function for PDL-enabled launches.
	info := pass.TypesInfo
	type launchSite struct {
		pos    token.Pos
		kernel string
	}
	reported := make(map[launchSite]bool)
	reportMissingWait := func(pos token.Pos, target launchgo.Target, dependencyDestination bool) {
		name := target.Symbol
		if name == "" || target.Kind == "cubin" {
			return
		}
		site := launchSite{pos, name}
		if reported[site] {
			return
		}
		k, ok := pdlTargetKernel(kernels, target)
		if !ok {
			return
		}
		// A trigger-only kernel can be the first launch on a stream. A
		// resolved graph destination has an incoming dependency even if
		// it also triggers its own successors.
		if k.hasWait || k.hasLaunchDeps && !dependencyDestination {
			return
		}
		reported[site] = true
		pass.Reportf(pos, "kernel %s is launched with programmatic stream serialization but lacks griddepcontrol.wait or cudaGridDependencySynchronize", name)
	}

	eachOuterFunc(pass, func(body *ast.BlockStmt) {
		localNames := collectLocalKernelNames(info, body, fieldNames)
		launcherKernels := collectLauncherKernels(info, body, localNames, fieldNames)
		nodeKernels := collectGraphNodeKernels(info, body, localNames, fieldNames, launcherKernels, resolved)
		pdlAttrVars := collectPDLAttrVars(info, body)

		ast.Inspect(body, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.CompositeLit:
				checkOwnerPDLDecl(pass, n, kernels)
				return true
			case *ast.CallExpr:
				fn := callee(info, n)
				if fn == nil {
					return true
				}

				// Spelling 1 & 2: Fluent Launcher/Kernel.WithProgrammaticStreamSerialization(true)
				// or Launcher.WithAttrs(ProgrammaticStreamSerializationAttr(true))
				if isPDLEnableCall(info, n, fn, pdlAttrVars) {
					target, _ := resolved.Resolve(n, n.Pos())
					if target.Symbol == "" {
						target.Symbol = resolveChainKernel(info, n, localNames, fieldNames, launcherKernels)
					}
					reportMissingWait(n.Pos(), target, false)
					return true
				}

				// Spelling 3: driver.Function.LaunchKernelEx / LaunchEx or cuda.Kernel.LaunchEx
				if isLaunchExCall(fn) && len(n.Args) >= 1 {
					if configHasPDL(info, body, n.Args[0], pdlAttrVars) {
						if recv := receiverExpr(n); recv != nil {
							target, _ := resolved.Resolve(recv, n.Pos())
							if target.Symbol == "" {
								target.Symbol = resolveKernelExpr(info, recv, localNames, fieldNames)
							}
							reportMissingWait(n.Pos(), target, false)
						}
					}
					return true
				}

				// Spelling 4: Graph programmatic edges:
				//   g.AddProgrammaticDependency(from, to)
				//   g.AddDependencies(from, to, graph.ProgrammaticEdgeData())
				if methodOf(fn, "x/cuda/graph", "Graph", "AddProgrammaticDependency") && len(n.Args) >= 2 {
					reportMissingWait(n.Pos(), resolveGraphNodeKernel(info, n.Args[1], nodeKernels), true)
					return true
				}
				if methodOf(fn, "x/cuda/graph", "Graph", "AddDependencies") && len(n.Args) >= 3 {
					if hasProgrammaticEdgeArg(info, n.Args[2:]) {
						for _, target := range resolveGraphNodeSliceKernels(info, n.Args[1], nodeKernels) {
							reportMissingWait(n.Pos(), target, true)
						}
					}
					return true
				}
			}
			return true
		})
	})

	// Also check package-level composite literals (e.g. var desc = KernelDesc{...}).
	for _, f := range srcFiles(pass) {
		for _, decl := range f.Decls {
			gd, ok := decl.(*ast.GenDecl)
			if !ok || gd.Tok != token.VAR {
				continue
			}
			ast.Inspect(gd, func(n ast.Node) bool {
				if cl, ok := n.(*ast.CompositeLit); ok {
					checkOwnerPDLDecl(pass, cl, kernels)
				}
				return true
			})
		}
	}

	return nil, nil
}

// collectPackageKernels indexes CUDA __global__ and PTX .entry kernels from
// Go string literals/constants, //go:embed .cu/.ptx files, and sibling .cu/.ptx files.
func collectPackageKernels(pass *analysis.Pass) map[string]pdlKernel {
	out := make(map[string]pdlKernel)
	digests := make(map[string][32]byte)
	ambiguous := make(map[string]bool)
	addKernels := func(src string, pos token.Pos, fromSibling bool) {
		if !strings.Contains(src, "__global__") && !strings.Contains(src, ".entry") {
			return
		}
		sum := sha256.Sum256([]byte(src))
		for _, k := range extractPDLKernels(src) {
			if prior, ok := digests[k.name]; ok && prior != sum {
				ambiguous[k.name] = true
			}
			digests[k.name] = sum
			k.pos = pos
			k.fromSibling = fromSibling
			if existing, exists := out[k.name]; !exists || (existing.fromSibling && !fromSibling) {
				out[k.name] = k
			}
		}
	}

	embedded := make(map[string]bool)
	seenDirs := make(map[string]bool)

	for _, f := range srcFiles(pass) {
		filePos := pass.Fset.File(f.Pos())
		dir := ""
		if filePos != nil {
			dir = filepath.Dir(filePos.Name())
		}

		// 1. Check //go:embed directives on var declarations.
		for _, decl := range f.Decls {
			gd, ok := decl.(*ast.GenDecl)
			if !ok || gd.Tok != token.VAR {
				continue
			}
			for _, spec := range gd.Specs {
				vs, ok := spec.(*ast.ValueSpec)
				if !ok {
					continue
				}
				for _, pattern := range embedPatterns(gd.Doc, vs.Doc) {
					if dir == "" {
						continue
					}
					matches, err := filepath.Glob(filepath.Join(dir, pattern))
					if err != nil {
						continue
					}
					for _, m := range matches {
						ext := strings.ToLower(filepath.Ext(m))
						if ext != ".cu" && ext != ".cuh" && ext != ".ptx" {
							continue
						}
						data, err := os.ReadFile(m)
						if err != nil {
							continue
						}
						embedded[m] = true
						addKernels(string(data), vs.Pos(), false)
					}
				}
			}
		}

		// 2. Scan string constants and string literals in Go source.
		ast.Inspect(f, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.ValueSpec:
				for i, name := range n.Names {
					if obj, ok := pass.TypesInfo.Defs[name].(*types.Const); ok && obj.Val() != nil && obj.Val().Kind() == constant.String {
						addKernels(constant.StringVal(obj.Val()), name.Pos(), false)
						continue
					}
					if i < len(n.Values) {
						if s, ok := constString(pass.TypesInfo, n.Values[i]); ok {
							addKernels(s, n.Values[i].Pos(), false)
						}
					}
				}
			case *ast.BasicLit:
				if n.Kind == token.STRING {
					if s, err := strconv.Unquote(n.Value); err == nil {
						addKernels(s, n.Pos(), false)
					}
				}
			}
			return true
		})

		// 3. Index sibling .cu / .ptx files in the package directory for launch resolution.
		if dir != "" && !seenDirs[dir] {
			seenDirs[dir] = true
			entries, err := os.ReadDir(dir)
			if err != nil {
				continue
			}
			for _, e := range entries {
				if e.IsDir() {
					continue
				}
				ext := strings.ToLower(filepath.Ext(e.Name()))
				if ext != ".cu" && ext != ".ptx" {
					continue
				}
				full := filepath.Join(dir, e.Name())
				if embedded[full] {
					continue
				}
				data, err := os.ReadFile(full)
				if err != nil {
					continue
				}
				addKernels(string(data), f.Package, true)
			}
		}
	}

	for name := range ambiguous {
		delete(out, name)
	}
	return out
}

// embedPatterns returns the file patterns listed in //go:embed directives.
func embedPatterns(docs ...*ast.CommentGroup) []string {
	var patterns []string
	for _, cg := range docs {
		if cg == nil {
			continue
		}
		for _, c := range cg.List {
			rest, ok := strings.CutPrefix(c.Text, "//go:embed ")
			if !ok {
				continue
			}
			for _, field := range strings.Fields(rest) {
				field = strings.TrimPrefix(field, "all:")
				field = strings.Trim(field, `"`+"`")
				if field != "" {
					patterns = append(patterns, field)
				}
			}
		}
	}
	return patterns
}

// collectKernelFieldNames maps struct fields to kernel names from `cuda:"name"`
// tags and single constant mod.Function("name") assignments across the package.
func collectKernelFieldNames(pass *analysis.Pass) map[*types.Var]string {
	fields := make(map[*types.Var]string)
	ambiguous := make(map[*types.Var]bool)

	for _, f := range srcFiles(pass) {
		ast.Inspect(f, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.StructType:
				for _, fld := range n.Fields.List {
					if fld.Tag == nil {
						continue
					}
					tag := reflect.StructTag(strings.Trim(fld.Tag.Value, "`")).Get("cuda")
					if tag == "" {
						continue
					}
					for _, name := range fld.Names {
						if v, ok := pass.TypesInfo.Defs[name].(*types.Var); ok {
							fields[v] = tag
						}
					}
				}
			case *ast.AssignStmt:
				if len(n.Rhs) == 1 {
					if call, ok := n.Rhs[0].(*ast.CallExpr); ok {
						if kname, ok := lookupKernelCallName(pass.TypesInfo, call); ok && len(n.Lhs) >= 1 {
							if fv := fieldVarOf(pass.TypesInfo, n.Lhs[0]); fv != nil {
								if prev, exists := fields[fv]; exists && prev != kname {
									ambiguous[fv] = true
								} else {
									fields[fv] = kname
								}
							}
						}
					}
				}
			}
			return true
		})
	}
	for fv := range ambiguous {
		delete(fields, fv)
	}
	return fields
}

// collectLocalKernelNames maps local kernel handle variables inside body to
// their statically known CUDA/PTX kernel names.
func collectLocalKernelNames(info *types.Info, body *ast.BlockStmt, fieldNames map[*types.Var]string) map[*types.Var]string {
	locals := make(map[*types.Var]string)
	ambiguous := make(map[*types.Var]bool)
	record := func(v *types.Var, name string) {
		if v == nil || name == "" {
			return
		}
		if prev, exists := locals[v]; exists && prev != name {
			ambiguous[v] = true
			return
		}
		locals[v] = name
	}

	ast.Inspect(body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.AssignStmt:
			if len(n.Rhs) == 1 {
				if call, ok := n.Rhs[0].(*ast.CallExpr); ok {
					if kname, ok := lookupKernelCallName(info, call); ok && len(n.Lhs) >= 1 {
						record(objOf(info, n.Lhs[0]), kname)
						return true
					}
				}
			}
			if len(n.Lhs) == len(n.Rhs) {
				for i, lhs := range n.Lhs {
					v := objOf(info, lhs)
					if v == nil {
						continue
					}
					if name := resolveKernelExpr(info, n.Rhs[i], locals, fieldNames); name != "" {
						record(v, name)
					}
				}
			}
		case *ast.ValueSpec:
			if len(n.Names) == len(n.Values) {
				for i, name := range n.Names {
					v, _ := info.Defs[name].(*types.Var)
					if kname := resolveKernelExpr(info, n.Values[i], locals, fieldNames); kname != "" {
						record(v, kname)
					}
				}
			}
		}
		return true
	})

	for v := range ambiguous {
		delete(locals, v)
	}
	return locals
}

// collectLauncherKernels tracks which kernel each local *cuda.Launcher
// variable in body targets.
func collectLauncherKernels(info *types.Info, body *ast.BlockStmt, localNames, fieldNames map[*types.Var]string) map[*types.Var]string {
	kernels := make(map[*types.Var]string)
	ast.Inspect(body, func(n ast.Node) bool {
		as, ok := n.(*ast.AssignStmt)
		if !ok || len(as.Lhs) != len(as.Rhs) {
			return true
		}
		for i, lhs := range as.Lhs {
			v := objOf(info, lhs)
			if v == nil {
				continue
			}
			if kname := resolveChainKernel(info, as.Rhs[i], localNames, fieldNames, kernels); kname != "" {
				kernels[v] = kname
			}
		}
		return true
	})
	return kernels
}

// collectGraphNodeKernels maps local *graph.Node variables created via
// g.AddLauncher(l, ...) to their resolved kernel names.
func collectGraphNodeKernels(info *types.Info, body *ast.BlockStmt, localNames, fieldNames, launcherKernels map[*types.Var]string, resolved *launchgo.Resolver) map[*types.Var]launchgo.Target {
	nodes := make(map[*types.Var]launchgo.Target)
	ast.Inspect(body, func(n ast.Node) bool {
		as, ok := n.(*ast.AssignStmt)
		if !ok || len(as.Rhs) != 1 || len(as.Lhs) < 1 {
			return true
		}
		call, ok := ast.Unparen(as.Rhs[0]).(*ast.CallExpr)
		if !ok || len(call.Args) < 1 {
			return true
		}
		fn := callee(info, call)
		if !methodOf(fn, "x/cuda/graph", "Graph", "AddLauncher") {
			return true
		}
		target, _ := resolved.Resolve(call.Args[0], call.Pos())
		if target.Symbol == "" {
			target.Symbol = resolveChainKernel(info, call.Args[0], localNames, fieldNames, launcherKernels)
		}
		if v := objOf(info, as.Lhs[0]); v != nil && target.Symbol != "" {
			nodes[v] = target
		}
		return true
	})
	return nodes
}

func resolveGraphNodeKernel(info *types.Info, e ast.Expr, nodeKernels map[*types.Var]launchgo.Target) launchgo.Target {
	if v := objOf(info, e); v != nil {
		return nodeKernels[v]
	}
	return launchgo.Target{}
}

func resolveGraphNodeSliceKernels(info *types.Info, e ast.Expr, nodeKernels map[*types.Var]launchgo.Target) []launchgo.Target {
	cl, ok := ast.Unparen(e).(*ast.CompositeLit)
	if !ok {
		return nil
	}
	var out []launchgo.Target
	for _, elt := range cl.Elts {
		if target := resolveGraphNodeKernel(info, elt, nodeKernels); target.Symbol != "" {
			out = append(out, target)
		}
	}
	return out
}

func hasProgrammaticEdgeArg(info *types.Info, args []ast.Expr) bool {
	for _, arg := range args {
		if call, ok := ast.Unparen(arg).(*ast.CallExpr); ok {
			if fn := callee(info, call); fn != nil && inPkg(fn.Pkg(), "x/cuda/graph") && fn.Name() == "ProgrammaticEdgeData" {
				return true
			}
		}
	}
	return false
}

// checkOwnerPDLDecl verifies owner-declared PDL booleans on struct literals
// (such as mega.KernelDesc{Name: "foo", HasWait: true, HasLaunchDependents: true})
// against the statically resolved CUDA/PTX kernel source when present in the package.
func checkOwnerPDLDecl(pass *analysis.Pass, cl *ast.CompositeLit, kernels map[string]pdlKernel) {
	info := pass.TypesInfo
	var (
		kernelName   string
		hasWait      bool
		hasWaitPos   token.Pos
		hasLaunch    bool
		hasLaunchPos token.Pos
	)
	for _, elt := range cl.Elts {
		kv, ok := elt.(*ast.KeyValueExpr)
		if !ok {
			continue
		}
		id, ok := kv.Key.(*ast.Ident)
		if !ok {
			continue
		}
		switch id.Name {
		case "Name":
			if s, ok := constString(info, kv.Value); ok {
				kernelName = s
			}
		case "HasWait":
			if isConstTrue(info, kv.Value) {
				hasWait = true
				hasWaitPos = kv.Pos()
			}
		case "HasLaunchDependents":
			if isConstTrue(info, kv.Value) {
				hasLaunch = true
				hasLaunchPos = kv.Pos()
			}
		}
	}
	if kernelName == "" || (!hasWait && !hasLaunch) {
		return
	}
	k, ok := kernels[kernelName]
	if !ok {
		return
	}
	if hasWait && !k.hasWait {
		pass.Reportf(hasWaitPos, "owner declaration for kernel %s sets HasWait=true but kernel lacks griddepcontrol.wait or cudaGridDependencySynchronize", kernelName)
	}
	if hasLaunch && !k.hasLaunchDeps {
		pass.Reportf(hasLaunchPos, "owner declaration for kernel %s sets HasLaunchDependents=true but kernel lacks griddepcontrol.launch_dependents or cudaTriggerProgrammaticLaunchCompletion", kernelName)
	}
}

// collectPDLAttrVars returns local variables in body that hold a PDL-enabled
// LaunchAttribute or slice of LaunchAttributes.
func collectPDLAttrVars(info *types.Info, body *ast.BlockStmt) map[*types.Var]bool {
	vars := make(map[*types.Var]bool)
	// Pass 1: find LaunchAttribute variables whose Id is set to
	// LaunchAttributeProgrammaticStreamSerialization and Allowed set to non-zero.
	hasPDLId := make(map[*types.Var]bool)
	hasNonZeroAllowed := make(map[*types.Var]bool)

	ast.Inspect(body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.AssignStmt:
			if len(n.Lhs) != len(n.Rhs) {
				return true
			}
			for i, lhs := range n.Lhs {
				rhs := n.Rhs[i]
				if v := objOf(info, lhs); v != nil {
					if exprIsPDLAttr(info, rhs, vars) {
						vars[v] = true
					}
					if isPDLAttrLiteral(info, rhs) {
						hasPDLId[v] = true
					}
				}
				// attr.Id = driver.LaunchAttributeProgrammaticStreamSerialization
				if sel, ok := ast.Unparen(lhs).(*ast.SelectorExpr); ok && sel.Sel.Name == "Id" {
					if v := objOf(info, sel.X); v != nil && isPDLAttrID(info, rhs) {
						hasPDLId[v] = true
					}
				}
				// *attr.Value.ProgrammaticStreamSerializationAllowed() = 1
				if star, ok := ast.Unparen(lhs).(*ast.StarExpr); ok {
					if call, ok := ast.Unparen(star.X).(*ast.CallExpr); ok {
						if fn := callee(info, call); fn != nil && fn.Name() == "ProgrammaticStreamSerializationAllowed" {
							if val, ok := intConst(info, rhs); ok && val != 0 {
								if root := pdlRootVar(info, receiverExpr(call)); root != nil {
									hasNonZeroAllowed[root] = true
								}
							}
						}
					}
				}
			}
		case *ast.ValueSpec:
			if len(n.Names) == len(n.Values) {
				for i, name := range n.Names {
					v, _ := info.Defs[name].(*types.Var)
					if v == nil {
						continue
					}
					if exprIsPDLAttr(info, n.Values[i], vars) {
						vars[v] = true
					}
					if isPDLAttrLiteral(info, n.Values[i]) {
						hasPDLId[v] = true
					}
				}
			}
		}
		return true
	})

	for v := range hasPDLId {
		if hasNonZeroAllowed[v] {
			vars[v] = true
		}
	}

	// Pass 2: propagate into []driver.LaunchAttribute slices constructed from those vars.
	ast.Inspect(body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.AssignStmt:
			if len(n.Lhs) == len(n.Rhs) {
				for i, lhs := range n.Lhs {
					if v := objOf(info, lhs); v != nil && exprIsPDLAttr(info, n.Rhs[i], vars) {
						vars[v] = true
					}
				}
			}
		case *ast.ValueSpec:
			if len(n.Names) == len(n.Values) {
				for i, name := range n.Names {
					if v, ok := info.Defs[name].(*types.Var); ok && exprIsPDLAttr(info, n.Values[i], vars) {
						vars[v] = true
					}
				}
			}
		}
		return true
	})

	return vars
}

func pdlRootVar(info *types.Info, e ast.Expr) *types.Var {
	for e != nil {
		e = ast.Unparen(e)
		switch x := e.(type) {
		case *ast.Ident:
			v, _ := info.ObjectOf(x).(*types.Var)
			return v
		case *ast.SelectorExpr:
			e = x.X
		case *ast.IndexExpr:
			e = x.X
		default:
			return nil
		}
	}
	return nil
}

func isPDLAttrID(info *types.Info, e ast.Expr) bool {
	e = ast.Unparen(e)
	var name string
	switch x := e.(type) {
	case *ast.SelectorExpr:
		name = x.Sel.Name
	case *ast.Ident:
		name = x.Name
	default:
		return false
	}
	return name == "LaunchAttributeProgrammaticStreamSerialization" ||
		name == "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION"
}

func isPDLAttrLiteral(info *types.Info, e ast.Expr) bool {
	cl, ok := ast.Unparen(e).(*ast.CompositeLit)
	if !ok {
		return false
	}
	for _, elt := range cl.Elts {
		if kv, ok := elt.(*ast.KeyValueExpr); ok {
			if id, ok := kv.Key.(*ast.Ident); ok && id.Name == "Id" && isPDLAttrID(info, kv.Value) {
				return true
			}
		}
	}
	return false
}

func exprIsPDLAttr(info *types.Info, e ast.Expr, pdlVars map[*types.Var]bool) bool {
	e = ast.Unparen(e)
	switch x := e.(type) {
	case *ast.Ident:
		if v, ok := info.ObjectOf(x).(*types.Var); ok && pdlVars[v] {
			return true
		}
	case *ast.CallExpr:
		fn := callee(info, x)
		if fn != nil && fn.Name() == "ProgrammaticStreamSerializationAttr" && len(x.Args) == 1 {
			return isConstTrue(info, x.Args[0])
		}
	case *ast.CompositeLit:
		for _, elt := range x.Elts {
			if exprIsPDLAttr(info, elt, pdlVars) {
				return true
			}
		}
	}
	return false
}

func isConstTrue(info *types.Info, e ast.Expr) bool {
	tv, ok := info.Types[e]
	return ok && tv.Value != nil && tv.Value.Kind() == constant.Bool && constant.BoolVal(tv.Value)
}

func isPDLEnableCall(info *types.Info, call *ast.CallExpr, fn *types.Func, pdlAttrVars map[*types.Var]bool) bool {
	if fn == nil {
		return false
	}
	if (methodOf(fn, "x/cuda", "Launcher", "WithProgrammaticStreamSerialization") ||
		methodOf(fn, "x/cuda", "Kernel", "WithProgrammaticStreamSerialization")) && len(call.Args) == 1 {
		return isConstTrue(info, call.Args[0])
	}
	if methodOf(fn, "x/cuda", "Launcher", "WithAttrs") {
		for _, arg := range call.Args {
			if exprIsPDLAttr(info, arg, pdlAttrVars) {
				return true
			}
		}
	}
	return false
}

func isLaunchExCall(fn *types.Func) bool {
	if fn == nil {
		return false
	}
	return methodOf(fn, "driver", "Function", "LaunchKernelEx") ||
		methodOf(fn, "driver", "Function", "LaunchEx") ||
		methodOf(fn, "x/cuda", "Kernel", "LaunchEx")
}

func configHasPDL(info *types.Info, body *ast.BlockStmt, cfgExpr ast.Expr, pdlAttrVars map[*types.Var]bool) bool {
	checkLit := func(e ast.Expr) bool {
		e = ast.Unparen(e)
		if u, ok := e.(*ast.UnaryExpr); ok && u.Op == token.AND {
			e = ast.Unparen(u.X)
		}
		cl, ok := e.(*ast.CompositeLit)
		if !ok {
			return false
		}
		for _, elt := range cl.Elts {
			kv, ok := elt.(*ast.KeyValueExpr)
			if !ok {
				continue
			}
			if id, ok := kv.Key.(*ast.Ident); ok && id.Name == "Attrs" {
				if exprIsPDLAttr(info, kv.Value, pdlAttrVars) {
					return true
				}
			}
		}
		return false
	}
	if checkLit(cfgExpr) {
		return true
	}
	// Follow single-def local *driver.LaunchConfig / driver.LaunchConfig variable.
	v := objOf(info, stripAddr(cfgExpr))
	if v == nil {
		return false
	}
	defs := assignments(info, body)
	for _, d := range defs[v] {
		if d != nil && checkLit(d) {
			return true
		}
	}
	// Also check cfg.Attrs = ...
	found := false
	inspectShallow(body, func(n ast.Node) bool {
		as, ok := n.(*ast.AssignStmt)
		if !ok || len(as.Lhs) != len(as.Rhs) {
			return true
		}
		for i, lhs := range as.Lhs {
			if sel, ok := ast.Unparen(lhs).(*ast.SelectorExpr); ok && sel.Sel.Name == "Attrs" {
				if objOf(info, sel.X) == v && exprIsPDLAttr(info, as.Rhs[i], pdlAttrVars) {
					found = true
				}
			}
		}
		return !found
	})
	return found
}

func stripAddr(e ast.Expr) ast.Expr {
	e = ast.Unparen(e)
	if u, ok := e.(*ast.UnaryExpr); ok && u.Op == token.AND {
		return ast.Unparen(u.X)
	}
	return e
}

func resolveChainKernel(info *types.Info, e ast.Expr, localNames, fieldNames, launcherKernels map[*types.Var]string) string {
	for e != nil {
		e = ast.Unparen(e)
		switch x := e.(type) {
		case *ast.CallExpr:
			fn := callee(info, x)
			if fn != nil {
				if (inPkg(fn.Pkg(), "x/cuda") && (fn.Name() == "RawKernel" || fn.Name() == "OwnedKernel")) && len(x.Args) == 1 {
					return resolveKernelExpr(info, x.Args[0], localNames, fieldNames)
				}
				if methodOf(fn, "x/cuda", "Kernel", "WithProgrammaticStreamSerialization") {
					if recv := receiverExpr(x); recv != nil {
						return resolveKernelExpr(info, recv, localNames, fieldNames)
					}
				}
			}
			e = receiverExpr(x)
		case *ast.Ident:
			if v, ok := info.ObjectOf(x).(*types.Var); ok {
				if name := launcherKernels[v]; name != "" {
					return name
				}
				return localNames[v]
			}
			return ""
		default:
			return ""
		}
	}
	return ""
}

func resolveKernelExpr(info *types.Info, e ast.Expr, localNames, fieldNames map[*types.Var]string) string {
	e = ast.Unparen(e)
	switch x := e.(type) {
	case *ast.Ident:
		if v, ok := info.ObjectOf(x).(*types.Var); ok {
			return localNames[v]
		}
	case *ast.SelectorExpr:
		if fv := fieldVarOf(info, x); fv != nil {
			return fieldNames[fv]
		}
	case *ast.CallExpr:
		if name, ok := lookupKernelCallName(info, x); ok {
			return name
		}
	}
	return ""
}

func fieldVarOf(info *types.Info, e ast.Expr) *types.Var {
	sel, ok := ast.Unparen(e).(*ast.SelectorExpr)
	if !ok {
		return nil
	}
	s, ok := info.Selections[sel]
	if !ok || s.Kind() != types.FieldVal {
		return nil
	}
	v, _ := s.Obj().(*types.Var)
	return v
}

// lookupKernelCallName extracts the constant kernel name from a module lookup
// call such as mod.Function("name"), mod.Kernel("name"), or GetFunction("name").
func lookupKernelCallName(info *types.Info, call *ast.CallExpr) (string, bool) {
	fn := callee(info, call)
	if fn == nil || len(call.Args) != 1 {
		return "", false
	}
	if methodOf(fn, "driver", "Module", "Function") ||
		methodOf(fn, "x/cuda", "Module", "Function") ||
		methodOf(fn, "driver", "Library", "Kernel") {
		return constString(info, call.Args[0])
	}
	return "", false
}

// --- CUDA C++ and PTX kernel parser ---

var (
	cudaWaitRE       = regexp.MustCompile(`\b(?:cudaGridDependencySynchronize|griddepcontrol\.wait)\b`)
	cudaLaunchDepsRE = regexp.MustCompile(`\b(?:cudaTriggerProgrammaticLaunchCompletion|griddepcontrol\.launch_dependents)\b`)
	ptxWaitRE        = regexp.MustCompile(`\bgriddepcontrol\.wait\b`)
	ptxLaunchDepsRE  = regexp.MustCompile(`\bgriddepcontrol\.launch_dependents\b`)
	ptxGlobalStoreRE = regexp.MustCompile(`\bst\.global(?:\.[a-zA-Z0-9_]+)*\b`)
	defineMacroRE    = regexp.MustCompile(`(?m)^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(?:\([^)]*\))?[ \t]+(.*)$`)
	inlineAsmRE      = regexp.MustCompile(`\b(?:__asm__|asm)\s*(?:volatile\s*)?\(`)
)

type deviceHelperInfo struct {
	body            string
	hasWait         bool
	hasLaunchDeps   bool
	unclobberedWait bool
}

// extractPDLKernels parses CUDA __global__ and PTX .entry kernels from src
// and summarizes their PDL synchronization properties.
func extractPDLKernels(src string) []pdlKernel {
	clean := stripCComments(src)
	var out []pdlKernel

	if strings.Contains(clean, "__global__") {
		out = append(out, extractCUDAKernels(clean)...)
	}
	if strings.Contains(clean, ".entry") {
		out = append(out, extractPTXKernels(clean)...)
	}
	return out
}

func extractCUDAKernels(clean string) []pdlKernel {
	// 1. Collect #define macros that emit PDL instructions.
	waitHelpers := make(map[string]bool)
	launchHelpers := make(map[string]bool)
	unclobberedHelpers := make(map[string]bool)

	for _, m := range defineMacroRE.FindAllStringSubmatch(clean, -1) {
		name, body := m[1], m[2]
		if cudaWaitRE.MatchString(body) {
			waitHelpers[name] = true
		}
		if cudaLaunchDepsRE.MatchString(body) {
			launchHelpers[name] = true
		}
		if hasUnclobberedWaitAsm(body) {
			unclobberedHelpers[name] = true
		}
	}

	// 2. Collect __device__ helper functions and propagate PDL helpers transitively.
	helpers := make(map[string]*deviceHelperInfo)
	for _, fn := range scanAnnotatedFunctions(clean, "__device__") {
		h := &deviceHelperInfo{
			body:            fn.body,
			hasWait:         cudaWaitRE.MatchString(fn.body),
			hasLaunchDeps:   cudaLaunchDepsRE.MatchString(fn.body),
			unclobberedWait: hasUnclobberedWaitAsm(fn.body),
		}
		helpers[fn.name] = h
		if h.hasWait {
			waitHelpers[fn.name] = true
		}
		if h.hasLaunchDeps {
			launchHelpers[fn.name] = true
		}
		if h.unclobberedWait {
			unclobberedHelpers[fn.name] = true
		}
	}
	for changed := true; changed; {
		changed = false
		for name, h := range helpers {
			if !h.hasWait && callsAnyHelper(h.body, waitHelpers) {
				h.hasWait = true
				waitHelpers[name] = true
				changed = true
			}
			if !h.hasLaunchDeps && callsAnyHelper(h.body, launchHelpers) {
				h.hasLaunchDeps = true
				launchHelpers[name] = true
				changed = true
			}
			if !h.unclobberedWait && callsAnyHelper(h.body, unclobberedHelpers) {
				h.unclobberedWait = true
				unclobberedHelpers[name] = true
				changed = true
			}
		}
	}

	// 3. Extract __global__ kernels.
	var out []pdlKernel
	for _, fn := range scanAnnotatedFunctions(clean, "__global__") {
		waitIdx := firstMatchIndex(fn.body, cudaWaitRE, waitHelpers)
		launchIdx := firstMatchIndex(fn.body, cudaLaunchDepsRE, launchHelpers)
		k := pdlKernel{
			name:            fn.name,
			kind:            pdlKernelCUDA,
			hasWait:         waitIdx >= 0,
			hasLaunchDeps:   launchIdx >= 0,
			unclobberedWait: hasUnclobberedWaitAsm(fn.body) || callsAnyHelper(fn.body, unclobberedHelpers),
		}
		out = append(out, k)
	}
	return out
}

func extractPTXKernels(clean string) []pdlKernel {
	var out []pdlKernel
	n := len(clean)
	inStr := false
	for i := 0; i < n; i++ {
		if clean[i] == '"' && (i == 0 || clean[i-1] != '\\') {
			inStr = !inStr
			continue
		}
		if inStr {
			continue
		}
		if !strings.HasPrefix(clean[i:], ".entry") {
			continue
		}
		if i > 0 && isIdentChar(clean[i-1]) {
			continue
		}
		j := i + len(".entry")
		if j < n && isIdentChar(clean[j]) {
			continue
		}
		// Skip whitespace to read kernel name.
		for j < n && isSpace(clean[j]) {
			j++
		}
		nameStart := j
		for j < n && isPTXIdentChar(clean[j]) {
			j++
		}
		name := clean[nameStart:j]
		if name == "" {
			continue
		}
		// Advance to opening '{', skipping forward declarations ending with ';'.
		braceIdx := -1
		for k := j; k < n; k++ {
			if clean[k] == '{' {
				braceIdx = k
				break
			}
			if clean[k] == ';' {
				break
			}
		}
		if braceIdx < 0 {
			continue
		}
		endBrace := matchBrace(clean, braceIdx)
		if endBrace < 0 {
			continue
		}
		body := clean[braceIdx+1 : endBrace]
		waitLoc := ptxWaitRE.FindStringIndex(body)
		launchLoc := ptxLaunchDepsRE.FindStringIndex(body)
		storeLoc := ptxGlobalStoreRE.FindStringIndex(body)

		hasWait := waitLoc != nil
		hasLaunch := launchLoc != nil
		k := pdlKernel{
			name:            name,
			kind:            pdlKernelPTX,
			hasWait:         hasWait,
			hasLaunchDeps:   hasLaunch,
			storeBeforeWait: hasWait && storeLoc != nil && storeLoc[0] < waitLoc[0],
		}
		out = append(out, k)
		i = endBrace
	}
	return out
}

type scannedFunc struct {
	name string
	body string
}

// scanAnnotatedFunctions finds CUDA functions annotated with keyword (such as
// "__global__" or "__device__") and returns their names and brace-balanced bodies.
func scanAnnotatedFunctions(clean, keyword string) []scannedFunc {
	var out []scannedFunc
	n := len(clean)
	inStr := false
	for i := 0; i < n; i++ {
		if clean[i] == '"' && (i == 0 || clean[i-1] != '\\') {
			inStr = !inStr
			continue
		}
		if inStr {
			continue
		}
		if !strings.HasPrefix(clean[i:], keyword) {
			continue
		}
		if (i > 0 && isIdentChar(clean[i-1])) || (i+len(keyword) < n && isIdentChar(clean[i+len(keyword)])) {
			continue
		}
		// If scanning for __device__, skip __global__ functions that also carry __device__.
		after := i + len(keyword)
		braceIdx := -1
		for k := after; k < n; k++ {
			if clean[k] == '{' {
				braceIdx = k
				break
			}
			if clean[k] == ';' {
				break
			}
		}
		if braceIdx < 0 {
			i = after
			continue
		}
		header := clean[after:braceIdx]
		if keyword == "__device__" && strings.Contains(header, "__global__") {
			i = after
			continue
		}
		name := extractCUDAFuncName(header)
		endBrace := matchBrace(clean, braceIdx)
		if name == "" || endBrace < 0 {
			i = after
			continue
		}
		out = append(out, scannedFunc{
			name: name,
			body: clean[braceIdx+1 : endBrace],
		})
		i = endBrace
	}
	return out
}

// extractCUDAFuncName extracts the function name from the signature text
// between __global__/__device__ and '{'.
func extractCUDAFuncName(header string) string {
	n := len(header)
	for i := 0; i < n; {
		if !isIdentStart(header[i]) {
			i++
			continue
		}
		start := i
		for i < n && isIdentChar(header[i]) {
			i++
		}
		ident := header[start:i]
		// Skip whitespace and check if followed by '('.
		j := i
		for j < n && isSpace(header[j]) {
			j++
		}
		// Handle template instantiation/declaration or attribute qualifiers.
		if j < n && header[j] == '(' {
			switch ident {
			case "__launch_bounds__", "__cluster_dims__", "__maxnreg__", "__attribute__", "decltype", "alignas":
				// Skip balanced (...) for qualifier.
				if end := matchParen(header, j); end >= 0 {
					i = end + 1
					continue
				}
			}
			return ident
		}
	}
	return ""
}

// hasUnclobberedWaitAsm reports whether body contains an inline asm statement
// executing griddepcontrol.wait without a "memory" clobber.
func hasUnclobberedWaitAsm(body string) bool {
	locs := inlineAsmRE.FindAllStringIndex(body, -1)
	for _, loc := range locs {
		openParen := loc[1] - 1
		closeParen := matchParen(body, openParen)
		if closeParen < 0 {
			continue
		}
		asmArgs := body[openParen+1 : closeParen]
		if !strings.Contains(asmArgs, "griddepcontrol.wait") {
			continue
		}
		if !strings.Contains(asmArgs, `"memory"`) {
			return true
		}
	}
	return false
}

func callsAnyHelper(body string, helpers map[string]bool) bool {
	for name := range helpers {
		if idx := findIdentCall(body, name); idx >= 0 {
			return true
		}
	}
	return false
}

func firstMatchIndex(body string, directRE *regexp.Regexp, helpers map[string]bool) int {
	best := -1
	if loc := directRE.FindStringIndex(body); loc != nil {
		best = loc[0]
	}
	for name := range helpers {
		if idx := findIdentCall(body, name); idx >= 0 && (best < 0 || idx < best) {
			best = idx
		}
	}
	return best
}

// findIdentCall returns the index of a standalone identifier occurrence of name
// in body (outside string literals), or -1.
func findIdentCall(body, name string) int {
	n := len(body)
	m := len(name)
	inStr := false
	for i := 0; i+m <= n; i++ {
		if body[i] == '"' && (i == 0 || body[i-1] != '\\') {
			inStr = !inStr
			continue
		}
		if inStr {
			continue
		}
		if body[i:i+m] == name {
			leftOK := i == 0 || !isIdentChar(body[i-1])
			rightOK := i+m == n || !isIdentChar(body[i+m])
			if leftOK && rightOK {
				return i
			}
		}
	}
	return -1
}

// stripCComments removes // and /* */ comments while preserving string and
// character literals (so inline PTX strings remain intact).
func stripCComments(src string) string {
	var b strings.Builder
	b.Grow(len(src))
	n := len(src)
	for i := 0; i < n; {
		c := src[i]
		if c == '"' || c == '\'' {
			quote := c
			b.WriteByte(c)
			i++
			for i < n {
				ch := src[i]
				b.WriteByte(ch)
				i++
				if ch == '\\' && i < n {
					b.WriteByte(src[i])
					i++
					continue
				}
				if ch == quote {
					break
				}
			}
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '/' {
			i += 2
			for i < n && src[i] != '\n' {
				i++
			}
			continue
		}
		if c == '/' && i+1 < n && src[i+1] == '*' {
			i += 2
			for i+1 < n && !(src[i] == '*' && src[i+1] == '/') {
				if src[i] == '\n' {
					b.WriteByte('\n')
				}
				i++
			}
			if i+1 < n {
				i += 2
			}
			continue
		}
		b.WriteByte(c)
		i++
	}
	return b.String()
}

func matchBrace(s string, open int) int {
	return matchDelim(s, open, '{', '}')
}

func matchParen(s string, open int) int {
	return matchDelim(s, open, '(', ')')
}

func matchDelim(s string, open int, l, r byte) int {
	depth := 0
	inStr := false
	for i := open; i < len(s); i++ {
		c := s[i]
		if c == '"' && (i == 0 || s[i-1] != '\\') {
			inStr = !inStr
			continue
		}
		if inStr {
			continue
		}
		switch c {
		case l:
			depth++
		case r:
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

func isSpace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\n' || c == '\r'
}

func isIdentStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

func isIdentChar(c byte) bool {
	return isIdentStart(c) || (c >= '0' && c <= '9')
}

func isPTXIdentChar(c byte) bool {
	return isIdentChar(c) || c == '$' || c == '%'
}

// pdlTargetKernel selects an exact constant NVRTC source when the launcher
// establishes one. The older package-source policy remains useful for
// tagged bindings and module values supplied by a caller.
func pdlTargetKernel(kernels map[string]pdlKernel, target launchgo.Target) (pdlKernel, bool) {
	if target.Kind != "cuda" {
		k, ok := kernels[target.Symbol]
		return k, ok
	}
	var found pdlKernel
	count := 0
	for _, k := range extractPDLKernels(target.Source) {
		if k.name == target.Symbol {
			found, count = k, count+1
		}
	}
	return found, count == 1
}
