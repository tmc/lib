package main

import (
	"go/ast"
	"go/token"
	"go/types"
	"regexp"
	"strings"

	"golang.org/x/tools/go/analysis"
)

var gridZeroAnalyzer = &analysis.Analyzer{
	Name: "gridzero",
	Doc: `check that a grid sized from a problem extent is not launched empty

A grid dimension computed as a ceiling division of an extent, such as
driver.GridFor(n, 256) or (n+255)/256, is zero when the extent is zero, and
a launch with a zero grid dimension fails. gridzero reports such a launch
when no earlier comparison in the function tests the extent, or the
dimension itself, against 0 or 1. Return early when the extent is zero.`,
	Run: runGridZero,
}

var gridYZAnalyzer = &analysis.Analyzer{
	Name: "gridyz",
	Doc: `check that a computed grid Y or Z dimension is bounded

Grid dimensions Y and Z are limited to 65535 blocks. gridyz reports a
launch whose Y or Z grid dimension is computed from a problem extent, such
as a batch or head count, when no earlier comparison in the function bounds
a value it is computed from by a constant of at least 65535. Larger values
make the launch fail. A coordinate forwarded from the caller's grid, such
as grid[1] or cfg.Grid.Y, is the caller's to bound and is not reported.`,
	Run: runGridYZ,
}

// maxGridYZ is the limit on grid dimensions Y and Z.
// CUDA Programming Guide, Features and Technical Specifications.
const maxGridYZ = 65535

// gridDim is one dimension of a launch grid.
type gridDim struct {
	axis int      // 0, 1 or 2 for X, Y or Z
	raw  ast.Expr // the dimension as written
	expr ast.Expr // the dimension, through one local definition
	at   token.Pos
}

// gridDims returns the grid dimensions given to driver.Dims, a Dim3
// literal or driver.GridFor in body, as gridtrunc finds them.
func gridDims(info *types.Info, body *ast.BlockStmt) []gridDim {
	defs := assignments(info, body)
	resolve := func(e ast.Expr) ast.Expr {
		e = unconvert(info, e)
		if id, ok := e.(*ast.Ident); ok {
			v, _ := info.Uses[id].(*types.Var)
			if d := defs[v]; len(d) == 1 && d[0] != nil {
				return unconvert(info, d[0])
			}
		}
		return e
	}
	var out []gridDim
	inspectShallow(body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.CallExpr:
			switch calleeIn(info, n, "driver") {
			case "Dims":
				if len(n.Args) != 3 || !isGridArg(info, body, n) {
					return true
				}
				for i, a := range n.Args {
					out = append(out, gridDim{i, a, resolve(a), n.Pos()})
				}
			case "GridFor":
				if isGridArg(info, body, n) {
					out = append(out, gridDim{0, n, n, n.Pos()})
				}
			}
		case *ast.CompositeLit:
			if !isNamed(info.TypeOf(n), "driver", "Dim3") || !isGridArg(info, body, n) {
				return true
			}
			for i, e := range n.Elts {
				if kv, ok := e.(*ast.KeyValueExpr); ok {
					i = int(kv.Key.(*ast.Ident).Name[0] - 'X')
					e = kv.Value
				}
				out = append(out, gridDim{i, e, resolve(e), n.Pos()})
			}
		}
		return true
	})
	return out
}

var ceilDivName = regexp.MustCompile(`(?i)^(gridfor|(c|ceil)_?div.*|div_?up|div_?round_?up|round_?up_?div)$`)

// ceilExtent returns the extent a ceiling division e divides, if e is one:
// a call such as GridFor(n, b) or ceilDiv(n, b), or (n+b-1)/b.
func ceilExtent(info *types.Info, e ast.Expr) ast.Expr {
	switch e := unconvert(info, e).(type) {
	case *ast.CallExpr:
		var name string
		switch f := ast.Unparen(e.Fun).(type) {
		case *ast.Ident:
			name = f.Name
		case *ast.SelectorExpr:
			name = f.Sel.Name
		}
		if ceilDivName.MatchString(name) && len(e.Args) == 2 {
			return unconvert(info, e.Args[0])
		}
	case *ast.BinaryExpr:
		if e.Op != token.QUO {
			return nil
		}
		sum, ok := unconvert(info, e.X).(*ast.BinaryExpr)
		if !ok || sum.Op != token.ADD && sum.Op != token.SUB {
			return nil
		}
		// The extent is the first term that is neither constant nor the
		// divisor: n in (n+255)/256, (n+b-1)/b or (b-1+n)/b.
		divisor := types.ExprString(unconvert(info, e.Y))
		var terms []ast.Expr
		var flatten func(x ast.Expr)
		flatten = func(x ast.Expr) {
			x = unconvert(info, x)
			if b, ok := x.(*ast.BinaryExpr); ok && (b.Op == token.ADD || b.Op == token.SUB) {
				flatten(b.X)
				flatten(b.Y)
				return
			}
			terms = append(terms, x)
		}
		flatten(sum)
		for _, t := range terms {
			if _, c := intConst(info, t); !c && types.ExprString(t) != divisor {
				return t
			}
		}
	}
	return nil
}

// comparison is a comparison against a constant in a function body.
type comparison struct {
	at    token.Pos
	value int64
	expr  string // the other operand
}

// comparisons returns the comparisons of an expression with an integer
// constant in body, in source order.
func comparisons(info *types.Info, body *ast.BlockStmt) []comparison {
	var out []comparison
	inspectShallow(body, func(n ast.Node) bool {
		b, ok := n.(*ast.BinaryExpr)
		if !ok {
			return true
		}
		switch b.Op {
		case token.EQL, token.NEQ, token.LSS, token.LEQ, token.GTR, token.GEQ:
		default:
			return true
		}
		x, y := b.X, b.Y
		v, ok := intConst(info, y)
		if !ok {
			x, y = y, x
			v, ok = intConst(info, y)
		}
		if ok {
			out = append(out, comparison{b.Pos(), v, types.ExprString(unconvert(info, x))})
		} else {
			// A comparison with a named limit, such as maxGridY.
			for _, side := range []ast.Expr{b.X, b.Y} {
				if limitName.MatchString(types.ExprString(side)) {
					other := b.X
					if side == b.X {
						other = b.Y
					}
					out = append(out, comparison{b.Pos(), maxGridYZ, types.ExprString(unconvert(info, other))})
				}
			}
		}
		return true
	})
	return out
}

// forwarded reports whether e passes on a grid coordinate the caller
// chose, such as grid[1], cfg.Grid.Y or a parameter named y, rather than
// computing it from a problem extent. Bounding it is the caller's task.
func forwarded(info *types.Info, e ast.Expr) bool {
	switch e := unconvert(info, e).(type) {
	case *ast.IndexExpr:
		return true
	case *ast.SelectorExpr:
		return e.Sel.Name == "Y" || e.Sel.Name == "Z"
	case *ast.Ident:
		return gridName.MatchString(e.Name)
	case *ast.CallExpr:
		if id, ok := e.Fun.(*ast.Ident); ok && (id.Name == "max" || id.Name == "min") {
			for _, a := range e.Args {
				if _, c := intConst(info, a); !c && !forwarded(info, a) {
					return false
				}
			}
			return true
		}
	}
	return false
}

var gridName = regexp.MustCompile(`(?i)^(g?[yz]|grid\w*|\w*dim)$`)

var limitName = regexp.MustCompile(`(?i)max_?grid|grid_?max|65535`)

// operands returns the identifiers and selector expressions in e, as
// written, together with e itself.
func operands(info *types.Info, e ast.Expr) []string {
	out := []string{types.ExprString(unconvert(info, e))}
	ast.Inspect(e, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.SelectorExpr:
			out = append(out, types.ExprString(n))
			return false
		case *ast.Ident:
			if _, ok := info.Uses[n].(*types.Var); ok {
				out = append(out, n.Name)
			}
		case *ast.CallExpr:
			// len(s) and similar calls name their own quantity.
			out = append(out, types.ExprString(n))
		}
		return true
	})
	return out
}

// comparedBefore reports whether a comparison before pos tests one of names
// with a constant accepted by want.
func comparedBefore(cmps []comparison, pos token.Pos, names []string, want func(int64) bool) bool {
	for _, c := range cmps {
		if c.at >= pos || !want(c.value) {
			continue
		}
		for _, n := range names {
			if c.expr == n || strings.HasPrefix(c.expr, n+".") || strings.Contains(c.expr, "("+n+")") {
				return true
			}
		}
	}
	return false
}

func runGridZero(pass *analysis.Pass) (any, error) {
	info := pass.TypesInfo
	eachFunc(pass, func(body *ast.BlockStmt) {
		var cmps []comparison
		for _, d := range gridDims(info, body) {
			extent := ceilExtent(info, d.expr)
			if extent == nil {
				continue
			}
			if _, ok := intConst(info, extent); ok {
				continue
			}
			if cmps == nil {
				cmps = comparisons(info, body)
			}
			names := append(operands(info, extent), operands(info, d.raw)...)
			if comparedBefore(cmps, d.at, names, func(v int64) bool { return v == 0 || v == 1 }) {
				continue
			}
			pass.Reportf(d.at, "grid dimension %c is zero when %s is 0, and the launch fails; return early when it is 0",
				'X'+d.axis, types.ExprString(extent))
		}
	})
	return nil, nil
}

func runGridYZ(pass *analysis.Pass) (any, error) {
	info := pass.TypesInfo
	eachFunc(pass, func(body *ast.BlockStmt) {
		var cmps []comparison
		for _, d := range gridDims(info, body) {
			if d.axis == 0 || d.expr == nil {
				continue
			}
			if _, ok := intConst(info, d.expr); ok {
				continue
			}
			if forwarded(info, d.raw) || forwarded(info, d.expr) {
				continue
			}
			if cmps == nil {
				cmps = comparisons(info, body)
			}
			names := append(operands(info, d.expr), operands(info, d.raw)...)
			if comparedBefore(cmps, d.at, names, func(v int64) bool { return v >= maxGridYZ }) {
				continue
			}
			pass.Reportf(d.at, "grid dimension %c = %s is not checked against the limit of %d",
				'X'+d.axis, types.ExprString(d.expr), maxGridYZ)
		}
	})
	return nil, nil
}
