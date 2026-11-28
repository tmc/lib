package main

import (
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"strings"
	"testing"
)

func TestDecodeIndexerSparseThreshold(t *testing.T) {
	// ds4 at 11e8cad returns 1024 when its variable is unset
	// (ds4.c:20912-20947).
	if defaultDecodeIndexerSparseThreshold != 1024 {
		t.Fatalf("default threshold = %d, want ds4's 1024", defaultDecodeIndexerSparseThreshold)
	}
	for _, tt := range []struct {
		env  string
		want int
		warn bool
	}{
		{"", 1024, false},
		{"512", 512, false},
		{"4096", 4096, false},
		{" 64\n", 64, false},
		{"+2048", 2048, false},
		{"1000", 1024, true},
		{"8192", 1024, true},
		{"32", 1024, true},
		{"0", 1024, true},
		{"-512", 1024, true},
		{"512x", 1024, true},
		{"x", 1024, true},
	} {
		var w strings.Builder
		if got := parseDecodeIndexerSparseThreshold(tt.env, &w); got != tt.want || (w.Len() > 0) != tt.warn {
			t.Errorf("parseDecodeIndexerSparseThreshold(%q) = %d, warned %q; want %d, warn %v", tt.env, got, w.String(), tt.want, tt.warn)
		}
	}
}

func TestIndexerSparse(t *testing.T) {
	// ds4's decode layer selects when n_comp > threshold and n_index_comp >
	// DS4_N_INDEXER_TOP_K (ds4.c:24260-24265); its layer-major prefill when
	// n_comp > DS4_N_INDEXER_TOP_K (ds4.c:31014). On ratio-4 layers the two
	// counts are equal.
	for _, tt := range []struct {
		route     indexerRoute
		n         int
		threshold int
		want      bool
	}{
		{indexerRouteDecode, 512, 1024, false},
		{indexerRouteDecode, 513, 1024, false},
		{indexerRouteDecode, 1024, 1024, false},
		{indexerRouteDecode, 1025, 1024, true},
		{indexerRouteDecode, 513, 512, true},
		{indexerRouteDecode, 512, 64, false},
		{indexerRoutePrefill, 512, 1024, false},
		{indexerRoutePrefill, 513, 1024, true},
		{indexerRoutePrefill, 513, 4096, true},
	} {
		if got := indexerSparse(tt.route, tt.n, tt.n, tt.threshold); got != tt.want {
			t.Errorf("indexerSparse(route %d, %d rows, threshold %d) = %v, want %v", tt.route, tt.n, tt.threshold, got, tt.want)
		}
	}
	if threshold := parseDecodeIndexerSparseThreshold("", io.Discard); indexerSparse(indexerRouteDecode, 1024, 1024, threshold) {
		t.Errorf("decode at 1024 rows selects with the default threshold %d", threshold)
	}
}

func TestPrefillTokenRoute(t *testing.T) {
	for _, tt := range []struct {
		start, n, streamingMax int
		want                   indexerRoute
	}{
		{0, 1, 0, indexerRoutePrefill},
		{0, 3, 0, indexerRoutePrefill},
		{100, 3, 0, indexerRouteDecode},
		{100, 4, 0, indexerRoutePrefill},
		{0, 18, 18, indexerRouteDecode},
		{0, 19, 18, indexerRoutePrefill},
		{100, 64, 64, indexerRouteDecode},
		{100, 65, 64, indexerRoutePrefill},
	} {
		if got := prefillTokenRoute(tt.start, tt.n, tt.streamingMax); got != tt.want {
			t.Errorf("prefillTokenRoute(%d, %d, %d) = %d, want %d", tt.start, tt.n, tt.streamingMax, got, tt.want)
		}
	}
}

// TestCUDAIndexerRouteWiring checks that the CUDA runtime, which has no GPU on
// this host, takes the rule from indexerSparse: both Eval entry points use the
// decode route,
// and compress gates the indexer on indexerSparse with the resolved threshold
// rather than on a row count of its own.
func TestCUDAIndexerRouteWiring(t *testing.T) {
	file, err := parser.ParseFile(token.NewFileSet(), "cuda_session_linux.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	funcs := map[string]*ast.FuncDecl{}
	for _, decl := range file.Decls {
		if fn, ok := decl.(*ast.FuncDecl); ok && fn.Recv != nil {
			funcs[fn.Name.Name] = fn
		}
	}
	calls := func(fn *ast.FuncDecl, name string) [][]ast.Expr {
		var args [][]ast.Expr
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			switch f := call.Fun.(type) {
			case *ast.Ident:
				if f.Name == name {
					args = append(args, call.Args)
				}
			case *ast.SelectorExpr:
				if f.Sel.Name == name {
					args = append(args, call.Args)
				}
			}
			return true
		})
		return args
	}
	ident := func(e ast.Expr) string {
		switch e := e.(type) {
		case *ast.Ident:
			return e.Name
		case *ast.CallExpr:
			if id, ok := e.Fun.(*ast.Ident); ok {
				return id.Name + "()"
			}
		}
		return ""
	}
	for _, name := range []string{"Eval", "EvalGreedy", "evalPosition", "compress"} {
		if funcs[name] == nil {
			t.Fatalf("cudaRuntime.%s not found", name)
		}
	}
	eval := calls(funcs["Eval"], "evalPosition")
	if len(eval) != 1 || len(eval[0]) != 4 || ident(eval[0][2]) != "true" || ident(eval[0][3]) != "indexerRouteDecode" {
		t.Error("Eval does not request logits through evalPosition on indexerRouteDecode")
	}
	for _, tt := range []struct{ method, logits, greedy, route, phase string }{
		{"evalPosition", "logits", "false", "route", "cudaScalarUnqualified"},
		{"EvalGreedy", "true", "true", "indexerRouteDecode", "cudaScalarDecode"},
	} {
		eval := calls(funcs[tt.method], "evalPositionMode")
		if len(eval) != 1 || len(eval[0]) != 6 || ident(eval[0][2]) != tt.logits ||
			ident(eval[0][3]) != tt.greedy || ident(eval[0][4]) != tt.route || ident(eval[0][5]) != tt.phase {
			t.Errorf("%s did not forward logits=%s, greedy=%s, route=%s, phase=%s", tt.method, tt.logits, tt.greedy, tt.route, tt.phase)
		}
	}
	sparse := calls(funcs["compress"], "indexerSparse")
	if len(sparse) != 1 || len(sparse[0]) != 4 || ident(sparse[0][0]) != "route" || ident(sparse[0][3]) != "decodeIndexerSparseThreshold()" {
		t.Errorf("compress does not gate on indexerSparse(route, ..., decodeIndexerSparseThreshold())")
	}
	ast.Inspect(funcs["compress"].Body, func(n ast.Node) bool {
		if b, ok := n.(*ast.BinaryExpr); ok && b.Op == token.GTR {
			if lit, ok := b.Y.(*ast.BasicLit); ok && lit.Value == "512" {
				t.Errorf("compress compares a row count with 512 directly")
			}
		}
		return true
	})
}
