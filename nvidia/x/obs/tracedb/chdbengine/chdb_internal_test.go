//go:build darwin || linux

package chdbengine

import (
	"encoding/xml"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"runtime"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
)

func TestExecCmdlineABIKeepAlive(t *testing.T) {
	// 1. Static AST audit: execCmdlineABI MUST call runtime.KeepAlive(cStrs) and
	// runtime.KeepAlive(ptrs) AFTER calling abi.queryCmdline.
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "chdb_purego.go", nil, 0)
	if err != nil {
		t.Fatalf("parse chdb_purego.go: %v", err)
	}
	var fn *ast.FuncDecl
	for _, decl := range file.Decls {
		if fd, ok := decl.(*ast.FuncDecl); ok && fd.Name.Name == "execCmdlineABI" {
			fn = fd
			break
		}
	}
	if fn == nil {
		t.Fatalf("execCmdlineABI not found in chdb_purego.go")
	}

	queryPos := token.NoPos
	keepAliveCStrsPos := token.NoPos
	keepAlivePtrsPos := token.NoPos
	ast.Inspect(fn.Body, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		if sel.Sel.Name == "queryCmdline" {
			queryPos = call.Pos()
		}
		if ident, ok := sel.X.(*ast.Ident); ok && ident.Name == "runtime" && sel.Sel.Name == "KeepAlive" && len(call.Args) == 1 {
			if arg, ok := call.Args[0].(*ast.Ident); ok {
				switch arg.Name {
				case "cStrs":
					keepAliveCStrsPos = call.Pos()
				case "ptrs":
					keepAlivePtrsPos = call.Pos()
				}
			}
		}
		return true
	})
	if queryPos == token.NoPos {
		t.Fatalf("did not find abi.queryCmdline call in execCmdlineABI")
	}
	if keepAliveCStrsPos == token.NoPos || keepAliveCStrsPos < queryPos {
		t.Errorf("execCmdlineABI missing runtime.KeepAlive(cStrs) after abi.queryCmdline")
	}
	if keepAlivePtrsPos == token.NoPos || keepAlivePtrsPos < queryPos {
		t.Errorf("execCmdlineABI missing runtime.KeepAlive(ptrs) after abi.queryCmdline")
	}

	// 2. Concurrent GC pressure test across execCmdlineABI.
	wantArgs := []string{
		"clickhouse",
		"--config-file=/tmp/test/config.xml",
		"--path=/tmp/test/data",
		"--query=SELECT 1",
	}
	payload := []byte("ok")
	abi := &chdbABI{
		queryCmdline: func(argc int32, argv **byte) uintptr {
			if int(argc) != len(wantArgs) {
				t.Errorf("argc = %d, want %d", argc, len(wantArgs))
				return 0
			}
			// Trigger aggressive GC cycles while holding raw C pointers, simulating
			// a long-lived LocalServer call.
			for range 10 {
				runtime.GC()
			}
			ptrs := unsafe.Slice(argv, int(argc))
			for i, want := range wantArgs {
				if got := cStringToGo(ptrs[i]); got != want {
					t.Errorf("argv[%d] = %q, want %q", i, got, want)
				}
			}
			return 1
		},
		destroyQueryResult: func(uintptr) {},
		resultError:        func(uintptr) *byte { return nil },
		resultBuffer:       func(uintptr) *byte { return &payload[0] },
		resultLength:       func(uintptr) uintptr { return uintptr(len(payload)) },
	}
	got, err := execCmdlineABI(abi, wantArgs)
	if err != nil {
		t.Fatalf("execCmdlineABI failed: %v", err)
	}
	if string(got) != "ok" {
		t.Fatalf("execCmdlineABI output = %q, want %q", string(got), "ok")
	}
}

func TestLoadChDBABIRequiresSignalHandlersSymbol(t *testing.T) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "chdb_purego.go", nil, 0)
	if err != nil {
		t.Fatalf("parse chdb_purego.go: %v", err)
	}
	foundInRequired := false
	ast.Inspect(file, func(n ast.Node) bool {
		assign, ok := n.(*ast.AssignStmt)
		if !ok || len(assign.Lhs) != 1 || len(assign.Rhs) != 1 {
			return true
		}
		ident, ok := assign.Lhs[0].(*ast.Ident)
		if !ok || ident.Name != "required" {
			return true
		}
		comp, ok := assign.Rhs[0].(*ast.CompositeLit)
		if !ok {
			return true
		}
		for _, elt := range comp.Elts {
			if lit, ok := elt.(*ast.BasicLit); ok && strings.Trim(lit.Value, `"`) == "chdb_set_signal_handlers_enabled" {
				foundInRequired = true
			}
		}
		return false
	})
	if !foundInRequired {
		t.Errorf("loadChDBABI does not require chdb_set_signal_handlers_enabled in required symbols list")
	}
}

func TestRenderXMLControlsAndEscaping(t *testing.T) {
	// XML metacharacters in paths must be escaped so generated XML parses cleanly.
	trickyDir := `/tmp/dir&<>"'test`
	cfgXML, err := renderConfigXML(trickyDir+"/data", trickyDir, trickyDir+"/conf/users.xml")
	if err != nil {
		t.Fatalf("renderConfigXML with XML metacharacters failed: %v", err)
	}
	dec := xml.NewDecoder(strings.NewReader(cfgXML))
	for {
		if _, err := dec.Token(); err == io.EOF {
			break
		} else if err != nil {
			t.Fatalf("rendered config.xml is not valid XML: %v\n%s", err, cfgXML)
		}
	}
	if !strings.Contains(cfgXML, `&amp;&lt;&gt;`) {
		t.Errorf("rendered config.xml did not escape XML metacharacters:\n%s", cfgXML)
	}

	// Control characters and NUL bytes must be rejected.
	for _, bad := range []string{"/tmp/bad\x00dir", "/tmp/bad\ndir", "/tmp/bad\rdir", "/tmp/bad\x1bdir"} {
		if _, err := renderConfigXML(bad, "/tmp/ok", "/tmp/ok/users.xml"); err == nil {
			t.Errorf("renderConfigXML(%q) = nil, want error for control character", bad)
		}
	}

	// renderUsersXML must produce valid XML, lock down <default> with readonly profile
	// and strict caps, and reject control characters or quote injection in holdURL.
	usersXML, err := renderUsersXML(
		"session_traces",
		tracedb.DefaultQueryLimits(),
		"http://127.0.0.1:12345/tok&a=1",
		strings.Repeat("b", 64),
		strings.Repeat("c", 64),
	)
	if err != nil {
		t.Fatalf("renderUsersXML failed: %v", err)
	}
	uDec := xml.NewDecoder(strings.NewReader(usersXML))
	for {
		if _, err := uDec.Token(); err == io.EOF {
			break
		} else if err != nil {
			t.Fatalf("rendered users.xml is not valid XML: %v\n%s", err, usersXML)
		}
	}
	if !strings.Contains(usersXML, "<profile>"+chdbDefaultProfile+"</profile>") {
		t.Errorf("users.xml did not bind <default> to locked profile %s", chdbDefaultProfile)
	}
	if _, err := renderUsersXML("session_traces", tracedb.DefaultQueryLimits(), "http://127.0.0.1:1/'evil", strings.Repeat("b", 64), strings.Repeat("c", 64)); err == nil {
		t.Errorf("renderUsersXML accepted single quote in holdURL")
	}
	if _, err := renderUsersXML("session_traces", tracedb.DefaultQueryLimits(), "http://127.0.0.1:1/ok", "bad\x00sha", strings.Repeat("c", 64)); err == nil {
		t.Errorf("renderUsersXML accepted NUL byte in password hash")
	}
}

func TestAcquireLocalServerKeyedByPathDBAndLimits(t *testing.T) {
	baseLimits := tracedb.DefaultQueryLimits()
	stricterLimits := tracedb.QueryLimits{
		ReadOnly:            1,
		MaxExecutionTimeSec: 5,
		MaxMemoryUsageBytes: 128 << 20,
		MaxResultRows:       100,
		MaxResultBytes:      1 << 20,
	}

	serverMu.Lock()
	prev := activeServer
	stub := &chdbLocalServer{
		dbPath:   "/tmp/fake-chdb/data",
		database: "db_one",
		limits:   baseLimits,
		refs:     1,
	}
	activeServer = stub
	serverMu.Unlock()
	t.Cleanup(func() {
		serverMu.Lock()
		activeServer = prev
		serverMu.Unlock()
	})

	// Exact (dbPath, db, effective limits) match reuses the server and increments refs.
	reused, err := acquireLocalServer(nil, "/tmp/fake-chdb", "/tmp/fake-chdb/data", "db_one", tracedb.QueryLimits{}, false)
	if err != nil {
		t.Fatalf("acquireLocalServer with matching (path, db, default limits) failed: %v", err)
	}
	if reused != stub || stub.refs != 2 {
		t.Fatalf("expected reuse of stub with refs=2, got reused=%v refs=%d", reused == stub, stub.refs)
	}
	serverMu.Lock()
	stub.refs = 1
	serverMu.Unlock()

	// Different database for same dbPath MUST NOT silently reuse!
	if _, err := acquireLocalServer(nil, "/tmp/fake-chdb", "/tmp/fake-chdb/data", "db_two", baseLimits, false); err == nil {
		t.Errorf("acquireLocalServer silently reused server for different database")
	}

	// Stricter QueryLimits for same dbPath and db MUST NOT silently reuse!
	if _, err := acquireLocalServer(nil, "/tmp/fake-chdb", "/tmp/fake-chdb/data", "db_one", stricterLimits, false); err == nil {
		t.Errorf("acquireLocalServer silently reused server for stricter QueryLimits")
	}
}
