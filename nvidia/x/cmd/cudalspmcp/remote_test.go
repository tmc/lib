package main

import (
	"net"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/cudalsp"
)

func TestRemoteLSP(t *testing.T) {
	ctx := t.Context()
	engine := cudalsp.NewEngine(cudalsp.EngineOptions{})
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	go func() { done <- cudalsp.NewServer(engine, cudalsp.ServerConfig{}).ServeListener(ctx, listener) }()
	defer func() {
		listener.Close()
		if err := <-done; err != nil {
			t.Error(err)
		}
	}()

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "test.sass"), []byte("invalid SASS\n"), 0600); err != nil {
		t.Fatal(err)
	}
	h, err := newHarness(harnessConfig{RootDir: dir, WritablePaths: []string{"test.sass"}})
	if err != nil {
		t.Fatal(err)
	}
	if err := h.connectLSP(ctx, "tcp:"+listener.Addr().String()); err != nil {
		t.Fatal(err)
	}
	defer h.closeRemote()
	cs, closeMCP := connectInMemory(t, h)
	defer closeMCP()

	out, isErr, raw := callToolJSON[lspDiagnosticsOutput](t, cs, "lsp_diagnostics", map[string]any{"path": "test.sass"})
	if isErr || out.ErrorCount != 1 || engine.Snapshot().Document(vfsURI("test.sass")) == nil {
		t.Fatalf("remote diagnostics did not see mirrored document: %s", raw)
	}
	_, isErr, raw = callToolJSON[vfsEditOutput](t, cs, "vfs_edit", map[string]any{
		"path":         "test.sass",
		"expected_rev": out.Rev,
		"edits": []map[string]any{{
			"op": "replace_text", "expected_old": "invalid SASS", "new_text": ".text.k:\n /*0000*/ EXIT ;",
		}},
	})
	if isErr {
		t.Fatalf("edit failed: %s", raw)
	}
	out, isErr, raw = callToolJSON[lspDiagnosticsOutput](t, cs, "lsp_diagnostics", map[string]any{"path": "test.sass"})
	if isErr || out.Rev != 1 || out.ErrorCount != 0 {
		t.Fatalf("remote diagnostics did not reflect edit: %s", raw)
	}
}
