package cudalsp

import (
	"context"
	"encoding/json"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type testLSPClient struct {
	t             *testing.T
	conn          *Conn
	nextID        int
	mu            sync.Mutex
	notifications []*RPCMessage
	responses     chan *RPCMessage
	readErr       chan error
}

func newTestLSPClient(t *testing.T, r io.Reader, w io.Writer) *testLSPClient {
	t.Helper()
	c := &testLSPClient{
		t:         t,
		conn:      NewConn(r, w),
		nextID:    1,
		responses: make(chan *RPCMessage, 64),
		readErr:   make(chan error, 1),
	}
	go func() {
		for {
			msg, err := c.conn.ReadMessage()
			if err != nil {
				c.readErr <- err
				return
			}
			if msg.IsNotification() {
				c.mu.Lock()
				c.notifications = append(c.notifications, msg)
				c.mu.Unlock()
				continue
			}
			c.responses <- msg
		}
	}()
	return c
}

func (c *testLSPClient) notificationCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.notifications)
}

func (c *testLSPClient) notify(method string, params any) {
	c.t.Helper()
	if err := c.conn.SendNotification(method, params); err != nil {
		c.t.Fatalf("notify %s: %v", method, err)
	}
}

func (c *testLSPClient) call(method string, params any, out any) *RPCError {
	c.t.Helper()
	id := c.nextID
	c.nextID++
	rawID, _ := json.Marshal(id)
	var rawParams json.RawMessage
	if params != nil {
		var err error
		rawParams, err = json.Marshal(params)
		if err != nil {
			c.t.Fatalf("marshal params for %s: %v", method, err)
		}
	}
	if err := c.conn.WriteMessage(&RPCMessage{
		JSONRPC: "2.0",
		ID:      rawID,
		Method:  method,
		Params:  rawParams,
	}); err != nil {
		c.t.Fatalf("write request %s: %v", method, err)
	}
	select {
	case msg := <-c.responses:
		if string(msg.ID) != string(rawID) {
			c.t.Fatalf("response id mismatch: got %s want %s", msg.ID, rawID)
		}
		if msg.Error != nil {
			return msg.Error
		}
		if out != nil && len(msg.Result) > 0 && string(msg.Result) != "null" {
			if err := json.Unmarshal(msg.Result, out); err != nil {
				c.t.Fatalf("unmarshal result for %s: %v (raw=%s)", method, err, msg.Result)
			}
		}
		return nil
	case err := <-c.readErr:
		c.t.Fatalf("read response for %s: %v", method, err)
		return nil
	case <-time.After(5 * time.Second):
		c.t.Fatalf("timeout waiting for response to %s", method)
		return nil
	}
}

func TestServerLSPRoundTrip(t *testing.T) {
	exported := false
	eng := NewEngine(EngineOptions{
		BundleExporter: BundleExporterFunc(func(_ context.Context, snap *Snapshot, p ExportBundleParams) (*ExportBundleResult, error) {
			exported = true
			return &ExportBundleResult{
				Path:   p.OutPath,
				SHA256: sha256Hex([]byte("bundle")),
				Files:  snap.URIs(),
			}, nil
		}),
	})
	srv := NewServer(eng, ServerConfig{})

	c2sR, c2sW := io.Pipe()
	s2cR, s2cW := io.Pipe()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() {
		done <- srv.ServeStream(ctx, c2sR, s2cW)
	}()

	cli := newTestLSPClient(t, s2cR, c2sW)

	// 1. initialize + initialized
	var initRes InitializeResult
	if rpcErr := cli.call("initialize", InitializeParams{RootURI: "file:///ws"}, &initRes); rpcErr != nil {
		t.Fatalf("initialize error: %v", rpcErr)
	}
	if !initRes.Capabilities.HoverProvider || !initRes.Capabilities.CallHierarchyProvider || initRes.Capabilities.SemanticTokensProvider == nil {
		t.Fatalf("missing expected server capabilities: %+v", initRes.Capabilities)
	}
	cli.notify("initialized", map[string]any{})

	// 2. Open all domains over LSP textDocument/didOpen.
	goURI := "file:///ws/launch.go"
	cuURI := "file:///ws/saxpy.cu"
	tirURI := "file:///ws/saxpy.tileir"
	ptxURI := "cudalsp://compile/aaaa111122223333/saxpy.ptx"
	sassURI := "cudalsp://compile/bbbb111122223333/saxpy.sass"

	cli.notify("textDocument/didOpen", DidOpenTextDocumentParams{TextDocument: TextDocumentItem{URI: goURI, LanguageID: "go", Version: 1, Text: sampleGo}})
	cli.notify("textDocument/didOpen", DidOpenTextDocumentParams{TextDocument: TextDocumentItem{URI: cuURI, LanguageID: "cuda", Version: 1, Text: sampleCUDA}})
	cli.notify("textDocument/didOpen", DidOpenTextDocumentParams{TextDocument: TextDocumentItem{URI: tirURI, LanguageID: "tileir", Version: 1, Text: sampleTileIR}})

	// Seed virtual PTX and SASS docs + explicit provenance links.
	if _, _, err := eng.PutVirtualDocument(ptxURI, LangPTX, samplePTX, "nvrtc:sm_90"); err != nil {
		t.Fatalf("PutVirtualDocument(ptx): %v", err)
	}
	if _, _, err := eng.PutVirtualDocument(sassURI, LangSASS, sampleSASS, "ptxas:sm_90"); err != nil {
		t.Fatalf("PutVirtualDocument(sass): %v", err)
	}

	// Pull diagnostic check (also drains queued publishDiagnostics notifications).
	var diagRep FullDocumentDiagnosticReport
	if rpcErr := cli.call("textDocument/diagnostic", DocumentDiagnosticParams{TextDocument: TextDocumentIdentifier{URI: tirURI}}, &diagRep); rpcErr != nil {
		t.Fatalf("textDocument/diagnostic: %v", rpcErr)
	}
	if diagRep.Kind != "full" || len(diagRep.Items) == 0 {
		t.Errorf("expected pull diagnostics for tileir, got %+v", diagRep)
	}
	if cli.notificationCount() == 0 {
		t.Errorf("expected publishDiagnostics notifications after didOpen")
	}

	// Wire provenance links now that Go/CUDA docs are open on the server.
	snap := eng.Snapshot()
	for _, l := range []ProvenanceLink{
		{FromURI: goURI, FromDigest: snap.Document(goURI).SHA256, ToURI: cuURI, ToDigest: snap.Document(cuURI).SHA256, Kind: "go-launch", Entry: "saxpy", Provenance: "launchgo:test"},
		{FromURI: cuURI, FromDigest: snap.Document(cuURI).SHA256, ToURI: ptxURI, ToDigest: snap.Document(ptxURI).SHA256, Kind: "cuda-to-ptx", Entry: "saxpy", Provenance: "nvrtc:sm_90"},
		{FromURI: ptxURI, FromDigest: snap.Document(ptxURI).SHA256, ToURI: sassURI, ToDigest: snap.Document(sassURI).SHA256, Kind: "ptx-to-sass", Entry: "saxpy", Provenance: "ptxas:sm_90"},
	} {
		if _, err := eng.LinkArtifacts(l); err != nil {
			t.Fatalf("LinkArtifacts: %v", err)
		}
	}

	// 3. cudalsp/virtualDocument
	var vd VirtualDocumentResult
	if rpcErr := cli.call("cudalsp/virtualDocument", VirtualDocumentParams{URI: ptxURI}, &vd); rpcErr != nil {
		t.Fatalf("cudalsp/virtualDocument: %v", rpcErr)
	}
	if vd.Language != "ptx" || !strings.Contains(vd.Text, ".entry saxpy") {
		t.Errorf("unexpected virtualDocument result: %+v", vd)
	}

	// 4. cudalsp/attachProfile (valid + invalid evidence rejection)
	sassDigest := eng.Snapshot().Document(sassURI).SHA256
	profJSON := makeValidAdviseJSON(t, "saxpy", sassDigest, "saxpy.cu", 6, 0x0020)
	var attachRes AttachProfileResult
	if rpcErr := cli.call("cudalsp/attachProfile", AttachProfileParams{
		Name:           "run.cudaprof.json",
		ArtifactDigest: sassDigest,
		Provenance:     "cupti:test",
		Report:         profJSON,
	}, &attachRes); rpcErr != nil {
		t.Fatalf("cudalsp/attachProfile valid: %v", rpcErr)
	}
	if attachRes.ItemCount != 1 || !strings.HasPrefix(attachRes.VirtualURI, "cudalsp://profile/") {
		t.Errorf("unexpected attachProfile result: %+v", attachRes)
	}
	// Reject invalid profile evidence over RPC.
	if rpcErr := cli.call("cudalsp/attachProfile", AttachProfileParams{
		Name:   "bad.json",
		Report: json.RawMessage(`{"items":[{"rule":"","severity":"Cost","category":"Memory","finding":"x","actionable_recommendation":"y"}]}`),
	}, nil); rpcErr == nil {
		t.Errorf("expected RPC error for invalid profile report")
	}

	// 5. cudalsp/correlate
	var corr CorrelationResult
	if rpcErr := cli.call("cudalsp/correlate", CorrelateParams{URI: cuURI, Line: 5, Column: 0}, &corr); rpcErr != nil {
		t.Fatalf("cudalsp/correlate: %v", rpcErr)
	}
	if len(corr.Go) == 0 || len(corr.PTX) == 0 || len(corr.SASS) == 0 || len(corr.Profile) == 0 {
		t.Errorf("expected correlated Go/PTX/SASS/Profile sites, got %+v", corr)
	}

	// 6. hover, definition, references, documentSymbol, workspace/symbol
	var hov Hover
	if rpcErr := cli.call("textDocument/hover", TextDocumentPositionParams{TextDocument: TextDocumentIdentifier{URI: ptxURI}, Position: Position{Line: 18, Character: 4}}, &hov); rpcErr != nil {
		t.Fatalf("hover: %v", rpcErr)
	}
	if !strings.Contains(strings.ToLower(hov.Contents.Value), "ld") {
		t.Errorf("unexpected PTX hover: %+v", hov)
	}

	var defs []Location
	if rpcErr := cli.call("textDocument/definition", TextDocumentPositionParams{TextDocument: TextDocumentIdentifier{URI: goURI}, Position: Position{Line: 7, Character: 3}}, &defs); rpcErr != nil {
		t.Fatalf("definition: %v", rpcErr)
	}
	if len(defs) == 0 {
		t.Errorf("expected Go launch Go-to-Def to resolve provenance-linked GPU entries")
	}

	var refs []Location
	if rpcErr := cli.call("textDocument/references", ReferenceParams{
		TextDocumentPositionParams: TextDocumentPositionParams{TextDocument: TextDocumentIdentifier{URI: cuURI}, Position: Position{Line: 6, Character: 18}},
		Context:                    ReferenceContext{IncludeDeclaration: true},
	}, &refs); rpcErr != nil {
		t.Fatalf("references: %v", rpcErr)
	}
	if len(refs) < 2 {
		t.Errorf("expected cross-layer references to saxpy, got %+v", refs)
	}

	var docSyms []DocumentSymbol
	if rpcErr := cli.call("textDocument/documentSymbol", DocumentSymbolParams{TextDocument: TextDocumentIdentifier{URI: sassURI}}, &docSyms); rpcErr != nil {
		t.Fatalf("documentSymbol: %v", rpcErr)
	}
	if len(docSyms) != 1 || docSyms[0].Name != "saxpy" {
		t.Errorf("unexpected documentSymbol: %+v", docSyms)
	}

	var wsSyms []SymbolInformation
	if rpcErr := cli.call("workspace/symbol", WorkspaceSymbolParams{Query: "saxpy"}, &wsSyms); rpcErr != nil {
		t.Fatalf("workspace/symbol: %v", rpcErr)
	}
	if len(wsSyms) < 3 {
		t.Errorf("expected workspace/symbol to find saxpy across layers, got %+v", wsSyms)
	}

	// 7. inlayHint, codeLens, completion, formatting, semanticTokens/full, codeAction
	var hints []InlayHint
	if rpcErr := cli.call("textDocument/inlayHint", InlayHintParams{TextDocument: TextDocumentIdentifier{URI: ptxURI}, Range: Range{End: Position{Line: 25}}}, &hints); rpcErr != nil {
		t.Fatalf("inlayHint: %v", rpcErr)
	}
	if len(hints) == 0 {
		t.Errorf("expected PTX inlay hints")
	}

	var lenses []CodeLens
	if rpcErr := cli.call("textDocument/codeLens", CodeLensParams{TextDocument: TextDocumentIdentifier{URI: cuURI}}, &lenses); rpcErr != nil {
		t.Fatalf("codeLens: %v", rpcErr)
	}
	if len(lenses) < 2 {
		t.Errorf("expected code lenses on CUDA kernel, got %+v", lenses)
	}

	var comp CompletionList
	if rpcErr := cli.call("textDocument/completion", CompletionParams{TextDocumentPositionParams: TextDocumentPositionParams{TextDocument: TextDocumentIdentifier{URI: ptxURI}, Position: Position{Line: 18, Character: 3}}}, &comp); rpcErr != nil {
		t.Fatalf("completion: %v", rpcErr)
	}
	if len(comp.Items) == 0 {
		t.Errorf("expected PTX completion items")
	}

	var edits []TextEdit
	if rpcErr := cli.call("textDocument/formatting", DocumentFormattingParams{TextDocument: TextDocumentIdentifier{URI: ptxURI}}, &edits); rpcErr != nil {
		t.Fatalf("formatting: %v", rpcErr)
	}
	if len(edits) == 0 {
		t.Errorf("expected PTX formatting edits")
	}

	var sem SemanticTokens
	if rpcErr := cli.call("textDocument/semanticTokens/full", SemanticTokensParams{TextDocument: TextDocumentIdentifier{URI: ptxURI}}, &sem); rpcErr != nil {
		t.Fatalf("semanticTokens/full: %v", rpcErr)
	}
	if len(sem.Data) == 0 || len(sem.Data)%5 != 0 {
		t.Errorf("invalid semanticTokens data length: %d", len(sem.Data))
	}

	var actions []CodeAction
	if rpcErr := cli.call("textDocument/codeAction", CodeActionParams{TextDocument: TextDocumentIdentifier{URI: ptxURI}, Range: Range{}}, &actions); rpcErr != nil {
		t.Fatalf("codeAction: %v", rpcErr)
	}
	if len(actions) == 0 {
		t.Errorf("expected codeActions for PTX")
	}

	// 8. prepareCallHierarchy + outgoingCalls + incomingCalls
	var chItems []CallHierarchyItem
	if rpcErr := cli.call("textDocument/prepareCallHierarchy", CallHierarchyPrepareParams{TextDocumentPositionParams: TextDocumentPositionParams{TextDocument: TextDocumentIdentifier{URI: goURI}, Position: Position{Line: 6, Character: 5}}}, &chItems); rpcErr != nil {
		t.Fatalf("prepareCallHierarchy: %v", rpcErr)
	}
	if len(chItems) != 1 || chItems[0].Name != "runSaxpy" {
		t.Fatalf("unexpected prepareCallHierarchy: %+v", chItems)
	}
	var outgoing []CallHierarchyOutgoingCall
	if rpcErr := cli.call("callHierarchy/outgoingCalls", CallHierarchyOutgoingCallsParams{Item: chItems[0]}, &outgoing); rpcErr != nil {
		t.Fatalf("outgoingCalls: %v", rpcErr)
	}
	if len(outgoing) == 0 {
		t.Fatalf("expected outgoing call from Go runSaxpy to GPU kernel saxpy")
	}
	var incoming []CallHierarchyIncomingCall
	if rpcErr := cli.call("callHierarchy/incomingCalls", CallHierarchyIncomingCallsParams{Item: outgoing[0].To}, &incoming); rpcErr != nil {
		t.Fatalf("incomingCalls: %v", rpcErr)
	}
	if len(incoming) == 0 || incoming[0].From.Name != "runSaxpy" {
		t.Errorf("expected incoming call from runSaxpy, got %+v", incoming)
	}

	// 9. cudalsp/exportBundle & workspace/executeCommand
	var expRes ExportBundleResult
	if rpcErr := cli.call("cudalsp/exportBundle", ExportBundleParams{Scope: "saxpy", OutPath: "/tmp/out.txtar"}, &expRes); rpcErr != nil {
		t.Fatalf("cudalsp/exportBundle: %v", rpcErr)
	}
	if !exported || expRes.Path != "/tmp/out.txtar" {
		t.Errorf("unexpected exportBundle result: exported=%v res=%+v", exported, expRes)
	}
	argJSON, _ := json.Marshal(CorrelateParams{URI: cuURI, Line: 5, Column: 0})
	var cmdCorr CorrelationResult
	if rpcErr := cli.call("workspace/executeCommand", ExecuteCommandParams{Command: "cudalsp.correlate", Arguments: []json.RawMessage{argJSON}}, &cmdCorr); rpcErr != nil {
		t.Fatalf("workspace/executeCommand: %v", rpcErr)
	}
	if len(cmdCorr.PTX) == 0 {
		t.Errorf("expected executeCommand cudalsp.correlate to return PTX sites")
	}

	// 10. didChange (incremental) + didSave + didClose + shutdown + exit
	cli.notify("textDocument/didChange", DidChangeTextDocumentParams{
		TextDocument: VersionedTextDocumentIdentifier{URI: cuURI, Version: 2},
		ContentChanges: []TextDocumentContentChangeEvent{{
			Range: &Range{Start: Position{Line: 0, Character: 0}, End: Position{Line: 0, Character: 0}},
			Text:  "// updated\n",
		}},
	})
	saved := "// updated\n" + sampleCUDA
	cli.notify("textDocument/didSave", DidSaveTextDocumentParams{TextDocument: TextDocumentIdentifier{URI: cuURI}, Text: &saved})
	cli.notify("textDocument/didClose", DidCloseTextDocumentParams{TextDocument: TextDocumentIdentifier{URI: cuURI}})

	if rpcErr := cli.call("shutdown", nil, nil); rpcErr != nil {
		t.Fatalf("shutdown: %v", rpcErr)
	}
	cli.notify("exit", nil)
	_ = c2sW.Close()

	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("ServeStream returned error: %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("ServeStream did not exit after exit notification")
	}
}

func TestTransportLoopbackAndUnix(t *testing.T) {
	// Reject non-loopback TCP addresses.
	for _, bad := range []string{"tcp:0.0.0.0:8714", "tcp:192.168.1.10:8714", "tcp:[::]:8714", "http://127.0.0.1:8714", "unix:"} {
		if _, _, err := ValidateListenAddr(bad); err == nil {
			t.Errorf("ValidateListenAddr(%q) succeeded, want error", bad)
		}
	}
	for _, good := range []string{"stdio", "tcp:127.0.0.1:8714", "tcp:[::1]:8714", "tcp:localhost:8714", "unix:/tmp/cudalsp.sock"} {
		if _, _, err := ValidateListenAddr(good); err != nil {
			t.Errorf("ValidateListenAddr(%q) failed: %v", good, err)
		}
	}

	// Live loopback TCP round-trip.
	t.Run("tcp-loopback", func(t *testing.T) {
		ln, err := Listen("tcp:127.0.0.1:0")
		if err != nil {
			t.Fatalf("Listen tcp: %v", err)
		}
		srv := NewServer(NewEngine(EngineOptions{}), ServerConfig{})
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		go func() { _ = srv.ServeListener(ctx, ln) }()

		nc, err := net.Dial("tcp", ln.Addr().String())
		if err != nil {
			t.Fatalf("Dial tcp: %v", err)
		}
		defer nc.Close()
		cli := newTestLSPClient(t, nc, nc)
		var res InitializeResult
		if rpcErr := cli.call("initialize", InitializeParams{}, &res); rpcErr != nil {
			t.Fatalf("tcp initialize: %v", rpcErr)
		}
		if res.ServerInfo == nil || res.ServerInfo.Name != "cudalsp" {
			t.Errorf("unexpected ServerInfo: %+v", res.ServerInfo)
		}
		_ = cli.call("shutdown", nil, nil)
		cli.notify("exit", nil)
	})

	// Live unix socket round-trip (short path for macOS sun_path 104-byte limit).
	t.Run("unix-socket", func(t *testing.T) {
		dir, err := os.MkdirTemp("/tmp", "cudalsp-*")
		if err != nil {
			t.Fatalf("MkdirTemp: %v", err)
		}
		t.Cleanup(func() { _ = os.RemoveAll(dir) })
		sockPath := filepath.Join(dir, "lsp.sock")
		ln, err := Listen("unix:" + sockPath)
		if err != nil {
			t.Fatalf("Listen unix: %v", err)
		}
		srv := NewServer(NewEngine(EngineOptions{}), ServerConfig{})
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		go func() { _ = srv.ServeListener(ctx, ln) }()

		nc, err := net.Dial("unix", sockPath)
		if err != nil {
			t.Fatalf("Dial unix: %v", err)
		}
		defer nc.Close()
		cli := newTestLSPClient(t, nc, nc)
		var res InitializeResult
		if rpcErr := cli.call("initialize", InitializeParams{}, &res); rpcErr != nil {
			t.Fatalf("unix initialize: %v", rpcErr)
		}
		if !res.Capabilities.DocumentFormattingProvider {
			t.Errorf("expected formatting capability over unix socket")
		}
		_ = cli.call("shutdown", nil, nil)
		cli.notify("exit", nil)
	})
}
