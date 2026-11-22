package cudalsp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sync"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
)

// CommandHandler handles an extended workspace/executeCommand invocation.
type CommandHandler func(ctx context.Context, snap *Snapshot, args []json.RawMessage) (any, error)

// ServerConfig configures a [Server].
type ServerConfig struct {
	Name            string
	Version         string
	CommandHandlers map[string]CommandHandler

	// ReadProfile overrides path-based profile loading.
	ReadProfile func(string) ([]byte, error)

	// CorrectnessRunner evaluates the open document identified by the request.
	// It must honor cancellation and may be called concurrently.
	CorrectnessRunner CorrectnessRunner
}

// Server serves LSP 3.17 and cudalsp/* custom JSON-RPC requests backed by an
// [Engine].
type Server struct {
	engine *Engine
	cfg    ServerConfig

	mu          sync.Mutex
	initialized bool
	shutdown    bool
}

// NewServer constructs an LSP server around engine. If engine is nil, a default
// host-only [Engine] is created.
func NewServer(engine *Engine, cfg ServerConfig) *Server {
	if engine == nil {
		engine = NewEngine(EngineOptions{})
	}
	if cfg.Name == "" {
		cfg.Name = "cudalsp"
	}
	if cfg.Version == "" {
		cfg.Version = "0.1.0"
	}
	return &Server{
		engine: engine,
		cfg:    cfg,
	}
}

// Engine returns the server's underlying analysis engine.
func (s *Server) Engine() *Engine { return s.engine }

// ServeStream serves one JSON-RPC 2.0 LSP session over r and w until EOF, an
// exit notification, or ctx cancellation.
func (s *Server) ServeStream(ctx context.Context, r io.Reader, w io.Writer) error {
	conn := NewConn(r, w)
	ctx, cancel := context.WithCancel(ctx)
	var pending sync.Map
	slots := make(chan struct{}, 16)
	defer cancel()
	for ctx.Err() == nil {
		msg, err := conn.ReadMessage()
		if err != nil {
			if errors.Is(err, io.EOF) || ctx.Err() != nil {
				return nil
			}
			var rpcErr *RPCError
			if errors.As(err, &rpcErr) {
				_ = conn.SendError(json.RawMessage("null"), rpcErr.Code, rpcErr.Message, rpcErr.Data)
			}
			return err
		}
		switch {
		case msg.Method == "exit":
			return nil
		case msg.Method == "$/cancelRequest":
			var p struct {
				ID json.RawMessage `json:"id"`
			}
			if json.Unmarshal(msg.Params, &p) == nil {
				if c, ok := pending.Load(string(p.ID)); ok {
					c.(context.CancelFunc)()
				}
			}
		case msg.IsNotification():
			s.handleNotification(ctx, conn, msg)
		case msg.IsRequest():
			if !runsInBackground(msg) {
				s.respond(ctx, conn, msg)
				continue
			}
			select {
			case slots <- struct{}{}:
			default:
				_ = conn.SendError(msg.ID, CodeInvalidRequest, "too many in-flight requests", nil)
				continue
			}
			id := string(msg.ID)
			requestCtx, stop := context.WithCancel(ctx)
			if _, loaded := pending.LoadOrStore(id, stop); loaded {
				stop()
				<-slots
				_ = conn.SendError(msg.ID, CodeInvalidRequest, "request id already in use", nil)
				continue
			}
			go func() {
				defer func() { <-slots }()
				defer stop()
				defer pending.Delete(id)
				s.respond(requestCtx, conn, msg)
			}()
		}
	}
	return nil
}

func runsInBackground(msg *RPCMessage) bool {
	switch msg.Method {
	case "cudalsp/runCorrectness", "cudalsp/exportBundle":
		return true
	case "workspace/executeCommand":
		var p ExecuteCommandParams
		return json.Unmarshal(msg.Params, &p) == nil && p.Command != "cudalsp.linkArtifacts" && p.Command != "cudalsp.attachProfile"
	}
	return false
}

func (s *Server) respond(ctx context.Context, conn *Conn, msg *RPCMessage) {
	result, rpcErr := s.handleRequest(ctx, conn, msg)
	if ctx.Err() != nil {
		rpcErr = &RPCError{Code: CodeRequestCancelled, Message: "request cancelled"}
	}
	if rpcErr != nil {
		_ = conn.SendError(msg.ID, rpcErr.Code, rpcErr.Message, rpcErr.Data)
		return
	}
	_ = conn.SendResponse(msg.ID, result)
}

func (s *Server) handleNotification(_ context.Context, conn *Conn, msg *RPCMessage) {
	switch msg.Method {
	case "initialized":
		s.mu.Lock()
		s.initialized = true
		s.mu.Unlock()
	case "textDocument/didOpen":
		var p DidOpenTextDocumentParams
		if json.Unmarshal(msg.Params, &p) != nil {
			return
		}
		snap := s.engine.OpenDocument(p.TextDocument.URI, p.TextDocument.LanguageID, p.TextDocument.Version, p.TextDocument.Text)
		s.publishAllDiagnostics(conn, snap)
	case "textDocument/didChange":
		var p DidChangeTextDocumentParams
		if json.Unmarshal(msg.Params, &p) != nil {
			return
		}
		snap, err := s.engine.ChangeDocument(p.TextDocument.URI, p.TextDocument.Version, p.ContentChanges)
		if err != nil {
			return
		}
		s.publishAllDiagnostics(conn, snap)
	case "textDocument/didSave":
		var p DidSaveTextDocumentParams
		if json.Unmarshal(msg.Params, &p) != nil {
			return
		}
		snap := s.engine.SaveDocument(p.TextDocument.URI, p.Text)
		s.publishAllDiagnostics(conn, snap)
	case "textDocument/didClose":
		var p DidCloseTextDocumentParams
		if json.Unmarshal(msg.Params, &p) != nil {
			return
		}
		_ = s.engine.CloseDocument(p.TextDocument.URI)
		_ = conn.SendNotification("textDocument/publishDiagnostics", PublishDiagnosticsParams{
			URI:         p.TextDocument.URI,
			Diagnostics: []Diagnostic{},
		})
	}
}

func (s *Server) publishAllDiagnostics(conn *Conn, snap *Snapshot) {
	if snap == nil {
		return
	}
	for _, uri := range snap.URIs() {
		doc := snap.Docs[uri]
		diags := doc.Diagnostics
		if diags == nil {
			diags = []Diagnostic{}
		}
		v := doc.Version
		_ = conn.SendNotification("textDocument/publishDiagnostics", PublishDiagnosticsParams{
			URI:         uri,
			Version:     &v,
			Diagnostics: diags,
		})
	}
}

func (s *Server) handleRequest(ctx context.Context, conn *Conn, msg *RPCMessage) (any, *RPCError) {
	switch msg.Method {
	case "initialize":
		var p InitializeParams
		if len(msg.Params) > 0 {
			if err := json.Unmarshal(msg.Params, &p); err != nil {
				return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
			}
		}
		s.mu.Lock()
		s.initialized = true
		s.shutdown = false
		s.mu.Unlock()
		return s.initializeResult(), nil

	case "shutdown":
		s.mu.Lock()
		s.shutdown = true
		s.mu.Unlock()
		return nil, nil

	case "textDocument/diagnostic":
		var p DocumentDiagnosticParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		snap := s.engine.Snapshot()
		items := snap.Diagnostics(p.TextDocument.URI)
		if items == nil {
			items = []Diagnostic{}
		}
		return FullDocumentDiagnosticReport{
			Kind:     "full",
			ResultID: fmt.Sprintf("%d", snap.Rev),
			Items:    items,
		}, nil

	case "textDocument/hover":
		var p TextDocumentPositionParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		return s.engine.Snapshot().Hover(p.TextDocument.URI, p.Position), nil

	case "textDocument/definition":
		var p TextDocumentPositionParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		locs := s.engine.Snapshot().Definition(p.TextDocument.URI, p.Position)
		if locs == nil {
			locs = []Location{}
		}
		return locs, nil

	case "textDocument/references":
		var p ReferenceParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		locs := s.engine.Snapshot().References(p.TextDocument.URI, p.Position, p.Context.IncludeDeclaration)
		if locs == nil {
			locs = []Location{}
		}
		return locs, nil

	case "textDocument/documentSymbol":
		var p DocumentSymbolParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		syms := s.engine.Snapshot().DocumentSymbols(p.TextDocument.URI)
		if syms == nil {
			syms = []DocumentSymbol{}
		}
		return syms, nil

	case "workspace/symbol":
		var p WorkspaceSymbolParams
		if len(msg.Params) > 0 {
			if err := json.Unmarshal(msg.Params, &p); err != nil {
				return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
			}
		}
		syms := s.engine.Snapshot().WorkspaceSymbols(p.Query)
		if syms == nil {
			syms = []SymbolInformation{}
		}
		return syms, nil

	case "textDocument/inlayHint":
		var p InlayHintParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		hints := s.engine.Snapshot().InlayHints(p.TextDocument.URI, p.Range)
		if hints == nil {
			hints = []InlayHint{}
		}
		return hints, nil

	case "textDocument/codeLens":
		var p CodeLensParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		lenses := s.engine.Snapshot().CodeLenses(p.TextDocument.URI)
		if lenses == nil {
			lenses = []CodeLens{}
		}
		return lenses, nil

	case "textDocument/completion":
		var p CompletionParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		return s.engine.Snapshot().Completion(p.TextDocument.URI, p.Position), nil

	case "textDocument/formatting":
		var p DocumentFormattingParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		edits, err := s.engine.Snapshot().Format(p.TextDocument.URI)
		if err != nil {
			return nil, &RPCError{Code: CodeInternalError, Message: err.Error()}
		}
		if edits == nil {
			edits = []TextEdit{}
		}
		return edits, nil

	case "textDocument/semanticTokens/full":
		var p SemanticTokensParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		return s.engine.Snapshot().SemanticTokens(p.TextDocument.URI), nil

	case "textDocument/codeAction":
		var p CodeActionParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		actions := s.engine.Snapshot().CodeActions(p.TextDocument.URI, p.Range)
		if actions == nil {
			actions = []CodeAction{}
		}
		return actions, nil

	case "textDocument/prepareCallHierarchy":
		var p CallHierarchyPrepareParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		items := s.engine.Snapshot().PrepareCallHierarchy(p.TextDocument.URI, p.Position)
		if items == nil {
			items = []CallHierarchyItem{}
		}
		return items, nil

	case "callHierarchy/incomingCalls":
		var p CallHierarchyIncomingCallsParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		calls := s.engine.Snapshot().IncomingCalls(p.Item)
		if calls == nil {
			calls = []CallHierarchyIncomingCall{}
		}
		return calls, nil

	case "callHierarchy/outgoingCalls":
		var p CallHierarchyOutgoingCallsParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		calls := s.engine.Snapshot().OutgoingCalls(p.Item)
		if calls == nil {
			calls = []CallHierarchyOutgoingCall{}
		}
		return calls, nil

	case "workspace/executeCommand":
		var p ExecuteCommandParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		return s.executeCommand(ctx, conn, p)

	// Custom cudalsp/* methods.
	case "cudalsp/virtualDocument":
		var p VirtualDocumentParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		vd := s.engine.Snapshot().VirtualDocument(p.URI)
		if vd == nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: fmt.Sprintf("virtual document not found: %s", p.URI)}
		}
		return VirtualDocumentResult{
			URI:        vd.URI,
			Language:   string(vd.Language),
			Text:       vd.Text,
			SHA256:     vd.SHA256,
			Provenance: vd.Provenance,
		}, nil

	case "cudalsp/correlate":
		var p CorrelateParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		return s.engine.Snapshot().Correlate(p.URI, Position{Line: p.Line, Character: p.Column}), nil

	case "cudalsp/linkArtifacts":
		return s.linkArtifacts(conn, msg.Params)

	case "cudalsp/runCorrectness":
		return s.runCorrectness(ctx, msg.Params)

	case "cudalsp/profileAdvice":
		return s.engine.Snapshot().Profiles, nil

	case "cudalsp/attachProfile":
		var p AttachProfileParams
		if err := json.Unmarshal(msg.Params, &p); err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
		}
		return s.handleAttachProfile(conn, p)

	case "cudalsp/exportBundle":
		var p ExportBundleParams
		if len(msg.Params) > 0 {
			if err := json.Unmarshal(msg.Params, &p); err != nil {
				return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
			}
		}
		return s.handleExportBundle(ctx, p)

	default:
		return nil, &RPCError{Code: CodeMethodNotFound, Message: fmt.Sprintf("method not found: %s", msg.Method)}
	}
}

// CorrectnessParams identifies the candidate in the current snapshot.
type CorrectnessParams struct {
	URI   string `json:"uri"`
	Entry string `json:"entry,omitempty"`
}

// CorrectnessRunner evaluates a candidate from a snapshot.
type CorrectnessRunner func(context.Context, *Snapshot, CorrectnessParams) (cudakorrect.Verdict, error)

func (s *Server) runCorrectness(ctx context.Context, raw json.RawMessage) (any, *RPCError) {
	var p CorrectnessParams
	if err := json.Unmarshal(raw, &p); err != nil {
		return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
	}
	snap := s.engine.Snapshot()
	if snap.Document(p.URI) == nil {
		return nil, &RPCError{Code: CodeInvalidParams, Message: "candidate document is not open"}
	}
	if s.cfg.CorrectnessRunner == nil {
		return nil, &RPCError{Code: CodeMethodNotFound, Message: "correctness runner is not configured"}
	}
	verdict, err := s.cfg.CorrectnessRunner(ctx, snap, p)
	if err != nil {
		return nil, &RPCError{Code: CodeInternalError, Message: err.Error(), Data: verdict}
	}
	return verdict, nil
}

func (s *Server) linkArtifacts(conn *Conn, raw json.RawMessage) (any, *RPCError) {
	var link ProvenanceLink
	if err := json.Unmarshal(raw, &link); err != nil {
		return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
	}
	snap, err := s.engine.LinkArtifacts(link)
	if err != nil {
		return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
	}
	s.publishAllDiagnostics(conn, snap)
	return struct {
		Rev uint64 `json:"rev"`
	}{snap.Rev}, nil
}

func (s *Server) handleAttachProfile(conn *Conn, p AttachProfileParams) (*AttachProfileResult, *RPCError) {
	data := []byte(p.Report)
	name := p.Name
	if len(data) == 0 {
		if p.Path == "" {
			return nil, &RPCError{Code: CodeInvalidParams, Message: "cudalsp/attachProfile requires either report JSON or path"}
		}
		read := s.cfg.ReadProfile
		if read == nil {
			read = os.ReadFile
		}
		raw, err := read(p.Path)
		if err != nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: fmt.Sprintf("read profile %s: %v", p.Path, err)}
		}
		data = raw
		if name == "" {
			name = filepath.Base(p.Path)
		}
	}
	prof, snap, err := s.engine.AttachProfile(name, data, ProfileProvenance{
		ArtifactDigest: p.ArtifactDigest,
		TargetURI:      p.TargetURI,
		Provenance:     p.Provenance,
	})
	if err != nil {
		return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
	}
	s.publishAllDiagnostics(conn, snap)

	attached := []string{}
	for _, uri := range snap.URIs() {
		doc := snap.Docs[uri]
		if profileMatchesDoc(prof, doc, snap) {
			attached = append(attached, uri)
			continue
		}
		for _, item := range prof.Report.Items {
			if itemMatchesDoc(prof, item, doc, snap) {
				attached = append(attached, uri)
				break
			}
		}
	}
	return &AttachProfileResult{
		ProfileID:     prof.ID,
		VirtualURI:    prof.VirtualURI,
		ItemCount:     len(prof.Report.Items),
		AttachedFiles: attached,
	}, nil
}

func (s *Server) handleExportBundle(ctx context.Context, p ExportBundleParams) (*ExportBundleResult, *RPCError) {
	snap := s.engine.Snapshot()
	if snap.Options.BundleExporter == nil {
		return nil, &RPCError{Code: CodeInternalError, Message: "cudalsp/exportBundle: no BundleExporter configured"}
	}
	res, err := snap.Options.BundleExporter.ExportBundle(ctx, snap, p)
	if err != nil {
		return nil, &RPCError{Code: CodeInternalError, Message: err.Error()}
	}
	return res, nil
}

func (s *Server) executeCommand(ctx context.Context, conn *Conn, p ExecuteCommandParams) (any, *RPCError) {
	if h, ok := s.cfg.CommandHandlers[p.Command]; ok {
		res, err := h(ctx, s.engine.Snapshot(), p.Arguments)
		if err != nil {
			return nil, &RPCError{Code: CodeInternalError, Message: err.Error()}
		}
		return res, nil
	}
	var raw json.RawMessage
	if len(p.Arguments) > 0 {
		raw = p.Arguments[0]
	}
	switch p.Command {
	case "cudalsp.linkArtifacts":
		return s.linkArtifacts(conn, raw)
	case "cudalsp.runCorrectness":
		return s.runCorrectness(ctx, raw)
	case "cudalsp.correlate":
		var cp CorrelateParams
		if len(p.Arguments) > 0 {
			if err := json.Unmarshal(p.Arguments[0], &cp); err != nil {
				return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
			}
		}
		return s.engine.Snapshot().Correlate(cp.URI, Position{Line: cp.Line, Character: cp.Column}), nil

	case "cudalsp.exportBundle":
		var ep ExportBundleParams
		if len(p.Arguments) > 0 {
			if err := json.Unmarshal(p.Arguments[0], &ep); err != nil {
				return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
			}
		}
		return s.handleExportBundle(ctx, ep)

	case "cudalsp.attachProfile":
		var ap AttachProfileParams
		if len(p.Arguments) > 0 {
			if err := json.Unmarshal(p.Arguments[0], &ap); err != nil {
				return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
			}
		}
		return s.handleAttachProfile(conn, ap)

	case "cudalsp.inspectVirtualDocument":
		var vp VirtualDocumentParams
		if len(p.Arguments) > 0 {
			if err := json.Unmarshal(p.Arguments[0], &vp); err != nil {
				return nil, &RPCError{Code: CodeInvalidParams, Message: err.Error()}
			}
		}
		vd := s.engine.Snapshot().VirtualDocument(vp.URI)
		if vd == nil {
			return nil, &RPCError{Code: CodeInvalidParams, Message: fmt.Sprintf("virtual document not found: %s", vp.URI)}
		}
		return VirtualDocumentResult{
			URI:        vd.URI,
			Language:   string(vd.Language),
			Text:       vd.Text,
			SHA256:     vd.SHA256,
			Provenance: vd.Provenance,
		}, nil
	default:
		return nil, &RPCError{Code: CodeMethodNotFound, Message: fmt.Sprintf("unknown command: %s", p.Command)}
	}
}

func (s *Server) initializeResult() InitializeResult {
	cmds := []string{
		"cudalsp.correlate",
		"cudalsp.exportBundle",
		"cudalsp.attachProfile",
		"cudalsp.inspectVirtualDocument",
		"cudalsp.linkArtifacts",
	}
	for name := range s.cfg.CommandHandlers {
		cmds = append(cmds, name)
	}
	if s.cfg.CorrectnessRunner != nil {
		cmds = append(cmds, "cudalsp.runCorrectness")
	}
	return InitializeResult{
		ServerInfo: &ServerInfo{
			Name:    s.cfg.Name,
			Version: s.cfg.Version,
		},
		Capabilities: ServerCapabilities{
			TextDocumentSync: TextDocumentSyncOptions{
				OpenClose: true,
				Change:    2,
				Save:      true,
			},
			HoverProvider:              true,
			DefinitionProvider:         true,
			ReferencesProvider:         true,
			DocumentSymbolProvider:     true,
			WorkspaceSymbolProvider:    true,
			InlayHintProvider:          true,
			CodeLensProvider:           &CodeLensOptions{ResolveProvider: false},
			CompletionProvider:         &CompletionOptions{TriggerCharacters: []string{".", "%", "_"}},
			DocumentFormattingProvider: true,
			SemanticTokensProvider: &SemanticTokensOptions{
				Legend: SemanticTokensLegend{
					TokenTypes:     semanticTokenTypes,
					TokenModifiers: semanticTokenModifiers,
				},
				Full: true,
			},
			CodeActionProvider:     true,
			CallHierarchyProvider:  true,
			ExecuteCommandProvider: &ExecuteCommandOptions{Commands: cmds},
			DiagnosticProvider: &DiagnosticOptions{
				Identifier:            "cudalsp",
				InterFileDependencies: true,
				WorkspaceDiagnostics:  false,
			},
		},
	}
}
