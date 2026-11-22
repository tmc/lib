package cudalsp

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"strconv"
	"sync"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
)

// Client exchanges typed LSP messages with one server. A Client is safe for
// concurrent use. Construct it using [NewClient] or [Dial].
type Client struct {
	stream io.ReadWriteCloser
	conn   *Conn

	mu      sync.Mutex
	nextID  uint64
	pending map[string]chan *RPCMessage
	done    chan struct{}
	readErr error
}

// Dial opens a client connection to a loopback TCP or Unix socket.
func Dial(ctx context.Context, addr string) (*Client, error) {
	network, target, err := ValidateListenAddr(addr)
	if err != nil {
		return nil, err
	}
	if network == "stdio" {
		return nil, fmt.Errorf("dial requires a socket address")
	}
	c, err := (&net.Dialer{}).DialContext(ctx, network, target)
	if err != nil {
		return nil, err
	}
	return NewClient(c), nil
}

// NewClient takes ownership of stream and starts reading replies.
func NewClient(stream io.ReadWriteCloser) *Client {
	c := &Client{
		stream: stream, conn: NewConn(stream, stream),
		pending: make(map[string]chan *RPCMessage), done: make(chan struct{}),
	}
	go c.readReplies()
	return c
}

func (c *Client) readReplies() {
	for {
		msg, err := c.conn.ReadMessage()
		if err != nil {
			c.readErr = err
			close(c.done)
			return
		}
		if msg.Method == "" && len(msg.ID) != 0 {
			c.mu.Lock()
			ch := c.pending[string(msg.ID)]
			delete(c.pending, string(msg.ID))
			c.mu.Unlock()
			if ch != nil {
				ch <- msg
			}
		}
	}
}

func (c *Client) call(ctx context.Context, method string, params, result any) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	raw, err := json.Marshal(params)
	if err != nil {
		return err
	}
	ch := make(chan *RPCMessage, 1)
	c.mu.Lock()
	c.nextID++
	id := strconv.FormatUint(c.nextID, 10)
	c.pending[id] = ch
	c.mu.Unlock()
	defer func() {
		c.mu.Lock()
		delete(c.pending, id)
		c.mu.Unlock()
	}()
	if err := c.conn.WriteMessage(RPCMessage{JSONRPC: "2.0", ID: json.RawMessage(id), Method: method, Params: raw}); err != nil {
		return err
	}
	select {
	case msg := <-ch:
		if msg.Error != nil {
			return msg.Error
		}
		if result == nil {
			return nil
		}
		return json.Unmarshal(msg.Result, result)
	case <-c.done:
		return c.readErr
	case <-ctx.Done():
		go c.conn.SendNotification("$/cancelRequest", struct {
			ID json.RawMessage `json:"id"`
		}{json.RawMessage(id)})
		return ctx.Err()
	}
}

// Initialize negotiates server capabilities and sends initialized.
func (c *Client) Initialize(ctx context.Context, p InitializeParams) (InitializeResult, error) {
	var out InitializeResult
	if err := c.call(ctx, "initialize", p, &out); err != nil {
		return out, err
	}
	return out, c.conn.SendNotification("initialized", struct{}{})
}

// DidOpen publishes an editor document to the server.
func (c *Client) DidOpen(doc TextDocumentItem) error {
	return c.conn.SendNotification("textDocument/didOpen", DidOpenTextDocumentParams{TextDocument: doc})
}

// DidChange applies versioned edits to an open document.
func (c *Client) DidChange(id VersionedTextDocumentIdentifier, changes []TextDocumentContentChangeEvent) error {
	return c.conn.SendNotification("textDocument/didChange", DidChangeTextDocumentParams{TextDocument: id, ContentChanges: changes})
}

// DidClose releases a document from the workspace.
func (c *Client) DidClose(uri string) error {
	return c.conn.SendNotification("textDocument/didClose", DidCloseTextDocumentParams{TextDocument: TextDocumentIdentifier{URI: uri}})
}

// Diagnostics returns the current full diagnostic report for uri.
func (c *Client) Diagnostics(ctx context.Context, uri string) (FullDocumentDiagnosticReport, error) {
	var out FullDocumentDiagnosticReport
	err := c.call(ctx, "textDocument/diagnostic", DocumentDiagnosticParams{TextDocument: TextDocumentIdentifier{URI: uri}}, &out)
	return out, err
}

// Hover returns hover information, or nil if no information is available.
func (c *Client) Hover(ctx context.Context, uri string, p Position) (*Hover, error) {
	var out *Hover
	err := c.call(ctx, "textDocument/hover", TextDocumentPositionParams{TextDocument: TextDocumentIdentifier{URI: uri}, Position: p}, &out)
	return out, err
}

// Definition returns definition locations for the symbol at p.
func (c *Client) Definition(ctx context.Context, uri string, p Position) ([]Location, error) {
	var out []Location
	err := c.call(ctx, "textDocument/definition", TextDocumentPositionParams{TextDocument: TextDocumentIdentifier{URI: uri}, Position: p}, &out)
	return out, err
}

// Correlate returns provenance-linked sites for p.
func (c *Client) Correlate(ctx context.Context, p CorrelateParams) (CorrelationResult, error) {
	var out CorrelationResult
	err := c.call(ctx, "cudalsp/correlate", p, &out)
	return out, err
}

// LinkArtifacts registers an explicit artifact linkage with the server.
func (c *Client) LinkArtifacts(ctx context.Context, p ProvenanceLink) error {
	return c.call(ctx, "cudalsp/linkArtifacts", p, nil)
}

// AttachProfile attaches a validated profile report and returns its identifier.
func (c *Client) AttachProfile(ctx context.Context, p AttachProfileParams) (AttachProfileResult, error) {
	var out AttachProfileResult
	err := c.call(ctx, "cudalsp/attachProfile", p, &out)
	return out, err
}

// Profiles returns the server's attached profile reports and their provenance.
func (c *Client) Profiles(ctx context.Context) ([]*AttachedProfile, error) {
	var out []*AttachedProfile
	err := c.call(ctx, "cudalsp/profileAdvice", nil, &out)
	return out, err
}

// ExportBundle asks the server to export a workspace bundle.
func (c *Client) ExportBundle(ctx context.Context, p ExportBundleParams) (ExportBundleResult, error) {
	var out ExportBundleResult
	err := c.call(ctx, "cudalsp/exportBundle", p, &out)
	return out, err
}

// RunCorrectness evaluates an open candidate using the server's runner.
func (c *Client) RunCorrectness(ctx context.Context, p CorrectnessParams) (cudakorrect.Verdict, error) {
	var out cudakorrect.Verdict
	err := c.call(ctx, "cudalsp/runCorrectness", p, &out)
	return out, err
}

// Shutdown requests orderly shutdown and sends exit. The caller still owns
// the Client and should call [Client.Close].
func (c *Client) Shutdown(ctx context.Context) error {
	if err := c.call(ctx, "shutdown", nil, nil); err != nil {
		return err
	}
	return c.conn.SendNotification("exit", nil)
}

// Close releases the underlying stream and unblocks pending calls.
func (c *Client) Close() error { return c.stream.Close() }
