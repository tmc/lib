package cudalsp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/netip"
	"os"
	"strconv"
	"strings"
	"sync"
)

// MaxMessageBytes is the largest supported JSON-RPC payload in bytes.
const MaxMessageBytes = 64 << 20

const maxHeaderBytes = 8 << 10

// Conn reads and writes LSP Content-Length framed JSON-RPC 2.0 messages over
// an arbitrary stream pair. Write calls are safe for concurrent use.
// Construct a Conn with [NewConn].
type Conn struct {
	r   *bufio.Reader
	w   io.Writer
	wmu sync.Mutex
}

// NewConn wraps r and w with Content-Length JSON-RPC framing.
func NewConn(r io.Reader, w io.Writer) *Conn {
	return &Conn{
		r: bufio.NewReaderSize(r, maxHeaderBytes),
		w: w,
	}
}

// ReadMessage reads the next Content-Length framed JSON-RPC message.
// It returns io.EOF when the input stream closes cleanly at a message boundary.
func (c *Conn) ReadMessage() (*RPCMessage, error) {
	contentLength := -1
	headerBytes := 0
	for {
		line, err := c.r.ReadSlice('\n')
		if errors.Is(err, bufio.ErrBufferFull) || headerBytes+len(line) > maxHeaderBytes {
			return nil, &RPCError{Code: CodeParseError, Message: "message header exceeds size limit"}
		}
		if err != nil {
			if errors.Is(err, io.EOF) && headerBytes == 0 && len(line) == 0 {
				return nil, io.EOF
			}
			return nil, fmt.Errorf("cudalsp: read header: %w", err)
		}
		headerBytes += len(line)
		trimmed := strings.TrimRight(string(line), "\r\n")
		if trimmed == "" {
			break
		}
		k, v, ok := strings.Cut(trimmed, ":")
		if !ok {
			return nil, &RPCError{Code: CodeParseError, Message: "malformed message header"}
		}
		if strings.EqualFold(strings.TrimSpace(k), "Content-Length") {
			n, err := strconv.Atoi(strings.TrimSpace(v))
			if contentLength >= 0 || err != nil || n < 0 || n > MaxMessageBytes {
				return nil, &RPCError{Code: CodeParseError, Message: "invalid Content-Length"}
			}
			contentLength = n
		}
	}
	if contentLength < 0 {
		return nil, &RPCError{Code: CodeParseError, Message: "missing Content-Length"}
	}
	payload, err := io.ReadAll(io.LimitReader(c.r, int64(contentLength)))
	if err != nil {
		return nil, fmt.Errorf("cudalsp: read body: %w", err)
	}
	if len(payload) != contentLength {
		return nil, io.ErrUnexpectedEOF
	}
	var msg RPCMessage
	if err := json.Unmarshal(payload, &msg); err != nil {
		return nil, &RPCError{Code: CodeParseError, Message: err.Error()}
	}
	return &msg, nil
}

// WriteMessage writes msg with an LSP Content-Length header.
func (c *Conn) WriteMessage(msg any) error {
	data, err := json.Marshal(msg)
	if err != nil {
		return fmt.Errorf("cudalsp: encode jsonrpc: %w", err)
	}
	if len(data) > MaxMessageBytes {
		return &RPCError{Code: CodeInternalError, Message: "message payload exceeds size limit"}
	}
	c.wmu.Lock()
	defer c.wmu.Unlock()
	header := fmt.Sprintf("Content-Length: %d\r\n\r\n", len(data))
	if _, err := io.WriteString(c.w, header); err != nil {
		return fmt.Errorf("cudalsp: write header: %w", err)
	}
	if _, err := c.w.Write(data); err != nil {
		return fmt.Errorf("cudalsp: write body: %w", err)
	}
	return nil
}

// SendNotification writes a JSON-RPC 2.0 notification.
func (c *Conn) SendNotification(method string, params any) error {
	raw, err := json.Marshal(params)
	if err != nil {
		return fmt.Errorf("cudalsp: marshal notification %s: %w", method, err)
	}
	return c.WriteMessage(&RPCMessage{
		JSONRPC: "2.0",
		Method:  method,
		Params:  raw,
	})
}

// SendResponse writes a JSON-RPC 2.0 result response.
func (c *Conn) SendResponse(id json.RawMessage, result any) error {
	raw, err := json.Marshal(result)
	if err != nil {
		return fmt.Errorf("cudalsp: marshal result: %w", err)
	}
	return c.WriteMessage(&RPCMessage{
		JSONRPC: "2.0",
		ID:      id,
		Result:  raw,
	})
}

// SendError writes a JSON-RPC 2.0 error response.
func (c *Conn) SendError(id json.RawMessage, code int, message string, data any) error {
	return c.WriteMessage(&RPCMessage{
		JSONRPC: "2.0",
		ID:      id,
		Error: &RPCError{
			Code:    code,
			Message: message,
			Data:    data,
		},
	})
}

// ValidateListenAddr checks that addr is one of:
//   - "stdio"
//   - "tcp:<loopback-host>:<port>" (127.0.0.1, ::1, or localhost)
//   - "unix:<socket-path>"
//
// Non-loopback TCP addresses are rejected.
func ValidateListenAddr(addr string) (network, target string, err error) {
	addr = strings.TrimSpace(addr)
	if addr == "" || addr == "stdio" {
		return "stdio", "", nil
	}
	if rest, ok := strings.CutPrefix(addr, "unix:"); ok {
		if rest == "" {
			return "", "", fmt.Errorf("cudalsp: empty unix socket path")
		}
		return "unix", rest, nil
	}
	if rest, ok := strings.CutPrefix(addr, "tcp:"); ok {
		host, port, err := net.SplitHostPort(rest)
		if err != nil {
			return "", "", fmt.Errorf("cudalsp: invalid tcp address %q: %w", addr, err)
		}
		if port == "" {
			return "", "", fmt.Errorf("cudalsp: tcp address %q missing port", addr)
		}
		if !isLoopbackHost(host) {
			return "", "", fmt.Errorf("cudalsp: tcp listen address %q must be loopback (127.0.0.1, ::1, or localhost)", addr)
		}
		return "tcp", rest, nil
	}
	return "", "", fmt.Errorf("cudalsp: unsupported listen address %q (want stdio, tcp:127.0.0.1:port, or unix:/path)", addr)
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip, err := netip.ParseAddr(host)
	if err != nil {
		return false
	}
	return ip.IsLoopback()
}

// Listen opens a loopback TCP or unix socket listener for addr. It rejects
// "stdio" (use [Server.ServeStream] or [ListenAndServe] for stdio) and
// non-loopback TCP addresses.
func Listen(addr string) (net.Listener, error) {
	network, target, err := ValidateListenAddr(addr)
	if err != nil {
		return nil, err
	}
	if network == "stdio" {
		return nil, fmt.Errorf("cudalsp: Listen does not accept stdio; use ListenAndServe or ServeStream")
	}
	if network == "unix" {
		_ = os.Remove(target)
	}
	ln, err := net.Listen(network, target)
	if err != nil {
		return nil, fmt.Errorf("cudalsp: listen %s: %w", addr, err)
	}
	if network == "unix" {
		_ = os.Chmod(target, 0o600)
	}
	return ln, nil
}

// ListenAndServe serves LSP connections on addr ("stdio", loopback "tcp:...",
// or "unix:...") until ctx is cancelled or the stream closes. For stdio, it
// reads from os.Stdin and writes to os.Stdout; for socket transports, each
// accepted connection runs against s.
func (s *Server) ListenAndServe(ctx context.Context, addr string) error {
	network, _, err := ValidateListenAddr(addr)
	if err != nil {
		return err
	}
	if network == "stdio" {
		return s.ServeStream(ctx, os.Stdin, os.Stdout)
	}
	ln, err := Listen(addr)
	if err != nil {
		return err
	}
	return s.ServeListener(ctx, ln)
}

// ServeListener accepts connections on ln until ctx is cancelled or ln closes.
func (s *Server) ServeListener(ctx context.Context, ln net.Listener) error {
	if ln == nil {
		return fmt.Errorf("cudalsp: nil listener")
	}
	defer ln.Close()
	lnDone := make(chan struct{})
	defer close(lnDone)
	go func() {
		select {
		case <-ctx.Done():
			_ = ln.Close()
		case <-lnDone:
		}
	}()
	var wg sync.WaitGroup
	defer wg.Wait()
	for {
		nc, err := ln.Accept()
		if err != nil {
			if ctx.Err() != nil || errors.Is(err, net.ErrClosed) {
				return nil
			}
			return fmt.Errorf("cudalsp: accept: %w", err)
		}
		wg.Add(1)
		go func(c net.Conn) {
			defer wg.Done()
			defer c.Close()
			connDone := make(chan struct{})
			defer close(connDone)
			go func() {
				select {
				case <-ctx.Done():
					_ = c.Close()
				case <-connDone:
				}
			}()
			_ = s.ServeStream(ctx, c, c)
		}(nc)
	}
}
