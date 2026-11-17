package serve

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// grpcService is the path prefix of every SglangService method.
const grpcService = "/sglang.runtime.v1.SglangService/"

// maxMessage bounds a request message. GenerateRequest is the largest the
// server reads; 64 MiB holds about 13 million input tokens.
const maxMessage = 64 << 20

// GRPC returns a handler for the gRPC service sglang.runtime.v1.SglangService.
// gRPC needs HTTP/2. Serve the handler over TLS, or set
// [http.Server.Protocols] to allow unencrypted HTTP/2, as gRPC clients
// without TLS expect. Methods the server does not implement fail with status
// UNIMPLEMENTED.
func (s *SGLangServer) GRPC() http.Handler {
	return http.HandlerFunc(s.serveGRPC)
}

func (s *SGLangServer) serveGRPC(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "gRPC requires POST", http.StatusMethodNotAllowed)
		return
	}
	if ct := r.Header.Get("Content-Type"); ct != "application/grpc" && !strings.HasPrefix(ct, "application/grpc+proto") {
		http.Error(w, "unsupported content type "+strconv.Quote(ct), http.StatusUnsupportedMediaType)
		return
	}
	g := &grpcWriter{w: w}
	w.Header().Set("Content-Type", "application/grpc")
	if enc := r.Header.Get("Grpc-Encoding"); enc != "" && enc != "identity" {
		g.finish(&statusError{codeUnimplemented, "grpc-encoding " + enc + " is not supported"})
		return
	}
	ctx := r.Context()
	if t := r.Header.Get("Grpc-Timeout"); t != "" {
		d, err := parseTimeout(t)
		if err != nil {
			g.finish(invalidf("%v", err))
			return
		}
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, d)
		defer cancel()
	}
	method, ok := strings.CutPrefix(r.URL.Path, grpcService)
	if !ok {
		g.finish(&statusError{codeUnimplemented, "unknown service " + r.URL.Path})
		return
	}
	msg, err := readMessage(r.Body)
	if err != nil {
		g.finish(err)
		return
	}
	g.finish(s.grpcMethod(ctx, g, method, msg))
}

// grpcMethod runs one method, writing its responses to g.
func (s *SGLangServer) grpcMethod(ctx context.Context, g *grpcWriter, method string, msg []byte) error {
	switch method {
	case "Generate":
		return s.grpcGenerate(ctx, g, msg)
	case "TextGenerate", "TextEmbed", "Tokenize", "Detokenize", "ChatComplete", "Complete":
		return &statusError{codeUnimplemented, method + " is not supported: " + noTokenizer}
	}

	var resp []byte
	switch method {
	case "HealthCheck":
		if err := decodeEmpty("HealthCheckRequest", msg); err != nil {
			return err
		}
		resp = encodeHealthCheckResponse(s.Healthy())
	case "GetModelInfo":
		if err := decodeEmpty("GetModelInfoRequest", msg); err != nil {
			return err
		}
		resp = encodeGetModelInfoResponse(s.cfg.ModelPath, string(s.modelInfoJSON()))
	case "GetServerInfo":
		if err := decodeEmpty("GetServerInfoRequest", msg); err != nil {
			return err
		}
		resp = encodeGetServerInfoResponse(string(s.serverInfoJSON()))
	case "ListModels":
		if err := decodeEmpty("ListModelsRequest", msg); err != nil {
			return err
		}
		resp = encodeListModelsResponse([]modelCard{{
			id:          s.cfg.ServedModelName,
			root:        s.cfg.ModelPath,
			maxModelLen: int32(s.cfg.ContextLength),
		}})
	case "Abort":
		rid, all, err := decodeAbortRequest(msg)
		if err != nil {
			return err
		}
		if !all && strings.TrimSpace(rid) == "" {
			return invalidf("Abort requires a non-empty rid unless abort_all is true")
		}
		s.abort(rid, all, errAborted)
		resp = encodeAbortResponse(true)
	case "FlushCache":
		if err := decodeEmpty("FlushCacheRequest", msg); err != nil {
			return err
		}
		if err := s.flush(ctx); err != nil {
			var se *statusError
			if errors.As(err, &se) && se.code == codeFailedPrecondition {
				resp = encodeFlushCacheResponse(false, se.msg)
				break
			}
			return err
		}
		resp = encodeFlushCacheResponse(true, "Cache flushed.")
	case "StartProfile":
		dir, err := decodeStartProfileRequest(msg)
		if err != nil {
			return err
		}
		m, err := s.startProfile(dir)
		if err != nil {
			return err
		}
		resp = encodeMessageResponse(m)
	case "StopProfile":
		if err := decodeEmpty("StopProfileRequest", msg); err != nil {
			return err
		}
		m, err := s.stopProfile()
		if err != nil {
			return err
		}
		resp = encodeMessageResponse(m)
	default:
		return &statusError{codeUnimplemented, "method " + method + " is not implemented"}
	}
	return g.message(resp)
}

// grpcGenerate serves Generate. A streaming request gets one response per
// batch of new tokens, holding just those tokens, then a finished response
// with none. Otherwise the finished response holds every token.
// An aborted request ends with status CANCELLED, as in SGLang.
func (s *SGLangServer) grpcGenerate(ctx context.Context, g *grpcWriter, msg []byte) error {
	req, err := decodeGenerateRequest(msg)
	if err != nil {
		return err
	}
	gen, err := s.generate(ctx, req, func(tokens, all []int32) error {
		if !req.Stream {
			return nil
		}
		meta := metaStrings(metaInfo(req.ID, len(req.Input), len(all), nil))
		return g.message(encodeGenerateResponse(tokens, meta, false))
	})
	if err != nil {
		return err
	}
	var ids []int32
	if !req.Stream {
		ids = gen.output
	}
	meta := metaStrings(metaInfo(gen.id, gen.prompt, gen.completion, gen))
	return g.message(encodeGenerateResponse(ids, meta, true))
}

// readMessage reads the single length-prefixed message of a unary or
// server-streaming call.
func readMessage(r io.Reader) ([]byte, error) {
	var hdr [5]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, invalidf("read request message: %v", err)
	}
	if hdr[0] != 0 {
		return nil, &statusError{codeUnimplemented, "compressed request messages are not supported"}
	}
	n := binary.BigEndian.Uint32(hdr[1:])
	if n > maxMessage {
		return nil, &statusError{codeResourceExhausted, fmt.Sprintf("request message of %d bytes exceeds %d", n, maxMessage)}
	}
	msg := make([]byte, n)
	if _, err := io.ReadFull(r, msg); err != nil {
		return nil, invalidf("read request message: %v", err)
	}
	return msg, nil
}

// A grpcWriter writes response messages and the closing status.
type grpcWriter struct {
	w     http.ResponseWriter
	wrote bool
}

func (g *grpcWriter) message(b []byte) error {
	if !g.wrote {
		g.w.WriteHeader(http.StatusOK)
		g.wrote = true
	}
	var hdr [5]byte
	binary.BigEndian.PutUint32(hdr[1:], uint32(len(b)))
	if _, err := g.w.Write(hdr[:]); err != nil {
		return err
	}
	if _, err := g.w.Write(b); err != nil {
		return err
	}
	return http.NewResponseController(g.w).Flush()
}

// finish writes the call's status: in the trailers after a message,
// or in the headers of a trailers-only response.
func (g *grpcWriter) finish(err error) {
	code, msg := codeOK, ""
	if err != nil {
		code, msg = codeInternal, err.Error()
		var se *statusError
		if errors.As(err, &se) {
			code = se.code
		}
	}
	prefix := ""
	if g.wrote {
		prefix = http.TrailerPrefix
	}
	h := g.w.Header()
	h.Set(prefix+"Grpc-Status", strconv.Itoa(code))
	if msg != "" {
		h.Set(prefix+"Grpc-Message", percentEncode(msg))
	}
	if !g.wrote {
		g.w.WriteHeader(http.StatusOK)
	}
}

// percentEncode encodes a grpc-message value as the gRPC HTTP/2 protocol specifies.
func percentEncode(s string) string {
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c < 0x20 || c > 0x7e || c == '%' {
			fmt.Fprintf(&b, "%%%02X", c)
			continue
		}
		b.WriteByte(c)
	}
	return b.String()
}

// parseTimeout parses a grpc-timeout header value.
func parseTimeout(s string) (time.Duration, error) {
	if len(s) < 2 || len(s) > 9 {
		return 0, fmt.Errorf("invalid grpc-timeout %q", s)
	}
	n, err := strconv.ParseInt(s[:len(s)-1], 10, 64)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("invalid grpc-timeout %q", s)
	}
	unit := map[byte]time.Duration{
		'H': time.Hour, 'M': time.Minute, 'S': time.Second,
		'm': time.Millisecond, 'u': time.Microsecond, 'n': time.Nanosecond,
	}[s[len(s)-1]]
	if unit == 0 {
		return 0, fmt.Errorf("invalid grpc-timeout %q", s)
	}
	return time.Duration(n) * unit, nil
}
