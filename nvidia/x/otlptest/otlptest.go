package otlptest

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"time"
)

// A Response is how a Sink answers one request.
type Response struct {
	Status int         // 0 means 200
	Header http.Header // added to the response header
	Body   string

	// Hold holds the request open before answering, until the client
	// cancels it, Release is closed, or the sink closes. A held request
	// that is released is then answered as the other fields say.
	Hold    bool
	Release <-chan struct{}

	Delay     time.Duration // wait before answering
	ByteDelay time.Duration // wait before each byte of Body, flushing each
}

// OK returns a 200 response with an empty OTLP/JSON body, a full success.
func OK() Response {
	return Response{Header: jsonHeader(), Body: "{}"}
}

// Fail returns a response with the given status and no body.
func Fail(status int) Response {
	return Response{Status: status}
}

// Hold returns a response that holds the request until the client
// cancels it or the sink closes.
func Hold() Response {
	return Response{Hold: true}
}

// HoldUntil returns a response that holds the request until release is
// closed, the client cancels it, or the sink closes, and then answers OK.
func HoldUntil(release <-chan struct{}) Response {
	r := OK()
	r.Hold = true
	r.Release = release
	return r
}

// PartialMetrics returns a 200 partial success rejecting n data points.
func PartialMetrics(n int64) Response {
	return partial("rejectedDataPoints", n)
}

// PartialLogs returns a 200 partial success rejecting n log records.
func PartialLogs(n int64) Response {
	return partial("rejectedLogRecords", n)
}

// PartialSpans returns a 200 partial success rejecting n spans.
func PartialSpans(n int64) Response {
	return partial("rejectedSpans", n)
}

func partial(field string, n int64) Response {
	return Response{Header: jsonHeader(), Body: fmt.Sprintf(`{"partialSuccess":{%q:"%d","errorMessage":"otlptest partial success"}}`, field, n)}
}

// Malformed returns a 200 response whose body is truncated JSON.
func Malformed() Response {
	return Response{Header: jsonHeader(), Body: `{"partialSuccess":`}
}

func jsonHeader() http.Header {
	return http.Header{"Content-Type": {"application/json"}}
}

// A Request is one request a Sink received.
type Request struct {
	Seq    int // arrival order, from 0
	Method string
	Path   string
	Header http.Header
	Body   []byte
	TLS    bool // whether the request arrived over TLS
	Status int  // the status answered, or 0 if the client went away first
}

// JSON decodes r's body as JSON, with numbers as json.Number.
func (r Request) JSON() (map[string]any, error) {
	d := json.NewDecoder(bytes.NewReader(r.Body))
	d.UseNumber()
	var v map[string]any
	if err := d.Decode(&v); err != nil {
		return nil, fmt.Errorf("otlptest: decode request %d: %w", r.Seq, err)
	}
	return v, nil
}

// A Sink is a fake OTLP/HTTP collector on a loopback httptest server.
// Create one with NewSink and Close it when done.
type Sink struct {
	URL string // base URL, with no path

	srv    *httptest.Server
	closed chan struct{}
	once   sync.Once

	mu      sync.Mutex
	script  []Response
	def     Response
	reqs    []Request
	arrived chan struct{} // closed and replaced on each arrival
}

// NewSink starts a sink that answers its first requests with script, in
// order, and every later request with OK.
func NewSink(script ...Response) *Sink {
	s := newSink(script)
	s.srv = httptest.NewServer(http.HandlerFunc(s.serve))
	s.URL = s.srv.URL
	return s
}

// NewTLSSink is like NewSink but serves HTTPS with a self-signed
// certificate that only the sink's Client trusts.
func NewTLSSink(script ...Response) *Sink {
	s := newSink(script)
	s.srv = httptest.NewTLSServer(http.HandlerFunc(s.serve))
	s.URL = s.srv.URL
	return s
}

func newSink(script []Response) *Sink {
	return &Sink{
		closed:  make(chan struct{}),
		script:  append([]Response(nil), script...),
		def:     OK(),
		arrived: make(chan struct{}),
	}
}

// Client returns an HTTP client for the sink. For a TLS sink, it trusts
// the sink's certificate.
func (s *Sink) Client() *http.Client { return s.srv.Client() }

// Script appends responses for the requests after those already scripted.
func (s *Sink) Script(rs ...Response) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.script = append(s.script, rs...)
}

// SetDefault sets the response for requests the script does not cover.
func (s *Sink) SetDefault(r Response) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.def = r
}

// Requests returns a copy of the requests received so far, in arrival
// order. A request is recorded when its body has been read, before it is
// answered.
func (s *Sink) Requests() []Request {
	s.mu.Lock()
	defer s.mu.Unlock()
	reqs := make([]Request, len(s.reqs))
	copy(reqs, s.reqs)
	return reqs
}

// Await waits until the sink has received n requests, and returns them.
func (s *Sink) Await(ctx context.Context, n int) ([]Request, error) {
	for {
		s.mu.Lock()
		if len(s.reqs) >= n {
			s.mu.Unlock()
			return s.Requests(), nil
		}
		arrived := s.arrived
		s.mu.Unlock()
		select {
		case <-arrived:
		case <-ctx.Done():
			return nil, fmt.Errorf("otlptest: awaiting %d requests: %w", n, ctx.Err())
		}
	}
}

// AwaitMatch waits until a received request satisfies match, and returns
// the first that does.
func (s *Sink) AwaitMatch(ctx context.Context, match func(Request) bool) (Request, error) {
	for n := 0; ; n++ {
		reqs, err := s.Await(ctx, n+1)
		if err != nil {
			return Request{}, err
		}
		if match(reqs[n]) {
			return reqs[n], nil
		}
	}
}

// Close releases held requests and shuts the server down.
func (s *Sink) Close() {
	s.once.Do(func() { close(s.closed) })
	s.srv.Close()
}

func (s *Sink) serve(w http.ResponseWriter, r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	s.mu.Lock()
	seq := len(s.reqs)
	resp := s.def
	if len(s.script) > 0 {
		resp = s.script[0]
		s.script = s.script[1:]
	}
	s.reqs = append(s.reqs, Request{Seq: seq, Method: r.Method, Path: r.URL.Path, Header: r.Header.Clone(), Body: body, TLS: r.TLS != nil})
	close(s.arrived)
	s.arrived = make(chan struct{})
	s.mu.Unlock()

	if resp.Hold {
		select {
		case <-resp.Release:
		case <-r.Context().Done():
			return
		case <-s.closed:
		}
	}
	if !s.sleep(r.Context(), resp.Delay) {
		return
	}
	status := resp.Status
	if status == 0 {
		status = http.StatusOK
	}
	for k, v := range resp.Header {
		w.Header()[k] = v
	}
	s.mu.Lock()
	s.reqs[seq].Status = status
	s.mu.Unlock()
	w.WriteHeader(status)
	if resp.ByteDelay <= 0 {
		io.WriteString(w, resp.Body)
		return
	}
	f, _ := w.(http.Flusher)
	if f != nil {
		f.Flush()
	}
	for i := range len(resp.Body) {
		if !s.sleep(r.Context(), resp.ByteDelay) {
			return
		}
		io.WriteString(w, resp.Body[i:i+1])
		if f != nil {
			f.Flush()
		}
	}
}

// sleep waits for d and reports whether the request is still wanted.
func (s *Sink) sleep(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
	case <-s.closed:
	}
	return false
}
