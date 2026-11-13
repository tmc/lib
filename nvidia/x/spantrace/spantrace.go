package spantrace

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"net/url"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

// ScopeName is the instrumentation scope of exported spans.
const ScopeName = "github.com/tmc/lib/nvidia/x/spantrace"

// Attribute keys of a span that stands for folded children.
const (
	FoldedCountKey   = "trace.folded.count"    // number of folded spans
	FoldedFailedKey  = "trace.folded.failed"   // number of them that failed
	FoldedTotalMsKey = "trace.folded.total_ms" // their summed duration, in milliseconds
)

// Defaults for zero Config fields.
const (
	DefaultQueue       = 4096
	DefaultMaxChildren = 64
	DefaultTimeout     = 10 * time.Second
)

const maxBatch = 512

// A Config says where a [Tracer] exports spans and how.
type Config struct {
	Service string // service.name; "" means "unknown_service"
	Version string // service.version; "" for none

	Writer   io.Writer         // receives one OTLP/JSON request per line; nil for none
	Endpoint string            // OTLP/HTTP traces URL, such as http://host:4318/v1/traces; "" for none
	Headers  map[string]string // added to each request to Endpoint
	JSON     bool              // post OTLP/JSON instead of OTLP/protobuf
	Timeout  time.Duration     // per request to Endpoint; 0 means DefaultTimeout
	Client   *http.Client      // nil means a new client

	// Queue bounds the spans waiting for export; 0 means DefaultQueue.
	Queue int

	// MaxChildren bounds the exported children of one name under one
	// span; 0 means DefaultMaxChildren and a negative value means no
	// bound.
	MaxChildren int

	// Logf, if not nil, reports export failures.
	Logf func(format string, args ...any)
}

// A Tracer starts traces and exports their spans. Create one with [New]
// and Close it when done. A nil *Tracer does nothing.
type Tracer struct {
	cfg    Config
	enc    cudaotlp.EncodeOptions
	header http.Header

	mu     sync.RWMutex // guards closed and sends on queue
	closed bool
	queue  chan item

	ctx    context.Context // canceled when Close gives up
	cancel context.CancelFunc
	done   chan struct{} // closed when the exporter exits

	dropped  atomic.Int64
	exported atomic.Int64
}

// An item is a span to export or a request to flush.
type item struct {
	span  cudaotlp.Span
	flush chan error
}

// New returns a tracer that exports as cfg says. If cfg has neither a
// Writer nor an Endpoint, New returns nil, nil: a tracer that does
// nothing.
func New(cfg Config) (*Tracer, error) {
	if cfg.Writer == nil && cfg.Endpoint == "" {
		return nil, nil
	}
	if cfg.Endpoint != "" {
		u, err := url.Parse(cfg.Endpoint)
		if err != nil {
			return nil, fmt.Errorf("spantrace: endpoint: %w", err)
		}
		if u.Scheme != "http" && u.Scheme != "https" || u.Host == "" {
			return nil, fmt.Errorf("spantrace: endpoint %q is not an http or https URL", cfg.Endpoint)
		}
	}
	if cfg.Service == "" {
		cfg.Service = "unknown_service"
	}
	if cfg.Timeout <= 0 {
		cfg.Timeout = DefaultTimeout
	}
	if cfg.Queue <= 0 {
		cfg.Queue = DefaultQueue
	}
	if cfg.MaxChildren == 0 {
		cfg.MaxChildren = DefaultMaxChildren
	}
	if cfg.Client == nil {
		cfg.Client = new(http.Client)
	}
	t := &Tracer{
		cfg:    cfg,
		header: make(http.Header),
		queue:  make(chan item, cfg.Queue),
		done:   make(chan struct{}),
	}
	t.enc = cudaotlp.EncodeOptions{ServiceName: cfg.Service, ScopeName: ScopeName}
	if cfg.Version != "" {
		t.enc.ResourceAttrs = map[string]any{"service.version": cfg.Version}
	}
	for k, v := range cfg.Headers {
		t.header.Set(k, v)
	}
	if cfg.JSON {
		t.header.Set("Content-Type", contentTypeJSON)
	} else {
		t.header.Set("Content-Type", contentTypeProtobuf)
	}
	t.ctx, t.cancel = context.WithCancel(context.Background())
	go t.export()
	return t, nil
}

// Root starts the root span of a trace and returns a context holding
// it. If ctx holds a remote parent from [Remote], the span joins that
// trace as the remote span's child.
func (t *Tracer) Root(ctx context.Context, name string, attrs ...any) (context.Context, *Span) {
	if t == nil {
		return ctx, nil
	}
	s := &Span{t: t, name: name, start: time.Now(), spanID: newID(8)}
	if r, ok := ctx.Value(remoteKey{}).(remote); ok {
		s.traceID, s.parentID = r.traceID, r.spanID
	} else {
		s.traceID = newID(16)
	}
	s.Set(attrs...)
	return context.WithValue(ctx, spanKey{}, s), s
}

// Flush waits until every span ended before the call has been exported
// or dropped, and returns the first export error since the last flush.
func (t *Tracer) Flush(ctx context.Context) error {
	if t == nil {
		return nil
	}
	ack := make(chan error, 1)
	t.mu.RLock()
	if t.closed {
		t.mu.RUnlock()
		return errors.New("spantrace: flush: tracer closed")
	}
	select {
	case t.queue <- item{flush: ack}:
	case <-ctx.Done():
		t.mu.RUnlock()
		return fmt.Errorf("spantrace: flush: %w", ctx.Err())
	}
	t.mu.RUnlock()
	select {
	case err := <-ack:
		return err
	case <-ctx.Done():
		return fmt.Errorf("spantrace: flush: %w", ctx.Err())
	}
}

// Close flushes the tracer and stops its exporter. If ctx ends first,
// Close abandons the export in progress and drops what is left. Spans
// that end after Close are dropped.
func (t *Tracer) Close(ctx context.Context) error {
	if t == nil {
		return nil
	}
	err := t.Flush(ctx)
	t.mu.Lock()
	if !t.closed {
		t.closed = true
		close(t.queue)
	}
	t.mu.Unlock()
	select {
	case <-t.done:
	case <-ctx.Done():
		t.cancel()
		<-t.done
	}
	t.cancel()
	return err
}

// Dropped returns the number of spans dropped: those that found the
// queue full or the tracer closed, and those in batches that failed to
// export or that the collector rejected.
func (t *Tracer) Dropped() int64 {
	if t == nil {
		return 0
	}
	return t.dropped.Load()
}

// Exported returns the number of spans delivered to every destination.
func (t *Tracer) Exported() int64 {
	if t == nil {
		return 0
	}
	return t.exported.Load()
}

func (t *Tracer) enqueue(s cudaotlp.Span) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	if t.closed {
		t.dropped.Add(1)
		return
	}
	select {
	case t.queue <- item{span: s}:
	default:
		t.dropped.Add(1)
	}
}

func (t *Tracer) logf(format string, args ...any) {
	if t.cfg.Logf != nil {
		t.cfg.Logf(format, args...)
	}
}

type (
	spanKey   struct{}
	remoteKey struct{}
)

type remote struct{ traceID, spanID string }

// Region starts a child of the span in ctx and returns a context holding
// the child. If ctx holds no span, Region returns ctx and a nil *Span.
func Region(ctx context.Context, name string, attrs ...any) (context.Context, *Span) {
	p, _ := ctx.Value(spanKey{}).(*Span)
	if p == nil {
		return ctx, nil
	}
	s := p.child(name)
	s.Set(attrs...)
	return context.WithValue(ctx, spanKey{}, s), s
}

// Remote returns a context whose next [Tracer.Root] joins the trace
// named by a W3C traceparent header value, as a child of its span. If
// traceparent is not valid, Remote returns ctx.
func Remote(ctx context.Context, traceparent string) context.Context {
	traceID, spanID, _, err := cudaotlp.ParseTraceparent(traceparent)
	if err != nil {
		return ctx
	}
	return context.WithValue(ctx, remoteKey{}, remote{traceID, spanID})
}

// Of returns the tracer of the span in ctx, or nil.
func Of(ctx context.Context) *Tracer {
	if s, _ := ctx.Value(spanKey{}).(*Span); s != nil {
		return s.t
	}
	return nil
}

// A Span is one timed phase of a trace. Its methods are safe for
// concurrent use, and do nothing on a nil *Span or after End.
type Span struct {
	t        *Tracer
	parent   *Span // set when this span folds into parent
	hidden   bool  // not exported
	name     string
	traceID  string
	spanID   string
	parentID string

	mu       sync.Mutex
	start    time.Time
	ended    bool
	attrs    map[string]any
	events   []cudaotlp.Event
	status   int
	message  string
	children map[string]int
	folds    map[string]*fold
	order    []string // names in folds, in first-folded order
}

// A fold sums the folded children of one name.
type fold struct {
	n          int
	failed     int
	total      time.Duration
	start, end int64 // Unix nanoseconds
}

func (p *Span) child(name string) *Span {
	s := &Span{t: p.t, name: name, traceID: p.traceID, parentID: p.spanID, start: time.Now()}
	p.mu.Lock()
	defer p.mu.Unlock()
	switch {
	case p.hidden:
		s.hidden = true
	default:
		if p.children == nil {
			p.children = make(map[string]int)
		}
		p.children[name]++
		if n := p.t.cfg.MaxChildren; n >= 0 && p.children[name] > n {
			s.hidden = true
			s.parent = p
		}
	}
	if !s.hidden {
		s.spanID = newID(8)
	}
	return s
}

// Set sets attributes from alternating keys and values. A value is
// exported as is if it is a string, bool, integer or float, and as its
// string form otherwise.
func (s *Span) Set(attrs ...any) {
	if s == nil || len(attrs) == 0 {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ended {
		return
	}
	if s.attrs == nil {
		s.attrs = make(map[string]any)
	}
	setAttrs(s.attrs, attrs)
}

// SetStart sets the span's start time, for a phase that began before
// its span could be started.
func (s *Span) SetStart(t time.Time) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.ended {
		s.start = t
	}
}

// Event records a named instant in the span.
func (s *Span) Event(name string, attrs ...any) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ended {
		return
	}
	e := cudaotlp.Event{Time: uint64(s.now()), Name: name}
	if len(attrs) > 0 {
		e.Attrs = make(map[string]any)
		setAttrs(e.Attrs, attrs)
	}
	s.events = append(s.events, e)
}

// Fail marks the span as failed with err's message. Fail(nil) does
// nothing.
func (s *Span) Fail(err error) {
	if s == nil || err == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.ended {
		s.status = statusError
		s.message = err.Error()
	}
}

// End ends the span and queues it for export. Calls after the first do
// nothing.
func (s *Span) End() {
	if s == nil {
		return
	}
	s.mu.Lock()
	if s.ended {
		s.mu.Unlock()
		return
	}
	s.ended = true
	end := s.now()
	start := s.start.UnixNano()
	folded := s.foldSpans(end)
	out := cudaotlp.Span{
		TraceID:  s.traceID,
		SpanID:   s.spanID,
		ParentID: s.parentID,
		Name:     s.name,
		Start:    uint64(start),
		End:      uint64(end),
		Attrs:    s.attrs,
		Events:   s.events,
		Status:   s.status,
		Message:  s.message,
	}
	s.mu.Unlock()

	for _, f := range folded {
		s.t.enqueue(f)
	}
	switch {
	case s.parent != nil:
		s.parent.addFold(s.name, start, end, s.status == statusError)
	case !s.hidden:
		s.t.enqueue(out)
	}
}

// now returns the current time in Unix nanoseconds, measured from the
// span's start on the monotonic clock, so that it never precedes the
// start.
func (s *Span) now() int64 {
	return s.start.UnixNano() + max(0, int64(time.Since(s.start)))
}

func (p *Span) addFold(name string, start, end int64, failed bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.ended {
		// The summary is already exported; this child is lost.
		p.t.dropped.Add(1)
		return
	}
	if p.folds == nil {
		p.folds = make(map[string]*fold)
	}
	f := p.folds[name]
	if f == nil {
		f = &fold{start: start, end: end}
		p.folds[name] = f
		p.order = append(p.order, name)
	}
	f.n++
	if failed {
		f.failed++
	}
	f.total += time.Duration(end - start)
	f.start = min(f.start, start)
	f.end = max(f.end, end)
}

// foldSpans returns one span per folded name, as children of s ending
// no later than end. s.mu must be held.
func (s *Span) foldSpans(end int64) []cudaotlp.Span {
	var out []cudaotlp.Span
	for _, name := range s.order {
		f := s.folds[name]
		fs := cudaotlp.Span{
			TraceID:  s.traceID,
			SpanID:   newID(8),
			ParentID: s.spanID,
			Name:     name,
			Start:    uint64(f.start),
			End:      uint64(max(f.start, min(f.end, end))),
			Attrs: map[string]any{
				FoldedCountKey:   f.n,
				FoldedFailedKey:  f.failed,
				FoldedTotalMsKey: float64(f.total) / float64(time.Millisecond),
			},
		}
		if f.failed > 0 {
			fs.Status = statusError
			fs.Message = fmt.Sprintf("%d of %d folded spans failed", f.failed, f.n)
		}
		out = append(out, fs)
	}
	return out
}

const statusError = 2

func setAttrs(m map[string]any, kv []any) {
	for len(kv) > 0 {
		k, ok := kv[0].(string)
		if !ok || len(kv) == 1 {
			m["!BADKEY"] = value(kv[0])
			kv = kv[1:]
			continue
		}
		if v := value(kv[1]); v != nil {
			m[k] = v
		}
		kv = kv[2:]
	}
}

// value returns v in a form cudaotlp can encode.
func value(v any) any {
	switch v := v.(type) {
	case nil:
		return nil
	case string, bool, int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64:
		return v
	case float32:
		return value(float64(v))
	case float64:
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Sprint(v)
		}
		return v
	case error:
		return v.Error()
	case fmt.Stringer:
		return v.String()
	}
	return fmt.Sprint(v)
}

// newID returns n random bytes, not all zero, in lowercase hex.
func newID(n int) string {
	const hexdigits = "0123456789abcdef"
	b := make([]byte, 2*n)
	for {
		zero := true
		for i := 0; i < n; i += 8 {
			x := rand.Uint64()
			zero = zero && x == 0
			for j := 0; j < 8 && i+j < n; j++ {
				c := byte(x >> (8 * j))
				b[2*(i+j)] = hexdigits[c>>4]
				b[2*(i+j)+1] = hexdigits[c&15]
			}
		}
		if !zero {
			return string(b)
		}
	}
}
