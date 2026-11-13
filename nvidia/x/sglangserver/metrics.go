package sglangserver

import (
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
)

// Histogram bucket bounds, in seconds, are SGLang's defaults.
var (
	ttftBuckets = []float64{0.1, 0.2, 0.4, 0.6, 0.8, 1, 2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200, 400}
	e2eBuckets  = []float64{0.1, 0.2, 0.4, 0.6, 0.8, 1, 2, 4, 6, 8, 10, 20, 40, 60, 80, 100, 200, 400, 600, 1200, 1800, 2400}
	itlBuckets  = []float64{0.002, 0.004, 0.006, 0.008, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.060, 0.080, 0.100, 0.200, 0.400, 0.600, 0.800, 1, 2, 4, 6, 8}
)

// metrics holds the server's Prometheus metrics, named as SGLang names them.
type metrics struct {
	model   string
	running atomic.Int64
	aborted atomic.Int64
	cached  atomic.Int64
	itl     *histogram
	byMode  [2]streamMetrics // indexed by is_streaming
}

// streamMetrics are the metrics SGLang labels with is_streaming.
type streamMetrics struct {
	requests, prompt, generation atomic.Int64
	ttft, e2e                    *histogram
}

func newMetrics(model string) *metrics {
	m := &metrics{model: model, itl: newHistogram(itlBuckets)}
	for i := range m.byMode {
		m.byMode[i].ttft = newHistogram(ttftBuckets)
		m.byMode[i].e2e = newHistogram(e2eBuckets)
	}
	return m
}

func (m *metrics) stream(streaming bool) *streamMetrics {
	if streaming {
		return &m.byMode[1]
	}
	return &m.byMode[0]
}

// write writes m in the Prometheus text exposition format.
func (m *metrics) write(w io.Writer) error {
	p := &promWriter{w: w}
	model := label("model_name", m.model)
	modes := [2]string{
		model + "," + label("is_streaming", "false"),
		model + "," + label("is_streaming", "true"),
	}
	counter := func(name, help string, get func(*streamMetrics) int64) {
		p.header(name, "counter", help)
		for i := range m.byMode {
			p.sample(name, modes[i], float64(get(&m.byMode[i])))
		}
	}
	counter("sglang:prompt_tokens_total", "Number of prefill tokens processed.",
		func(s *streamMetrics) int64 { return s.prompt.Load() })
	counter("sglang:generation_tokens_total", "Number of generation tokens processed.",
		func(s *streamMetrics) int64 { return s.generation.Load() })
	counter("sglang:num_requests_total", "Number of requests processed.",
		func(s *streamMetrics) int64 { return s.requests.Load() })

	p.header("sglang:num_aborted_requests_total", "counter", "Number of requests aborted.")
	p.sample("sglang:num_aborted_requests_total", model, float64(m.aborted.Load()))
	p.header("sglang:cached_tokens_total", "counter", "Number of cached prompt tokens by source (device/host/storage).")
	p.sample("sglang:cached_tokens_total", model+","+label("cache_source", "device"), float64(m.cached.Load()))
	p.header("sglang:num_running_reqs", "gauge", "The number of running requests.")
	p.sample("sglang:num_running_reqs", model, float64(m.running.Load()))
	p.header("sglang:num_queue_reqs", "gauge", "The number of requests in the waiting queue.")
	p.sample("sglang:num_queue_reqs", model, 0)

	p.header("sglang:time_to_first_token_seconds", "histogram", "Histogram of time to first token in seconds.")
	for i := range m.byMode {
		p.histogram("sglang:time_to_first_token_seconds", modes[i], m.byMode[i].ttft)
	}
	p.header("sglang:inter_token_latency_seconds", "histogram", "Histogram of inter-token latency in seconds.")
	p.histogram("sglang:inter_token_latency_seconds", model, m.itl)
	p.header("sglang:e2e_request_latency_seconds", "histogram", "Histogram of End-to-end request latency in seconds")
	for i := range m.byMode {
		p.histogram("sglang:e2e_request_latency_seconds", modes[i], m.byMode[i].e2e)
	}
	return p.err
}

func label(name, value string) string {
	r := strings.NewReplacer(`\`, `\\`, `"`, `\"`, "\n", `\n`)
	return name + `="` + r.Replace(value) + `"`
}

type promWriter struct {
	w   io.Writer
	err error
}

func (p *promWriter) printf(format string, args ...any) {
	if p.err == nil {
		_, p.err = fmt.Fprintf(p.w, format, args...)
	}
}

func (p *promWriter) header(name, typ, help string) {
	p.printf("# HELP %s %s\n# TYPE %s %s\n", name, help, name, typ)
}

func (p *promWriter) sample(name, labels string, v float64) {
	p.printf("%s{%s} %s\n", name, labels, formatFloat(v))
}

func (p *promWriter) histogram(name, labels string, h *histogram) {
	counts, sum, n := h.snapshot()
	var cum uint64
	for i, le := range h.bounds {
		cum += counts[i]
		p.sample(name+"_bucket", label("le", formatFloat(le))+","+labels, float64(cum))
	}
	p.sample(name+"_bucket", label("le", "+Inf")+","+labels, float64(n))
	p.sample(name+"_sum", labels, sum)
	p.sample(name+"_count", labels, float64(n))
}

func formatFloat(v float64) string {
	if math.IsInf(v, 1) {
		return "+Inf"
	}
	return strconv.FormatFloat(v, 'g', -1, 64)
}

// A histogram counts observations in buckets with upper bounds.
type histogram struct {
	bounds []float64
	mu     sync.Mutex
	counts []uint64 // counts[i] is observations in (bounds[i-1], bounds[i]]
	sum    float64
	n      uint64
}

func newHistogram(bounds []float64) *histogram {
	return &histogram{bounds: bounds, counts: make([]uint64, len(bounds))}
}

func (h *histogram) observe(v float64) { h.observeN(v, 1) }

// observeN records n observations of v.
func (h *histogram) observeN(v float64, n int) {
	h.mu.Lock()
	defer h.mu.Unlock()
	for i, b := range h.bounds {
		if v <= b {
			h.counts[i] += uint64(n)
			break
		}
	}
	h.sum += v * float64(n)
	h.n += uint64(n)
}

func (h *histogram) snapshot() (counts []uint64, sum float64, n uint64) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]uint64(nil), h.counts...), h.sum, h.n
}
